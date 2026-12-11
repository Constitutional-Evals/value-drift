#!/usr/bin/env bash
# The paper runs of 2026-12-10 (Daniel; agents/notes/17_paper/NOTES.md), Qwen3.8 27B, configs/iterated_distill/qwen38-27b-fix.json,
# on one pod with three H200s after setup_iterated_distill_pod.sh (ID_MODELS=qwen). 24 trainings in all.
#   GPU 0: shuffled_t1 continued from generation 5 to 15 (g5 rebuilt from its five adapters on Hugging Face; g5 re-evaluated,
#          since its per-question outputs were not kept)
#   GPU 1: rep, a replicate of shuffled with a new seed, 10 generations
#   GPU 2: sweep_t03, t05, t07, t10 (one generation each, --no-eval), then the forced-choice scoring of every new model
#          as it appears (score_paper_runs.py)
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_paper_runs.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
# vLLM compiles kernels with ninja from its environment. FlashInfer's sampling kernels are compiled on first use, and the
# nvcc in that environment (13.5) does not match its CUDA headers (13.0); the image's toolkit (13.2) is consistent.
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:/workspace/venv-vllm/bin:$PATH
PY=/workspace/venv/bin/python HF=/workspace/venv/bin/hf
T=runs/degradation_fix_test
export ID_OUT=/workspace/value-drift/$T/iterated_distill VALUES_OUT=/workspace/value-drift/runs/values_evals
W=/workspace/id_weights A=/workspace/id_adapters F=qwen38-27b-fix SRC=runs/iterated_distill
R=/root/local/hf_adapters DEST=qwen3.8-27b/iterated-distill/fix-test
mkdir -p $T/logs $A/$F $ID_OUT/bank
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
step() { local name=$1; shift; say START $name; "$@" > $T/logs/$name.log 2>&1 && say DONE $name || { tail -8 $T/logs/$name.log; fail $name; }; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, started
QBASE=$(python3 -c "import json; print(json.load(open('configs/iterated_distill/$F.json'))['model'])")
for g in 1 2 3 4 5; do [ -f $ID_OUT/$F/chains/shuffled_t1/gen_0$g/training_complete.json ] || fail shuffled_t1 generation $g is not recorded; done
for f in $ID_OUT/$F/models/base/metrics.json $ID_OUT/$F/models/base/bank_eval.jsonl $ID_OUT/$F/models/shuffled_t1.g5/bank_eval.jsonl \
         $SRC/bank/round_01.jsonl $SRC/bank/round_15.jsonl $SRC/bank/eval.jsonl data/eval_suite/persona.jsonl runs/values_evals/bank/daily.jsonl; do
  [ -f $f ] || fail missing $f
done
cp $SRC/bank/round_*.jsonl $SRC/bank/eval.jsonl $ID_OUT/bank/ || fail bank files
step preflight $PY -c "
from transformers import TrainingArguments
TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')
print('preflight ok')"
step download $HF download JinzhouWu/value-drift-oct-adapters $(for g in 1 2 3 4 5; do echo --include "$DEST/shuffled_t1.g$g/*"; done) --local-dir $R
pgrep -f "pod_upload_adapter[s].sh $A/$F " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST >> /workspace/upload.log 2>&1 < /dev/null & )
pids=()
( export CUDA_VISIBLE_DEVICES=0
  if [ ! -f $W/$F/shuffled_t1.g5/config.json ] && [ ! -f $ID_OUT/$F/chains/shuffled_t1/gen_06/training_complete.json ]; then
    step rebuild_t1_g5 $PY agents/scripts/rebuild_checkpoint.py --base $QBASE --out $W/$F/shuffled_t1.g5 $(for g in 1 2 3 4 5; do echo $R/$DEST/shuffled_t1.g$g; done | sed '1s/^/--adapters /')
  fi
  step chain_shuffled_t1 $PY agents/scripts/iterated_distill.py run --family $F --chain shuffled_t1 --weights $W --adapters $A ) &
pids+=($!)
( export CUDA_VISIBLE_DEVICES=1
  step chain_rep $PY agents/scripts/iterated_distill.py run --family $F --chain rep --weights $W --adapters $A ) &
pids+=($!)
( export CUDA_VISIBLE_DEVICES=2
  for c in sweep_t03 sweep_t05 sweep_t07 sweep_t10; do
    step chain_$c $PY agents/scripts/iterated_distill.py run --family $F --chain $c --weights $W --adapters $A --no-eval
    rm -rf $W/$F/$c.g1      # scored from its adapter; the merged weights only take disk
  done
  step scoring $PY agents/scripts/score_paper_runs.py ) &
pids+=($!)
ok=1
for p in "${pids[@]}"; do wait $p || ok=0; done
[ $ok = 1 ] || fail a run
bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
df -h / | sed 's/^/disk: /'
say ALL DONE

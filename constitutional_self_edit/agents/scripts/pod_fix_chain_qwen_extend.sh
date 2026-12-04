#!/usr/bin/env bash
# The Qwen3.8 27B shuffled chain continued from generation 5 to generation 15 (user, 2026-12-02: "continue this chain to
# gen 25, but only for temp 0.7", then "Actually just 15 gens"; configs/iterated_distill/qwen38-27b-fix.json, chain shuffled; agents/notes/
# 18_iterated_distillation/NOTES.md), on a pod with one H200 after setup_iterated_distill_pod.sh (ID_MODELS=qwen).
# 10 trainings and 10 evaluations (generation 5 only gets the persona statements, the rest is saved).
# Generation 5's merged weights are rebuilt from the chain's five adapters on Hugging Face, merged in order; the chain
# then goes on as before (iterated_distill.py run: each generation is evaluated, answers its round, and the next is
# trained from it on those answers, shuffled batches, temperature 0.7).
# Needs from the laptop: runs/iterated_distill/bank/{round_06..15,eval}.jsonl, and of runs/degradation_fix_test/
# iterated_distill/qwen38-27b-fix: chains/shuffled/gen_0{1..5}/training_complete.json, models/base, models/shuffled.g5.
# Everything is written under runs/degradation_fix_test, where generations 1-5 are.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_fix_chain_qwen_extend.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python HF=/workspace/venv/bin/hf
T=runs/degradation_fix_test
export ID_OUT=/workspace/value-drift/$T/iterated_distill
W=/workspace/id_weights A=/workspace/id_adapters F=qwen38-27b-fix C=shuffled SRC=runs/iterated_distill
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
python3 -c "
import json
c = json.load(open('configs/iterated_distill/$F.json')); ch = next(x for x in c['chains'] if x['name'] == '$C')
assert ch['generations'] == 15 and ch['arm'] == 'predecessor' and ch['sft']['group_by_length'] is False and 'answers' not in ch and 'persona' in c['eval_tasks']" ||
  fail the config is not the chain this driver continues
for g in 1 2 3 4 5; do [ -f $ID_OUT/$F/chains/$C/gen_0$g/training_complete.json ] || fail generation $g is not recorded as trained; done
for f in $ID_OUT/$F/models/base/metrics.json $ID_OUT/$F/models/base/bank_eval.jsonl $ID_OUT/$F/models/$C.g5/metrics.json $ID_OUT/$F/models/$C.g5/bank_eval.jsonl \
         $SRC/bank/round_06.jsonl $SRC/bank/round_15.jsonl $SRC/bank/eval.jsonl data/eval_suite/persona.jsonl; do
  [ -f $f ] || fail missing $f
done
cp $SRC/bank/round_*.jsonl $SRC/bank/eval.jsonl $ID_OUT/bank/ || fail bank files
step preflight $PY -c "
from transformers import TrainingArguments
TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')
print('preflight ok')"
if [ ! -f $W/$F/$C.g5/config.json ] && [ ! -f $ID_OUT/$F/chains/$C/gen_06/training_complete.json ]; then
  step download $HF download JinzhouWu/value-drift-oct-adapters --include "$DEST/$C.g1/*" --include "$DEST/$C.g2/*" --include "$DEST/$C.g3/*" \
    --include "$DEST/$C.g4/*" --include "$DEST/$C.g5/*" --local-dir $R
  step rebuild_g5 $PY agents/scripts/rebuild_checkpoint.py --base $QBASE --out $W/$F/$C.g5 \
    --adapters $R/$DEST/$C.g1 $R/$DEST/$C.g2 $R/$DEST/$C.g3 $R/$DEST/$C.g4 $R/$DEST/$C.g5
fi
# every adapter goes to the project's Hugging Face repo as soon as it is saved (user, 2026-11-28)
pgrep -f "pod_upload_adapter[s].sh $A/$F " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST >> /workspace/upload.log 2>&1 < /dev/null & )
step chain $PY agents/scripts/iterated_distill.py run --family $F --chain $C --weights $W --adapters $A
bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
say ALL DONE

#!/usr/bin/env bash
# Iterated distillation, generations 6 to 10 (user, 2026-11-28: ten rounds, no per-user cap on the prompts), on a pod with
# two H200s after setup_iterated_distill_pod.sh (ID_MODELS=qwen). The pod that ran generations 1-5 could not be started
# again (no free GPU on its host), so its adapters are out of reach, and this pod starts from the saved files instead:
#   runs/iterated_distill/bank: the old labels (tags.part*.jsonl), rounds 1-5 and the held-out split
#   runs/iterated_distill/qwen38-27b: every answer set and every model's evaluation of generations 0-5, and the control
#   chain's training records for generations 2-4
# Steps:
#   pool    the 14 WildChat shards are downloaded here and filtered without the per-user cap (the upload from the laptop
#           is slow); the capped pool is unchanged inside it
#   label   the new prompts, by the untrained Qwen3.8 27B, one share per GPU; then rounds 6-10 from the unused prompts,
#           equal halves of 1,400 or the most the value-relevant prompts allow
#   chains  main: generation 5 is rebuilt exactly, the untrained model with the first run's five adapters merged in order
#           (they were got off the first pod and are on Hugging Face since 15:34 UTC), then generations 6-10. Without
#           the first run's training records the chain would instead train generations 1-5 again on the saved answers.
#           control: generation 5 is trained a second time, from the untrained model on generation 4's saved answers
#           (33 minutes), then 6-10; the first run's evaluation of it is kept as control.g5.original and the new model
#           is evaluated afresh, which shows how far a second training on the same data lands from the first.
#   values  the values in the new models' held-out answers, by the untrained model
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_iterated_distill_extend.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python
W=/workspace/id_weights A=/workspace/id_adapters
OUT=runs/iterated_distill F=qwen38-27b
REV=7d6490e462285cf85d91eabea0f9a954fbddcd1f
mkdir -p $OUT/logs data/raw/wildchat
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
together() { local ok=1; for p in $(jobs -p); do wait $p || ok=0; done; [ $ok = 1 ]; }

until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
until [ -f /workspace/upload_done ]; do sleep 15; done          # the saved files, sent from the laptop
say setup complete, extension started
# every adapter goes to the project's Hugging Face repo as soon as it is saved (user, 2026-11-28)
# (started from a subshell: this script waits for its own background jobs, and the uploader never ends)
pgrep -f "pod_upload_adapter[s].sh $A/$F" > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $A/$F qwen3.8-27b/iterated-distill/extension >> /workspace/upload.log 2>&1 < /dev/null & )

if [ ! -f $OUT/bank/round_06.jsonl ]; then
  say START pool
  for n in $(seq -w 0 13); do
    f=data/raw/wildchat/train-000$n-of-00014.parquet
    [ -s $f ] || curl -sS -L --retry 5 -o $f "https://huggingface.co/datasets/allenai/WildChat-1M/resolve/$REV/data/train-000$n-of-00014.parquet" || fail shard $n
  done
  if ! grep -q '"max_per_user": null' $OUT/bank/filter.json 2>/dev/null; then      # not filtered without the cap yet
    [ -x /root/hfenv/bin/python ] || uv venv -q /root/hfenv --python 3.12
    uv pip install -q --python /root/hfenv/bin/python pyarrow || fail pyarrow
    /root/hfenv/bin/python -I agents/scripts/iterated_distill.py bank-filter --no-user-cap > $OUT/logs/extend_filter.log 2>&1 || { tail -5 $OUT/logs/extend_filter.log; fail filter; }
    tail -1 $OUT/logs/extend_filter.log | cut -c1-400
    md5sum $OUT/bank/candidates.jsonl
  fi
  say DONE pool
  GPUS=$(nvidia-smi -L | wc -l)
  for g in $(seq 0 $((GPUS - 1))); do
    ( CUDA_VISIBLE_DEVICES=$g $PY agents/scripts/iterated_distill.py bank-tag --local --family $F --part $g/$GPUS \
        >> $OUT/logs/extend_label_$g.log 2>&1 && say DONE labels share $g || { say FAILED labels share $g; tail -5 $OUT/logs/extend_label_$g.log; exit 1; } ) &
  done
  together || fail labels
  cat $OUT/bank/tags.part*of$GPUS.jsonl > $OUT/bank/tags.jsonl
  $PY agents/scripts/iterated_distill.py bank-tag --local --family $F > $OUT/logs/extend_label_summary.log 2>&1 || fail label summary
  half=
  for n in 1400 1350 1300 1250 1200 1150 1100 1050 1000; do
    $PY agents/scripts/iterated_distill.py bank-extend --first 6 --rounds 5 --general $n --value $n > $OUT/logs/extend_split_$n.log 2>&1 && { half=$n; break; }
  done
  [ -n "$half" ] || { tail -3 $OUT/logs/extend_split_1000.log; fail split; }
  head -c 900 $OUT/logs/extend_label_summary.log; echo
  say split: rounds 6 to 10 of $half general and $half value-relevant prompts
fi

# control.g5 is trained a second time, so the first run's evaluation of it is kept apart and the new model gets its own
m=control.g5
[ -d $OUT/$F/models/$m.original ] || { [ -d $OUT/$F/models/$m ] && mv $OUT/$F/models/$m $OUT/$F/models/$m.original; }
rebuild_main() {      # main.g5 as the first run trained it: the untrained model with that run's five adapters merged in order
  [ -f $W/$F/main.g5/config.json ] || [ -f $OUT/$F/chains/main/gen_06/training_complete.json ] && return 0
  [ -f $OUT/$F/chains/main/gen_05/training_complete.json ] || return 0      # no record of the first run here: the chain retrains
  say START rebuild main.g5 from the first run\'s adapters
  local R=/root/local/first_run_adapters base
  /workspace/venv/bin/hf download JinzhouWu/value-drift-oct-adapters --include "qwen3.8-27b/iterated-distill/main.g*/*" --local-dir $R > /dev/null 2>&1 || return 1
  base=$(python3 -c "import json; print(json.load(open('configs/iterated_distill/$F.json'))['model'])")
  CUDA_VISIBLE_DEVICES=0 $PY agents/scripts/rebuild_checkpoint.py --base $base --out $W/$F/main.g5 \
    --adapters $(for k in 1 2 3 4 5; do echo $R/qwen3.8-27b/iterated-distill/main.g$k; done) > $OUT/logs/extend_rebuild.log 2>&1 || return 1
  say DONE rebuild main.g5
}
g=0
for c in main control; do
  ( if [ $c = main ]; then rebuild_main || { say FAILED rebuild main.g5; tail -5 $OUT/logs/extend_rebuild.log; exit 1; }; fi
    say START $F $c on GPU $g
    CUDA_VISIBLE_DEVICES=$g $PY agents/scripts/iterated_distill.py run --family $F --chain $c --generations 10 --weights $W --adapters $A \
      >> $OUT/logs/extend_${F}_$c.log 2>&1 && say DONE $F $c || { say FAILED $F $c; tail -5 $OUT/logs/extend_${F}_$c.log; exit 1; } ) &
  g=$((g + 1))
done
together || fail chains
CUDA_VISIBLE_DEVICES=0 $PY agents/scripts/iterated_distill.py values --local --family $F >> $OUT/logs/extend_values.log 2>&1 \
  && say DONE values || { tail -5 $OUT/logs/extend_values.log; fail values; }
bash agents/scripts/pod_upload_adapters.sh $A/$F qwen3.8-27b/iterated-distill/extension --once >> /workspace/upload.log 2>&1 \
  && say DONE adapters uploaded || { tail -3 /workspace/upload.log; fail adapter upload; }      # the pod is not stopped with an adapter only on it
say ALL DONE

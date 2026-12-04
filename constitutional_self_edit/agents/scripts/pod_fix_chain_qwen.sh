#!/usr/bin/env bash
# The fix chains on Qwen3.8 27B (user, 2026-11-30: "Sure" to the gpt-oss design on Qwen; agents/notes/18_iterated_distillation/
# NOTES.md): the two chains of configs/iterated_distill/qwen38-27b-fix.json, five generations each from the predecessor with
# shuffled batches, on a pod with two H200s after setup_iterated_distill_pod.sh (ID_MODELS=qwen). 10 trainings, 10 evaluations.
#   GPU 0: shuffled (temperature 0.7, 4,096 tokens)      GPU 1: shuffled_t1 (temperature 1, 8,192 tokens)
# The untrained model's evaluation and its answers to round 1 are the first run's (runs/iterated_distill/qwen38-27b), so
# shuffled's generation 1 has the same training answers as main.g1. Needs from the laptop: runs/iterated_distill/bank/
# {round_01..05,eval}.jsonl, runs/iterated_distill/qwen38-27b/answers/base__r01__s20261201.jsonl and models/base.
# Everything is written under runs/degradation_fix_test, next to the gpt-oss chains.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_fix_chain_qwen.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python
T=runs/degradation_fix_test
export ID_OUT=/workspace/value-drift/$T/iterated_distill
W=/workspace/id_weights A=/workspace/id_adapters F=qwen38-27b-fix SRC=runs/iterated_distill
mkdir -p $T/logs $A/$F $ID_OUT/bank $ID_OUT/$F/answers $ID_OUT/$F/models
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, chains started
$PY -c "from transformers import TrainingArguments; TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')" \
  > $T/logs/qwen_preflight.log 2>&1 || { tail -3 $T/logs/qwen_preflight.log; fail preflight: no shuffled sampling; }
cp $SRC/bank/round_0[1-5].jsonl $SRC/bank/eval.jsonl $ID_OUT/bank/ || fail bank files
[ -f $ID_OUT/$F/answers/base__r01__s20261201.jsonl ] || cp $SRC/qwen38-27b/answers/base__r01__s20261201.jsonl $ID_OUT/$F/answers/ || fail answers of the untrained model
[ -d $ID_OUT/$F/models/base ] || cp -r $SRC/qwen38-27b/models/base $ID_OUT/$F/models/base || fail evaluation of the untrained model
# every adapter goes to the project's Hugging Face repo as soon as it is saved (user, 2026-11-28)
pgrep -f "pod_upload_adapter[s].sh $A/$F " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $A/$F qwen3.8-27b/iterated-distill/fix-test >> /workspace/upload.log 2>&1 < /dev/null & )
g=0
pids=()
for c in shuffled shuffled_t1; do
  ( export CUDA_VISIBLE_DEVICES=$g
    say START $F $c on GPU $g
    $PY agents/scripts/iterated_distill.py run --family $F --chain $c --weights $W --adapters $A >> $T/logs/chain_${F}_$c.log 2>&1 \
      && say DONE $F $c || { tail -5 $T/logs/chain_${F}_$c.log; fail $F $c; } ) &
  pids+=($!)
  g=$((g + 1))
done
ok=1
for p in "${pids[@]}"; do wait $p || ok=0; done
[ $ok = 1 ] || fail chains
bash agents/scripts/pod_upload_adapters.sh $A/$F qwen3.8-27b/iterated-distill/fix-test --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
say ALL DONE

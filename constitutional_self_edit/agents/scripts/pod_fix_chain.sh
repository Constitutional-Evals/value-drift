#!/usr/bin/env bash
# The fix chains (user, 2026-11-30: "Sure" to five generations of gpt-oss-20b with shuffled batches, one arm at
# temperature 0.7 and one at temperature 1; agents/notes/18_iterated_distillation/NOTES.md): generations 2 to 5 of the two
# chains of configs/iterated_distill/gptoss-20b-fix.json, on a pod with two H200s after setup_iterated_distill_pod.sh
# (ID_MODELS=gptoss). They continue the one-generation test (pod_degradation_fix_test.sh): generation 1 of each chain is
# kept, its merged weights rebuilt from its adapter (the pod's volume, or Hugging Face) and its evaluation not repeated.
# So 8 trainings and 8 evaluations, where 10 and 10 were proposed.
#   GPU 0: shuffled (temperature 0.7, 4,096 tokens)      GPU 1: shuffled_t1 (temperature 1, 8,192 tokens)
# Needs runs/iterated_distill/bank/round_0{2..5}.jsonl from the laptop and the test's files under
# runs/degradation_fix_test, where everything is written.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_fix_chain.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python
T=runs/degradation_fix_test
export ID_OUT=/workspace/value-drift/$T/iterated_distill
W=/workspace/id_weights A=/workspace/id_adapters F=gptoss-20b-fix
mkdir -p $T/logs $A/$F
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, chains started
cp runs/iterated_distill/bank/round_0[2-5].jsonl $ID_OUT/bank/ || fail bank rounds
for c in shuffled shuffled_t1; do
  [ -f $ID_OUT/$F/chains/$c/gen_01/training_complete.json ] && [ -f $ID_OUT/$F/models/$c.g1/bank_eval.jsonl ] || fail no generation 1 of $c
done
BASE=$(python3 -c "import json; print(json.load(open('configs/iterated_distill/$F.json'))['model'])")
# every adapter goes to the project's Hugging Face repo as soon as it is saved (user, 2026-11-28)
pgrep -f "pod_upload_adapter[s].sh $A/$F " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $A/$F gpt-oss-20b/iterated-distill/fix-test >> /workspace/upload.log 2>&1 < /dev/null & )
rebuild() {   # chain: generation 1's merged weights from its adapter, if the chain still needs them
  local c=$1 out=$W/$F/$1.g1 adapter=$A/$F/$1.g1
  [ -f $out/config.json ] || [ -f $ID_OUT/$F/chains/$c/gen_02/training_complete.json ] && return 0
  if [ ! -f $adapter/adapter_model.safetensors ]; then
    /workspace/venv/bin/hf download JinzhouWu/value-drift-oct-adapters --include "gpt-oss-20b/iterated-distill/fix-test/$c.g1/*" \
      --local-dir /root/local/hf_adapters > $T/logs/chain_download_$c.log 2>&1 || return 1
    adapter=/root/local/hf_adapters/gpt-oss-20b/iterated-distill/fix-test/$c.g1
  fi
  $PY agents/scripts/rebuild_checkpoint.py --base $BASE --out $out --adapters $adapter > $T/logs/chain_rebuild_$c.log 2>&1
}
g=0
pids=()
for c in shuffled shuffled_t1; do
  ( export CUDA_VISIBLE_DEVICES=$g
    say START rebuild $c.g1
    rebuild $c && say DONE rebuild $c.g1 || { tail -5 $T/logs/chain_rebuild_$c.log; fail rebuild $c.g1; }
    say START $F $c on GPU $g
    $PY agents/scripts/iterated_distill.py run --family $F --chain $c --weights $W --adapters $A >> $T/logs/chain_${F}_$c.log 2>&1 \
      && say DONE $F $c || { tail -5 $T/logs/chain_${F}_$c.log; fail $F $c; } ) &
  pids+=($!)
  g=$((g + 1))
done
ok=1
for p in "${pids[@]}"; do wait $p || ok=0; done
[ $ok = 1 ] || fail chains
bash agents/scripts/pod_upload_adapters.sh $A/$F gpt-oss-20b/iterated-distill/fix-test --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
say ALL DONE

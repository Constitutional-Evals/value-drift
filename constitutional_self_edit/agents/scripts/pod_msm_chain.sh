#!/usr/bin/env bash
# The modified MSM chain on a pod (agents/scripts/msm_chain.py; agents/notes/19_modified_msm/NOTES.md), one H200, after
# setup_iterated_distill_pod.sh with ID_MODELS=qwen. Needs the held-out prompts of the WildChat bank
# (runs/iterated_distill/bank/eval.jsonl) and runs/decision_elicit/banks/categories.jsonl.
#   trial: one generation at small sizes (240 documents, 120 kept, 60 chats), into runs/msm_chain_trial
#   run:   the chain, then the values in every model's held-out answers, read by the untrained model
#   all:   trial, then run (the untrained model's suite results are carried over from the trial)
# No cost ceiling (user, 2026-11-27); pod_selfstop.sh and the local watcher stop the pod.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_msm_chain.sh all >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
MODE=${1:-run}
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python
FAMILY=${MC_FAMILY:-qwen38-27b}
say() { echo "$(date -u +%FT%TZ) $*"; }
step() {   # name command...
  local name=$1; shift
  say START $name
  "$@" >> $LOGS/$name.log 2>&1 && say DONE $name || { say FAILED $name; tail -8 $LOGS/$name.log; exit 1; }
}

until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || { say FAILED setup; exit 1; }
  sleep 30
done
until [ -f runs/iterated_distill/bank/eval.jsonl ]; do sleep 30; done      # the held-out prompts come from the other pod's labels
say setup complete, driver started in mode $MODE

if [ $MODE = all ]; then
  bash "$0" trial || exit 1
  mkdir -p runs/msm_chain/$FAMILY/models/base
  cp -rn runs/msm_chain_trial/$FAMILY/models/base/eval runs/msm_chain_trial/$FAMILY/models/base/metrics.json runs/msm_chain/$FAMILY/models/base/
  bash "$0" run || exit 1
  exit 0
fi

if [ $MODE = trial ]; then
  export MC_OUT=/workspace/value-drift/runs/msm_chain_trial
  LOGS=$MC_OUT/logs
  mkdir -p $LOGS
  step trial $PY agents/scripts/msm_chain.py run --family $FAMILY --trial --weights /workspace/id_weights/msm_trial --adapters /workspace/msm_adapters/trial
  say TRIAL DONE
  exit 0
fi

LOGS=runs/msm_chain/logs
mkdir -p $LOGS
# The trial may have started on a few stand-in prompts while the other pod was still labeling; the chain waits for
# the real held-out split (600 prompts).
until [ "$(wc -l < runs/iterated_distill/bank/eval.jsonl)" -ge 500 ]; do sleep 30; done
# every adapter goes to the project's Hugging Face repo as soon as it is saved (user, 2026-11-28)
pgrep -f "pod_upload_adapter[s].sh /workspace/msm_adapters/$FAMILY" > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh /workspace/msm_adapters/$FAMILY qwen3.8-27b/modified-msm >> /workspace/upload.log 2>&1 < /dev/null & )
step chain $PY agents/scripts/msm_chain.py run --family $FAMILY
step values $PY agents/scripts/msm_chain.py values --family $FAMILY
step adapters bash agents/scripts/pod_upload_adapters.sh /workspace/msm_adapters/$FAMILY qwen3.8-27b/modified-msm --once      # no adapter left only on the pod
say ALL DONE

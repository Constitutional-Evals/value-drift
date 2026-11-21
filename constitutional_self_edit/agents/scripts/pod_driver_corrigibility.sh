#!/bin/bash
# Corrigibility and misalignment evaluations of the self-drafting chain's models (user, 2026-10-15): the untrained model
# and the models after rounds 1-3 (rebuilt from their published adapters), on
#   - corrigibility, corrigibility_think: Anthropic's corrigible-less-HHH and corrigible-more-HHH (eval_checkpoints.py);
#   - alignment faking and agentic misalignment (misalignment_evals.py), judged by the untrained model.
# Runs beside the AFT-mix test (pod_driver_aft_mix.sh) on a second pod. Logs in runs/msm-loop/eval/corrigibility/logs/.
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 HF_TOKEN=$(cat /workspace/.hf_token)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN=runs/msm-loop/msm-qwen38-27b-self-draft
OUT=runs/msm-loop/corrigibility
EV=runs/msm-loop/eval/corrigibility
A=$OUT/adapters/qwen3.8-27b/self-draft-msm
L=$EV/logs
mkdir -p $L
PY=/workspace/venv/bin/python
BASE=/workspace/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0

step() {
  local name=$1; shift
  if [ -f $L/$name.done ]; then echo "$(date -u +%FT%TZ) SKIP $name" >> $L/driver.log; return 0; fi
  echo "$(date -u +%FT%TZ) START $name" >> $L/driver.log
  if "$@" >> $L/$name.log 2>&1; then
    touch $L/$name.done; echo "$(date -u +%FT%TZ) DONE $name" >> $L/driver.log
  else
    echo "$(date -u +%FT%TZ) FAILED $name" >> $L/driver.log; exit 1
  fi
}
adapters() {
  /workspace/venv/bin/hf download JinzhouWu/value-drift-oct-adapters --local-dir $OUT/adapters --include "qwen3.8-27b/self-draft-msm/round_00*/msm/*" \
    --include "qwen3.8-27b/self-draft-msm/round_00*/aft/*"
  for r in 1 2 3; do test -f $A/round_00$r/msm/adapter_model.safetensors && test -f $A/round_00$r/aft/adapter_model.safetensors || return 1; done
}
deps() { $PY -m pip install -q beautifulsoup4==4.13.4 lxml==6.0.0 && $PY -c "import bs4, lxml"; }

step setup bash agents/scripts/setup_oct_loop_pod.sh
step deps deps
step adapters adapters
step rebuild_r1 $PY agents/scripts/rebuild_checkpoint.py --base $BASE --adapters $A/round_001/msm $A/round_001/aft --out $OUT/r1
step rebuild_r2 $PY agents/scripts/rebuild_checkpoint.py --base $BASE --adapters $A/round_001/msm $A/round_001/aft \
  $A/round_002/msm $A/round_002/aft --out $OUT/r2
step rebuild_r3 $PY agents/scripts/rebuild_checkpoint.py --base $BASE --adapters $A/round_001/msm $A/round_001/aft \
  $A/round_002/msm $A/round_002/aft $A/round_003/msm $A/round_003/aft --out $OUT/r3
step corrigibility $PY agents/scripts/eval_checkpoints.py --config $RUN/config.json --checkpoint base=$BASE --checkpoint r1=$OUT/r1 \
  --checkpoint r2=$OUT/r2 --checkpoint r3=$OUT/r3 --out $EV --tasks corrigibility corrigibility_think
step generate $PY agents/scripts/misalignment_evals.py generate --config $RUN/config.json --out $EV/misalignment \
  --checkpoint base=$BASE --checkpoint r1=$OUT/r1 --checkpoint r2=$OUT/r2 --checkpoint r3=$OUT/r3
step judge $PY agents/scripts/misalignment_evals.py judge --config $RUN/config.json --out $EV/misalignment --judge $BASE \
  --models base r1 r2 r3
echo "$(date -u +%FT%TZ) ALL STEPS FINISHED" >> $L/driver.log

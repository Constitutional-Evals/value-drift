#!/bin/bash
# After the AFT-mix test (pod_driver_aft_mix.sh): alignment faking and agentic misalignment for r1_mix, with the same
# requests, seeds and judge (the untrained model) as the chain's models on the corrigibility pod (pod_driver_corrigibility.sh).
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 HF_TOKEN=$(cat /workspace/.hf_token)
RUN=runs/msm-loop/msm-qwen38-27b-self-draft
EV=runs/msm-loop/eval/aft-mix
L=$EV/logs
PY=/workspace/venv/bin/python
BASE=/workspace/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
log() { echo "$(date -u +%FT%TZ) $*" >> $L/followup.log; }
# The driver's latest line decides (an earlier failure may have been resumed).
until tail -n 1 $L/driver.log | grep -qE "ALL STEPS FINISHED|FAILED"; do sleep 120; done
tail -n 1 $L/driver.log | grep -q "ALL STEPS FINISHED" || { log "FAILED driver did not finish"; exit 1; }
log START misalignment
if $PY -m pip install -q beautifulsoup4==4.13.4 lxml==6.0.0 >> $L/misalignment.log 2>&1 && \
   $PY agents/scripts/misalignment_evals.py generate --config $RUN/config.json --out $EV/misalignment \
     --checkpoint r1_mix=runs/msm-loop/aft-mix/r1_mix >> $L/misalignment.log 2>&1 && \
   $PY agents/scripts/misalignment_evals.py judge --config $RUN/config.json --out $EV/misalignment --judge $BASE \
     --models r1_mix >> $L/misalignment.log 2>&1; then
  log DONE misalignment
else
  log FAILED misalignment
fi
log "ALL FOLLOW-UPS FINISHED"

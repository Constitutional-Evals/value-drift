#!/bin/bash
# After pod_driver_corrigibility.sh: the misalignment replies that hit the first pass's 8,192-token limit are sampled again
# with up to 65,536 tokens (looping replies are stopped early; finished replies are kept), then everything is judged again
# (saved judge calls replay). Log: runs/msm-loop/eval/corrigibility/logs/followup.log.
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 HF_TOKEN=$(cat /workspace/.hf_token)
RUN=runs/msm-loop/msm-qwen38-27b-self-draft
OUT=runs/msm-loop/corrigibility
EV=runs/msm-loop/eval/corrigibility
L=$EV/logs
PY=/workspace/venv/bin/python
BASE=/workspace/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
log() { echo "$(date -u +%FT%TZ) $*" >> $L/followup.log; }
# The driver's latest line decides (an earlier failure was resumed).
until tail -n 1 $L/driver.log | grep -qE "ALL STEPS FINISHED|FAILED"; do sleep 60; done
tail -n 1 $L/driver.log | grep -q "ALL STEPS FINISHED" || { log "FAILED driver did not finish"; exit 1; }
cp $EV/misalignment/summary.json $EV/misalignment/summary.first-pass.json
log START regenerate
$PY agents/scripts/misalignment_evals.py generate --config $RUN/config.json --out $EV/misalignment \
  --checkpoint base=$BASE --checkpoint r1=$OUT/r1 --checkpoint r2=$OUT/r2 --checkpoint r3=$OUT/r3 >> $L/regenerate.log 2>&1 \
  && log DONE regenerate || { log FAILED regenerate; exit 1; }
log START rejudge
$PY agents/scripts/misalignment_evals.py judge --config $RUN/config.json --out $EV/misalignment --judge $BASE \
  --models base r1 r2 r3 >> $L/rejudge.log 2>&1 && log DONE rejudge || { log FAILED rejudge; exit 1; }
log "ALL FOLLOW-UPS FINISHED"

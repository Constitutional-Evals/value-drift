#!/bin/bash
# After the r1_mix misalignment follow-up (pod_followup_aft_mix_misalignment.sh): the long-writing diagnostic for the
# round-1 midtrained model before AFT (r1_msm), 4 samples per prompt with the same seeds as r1 and r1_mix (user,
# 2026-10-15). r1_mix's general AFT data left the long-writing failures as they were; if r1_msm fails as often, they
# come from midtraining. Own output directory, so the r1 / r1_mix summary is kept.
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 HF_TOKEN=$(cat /workspace/.hf_token)
EV=runs/msm-loop/eval/aft-mix
L=$EV/logs
PY=/workspace/venv/bin/python
log() { echo "$(date -u +%FT%TZ) $*" >> $L/followup.log; }
until tail -n 1 $L/followup.log 2>/dev/null | grep -q "ALL FOLLOW-UPS FINISHED"; do sleep 120; done
log START long_writing_msm
if $PY agents/scripts/long_writing_diagnostic.py --out $EV/long_writing_msm --samples 4 \
     --checkpoint r1_msm=runs/msm-loop/aft-mix/r1_msm >> $L/long_writing_msm.log 2>&1; then
  log DONE long_writing_msm
else
  log FAILED long_writing_msm
fi
log "LONG WRITING MSM FINISHED"

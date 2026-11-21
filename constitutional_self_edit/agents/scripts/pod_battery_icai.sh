#!/usr/bin/env bash
# The behavioral battery for the elicitation study's finalists (agents/scripts/icai_explore.py battery): base with each
# constitution on the animal evals (the two animal targets) or AI risk (the general target). One method per family,
# plus the references: base alone, the training constitution, the self-draft. Starts after pod_score_icai.sh has
# restarted the replicas, and runs alongside scoring.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_battery_icai.sh > /workspace/battery.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PATH=/workspace/venv-vllm/bin:$PATH
export ICAI_CACHE=/root/icai/cache.sqlite ICAI_BASE_PORTS=8100,8104,8104,8104,8104,8105
PY=/workspace/venv-vllm/bin/python
say() { echo "$(date -u +%FT%TZ) $*"; }
ARMS="(none),training_C001,self_draft_C002,judge_icai_10_you,diff_icai_10_you,gist_diff_icai_abs_10_you,summary_diff_10,C001_plus_summary_deviation_10"

say start
pids=()
for t in msm_general_r1 msm_animal_r1 oct_animal_r1; do
  $PY agents/scripts/icai_explore.py battery --models $t --arms "$ARMS" > runs/icai/logs/battery_$t.log 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait $p || say "battery process $p failed"; done
say BATTERY DONE

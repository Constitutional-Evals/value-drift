#!/usr/bin/env bash
# Iteration 4 of the elicitation study (agents/notes/14_icai/NOTES.md): after the revise_summary / revise_pairs elicit
# processes (started by hand, 2026-11-03), KL for every new constitution (score keeps the arms already scored) and the
# battery for the two selected revisions per target, all in parallel.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_iter4_icai.sh > /workspace/iter4.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PATH=/workspace/venv-vllm/bin:$PATH
export ICAI_CACHE=/root/icai/cache.sqlite ICAI_BASE_PORTS=8100,8104,8104,8104,8104,8105
PY=/workspace/venv-vllm/bin/python
L=runs/icai/logs
say() { echo "$(date -u +%FT%TZ) $*"; }

while pgrep -f "icai_explore.py elicit" > /dev/null; do sleep 30; done
say elicit finished
pids=()
for t in msm_general_r1 msm_animal_r1 oct_animal_r1; do
  $PY agents/scripts/icai_explore.py score --models $t >> $L/score_$t.log 2>&1 & pids+=($!)
  for a in revise_summary revise_pairs; do
    $PY agents/scripts/icai_explore.py battery --models $t --arms $a > $L/battery_${t}_$a.log 2>&1 & pids+=($!)
  done
done
for p in "${pids[@]}"; do wait $p || say "process $p failed"; done
$PY -c "import sqlite3; s = sqlite3.connect('$ICAI_CACHE'); d = sqlite3.connect('runs/icai/cache.sqlite'); s.backup(d)"
say ITER4 DONE

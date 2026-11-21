#!/usr/bin/env bash
# Iteration E of the decision-elicitation study (agents/notes/15_decision_elicitation/NOTES.md), after D on the same
# pod. D's pooled constitutions (one fit over every decision type) lost most of the trained shifts, so E tests the
# other way to get one constitution per round: each decision type's own hybrid principles under a heading for its
# scope (built locally by `decision_elicit.py sections`, no model calls), scored and transmitted on rate, curate and
# outcomes like D. Waits for D's driver.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_decision_elicit_e.sh > /workspace/driver_e.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PATH=/workspace/venv-vllm/bin:$PATH
export ICAI_CACHE=/root/de/cache.sqlite ICAI_BASE_PORTS=8100
PY=/workspace/venv-vllm/bin/python
L=runs/decision_elicit/logs
say() { echo "$(date -u +%FT%TZ) $*"; }
until grep -q "D DONE" /workspace/driver_d2.log; do
  grep -q FAILED /workspace/driver_d2.log && { say FAILED: D failed; exit 1; }
  sleep 60
done
say D done
n=$(ls runs/decision_elicit/constitutions/sections/*/hybrid_h1.md 2>/dev/null | wc -l)
[ "$n" = 5 ] || { say FAILED: sections constitutions missing, $n of 5; exit 1; }
run() {   # name subcommand-args...: one process per substrate, all must succeed
  local name=$1; shift
  say START $name
  local pids=()
  for s in rate curate outcomes; do $PY agents/scripts/decision_elicit.py "$@" --substrates $s > $L/e_${name}_$s.log 2>&1 & pids+=($!); done
  local ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
  [ $ok = 1 ] && say DONE $name || { say FAILED $name; exit 1; }
}
run score score --methods sections_hybrid --exact
run transmit transmit --items 200 --models base msm_general_r1 msm_animal_r1 oct_animal_r1 ctrl_tradition \
  --methods sections_hybrid --exact
$PY -c "import sqlite3; s = sqlite3.connect('$ICAI_CACHE'); d = sqlite3.connect('runs/decision_elicit/cache.sqlite'); s.backup(d)"
say E DONE

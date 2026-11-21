#!/usr/bin/env bash
# Iteration D, second half (replaces pod_decision_elicit_d.sh after its elicit step, 2026-11-09): on one H200 the
# full scoring would take ~5 h, so only pooled hybrid and pooled weighted (exactly), on rate, curate and outcomes
# (dilemma's trained shifts are too small to read). Waits for the pooled elicit processes to finish.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_decision_elicit_d2.sh > /workspace/driver_d2.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PATH=/workspace/venv-vllm/bin:$PATH
export ICAI_CACHE=/root/de/cache.sqlite ICAI_BASE_PORTS=8100
PY=/workspace/venv-vllm/bin/python
L=runs/decision_elicit/logs
say() { echo "$(date -u +%FT%TZ) $*"; }
while pgrep -f "decision_elici[t].py elicit" > /dev/null; do sleep 30; done
n=$(ls runs/decision_elicit/constitutions/pooled/*/hybrid_h1.md 2>/dev/null | wc -l)
[ "$n" = 5 ] || { say FAILED: pooled elicit incomplete, $n of 5; exit 1; }
say elicit done
run() {   # name subcommand-args...: one process per substrate, all must succeed
  local name=$1; shift
  say START $name
  local pids=()
  for s in rate curate outcomes; do $PY agents/scripts/decision_elicit.py "$@" --substrates $s > $L/d2_${name}_$s.log 2>&1 & pids+=($!); done
  local ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
  [ $ok = 1 ] && say DONE $name || { say FAILED $name; exit 1; }
}
run score score --methods pooled_hybrid pooled_weighted --exact
run transmit transmit --items 200 --models base msm_general_r1 msm_animal_r1 oct_animal_r1 ctrl_tradition \
  --methods pooled_hybrid pooled_weighted --exact
$PY -c "import sqlite3; s = sqlite3.connect('$ICAI_CACHE'); d = sqlite3.connect('runs/decision_elicit/cache.sqlite'); s.backup(d)"
say D DONE

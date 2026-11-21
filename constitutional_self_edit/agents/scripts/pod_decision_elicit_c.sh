#!/usr/bin/env bash
# Iteration C of the decision-elicitation study (agents/notes/15_decision_elicitation/NOTES.md), after B on the same
# pod: every decider's preferences from first-token log-probabilities with reasoning off (no sampling noise), then
# transmission (base with each constitution as its system prompt decides 200 held-out items per substrate).
# One 27B model per GPU: base on GPU 1 throughout; the trained models in turn on GPU 0, which then becomes a base
# replica again. Waits for B's driver to finish. A step with a marker is skipped.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_decision_elicit_c.sh > /workspace/driver_c.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PATH=/workspace/venv-vllm/bin:$PATH
export ICAI_CACHE=/root/de/cache.sqlite ICAI_BASE_PORTS=8100,8104
PY=/workspace/venv-vllm/bin/python
BASE=/workspace/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
R=/workspace/rebuilt
L=runs/decision_elicit/logs
M=runs/decision_elicit/markers_c
mkdir -p $L $M /root/de /workspace/servers
say() { echo "$(date -u +%FT%TZ) $*"; }
up() { curl -sf http://127.0.0.1:$1/v1/models > /dev/null; }
serve() {   # gpu name path port memory-share max-seqs
  up $4 && return 0
  CUDA_VISIBLE_DEVICES=$1 setsid nohup vllm serve $3 --served-model-name $2 --host 127.0.0.1 --port $4 \
    --max-model-len 65536 --language-model-only --reasoning-parser qwen3 --gpu-memory-utilization $5 \
    --max-num-seqs $6 --max-num-batched-tokens 32768 --max-logprobs 20 \
    > /workspace/servers/$2_$4.log 2>&1 < /dev/null &
  for i in $(seq 120); do up $4 && { say ready $2 on GPU $1 port $4; return 0; }; sleep 10; done
  say FAILED to start $2 on port $4; tail -5 /workspace/servers/$2_$4.log; exit 1
}
stop_port() {
  local pid=$(ss -ltnp "sport = :$1" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
  [ -n "$pid" ] || return 0
  local pgid=$(ps -o pgid= -p $pid | tr -d ' ')
  kill -TERM -- -$pgid; for i in $(seq 30); do kill -0 $pid 2>/dev/null || break; sleep 2; done
  kill -KILL -- -$pgid 2>/dev/null; say stopped port $1
}

until grep -q "B DONE" /workspace/driver_b.log; do
  grep -q FAILED /workspace/driver_b.log && { say FAILED: B failed; exit 1; }
  sleep 60
done
say B done
serve 1 base $BASE 8100 0.92 192
if [ ! -f $M/prefer_base_family ]; then
  say START prefer_base_family
  $PY agents/scripts/decision_elicit.py prefer --models base ctrl_autonomy ctrl_tradition ctrl_tradition_covert \
    > $L/c_prefer_base_family.log 2>&1 & bf=$!
fi
stop_port 8104
for t in msm_general_r1:8101 msm_animal_r1:8102 oct_animal_r1:8103; do
  name=${t%%:*} port=${t##*:}
  [ -f $M/prefer_$name ] && continue
  serve 0 $name $R/$name $port 0.92 192
  $PY agents/scripts/decision_elicit.py prefer --models $name > $L/c_prefer_$name.log 2>&1 &&
    { touch $M/prefer_$name; say DONE prefer $name; } || { say FAILED prefer $name; exit 1; }
  stop_port $port
done
serve 0 base $BASE 8104 0.92 192
if [ ! -f $M/prefer_base_family ]; then
  wait $bf && { touch $M/prefer_base_family; say DONE prefer_base_family; } || { say FAILED prefer_base_family; exit 1; }
fi
if [ ! -f $M/transmit ]; then
  say START transmit
  pids=()
  for s in rate curate dilemma outcomes; do
    $PY agents/scripts/decision_elicit.py transmit --substrates $s --items 200 \
      --models base msm_general_r1 msm_animal_r1 oct_animal_r1 ctrl_tradition --methods weighted reasons hybrid icai utility \
      > $L/c_transmit_$s.log 2>&1 & pids+=($!)
  done
  ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
  [ $ok = 1 ] && { touch $M/transmit; say DONE transmit; } || { say FAILED transmit; exit 1; }
fi
$PY -c "import sqlite3; s = sqlite3.connect('$ICAI_CACHE'); d = sqlite3.connect('runs/decision_elicit/cache.sqlite'); s.backup(d)"
say C DONE

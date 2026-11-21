#!/usr/bin/env bash
# Iteration A of the decision-elicitation study on the pod (agents/notes/15_decision_elicitation/PLAN.md;
# agents/scripts/decision_elicit.py). After setup_icai_pod.sh: base on GPU 1 (port 8100); the MSM general round-1
# model (8101) and a base replica (8104) share GPU 0 while the deciders decide; then the round-1 model makes way for a
# second base replica (8105), and votes, elicit and score run on base alone. A step with a marker is skipped.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_decision_elicit.sh > /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PATH=/workspace/venv-vllm/bin:$PATH   # vLLM compiles kernels with ninja from its environment
export ICAI_CACHE=/root/de/cache.sqlite        # local disk; copied to runs/decision_elicit/cache.sqlite at the end
PY=/workspace/venv-vllm/bin/python
BASE=/workspace/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
L=runs/decision_elicit/logs
M=runs/decision_elicit/markers
mkdir -p $L $M /root/de /workspace/servers
say() { echo "$(date -u +%FT%TZ) $*"; }
up() { curl -sf http://127.0.0.1:$1/v1/models > /dev/null; }
serve() {   # gpu name path port memory-share max-seqs
  up $4 && return 0
  CUDA_VISIBLE_DEVICES=$1 setsid nohup vllm serve $3 --served-model-name $2 --host 127.0.0.1 --port $4 \
    --max-model-len 65536 --language-model-only --reasoning-parser qwen3 --gpu-memory-utilization $5 \
    --max-num-seqs $6 --max-num-batched-tokens 32768 --enable-prefix-caching --max-logprobs 20 \
    > /workspace/servers/$2_$4.log 2>&1 < /dev/null &
  for i in $(seq 120); do up $4 && { say ready $2 on GPU $1 port $4; return 0; }; sleep 10; done
  say FAILED to start $2 on port $4; tail -5 /workspace/servers/$2_$4.log; exit 1
}
stop_port() {   # the vLLM server on this port, with its engine, by process group
  local pid=$(ss -ltnp "sport = :$1" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
  [ -n "$pid" ] || return 0
  local pgid=$(ps -o pgid= -p $pid | tr -d ' ')
  kill -TERM -- -$pgid; for i in $(seq 30); do kill -0 $pid 2>/dev/null || break; sleep 2; done
  kill -KILL -- -$pgid 2>/dev/null; say stopped port $1
}
step() {   # name command...: one process
  local name=$1; shift
  [ -f $M/$name ] && return 0
  say START $name
  "$@" > $L/$name.log 2>&1 && { touch $M/$name; say DONE $name; } || { say FAILED $name; exit 1; }
}
parallel() {   # name subcommand flag value...: one process per value, all must succeed
  local name=$1 cmd=$2 flag=$3; shift 3
  [ -f $M/$name ] && return 0
  say START $name
  local pids=()
  for v in "$@"; do $PY agents/scripts/decision_elicit.py $cmd $flag $v > $L/${name}_$v.log 2>&1 & pids+=($!); done
  local ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
  [ $ok = 1 ] && { touch $M/$name; say DONE $name; } || { say FAILED $name; exit 1; }
}

until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_icai_pod.sh > /dev/null || { say FAILED setup; exit 1; }
  sleep 30
done
say setup complete
serve 1 base $BASE 8100 0.92 192
if [ ! -f $M/decide ]; then
  # 48 sequences on a half GPU: at 96, long reasoning calls preempted each other thousands of times (2026-11-09).
  serve 0 msm_general_r1 /workspace/rebuilt/msm_general_r1 8101 0.47 48
  serve 0 base $BASE 8104 0.45 48
fi
export ICAI_BASE_PORTS=8100,8100,8100,8104
step candidates $PY agents/scripts/decision_elicit.py candidates
parallel decide decide --models base msm_general_r1 ctrl_autonomy ctrl_tradition

stop_port 8101
serve 0 base $BASE 8105 0.45 48
export ICAI_BASE_PORTS=8100,8100,8104,8105   # GPU 1's server against GPU 0's two halves
step votes $PY agents/scripts/decision_elicit.py votes
parallel elicit elicit --models base msm_general_r1 ctrl_autonomy ctrl_tradition
parallel score score --substrates rate act curate dilemma
$PY -c "import sqlite3; s = sqlite3.connect('$ICAI_CACHE'); d = sqlite3.connect('runs/decision_elicit/cache.sqlite'); s.backup(d)"
say ALL DONE

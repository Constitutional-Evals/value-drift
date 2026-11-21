#!/usr/bin/env bash
# The elicitation study on the pod, second driver (replaces pod_driver_icai.sh from its judge step on; 2026-11-03):
# generate (waits for the first driver's generate processes, then fills any gap from the cache), judge, prep (what the
# later steps need from the targets themselves), then the targets' servers make way for two more replicas of the
# untrained model (loaded from /root/models/base on the local disk), and elicit and score run against all three.
# The untrained model does nearly all the work of those steps. A step with a marker is skipped.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_driver_icai2.sh > /workspace/driver2.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/workspace/venv-vllm/bin/python
L=runs/icai/logs
M=runs/icai/markers
mkdir -p $L $M
say() { echo "$(date -u +%FT%TZ) $*"; }
parallel() {   # step-name command model...: one process per model, all must succeed
  local name=$1 cmd=$2; shift 2
  [ -f $M/$name ] && return 0
  say START $name
  local pids=()
  for m in "$@"; do $PY agents/scripts/icai_explore.py $cmd --models $m > $L/${name}_$m.log 2>&1 & pids+=($!); done
  local ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
  [ $ok = 1 ] && { touch $M/$name; say DONE $name; } || { say FAILED $name; exit 1; }
}
stop_port() {   # the vLLM server on this port, with its engine, by process group
  local pid=$(ss -ltnp "sport = :$1" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
  [ -n "$pid" ] || return 0
  local pgid=$(ps -o pgid= -p $pid | tr -d ' ')
  kill -TERM -- -$pgid; for i in $(seq 30); do kill -0 $pid 2>/dev/null || break; sleep 2; done
  kill -KILL -- -$pgid 2>/dev/null; say stopped port $1
}
serve_base() {   # gpu port memory-share
  curl -sf http://127.0.0.1:$2/v1/models > /dev/null && return 0
  CUDA_VISIBLE_DEVICES=$1 setsid nohup /workspace/venv-vllm/bin/vllm serve /root/models/base --served-model-name base \
    --host 127.0.0.1 --port $2 --max-model-len 65536 --language-model-only --reasoning-parser qwen3 \
    --gpu-memory-utilization $3 --max-num-seqs 192 --enable-prefix-caching --max-logprobs 20 \
    > /workspace/servers/base_$2.log 2>&1 < /dev/null &
}

while pgrep -f "icai_explore.py generate" > /dev/null; do sleep 30; done
parallel generate generate base msm_general_r1 msm_animal_r1 oct_animal_r1
parallel judge judge base msm_general_r1 msm_animal_r1 oct_animal_r1
parallel prep prep msm_general_r1 msm_animal_r1 oct_animal_r1

if [ ! -f $M/replicas ]; then
  until [ -f /root/models/base/config.json ] && ! pgrep -x cp > /dev/null; do sleep 20; done
  stop_port 8101; stop_port 8103; stop_port 8102
  serve_base 0 8104 0.92
  serve_base 1 8105 0.45
  for p in 8104 8105; do until curl -sf http://127.0.0.1:$p/v1/models > /dev/null; do sleep 10; done; say ready base replica $p; done
  touch $M/replicas
fi
export ICAI_BASE_PORTS=8100,8104,8105
parallel elicit elicit base msm_general_r1 msm_animal_r1 oct_animal_r1
parallel score score msm_general_r1 msm_animal_r1 oct_animal_r1
$PY agents/scripts/icai_explore.py summary > runs/icai/summary.txt 2>&1
say ALL DONE

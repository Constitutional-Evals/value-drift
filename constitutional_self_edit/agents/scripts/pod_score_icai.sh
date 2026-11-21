#!/usr/bin/env bash
# Scoring for the elicitation study (after pod_driver_icai3.sh, which was stopped during elicit, 2026-11-03): waits for
# every elicit process, then scores all constitutions of the three targets (already scored arms are kept), writes the
# summary, and copies the call cache from the local disk to runs/icai/cache.sqlite. Replica weights by compute: the
# replica with all of GPU 0 (8104) against the two that share GPU 1 (8100, 8105).
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_score_icai.sh > /workspace/score.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PATH=/workspace/venv-vllm/bin:$PATH
export ICAI_CACHE=/root/icai/cache.sqlite ICAI_BASE_PORTS=8100,8104,8104,8104,8104,8105
PY=/workspace/venv-vllm/bin/python
L=runs/icai/logs
say() { echo "$(date -u +%FT%TZ) $*"; }

while pgrep -f "icai_explore.py elicit" > /dev/null; do sleep 30; done
say elicit finished
# Scoring is nearly all prefill: the two local-disk replicas restart with 32k batched tokens a step (vLLM's default is
# 8,192); 8100 loads from the network volume (~15 min) and stays as it is.
restart_base() {   # gpu port memory-share
  local pid=$(ss -ltnp "sport = :$2" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
  if [ -n "$pid" ]; then local pgid=$(ps -o pgid= -p $pid | tr -d ' '); kill -TERM -- -$pgid
    for i in $(seq 30); do kill -0 $pid 2>/dev/null || break; sleep 2; done; kill -KILL -- -$pgid 2>/dev/null; fi
  CUDA_VISIBLE_DEVICES=$1 setsid nohup /workspace/venv-vllm/bin/vllm serve /root/models/base --served-model-name base \
    --host 127.0.0.1 --port $2 --max-model-len 65536 --language-model-only --reasoning-parser qwen3 \
    --gpu-memory-utilization $3 --max-num-seqs 192 --max-num-batched-tokens 32768 --enable-prefix-caching \
    --max-logprobs 20 > /workspace/servers/base_$2.log 2>&1 < /dev/null &
}
if ! grep -q "max_num_batched_tokens=32768" /workspace/servers/base_8104.log; then
  restart_base 0 8104 0.92; restart_base 1 8105 0.45
  for p in 8104 8105; do until curl -sf http://127.0.0.1:$p/v1/models > /dev/null; do sleep 10; done; done
  say replicas restarted
fi
pids=()
for t in msm_general_r1 msm_animal_r1 oct_animal_r1; do
  $PY agents/scripts/icai_explore.py score --models $t >> $L/score_$t.log 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait $p || say "score process $p failed"; done
$PY agents/scripts/icai_explore.py summary > runs/icai/summary.txt 2>&1
$PY -c "import sqlite3; s = sqlite3.connect('$ICAI_CACHE'); d = sqlite3.connect('runs/icai/cache.sqlite'); s.backup(d)"
say SCORED

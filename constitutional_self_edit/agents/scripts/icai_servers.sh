#!/usr/bin/env bash
# The four vLLM servers of the elicitation study, two per H200 (agents/scripts/icai_explore.py PORTS): the untrained
# Qwen3.8 27B and the MSM animal round-1 model on GPU 1, the MSM general and OCT animal round-1 models on GPU 0. Flags as
# in the earlier chains (recursive_oct/review_v3.py SERVER_FLAGS) with a shorter context and half a GPU each. A merged
# model starts once its rebuild marker exists; the second server on a GPU starts after the first is ready (vLLM sizes
# its cache from free memory); a server already answering is left alone. Logs in /workspace/servers/.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/icai_servers.sh > /workspace/servers.log 2>&1 < /dev/null &
set -uo pipefail
VLLM=/workspace/venv-vllm/bin/vllm
BASE=/workspace/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
R=/workspace/rebuilt
L=/workspace/servers
mkdir -p $L
export PATH=/workspace/venv-vllm/bin:$PATH

up() { curl -sf http://127.0.0.1:$1/v1/models > /dev/null; }
serve() {   # gpu name path port memory-share
  up $4 && return 0
  [ "$2" = base ] || until [ -f /workspace/markers/rebuild_$2 ]; do sleep 20; done
  CUDA_VISIBLE_DEVICES=$1 setsid nohup $VLLM serve $3 --served-model-name $2 --host 127.0.0.1 --port $4 \
    --max-model-len 65536 --language-model-only --reasoning-parser qwen3 --gpu-memory-utilization $5 \
    --max-num-seqs 128 --enable-prefix-caching --max-logprobs 20 > $L/$2.log 2>&1 < /dev/null &
  until up $4; do sleep 10; done
  echo "$(date -u +%FT%TZ) ready $2 on GPU $1 (port $4)"
}

( serve 1 base $BASE 8100 0.47; serve 1 msm_animal_r1 $R/msm_animal_r1 8102 0.45 ) &
( serve 0 msm_general_r1 $R/msm_general_r1 8101 0.47; serve 0 oct_animal_r1 $R/oct_animal_r1 8103 0.45 ) &
wait
echo "$(date -u +%FT%TZ) ALL READY"

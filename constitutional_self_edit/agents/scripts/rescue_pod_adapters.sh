#!/usr/bin/env bash
# Gets the adapters off a stopped pod whose host has had no free GPU: tries to start the pod with one GPU every five
# minutes; once it is up, uploads every adapter under a folder of its volume to the project's Hugging Face repo
# (pod_upload_adapters.sh, run on the pod), and stops the pod again, whatever happened. Uses the RunPod key in .env
# through the GraphQL API. Written for ni8nruz91cvlx6 (iterated distillation, generations 1-5), 2026-11-28.
#   bash agents/scripts/rescue_pod_adapters.sh <pod id> <adapters folder on the pod> <path in the repo>
set -uo pipefail
POD=${1:?pod id} DIR=${2:?adapters folder on the pod} DEST=${3:?path in the repo}
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
set -a; . ./.env > /dev/null 2>&1; set +a
KEY="$HOME/.ssh/id_ed25519_runpod"
say() { echo "$(date -u +%FT%TZ) $*"; }
gql() { curl -sS --max-time 60 -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" https://api.runpod.io/graphql -d "$1"; }
started=0
stop() { [ $started = 1 ] && gql "{\"query\":\"mutation { podStop(input:{podId:\\\"$POD\\\"}) { id desiredStatus } }\"}" | grep -q EXITED && say stopped pod $POD; }
trap stop EXIT
for try in $(seq 1 288); do                # a day of tries
  out=$(gql "{\"query\":\"mutation { podResume(input:{podId:\\\"$POD\\\", gpuCount: 1}) { id desiredStatus } }\"}")
  echo "$out" | grep -q '"desiredStatus":"RUNNING"' && { started=1; say pod $POD started at try $try; break; }
  sleep 300
done
[ $started = 1 ] || { say "the pod never started: $(echo "$out" | cut -c1-200)"; exit 1; }
for i in $(seq 1 60); do
  port=$(gql "{\"query\":\"query { pod(input:{podId:\\\"$POD\\\"}) { runtime { ports { ip isIpPublic privatePort publicPort } } } }\"}" | python3 -c "
import json, sys
r = (json.load(sys.stdin)['data']['pod'].get('runtime') or {})
p = [x for x in (r.get('ports') or []) if x['privatePort'] == 22 and x['isIpPublic']]
print(p[0]['ip'], p[0]['publicPort']) if p else None" 2>/dev/null)
  [ -n "$port" ] && break
  sleep 10
done
[ -n "${port:-}" ] || { say no ssh port; exit 1; }
set -- $port; IP=$1 PORT=$2
SSH=(ssh -i "$KEY" -p "$PORT" -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=15 "root@$IP")
for i in $(seq 1 30); do "${SSH[@]}" true 2>/dev/null && break; sleep 10; done
scp -q -i "$KEY" -P "$PORT" -o ConnectTimeout=20 agents/scripts/pod_upload_adapters.sh "root@$IP:/workspace/pod_upload_adapters.sh" || { say could not copy the uploader; exit 1; }
"${SSH[@]}" "[ -x /root/hfenv/bin/hf ] || { uv venv -q /root/hfenv --python 3.12 && uv pip install -q --python /root/hfenv/bin/python 'huggingface_hub[cli]'; }
  find $DIR -name adapter_model.safetensors | sort
  HF_BIN=/root/hfenv/bin/hf bash /workspace/pod_upload_adapters.sh $DIR $DEST --once" && say RESCUED: adapters of $POD uploaded to $DEST || say UPLOAD INCOMPLETE on $POD

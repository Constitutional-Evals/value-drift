#!/usr/bin/env bash
# Runs on a pod next to a driver and stops the pod when a run has ended and nobody collected it, so that a sleeping
# laptop cannot leave GPUs idle: 45 minutes after the driver log shows the done marker, or 2 hours after the driver
# ended without it (a failure nobody fixed). Normally the local watcher (watch_pod.sh) pulls the results and stops
# the pod first. Stopping keeps the volume (/workspace: results, adapters) and loses the local disk (merged weights).
# The pod's own id and key are in the container's environment (not in an SSH session's), hence /proc/1/environ.
#   setsid nohup bash agents/scripts/pod_selfstop.sh 'pod_iterated_distil[l].sh' 'ALL DONE' > /workspace/selfstop.log 2>&1 < /dev/null &
DRIVER=${1:?a pgrep pattern for the driver, bracketed so it cannot match this script}
DONE=${2:-ALL DONE}
LOG=${SELFSTOP_LOG:-/workspace/driver.log}
say() { echo "$(date -u +%FT%TZ) $*"; }
from_init() { tr '\0' '\n' < /proc/1/environ | sed -n "s/^$1=//p"; }
stop() {
  say "stopping the pod: $1"
  RUNPOD_API_KEY=$(from_init RUNPOD_API_KEY) runpodctl stop pod "$(from_init RUNPOD_POD_ID)" && return
  curl -sS --max-time 60 -H "Content-Type: application/json" -H "Authorization: Bearer $(from_init RUNPOD_API_KEY)" \
    https://api.runpod.io/graphql -d "{\"query\":\"mutation { podStop(input:{podId:\\\"$(from_init RUNPOD_POD_ID)\\\"}) { id desiredStatus } }\"}"
}
say "watching $LOG for '$DONE' and the driver '$DRIVER'"
done_at= gone_at=
while sleep 60; do
  now=$(date +%s)
  if grep -q "$DONE" "$LOG" 2>/dev/null; then
    done_at=${done_at:-$now}
    [ $((now - done_at)) -ge 2700 ] && stop "45 minutes after '$DONE'"
  elif [ -f "$LOG" ] && ! pgrep -f "$DRIVER" > /dev/null; then
    gone_at=${gone_at:-$now}
    [ $((now - gone_at)) -ge 7200 ] && stop "2 hours with no driver and no '$DONE'"
  else
    gone_at=
  fi
done

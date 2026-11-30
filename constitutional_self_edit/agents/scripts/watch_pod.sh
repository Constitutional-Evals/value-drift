#!/usr/bin/env bash
# Local watcher for a pod run: polls the driver log every minute; on the done marker it pulls the run's results as one
# tarball and stops the pod; on a failure (a FAILED line, a Traceback in a step log, or the driver gone without the
# marker) it exits with the evidence and leaves the pod running for a fix. Stopping uses the RunPod key in .env.
# Usage (from constitutional_self_edit/):
#   bash agents/scripts/watch_pod.sh <pod-id> <ip> <port> <remote run dir> <local run dir> [done marker] [grace seconds]
# With a grace period, the pod is stopped after the pull only if no decision_elicit process has started on it by then
# (the next iteration's driver has its own watcher).
#   e.g. bash agents/scripts/watch_pod.sh k7x9x5twto2xdk 212.247.220.136 17765 runs/decision_elicit runs/decision_elicit
set -uo pipefail
POD=$1 IP=$2 PORT=$3 REMOTE=$4 LOCAL=$5 DONE=${6:-ALL DONE} GRACE=${7:-0}
LOG=${WATCH_LOG:-/workspace/driver.log}           # the driver's log on the pod
DRIVER=${WATCH_DRIVER:-pod_decision_elici[t].sh}  # a pgrep pattern for the driver (bracketed so it can't match itself)
SSH=(ssh -i "$HOME/.ssh/id_ed25519_runpod" -p "$PORT" -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 "root@$IP")
tmo() { perl -e 'alarm shift; exec @ARGV' "$@"; }   # macOS has no timeout(1)
say() { echo "$(date -u +%FT%TZ) $*"; }
check() {
  tmo 120 "${SSH[@]}" "cd /workspace/value-drift; grep -q '$DONE' $LOG && echo STATE=done && exit 0;
    grep -q FAILED $LOG && echo STATE=failed && tail -5 $LOG && exit 0;
    t=\$(grep -l Traceback $REMOTE/logs/*.log 2>/dev/null | head -3); [ -n \"\$t\" ] && echo STATE=traceback && echo \$t && exit 0;
    pgrep -f '$DRIVER' > /dev/null || { echo STATE=gone; tail -5 $LOG; exit 0; }
    echo STATE=running"
}
while true; do
  out=$(check 2>&1) || { say "ssh failed: $(echo "$out" | tail -1)"; sleep 60; continue; }
  case "$out" in
    *STATE=done*)
      say done, pulling
      for attempt in 1 2 3; do
        tmo 1800 "${SSH[@]}" "cd /workspace/value-drift && tar czf /root/results.tgz $REMOTE" &&
          tmo 1800 scp -i "$HOME/.ssh/id_ed25519_runpod" -P "$PORT" -o ConnectTimeout=20 "root@$IP:/root/results.tgz" "${TMPDIR:-/tmp}/results_$POD.tgz" &&
          mkdir -p "$LOCAL" && tar xzf "${TMPDIR:-/tmp}/results_$POD.tgz" -C "$LOCAL" --strip-components=$(echo "$REMOTE" | tr -cd / | wc -c | awk '{print $1 + 1}') && break
        say pull attempt $attempt failed; sleep 30
      done
      ls "$LOCAL" > /dev/null && say pulled to $LOCAL
      for i in $(seq $(( GRACE / 60 ))); do
        sleep 60
        tmo 60 "${SSH[@]}" "pgrep -f decision_elici[t].py > /dev/null" && { say a new run started, pod left running; exit 0; }
      done
      # runpodctl uses RunPod's REST host, which did not resolve on 2026-11-28; the GraphQL API is the fallback
      (set -a; . ./.env > /dev/null 2>&1; set +a
       runpodctl pod stop "$POD" 2>/dev/null | grep -qv '"error"' ||
         curl -sS --max-time 60 -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" https://api.runpod.io/graphql \
           -d "{\"query\":\"mutation { podStop(input:{podId:\\\"$POD\\\"}) { id desiredStatus } }\"}" | grep -q EXITED) &&
        say stopped pod $POD || say "COULD NOT STOP pod $POD"
      exit 0 ;;
    *STATE=running*) sleep 60 ;;
    *) say "problem:"; echo "$out"; exit 1 ;;
  esac
done

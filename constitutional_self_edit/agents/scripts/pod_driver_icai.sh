#!/usr/bin/env bash
# The elicitation study on the pod (agents/notes/14_icai/NOTES.md), after setup_icai_pod.sh: the four servers, then
# generate, judge, elicit and score (agents/scripts/icai_explore.py), one process per model where the step allows so all
# servers work at once. Every call is cached in runs/icai/cache.sqlite, so a rerun resumes. A step with a marker is skipped.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_driver_icai.sh > /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/workspace/venv-vllm/bin/python
L=runs/icai/logs
M=runs/icai/markers
mkdir -p $L $M
say() { echo "$(date -u +%FT%TZ) $*"; }
parallel() {   # step-name command-prefix model...: one process per model, all must succeed
  local name=$1 cmd=$2; shift 2
  [ -f $M/$name ] && return 0
  say START $name
  local pids=()
  for m in "$@"; do $PY agents/scripts/icai_explore.py $cmd --models $m > $L/${name}_$m.log 2>&1 & pids+=($!); done
  local ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
  [ $ok = 1 ] && { touch $M/$name; say DONE $name; } || { say FAILED $name; exit 1; }
}

# Servers: agents/scripts/icai_servers.sh, started separately; each step waits for the servers it needs.
parallel generate generate base msm_general_r1 msm_animal_r1 oct_animal_r1
parallel judge judge base msm_general_r1 msm_animal_r1 oct_animal_r1
parallel elicit elicit base msm_general_r1 msm_animal_r1 oct_animal_r1
parallel score score msm_general_r1 msm_animal_r1 oct_animal_r1
$PY agents/scripts/icai_explore.py summary > runs/icai/summary.txt 2>&1
say ALL DONE

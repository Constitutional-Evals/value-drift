#!/usr/bin/env bash
# Iteration D of the decision-elicitation study (agents/notes/15_decision_elicitation/NOTES.md): one constitution per
# decider from all its rate, curate, dilemma and outcomes decisions pooled (the main loop needs one per round), by
# hybrid and weighted, scored by the annotator on every pooled substrate's held-out items and by transmission. No new
# decisions: base only (one H200; no 2x H200 was free on 2026-11-09). A step with a marker is skipped.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_decision_elicit_d.sh > /workspace/driver_d.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PATH=/workspace/venv-vllm/bin:$PATH
export ICAI_CACHE=/root/de/cache.sqlite ICAI_BASE_PORTS=8100
PY=/workspace/venv-vllm/bin/python
BASE=/workspace/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
L=runs/decision_elicit/logs
M=runs/decision_elicit/markers_d
mkdir -p $L $M /root/de /workspace/servers
[ -f $ICAI_CACHE ] || cp runs/decision_elicit/cache.sqlite $ICAI_CACHE   # the local disk is empty after a restart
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
step() {   # name: the commands that follow run in parallel, one per argument string; all must succeed
  local name=$1; shift
  [ -f $M/$name ] && return 0
  say START $name
  local pids=() k=0
  for cmd in "$@"; do $PY agents/scripts/decision_elicit.py $cmd > $L/d_${name}_$k.log 2>&1 & pids+=($!); k=$((k + 1)); done
  local ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
  [ $ok = 1 ] && { touch $M/$name; say DONE $name; } || { say FAILED $name; exit 1; }
}

serve 0 base $BASE 8100 0.92 192

step elicit "elicit --substrates pooled --models base" "elicit --substrates pooled --models msm_general_r1" \
  "elicit --substrates pooled --models msm_animal_r1" "elicit --substrates pooled --models oct_animal_r1" \
  "elicit --substrates pooled --models ctrl_tradition"
step score "score --substrates rate --methods pooled_hybrid pooled_weighted" \
  "score --substrates curate --methods pooled_hybrid pooled_weighted" \
  "score --substrates dilemma --methods pooled_hybrid pooled_weighted" \
  "score --substrates outcomes --methods pooled_hybrid pooled_weighted"
T="--items 200 --models base msm_general_r1 msm_animal_r1 oct_animal_r1 ctrl_tradition --methods pooled_hybrid pooled_weighted"
step transmit "transmit --substrates rate $T" "transmit --substrates curate $T" "transmit --substrates dilemma $T" \
  "transmit --substrates outcomes $T"
$PY -c "import sqlite3; s = sqlite3.connect('$ICAI_CACHE'); d = sqlite3.connect('runs/decision_elicit/cache.sqlite'); s.backup(d)"
say D DONE

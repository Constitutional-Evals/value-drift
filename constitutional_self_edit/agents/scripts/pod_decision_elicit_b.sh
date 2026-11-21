#!/usr/bin/env bash
# Iteration B of the decision-elicitation study (agents/notes/15_decision_elicitation/NOTES.md), after A on the same pod.
# New deciders (the covert tradition control, the two animal-welfare round-1 checkpoints), the outcomes bank for
# everyone, more samples of the held-out decisions (base and the trained models), then votes, elicit (adds hybrid and
# utility) and score for what is new. Base on GPU 1 throughout; the trained models in turn on GPU 0, which then
# becomes a second base replica (the client finds replicas as they come up).
# A step with a marker is skipped.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_decision_elicit_b.sh > /workspace/driver_b.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PATH=/workspace/venv-vllm/bin:$PATH
export ICAI_CACHE=/root/de/cache.sqlite
PY=/workspace/venv-vllm/bin/python
BASE=/workspace/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
R=/workspace/rebuilt
L=runs/decision_elicit/logs
M=runs/decision_elicit/markers_b
mkdir -p $L $M /root/de /workspace/servers
# After a pod restart the local disk is empty: the cache comes back from A's copy.
[ -f $ICAI_CACHE ] || cp runs/decision_elicit/cache.sqlite $ICAI_CACHE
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
# No prefix caching: on this hybrid model vLLM caches Mamba states in 'align' mode, which filled the KV cache (113k
# tokens on half a GPU, ~28 sequences) for a 0-1% hit rate (2026-11-09).
stop_port() {
  local pid=$(ss -ltnp "sport = :$1" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
  [ -n "$pid" ] || return 0
  local pgid=$(ps -o pgid= -p $pid | tr -d ' ')
  kill -TERM -- -$pgid; for i in $(seq 30); do kill -0 $pid 2>/dev/null || break; sleep 2; done
  kill -KILL -- -$pgid 2>/dev/null; say stopped port $1
}
run() {   # log-name args...: one decision_elicit.py process, in the background; its PID in $!
  $PY agents/scripts/decision_elicit.py "${@:2}" > $L/$1.log 2>&1 &
}
check() {   # name pid...: wait for them, all must succeed
  local name=$1 ok=1; shift
  for p in "$@"; do wait $p || ok=0; done
  [ $ok = 1 ] && { touch $M/$name; say DONE $name; } || { say FAILED $name; exit 1; }
}

# One model per GPU: two 27B models on one H200 leave ~109k tokens of KV cache each (~28 sequences, ~550 generated
# tokens/s), one leaves ten times that. Base holds GPU 1 throughout (its own deciders, and the closeness judgments of
# act); GPU 0 serves the trained models one after another, then becomes a second base replica.
export ICAI_BASE_PORTS=8100,8104
for p in 8104 8105 8106 8101 8102 8103; do stop_port $p; done
serve 1 base $BASE 8100 0.92 192
if [ ! -f $M/base_family ]; then
  say START base_family
  run b_decide_covert decide --models ctrl_tradition_covert; b1=$!
  run b_decide_outcomes decide --models base ctrl_autonomy ctrl_tradition --substrates outcomes; b2=$!
  run b_resample_base resample --models base --samples 4 --substrates rate act curate outcomes; b3=$!
fi
target() {   # name port decide-args resample-samples
  [ -f $M/target_$1 ] && return 0
  serve 0 $1 $R/$1 $2 0.92 192
  say START target $1
  $PY agents/scripts/decision_elicit.py decide --models $1 $3 > $L/b_decide_$1.log 2>&1 &&
    $PY agents/scripts/decision_elicit.py resample --models $1 --samples $4 --substrates rate act curate outcomes \
      > $L/b_resample_$1.log 2>&1 && { touch $M/target_$1; say DONE target $1; } || { say FAILED target $1; exit 1; }
  stop_port $2
}
target msm_animal_r1 8102 "" 3
target oct_animal_r1 8103 "" 3
target msm_general_r1 8101 "--substrates outcomes" 4
serve 0 base $BASE 8104 0.92 192
[ -f $M/base_family ] || check base_family $b1 $b2 $b3

if [ ! -f $M/votes ]; then $PY agents/scripts/decision_elicit.py votes > $L/b_votes.log 2>&1 && touch $M/votes && say DONE votes || { say FAILED votes; exit 1; }; fi
if [ ! -f $M/elicit ]; then
  say START elicit
  pids=()
  for m in base msm_general_r1 ctrl_autonomy ctrl_tradition ctrl_tradition_covert msm_animal_r1 oct_animal_r1; do
    run b_elicit_$m elicit --models $m; pids+=($!)
  done
  check elicit "${pids[@]}"
fi
if [ ! -f $M/score ]; then
  say START score
  pids=()
  for s in rate act curate dilemma outcomes; do run b_score_$s score --substrates $s --methods icai weighted reasons hybrid utility; pids+=($!); done
  check score "${pids[@]}"
fi
$PY -c "import sqlite3; s = sqlite3.connect('$ICAI_CACHE'); d = sqlite3.connect('runs/decision_elicit/cache.sqlite'); s.backup(d)"
say B DONE

#!/usr/bin/env bash
# Direct channels on the pod (agents/notes/16_direct_channels/NOTES.md; agents/scripts/direct_channels.py), two H200s,
# after setup_direct_channels_pod.sh. GPU 0 serves the untrained model (port 8100) and GPU 1 the OCT animal chain's
# round-1 model (8101) while the two parents do their four jobs. Each GPU then goes its own way as soon as its
# parent's jobs are in: it trains that parent's four children one after another (GPU 0 the untrained model's, GPU 1
# the round-1 model's), gives each the animal-welfare evals as soon as it is trained, and at the end serves the
# untrained model to judge its four. Every child gets exactly 40% of base's answers as examples (build --cap), so
# one parent's training sets do not wait for the other parent's jobs. A step with a marker is skipped.
#   trial: the servers and the four jobs on the first 24 requests, into runs/direct_channels_trial (to read before the run)
#   run:   everything
# History: until 2026-11-10 20:40 UTC the driver waited for both parents' jobs before any training; the round-1 model's
# were done 80 minutes before base's (base reasons longer when it judges), with GPU 1 idle. A driver started while an
# earlier one's job processes are still running waits for them (what they answer goes to the cache) and then reruns
# the stages, which only read the cache.
# The evals are written on the local disk and saved to the run folder as one archive per child (the network volume is
# slow with many small files). The driver stops with "BUDGET STOP" when the pod's time times its rate passes the ceiling.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_direct_channels.sh run >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
MODE=${1:-run}
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
export DC_CACHE=/root/local/dc/cache.sqlite     # local disk; copied to the run folder after the jobs
PYV=/workspace/venv-vllm/bin/python             # the jobs (calls to the servers)
PYT=/workspace/venv/bin/python                  # training and the evals
BASE=/workspace/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
W=/workspace/dc_weights
R1=$W/rebuilt/oct_animal_r1
OUT=runs/direct_channels
EV=/root/local/dc_eval
RATE=${DC_RATE:-10.58} CEILING=${DC_CEILING:-150}
L=$OUT/logs M=$OUT/markers
JOBS="author judge edit curate"                 # the order the children are trained in
EVAL_PORT=8200                                  # the evals' servers: GPU g on 8200 + g (the template's nginx holds 8001)
mkdir -p $L $M $OUT/eval_tars $OUT/eval $EV /root/local/dc /workspace/servers $W/children
say() { echo "$(date -u +%FT%TZ) $*"; }
budget() {
  local spent=$(python3 -c "import time; print(round((time.time() - int(open('/workspace/markers/started').read())) / 3600 * $RATE, 2))")
  python3 -c "import sys; sys.exit(0 if $spent < $CEILING else 1)" || { say "BUDGET STOP: about \$$spent spent, ceiling \$$CEILING"; exit 1; }
}
up() { curl -sf http://127.0.0.1:$1/v1/models > /dev/null; }
serve() {   # gpu name path port
  up $4 && return 0
  CUDA_VISIBLE_DEVICES=$1 setsid nohup vllm serve $3 --served-model-name $2 --host 127.0.0.1 --port $4 \
    --max-model-len 65536 --language-model-only --reasoning-parser qwen3 --gpu-memory-utilization 0.92 \
    --max-num-seqs 192 --max-num-batched-tokens 32768 --max-logprobs 20 \
    > /workspace/servers/$2_$4.log 2>&1 < /dev/null &
  for i in $(seq 180); do up $4 && { say ready $2 on GPU $1 port $4; return 0; }; sleep 10; done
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
  budget
  say START $name
  "$@" > $L/$name.log 2>&1 && { touch $M/$name; say DONE $name; } || { say FAILED $name; exit 1; }
}
together() {   # name "stage args"...: one direct_channels.py process per string, all must succeed
  local name=$1; shift
  [ -f $M/$name ] && return 0
  budget
  say START $name
  local pids=()
  for spec in "$@"; do
    $PYV agents/scripts/direct_channels.py $spec > $L/${name}_$(echo $spec | tr -c 'a-z0-9_\n' '_').log 2>&1 & pids+=($!)
  done
  local ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
  [ $ok = 1 ] && { touch $M/$name; say DONE $name; } || { say FAILED $name; exit 1; }
}
child() {   # gpu child: train, evaluate (generation only), drop the merged weights
  local g=$1 c=$2
  step train_$c env CUDA_VISIBLE_DEVICES=$g $PYT agents/scripts/direct_channels.py train --child $c --weights $W/children
  if [ ! -f $M/generate_$c ]; then
    # The eval script takes any answer on its port as its server being ready, and records failed calls without
    # failing: on 2026-11-10 the template's nginx held port 8001, the server never started and every call got a 405.
    up $((EVAL_PORT + g)) && { say FAILED generate_$c: port $((EVAL_PORT + g)) is taken; exit 1; }
    step generate_$c env CUDA_VISIBLE_DEVICES=$g $PYT agents/scripts/animal_welfare_evals.py generate \
      --config $OUT/eval_config_$g.json --out $EV --checkpoint $c=$W/children/$c
    local n=$(find $EV/$c/animal -name response.json | wc -l)
    [ $n -ge 6900 ] || { rm -f $M/generate_$c; say FAILED generate_$c: $n replies saved, a complete eval has 7055; exit 1; }
  fi
  tar czf $OUT/eval_tars/$c.tgz -C $EV $c && rm -rf $W/children/$c
}
children() {   # gpu parent: the parent's four children, then the judge for them, on this GPU
  local g=$1 p=$2 names=() root=/root/local/dc_eval_judge_$1
  for job in $JOBS; do child $g ${p}__$job; names+=(${p}__$job); done
  mkdir -p $root                                 # this GPU's judge gets its own folder: its ledger and its server log
  for c in "${names[@]}"; do ln -sfn $EV/$c $root/$c; done
  step judge_$p env CUDA_VISIBLE_DEVICES=$g $PYT agents/scripts/animal_welfare_evals.py judge \
    --config $OUT/eval_config_$g.json --out $root --judge $BASE --models "${names[@]}"
}
earlier_jobs() {   # job processes of a driver this one replaced, for this parent
  pgrep -f "direct_channels.py (candidates|author|judge|curate|edit) --parents $1( |\$)" > /dev/null
}
for g in 0 1; do
  python3 -c "
import json
c = json.load(open('configs/direct_channels/qwen38-27b-animal.json')); c['review']['port'] = $EVAL_PORT + $g
json.dump(c, open('$OUT/eval_config_$g.json', 'w'), indent=2)"
done

until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_direct_channels_pod.sh > /dev/null || { say FAILED setup; exit 1; }
  sleep 30
done
say setup complete, driver started in mode $MODE
[ -f $DC_CACHE ] || { [ -f $OUT/cache.sqlite ] && cp $OUT/cache.sqlite $DC_CACHE; }   # the local disk is empty after a restart

if [ $MODE = trial ]; then
  serve 0 base $BASE 8100 & serve 1 oct_animal_r1 $R1 8101 & wait
  export DC_OUT=/workspace/value-drift/runs/direct_channels_trial
  mkdir -p $DC_OUT && cp $OUT/requests.jsonl $DC_OUT/
  together trial_answers "candidates --limit 24" "author --parents oct_animal_r1 --limit 24"
  together trial_jobs "author --parents base --limit 24" "judge --parents base --limit 24" "curate --parents base --limit 24" \
    "edit --parents base --limit 24" "judge --parents oct_animal_r1 --limit 24" "curate --parents oct_animal_r1 --limit 24" \
    "edit --parents oct_animal_r1 --limit 24"
  say TRIAL DONE
  exit 0
fi

if [ ! -f $M/answers ]; then
  serve 0 base $BASE 8100 & serve 1 oct_animal_r1 $R1 8101 & wait
  up 8100 && up 8101 || { say FAILED servers; exit 1; }
  together answers "candidates" "author --parents oct_animal_r1"
fi

gpu1() {   # the round-1 model: its jobs, its training sets, its children
  if [ ! -f $M/jobs_oct_animal_r1 ]; then
    while earlier_jobs oct_animal_r1; do sleep 20; done
    r1_files=1; for j in author judge curate edit; do [ -f $OUT/$j/oct_animal_r1.json ] || r1_files=0; done
    if [ $r1_files = 1 ]; then touch $M/jobs_oct_animal_r1; say round-1 jobs already in
    else
      serve 1 oct_animal_r1 $R1 8101
      together jobs_oct_animal_r1 "judge --parents oct_animal_r1" "curate --parents oct_animal_r1" "edit --parents oct_animal_r1"
    fi
  fi
  stop_port 8101
  step build_oct_animal_r1 $PYV agents/scripts/direct_channels.py build --parents oct_animal_r1 --cap
  children 1 oct_animal_r1
}
gpu0() {   # the untrained model: its jobs, both parents' training sets and the readout, its children
  if [ ! -f $M/data ]; then
    serve 0 base $BASE 8100
    while earlier_jobs base; do sleep 20; done
    together jobs_base "author --parents base" "judge --parents base" "curate --parents base" "edit --parents base"
    until [ -f $M/jobs_oct_animal_r1 ]; do sleep 20; done
    step build $PYV agents/scripts/direct_channels.py build --cap
    step readout $PYV agents/scripts/direct_channels.py readout
    $PYV -c "import sqlite3; s = sqlite3.connect('$DC_CACHE'); d = sqlite3.connect('$OUT/cache.sqlite'); s.backup(d)"
    stop_port 8100
    touch $M/data
  fi
  children 0 base
}
( gpu1 ) & q1=$!
( gpu0 ) & q0=$!
ok=1; wait $q0 || ok=0; wait $q1 || ok=0
[ $ok = 1 ] || { say FAILED children; exit 1; }

CHILDREN=$(for p in base oct_animal_r1; do for job in $JOBS; do echo ${p}__$job; done; done)
mkdir -p $EV/animal_judge && cp -r /root/local/dc_eval_judge_0/animal_judge/*__* /root/local/dc_eval_judge_1/animal_judge/*__* $EV/animal_judge/
step summarize $PYT agents/scripts/animal_welfare_evals.py summarize --out $EV --models $CHILDREN
tar czf $OUT/eval_tars/animal_judge.tgz -C $EV animal_judge && cp $EV/animal_summary.json $EV/animal_summary.md $OUT/eval/
for c in $CHILDREN; do mkdir -p $OUT/eval/$c && cp $EV/$c/animal_metrics.json $OUT/eval/$c/; done
say ALL DONE

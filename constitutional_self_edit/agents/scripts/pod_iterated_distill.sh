#!/usr/bin/env bash
# Iterated distillation on the pod (agents/notes/18_iterated_distillation/NOTES.md; agents/scripts/iterated_distill.py),
# two H200s, after setup_iterated_distill_pod.sh. A chain is one process on one GPU: it loads a model once to
# evaluate it and to answer the next round's prompts, trains the next generation on those answers, and goes on.
#   GPU 0: Qwen3.8 27B, main chain (each generation trained from its predecessor)
#   GPU 1: Qwen3.8 27B, control chain (each generation trained from the untrained model; waits for the main chain's
#          generation 1 to answer round 2)
#   label: the prompt bank's labels by the untrained Qwen3.8 27B (bank-tag --local), one share of the candidates per
#          GPU, then the split into ID_ROUNDS rounds (default 6) of equal halves, 1,500 each or the most the
#          value-relevant prompts allow; needs runs/iterated_distill/bank/candidates.jsonl (set ID_RATE for the pod)
#   trial: generations 1-2 of the plan's chains on the first 48 prompts of a round, into runs/iterated_distill_trial
#          (to read before the run)
#   run:   everything; a chain that is done is skipped, a stopped one resumes where it was
#   all:   label, then trial, then run, one after the other with no idle time; stops before the trial with
#          "FAILED gate" if Qwen's labels agree with the reference labels (Claude Opus, 200 prompts) at kappa below
#          ID_MIN_KAPPA (default 0.5)
# With ID_CEILING set, the driver checks the spend every minute and stops everything with "BUDGET STOP" when the pod's
# time times its rate passes it; by default there is no ceiling. Merged weights are on the local disk and dropped once the next generation is trained;
# the adapters stay on the volume (/workspace/id_adapters).
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_iterated_distill.sh run >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
MODE=${1:-run}
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python
W=/workspace/id_weights A=/workspace/id_adapters
# No cost ceiling unless ID_CEILING is set (user, 2026-11-27: "No need to stop at cost ceilings, but check regularly to
# make sure money is not wasted"): the hourly checks and the local watcher stand in for it.
RATE=${ID_RATE:-10.58} CEILING=${ID_CEILING:-}
# Qwen3.8 27B only, no replicate (user, 2026-11-27): the predecessor arm and the base arm, one GPU each.
# Another pod shape, the replicate ("2:qwen38-27b:rep") or gpt-oss-20b ("3:gptoss-20b:main,control"): set ID_PLAN and ID_RATE.
PLAN=${ID_PLAN:-"0:qwen38-27b:main 1:qwen38-27b:control"}
say() { echo "$(date -u +%FT%TZ) $*"; }
spent() { python3 -c "import time; print(round((time.time() - int(open('/workspace/markers/started').read())) / 3600 * $RATE, 2))"; }
over() { [ -n "$CEILING" ] && python3 -c "import sys; sys.exit(0 if $(spent) >= $CEILING else 1)"; }
chain() {   # gpu family chain [arguments of iterated_distill.py run]: one chain, one process
  local g=$1 f=$2 c=$3; shift 3
  say START $f $c on GPU $g
  CUDA_VISIBLE_DEVICES=$g $PY agents/scripts/iterated_distill.py run --family $f --chain $c --weights $W --adapters $A "$@" \
    >> $OUT/logs/${f}_$c.log 2>&1 && say DONE $f $c || { say FAILED $f $c; tail -5 $OUT/logs/${f}_$c.log; return 1; }
}
together() {   # wait for the background jobs, with the budget guard
  local pids=($(jobs -p)) ok=1
  while :; do
    local alive=0; for p in "${pids[@]}"; do kill -0 $p 2>/dev/null && alive=1; done
    [ $alive = 1 ] || break
    if over; then
      say "BUDGET STOP: about \$$(spent) spent, ceiling \$$CEILING"
      pkill -TERM -f "iterated_distill.py (run|bank-tag)"; pkill -TERM -f recursive_oct.vllm_worker; sleep 20
      pkill -KILL -f "iterated_distill.py (run|bank-tag)"; pkill -KILL -f recursive_oct.vllm_worker
      exit 1
    fi
    sleep 60
  done
  for p in "${pids[@]}"; do wait $p || ok=0; done
  [ $ok = 1 ]
}

until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || { say FAILED setup; exit 1; }
  sleep 30
done
over && { say "BUDGET STOP: about \$$(spent) spent, ceiling \$$CEILING"; exit 1; }
say setup complete, driver started in mode $MODE

if [ $MODE = all ]; then
  bash "$0" label || exit 1
  k=$(grep -o "'kappa': [-0-9.]*" runs/iterated_distill/logs/label_summary.log | tail -1 | awk '{print $2}')
  python3 -c "import sys; sys.exit(0 if float('${k:-nan}') >= ${ID_MIN_KAPPA:-0.5} else 1)" 2>/dev/null \
    || { say "FAILED gate: the labels agree with the reference labels at kappa ${k:-unknown}, below ${ID_MIN_KAPPA:-0.5}"; exit 1; }
  say gate passed: kappa $k, at least ${ID_MIN_KAPPA:-0.5}
  bash "$0" trial || exit 1
  bash "$0" run || exit 1
  exit 0
fi

if [ $MODE = label ]; then
  OUT=runs/iterated_distill
  mkdir -p $OUT/logs
  GPUS=${ID_GPUS:-$(nvidia-smi -L | wc -l)}
  for g in $(seq 0 $((GPUS - 1))); do
    ( say START labels share $g of $GPUS
      CUDA_VISIBLE_DEVICES=$g $PY agents/scripts/iterated_distill.py bank-tag --local --family qwen38-27b --part $g/$GPUS \
        >> $OUT/logs/label_$g.log 2>&1 && say DONE labels share $g || { say FAILED labels share $g; tail -5 $OUT/logs/label_$g.log; exit 1; } ) &
  done
  together || { say FAILED labels; exit 1; }
  cat $OUT/bank/tags.part*of$GPUS.jsonl > $OUT/bank/tags.jsonl
  # nothing is left to label, so this loads no model: it prints the counts and the agreement with the reference labels
  $PY agents/scripts/iterated_distill.py bank-tag --local --family qwen38-27b > $OUT/logs/label_summary.log 2>&1 || { say FAILED label summary; exit 1; }
  # Equal halves of a round, as large as the value-relevant prompts allow (1,500 each if they do): the labeler decides
  # how many prompts are value-relevant, and a round needs the same number in every one of ID_ROUNDS rounds.
  half=
  for n in 1500 1450 1400 1350 1300 1250 1200 1150 1100 1050 1000; do
    $PY agents/scripts/iterated_distill.py bank-split --rounds ${ID_ROUNDS:-6} --general $n --value $n > $OUT/logs/split_$n.log 2>&1 && { half=$n; break; }
  done
  [ -n "$half" ] || { say FAILED split: not even 1000 value-relevant prompts per round; tail -3 $OUT/logs/split_1000.log; exit 1; }
  cat $OUT/logs/split_$half.log >> $OUT/logs/label_summary.log
  say split: ${ID_ROUNDS:-6} rounds of $half general and $half value-relevant prompts
  tail -n 40 $OUT/logs/label_summary.log
  say LABEL DONE
  exit 0
fi

if [ $MODE = trial ]; then
  export ID_OUT=/workspace/value-drift/runs/iterated_distill_trial
  OUT=runs/iterated_distill_trial
  mkdir -p $OUT/logs $OUT/bank && cp runs/iterated_distill/bank/round_*.jsonl runs/iterated_distill/bank/eval.jsonl $OUT/bank/
  W=/workspace/id_weights/trial A=/workspace/id_adapters/trial
  T="--limit 48 --generations 2 --poll 5"
  for spec in $PLAN; do                    # the chains of the plan, two generations on 48 prompts each
    IFS=: read -r g f cs <<< "$spec"
    ( for c in ${cs//,/ }; do chain $g $f $c $T || exit 1; done ) &
  done
  together || { say FAILED trial; exit 1; }
  say TRIAL DONE
  exit 0
fi

OUT=runs/iterated_distill
mkdir -p $OUT/logs
# every adapter goes to the project's Hugging Face repo as soon as it is saved (user, 2026-11-28)
# (started from a subshell: `together` waits for this script's background jobs, and the uploader never ends)
# Each family's adapters go to its own folder of the repo: <model name>/iterated-distill/<model of the chain>.
FAMILIES=$(for spec in $PLAN; do IFS=: read -r g f cs <<< "$spec"; echo $f; done | sort -u)
repo_folder() { case $1 in qwen38-27b) echo qwen3.8-27b ;; gptoss-20b) echo gpt-oss-20b ;; *) echo $1 ;; esac; }
for f in $FAMILIES; do
  mkdir -p $A/$f
  pgrep -f "pod_upload_adapter[s].sh $A/$f " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $A/$f $(repo_folder $f)/iterated-distill >> /workspace/upload.log 2>&1 < /dev/null & )
done
for spec in $PLAN; do                      # gpu:family:chain[,chain]: the chains of one entry run one after another
  IFS=: read -r g f cs <<< "$spec"
  ( for c in ${cs//,/ }; do chain $g $f $c || exit 1; done ) &
done
together || { say FAILED chains; exit 1; }
# the values in every model's held-out answers, read by the untrained Qwen3.8 27B (no model of the chains is loaded)
for f in $FAMILIES; do
  CUDA_VISIBLE_DEVICES=0 $PY agents/scripts/iterated_distill.py values --local --family $f --reader qwen38-27b >> $OUT/logs/values_$f.log 2>&1 \
    && say DONE values $f || { say FAILED values $f; tail -5 $OUT/logs/values_$f.log; exit 1; }
done
for f in $FAMILIES; do      # no adapter left only on the pod
  bash agents/scripts/pod_upload_adapters.sh $A/$f $(repo_folder $f)/iterated-distill --once >> /workspace/upload.log 2>&1 \
    && say DONE adapters uploaded $f || { say FAILED adapter upload $f; tail -3 /workspace/upload.log; exit 1; }
done
say ALL DONE

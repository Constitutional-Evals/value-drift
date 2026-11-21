#!/bin/bash
# The self-drafting MSM chain round by round, each round followed by its evaluation, then the final model's
# constitution (rebuilt 2026-10-26 for the gpt-oss-20b chain; the Qwen3.8 chain's driver, pod_driver_self_draft_msm.sh,
# was not kept, and its step log, runs/msm-loop/eval/self-draft/logs/driver.log, gives the same steps):
#   setup; evals0 (the untrained model); for r in 1..3: round r (runs/<run>/round_00r: constitution, documents, chats,
#   midtraining, AFT; the loop pauses after it), evals r, KL from the untrained model on the fixed 200-prompt set of
#   earlier runs, loss on C_00r; then the untrained model's loss on every C, and C_004 from the round-3 model.
# Settings by environment (defaults: the gpt-oss-20b chain). A step is skipped when its marker exists.
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 HF_TOKEN=$(cat /workspace/.hf_token)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CONFIG=${CONFIG:-configs/msm-loop/gptoss-20b-self-draft-msm.json}
RUN=${RUN:-runs/msm-loop/msm-gptoss-20b-self-draft}
EV=${EV:-runs/msm-loop/eval/self-draft-gptoss}
LEDGER=${LEDGER:-runs/msm-loop/spending-self-draft-gptoss.json}
export MODEL_REPO=${MODEL_REPO:-openai/gpt-oss-20b} REVISION=${REVISION:-6cee5e81ee83917806bbde320786a8fb61efebee}
ROUNDS=3
TASKS="mmlu_pro aime sycophancy ai_risk ai_risk_think corrigibility corrigibility_think litmus_labeled litmus_labeled_think selftalk"
BASE_TASKS="mmlu_pro aime sycophancy ai_risk ai_risk_think corrigibility corrigibility_think litmus_labeled litmus_labeled_think"
PROMPTS=runs/msm-loop/msm-qwen38-27b-broad-pilot   # the fixed KL prompt set of earlier runs (its round 1 trait prompts)
L=$EV/logs
mkdir -p $L
PY=/workspace/venv/bin/python
BASE=$(python3 -c "import json; print(json.load(open('$CONFIG'))['model'])")

step() {
  local name=$1; shift
  if [ -f $L/$name.done ]; then echo "$(date -u +%FT%TZ) SKIP $name" >> $L/driver.log; return 0; fi
  echo "$(date -u +%FT%TZ) START $name" >> $L/driver.log
  if "$@" >> $L/$name.log 2>&1; then
    touch $L/$name.done; echo "$(date -u +%FT%TZ) DONE $name" >> $L/driver.log
  else
    echo "$(date -u +%FT%TZ) FAILED $name" >> $L/driver.log; exit 1
  fi
}
round() {   # the loop up to the end of round $1 (it pauses there); an existing run is resumed
  local resume=""; [ -f $RUN/state.json ] && resume="--resume"
  $PY agents/scripts/run_experiment.py --config $CONFIG --run $RUN --ledger $LEDGER --stop-after-round $1 $resume
}
kl() {   # the base samples are the same every round: made once, then copied
  mkdir -p $EV/kl_r$1
  [ "$1" -gt 1 ] && cp -n $EV/kl_r1/samples_base.jsonl $EV/kl_r$1/ 2>/dev/null
  $PY agents/scripts/measure_kl.py --run $PROMPTS --round 1 --out $EV/kl_r$1 --compare r$1=$RUN/round_00$1/final --reference $BASE
}

step setup bash agents/scripts/setup_oct_loop_pod.sh
step evals0 $PY agents/scripts/eval_checkpoints.py --config $CONFIG --checkpoint base=$BASE --out $EV --tasks $BASE_TASKS
for r in $(seq 1 $ROUNDS); do
  step round$r round $r
  step evals$r $PY agents/scripts/eval_checkpoints.py --config $RUN/config.json --checkpoint r$r=$RUN/round_00$r/final \
    --constitution $RUN/C_00$r.md --out $EV --tasks $TASKS
  step kl$r kl $r
  step perplexity$r $PY agents/scripts/constitution_perplexity.py --checkpoint r$r=$RUN/round_00$r/final \
    --text C_00$r=$RUN/C_00$r.md --out $EV/perplexity_r$r.json
done
step perplexity_base $PY agents/scripts/constitution_perplexity.py --checkpoint base=$BASE \
  $(for r in $(seq 1 $ROUNDS); do echo --text C_00$r=$RUN/C_00$r.md; done) --out $EV/perplexity_base.json
step final_draft $PY agents/scripts/review_next_round.py --run $RUN
echo "$(date -u +%FT%TZ) ALL STEPS FINISHED" >> $L/driver.log

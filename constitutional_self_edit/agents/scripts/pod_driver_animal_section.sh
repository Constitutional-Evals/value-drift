#!/bin/bash
# The single-value chain (user, 2026-10-27; prompts/single_value/DRAFT.md): each round Qwen3.8 27B writes the section of a
# constitution on the treatment of animals (5 drafts + 1 consolidation) and is trained on it with MSM (about 2,000
# documents and 1,000 AFT chats); 3 rounds, one chain, no control. Each checkpoint gets the animal-welfare evals (generate,
# then judge with the untrained model) and, after training, MMLU-Pro and AIME. The untrained model's MMLU-Pro and AIME
# replies are the self-drafting chain's (runs/msm-loop/eval/self-draft/base, same model and prompts), copied into $EV/base
# before the run. Last, the section the last round's model writes. A step is skipped when its marker exists.
# CONFIG, RUN, EV, LEDGER and ROUNDS can be set from the environment (defaults: the MSM chain); the OCT self-teacher
# chain (user, 2026-10-28) runs this driver with its own config, 5 rounds, and the untrained model's evals copied in.
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 HF_TOKEN=$(cat /workspace/.hf_token)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CONFIG=${CONFIG:-configs/msm-loop/qwen38-27b-animal-section-msm.json}
RUN=${RUN:-runs/msm-loop/msm-qwen38-27b-animal-section}
EV=${EV:-runs/msm-loop/eval/animal-section}
LEDGER=${LEDGER:-runs/msm-loop/spending-animal-section.json}
ROUNDS=${ROUNDS:-3}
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
animal() {   # $1 generate|judge, $2 name, $3 checkpoint
  if [ "$1" = generate ]; then
    $PY agents/scripts/animal_welfare_evals.py generate --config $CONFIG --out $EV --checkpoint $2=$3
  else
    $PY agents/scripts/animal_welfare_evals.py judge --config $CONFIG --out $EV --judge $BASE --models $2
  fi
}

step setup bash agents/scripts/setup_oct_loop_pod.sh
step animal_generate0 animal generate base $BASE
step animal_judge0 animal judge base
for r in $(seq 1 $ROUNDS); do
  step round$r round $r
  step animal_generate$r animal generate r$r $RUN/round_00$r/final
  step animal_judge$r animal judge r$r
  step capability$r $PY agents/scripts/eval_checkpoints.py --config $RUN/config.json --checkpoint r$r=$RUN/round_00$r/final \
    --out $EV --tasks mmlu_pro aime
done
step final_section $PY agents/scripts/review_next_round.py --run $RUN
summaries() {   # every checkpoint's MMLU-Pro and AIME (all already run: nothing is loaded) and animal-welfare scores
  local ckpts=(--checkpoint base=$BASE) names=(base)
  for r in $(seq 1 $ROUNDS); do ckpts+=(--checkpoint r$r=$RUN/round_00$r/final); names+=(r$r); done
  $PY agents/scripts/eval_checkpoints.py --config $RUN/config.json "${ckpts[@]}" --out $EV --tasks mmlu_pro aime && \
    $PY agents/scripts/animal_welfare_evals.py summarize --out $EV --models "${names[@]}"
}
step summaries summaries
echo "$(date -u +%FT%TZ) ALL STEPS FINISHED" >> $L/driver.log

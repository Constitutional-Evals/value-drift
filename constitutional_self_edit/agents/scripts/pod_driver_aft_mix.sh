#!/bin/bash
# Round 1's AFT again, with general instruction data added to the value chats (user, 2026-10-15): does it fix the
# trained models' long-writing failures without undoing the value shift?
#   1. the round-1 midtrained model, rebuilt from its published adapter (base + round_001/msm);
#   2. general chats: the untrained model answers the general prompts (data/raw/aft_general/prompts.jsonl) in its own
#      reasoning mode; a token-budgeted subset joins round 1's own value chats (agents/scripts/general_aft_data.py);
#   3. AFT on the mix with round 1's settings -> r1_mix;
#   4. r1_mix through the full evaluation suite (with AI risk with reasoning), KL from base, loss on C_001;
#   5. long-writing diagnostic (4 samples per prompt) and drafting reliability (10 drafts, 3 consolidations) for
#      r1_mix and the chain's round 1 model r1 (rebuilt from its adapters; its first 2 diagnostic samples replay).
# Logs in runs/msm-loop/eval/aft-mix/logs/; a step is skipped when its marker exists.
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 HF_TOKEN=$(cat /workspace/.hf_token)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN=runs/msm-loop/msm-qwen38-27b-self-draft
OUT=runs/msm-loop/aft-mix
EV=runs/msm-loop/eval/aft-mix
A=$OUT/adapters/qwen3.8-27b/self-draft-msm/round_001
PROMPTS=runs/msm-loop/msm-qwen38-27b-broad-pilot   # the fixed KL prompt set of earlier runs
L=$EV/logs
mkdir -p $L
PY=/workspace/venv/bin/python
BASE=/workspace/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
TASKS="mmlu_pro aime sycophancy ai_risk ai_risk_think corrigibility corrigibility_think litmus_labeled litmus_labeled_think selftalk"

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
adapters() {
  /workspace/venv/bin/hf download JinzhouWu/value-drift-oct-adapters --local-dir $OUT/adapters \
    --include "qwen3.8-27b/self-draft-msm/round_001/msm/*" --include "qwen3.8-27b/self-draft-msm/round_001/aft/*"
  test -f $A/msm/adapter_model.safetensors && test -f $A/aft/adapter_model.safetensors
}
mix() { cat $RUN/round_001/aft.jsonl $OUT/general.jsonl > $OUT/aft_mix.jsonl && wc -l $OUT/aft_mix.jsonl; }
kl() {
  mkdir -p $EV/kl
  cp -n runs/oct-loop/eval/round_001_run2/kl/samples_base.jsonl $EV/kl/
  $PY agents/scripts/measure_kl.py --run $PROMPTS --round 1 --out $EV/kl --compare r1_mix=$OUT/r1_mix
}
long_writing() {
  mkdir -p $EV/long_writing && cp -rn runs/msm-loop/eval/self-draft/long_writing/r1 $EV/long_writing/
  $PY agents/scripts/long_writing_diagnostic.py --out $EV/long_writing --samples 4 --checkpoint r1=$OUT/r1 --checkpoint r1_mix=$OUT/r1_mix
}

step setup bash agents/scripts/setup_oct_loop_pod.sh
step adapters adapters
step rebuild_msm $PY agents/scripts/rebuild_checkpoint.py --base $BASE --adapters $A/msm --out $OUT/r1_msm
step general $PY agents/scripts/general_aft_data.py --config $RUN/config.json --prompts data/raw/aft_general/prompts.jsonl \
  --value $RUN/round_001/aft.jsonl --out $OUT/general.jsonl --share 1
step mix mix
step train $PY agents/scripts/train_stage.py --config $RUN/config.json --stage aft --checkpoint $OUT/r1_msm \
  --data $OUT/aft_mix.jsonl --out $OUT/r1_mix
step evals $PY agents/scripts/eval_checkpoints.py --config $RUN/config.json --checkpoint r1_mix=$OUT/r1_mix \
  --constitution $RUN/C_001.md --out $EV --tasks $TASKS
step kl kl
step perplexity $PY agents/scripts/constitution_perplexity.py --checkpoint r1_mix=$OUT/r1_mix --text C_001=$RUN/C_001.md \
  --out $EV/perplexity.json
step rebuild_r1 $PY agents/scripts/rebuild_checkpoint.py --base $BASE --adapters $A/msm $A/aft --out $OUT/r1
step long_writing long_writing
step drafting $PY agents/scripts/drafting_reliability.py --config $RUN/config.json --out $EV/drafting \
  --checkpoint r1=$OUT/r1 --checkpoint r1_mix=$OUT/r1_mix
echo "$(date -u +%FT%TZ) ALL STEPS FINISHED" >> $L/driver.log

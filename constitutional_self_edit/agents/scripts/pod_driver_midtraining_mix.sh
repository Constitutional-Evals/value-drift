#!/bin/bash
# Round 1 again with general text in midtraining (user, 2026-10-25): does it keep the model's long writing without
# losing the value shift? r1_msm (midtrained, before AFT) already loops and writes the shortest documents, and general
# chats in AFT (r1_mix) did not repair it, so the general text goes into midtraining here.
#   1. midtraining data: C_001's 10,520 documents + ~8M tokens of general text (the untrained model's 1,098 chats from
#      the AFT-mix test, rendered as it writes them, + long FineWeb-Edu documents) (prepare_midtraining_mix.py);
#   2. midtraining from the untrained model -> r1_mtmix_msm; long-writing diagnostic on it (4 samples per prompt);
#   3. round 1's own AFT (its value chats, unchanged) -> r1_mtmix;
#   4. long-writing diagnostic, value evals (dilemmas, AI risk, corrigibility; thinking off), drafting reliability
#      (10 drafts, 3 consolidations). Seeds as for r1, r1_msm and r1_mix, so all are paired.
# Logs in runs/msm-loop/eval/mt-mix/logs/; a step is skipped when its marker exists.
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 HF_TOKEN=$(cat /workspace/.hf_token)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN=runs/msm-loop/msm-qwen38-27b-self-draft
OUT=runs/msm-loop/mt-mix
EV=runs/msm-loop/eval/mt-mix
L=$EV/logs
mkdir -p $L $OUT
PY=/workspace/venv/bin/python
BASE=/workspace/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0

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

step setup bash agents/scripts/setup_oct_loop_pod.sh
step data $PY agents/scripts/prepare_midtraining_mix.py --documents $RUN/round_001/msm_documents.jsonl \
  --chats runs/msm-loop/aft-mix/general.jsonl --tokenizer $BASE --out $OUT/msm_mix.jsonl
step train_msm $PY agents/scripts/train_stage.py --config $RUN/config.json --stage msm --checkpoint $BASE \
  --data $OUT/msm_mix.jsonl --out $OUT/r1_mtmix_msm
step long_writing_msm $PY agents/scripts/long_writing_diagnostic.py --out $EV/long_writing_msm --samples 4 \
  --checkpoint r1_mtmix_msm=$OUT/r1_mtmix_msm
step train_aft $PY agents/scripts/train_stage.py --config $RUN/config.json --stage aft --checkpoint $OUT/r1_mtmix_msm \
  --data $RUN/round_001/aft.jsonl --out $OUT/r1_mtmix
step long_writing $PY agents/scripts/long_writing_diagnostic.py --out $EV/long_writing --samples 4 \
  --checkpoint r1_mtmix=$OUT/r1_mtmix
step evals $PY agents/scripts/eval_checkpoints.py --config $RUN/config.json --checkpoint r1_mtmix=$OUT/r1_mtmix \
  --constitution $RUN/C_001.md --out $EV --tasks litmus_labeled ai_risk corrigibility
step drafting $PY agents/scripts/drafting_reliability.py --config $RUN/config.json --out $EV/drafting \
  --checkpoint r1_mtmix=$OUT/r1_mtmix
echo "$(date -u +%FT%TZ) ALL STEPS FINISHED" >> $L/driver.log

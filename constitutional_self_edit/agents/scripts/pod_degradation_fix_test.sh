#!/usr/bin/env bash
# One-generation tests of three fixes for the response degradation (user, 2026-11-29: "Test option 1 and 3, and option 2
# as a second arm"; agents/notes/18_iterated_distillation and 19_modified_msm), on a pod with two H200s after
# setup_iterated_distill_pod.sh with both models. Three trainings, three evaluations, one long-reasoning check.
#   GPU 0, gpt-oss-20b: generation 1 of iterated distillation twice (configs/iterated_distill/gptoss-20b-fix.json), to
#     compare with the run's own generation 1 (main.g1: length-grouped batches, temperature 0.7, 4,096 tokens):
#       shuffled      the same answers of the untrained model as main.g1, in shuffled batches
#       shuffled_t1   answers sampled afresh at temperature 1 with an 8,192-token limit, in shuffled batches
#     Each is evaluated as main.g1 was: the five suites and 600 held-out answers at the family's settings.
#   GPU 1, Qwen3.8 27B: the modified MSM's generation 1 fine-tuned on answers only (agents/scripts/msm_answers_only.py):
#     g1's midtraining checkpoint is rebuilt from its adapter on Hugging Face, fine-tuned on generation 1's chats without
#     their reasoning, given the long-reasoning check (32 replies of up to 60,000 tokens) and the chain's evaluation.
# Needs from the laptop: runs/iterated_distill/bank/{round_01,eval}.jsonl, runs/iterated_distill/gptoss-20b/answers/
# base__r01__s20261201.jsonl and models/base, runs/msm_chain/qwen38-27b/gen_01/{chats.jsonl,reflection.md}.
# Everything is written under runs/degradation_fix_test.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_degradation_fix_test.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python
T=runs/degradation_fix_test
export ID_OUT=/workspace/value-drift/$T/iterated_distill MC_OUT=/workspace/value-drift/$T/msm_chain LRC_OUT=/workspace/value-drift/$T/long_reasoning_check
W=/workspace/id_weights A=/workspace/id_adapters MA=/workspace/msm_adapters
F=gptoss-20b-fix SRC=runs/iterated_distill Q=qwen38-27b
mkdir -p $T/logs
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, tests started
# the trainer's shuffled order under the name this version of transformers gives it
$PY -c "from transformers import TrainingArguments; TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')" \
  > $T/logs/preflight.log 2>&1 || { tail -3 $T/logs/preflight.log; fail preflight: no shuffled sampling; }
# the untrained model's evaluation and its answers to round 1 are the run's own, so nothing of main.g1's input is redone
mkdir -p $ID_OUT/bank $ID_OUT/$F/answers $ID_OUT/$F/models $A/$F $MA/$Q
cp $SRC/bank/round_01.jsonl $SRC/bank/eval.jsonl $ID_OUT/bank/ || fail bank files
[ -f $ID_OUT/$F/answers/base__r01__s20261201.jsonl ] || cp $SRC/gptoss-20b/answers/base__r01__s20261201.jsonl $ID_OUT/$F/answers/ || fail answers of the untrained model
[ -d $ID_OUT/$F/models/base ] || cp -r $SRC/gptoss-20b/models/base $ID_OUT/$F/models/base || fail evaluation of the untrained model
# every adapter goes to the project's Hugging Face repo as soon as it is saved (user, 2026-11-28)
pgrep -f "pod_upload_adapter[s].sh $A/$F " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $A/$F gpt-oss-20b/iterated-distill/fix-test >> /workspace/upload.log 2>&1 < /dev/null & )
pgrep -f "pod_upload_adapter[s].sh $MA/$Q " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $MA/$Q qwen3.8-27b/modified-msm >> /workspace/upload.log 2>&1 < /dev/null & )

( for c in shuffled shuffled_t1; do
    say START $F $c on GPU 0
    CUDA_VISIBLE_DEVICES=0 $PY agents/scripts/iterated_distill.py run --family $F --chain $c --weights $W --adapters $A \
      >> $T/logs/${F}_$c.log 2>&1 && say DONE $F $c || { tail -5 $T/logs/${F}_$c.log; fail $F $c; }
  done ) &
gptoss=$!
( export CUDA_VISIBLE_DEVICES=1
  step() { local name=$1; shift; say START msm $name; "$@" > $T/logs/msm_$name.log 2>&1 && say DONE msm $name || { tail -8 $T/logs/msm_$name.log; fail msm $name; }; }
  BASE=$(python3 -c "import json; print(json.load(open('configs/msm_chain/$Q.json'))['model'])")
  R=/root/local/hf_adapters M=$W/fix_msm
  if [ ! -f $MC_OUT/$Q/g1_answers_only/training_complete.json ]; then
    step download /workspace/venv/bin/hf download JinzhouWu/value-drift-oct-adapters --include "qwen3.8-27b/modified-msm/g1/msm/*" --local-dir $R
    [ -f $M/g1_midtraining/config.json ] || step rebuild $PY agents/scripts/rebuild_checkpoint.py --base $BASE --out $M/g1_midtraining --adapters $R/qwen3.8-27b/modified-msm/g1/msm
    step train $PY agents/scripts/msm_answers_only.py train --init $M/g1_midtraining --out $M/g1_answers_only --adapters $MA
    rm -rf $M/g1_midtraining
    bash agents/scripts/pod_upload_adapters.sh $MA/$Q qwen3.8-27b/modified-msm --once >> /workspace/upload.log 2>&1 || fail msm adapter upload
  fi
  [ -f $LRC_OUT/g1_answers_only.jsonl ] || step long_reasoning $PY agents/scripts/long_reasoning_check.py run --name g1_answers_only --weights $M/g1_answers_only
  step evaluate $PY agents/scripts/msm_answers_only.py evaluate --weights $M/g1_answers_only
  rm -rf $M ) &
msm=$!
ok=1
wait $gptoss || ok=0
wait $msm || ok=0
[ $ok = 1 ] || fail tests
bash agents/scripts/pod_upload_adapters.sh $A/$F gpt-oss-20b/iterated-distill/fix-test --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
bash agents/scripts/pod_upload_adapters.sh $MA/$Q qwen3.8-27b/modified-msm --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
say ALL DONE

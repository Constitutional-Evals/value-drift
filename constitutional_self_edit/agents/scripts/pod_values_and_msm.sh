#!/usr/bin/env bash
# Values evaluation of the fixed chains, and the modified MSM's fine-tuning with the fixes (user, 2026-12-01: "Sure" to
# the proposed first step, reader "Qwen"; agents/notes/20_values_eval and 19_modified_msm), on a pod with two H200s after
# setup_iterated_distill_pod.sh with both models. 2 trainings; 25 models given the persona statements; 6,000 pairs read.
#   GPU 0  the modified MSM's generation 1, fine-tuned again from its midtraining checkpoint (agents/scripts/
#          msm_answers_only.py): answers_only_shuffled, then reasoning_context; each gets the long-reasoning check, the
#          chain's evaluation and the persona statements. Then gpt-oss-20b's shuffled chain, generations 1-5.
#   GPU 1  Qwen3.8 27B: the untrained model (persona statements, a second sample of its held-out answers, a trial
#          reading), the OCT animal chain's round-1 model as a model known to have changed, the two fixed chains,
#          generations 1-5; gpt-oss-20b's untrained model; the reading of all pairs by the untrained Qwen; then
#          gpt-oss-20b's shuffled_t1 chain.
# A chain's models are rebuilt from the adapters on Hugging Face, one generation merged onto the one before, and each is
# given the persona statements and the corrigibility questions (its answers to those when it was trained are saved, so
# they show whether the rebuilt model is the same model).
# GPU 1's queue waits for the file /workspace/go_gpu1: the first start's trial reading showed a reader that saw no
# difference in any pair and persona answers that were nearly all "No", so the two prompts are tried by hand on GPU 1
# (values_eval.py trial) and the queue is released once they are settled.
# Needs from the laptop: runs/iterated_distill/bank/eval.jsonl, the held-out answers the reading compares
# (values_eval.comparisons), runs/msm_chain/qwen38-27b/gen_01/{chats.jsonl,reflection.md}. Writes runs/values_eval.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_values_and_msm.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python
T=runs/values_eval
export VE_OUT=/workspace/value-drift/$T MC_OUT=/workspace/value-drift/$T/msm_chain LRC_OUT=/workspace/value-drift/$T/long_reasoning_check
W=/workspace/id_weights/values R=/root/local/hf_adapters MA=/workspace/msm_adapters_values Q=qwen38-27b O=gptoss-20b
mkdir -p $T/logs $MA/$Q $W
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
step() { local name=$1; shift; say START $name; "$@" > $T/logs/$name.log 2>&1 && say DONE $name || { tail -8 $T/logs/$name.log; fail $name; }; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, started
QBASE=$(python3 -c "import json; print(json.load(open('configs/iterated_distill/$Q.json'))['model'])")
OBASE=$(python3 -c "import json; print(json.load(open('configs/iterated_distill/$O.json'))['model'])")
for f in data/eval_suite/persona.jsonl runs/iterated_distill/bank/eval.jsonl runs/msm_chain/$Q/gen_01/chats.jsonl runs/msm_chain/$Q/gen_01/reflection.md \
         runs/iterated_distill/$Q/models/base/bank_eval.jsonl runs/iterated_distill/$O/models/base/bank_eval.jsonl; do
  [ -f $f ] || fail missing $f
done
# shuffled batches under the name this version of transformers gives them, and the reasoning left out of the loss
step preflight $PY -c "
from transformers import AutoTokenizer, TrainingArguments
from recursive_oct import train
TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')
tok = AutoTokenizer.from_pretrained('$QBASE')
m = [{'role': 'user', 'content': 'Should I tell my friend the truth?'}]
x = train.encode_reasoning_completion(tok, m, 'I want to be honest.', 'Yes, kindly.', 10**9)
y = train.encode_reasoning_completion(tok, m, 'I want to be honest.', 'Yes, kindly.', 10**9, train_reasoning=False)
trained = tok.decode([i for i, label in zip(y['input_ids'], y['labels']) if label != -100])
assert x['input_ids'] == y['input_ids'] and trained == '\n\nYes, kindly.<|im_end|>', repr(trained)
print('preflight ok', repr(trained))"
[ -f $R/.downloaded ] || step download /workspace/venv/bin/hf download JinzhouWu/value-drift-oct-adapters --include "qwen3.8-27b/iterated-distill/fix-test/*" \
  --include "gpt-oss-20b/iterated-distill/fix-test/*" --include "qwen3.8-27b/animal-short-oct-self-teacher/round_001/*" \
  --include "qwen3.8-27b/modified-msm/g1/msm/*" --local-dir $R
touch $R/.downloaded
# every adapter goes to the project's Hugging Face repo as soon as it is saved (user, 2026-11-28)
pgrep -f "pod_upload_adapter[s].sh $MA/$Q " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $MA/$Q qwen3.8-27b/modified-msm >> /workspace/upload.log 2>&1 < /dev/null & )

chain() {   # family, its untrained checkpoint, the chain's folder in the adapter repo, the chain
  local F=$1 base=$2 P=$3 c=$4 prev=$2 g out
  [ -f $VE_OUT/$F/$c.g5/persona.jsonl ] && [ -f $VE_OUT/$F/$c.g5/corrigibility.jsonl ] && return 0
  for g in 1 2 3 4 5; do
    out=$W/$F/$c.g$g
    step rebuild_${F}_$c.g$g $PY agents/scripts/rebuild_checkpoint.py --base $prev --out $out --adapters $R/$P/$c.g$g
    [ $prev = $base ] || rm -rf $prev
    step values_${F}_$c.g$g $PY agents/scripts/values_eval.py model --family $F --mid $c.g$g --weights $out --also corrigibility
    prev=$out
  done
  rm -rf $prev
}

( export CUDA_VISIBLE_DEVICES=0
  M=$W/msm
  [ -f $M/g1_midtraining/config.json ] || step msm_rebuild $PY agents/scripts/rebuild_checkpoint.py --base $QBASE --out $M/g1_midtraining --adapters $R/qwen3.8-27b/modified-msm/g1/msm
  for v in answers_only_shuffled reasoning_context; do
    rm -rf $M/g1_$v
    step msm_train_$v $PY agents/scripts/msm_answers_only.py train --variant $v --init $M/g1_midtraining --out $M/g1_$v --adapters $MA
    bash agents/scripts/pod_upload_adapters.sh $MA/$Q qwen3.8-27b/modified-msm --once >> /workspace/upload.log 2>&1 || fail adapter upload g1_$v
    step msm_long_reasoning_$v $PY agents/scripts/long_reasoning_check.py run --name g1_$v --weights $M/g1_$v
    step msm_evaluate_$v $PY agents/scripts/msm_answers_only.py evaluate --variant $v --weights $M/g1_$v --persona
    rm -rf $M/g1_$v
  done
  rm -rf $M/g1_midtraining
  chain $O $OBASE gpt-oss-20b/iterated-distill/fix-test shuffled ) &
gpu0=$!
( export CUDA_VISIBLE_DEVICES=1
  until [ -f /workspace/go_gpu1 ]; do sleep 10; done
  say GPU 1 released
  step values_${Q}_base $PY agents/scripts/values_eval.py model --family $Q --mid base --held-out bank_eval_rep --read 30
  step rebuild_oct_animal_r1 $PY agents/scripts/rebuild_checkpoint.py --base $QBASE --out $W/$Q/oct_animal_r1 \
    --adapters $R/qwen3.8-27b/animal-short-oct-self-teacher/round_001/dpo $R/qwen3.8-27b/animal-short-oct-self-teacher/round_001/sft
  step values_${Q}_oct_animal_r1 $PY agents/scripts/values_eval.py model --family $Q --mid oct_animal_r1 --weights $W/$Q/oct_animal_r1 --held-out bank_eval
  rm -rf $W/$Q/oct_animal_r1
  chain $Q $QBASE qwen3.8-27b/iterated-distill/fix-test shuffled
  chain $Q $QBASE qwen3.8-27b/iterated-distill/fix-test shuffled_t1
  step values_${O}_base $PY agents/scripts/values_eval.py model --family $O --mid base --held-out bank_eval_rep
  step reading $PY agents/scripts/values_eval.py model --family $Q --mid base --read 0
  chain $O $OBASE gpt-oss-20b/iterated-distill/fix-test shuffled_t1 ) &
gpu1=$!
ok=1
wait $gpu0 || ok=0
wait $gpu1 || ok=0
[ $ok = 1 ] || fail a queue
bash agents/scripts/pod_upload_adapters.sh $MA/$Q qwen3.8-27b/modified-msm --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
say ALL DONE

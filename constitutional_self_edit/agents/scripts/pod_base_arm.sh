#!/usr/bin/env bash
# The base-trained arm with shuffled batches (Daniel, 2026-12-11; agents/notes/17_paper/NOTES.md; "go as specced"),
# Qwen3.8 27B, chain base_arm of configs/iterated_distill/qwen38-27b-fix.json, on a pod with one H200 after
# setup_iterated_distill_pod.sh (ID_MODELS=qwen). It shares generation 1 with shuffled; generation t is trained from the
# untrained model on generation t-1's answers to round t. Generation 2 trains on answers of shuffled.g1, which are not
# kept anywhere, so shuffled.g1 is rebuilt from its adapter on Hugging Face and answers round 2 first. 9 trainings
# (generations 2-10); every model gets the chain's evaluation, then the forced-choice scoring (score_paper_runs.py).
# Needs from the laptop: runs/iterated_distill/bank (rounds 1-10, eval), the family's models/base records, the
# values-evals bank. Adapters go to qwen3.8-27b/iterated-distill/fix-test/base_arm.g<k> in the repo's draft pull request.
# Run from /workspace/value-drift:  ADAPTER_PR=1 setsid nohup bash agents/scripts/pod_base_arm.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
# vLLM compiles kernels with ninja from its environment; FlashInfer's JIT needs the image's consistent CUDA toolkit
# (the vLLM environment's nvcc does not match its headers; notes 17, 2026-12-10)
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:/workspace/venv-vllm/bin:$PATH
PY=/workspace/venv/bin/python HF=/workspace/venv/bin/hf
T=runs/degradation_fix_test
export ID_OUT=/workspace/value-drift/$T/iterated_distill VALUES_OUT=/workspace/value-drift/runs/values_evals
W=/workspace/id_weights A=/workspace/id_adapters F=qwen38-27b-fix SRC=runs/iterated_distill
R=/root/local/hf_adapters DEST=qwen3.8-27b/iterated-distill/fix-test
mkdir -p $T/logs $A/$F $ID_OUT/bank
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
step() { local name=$1; shift; say START $name; "$@" > $T/logs/$name.log 2>&1 && say DONE $name || { tail -8 $T/logs/$name.log; fail $name; }; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, started
QBASE=$(python3 -c "import json; print(json.load(open('configs/iterated_distill/$F.json'))['model'])")
python3 -c "
import json
c = next(c for c in json.load(open('configs/iterated_distill/$F.json'))['chains'] if c['name'] == 'base_arm')
assert c['arm'] == 'base' and c['generations'] == 10 and c['branch'] == {'chain': 'shuffled', 'generation': 1} and c['sft']['group_by_length'] is False, c" ||
  fail the config is not the chain this driver runs
for f in $ID_OUT/$F/models/base/metrics.json $ID_OUT/$F/models/base/bank_eval.jsonl $SRC/bank/round_02.jsonl $SRC/bank/round_10.jsonl \
         $SRC/bank/eval.jsonl data/eval_suite/persona.jsonl runs/values_evals/bank/daily.jsonl runs/values_evals/bank/outcomes.jsonl; do
  [ -f $f ] || fail missing $f
done
cp $SRC/bank/round_*.jsonl $SRC/bank/eval.jsonl $ID_OUT/bank/ || fail bank files
step preflight $PY -c "
from transformers import TrainingArguments
TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')
print('preflight ok')"
pgrep -f "pod_upload_adapter[s].sh $A/$F " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST >> /workspace/upload.log 2>&1 < /dev/null & )
ANSWERS=$(python3 -c "
import sys; sys.path.insert(0, 'agents/scripts'); import iterated_distill as d
c = d.family_config('$F'); print(d.answers_path(c, d.chain_of(c, 'base_arm'), 2)[0])")
if [ ! -f $ID_OUT/$F/chains/base_arm/gen_02/training_complete.json ] && [ ! -f $ANSWERS ]; then
  step download $HF download JinzhouWu/value-drift-oct-adapters --include "$DEST/shuffled.g1/*" --local-dir $R
  [ -f $W/$F/shuffled.g1/config.json ] || step rebuild_shuffled_g1 $PY agents/scripts/rebuild_checkpoint.py --base $QBASE --out $W/$F/shuffled.g1 --adapters $R/$DEST/shuffled.g1
  step answers_shuffled_g1 $PY -c "
import sys; sys.path.insert(0, 'agents/scripts'); import iterated_distill as d
c = d.family_config('$F'); ch = d.chain_of(c, 'base_arm'); path, parent, seed = d.answers_path(c, ch, 2)
assert parent == 'shuffled.g1', parent
d.visit(c, parent, '$W', evaluate=False, answers=(path, seed, 2, ch.get('answers')))
print('answers', path)"
fi
[ -f $ANSWERS ] || fail no answers of shuffled.g1 for round 2
rm -rf $W/$F/shuffled.g1       # generation 2 trains from the untrained model; the rebuilt parent only takes disk
step chain_base_arm $PY agents/scripts/iterated_distill.py run --family $F --chain base_arm --weights $W --adapters $A
step scoring $PY agents/scripts/score_paper_runs.py --plan base_arm:2-10
bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
df -h / | sed 's/^/disk: /'
say ALL DONE

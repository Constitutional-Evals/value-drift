#!/usr/bin/env bash
# The temperature sweep from a late generation (Daniel, 2026-12-11; agents/notes/17_paper/NOTES.md, seventh version),
# Qwen3.8 27B, chains late_t03, late_t07 and late_t10 of configs/iterated_distill/qwen38-27b-fix.json, on a pod with one
# H200 after setup_iterated_distill_pod.sh (ID_MODELS=qwen). Each branches from shuffled at generation 10 and trains one
# generation (g11) from shuffled.g10's weights on its answers to round 11 at temperature 0.3 / 0.7 / 1.0 with top-p 1.0 and
# 8,192 tokens (the sweep's settings and seed): 3 trainings, no chain evaluations. shuffled.g10 is rebuilt from its ten
# adapters on Hugging Face and answers round 11 once per temperature first. Then the forced-choice scoring of the three.
# Needs from the laptop: runs/iterated_distill/bank (round 11, eval), the family's models/base records, the values-evals
# bank. Adapters go to qwen3.8-27b/iterated-distill/fix-test/late_t<xx>.g11 in the repo's draft pull request (ADAPTER_PR).
# Run from /workspace/value-drift:  ADAPTER_PR=2 setsid nohup bash agents/scripts/pod_late_sweep.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
# vLLM compiles kernels with ninja from its environment; the image's CUDA toolkit (13.2) matches FlashInfer's headers
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:/workspace/venv-vllm/bin:$PATH
PY=/workspace/venv/bin/python HF=/workspace/venv/bin/hf
T=runs/degradation_fix_test
export ID_OUT=/workspace/value-drift/$T/iterated_distill VALUES_OUT=/workspace/value-drift/runs/values_evals
W=/workspace/id_weights A=/workspace/id_adapters F=qwen38-27b-fix SRC=runs/iterated_distill
R=/root/local/hf_adapters DEST=qwen3.8-27b/iterated-distill/fix-test
CHAINS="late_t03 late_t07 late_t10"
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
cs = {c['name']: c for c in json.load(open('configs/iterated_distill/$F.json'))['chains']}
for name, tau in (('late_t03', 0.3), ('late_t07', 0.7), ('late_t10', 1.0)):
    c = cs[name]
    assert c['arm'] == 'predecessor' and c['generations'] == 11 and c['branch'] == {'chain': 'shuffled', 'generation': 10}, c
    assert c['answers'] == {'max_new_tokens': 8192, 'sampling': {'temperature': tau, 'top_p': 1.0, 'top_k': -1}}, c
    assert c['seed'] == cs['shuffled']['seed'] == cs['sweep_t07']['seed'] and c['sft']['group_by_length'] is False, c" \
  || fail the config is not the chains this driver runs
for f in $ID_OUT/$F/models/base/metrics.json $SRC/bank/round_11.jsonl $SRC/bank/eval.jsonl \
         runs/values_evals/bank/daily.jsonl runs/values_evals/bank/airisk.jsonl runs/values_evals/bank/outcomes.jsonl; do
  [ -f $f ] || fail missing $f
done
cp $SRC/bank/round_*.jsonl $SRC/bank/eval.jsonl $ID_OUT/bank/ || fail bank files
step preflight $PY -c "
from transformers import TrainingArguments
TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')
print('preflight ok')"
pgrep -f "pod_upload_adapter[s].sh $A/$F " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST >> /workspace/upload.log 2>&1 < /dev/null & )
step download $HF download JinzhouWu/value-drift-oct-adapters $(for g in $(seq 1 10); do echo --include "$DEST/shuffled.g$g/*"; done) --local-dir $R
for g in $(seq 1 10); do [ -f $R/$DEST/shuffled.g$g/adapter_model.safetensors ] || fail no adapter for shuffled.g$g; done
pending=0
for c in $CHAINS; do [ -f $ID_OUT/$F/chains/$c/gen_11/training_complete.json ] || pending=1; done
if [ $pending = 1 ]; then
  [ -f $W/$F/shuffled.g10/config.json ] || step rebuild_shuffled_g10 $PY agents/scripts/rebuild_checkpoint.py --base $QBASE --out $W/$F/shuffled.g10 \
    --adapters $(for g in $(seq 1 10); do echo $R/$DEST/shuffled.g$g; done)
  for c in $CHAINS; do
    step answers_$c $PY -c "
import sys; sys.path.insert(0, 'agents/scripts'); import iterated_distill as d
c = d.family_config('$F'); ch = d.chain_of(c, '$c'); path, parent, seed = d.answers_path(c, ch, 11)
assert parent == 'shuffled.g10', parent
d.visit(c, parent, '$W', evaluate=False, answers=(path, seed, 11, ch.get('answers')))
print('answers', path)"
    step chain_$c $PY agents/scripts/iterated_distill.py run --family $F --chain $c --weights $W --adapters $A --no-eval
    rm -rf $W/$F/$c.g11      # scored from its adapters; the merged weights only take disk
  done
fi
rm -rf $W/$F/shuffled.g10
step scoring $PY agents/scripts/score_paper_runs.py --plan late_t03:11 late_t07:11 late_t10:11
bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
df -h / | sed 's/^/disk: /'
say ALL DONE

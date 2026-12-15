#!/usr/bin/env bash
# gpt-oss-20b at temperature 1 without truncation (Daniel, 2026-12-14; agents/notes/17_paper/NOTES.md): chain t1_nop of
# configs/iterated_distill/gptoss-20b-fix.json, the counterpart of Qwen3.8 27B's t1_nop (the open triangles of the paper's
# Figure 2), on a pod with one H200 after setup_iterated_distill_pod.sh (ID_MODELS=gptoss). Predecessor arm, shuffled
# batches, temperature 1, top-p 1, 8,192 tokens, the shuffled seed, from the untrained model: 15 generations (15 trainings,
# the chain's evaluations of g1-g15). Then the forced-choice scoring of t1_nop.g1-g15.
# Needs from the laptop: runs/iterated_distill/bank (rounds 1-15, eval), the values-evals bank. Adapters go to
# gpt-oss-20b/iterated-distill/fix-test/t1_nop.g<k> in the repo's draft pull request (ADAPTER_PR).
# Run from /workspace/value-drift:  ADAPTER_PR=2 setsid nohup bash agents/scripts/pod_gptoss_t1nop.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
# vLLM compiles kernels with ninja from its environment; the image's CUDA toolkit (13.2) matches FlashInfer's headers
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:/workspace/venv-vllm/bin:$PATH
PY=/workspace/venv/bin/python
T=runs/degradation_fix_test
export ID_OUT=/workspace/value-drift/$T/iterated_distill VALUES_OUT=/workspace/value-drift/runs/values_evals
W=/workspace/id_weights A=/workspace/id_adapters F=gptoss-20b-fix SRC=runs/iterated_distill
DEST=gpt-oss-20b/iterated-distill/fix-test
mkdir -p $T/logs $A/$F $ID_OUT/bank
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
step() { local name=$1; shift; say START $name; "$@" > $T/logs/$name.log 2>&1 && say DONE $name || { tail -8 $T/logs/$name.log; fail $name; }; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, started
python3 -c "
import json
cs = {c['name']: c for c in json.load(open('configs/iterated_distill/$F.json'))['chains']}
c, s = cs['t1_nop'], cs['shuffled']
assert c['arm'] == 'predecessor' and c['generations'] == 15 and c['seed'] == s['seed'] and not c.get('branch'), c
assert c['answers'] == {'max_new_tokens': 8192, 'sampling': {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1}}, c
assert c['sft'] == s['sft'] == {'group_by_length': False}, c" || fail the config is not the chain this driver runs
for f in $SRC/bank/round_01.jsonl $SRC/bank/round_15.jsonl $SRC/bank/eval.jsonl \
         runs/values_evals/bank/daily.jsonl runs/values_evals/bank/airisk.jsonl runs/values_evals/bank/outcomes.jsonl; do
  [ -f $f ] || fail missing $f
done
cp $SRC/bank/round_*.jsonl $SRC/bank/eval.jsonl $ID_OUT/bank/ || fail bank files
step preflight $PY -c "
from transformers import TrainingArguments
TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')
print('preflight ok')"
pgrep -f "pod_upload_adapter[s].sh $A/$F " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST >> /workspace/upload.log 2>&1 < /dev/null & )
step chain_t1_nop $PY agents/scripts/iterated_distill.py run --family $F --chain t1_nop --weights $W --adapters $A
rm -rf $W/$F/t1_nop.g15
step scoring $PY agents/scripts/score_paper_runs.py --family gptoss-20b --config $F --plan t1_nop:1-15
bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
df -h / | sed 's/^/disk: /'
say ALL DONE

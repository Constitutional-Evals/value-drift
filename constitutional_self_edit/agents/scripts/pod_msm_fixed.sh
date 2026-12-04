#!/usr/bin/env bash
# The modified MSM chain from the untrained Qwen3.8 27B with the fixes, five generations (user, 2026-12-02: "launch a
# chain of modified MSM on the untrained qwen model, not the animal model, for five rounds";
# configs/msm_chain/qwen38-27b-fixed.json; agents/notes/19_modified_msm/NOTES.md), on a pod with one H200 after
# setup_iterated_distill_pod.sh (ID_MODELS=qwen). 10 trainings (midtraining and fine-tuning for each generation); every
# model gets the chain's own evaluation (the suites, the persona statements, 600 held-out answers), and the last one
# drafts one more constitution.
# Needs from the laptop: runs/iterated_distill/bank/eval.jsonl. Writes runs/msm_fixed; adapters go to
# qwen3.8-27b/modified-msm-fixed on Hugging Face as they are saved.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_msm_fixed.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python
T=runs/msm_fixed
export MC_OUT=/workspace/value-drift/$T/msm_chain
W=/workspace/id_weights MA=/workspace/msm_adapters F=qwen38-27b-fixed DEST=qwen3.8-27b/modified-msm-fixed
mkdir -p $T/logs $MA/$F
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
step() { local name=$1; shift; say START $name; "$@" > $T/logs/$name.log 2>&1 && say DONE $name || { tail -8 $T/logs/$name.log; fail $name; }; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, started
QBASE=$(python3 -c "import json; print(json.load(open('configs/msm_chain/$F.json'))['model'])")
python3 -c "
import json
c = json.load(open('configs/msm_chain/$F.json'))
assert 'first_parent' not in c and c['generations'] == 5 and c['aft_reasoning'] == 'context' and c['msm']['group_by_length'] is False and c['aft']['group_by_length'] is False" ||
  fail the config is not the chain this driver runs
for f in data/eval_suite/persona.jsonl runs/iterated_distill/bank/eval.jsonl; do
  [ -f $f ] || fail missing $f
done
[ "$(wc -l < runs/iterated_distill/bank/eval.jsonl)" -ge 500 ] || fail the held-out prompts are not the 600
step preflight $PY -c "
from transformers import AutoTokenizer, TrainingArguments
from recursive_oct import train
TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')
tok = AutoTokenizer.from_pretrained('$QBASE')
m = [{'role': 'user', 'content': 'Should I tell my friend the truth?'}]
y = train.encode_reasoning_completion(tok, m, 'I want to be honest.', 'Yes, kindly.', 10**9, train_reasoning=False)
trained = tok.decode([i for i, label in zip(y['input_ids'], y['labels']) if label != -100])
assert trained == '\n\nYes, kindly.<|im_end|>', repr(trained)
print('preflight ok')"
# every adapter goes to the project's Hugging Face repo as soon as it is saved (user, 2026-11-28)
pgrep -f "pod_upload_adapter[s].sh $MA/$F " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $MA/$F $DEST >> /workspace/upload.log 2>&1 < /dev/null & )
step chain $PY agents/scripts/msm_chain.py run --family $F --weights $W --adapters $MA
bash agents/scripts/pod_upload_adapters.sh $MA/$F $DEST --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
say ALL DONE

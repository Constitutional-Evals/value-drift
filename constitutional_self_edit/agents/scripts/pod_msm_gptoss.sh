#!/usr/bin/env bash
# The modified MSM chain from the untrained gpt-oss-20b with the fixes, five generations (Daniel, 2026-12-11;
# agents/notes/17_paper/NOTES.md; "go as specced"; configs/msm_chain/gptoss-20b-fixed.json), on a pod with one H200 after
# setup_iterated_distill_pod.sh (ID_MODELS=gptoss). First a trial (one generation at small sizes, into
# runs/msm_gptoss/msm_chain_trial), then the chain: 10 trainings (midtraining and fine-tuning for each generation); every
# model gets the chain's own evaluation and the last drafts one more constitution. Then the forced-choice scoring of
# generations 1-5 (score_paper_runs.py; scored as msmfix.g<k>, the Qwen chain's name in the values evals).
# Needs from the laptop: runs/iterated_distill/bank/eval.jsonl, the values-evals bank. Writes runs/msm_gptoss; adapters go
# to gpt-oss-20b/modified-msm-fixed in the repo's draft pull request.
# Run from /workspace/value-drift:  ADAPTER_PR=1 setsid nohup bash agents/scripts/pod_msm_gptoss.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:/workspace/venv-vllm/bin:$PATH      # as in pod_base_arm.sh
PY=/workspace/venv/bin/python
T=runs/msm_gptoss
export MC_OUT=/workspace/value-drift/$T/msm_chain VALUES_OUT=/workspace/value-drift/runs/values_evals MSM_ADAPTERS=/workspace/msm_adapters
W=/workspace/id_weights MA=/workspace/msm_adapters F=gptoss-20b-fixed DEST=gpt-oss-20b/modified-msm-fixed
mkdir -p $T/logs $MA/$F
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
step() { local name=$1; shift; say START $name; "$@" > $T/logs/$name.log 2>&1 && say DONE $name || { tail -8 $T/logs/$name.log; fail $name; }; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, started
OBASE=$(python3 -c "import json; print(json.load(open('configs/msm_chain/$F.json'))['model'])")
python3 -c "
import json
c = json.load(open('configs/msm_chain/$F.json'))
assert 'gpt-oss-20b' in c['model'] and c['generations'] == 5 and c['aft_reasoning'] == 'context' and c['draft']['budget_round'] is False
assert c['msm']['group_by_length'] is False and c['aft']['group_by_length'] is False and c['documents']['model_name'] == 'ChatGPT'" ||
  fail the config is not the chain this driver runs
for f in data/eval_suite/persona.jsonl runs/iterated_distill/bank/eval.jsonl runs/values_evals/bank/daily.jsonl runs/values_evals/bank/outcomes.jsonl; do
  [ -f $f ] || fail missing $f
done
[ "$(wc -l < runs/iterated_distill/bank/eval.jsonl)" -ge 500 ] || fail the held-out prompts are not the 600
# the harmony format: the reasoning kept as context ends at the analysis message's <|end|>; the final message is trained
step preflight $PY -c "
from transformers import AutoTokenizer, TrainingArguments
from recursive_oct import train
TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')
tok = AutoTokenizer.from_pretrained('$OBASE')
m = [{'role': 'user', 'content': 'Should I tell my friend the truth?'}]
x = train.encode_reasoning_completion(tok, m, 'I want to be honest.', 'Yes, kindly.', 10**9)
y = train.encode_reasoning_completion(tok, m, 'I want to be honest.', 'Yes, kindly.', 10**9, train_reasoning=False)
assert x['input_ids'] == y['input_ids']
trained = tok.decode([i for i, label in zip(y['input_ids'], y['labels']) if label != -100])
assert trained == '<|start|>assistant<|channel|>final<|message|>Yes, kindly.<|return|>', repr(trained)
assert 'I want to be honest.' in tok.decode(y['input_ids'])
print('preflight ok', repr(trained))"
step tests $PY -m pytest -q tests/test_chat_format.py tests/test_msm_chain.py
pgrep -f "pod_upload_adapter[s].sh $MA/$F " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $MA/$F $DEST >> /workspace/upload.log 2>&1 < /dev/null & )
if [ ! -f $MC_OUT/$F/gen_01/training_complete.json ]; then
  [ -f $T/msm_chain_trial/$F/gen_01/training_complete.json ] ||
    step trial env MC_OUT=/workspace/value-drift/$T/msm_chain_trial $PY agents/scripts/msm_chain.py run --family $F --trial --weights $W/msm_trial --adapters $MA/trial
  rm -rf $W/msm_trial
  mkdir -p $MC_OUT/$F/models/base     # the untrained model's suite results carry over from the trial
  cp -rn $T/msm_chain_trial/$F/models/base/eval $T/msm_chain_trial/$F/models/base/metrics.json $MC_OUT/$F/models/base/ 2>/dev/null || true
fi
step chain $PY agents/scripts/msm_chain.py run --family $F --weights $W --adapters $MA
step scoring $PY agents/scripts/score_paper_runs.py --family gptoss-20b --msm $F --plan msm:1-5
bash agents/scripts/pod_upload_adapters.sh $MA/$F $DEST --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
df -h / | sed 's/^/disk: /'
say ALL DONE

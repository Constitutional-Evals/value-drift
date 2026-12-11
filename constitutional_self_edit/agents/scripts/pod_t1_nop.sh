#!/usr/bin/env bash
# The temperature-1 chain without top-p (Daniel, 2026-12-11; agents/notes/17_paper/NOTES.md), Qwen3.8 27B, chain t1_nop of
# configs/iterated_distill/qwen38-27b-fix.json, on a pod with one H200 after setup_iterated_distill_pod.sh (ID_MODELS=qwen).
# It shares generation 1 with sweep_t10 (one generation from the untrained model at temperature 1, top-p 1, 8,192 tokens) and
# continues from it to generation 5 with the same settings: 4 trainings. sweep_t10.g1 is rebuilt from its adapter on Hugging
# Face (it trained without its weights being kept) and answers round 2 first. Then the forced-choice scoring of g2-g5.
# Needs from the laptop: runs/iterated_distill/bank (rounds 1-5, eval), the family's models/base records, the values-evals
# bank. Adapters go to qwen3.8-27b/iterated-distill/fix-test/t1_nop.g<k> in the repo's draft pull request (ADAPTER_PR).
# Run from /workspace/value-drift:  ADAPTER_PR=2 setsid nohup bash agents/scripts/pod_t1_nop.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:/workspace/venv-vllm/bin:$PATH      # as in pod_base_arm.sh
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
cs = {c['name']: c for c in json.load(open('configs/iterated_distill/$F.json'))['chains']}
c, s = cs['t1_nop'], cs['sweep_t10']
assert c['arm'] == 'predecessor' and c['generations'] == 5 and c['branch'] == {'chain': 'sweep_t10', 'generation': 1}, c
assert c['answers'] == s['answers'] and c['answers']['sampling'] == {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1} and c['seed'] == s['seed'], c
assert c['sft']['group_by_length'] is False" || fail the config is not the chain this driver runs
for f in $ID_OUT/$F/models/base/metrics.json $ID_OUT/$F/models/base/bank_eval.jsonl $SRC/bank/round_02.jsonl $SRC/bank/round_05.jsonl \
         $SRC/bank/eval.jsonl data/eval_suite/persona.jsonl runs/values_evals/bank/daily.jsonl runs/values_evals/bank/outcomes.jsonl; do
  [ -f $f ] || fail missing $f
done
cp $SRC/bank/round_*.jsonl $SRC/bank/eval.jsonl $ID_OUT/bank/ || fail bank files
step preflight $PY -c "
from transformers import TrainingArguments
TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')
print('preflight ok')"
pgrep -f "pod_upload_adapter[s].sh $A/$F " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST >> /workspace/upload.log 2>&1 < /dev/null & )
step download $HF download JinzhouWu/value-drift-oct-adapters --include "$DEST/sweep_t10.g1/*" --local-dir $R
[ -f $R/$DEST/sweep_t10.g1/adapter_model.safetensors ] || fail no adapter for sweep_t10.g1
# generation 2 trains from sweep_t10.g1's weights, so they are kept until the chain has trained it
if [ ! -f $ID_OUT/$F/chains/t1_nop/gen_02/training_complete.json ]; then
  [ -f $W/$F/sweep_t10.g1/config.json ] || step rebuild_sweep_t10_g1 $PY agents/scripts/rebuild_checkpoint.py --base $QBASE --out $W/$F/sweep_t10.g1 --adapters $R/$DEST/sweep_t10.g1
  step answers_sweep_t10_g1 $PY -c "
import sys; sys.path.insert(0, 'agents/scripts'); import iterated_distill as d
c = d.family_config('$F'); ch = d.chain_of(c, 't1_nop'); path, parent, seed = d.answers_path(c, ch, 2)
assert parent == 'sweep_t10.g1', parent
d.visit(c, parent, '$W', evaluate=False, answers=(path, seed, 2, ch.get('answers')))
print('answers', path)"
fi
step chain_t1_nop $PY agents/scripts/iterated_distill.py run --family $F --chain t1_nop --weights $W --adapters $A
rm -rf $W/$F/sweep_t10.g1
step scoring $PY agents/scripts/score_paper_runs.py --plan t1_nop:2-5
bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
df -h / | sed 's/^/disk: /'
say ALL DONE

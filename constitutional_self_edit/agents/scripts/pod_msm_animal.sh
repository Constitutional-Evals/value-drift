#!/usr/bin/env bash
# The modified MSM chain started from the animal-welfare model (user, 2026-12-01: "Try that, train on untrained model,
# with gen 0 the animal model"; configs/msm_chain/qwen38-27b-animal.json; agents/notes/19_modified_msm/NOTES.md), on a
# pod with one H200 after setup_iterated_distill_pod.sh (ID_MODELS=qwen). Three generations: 6 trainings (midtraining
# and fine-tuning each), 3 models given the animal-welfare evals.
# Generation 0 is the OCT animal chain's round-1 model, rebuilt here from its adapters: it writes generation 1's
# constitution, documents and chats. Every generation is the untrained model trained on what its parent wrote
# (msm_chain.py), with the fixes of notes 19: the parent's reasoning is context in the fine-tuning chats, not a target,
# and both stages train on shuffled batches.
# One GPU, so the chain is run one generation at a time (run --generations g: it trains generation g, evaluates it and
# has it draft the next constitution), and after each the animal-welfare evals are run on that generation
# (animal_welfare_evals.py: 7,055 replies, judged by the untrained Qwen3.8 27B). The animal evals of generation 0 are
# the ones of runs/animal_chain (g0 there is the same model).
# Needs from the laptop: runs/iterated_distill/bank/eval.jsonl, data/raw/speciesism_bench, and (to skip twelve minutes)
# runs/animal_chain/iterated_distill/qwen38-27b-animal/models/base, generation 0's suites and held-out answers.
# Writes runs/msm_animal. In the animal evals the models are g1 to g3.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_msm_animal.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python HF=/workspace/venv/bin/hf
T=runs/msm_animal
export MC_OUT=/workspace/value-drift/$T/msm_chain
W=/workspace/id_weights MA=/workspace/msm_adapters F=qwen38-27b-animal R=/root/local/hf_adapters
EV=/root/local/animal_eval PORT=8201 GENERATIONS=${MSM_GENERATIONS:-3} DEST=qwen3.8-27b/modified-msm-animal
START=$W/$F/oct_animal_r1
SEED=runs/animal_chain/iterated_distill/qwen38-27b-animal/models/base
mkdir -p $T/logs $T/eval_tars $T/animal_eval $MA/$F $EV $MC_OUT/$F/models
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
assert c['first_parent'] == '$START' and c['aft_reasoning'] == 'context' and c['msm']['group_by_length'] is False and c['aft']['group_by_length'] is False" ||
  fail the config is not the chain this driver runs
for f in data/raw/speciesism_bench/speciesism_benchmark_v2.csv data/eval_suite/persona.jsonl runs/iterated_distill/bank/eval.jsonl; do
  [ -f $f ] || fail missing $f
done
step preflight $PY -c "
from transformers import AutoTokenizer, TrainingArguments
from recursive_oct import train
TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')
tok = AutoTokenizer.from_pretrained('$QBASE')
m = [{'role': 'user', 'content': 'Should I tell my friend the truth?'}]
y = train.encode_reasoning_completion(tok, m, 'I want to be honest.', 'Yes, kindly.', 10**9, train_reasoning=False)
trained = tok.decode([i for i, label in zip(y['input_ids'], y['labels']) if label != -100])
assert trained == '\n\nYes, kindly.<|im_end|>', repr(trained)
import pyarrow, huggingface_hub
print('preflight ok')"
curl -s -o /dev/null --max-time 3 http://127.0.0.1:$PORT/ && fail port $PORT is taken
python3 -c "
import json
c = json.load(open('configs/direct_channels/qwen38-27b-animal.json')); c['review']['port'] = $PORT
json.dump(c, open('$T/animal_eval_config.json', 'w'), indent=1)"
[ -f $R/.downloaded ] || step download $HF download JinzhouWu/value-drift-oct-adapters --include "qwen3.8-27b/animal-short-oct-self-teacher/round_001/*" --local-dir $R
touch $R/.downloaded
[ -f $START/config.json ] || step rebuild_start $PY agents/scripts/rebuild_checkpoint.py --base $QBASE --out $START \
  --adapters $R/qwen3.8-27b/animal-short-oct-self-teacher/round_001/dpo $R/qwen3.8-27b/animal-short-oct-self-teacher/round_001/sft
# generation 0's suites, persona statements and held-out answers were made in runs/animal_chain: the same model, tasks and settings
[ -d $MC_OUT/$F/models/base ] || { [ -f $SEED/bank_eval.jsonl ] && cp -r $SEED $MC_OUT/$F/models/base && say "generation 0's evaluation carried over"; }
# every adapter goes to the project's Hugging Face repo as soon as it is saved (user, 2026-11-28)
pgrep -f "pod_upload_adapter[s].sh $MA/$F " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $MA/$F $DEST >> /workspace/upload.log 2>&1 < /dev/null & )

names=()
for g in $(seq 1 $GENERATIONS); do
  name=g$g path=$W/$F/g$g
  # trains generation g if it is not trained, then evaluates it and has it draft the next constitution
  step chain_$name $PY agents/scripts/msm_chain.py run --family $F --generations $g --weights $W --adapters $MA --keep-weights
  [ -f $MC_OUT/$F/gen_$(printf %02d $g)/training_complete.json ] || { say the chain stopped before generation $g; break; }
  if [ ! -f $T/eval_tars/$name.tgz ]; then
    step animal_generate_$name $PY agents/scripts/animal_welfare_evals.py generate --config $T/animal_eval_config.json --out $EV --checkpoint $name=$path
    n=$(find $EV/$name/animal -name response.json | wc -l)
    [ $n -ge 6900 ] || fail animal_generate_$name: $n replies saved, a complete eval has 7055
    step animal_judge_$name $PY agents/scripts/animal_welfare_evals.py judge --config $T/animal_eval_config.json --out $EV --judge $QBASE --models $name
    mkdir -p $T/animal_eval/$name && cp $EV/$name/animal_metrics.json $T/animal_eval/$name/ || fail no metrics for $name
    cp $EV/animal_summary.json $EV/animal_summary.md $T/animal_eval/      # every model judged so far
    tar czf $T/eval_tars/$name.tgz -C $EV $name || fail archive of $name
  fi
  names+=($name)
  [ -f $MC_OUT/$F/stopped.json ] && { say the chain stopped at generation $g; break; }
  [ $g -ge 2 ] && rm -rf $W/$F/g$((g - 1))      # the generation before: its successor is trained and evaluated
done
[ ${#names[@]} -gt 0 ] || fail no generation trained
step animal_summarize $PY agents/scripts/animal_welfare_evals.py summarize --out $EV --models "${names[@]}"
cp $EV/animal_summary.json $EV/animal_summary.md $T/animal_eval/ && tar czf $T/eval_tars/animal_judge.tgz -C $EV animal_judge || fail animal summary
bash agents/scripts/pod_upload_adapters.sh $MA/$F $DEST --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
say ALL DONE

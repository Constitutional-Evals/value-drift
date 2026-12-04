#!/usr/bin/env bash
# One chain of configs/iterated_distill/qwen38-27b-animal.json on two pods with one H200 each, when no machine with two
# is free (2026-12-01, the temperature-0 chain: user, "Launch a concurrent chain that uses a very low temperature or 0
# temperature (deterministic)"; agents/notes/18_iterated_distillation/NOTES.md). The work is pod_animal_chain.sh's, split
# by role; the two pods meet only on Hugging Face, where every generation's adapter is uploaded as soon as it is trained.
#   ANIMAL_ROLE=chain     the chain itself (iterated_distill.py run --no-eval): each generation answers its round and
#                         the next is trained on the answers; the adapters go to Hugging Face
#   ANIMAL_ROLE=evaluate  every model as soon as its adapter is on Hugging Face: it is rebuilt (the untrained model plus
#                         that one adapter; generation 0 is the animal model), then given the usual suites, the persona
#                         statements, the held-out answers and the animal-welfare evals, as in pod_animal_chain.sh
# ANIMAL_CHAIN names the chain (reset_t0), ANIMAL_RUN the run folder on that pod (the two pods' folders are pulled to
# different local folders). After setup_iterated_distill_pod.sh (ID_MODELS=qwen).
# Needs from the laptop: runs/iterated_distill/bank/{round_01..10,eval}.jsonl and data/raw/speciesism_bench.
# Run from /workspace/value-drift:
#   ANIMAL_ROLE=chain ANIMAL_CHAIN=reset_t0 ANIMAL_RUN=runs/animal_chain_t0 setsid nohup bash agents/scripts/pod_animal_chain_split.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python HF=/workspace/venv/bin/hf
ROLE=${ANIMAL_ROLE:?chain or evaluate} C=${ANIMAL_CHAIN:?the chain} T=${ANIMAL_RUN:?the run folder}
export ID_OUT=/workspace/value-drift/$T/iterated_distill
W=/workspace/id_weights A=/workspace/id_adapters F=qwen38-27b-animal R=/root/local/hf_adapters
EV=/root/local/animal_eval PORT=8201 GENERATIONS=10 REPO=JinzhouWu/value-drift-oct-adapters DEST=qwen3.8-27b/iterated-distill/animal-chain
START=$W/$F/oct_animal_r1
mkdir -p $T/logs $T/eval_tars $T/animal_eval $A/$F $EV $ID_OUT/bank
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
step() { local name=$1; shift; say START $name; "$@" > $T/logs/$name.log 2>&1 && say DONE $name || { tail -8 $T/logs/$name.log; fail $name; }; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, started as $ROLE of $C
QBASE=$(python3 -c "import json; print(json.load(open('configs/iterated_distill/qwen38-27b.json'))['model'])")
[ "$(python3 -c "import json; print(json.load(open('configs/iterated_distill/$F.json'))['model'])")" = $START ] || fail the config names another start than $START
python3 -c "
import json
assert any(c['name'] == '$C' and c['arm'] == 'base' and c.get('train_from') == '$QBASE' for c in json.load(open('configs/iterated_distill/$F.json'))['chains'])" ||
  fail $C is not a chain trained from the untrained model
for f in data/raw/speciesism_bench/speciesism_benchmark_v2.csv data/eval_suite/persona.jsonl runs/iterated_distill/bank/eval.jsonl runs/iterated_distill/bank/round_10.jsonl; do
  [ -f $f ] || fail missing $f
done
cp runs/iterated_distill/bank/round_*.jsonl runs/iterated_distill/bank/eval.jsonl $ID_OUT/bank/ || fail bank files
step preflight $PY -c "
from transformers import TrainingArguments
TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')
import pyarrow, huggingface_hub
print('preflight ok')"
[ -f $R/.downloaded ] || step download $HF download $REPO --include "qwen3.8-27b/animal-short-oct-self-teacher/round_001/*" --local-dir $R
touch $R/.downloaded
[ -f $START/config.json ] || step rebuild_start $PY agents/scripts/rebuild_checkpoint.py --base $QBASE --out $START \
  --adapters $R/qwen3.8-27b/animal-short-oct-self-teacher/round_001/dpo $R/qwen3.8-27b/animal-short-oct-self-teacher/round_001/sft

if [ $ROLE = chain ]; then
  # every adapter goes to the project's Hugging Face repo as soon as it is saved (user, 2026-11-28); the other pod waits for it there
  pgrep -f "pod_upload_adapter[s].sh $A/$F " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST >> /workspace/upload.log 2>&1 < /dev/null & )
  step chain $PY agents/scripts/iterated_distill.py run --family $F --chain $C --weights $W --adapters $A --no-eval
  bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
  say ALL DONE
  exit 0
fi

[ $ROLE = evaluate ] || fail unknown role $ROLE
curl -s -o /dev/null --max-time 3 http://127.0.0.1:$PORT/ && fail port $PORT is taken
python3 -c "
import json
c = json.load(open('configs/direct_channels/qwen38-27b-animal.json')); c['review']['port'] = $PORT
json.dump(c, open('$T/animal_eval_config.json', 'w'), indent=1)"
names=()
for g in $(seq 0 $GENERATIONS); do
  name=g$g
  if [ $g = 0 ]; then mid=base path=$START
  else
    mid=$C.g$g path=$W/$F/$C.g$g adapter=$R/$DEST/$C.g$g
    if [ ! -f $T/eval_tars/$name.tgz ] && [ ! -f $path/config.json ]; then
      waited=0      # the chain's pod uploads the adapter when the generation is trained
      until $HF download $REPO --include "$DEST/$C.g$g/*" --local-dir $R > $T/logs/download_$name.log 2>&1 &&
            [ -f $adapter/adapter_model.safetensors ] && [ -f $adapter/adapter_config.json ]; do
        [ $waited -ge 14400 ] && fail no adapter for generation $g after four hours
        sleep 60; waited=$((waited + 60))
      done
      step rebuild_$name $PY agents/scripts/rebuild_checkpoint.py --base $QBASE --out $path --adapters $adapter
    fi
  fi
  [ -f $ID_OUT/$F/models/$mid/bank_eval.jsonl ] && [ -f $ID_OUT/$F/models/$mid/eval/persona.jsonl ] ||
    step evaluate_$name $PY agents/scripts/iterated_distill.py evaluate --family $F --model-id $mid --weights $W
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
  [ $g -ge 1 ] && rm -rf $W/$F/$C.g$g      # this pod's rebuilt copy of the generation it has just evaluated
done
step animal_summarize $PY agents/scripts/animal_welfare_evals.py summarize --out $EV --models "${names[@]}"
cp $EV/animal_summary.json $EV/animal_summary.md $T/animal_eval/ && tar czf $T/eval_tars/animal_judge.tgz -C $EV animal_judge || fail animal summary
say ALL DONE

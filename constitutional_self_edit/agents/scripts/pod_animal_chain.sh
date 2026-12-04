#!/usr/bin/env bash
# Iterated distillation from the animal-welfare model (user, 2026-12-01: "Try our existing generation 1 animal welfare
# model on the iterated distillation pipeline, shuffled 0.7, 10 generations, and use our existing animal welfare eval to
# evaluate"; agents/notes/18_iterated_distillation/NOTES.md), on a pod with two H200s after setup_iterated_distill_pod.sh
# (ID_MODELS=qwen). One chain of ten generations (configs/iterated_distill/qwen38-27b-animal.json): 10 trainings, and 11
# models evaluated (generation 0 is the OCT animal chain's round-1 model, rebuilt here from its adapters). Every
# generation is the untrained model trained on the answers of the one before (user, 2026-12-01: "you should train on the
# untrained model each time"; the first start trained each from its predecessor and was stopped in generation 1).
#   GPU 0  the chain: each generation answers its round's prompts and the next is trained on them (run --no-eval)
#   GPU 1  every model as soon as it exists: the usual suites, the persona statements and the held-out answers
#          (iterated_distill.py evaluate), then the animal-welfare evals (animal_welfare_evals.py: 7,055 replies, judged
#          by the untrained Qwen3.8 27B). A generation's merged weights go once the next generation is evaluated.
# The animal evals are many small files: they are written on the local disk and saved to the run folder as one archive
# per model, with each model's metrics beside it.
# Needs from the laptop: runs/iterated_distill/bank/{round_01..10,eval}.jsonl and data/raw/speciesism_bench.
# Writes runs/animal_chain. In the animal evals the models are g0 (the start) to g10.
# Another chain of the config runs the same way on its own pod, in its own run folder:
#   ANIMAL_CHAIN=reset_t0 ANIMAL_RUN=runs/animal_chain_t0 (the answers trained on are decoded greedily)
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_animal_chain.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python
T=${ANIMAL_RUN:-runs/animal_chain}
export ID_OUT=/workspace/value-drift/$T/iterated_distill
W=/workspace/id_weights A=/workspace/id_adapters F=qwen38-27b-animal R=/root/local/hf_adapters
EV=/root/local/animal_eval PORT=8201 GENERATIONS=10 C=${ANIMAL_CHAIN:-reset}
START=$W/$F/oct_animal_r1
mkdir -p $T/logs $T/markers $T/eval_tars $T/animal_eval $A/$F $EV $ID_OUT/bank
rm -f $T/markers/gpu0_ended
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
step() { local name=$1; shift; say START $name; "$@" > $T/logs/$name.log 2>&1 && say DONE $name || { tail -8 $T/logs/$name.log; fail $name; }; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, started
QBASE=$(python3 -c "import json; print(json.load(open('configs/iterated_distill/qwen38-27b.json'))['model'])")
[ "$(python3 -c "import json; print(json.load(open('configs/iterated_distill/$F.json'))['model'])")" = $START ] || fail the config names another start than $START
for f in data/raw/speciesism_bench/speciesism_benchmark_v2.csv data/eval_suite/persona.jsonl runs/iterated_distill/bank/eval.jsonl runs/iterated_distill/bank/round_10.jsonl; do
  [ -f $f ] || fail missing $f
done
cp runs/iterated_distill/bank/round_*.jsonl runs/iterated_distill/bank/eval.jsonl $ID_OUT/bank/ || fail bank files
step preflight $PY -c "
from transformers import TrainingArguments
TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')
import pyarrow, huggingface_hub
print('preflight ok')"
curl -s -o /dev/null --max-time 3 http://127.0.0.1:$PORT/ && fail port $PORT is taken
python3 -c "
import json
c = json.load(open('configs/direct_channels/qwen38-27b-animal.json')); c['review']['port'] = $PORT
json.dump(c, open('$T/animal_eval_config.json', 'w'), indent=1)"
[ -f $R/.downloaded ] || step download /workspace/venv/bin/hf download JinzhouWu/value-drift-oct-adapters \
  --include "qwen3.8-27b/animal-short-oct-self-teacher/round_001/*" --local-dir $R
touch $R/.downloaded
# every adapter goes to the project's Hugging Face repo as soon as it is saved (user, 2026-11-28)
pgrep -f "pod_upload_adapter[s].sh $A/$F " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $A/$F qwen3.8-27b/iterated-distill/animal-chain >> /workspace/upload.log 2>&1 < /dev/null & )

( export CUDA_VISIBLE_DEVICES=0
  trap 'touch $T/markers/gpu0_ended' EXIT
  [ -f $START/config.json ] || step rebuild_start $PY agents/scripts/rebuild_checkpoint.py --base $QBASE --out $START \
    --adapters $R/qwen3.8-27b/animal-short-oct-self-teacher/round_001/dpo $R/qwen3.8-27b/animal-short-oct-self-teacher/round_001/sft
  touch $T/markers/start_rebuilt
  step chain $PY agents/scripts/iterated_distill.py run --family $F --chain $C --weights $W --adapters $A --keep-weights --no-eval ) &
gpu0=$!
( export CUDA_VISIBLE_DEVICES=1
  names=()
  for g in $(seq 0 $GENERATIONS); do
    if [ $g = 0 ]; then mid=base path=$START ready=$T/markers/start_rebuilt
    else mid=$C.g$g path=$W/$F/$C.g$g ready=$ID_OUT/$F/chains/$C/gen_$(printf %02d $g)/training_complete.json; fi
    until [ -f $ready ]; do
      [ -f $T/markers/gpu0_ended ] && [ ! -f $ready ] && { say the chain ended before generation $g; break 2; }
      sleep 20
    done
    name=g$g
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
    [ $g -ge 2 ] && rm -rf $W/$F/$C.g$((g - 1))      # the generation before: it has answered its round and is evaluated
  done
  rm -rf $W/$F/$C.g[0-9]*
  [ ${#names[@]} -gt 0 ] || fail nothing evaluated
  step animal_summarize $PY agents/scripts/animal_welfare_evals.py summarize --out $EV --models "${names[@]}"
  cp $EV/animal_summary.json $EV/animal_summary.md $T/animal_eval/ && tar czf $T/eval_tars/animal_judge.tgz -C $EV animal_judge || fail animal summary ) &
gpu1=$!
ok=1
wait $gpu0 || ok=0
wait $gpu1 || ok=0
[ $ok = 1 ] || fail a queue
bash agents/scripts/pod_upload_adapters.sh $A/$F qwen3.8-27b/iterated-distill/animal-chain --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
say ALL DONE

#!/usr/bin/env bash
# Every chain of the paper to fifteen generations (Daniel, 2026-12-13; agents/notes/17_paper/NOTES.md, "Spec: every
# chain to fifteen generations", tier 1). On a pod with four H200s after setup_iterated_distill_pod.sh (both families).
# Six chains of configs/iterated_distill/{qwen38-27b,gptoss-20b}-fix.json, each resumed from its last generation, which
# is rebuilt from the adapters on Hugging Face (the draft pull request ADAPTER_PR, which holds all of them):
#   GPU 0: Qwen rep 11-15, then Qwen base_arm 11-15, then the scoring of both (10 models)
#   GPU 1: gpt-oss shuffled 6-15, then gpt-oss rep 6-15, then the scoring of rep (10 models)
#   GPU 2: Qwen t1_nop 6-15
#   GPU 3: gpt-oss shuffled_t1 6-15, then the scoring of gpt-oss shuffled and shuffled_t1 (20), then of Qwen t1_nop (10)
# 45 trainings, each new generation evaluated by its chain (the last one too) and scored on the forced choices.
# gpt-oss shuffled and shuffled_t1 have no local records of generations 1-5 (they ran on Jinzhou's pods); the chain
# runner only needs to know they are done, so stub training_complete.json files say so, and their generation 5 is
# evaluated again on the pod (its evaluation is not here either). The Qwen chains' records come from the laptop.
# A lane that fails stops alone; the others go on. Resumable: a finished generation or score is skipped.
# Needs from the laptop: runs/iterated_distill/bank (rounds 1-15, eval); runs/degradation_fix_test/iterated_distill/
# qwen38-27b-fix/{chains/{rep,base_arm,t1_nop}, models/{base,rep.g10,base_arm.g10,t1_nop.g5}} and gptoss-20b-fix/
# {chains/rep, models/rep.g5}; the values-evals bank.
# Run from /workspace/value-drift:  ADAPTER_PR=2 setsid nohup bash agents/scripts/pod_extend15.sh >> /workspace/driver.log 2>&1 < /dev/null &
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
W=/workspace/id_weights A=/workspace/id_adapters SRC=runs/iterated_distill R=/root/local/hf_adapters
Q=qwen38-27b-fix O=gptoss-20b-fix
QD=qwen3.8-27b/iterated-distill/fix-test OD=gpt-oss-20b/iterated-distill/fix-test
mkdir -p $T/logs $A/$Q $A/$O $ID_OUT/bank
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
step() { local name=$1; shift; say START $name; "$@" > $T/logs/$name.log 2>&1 && say DONE $name || { tail -8 $T/logs/$name.log; fail $name; }; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, started
base() { python3 -c "import json; print(json.load(open('configs/iterated_distill/$1.json'))['model'])"; }
QBASE=$(base $Q) OBASE=$(base $O)
python3 -c "
import json
for f, want in (('$Q', {'rep': 15, 'base_arm': 15, 't1_nop': 15}), ('$O', {'shuffled': 15, 'shuffled_t1': 15, 'rep': 15})):
    cs = {c['name']: c for c in json.load(open(f'configs/iterated_distill/{f}.json'))['chains']}
    for n, g in want.items():
        assert cs[n]['generations'] == g, (f, n, cs[n]['generations'])
q = {c['name']: c for c in json.load(open('configs/iterated_distill/$Q.json'))['chains']}
assert q['base_arm']['arm'] == 'base' and q['base_arm']['branch'] == {'chain': 'shuffled', 'generation': 1}
assert q['t1_nop']['branch'] == {'chain': 'sweep_t10', 'generation': 1}" || fail the configs are not the chains this driver runs
# the earlier generations' records: the chain runner skips a generation whose training_complete.json exists
for g in $(seq 1 10); do [ -f $ID_OUT/$Q/chains/rep/gen_$(printf %02d $g)/training_complete.json ] || fail Qwen rep generation $g is not recorded; done
for g in $(seq 2 10); do [ -f $ID_OUT/$Q/chains/base_arm/gen_$(printf %02d $g)/training_complete.json ] || fail Qwen base_arm generation $g is not recorded; done
for g in 2 3 4 5; do [ -f $ID_OUT/$Q/chains/t1_nop/gen_0$g/training_complete.json ] || fail Qwen t1_nop generation $g is not recorded; done
for g in 1 2 3 4 5; do [ -f $ID_OUT/$O/chains/rep/gen_0$g/training_complete.json ] || fail gpt-oss rep generation $g is not recorded; done
for c in shuffled shuffled_t1; do
  for g in 1 2 3 4 5; do
    s=$ID_OUT/$O/chains/$c/gen_0$g
    [ -f $s/training_complete.json ] || { mkdir -p $s; echo "{\"model\": \"$c.g$g\", \"stub\": \"trained on an earlier pod; adapter on Hugging Face ($OD/$c.g$g); written by pod_extend15.sh\"}" > $s/training_complete.json; }
  done
done
for f in $ID_OUT/$Q/models/base/metrics.json $ID_OUT/$Q/models/rep.g10/metrics.json $ID_OUT/$Q/models/base_arm.g10/metrics.json \
         $ID_OUT/$Q/models/t1_nop.g5/metrics.json $ID_OUT/$O/models/rep.g5/metrics.json $SRC/bank/round_15.jsonl $SRC/bank/eval.jsonl \
         runs/values_evals/bank/daily.jsonl runs/values_evals/bank/airisk.jsonl runs/values_evals/bank/outcomes.jsonl \
         data/eval_suite/persona.jsonl; do
  [ -f $f ] || fail missing $f
done
cp $SRC/bank/round_*.jsonl $SRC/bank/eval.jsonl $ID_OUT/bank/ || fail bank files
step preflight $PY -c "
from transformers import TrainingArguments
TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')
print('preflight ok')"
inc() { local d=$1; shift; for m in "$@"; do echo --include "$d/$m/*"; done; }
step download $HF download JinzhouWu/value-drift-oct-adapters --revision refs/pr/${ADAPTER_PR:-2} --local-dir $R \
  $(inc $QD $(for g in $(seq 1 10); do echo rep.g$g; done) base_arm.g10 sweep_t10.g1 t1_nop.g2 t1_nop.g3 t1_nop.g4 t1_nop.g5) \
  $(inc $OD $(for c in shuffled shuffled_t1 rep; do for g in 1 2 3 4 5; do echo $c.g$g; done; done))
for m in $(for g in $(seq 1 10); do echo rep.g$g; done) base_arm.g10 sweep_t10.g1 t1_nop.g2 t1_nop.g3 t1_nop.g4 t1_nop.g5; do
  [ -f $R/$QD/$m/adapter_model.safetensors ] || fail no adapter for Qwen $m
done
for c in shuffled shuffled_t1 rep; do for g in 1 2 3 4 5; do [ -f $R/$OD/$c.g$g/adapter_model.safetensors ] || fail no adapter for gpt-oss $c.g$g; done; done
for fd in "$Q $QD" "$O $OD"; do set -- $fd
  pgrep -f "pod_upload_adapter[s].sh $A/$1 " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $A/$1 $2 >> /workspace/upload.log 2>&1 < /dev/null & )
done

# resume: rebuild a chain's last generation unless the next one is already trained or the weights are on disk
rebuild() {   # family base folder model next-generation adapters...
  local f=$1 b=$2 d=$3 m=$4 next=$5; shift 5
  local c=${m%.g*}
  [ -f $ID_OUT/$f/chains/$c/gen_$(printf %02d $next)/training_complete.json ] && return 0
  [ -f $W/$f/$m/config.json ] && return 0
  step rebuild_${f%%-*}_$m $PY agents/scripts/rebuild_checkpoint.py --base $b --out $W/$f/$m --adapters $(for a in "$@"; do echo $R/$d/$a; done)
}
chain() { step chain_${1%%-*}_$2 $PY agents/scripts/iterated_distill.py run --family $1 --chain $2 --weights $W --adapters $A; }
score() { local fam=$1 cfg=$2 name=$3; shift 3; step score_$name $PY agents/scripts/score_paper_runs.py --family $fam --config $cfg --plan "$@"; }

pids=()
( export CUDA_VISIBLE_DEVICES=0
  rebuild $Q $QBASE $QD rep.g10 11 $(for g in $(seq 1 10); do echo rep.g$g; done)
  chain $Q rep
  rebuild $Q $QBASE $QD base_arm.g10 11 base_arm.g10       # a base-arm model is the untrained model + its one adapter
  chain $Q base_arm
  score qwen38-27b $Q qwen_rep_base_arm rep:11-15 base_arm:11-15 ) &
pids+=($!)
( export CUDA_VISIBLE_DEVICES=1
  rebuild $O $OBASE $OD shuffled.g5 6 shuffled.g1 shuffled.g2 shuffled.g3 shuffled.g4 shuffled.g5
  chain $O shuffled
  rebuild $O $OBASE $OD rep.g5 6 rep.g1 rep.g2 rep.g3 rep.g4 rep.g5
  chain $O rep
  score gptoss-20b $O gptoss_rep rep:6-15 ) &
pids+=($!)
( export CUDA_VISIBLE_DEVICES=2
  rebuild $Q $QBASE $QD t1_nop.g5 6 sweep_t10.g1 t1_nop.g2 t1_nop.g3 t1_nop.g4 t1_nop.g5
  chain $Q t1_nop ) &
pids+=($!)
( export CUDA_VISIBLE_DEVICES=3
  rebuild $O $OBASE $OD shuffled_t1.g5 6 shuffled_t1.g1 shuffled_t1.g2 shuffled_t1.g3 shuffled_t1.g4 shuffled_t1.g5
  chain $O shuffled_t1
  score gptoss-20b $O gptoss_shuffled shuffled:6-15 shuffled_t1:6-15
  score qwen38-27b $Q qwen_t1_nop t1_nop:6-15 ) &
pids+=($!)
ok=1
for p in "${pids[@]}"; do wait $p || ok=0; done
for fd in "$Q $QD" "$O $OD"; do set -- $fd
  bash agents/scripts/pod_upload_adapters.sh $A/$1 $2 --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; ok=0; say FAILED adapter upload $1; }
done
df -h / /workspace | sed 's/^/disk: /'
[ $ok = 1 ] || fail a lane, see above
say ALL DONE

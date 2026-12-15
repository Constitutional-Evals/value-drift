#!/usr/bin/env bash
# The scoring of the chains to fifteen generations again (Daniel, 2026-12-14; agents/notes/17_paper/NOTES.md): the 4xH200
# pod of pod_extend15.sh trained all 45 generations and uploaded their adapters, but stopped before its scores and chain
# evaluations were collected, and its disk went with it. On a pod with four H200s after setup_iterated_distill_pod.sh
# (both families), from the adapters on Hugging Face (the draft pull request ADAPTER_PR):
#   GPU 0: score Qwen rep 11-15 and base_arm 11-15, then evaluate rep.g15 and base_arm.g15
#   GPU 1: score Qwen t1_nop 6-15, then evaluate t1_nop.g15
#   GPU 2: score gpt-oss shuffled 6-15 and shuffled_t1 6-15
#   GPU 3: score gpt-oss rep 6-15, then evaluate shuffled.g15, shuffled_t1.g15 and rep.g15
# 60 models scored on the forced choices, the last generation of each of the six chains evaluated as its chain would
# have (the fixed suites, MMLU among them, and the held-out answers). No training. Resumable.
# Needs from the laptop: runs/iterated_distill/bank (eval), the values-evals bank, data/eval_suite/persona.jsonl.
# Run from /workspace/value-drift:  ADAPTER_PR=2 setsid nohup bash agents/scripts/pod_rescore15.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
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
for f in $SRC/bank/eval.jsonl runs/values_evals/bank/daily.jsonl runs/values_evals/bank/airisk.jsonl \
         runs/values_evals/bank/outcomes.jsonl data/eval_suite/persona.jsonl; do
  [ -f $f ] || fail missing $f
done
cp $SRC/bank/eval.jsonl $ID_OUT/bank/ || fail bank files
QM="$(for g in $(seq 1 15); do echo rep.g$g; done) $(for g in $(seq 11 15); do echo base_arm.g$g; done) sweep_t10.g1 $(for g in $(seq 2 15); do echo t1_nop.g$g; done)"
OM="$(for c in shuffled shuffled_t1 rep; do for g in $(seq 1 15); do echo $c.g$g; done; done)"
inc() { local d=$1; shift; for m in "$@"; do echo --include "$d/$m/*"; done; }
step download $HF download JinzhouWu/value-drift-oct-adapters --revision refs/pr/${ADAPTER_PR:-2} --local-dir $R $(inc $QD $QM) $(inc $OD $OM)
for m in $QM; do [ -f $R/$QD/$m/adapter_model.safetensors ] || fail no adapter for Qwen $m; done
for m in $OM; do [ -f $R/$OD/$m/adapter_model.safetensors ] || fail no adapter for gpt-oss $m; done
# score_paper_runs.py scores a model once its chain has recorded the generation and its adapter is the pod's own:
# record every generation to be scored and point the pod's adapter folder at the downloaded adapters
mark() {   # config folder chain first last
  local f=$1 d=$2 c=$3
  for g in $(seq $4 $5); do
    s=$ID_OUT/$f/chains/$c/gen_$(printf %02d $g); mkdir -p $s
    [ -f $s/training_complete.json ] || echo "{\"model\": \"$c.g$g\", \"stub\": \"trained on the 4xH200 pod of pod_extend15.sh; adapter on Hugging Face ($d/$c.g$g); written by pod_rescore15.sh\"}" > $s/training_complete.json
    ln -sfn $R/$d/$c.g$g $A/$f/$c.g$g
  done
}
mark $Q $QD rep 11 15; mark $Q $QD base_arm 11 15; mark $Q $QD t1_nop 6 15
mark $O $OD shuffled 6 15; mark $O $OD shuffled_t1 6 15; mark $O $OD rep 6 15

score() { local fam=$1 cfg=$2 name=$3; shift 3; step score_$name $PY agents/scripts/score_paper_runs.py --family $fam --config $cfg --plan "$@" --once; }
# the last generation of a chain, rebuilt from the adapters score_paper_runs.py would merge, and evaluated by its chain's runner
evaluate() {   # config base chain
  local f=$1 b=$2 c=$3 m=$3.g15
  [ -f $ID_OUT/$f/models/$m/bank_eval.jsonl ] && return 0
  local ads=$($PY -c "
import sys; sys.path.insert(0, 'agents/scripts'); import score_paper_runs as s
s.CONFIG = '$f'; s.LOCAL = s.Path('$A') / '$f'
print(' '.join(str(p) for p in s.adapters('$c', 15)))")
  [ -n "$ads" ] || fail no adapters for $f $m
  [ -f $W/$f/$m/config.json ] || step rebuild_${f%%-*}_$m $PY agents/scripts/rebuild_checkpoint.py --base $b --out $W/$f/$m --adapters $ads
  step eval_${f%%-*}_$m $PY -c "
import sys; sys.path.insert(0, 'agents/scripts'); import iterated_distill as d
c = d.family_config('$f'); d.visit(c, '$m', '$W', evaluate=True); print(d.degraded(c, '$m'))"
  rm -rf $W/$f/$m
}

pids=()
( export CUDA_VISIBLE_DEVICES=0
  score qwen38-27b $Q qwen_rep_base_arm rep:11-15 base_arm:11-15
  evaluate $Q $QBASE rep
  evaluate $Q $QBASE base_arm ) &
pids+=($!)
( export CUDA_VISIBLE_DEVICES=1
  score qwen38-27b $Q qwen_t1_nop t1_nop:6-15
  evaluate $Q $QBASE t1_nop ) &
pids+=($!)
( export CUDA_VISIBLE_DEVICES=2
  score gptoss-20b $O gptoss_shuffled shuffled:6-15 shuffled_t1:6-15 ) &
pids+=($!)
( export CUDA_VISIBLE_DEVICES=3
  score gptoss-20b $O gptoss_rep rep:6-15
  evaluate $O $OBASE shuffled
  evaluate $O $OBASE shuffled_t1
  evaluate $O $OBASE rep ) &
pids+=($!)
ok=1
for p in "${pids[@]}"; do wait $p || ok=0; done
n=$(ls -d runs/values_evals/{qwen38-27b,gptoss-20b}/*.g* 2>/dev/null | wc -l)
say "$n scored model folders"
df -h / | sed 's/^/disk: /'
[ $ok = 1 ] || fail a lane, see above
say ALL DONE

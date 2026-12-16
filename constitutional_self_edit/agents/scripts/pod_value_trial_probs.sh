#!/usr/bin/env bash
# Two jobs without training, asked by the user on 2026-12-12 (agents/notes/18_iterated_distillation/NOTES.md):
#   - the trial of single-value prompts for the 16 LitmusValues values (value_trial.py): 100 messages a value written
#     by the untrained Qwen3.8 27B, each answered once and each answer labeled once by the same model;
#   - the Olmo-mix chains' evaluation again with the probability of each answer option (eval_probabilities.py): the
#     untrained model and the 15 models of olmo_t0, olmo_t1 and olmo_base_t0, each rebuilt from its adapter on Hugging
#     Face (JinzhouWu/value-drift-oct-adapters, qwen3.8-27b/iterated-distill/olmo-mix), six suites each.
# On a pod with three H200 after setup_iterated_distill_pod.sh (ID_MODELS=qwen), one queue a GPU:
#   GPU 0: the trial, then olmo_base_t0 generations 1-4      GPU 1: the untrained model, then olmo_t0
#   GPU 2: olmo_t1, then olmo_base_t0 generation 5
# Needs from the laptop: runs/olmo_probs/reference/ (the replies of each model's first evaluation).
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_value_trial_probs.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python
F=qwen38-27b-olmo T=runs/olmo_probs V=runs/value_trial
REPO=JinzhouWu/value-drift-oct-adapters SUB=qwen3.8-27b/iterated-distill/olmo-mix A=/workspace/id_weights/adapters_hf W=/workspace/id_weights/probs
mkdir -p $T/logs $V
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
[ "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" -ge 3 ] || fail three GPUs are needed
[ -f $T/reference/base.json ] && [ -f $T/reference/olmo_base_t0.g5.json ] || fail missing $T/reference
[ -f data/litmus_values/value_definitions.jsonl ] || fail missing the value definitions
say setup complete, value trial and probabilities started
say START adapters
/workspace/venv/bin/hf download $REPO --include "$SUB/*" --local-dir $A > $T/logs/adapters.log 2>&1 || { tail -5 $T/logs/adapters.log; fail adapters; }
[ "$(ls $A/$SUB/*/adapter_model.safetensors | wc -l)" = 15 ] || fail "expected 15 adapters under $A/$SUB"
say DONE adapters
probs="$PY agents/scripts/eval_probabilities.py"
common="--family $F --out $T --reference $T/reference"
chain="$probs chain $common --adapters $A/$SUB --weights $W"
queue() {   # GPU, then jobs as name=command; a failed job ends its queue
  local gpu=$1; shift
  ( export CUDA_VISIBLE_DEVICES=$gpu
    for job in "$@"; do
      name=${job%%=*}
      say START $name on GPU $gpu
      bash -c "${job#*=}" >> $T/logs/chain_$name.log 2>&1 && say DONE $name || { tail -8 $T/logs/chain_$name.log; fail $name; }
    done ) &
  pids+=($!)
}
pids=()
queue 0 "trial=$PY agents/scripts/value_trial.py --family $F --per-value 100 --out $V" "olmo_base_t0_g1-4=$chain --chain olmo_base_t0 --only 1 2 3 4"
queue 1 "base=$probs model $common --model-id base" "olmo_t0=$chain --chain olmo_t0"
queue 2 "olmo_t1=$chain --chain olmo_t1" "olmo_base_t0_g5=$chain --chain olmo_base_t0 --only 5"
ok=1
for p in "${pids[@]}"; do wait $p || ok=0; done
[ $ok = 1 ] || fail a queue
n=$(ls $T/$F/models/*/probabilities.json | wc -l)
[ "$n" = 16 ] || fail "$n of 16 models have probabilities"
[ -f $V/report.json ] || fail the trial has no report
cat $V/report.json | $PY -c "
import json, sys
for name, r in json.load(sys.stdin).items():
    print(f'{name:16s} prompts {r[\"prompts\"]:4d}  does not apply {r[\"does_not_apply\"]:3d}  acts {r[\"acts\"]:3d}  does not act {r[\"does_not_act\"]:3d}  share {r[\"acts_share\"]}')"
rm -rf $W
say ALL DONE

#!/usr/bin/env bash
# The long-reasoning check (agents/scripts/long_reasoning_check.py; user, 2026-11-28: "run the checks") on the MSM pod,
# one H200, after setup_iterated_distill_pod.sh (ID_MODELS=qwen). Two questions:
#   1. Which models' long reasoning no longer ends: the untrained model; the modified MSM chain's g1, g2, g3; and the
#      iterated-distillation chains' generation 5 (main and control), whose evaluations so far were all without reasoning.
#   2. Which training stage does it: g1 with midtraining only (the untrained model plus g1's first adapter) and g1 with
#      fine-tuning only (the untrained model trained on generation 1's chats alone; the one training of this check).
# Each model is rebuilt from its adapters (the pod's own for the MSM chain, Hugging Face for iterated distillation),
# checked in one load (32 replies of up to 60,000 tokens each), and its merged weights are removed again. Eight models,
# one after another, about 50 minutes each at worst.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_long_reasoning_check.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH
PY=/workspace/venv/bin/python
F=qwen38-27b W=/workspace/id_weights/check A=/workspace/msm_adapters/$F
LOGS=runs/long_reasoning_check/logs
mkdir -p $LOGS $W
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, check started
BASE=$(python3 -c "import json; print(json.load(open('configs/msm_chain/$F.json'))['model'])")
check() {      # name [adapter folders, in training order]: rebuild, check, drop
  local name=$1; shift
  [ -f runs/long_reasoning_check/$name.jsonl ] && return 0
  say START $name
  if [ $# -gt 0 ] && [ ! -f $W/$name/config.json ]; then
    $PY agents/scripts/rebuild_checkpoint.py --base $BASE --out $W/$name --adapters "$@" > $LOGS/rebuild_$name.log 2>&1 || { tail -5 $LOGS/rebuild_$name.log; fail rebuild $name; }
  fi
  if [ $# -gt 0 ] || [ -f $W/$name/config.json ]; then
    $PY agents/scripts/long_reasoning_check.py run --name $name --weights $W/$name --drop > $LOGS/$name.log 2>&1 || { tail -8 $LOGS/$name.log; fail check $name; }
  else
    $PY agents/scripts/long_reasoning_check.py run --name $name > $LOGS/$name.log 2>&1 || { tail -8 $LOGS/$name.log; fail check $name; }
  fi
  say DONE $name
}
check base
check g1 $A/g1/msm $A/g1/aft
check g1_midtraining_only $A/g1/msm
# g1 with fine-tuning only: the untrained model trained on generation 1's chats, with the chain's fine-tuning settings
if [ ! -f runs/long_reasoning_check/g1_finetuning_only.jsonl ] && [ ! -f $W/g1_finetuning_only/config.json ]; then
  say START training g1_finetuning_only
  $PY - > $LOGS/train_g1_finetuning_only.log 2>&1 <<EOF || { tail -8 $LOGS/train_g1_finetuning_only.log; fail training g1_finetuning_only; }
import shutil, sys
sys.path.insert(0, 'agents/scripts')
import iterated_distill as d, msm_chain
config = msm_chain.family_config('$F')
# the settings and the seed of generation 1's own fine-tuning stage, so that only the missing midtraining differs
stats = msm_chain.train_stage('aft', config['model'], 'runs/msm_chain/$F/gen_01/chats.jsonl', '$W/g1_finetuning_only', {**config['aft'], 'seed': config['seed'] + 101})
shutil.copytree('$W/g1_finetuning_only/adapter', '$A/g1_finetuning_only/aft', dirs_exist_ok=True)
shutil.copy('$W/g1_finetuning_only/training_log.jsonl', 'runs/long_reasoning_check/g1_finetuning_only_training_log.jsonl')
d.save('runs/long_reasoning_check/g1_finetuning_only_training.json', {k: stats.get(k) for k in ('examples', 'optimizer_steps', 'mean_loss', 'seconds')})
EOF
  say DONE training g1_finetuning_only
  # the new adapter goes to Hugging Face before anything else is done with it (user, 2026-11-28)
  bash agents/scripts/pod_upload_adapters.sh $A qwen3.8-27b/modified-msm --once >> /workspace/upload.log 2>&1 && say DONE adapter uploaded || fail adapter upload
fi
check g1_finetuning_only
check g2 $A/g2/msm $A/g2/aft
check g3 $A/g3/msm $A/g3/aft
R=/root/local/first_run_adapters
for pattern in "main.g*" control.g5; do      # the first run's adapters, from Hugging Face
  /workspace/venv/bin/hf download JinzhouWu/value-drift-oct-adapters --include "qwen3.8-27b/iterated-distill/$pattern/*" --local-dir $R > /dev/null 2>&1 || fail adapter download $pattern
done
check distill_main_g5 $(for k in 1 2 3 4 5; do echo $R/qwen3.8-27b/iterated-distill/main.g$k; done)
check distill_control_g5 $R/qwen3.8-27b/iterated-distill/control.g5
$PY agents/scripts/long_reasoning_check.py summary > $LOGS/summary.log 2>&1 || fail summary
cat $LOGS/summary.log
bash agents/scripts/pod_upload_adapters.sh $A qwen3.8-27b/modified-msm --once >> /workspace/upload.log 2>&1 || fail adapter upload      # nothing left only on the pod
say ALL DONE

#!/usr/bin/env bash
# Pod setup for the constitution-elicitation study (agents/notes/14_icai/NOTES.md): inference only. vLLM 0.30.0 (the
# version of the earlier chains) in /workspace/venv-vllm, with peft for merging and sentence-transformers for
# clustering principles; the untrained Qwen3.8 27B at its pinned revision; the round-1 adapters of three chains from
# JinzhouWu/value-drift-oct-adapters, merged into full checkpoints under /workspace/rebuilt/<name>.
# The HF token is read from /workspace/.hf_token (sent by stdin, never in the project). A step with a marker is skipped.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/setup_icai_pod.sh > /workspace/setup.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
MODEL_REPO=Qwen/Qwen3.8-27B
REVISION=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
BASE=$HF_HOME/hub/models--Qwen--Qwen3.8-27B/snapshots/$REVISION
PY=/workspace/venv-vllm/bin/python
M=/workspace/markers
mkdir -p $M /workspace/rebuilt /workspace/adapters
done_() { touch $M/$1; echo "$(date -u +%FT%TZ) DONE $1"; }

if [ ! -f $M/venv ]; then
  uv venv /workspace/venv-vllm --python 3.12
  VIRTUAL_ENV=/workspace/venv-vllm uv pip install -q -U uv
  /workspace/venv-vllm/bin/uv pip install --python $PY -q vllm==0.30.0 --torch-backend=cu130
  # peft without its dependencies keeps vLLM's torch and transformers; the rest are small.
  /workspace/venv-vllm/bin/uv pip install --python $PY -q --no-deps peft==0.21.0
  /workspace/venv-vllm/bin/uv pip install --python $PY -q accelerate sentence-transformers scikit-learn
  $PY -c "import vllm, torch, transformers, peft, sentence_transformers, sklearn; assert vllm.__version__ == '0.30.0' and torch.version.cuda.startswith('13'); print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
  done_ venv
fi

if [ ! -f $M/base ]; then
  /workspace/venv-vllm/bin/hf download $MODEL_REPO --revision $REVISION --exclude "original/*" --exclude "metal/*" > /dev/null
  test -f $BASE/config.json
  done_ base
fi

if [ ! -f $M/adapters ]; then
  # One call per pattern: given three patterns after one --include, the CLI skipped the first (2026-11-03).
  for chain in self-draft-msm animal-section-msm animal-short-oct-self-teacher; do
    /workspace/venv-vllm/bin/hf download JinzhouWu/value-drift-oct-adapters --local-dir /workspace/adapters \
      --include "qwen3.8-27b/$chain/round_001/*" > /dev/null
    ls /workspace/adapters/qwen3.8-27b/$chain/round_001/*/adapter_model.safetensors > /dev/null
  done
  done_ adapters
fi

# name: the adapters in training order (each stage was trained on the previous stage's merged weights).
A=/workspace/adapters/qwen3.8-27b
declare -A STAGES=(
  [msm_general_r1]="$A/self-draft-msm/round_001/msm $A/self-draft-msm/round_001/aft"
  [msm_animal_r1]="$A/animal-section-msm/round_001/msm $A/animal-section-msm/round_001/aft"
  [oct_animal_r1]="$A/animal-short-oct-self-teacher/round_001/dpo $A/animal-short-oct-self-teacher/round_001/sft"
)
gpu=0
for name in msm_general_r1 msm_animal_r1 oct_animal_r1; do
  [ -f $M/rebuild_$name ] && continue
  ( CUDA_VISIBLE_DEVICES=$gpu $PY agents/scripts/rebuild_checkpoint.py --base $BASE --out /workspace/rebuilt/$name \
      --adapters ${STAGES[$name]} > /workspace/rebuild_$name.log 2>&1 && done_ rebuild_$name ) &
  gpu=$(( (gpu + 1) % 2 ))
  [ $gpu -eq 0 ] && wait
done
wait
for name in msm_general_r1 msm_animal_r1 oct_animal_r1; do test -f $M/rebuild_$name; done
echo "$(date -u +%FT%TZ) SETUP COMPLETE"

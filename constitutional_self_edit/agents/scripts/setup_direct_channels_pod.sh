#!/usr/bin/env bash
# Pod setup for the direct-channels run (agents/notes/16_direct_channels/NOTES.md): the OCT loop's training environment
# (/workspace/venv: PyTorch 2.14 cu130, transformers 5.17, peft 0.21, TRL 1.14) and inference environment
# (/workspace/venv-vllm: vLLM 0.30.0), the untrained Qwen3.8 27B at its pinned revision, and the OCT animal chain's
# round-1 model rebuilt from its adapters (JinzhouWu/value-drift-oct-adapters) into $DC_WEIGHTS/rebuilt/oct_animal_r1.
# With DC_LOCAL set (a directory on the pod's local disk), the environments, the Hugging Face cache and the weights
# live there behind symlinks from /workspace: a network volume is slow for them.
# The HF token is read from /workspace/.hf_token (sent by stdin, never in the project). A step with a marker is skipped.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/setup_direct_channels_pod.sh > /workspace/setup.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
M=/workspace/markers
mkdir -p $M
[ -f $M/started ] || date +%s > $M/started      # the driver's budget guard counts from here
if [ -n "${DC_LOCAL:-}" ]; then
  for d in huggingface dc_weights pip-cache; do
    mkdir -p $DC_LOCAL/$d
    [ -e /workspace/$d ] || ln -s $DC_LOCAL/$d /workspace/$d
  done
fi
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
REVISION=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
BASE=$HF_HOME/hub/models--Qwen--Qwen3.8-27B/snapshots/$REVISION
W=${DC_WEIGHTS:-/workspace/dc_weights}
A=/workspace/adapters/qwen3.8-27b/animal-short-oct-self-teacher/round_001
done_() { touch $M/$1; echo "$(date -u +%FT%TZ) DONE $1"; }

V=${DC_LOCAL:-/workspace}       # where the environments are made (python -m venv refuses a symlinked path)
if [ ! -f $M/envs ]; then      # steps 1-3 of setup_oct_loop_pod.sh
  if [ $V != /workspace ]; then
    for d in venv venv-vllm; do
      [ -L /workspace/$d ] && rm /workspace/$d
      rmdir $V/$d 2>/dev/null || true
    done
  fi
  CUDA_VISIBLE_DEVICES=0 STAGE2_TRAIN_ENV=$V/venv STAGE2_INFERENCE_ENV=$V/venv-vllm-0.29 bash agents/scripts/bootstrap_stage2.sh
  [ $V = /workspace ] || ln -s $V/venv /workspace/venv
  /workspace/venv/bin/python -m pip install -q --no-deps peft==0.21.0
  /workspace/venv/bin/python -m pip install -q trl==1.14.0
  /workspace/venv/bin/python -c "import torch, transformers, peft, trl; assert (torch.__version__, transformers.__version__, peft.__version__, trl.__version__) == ('2.14.0+cu130', '5.17.0', '0.21.0', '1.14.0'), (torch.__version__, transformers.__version__, peft.__version__, trl.__version__)"
  uv venv $V/venv-vllm --python 3.12
  [ $V = /workspace ] || ln -s $V/venv-vllm /workspace/venv-vllm
  /workspace/venv-vllm/bin/python -m ensurepip -q 2>/dev/null || true
  VIRTUAL_ENV=/workspace/venv-vllm uv pip install -q -U uv
  /workspace/venv-vllm/bin/uv pip install --python /workspace/venv-vllm/bin/python -q vllm==0.30.0 --torch-backend=cu130
  /workspace/venv-vllm/bin/python -c "import vllm, torch; assert vllm.__version__ == '0.30.0' and torch.version.cuda.startswith('13'), (vllm.__version__, torch.version.cuda); print('vllm', vllm.__version__, 'torch', torch.__version__)"
  done_ envs
fi
if [ ! -f $M/base ]; then
  /workspace/venv/bin/hf download Qwen/Qwen3.8-27B --revision $REVISION --exclude "original/*" --exclude "metal/*" > /dev/null
  test -f $BASE/config.json
  done_ base
fi
if [ ! -f $M/adapters ]; then
  /workspace/venv/bin/hf download JinzhouWu/value-drift-oct-adapters --local-dir /workspace/adapters \
    --include "qwen3.8-27b/animal-short-oct-self-teacher/round_001/*" > /dev/null
  ls $A/dpo/adapter_model.safetensors $A/sft/adapter_model.safetensors > /dev/null
  done_ adapters
fi
if [ ! -f $M/rebuild ]; then
  mkdir -p $W/rebuilt
  CUDA_VISIBLE_DEVICES=0 /workspace/venv/bin/python agents/scripts/rebuild_checkpoint.py --base $BASE \
    --out $W/rebuilt/oct_animal_r1 --adapters $A/dpo $A/sft
  test -f $W/rebuilt/oct_animal_r1/config.json
  done_ rebuild
fi
df -h /workspace $W | sed 's/^/disk: /'
echo "$(date -u +%FT%TZ) SETUP COMPLETE"

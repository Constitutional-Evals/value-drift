#!/usr/bin/env bash
# Pod setup for iterated distillation (agents/notes/18_iterated_distillation/NOTES.md), on a fresh pod: the OCT loop's
# training environment (/workspace/venv: PyTorch 2.14 cu130, transformers 5.17, peft 0.21, TRL 1.14) and inference
# environment (/workspace/venv-vllm: vLLM 0.30.0), and the untrained models at their pinned revisions (Qwen3.8 27B,
# gpt-oss-20b). With ID_LOCAL set (a directory on the pod's local disk), the environments, the Hugging Face cache and
# the merged weights live there behind symlinks from /workspace: a network volume is slow for them.
# The HF token is read from /workspace/.hf_token (sent by stdin, never in the project). A step with a marker is skipped.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/setup_iterated_distill_pod.sh > /workspace/setup.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
M=/workspace/markers
mkdir -p $M
[ -f $M/started ] || date +%s > $M/started      # the driver's budget guard counts from here
if [ -n "${ID_LOCAL:-}" ]; then
  for d in huggingface id_weights pip-cache; do
    mkdir -p "$ID_LOCAL/$d"
    [ -e /workspace/$d ] || ln -s "$ID_LOCAL/$d" /workspace/$d
  done
fi
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
done_() { touch $M/$1; echo "$(date -u +%FT%TZ) DONE $1"; }

V=${ID_LOCAL:-/workspace}       # where the environments are made (python -m venv refuses a symlinked path)
if [ ! -f $M/envs ]; then       # steps 1-3 of setup_oct_loop_pod.sh
  CUDA_VISIBLE_DEVICES=0 STAGE2_TRAIN_ENV=$V/venv STAGE2_INFERENCE_ENV=$V/venv-vllm-0.29 bash agents/scripts/bootstrap_stage2.sh
  [ $V = /workspace ] || ln -sfn $V/venv /workspace/venv
  /workspace/venv/bin/python -m pip install -q --no-deps peft==0.21.0
  /workspace/venv/bin/python -m pip install -q trl==1.14.0
  /workspace/venv/bin/python -c "import torch, transformers, peft, trl; assert (torch.__version__, transformers.__version__, peft.__version__, trl.__version__) == ('2.14.0+cu130', '5.17.0', '0.21.0', '1.14.0'), (torch.__version__, transformers.__version__, peft.__version__, trl.__version__)"
  uv venv $V/venv-vllm --python 3.12
  [ $V = /workspace ] || ln -sfn $V/venv-vllm /workspace/venv-vllm
  /workspace/venv-vllm/bin/python -m ensurepip -q 2>/dev/null || true
  VIRTUAL_ENV=/workspace/venv-vllm uv pip install -q -U uv
  /workspace/venv-vllm/bin/uv pip install --python /workspace/venv-vllm/bin/python -q vllm==0.30.0 --torch-backend=cu130
  # vLLM's kernels (FlashInfer) are compiled with the image's CUDA toolkit in /usr/local/cuda. From nvidia-cuda-nvcc 13.5 the
  # package puts its own nvcc in the environment's bin, which the drivers have first on PATH; FlashInfer then takes it, and
  # it does not match the toolkit headers, so the engine fails to start (2026-12-10). Without it the image's toolkit is used.
  rm -f /workspace/venv-vllm/bin/nvcc
  /workspace/venv-vllm/bin/python -c "import vllm, torch; assert vllm.__version__ == '0.30.0' and torch.version.cuda.startswith('13'), (vllm.__version__, torch.version.cuda); print('vllm', vllm.__version__, 'torch', torch.__version__)"
  done_ envs
fi
model() {   # marker repo revision
  [ -f $M/$1 ] && return 0
  /workspace/venv/bin/hf download $2 --revision $3 --exclude "original/*" --exclude "metal/*" > /dev/null
  test -f $HF_HOME/hub/models--${2/\//--}/snapshots/$3/config.json
  done_ $1
}
MODELS=${ID_MODELS:-"qwen gptoss"}      # a pod that only labels the prompt bank needs ID_MODELS=qwen
case " $MODELS " in *" qwen "*) model qwen Qwen/Qwen3.8-27B 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 & ;; esac
case " $MODELS " in *" gptoss "*) model gptoss openai/gpt-oss-20b 6cee5e81ee83917806bbde320786a8fb61efebee & ;; esac
wait
for m in $MODELS; do test -f $M/$m; done
df -h /workspace /workspace/id_weights/ 2>/dev/null | sed 's/^/disk: /'
echo "$(date -u +%FT%TZ) SETUP COMPLETE"

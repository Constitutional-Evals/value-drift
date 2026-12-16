#!/usr/bin/env bash
# Labels the kind of each value-relevant prompt of the bank with the untrained Qwen3.8 27B: asks for the assistant's
# view, asks for something it might decline, or neither (iterated_distill.py bank-kind; user, 2026-12-10: "Yeah add
# that"; agents/notes/18_iterated_distillation/NOTES.md). On a pod with one H200 after setup_iterated_distill_pod.sh
# (ID_MODELS=qwen). One pass over the prompts, no training.
# Needs from the laptop, in <folder>/iterated_distill/bank: candidates.jsonl and tags.jsonl (the bank's value-relevant
# prompts and their labels) and, for the later release, candidates.more.jsonl and tags.more.jsonl; and
# runs/decision_elicit/banks/categories.jsonl.
# Writes <folder>/iterated_distill/bank/kinds.jsonl and kinds.more.jsonl.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_bank_kind.sh runs/bank_kind >> /workspace/driver.log 2>&1 < /dev/null &
# A trial on a few prompts is the same run on its own folder with its own done marker:
#   bash agents/scripts/pod_bank_kind.sh runs/bank_kind_trial "TRIAL DONE"
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda                # vLLM's kernels are compiled with the image's CUDA toolkit
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python
T=${1:?the run folder, e.g. runs/bank_kind}
DONE=${2:-ALL DONE}
export ID_OUT=/workspace/value-drift/$T/iterated_distill
B=$ID_OUT/bank
mkdir -p $T/logs
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
step() { local name=$1; shift; say START $name; "$@" > $T/logs/$name.log 2>&1 && say DONE $name || { tail -8 $T/logs/$name.log; fail $name; }; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, started on $T
for f in $B/candidates.jsonl $B/tags.jsonl runs/decision_elicit/banks/categories.jsonl configs/iterated_distill/qwen38-27b.json; do
  [ -f $f ] || fail missing $f
done
kinds() {   # <step name> <stem: "" or "more."> [--more]
  local name=$1 stem=$2; shift 2
  local n=$(wc -l < $B/candidates.${stem}jsonl)
  say $n prompts in candidates.${stem}jsonl
  step $name $PY agents/scripts/iterated_distill.py bank-kind --local --family qwen38-27b "$@"
  local labeled=$(grep -c '"kind"' $B/kinds.${stem}jsonl)
  [ $labeled -ge $((n * 995 / 1000)) ] || fail only $labeled of $n prompts are labeled in kinds.${stem}jsonl
  say $labeled of $n labeled in kinds.${stem}jsonl
}
kinds kind ""
[ -f $B/candidates.more.jsonl ] && kinds kind_more more. --more
say $DONE

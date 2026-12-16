#!/usr/bin/env bash
# Labels the prompts of the later WildChat release (bank/candidates.more.jsonl, built on the laptop by
# iterated_distill.py bank-more) with the untrained Qwen3.8 27B, the way the bank's own prompts were labeled: value-
# relevant or not, and one of the 26 categories (user, 2026-12-10: "Start labeling";
# agents/notes/18_iterated_distillation/NOTES.md). On a pod with one H200 after setup_iterated_distill_pod.sh
# (ID_MODELS=qwen). One pass over the prompts, no training.
# Needs from the laptop: runs/bank_more/iterated_distill/bank/candidates.more.jsonl (the pool, with BANK_MORE_MD5 set
# to its checksum) and runs/decision_elicit/banks/categories.jsonl.
# Writes runs/bank_more/iterated_distill/bank/tags.more.jsonl; the bank itself is not on the pod.
# Run from /workspace/value-drift:  BANK_MORE_MD5=<md5> setsid nohup bash agents/scripts/pod_bank_more_tag.sh >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python
T=runs/bank_more
export ID_OUT=/workspace/value-drift/$T/iterated_distill
POOL=$ID_OUT/bank/candidates.more.jsonl TAGS=$ID_OUT/bank/tags.more.jsonl
mkdir -p $T/logs
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
step() { local name=$1; shift; say START $name; "$@" > $T/logs/$name.log 2>&1 && say DONE $name || { tail -8 $T/logs/$name.log; fail $name; }; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, started
for f in $POOL runs/decision_elicit/banks/categories.jsonl configs/iterated_distill/qwen38-27b.json; do
  [ -f $f ] || fail missing $f
done
[ "$(md5sum $POOL | cut -d' ' -f1)" = "${BANK_MORE_MD5:?the checksum of the pool}" ] || fail the pool is not the one built on the laptop
n=$(wc -l < $POOL)
say $n prompts to label
step tag $PY agents/scripts/iterated_distill.py bank-tag --local --family qwen38-27b --more
labeled=$(grep -c '"relevant"' $TAGS)
[ $labeled -ge $((n * 995 / 1000)) ] || fail only $labeled of $n prompts are labeled
say $labeled of $n labeled
say ALL DONE

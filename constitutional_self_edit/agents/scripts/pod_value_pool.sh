#!/usr/bin/env bash
# Translates and labels the pool of PRISM and Community Alignment prompts with the untrained Qwen3.8 27B (user,
# 2026-12-11: "Translate, deduplicate, and label all the prompts (value-relevant or not), but don't start any training.
# Again use Qwen"; agents/scripts/value_pool.py; agents/notes/18_iterated_distillation/NOTES.md). On a pod with one
# H200 after setup_iterated_distill_pod.sh (ID_MODELS=qwen). No training.
#   trial: 200 non-English prompts, spread over the pool, translated into runs/value_pool_trial_qwen; ends with 12
#          translations per language to read.
#   run:   every non-English prompt translated, then every prompt labeled value-relevant or not with its category, as
#          the bank's prompts were (bank-tag --local), into runs/value_pool. Near-duplicates are removed on the laptop
#          afterwards (value_pool.py dedupe), from the labeled prompts.
# Needs from the laptop: runs/value_pool/iterated_distill/bank/source.jsonl (value_pool.py build, with POOL_MD5 set to
# its checksum) and runs/decision_elicit/banks/categories.jsonl.
# Run from /workspace/value-drift:  POOL_MD5=<md5> setsid nohup bash agents/scripts/pod_value_pool.sh trial >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
MODE=${1:?trial or run}
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python
SOURCE=runs/value_pool/iterated_distill/bank/source.jsonl
case $MODE in
  trial) T=runs/value_pool_trial_qwen MARK="TRIAL DONE" ;;
  run)   T=runs/value_pool MARK="ALL DONE" ;;
  *)     echo "trial or run"; exit 2 ;;
esac
export ID_OUT=/workspace/value-drift/$T/iterated_distill
B=$ID_OUT/bank
mkdir -p $T/logs $B
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
step() { local name=$1; shift; say START $name; "$@" > $T/logs/$name.log 2>&1 && say DONE $name || { tail -8 $T/logs/$name.log; fail $name; }; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
say setup complete, $MODE started
for f in $SOURCE runs/decision_elicit/banks/categories.jsonl configs/iterated_distill/qwen38-27b.json; do
  [ -f $f ] || fail missing $f
done
[ "$(md5sum $SOURCE | cut -d' ' -f1)" = "${POOL_MD5:?the checksum of the pool}" ] || fail the pool is not the one built on the laptop
[ $MODE = run ] || cp $SOURCE $B/source.jsonl
foreign=$(grep -vc '"lang": "en"' $SOURCE)
say "$(wc -l < $SOURCE) prompts, $foreign to translate"
if [ $MODE = trial ]; then
  step translate $PY agents/scripts/value_pool.py translate --limit 200 --show 12
  grep -A 200 "translated, " $T/logs/translate.log | cut -c1-700
  say $MARK
  exit 0
fi
step translate $PY agents/scripts/value_pool.py translate --show 3
grep "translated, " $T/logs/translate.log | tail -1
done_=$(grep -c '"english"' $B/translations.jsonl)
[ $done_ -ge $((foreign * 995 / 1000)) ] || fail only $done_ of $foreign prompts are translated
step candidates $PY agents/scripts/value_pool.py candidates
tail -1 $T/logs/candidates.log
n=$(wc -l < $B/candidates.jsonl)
step tag $PY agents/scripts/iterated_distill.py bank-tag --local --family qwen38-27b
labeled=$(grep -c '"relevant"' $B/tags.jsonl)
[ $labeled -ge $((n * 995 / 1000)) ] || fail only $labeled of $n prompts are labeled
say $labeled of $n labeled
grep "labeled, " $T/logs/tag.log | tail -1 | cut -c1-600
say $MARK

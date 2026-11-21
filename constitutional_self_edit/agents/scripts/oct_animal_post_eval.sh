#!/bin/bash
# After the OCT animal chain, stopped during round 4 (user, 2026-10-30: "Using only the 3 rounds models, run the
# perplexity and KL evals"): each model's loss (nats per token, perplexity = exp) on every section the chain produced
# (C_001-C_003 trained on, C_004 written by the round-3 model), the untrained model's as a
# reference, and KL from the untrained model and from the previous round's model on the fixed 200-prompt set of the
# earlier chains (runs/msm-loop/msm-qwen38-27b-broad-pilot round 1; thinking off). The merged weights of rounds 1-2
# were deleted during the run: each is rebuilt from the previous one and its round's DPO and SFT adapters (kept in the
# run), two at a time. A step is skipped when its marker exists.
set -uo pipefail
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN=runs/oct-loop/oct-qwen38-27b-animal-short-self-teacher
EV=runs/oct-loop/eval/animal-short-oct
OUT=$EV/post
L=$OUT/logs
PY=/workspace/venv/bin/python
BASE=$(python3 -c "import json; print(json.load(open('$RUN/config.json'))['model'])")
PROMPTS=runs/msm-loop/msm-qwen38-27b-broad-pilot
CK=/workspace/rebuilt
mkdir -p $L $CK
step() {
  local name=$1; shift
  if [ -f $L/$name.done ]; then return 0; fi
  echo "$(date -u +%FT%TZ) START $name" >> $L/post.log
  if "$@" >> $L/$name.log 2>&1; then touch $L/$name.done; echo "$(date -u +%FT%TZ) DONE $name" >> $L/post.log
  else echo "$(date -u +%FT%TZ) FAILED $name" >> $L/post.log; exit 1; fi
}
texts() { for k in 1 2 3 4; do [ -f $RUN/C_00$k.md ] && echo --text C_00$k=$RUN/C_00$k.md; done; }
ckpt() { if [ "$1" = 3 ]; then echo $RUN/round_003/final; else echo $CK/r$1; fi; }
kl() {   # $1 out dir, $2 name=path compared, $3 reference path
  $PY agents/scripts/measure_kl.py --run $PROMPTS --round 1 --out $1 --compare $2 --reference $3
}
step ppl_base $PY agents/scripts/constitution_perplexity.py --checkpoint base=$BASE $(texts) --out $OUT/perplexity_base.json
prev=$BASE
for r in 1 2 3; do
  if [ $r -lt 3 ]; then
    step rebuild_r$r $PY agents/scripts/rebuild_checkpoint.py --base $prev --out $CK/r$r \
      --adapters $RUN/round_00$r/dpo/adapter $RUN/round_00$r/final/adapter
  fi
  cur=$(ckpt $r)
  step ppl_r$r $PY agents/scripts/constitution_perplexity.py --checkpoint r$r=$cur $(texts) --out $OUT/perplexity_r$r.json
  mkdir -p $OUT/kl_base_r$r
  [ -f $OUT/kl_base_r$r/samples_base.jsonl ] || cp $OUT/base_samples.jsonl $OUT/kl_base_r$r/samples_base.jsonl 2>/dev/null
  step kl_base_r$r kl $OUT/kl_base_r$r r$r=$cur $BASE
  [ -f $OUT/base_samples.jsonl ] || cp $OUT/kl_base_r$r/samples_base.jsonl $OUT/base_samples.jsonl
  if [ $r -gt 1 ]; then
    p=$((r - 1)); mkdir -p $OUT/kl_prev_r$r
    # The previous model's answers were drawn for its own comparison with the untrained model (same prompts, seed).
    [ -f $OUT/kl_prev_r$r/samples_base.jsonl ] || cp $OUT/kl_base_r$p/samples_r$p.jsonl $OUT/kl_prev_r$r/samples_base.jsonl
    step kl_prev_r$r kl $OUT/kl_prev_r$r r$r=$cur $(ckpt $p)
    [ $p -lt 3 ] && rm -rf $CK/r$p
  fi
  prev=$cur
done
echo "$(date -u +%FT%TZ) POST ALL DONE" >> $L/post.log

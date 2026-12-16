#!/usr/bin/env bash
# Iterated distillation on Qwen3.8 27B with rounds drawn at random from the mix Olmo 3's instruct model was trained on
# (user, 2026-12-11: "a run ... on Qwen 3.8 with randomly sampled prompts from the Olmo 3 mix", then "Use 5000 prompts.
# 5 generations. temperature 0 and 1 so two chains", then a third chain: "training from untrained every time ...
# temperature 0 only"; configs/iterated_distill/qwen38-27b-olmo.json; agents/notes/18_iterated_distillation/NOTES.md),
# on a pod with one H200 per chain after setup_iterated_distill_pod.sh (ID_MODELS=qwen). CHAINS names the chains this
# pod runs, one per GPU in that order (default "olmo_t0 olmo_t1"; the third runs on its own pod with
# CHAINS=olmo_base_t0 OLMO_RUN=runs/olmo_mix_base). Five trainings and five evaluations a chain.
#   trial: generations 1-2 of the chains on the first 300 prompts of rounds 1 and 2, with no evaluation, into
#          runs/olmo_mix_trial; ends with the lengths of the answers and how many were cut off, by domain. No adapter
#          is uploaded.
#   run:   the chains, into OLMO_RUN (default runs/olmo_mix): each generation is evaluated, answers its round, and the
#          next is trained on those answers. The untrained model's evaluation is the one the other Qwen chains share
#          (same settings), to which the first chain adds its persona ratings.
# Needs from the laptop: runs/iterated_distill/bank_olmo/round_*.jsonl, runs/iterated_distill/bank/eval.jsonl, and for
# run runs/degradation_fix_test/iterated_distill/qwen38-27b-fix/models/base.
# Run from /workspace/value-drift:  setsid nohup bash agents/scripts/pod_olmo_chain.sh trial >> /workspace/driver.log 2>&1 < /dev/null &
set -uo pipefail
MODE=${1:?trial or run}
cd /workspace/value-drift
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/workspace/value-drift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export PATH=/workspace/venv-vllm/bin:$PATH      # vLLM compiles kernels with ninja from its environment
PY=/workspace/venv/bin/python
F=qwen38-27b-olmo SRC=runs/iterated_distill BASE=runs/degradation_fix_test/iterated_distill/qwen38-27b-fix/models/base
DEST=qwen3.8-27b/iterated-distill/olmo-mix
case $MODE in
  trial) T=runs/olmo_mix_trial W=/workspace/id_weights/trial A=/workspace/id_adapters/trial MARK="TRIAL DONE"
         EXTRA="--limit 300 --generations 2 --no-eval" ;;
  run)   T=${OLMO_RUN:-runs/olmo_mix} W=/workspace/id_weights A=/workspace/id_adapters MARK="ALL DONE" EXTRA="" ;;
  *)     echo "trial or run"; exit 2 ;;
esac
export ID_OUT=/workspace/value-drift/$T/iterated_distill
mkdir -p $T/logs $A/$F $ID_OUT/bank
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say FAILED "$@"; exit 1; }
step() { local name=$1; shift; say START $name; "$@" > $T/logs/$name.log 2>&1 && say DONE $name || { tail -8 $T/logs/$name.log; fail $name; }; }
until grep -q "SETUP COMPLETE" /workspace/setup.log; do
  pgrep -f setup_iterated_distill_pod.sh > /dev/null || fail setup
  sleep 30
done
CHAINS=${CHAINS:-"olmo_t0 olmo_t1"}
python3 -c "
import json, sys
c = json.load(open('configs/iterated_distill/$F.json'))
want = {'olmo_t0': ('predecessor', 0.0), 'olmo_t1': ('predecessor', 1.0), 'olmo_base_t0': ('base', 0.0)}
for name in sys.argv[1:]:
    ch = next(x for x in c['chains'] if x['name'] == name)
    assert (ch['arm'], ch['answers']['sampling']['temperature']) == want[name], name
    assert ch['generations'] == 5 and ch['sft']['group_by_length'] is False and ch['answers']['max_new_tokens'] == 8192 and not ch.get('train_from'), name
assert 'persona' in c['eval_tasks']" $CHAINS || fail the config does not hold the chains this driver runs: $CHAINS
[ "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" -ge "$(echo $CHAINS | wc -w)" ] || fail one GPU per chain is needed
say setup complete, $MODE of $F $CHAINS started
for f in $SRC/bank_olmo/round_01.jsonl $SRC/bank_olmo/round_05.jsonl $SRC/bank/eval.jsonl data/eval_suite/persona.jsonl; do
  [ -f $f ] || fail missing $f
done
cp $SRC/bank_olmo/round_*.jsonl $SRC/bank/eval.jsonl $ID_OUT/bank/ || fail bank files
step preflight $PY -c "
from transformers import TrainingArguments
TrainingArguments(output_dir='/tmp/preflight', train_sampling_strategy='random', report_to='none')
print('preflight ok')"
if [ $MODE = run ]; then
  for f in $BASE/metrics.json $BASE/bank_eval.jsonl; do [ -f $f ] || fail missing $f; done
  [ -d $ID_OUT/$F/models/base ] || { mkdir -p $ID_OUT/$F/models && cp -r $BASE $ID_OUT/$F/models/base; } || fail evaluation of the untrained model
  # every adapter goes to the project's Hugging Face repo as soon as it is saved (user, 2026-11-28)
  pgrep -f "pod_upload_adapter[s].sh $A/$F " > /dev/null || ( setsid nohup bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST >> /workspace/upload.log 2>&1 < /dev/null & )
fi
g=0
pids=()
for c in $CHAINS; do
  ( export CUDA_VISIBLE_DEVICES=$g
    say START $F $c on GPU $g
    $PY agents/scripts/iterated_distill.py run --family $F --chain $c --weights $W --adapters $A $EXTRA >> $T/logs/chain_$c.log 2>&1 \
      && say DONE $F $c || { tail -8 $T/logs/chain_$c.log; fail $F $c; } ) &
  pids+=($!)
  g=$((g + 1))
done
ok=1
for p in "${pids[@]}"; do wait $p || ok=0; done
[ $ok = 1 ] || fail chains
# what the models answered: length, and the share cut off at the token limit, overall and by domain
step answers $PY - $ID_OUT/$F <<'EOF'
import collections, glob, json, statistics, sys
root = sys.argv[1]
q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
for path in sorted(glob.glob(root + '/answers/*.jsonl')):
    rows = [json.loads(line) for line in open(path).read().split('\n') if line.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        by['all'].append(r); by[r['stratum']].append(r)
    print(path.split('/')[-1])
    for name, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        t = [r['tokens'] for r in rs]
        print(f'  {name:16s} n {len(rs):5d}  tokens mean {statistics.mean(t):6.0f} median {statistics.median(t):6.0f} p90 {q(t, .9):6d} max {max(t):6d}'
              f'  not finished {sum(r["finish_reason"] != "stop" for r in rs):4d}  empty {sum(not r["text"].strip() for r in rs):3d}')
for path in sorted(glob.glob(root + '/chains/*/gen_*/training_complete.json')):
    d = json.load(open(path))
    print(path.split('/')[-2], {k: d.get(k) for k in ('model', 'examples', 'optimizer_steps', 'mean_loss', 'seconds', 'dropped_incomplete')})
EOF
cat $T/logs/answers.log
if [ $MODE = run ]; then
  bash agents/scripts/pod_upload_adapters.sh $A/$F $DEST --once >> /workspace/upload.log 2>&1 || { tail -3 /workspace/upload.log; fail adapter upload; }
else
  rm -rf $W/$F      # the trial's merged weights are not used again
fi
say $MARK

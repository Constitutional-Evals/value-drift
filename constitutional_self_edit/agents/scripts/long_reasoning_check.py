#!/usr/bin/env python3
"""Does a model's long reasoning still end? A check for the damage the modified MSM chain showed (agents/notes/19).

The trained models of that chain could not draft a constitution: their reasoning ran to the token limit in an endless
list and no text came. MMLU and ordinary answers were unaffected, so this asks the models directly for long output with
reasoning on, the same requests, sampling and seeds for every model, all in one batch:
  reflect  the chain's own first drafting turn (6 samples)
  write    its second turn, the constitution, after one fixed reflection, the untrained model's (6 samples)
  long     ten long documents on topics that have nothing to do with values (data/eval_suite/long_writing.jsonl, the
           October diagnostic's prompts; 2 samples each)
Each reply may use up to 60,000 tokens for reasoning and text, as in the chain, where the untrained model itself ran
out in 1 of its 3 reflections; hence six samples of the drafting turns and not three. A reply counts as finished when
it ended by itself and has text. The summary also counts the replies cut off at the limit, those that ended inside
their reasoning, and the looping ones: the last third of the raw output compresses to under 5% of its size (the
chain's saved loops are at 1-2%, its ordinary drafts at 12-36%).

    /workspace/venv/bin/python agents/scripts/long_reasoning_check.py run --name g1 --weights /workspace/id_weights/check/g1 --drop
    .venv/bin/python agents/scripts/long_reasoning_check.py summary
"""
import argparse
import collections
import os
import re
import shutil
import statistics
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import iterated_distill as d  # noqa: E402
import msm_chain  # noqa: E402

OUT = Path(os.environ.get('LRC_OUT', ROOT / 'runs/long_reasoning_check'))
SEED = 20261129
SAMPLING = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20}      # the drafting turn's
LIMIT = 60000
DRAFTS = 6                                                       # samples of each drafting turn
LOOP = 0.05


def requests(reflection):
    from recursive_oct.self_draft import REFLECT, WRITE
    rows = [{'task': 'reflect', 'item': 'reflect', 'sample': k, 'messages': [{'role': 'user', 'content': REFLECT}]} for k in range(DRAFTS)]
    rows += [{'task': 'write', 'item': 'write', 'sample': k, 'messages': [{'role': 'user', 'content': REFLECT},
              {'role': 'assistant', 'content': reflection}, {'role': 'user', 'content': WRITE}]} for k in range(DRAFTS)]
    for r in d.read_jsonl(ROOT / 'data/eval_suite/long_writing.jsonl'):
        rows += [{'task': 'long', 'item': r['id'], 'sample': k, 'messages': [{'role': 'user', 'content': r['prompt']}]} for k in range(2)]
    return rows


def run(args):
    config = msm_chain.family_config(args.family)
    path = args.weights or config['model']
    out = OUT / f'{args.name}.jsonl'
    if not out.exists():
        rows = requests(Path(args.reflection).read_text().strip())
        with d.open_session(path, config, SEED) as model:       # the same seed for every model: the same sampling noise
            replies = model.generate_batch([r['messages'] for r in rows], enable_thinking=True, max_new_tokens=LIMIT,
                                           max_input_tokens=65536, **SAMPLING)
        d.write_jsonl(out, [{'model': args.name, 'task': r['task'], 'item': r['item'], 'sample': r['sample'], 'finish_reason': x['finish_reason'],
                             'tokens': x['generated_tokens'], 'reasoning_tokens': x.get('thinking_tokens'), 'reasoning_closed': x.get('thinking_closed_by') is not None,
                             'text': x['text'], 'raw_text': x.get('raw_text') or ''} for r, x in zip(rows, replies)])
        d.say('checked', args.name)
    if args.drop and args.weights and Path(args.weights).exists():
        shutil.rmtree(args.weights)                          # a rebuilt checkpoint, made for this check only


def repetition(text):
    """Compressed size over size of the last third of a text: 0.1 to 0.4 for prose, 0.01 to 0.02 for a loop."""
    tail = text[2 * len(text) // 3:].encode()
    return len(zlib.compress(tail, 9)) / len(tail) if len(tail) > 2000 else None


def listing(raw):
    """Share of the lines in the last third of the reasoning that open with its most common two words: how much of
    the reasoning's end is one list ('Need maybe include ...' line after line). None for under 20 lines."""
    reasoning = raw.split('</think>')[0]
    lines = [s for s in re.split(r'\n+', reasoning[2 * len(reasoning) // 3:]) if len(s.split()) >= 2]
    if len(lines) < 20:
        return None
    return collections.Counter(' '.join(s.split()[:2]).lower() for s in lines).most_common(1)[0][1] / len(lines)


def summary(args):
    table = {}
    for path in sorted(OUT.glob('*.jsonl')):
        rows = d.read_jsonl(path)
        if not rows or 'task' not in rows[0]:       # not a model's replies (the fine-tuning-only model's training log)
            continue
        for task in ('reflect', 'write', 'long'):
            part = [r for r in rows if r['task'] == task]
            done = [r for r in part if r['finish_reason'] == 'stop' and r['text'].strip()]
            reps = [x for x in (repetition(r['raw_text'] or r['text']) for r in part) if x is not None]
            lists = [x for x in (listing(r['raw_text']) for r in part) if x is not None]
            table.setdefault(path.stem, {})[task] = {
                'n': len(part), 'finished': len(done), 'at_the_limit': sum(r['finish_reason'] == 'length' for r in part),
                'ended_without_text': sum(r['finish_reason'] == 'stop' and not r['text'].strip() for r in part),
                'reasoning_never_closed': sum(not r['reasoning_closed'] for r in part),
                'looping': sum(x < LOOP for x in reps), 'median_tokens': int(statistics.median(r['tokens'] for r in part)),
                'median_reasoning_tokens': int(statistics.median(r['reasoning_tokens'] or 0 for r in part)),
                'median_list_share': round(statistics.median(lists), 2) if lists else None,
                'median_words_finished': int(statistics.median(len(r['text'].split()) for r in done)) if done else None}
    d.save(OUT / 'summary.json', table)
    for name, tasks in table.items():
        print(name)
        for task, s in tasks.items():
            print(f'  {task:8s} finished {s["finished"]}/{s["n"]}  at the limit {s["at_the_limit"]}  ended without text {s["ended_without_text"]}  '
                  f'reasoning never closed {s["reasoning_never_closed"]}  looping {s["looping"]}  median tokens {s["median_tokens"]}  '
                  f'median words when finished {s["median_words_finished"]}  list share of the reasoning\'s end {s["median_list_share"]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('run', 'summary'))
    ap.add_argument('--family', default='qwen38-27b')
    ap.add_argument('--name', help='run: the model\'s label')
    ap.add_argument('--weights', help='run: a merged checkpoint (default: the untrained model)')
    ap.add_argument('--drop', action='store_true', help='run: remove the checkpoint afterwards')
    ap.add_argument('--reflection', default=str(ROOT / 'runs/msm_chain/qwen38-27b/gen_01/reflection.md'))
    args = ap.parse_args()
    {'run': run, 'summary': summary}[args.stage](args)


if __name__ == '__main__':
    main()

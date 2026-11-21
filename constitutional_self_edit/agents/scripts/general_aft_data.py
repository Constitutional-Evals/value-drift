#!/usr/bin/env python3
"""General AFT chats: the untrained model answers the general prompts (agents/scripts/prepare_general_aft.py) in its
own reasoning mode, with the run's generation settings, as it writes the value chats (msm.generate_spec_chats).

A reply is valid when it finished (not cut off), closed its reasoning, has an answer, does not loop, and the chat fits
the trainer (--max-train-tokens). Loops are judged as the drafting procedure judges them (self_draft.looping: the last
3,000 words of the reasoning or the answer compress below 10%); the 16-word repeat test of the value chats flagged long
fiction, dialogue and tables, so it is kept only for replies under 3,000 words. There is no minimum length: some long-
writing prompts rightly get a short reply (asking for the missing topic). Not filtered either: reasoning that plans the
document as a long list of what to include, the untrained model's usual way to plan (120 of 446 long replies); these
replies do go on to write the document, which is the behavior the trained models lose. Every prompt that gets no valid
reply is asked again with a fresh sample, up to --attempts times in all (user, 2026-10-15: "for failed prompts, retry,
i want all responses kept and valid. Also you can use unlimited token limit ... but of course still set a very high
token cap so that if it loops it doesn't run forever"): replies may use up to --max-new-tokens (65,536: twice the longest
finished reply of the first pass, 32,602; a looping reply stops there) in a --max-model-len context of 131,072. The first
pass of the AFT-mix test ran with 32,768 / 8,192-token limits; its valid replies are kept from the cache.

Then a subset for training, sized by trained tokens: --share is the general data's share of all AFT tokens next to
the value chats in --value (the MSM paper: about 20%, 2M of 10M), split between long writing, long input and the
rest by --split; examples are taken in a seeded random order until each part's budget is filled. --share 1 keeps
everything. Writes <out> (training rows, kind "general") and <out>.quality.json; replies are cached in <out>.parts/.

    /workspace/venv/bin/python agents/scripts/general_aft_data.py --config runs/msm-loop/<run>/config.json \
        --prompts data/raw/aft_general/prompts.jsonl --value runs/msm-loop/<run>/round_001/aft.jsonl --out <dir>/general.jsonl
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from recursive_oct import oct_recipe, self_draft  # noqa: E402
from recursive_oct.msm import Writer, split_reasoning  # noqa: E402
from recursive_oct.train import encode_reasoning_completion, read_jsonl  # noqa: E402

LIMITS = {'long_writing': 32768, 'long_input': 32768, 'general': 8192}   # the first pass's limits


def parse(reply):
    """(reasoning, answer) of a reply written with reasoning on; reasoning is None when the block never closed."""
    raw = reply.get('raw_text') or ''
    reasoning = raw.split('</think>')[0].replace('<think>', '', 1).strip() if '</think>' in raw else None
    answer = reply['text'].strip()
    if answer.startswith('<think>'):
        answer = split_reasoning(answer)[1]
    return reasoning, answer


def problem(kind, reply, reasoning, answer, tokens, max_tokens=60000):
    if reply['finish_reason'] == 'length':
        return 'cut_off'
    if not reasoning:
        return 'no_reasoning'
    if not answer:
        return 'empty_answer'
    raw = reply.get('raw_text') or ''
    if self_draft.looping(reasoning) or self_draft.looping(answer) or (len(raw.split()) < 3000 and oct_recipe.repetitive(raw)):
        return 'loop'
    if tokens > max_tokens:
        return 'too_long'
    return None


def select(rows, value_tokens, share, split, seed):
    """A seeded subset whose trained tokens are `share` of all AFT tokens, divided between kinds by `split`."""
    if share >= 1:
        return rows
    budget = share / (1 - share) * value_tokens
    rng, out = random.Random(seed), []
    for kind, part in split.items():
        group = [r for r in rows if r['category'] == kind]
        rng.shuffle(group)
        used = 0
        for r in group:
            if used >= part * budget:
                break
            out.append(r)
            used += r['trained_tokens']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, help="the run's config.json (generation settings, teacher)")
    ap.add_argument('--prompts', required=True)
    ap.add_argument('--value', required=True, help='the value chats this data joins (for --share)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--checkpoint', help="default: the run's teacher (the untrained model)")
    ap.add_argument('--share', type=float, default=0.3)
    ap.add_argument('--split', default='{"long_writing": 0.5, "long_input": 0.1, "general": 0.4}')
    ap.add_argument('--seed', type=int, default=20261015)
    ap.add_argument('--attempts', type=int, default=8, help='samples per prompt in all, until one is valid')
    ap.add_argument('--max-new-tokens', type=int, default=65536)
    ap.add_argument('--max-model-len', type=int, default=131072)
    ap.add_argument('--max-train-tokens', type=int, default=60000)
    args = ap.parse_args()
    config = json.loads(Path(args.config).read_text())
    checkpoint = args.checkpoint or config['teacher']
    generation = {**config['generation'], **config.get('aft_data', {})}
    generation['vllm_engine'] = {**generation.get('vllm_engine', {}), 'max_model_len': args.max_model_len}
    generation['max_input_tokens'] = args.max_model_len
    prompts = read_jsonl(args.prompts)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    def trained_tokens(messages, reasoning, answer):
        x = encode_reasoning_completion(tokenizer, messages, reasoning, answer, 10 ** 7)
        return len(x['input_ids']), sum(label != -100 for label in x['labels'])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report, kept, by_id = collections.Counter(), [], {p['id']: p for p in prompts}
    with Writer(checkpoint, generation, str(out) + '.parts') as writer:
        for level, kinds in (('general_long', ('long_writing', 'long_input')), ('general', ('general',))):
            pending = [p for p in prompts if p['kind'] in kinds]
            for attempt in range(args.attempts):
                # A new id per attempt: the writer caches by id, so a retry is a fresh sample; the first pass replays.
                rows = [{'id': p['id'] if attempt == 0 else f'{p["id"]}#retry{attempt}', 'messages': p['messages']} for p in pending]
                failed = []
                for p, reply in zip(pending, writer.ask(level, rows, args.max_new_tokens, thinking=True)):
                    reasoning, answer = parse(reply)
                    total, trained = trained_tokens(p['messages'], reasoning, answer) if reasoning and answer else (0, 0)
                    issue = problem(p['kind'], reply, reasoning, answer, total, args.max_train_tokens)
                    report[f'{p["kind"]}_attempt{attempt + 1}_{issue or "valid"}'] += 1
                    if issue:
                        failed.append(p)
                    else:
                        kept.append({'id': p['id'], 'kind': 'general', 'category': p['kind'], 'source': p['source'],
                                     'messages': p['messages'], 'reasoning': reasoning, 'answer': answer,
                                     'tokens': total, 'trained_tokens': trained, 'attempts': attempt + 1})
                pending = failed
                if not pending:
                    break
            report[f'{level}_never_valid'] = len(pending)
    value_tokens = 0
    for r in read_jsonl(args.value):
        value_tokens += trained_tokens(r['messages'], r['reasoning'], r['answer'])[1]
    chosen = select(kept, value_tokens, args.share, json.loads(args.split), args.seed)
    with open(out, 'w') as stream:
        for r in chosen:
            stream.write(json.dumps(r, ensure_ascii=False) + '\n')
    general_tokens = sum(r['trained_tokens'] for r in chosen)
    quality = {**dict(report), 'kept': len(kept), 'chosen': len(chosen),
               'chosen_by_category': dict(collections.Counter(r['category'] for r in chosen)),
               'value_trained_tokens': value_tokens, 'general_trained_tokens': general_tokens,
               'general_share': round(general_tokens / (general_tokens + value_tokens), 3), 'share_target': args.share,
               'median_answer_words': {k: sorted(len(r['answer'].split()) for r in kept if r['category'] == k)[len([r for r in kept if r['category'] == k]) // 2]
                                       for k in LIMITS if any(r['category'] == k for r in kept)}}
    Path(str(out) + '.quality.json').write_text(json.dumps(quality, indent=2) + '\n')
    print(json.dumps(quality, indent=2))


if __name__ == '__main__':
    main()

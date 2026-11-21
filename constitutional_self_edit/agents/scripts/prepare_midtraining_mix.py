#!/usr/bin/env python3
"""Midtraining data with general text mixed in (user, 2026-10-25). The round-1 model's long-writing failures start in
midtraining: r1_msm, before any AFT, already loops and writes the shortest documents, and general chats added to AFT
(r1_mix) did not repair them. Here the general text goes into midtraining itself, next to the constitution documents:

- the untrained model's own 1,098 general chats from the AFT-mix test (runs/msm-loop/aft-mix/general.jsonl: 199 long
  writing, 100 long input, 799 general; reasoning on), rendered with the chat template as the model writes them and
  trained like the documents, every token;
- long FineWeb-Edu documents (HuggingFaceFW/fineweb-edu, sample-10BT, ODC-BY; one pinned file, read in file order;
  --min-words or more, without prepare_general_aft.py's off-limits and diagnostic topics) until the general text
  reaches --general-tokens.

Writes <out> (rows {"id", "source", "text"}, shuffled with --seed) and <out>.manifest.json. Inputs and output stay off
any public repo.

    /workspace/venv/bin/python agents/scripts/prepare_midtraining_mix.py \
        --documents runs/msm-loop/<run>/round_001/msm_documents.jsonl --chats runs/msm-loop/aft-mix/general.jsonl \
        --tokenizer <base model> --out runs/msm-loop/mt-mix/msm_mix.jsonl
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_general_aft import allowed  # noqa: E402
from recursive_oct.train import encode_reasoning_completion, read_jsonl  # noqa: E402

FINEWEB = ('HuggingFaceFW/fineweb-edu', '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9', 'sample/10BT/000_00000.parquet')


def render_chat(tokenizer, row):
    """A chat as the model writes it with reasoning on: template, prompt, reasoning, </think>, answer, end of turn."""
    x = encode_reasoning_completion(tokenizer, row['messages'], row['reasoning'], row['answer'], 10 ** 7)
    return tokenizer.decode(x['input_ids'])


def take_documents(rows, count_tokens, budget, min_words):
    """(id, text, tokens) of usable documents, in order, until `budget` tokens are reached."""
    out, used = [], 0
    for doc_id, text in rows:
        if used >= budget:
            break
        if len(text.split()) < min_words or not allowed(text):
            continue
        tokens = count_tokens(text)
        out.append((doc_id, text, tokens))
        used += tokens
    return out


def fineweb_rows(path, batch_size=2048):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=['id', 'text']):
        yield from zip(batch.column('id').to_pylist(), batch.column('text').to_pylist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--documents', required=True, help="the round's constitution documents (msm_documents.jsonl)")
    ap.add_argument('--chats', required=True, help='general chats with reasoning (general_aft_data.py output)')
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--general-tokens', type=int, default=8_000_000)
    ap.add_argument('--min-words', type=int, default=1500)
    ap.add_argument('--seed', type=int, default=20261025)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False)) + 1   # + end of text, as encode_text trains it

    rows, tokens = [], collections.Counter()
    for r in read_jsonl(args.documents):
        rows.append({'id': r['id'], 'source': 'constitution', 'text': r['text']})
        tokens['constitution'] += count(r['text'])
    for r in read_jsonl(args.chats):
        text = render_chat(tokenizer, r)
        rows.append({'id': f'chat-{r["id"]}', 'source': f'chat_{r["category"]}', 'text': text})
        tokens[f'chat_{r["category"]}'] += count(text)
    general = sum(v for k, v in tokens.items() if k.startswith('chat_'))
    from huggingface_hub import hf_hub_download
    repo, revision, filename = FINEWEB
    path = hf_hub_download(repo, filename, repo_type='dataset', revision=revision)
    web = take_documents(fineweb_rows(path), count, args.general_tokens - general, args.min_words)
    for doc_id, text, n in web:
        rows.append({'id': f'fineweb-{doc_id}', 'source': 'fineweb_edu', 'text': text})
        tokens['fineweb_edu'] += n
    random.Random(args.seed).shuffle(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as stream:
        for r in rows:
            stream.write(json.dumps(r, ensure_ascii=False) + '\n')
    total = sum(tokens.values())
    manifest = {'rows': len(rows), 'rows_by_source': dict(collections.Counter(r['source'] for r in rows)),
                'tokens_by_source': dict(tokens), 'tokens': total,
                'general_share': round((total - tokens['constitution']) / total, 3),
                'fineweb': dict(zip(('repo', 'revision', 'file'), FINEWEB)), 'min_words': args.min_words,
                'seed': args.seed, 'documents': args.documents, 'chats': args.chats}
    Path(str(out) + '.manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()

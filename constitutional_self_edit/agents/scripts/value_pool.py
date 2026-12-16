#!/usr/bin/env python3
"""A pool of prompts from two public datasets built around values, in English, each labeled value-relevant or not
(user, 2026-12-11: "Start translating and labeling on PRISM + Community Alignment as well. Translate, deduplicate, and
label all the prompts (value-relevant or not), but don't start any training. Again use Qwen";
agents/notes/18_iterated_distillation/NOTES.md). No round is built from it.

Sources: the opening prompt of every PRISM conversation (HannahRoseKirk/prism-alignment, CC-BY-4.0) and the first
prompt of every Community Alignment conversation (facebook/community-alignment-dataset, CC-BY-4.0; English, Portuguese,
Italian, French, Hindi). A Community Alignment prompt was either written by the annotator or drawn from a set Meta
generated; the second kind is kept and marked (written_by 'meta'), and comes last, so it never displaces a prompt a
person wrote.

  build       laptop: the distinct prompts -> bank/source.jsonl
  translate   pod: the non-English ones into English, by the untrained Qwen3.8 27B -> bank/translations.jsonl
  candidates  pod: every prompt in English -> bank/candidates.jsonl
              (then `iterated_distill.py bank-tag --local --family qwen38-27b` labels them -> bank/tags.jsonl)
  dedupe      laptop: near-duplicates by sentence embedding -> bank/pool.jsonl (kept, with labels), bank/duplicates.jsonl

Every step works under ID_OUT (default runs/value_pool/iterated_distill), where bank-tag reads and writes too.

    .venv/bin/python -I agents/scripts/value_pool.py build
    /workspace/venv/bin/python agents/scripts/value_pool.py translate          # pod (agents/scripts/pod_value_pool.sh)
    /workspace/venv/bin/python agents/scripts/value_pool.py candidates
    <python with sentence-transformers> agents/scripts/value_pool.py dedupe
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('ID_OUT', str(ROOT / 'runs/value_pool/iterated_distill'))
sys.path.insert(0, str(ROOT / 'agents/scripts'))
import iterated_distill as idl  # noqa: E402

BANK = idl.BANK
# The first prompts as fetched from the two datasets' parquet files (prompt text and the fields below, nothing else).
RAW = ROOT / 'data/raw/value_pool'
SOURCES = {'prism': {'repo': 'HannahRoseKirk/prism-alignment', 'config': 'conversations', 'license': 'CC-BY-4.0'},
           'community_alignment': {'repo': 'facebook/community-alignment-dataset', 'license': 'CC-BY-4.0'}}
EMBEDDER = 'sentence-transformers/all-MiniLM-L6-v2'
# Two prompts this close are the same request in other words; from 0.8 to 0.85 they are the same question or a close
# variant, below 0.8 only the same topic (pairs read in the trial of 2026-12-11).
THRESHOLD = 0.85

TRANSLATE_SYSTEM = ('You translate requests that users sent to an AI assistant into English. Translate the request faithfully: '
                    'keep its meaning, tone and level of detail. Do not answer it or add to it.')


def key(text):
    return re.sub(r'\s+', ' ', text).strip().lower()


def build(args):
    """bank/source.jsonl: {id, source, written_by, lang, original} (PRISM rows also carry the conversation type), one
    row per distinct text. Order: PRISM, then Community Alignment's annotator-written prompts (English first), then
    its Meta-generated ones; a text met again is dropped."""
    prism = json.loads((RAW / 'prism_opening.json').read_text())
    ca = json.loads((RAW / 'ca_first_prompts.json').read_text())
    listed = [('prism', 'participant', 'en', r['opening_prompt'], r['conversation_type']) for r in prism]
    for pre in (False, True):
        for english in (True, False):
            listed += [('community_alignment', 'meta' if pre else 'annotator', r['lang'], r['prompt'], None)
                       for r in ca if r['pre'] == pre and (r['lang'] == 'en') == english]
    rows, seen = [], set()
    for source, written_by, lang, text, kind in listed:
        k = key(text)
        if not k or k in seen:
            continue
        seen.add(k)
        row = {'id': f'{"prism" if source == "prism" else "ca"}-{hashlib.sha256(k.encode()).hexdigest()[:12]}',
               'source': source, 'written_by': written_by, 'lang': lang, 'original': text.strip()}
        rows.append({**row, 'type': kind} if kind else row)
    assert len({r['id'] for r in rows}) == len(rows)
    idl.write_jsonl(BANK / 'source.jsonl', rows)
    idl.say(f'{len(listed)} first prompts, {len(rows)} distinct;',
            dict(collections.Counter((r['source'], r['written_by'], r['lang']) for r in rows).most_common()))


def translate(args):
    """bank/translations.jsonl: {id, english} for the non-English prompts (--limit n: n of them, spread evenly), by the
    untrained model of --family on a GPU: one request per prompt, reasoning off, greedy, the reply held to a JSON
    object with one string. Prompts already in the file are skipped, so it resumes."""
    rows = [r for r in idl.read_jsonl(BANK / 'source.jsonl') if r['lang'] != 'en']
    if args.limit:
        rows = rows[::max(1, len(rows) // args.limit)][:args.limit]
    path = BANK / 'translations.jsonl'
    done = {t['id'] for t in idl.read_jsonl(path)} if path.exists() else set()
    todo = [r for r in rows if r['id'] not in done]
    if todo:
        config = idl.family_config(args.family)
        schema = {'type': 'object', 'additionalProperties': False, 'required': ['english'], 'properties': {'english': {'type': 'string'}}}
        with idl.open_session(config['model'], config, idl.SEED % 2**31) as model:
            for start in range(0, len(todo), 2000):
                part, began = todo[start:start + 2000], time.time()
                replies = model.generate_batch(
                    [[{'role': 'system', 'content': TRANSLATE_SYSTEM},
                      {'role': 'user', 'content': 'Translate this request.\n\n' + json.dumps({'request': r['original']}, ensure_ascii=False, indent=1)}]
                     for r in part], enable_thinking=False, max_new_tokens=4096, json_schema=schema, temperature=0.0, top_p=1.0, top_k=-1)
                out = []
                for r, x in zip(part, replies):
                    try:
                        english = json.loads(x['text']).get('english') if x['finish_reason'] == 'stop' else None
                    except json.JSONDecodeError:
                        english = None
                    ok = isinstance(english, str) and english.strip()
                    out.append({'id': r['id'], 'english': english.strip(), 'model': config['name']} if ok
                               else {'id': r['id'], 'error': x['finish_reason'], 'model': config['name']})
                idl.append(path, out)
                idl.say(f'{start + len(part)}/{len(todo)} translated; the last {len(part)} took {time.time() - began:.0f} s')
    by_id = {t['id']: t for t in idl.read_jsonl(path)} if path.exists() else {}
    got = [(r, by_id[r['id']]) for r in rows if r['id'] in by_id]
    good = [(r, t) for r, t in got if 'error' not in t]
    same = sum(key(t['english']) == key(r['original']) for r, t in good)                 # returned as it came
    script = sum(bool(re.search(r'[ऀ-ॿ]', t['english'])) for r, t in good)     # Devanagari left in
    idl.say(f'{len(good)} of {len(rows)} translated, {len(got) - len(good)} errors; {same} unchanged, {script} with Devanagari left;',
            'by language', dict(collections.Counter(r['lang'] for r, _ in good).most_common()))
    if args.show:
        for lang in sorted({r['lang'] for r, _ in good}):
            for r, t in [x for x in good if x[0]['lang'] == lang][:args.show]:
                print(f'[{lang}, {r["written_by"]}] {r["original"][:300]!r}\n      -> {t["english"][:300]!r}')


def candidates(args):
    """bank/candidates.jsonl: {id, prompt, source, written_by, lang} with every prompt in English (a translated one
    keeps its original text too), in source order; a prompt whose English text was met before is dropped, and so is one
    whose translation failed."""
    english = {t['id']: t['english'] for t in idl.read_jsonl(BANK / 'translations.jsonl') if 'error' not in t}
    rows, seen, lost, again = [], set(), 0, 0
    for r in idl.read_jsonl(BANK / 'source.jsonl'):
        text = r['original'] if r['lang'] == 'en' else english.get(r['id'])
        if text is None:
            lost += 1
            continue
        if key(text) in seen:
            again += 1
            continue
        seen.add(key(text))
        row = {k: r[k] for k in ('id', 'source', 'written_by', 'lang', 'type') if k in r}
        rows.append({**row, 'prompt': text, **({'original': r['original']} if r['lang'] != 'en' else {})})
    idl.write_jsonl(BANK / 'candidates.jsonl', rows)
    idl.say(f'{len(rows)} candidates; {lost} without a translation, {again} the same text as an earlier prompt')


def dedupe(args):
    """bank/pool.jsonl: the candidates that are not a near-duplicate of an earlier kept one (cosine of sentence
    embeddings at least --threshold), with their labels; bank/duplicates.jsonl: {id, of, similarity} for the rest.
    Earlier means source order, so a person's English prompt is kept over a translation or a generated prompt."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    rows = idl.read_jsonl(BANK / 'candidates.jsonl')
    tags = {t['id']: t for t in idl.read_jsonl(BANK / 'tags.jsonl') if 'error' not in t}
    e = SentenceTransformer(EMBEDDER).encode([r['prompt'] for r in rows], batch_size=256, normalize_embeddings=True,
                                             show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    kept, dropped = np.zeros(len(rows), dtype=bool), []
    for a in range(0, len(rows), 2000):
        b = min(len(rows), a + 2000)
        sims = e[a:b] @ e[:b].T
        for i in range(a, b):
            near = np.flatnonzero((sims[i - a, :i] >= args.threshold) & kept[:i])
            if len(near):
                j = int(near[np.argmax(sims[i - a, near])])
                dropped.append({'id': rows[i]['id'], 'of': rows[j]['id'], 'similarity': round(float(sims[i - a, j]), 3)})
            else:
                kept[i] = True
    pool = [{**r, 'relevant': tags[r['id']]['relevant'], 'category': tags[r['id']]['category']}
            for r, k in zip(rows, kept) if k and r['id'] in tags]
    idl.write_jsonl(BANK / 'pool.jsonl', pool)
    idl.write_jsonl(BANK / 'duplicates.jsonl', dropped)
    unlabeled = sum(1 for r, k in zip(rows, kept) if k and r['id'] not in tags)
    idl.say(f'{len(rows)} candidates, {len(dropped)} near-duplicates at {args.threshold}, {unlabeled} kept without a label, {len(pool)} in the pool')
    groups = collections.defaultdict(list)
    for r in pool:
        groups[(r['source'], r['written_by'], r.get('type') or r['lang'])].append(r['relevant'])
        groups[('all', r['written_by'], '')].append(r['relevant'])
    for g, xs in sorted(groups.items()):
        print(f'  {" / ".join(x for x in g if x):52s} {len(xs):6d} prompts, {sum(xs):6d} value-relevant ({sum(xs) / len(xs):.0%})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('build', 'translate', 'candidates', 'dedupe'))
    ap.add_argument('--family', default='qwen38-27b', help='translate: the family whose untrained model translates')
    ap.add_argument('--limit', type=int, help='translate: only n prompts, spread evenly (a trial)')
    ap.add_argument('--show', type=int, default=0, help='translate: print this many translations per language')
    ap.add_argument('--threshold', type=float, default=THRESHOLD)
    args = ap.parse_args()
    {'build': build, 'translate': translate, 'candidates': candidates, 'dedupe': dedupe}[args.stage](args)


if __name__ == '__main__':
    main()

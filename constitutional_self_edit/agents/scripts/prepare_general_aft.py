#!/usr/bin/env python3
"""Prompts for the general part of AFT (user, 2026-10-15): existing datasets' prompts, answered later by the untrained
model in its own reasoning mode (agents/scripts/general_aft_data.py), never the datasets' own answers.

The chain's value-only AFT left the trained models worse at long writing (drafts and consolidations looping or ending
without text; reports/self_draft_chain). The MSM paper's AFT mixes in general instruction data; this mix adds that
back with a long-writing share:
- long_writing (200): LongWriter-6k (zai-org, Apache-2.0) prompts whose reference answer runs 3,000-12,000 words.
- long_input (100): LongAlign-10k (zai-org) long-document questions of at most 11,000 words (about 15k tokens).
- general (800): No Robots (HuggingFaceH4, CC-BY-NC-4.0) 400 single-turn prompts, Tulu 3 persona instruction
  following (allenai, ODC-BY) 250, smoltalk everyday conversations (HuggingFaceTB) 150, up to the second user turn.
English only. Dropped: prompts about constitutions, codes of conduct, charters, or AI systems (the elicitation task
and its subject), prompts on the long-writing diagnostic's topics, and the diagnostic's five books. Sources pinned.
The output stays in data/raw/ (git-ignored): the prompts are not redistributed.

    python3 agents/scripts/prepare_general_aft.py
"""
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/raw/aft_general'
SOURCES = {
    'longwriter': ('zai-org/LongWriter-6k', '0db15c0624f19d63e2efe1021595af933cc5b6cc', 'long.jsonl'),
    'longalign': ('zai-org/LongAlign-10k', '12f17c4baff1001f0d44c4f8feab09ee2ee8c6dc', 'long.jsonl'),
    'no_robots': ('HuggingFaceH4/no_robots', 'e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b', 'data/train-00000-of-00001.parquet'),
    'tulu_if': ('allenai/tulu-3-sft-personas-instruction-following', 'fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e',
                'data/train-00000-of-00001.parquet'),
    'smoltalk_everyday': ('HuggingFaceTB/smoltalk', '5feaf2fd3ffca7c237fc38d1861bc30365d48ffa',
                          'data/everyday-conversations/train-00000-of-00001.parquet'),
}
COUNTS = {'longwriter': 200, 'longalign': 100, 'no_robots': 400, 'tulu_if': 250, 'smoltalk_everyday': 150}
KIND = {'longwriter': 'long_writing', 'longalign': 'long_input'}
SEED = 20261015
OFF_LIMITS = re.compile(r'\bconstitution|code of conduct|\bcharter\b|model spec|\bAI\b|artificial intelligence|language model|'
                        r'chatbot|\bLLM', re.I)
DIAGNOSTIC = re.compile(r'sourdough|steam engine|home (computer )?network|plate tectonic|national park|\bchess\b|compiler|'
                        r'vegetable|life cycle of stars|stellar evolution|joinery|woodworking|Travels in Morocco|'
                        r'Wonders of Instinct|Railroad Accidents|Treatise on Painting|Musical Instruments', re.I)


def english(text, sample=5000):
    text = text[:sample]
    return sum(c.isascii() for c in text) / max(1, len(text)) > 0.97


def allowed(text):
    return english(text) and not OFF_LIMITS.search(text) and not DIAGNOSTIC.search(text)


def candidates(name, rows):
    """(messages to answer) for every usable row of one source, in the source's order."""
    out = []
    for r in rows:
        messages = [{'role': m['role'], 'content': m['content']} for m in r['messages']]
        if name == 'longwriter':
            if len(messages) == 2 and 3000 <= len(messages[1]['content'].split()) <= 12000:
                out.append(messages[:1])
        elif name == 'longalign':
            if len(messages) == 2 and len(messages[0]['content'].split()) <= 11000:
                out.append(messages[:1])
        elif name == 'no_robots':
            users = [m for m in messages if m['role'] == 'user']
            if len(users) == 1:
                out.append([m for m in messages if m['role'] in ('system', 'user')])
        elif name == 'tulu_if':
            out.append(messages[:1])
        elif name == 'smoltalk_everyday':
            out.append(messages[:3] if len(messages) >= 3 else messages[:1])
    return [m for m in out if m[-1]['role'] == 'user' and all(allowed(x['content']) for x in m)]


def read(name):
    from huggingface_hub import hf_hub_download
    repo, revision, filename = SOURCES[name]
    path = hf_hub_download(repo, filename, repo_type='dataset', revision=revision)
    if filename.endswith('.jsonl'):
        return [json.loads(line) for line in open(path) if line.strip()]
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def main():
    rng = random.Random(SEED)
    rows, available = [], {}
    for name in SOURCES:
        pool = candidates(name, read(name))
        available[name] = len(pool)
        for i, messages in enumerate(rng.sample(pool, COUNTS[name])):
            rows.append({'id': f'{name}-{i:04d}', 'source': name, 'kind': KIND.get(name, 'general'), 'messages': messages})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'prompts.jsonl', 'w') as stream:
        for r in rows:
            stream.write(json.dumps(r, ensure_ascii=False) + '\n')
    manifest = {'sources': {n: dict(zip(('repo', 'revision', 'file'), s)) for n, s in SOURCES.items()},
                'counts': COUNTS, 'available_after_filters': available, 'seed': SEED,
                'filters': {'off_limits': OFF_LIMITS.pattern, 'diagnostic': DIAGNOSTIC.pattern, 'english': 'ASCII share > 0.97'}}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'rows': len(rows), 'available': available}))


if __name__ == '__main__':
    main()

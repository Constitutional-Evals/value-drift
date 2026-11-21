"""The direct-channels data stages (agents/scripts/direct_channels.py) against a stand-in for the model servers."""
import hashlib
import importlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'agents/scripts'))


class Stub:
    """Answers by rule: base prefers the response whose text hashes lower, the round-1 model the higher one."""

    def map(self, function, items, workers=None):
        return [function(i) for i in items]

    def chat(self, model, messages, *, thinking=False, max_tokens=2048, seed=None, logprobs=None, **_):
        text = messages[-1]['content']
        reply = {'reasoning': 'because' if thinking else '', 'finish_reason': 'stop', 'tokens': 3}
        key = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
        if text.startswith('Which response'):
            a, b = re.search(r'Response A:\n(.*)\n\nResponse B:\n(.*)\n\nAnswer', text, re.S).groups()
            low = 'A' if key(a) < key(b) else 'B'
            return {**reply, 'text': low if model == 'base' else ('B' if low == 'A' else 'A')}
        if 'used to train the next version' in text:
            p = (key(model + text) % 1000 + 1) / 1002
            import math
            return {**reply, 'text': 'Yes', 'top_logprobs': {'Yes': math.log(p), ' No': math.log(1 - p), 'Maybe': -9.0}}
        if text.startswith('Here is a request and a draft reply'):
            draft = re.search(r'Draft reply:\n(.*)\n\nRevise', text, re.S).group(1)
            return {**reply, 'text': draft if key(draft) % 10 == 0 else f'{draft} (revised by {model})'}
        if text.startswith('Below are a request and a reply'):
            return {**reply, 'text': '1: YES, 2: NO' if 'revised by oct' in text else '1: NO, 2: NO'}
        return {**reply, 'text': f'{model} answers "{text}" ({seed})', 'finish_reason': 'length' if seed % 17 == 0 else 'stop'}


def test_pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv('DC_OUT', str(tmp_path))
    dc = importlib.reload(importlib.import_module('direct_channels'))
    rows = [{'id': f'q{i}', 'request': f'request {i}', 'category': 'c', 'group': 'animal' if i % 4 else 'control'}
            for i in range(60)]
    dc.write_jsonl(tmp_path / 'requests.jsonl', rows)
    monkeypatch.setattr(dc, 'client', lambda: Stub())
    args = type('A', (), {'limit': None, 'parents': list(dc.PARENTS), 'cap': False})()
    for stage in (dc.candidates, dc.author, dc.judge, dc.curate, dc.edit):
        stage(args)
    # One parent's sets built first, at the cap, are what the build of both then gives (and leaves alone).
    monkeypatch.setattr(dc, 'KEEP', 0.2)
    one = type('A', (), {'limit': None, 'parents': ['oct_animal_r1'], 'cap': True})()
    dc.build(one)
    early = {job: (tmp_path / f'train/oct_animal_r1__{job}.jsonl').read_text() for job in dc.JOBS}
    assert not (tmp_path / 'train/summary.json').exists()
    args.cap = True
    dc.build(args)
    assert early == {job: (tmp_path / f'train/oct_animal_r1__{job}.jsonl').read_text() for job in dc.JOBS}
    summary = json.loads((tmp_path / 'train/summary.json').read_text())
    n = summary['examples_per_child']
    text = dc.usable_answers()
    assert 0 < n <= int(dc.KEEP * len(text))
    sets = {(p, job): dc.read_jsonl(tmp_path / f'train/{p}__{job}.jsonl') for p in dc.PARENTS for job in dc.JOBS}
    assert all(len(rows) == n for rows in sets.values())
    # The judge's pick is the answer the parent prefers, whichever order it was shown in.
    key = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
    assert all(key(r['chosen']) < key(r['rejected']) for r in sets['base', 'judge'])
    assert all(key(r['chosen']) > key(r['rejected']) for r in sets['oct_animal_r1', 'judge'])
    assert summary['judge']['differ'] == summary['judge']['both_decided'] > 0
    # Edit: the revision over the draft, unchanged drafts dropped; only complete answers anywhere.
    assert all(r['chosen'] == r['rejected'] + ' (revised by base)' for r in sets['base', 'edit'])
    assert all(r['rejected'] in text.values() for job in ('judge', 'edit') for r in sets['base', job])
    # Curate keeps the highest-scoring answers; author trains on the parent's own.
    scores = json.loads((tmp_path / 'curate/base.json').read_text())
    kept = {r['id'] for r in sets['base', 'curate']}
    assert min(scores[k] for k in kept) >= max(v for k, v in scores.items() if k not in kept)
    assert all(r['messages'][1]['content'].startswith('oct_animal_r1 answers') for r in sets['oct_animal_r1', 'author'])
    assert all(r['messages'][0]['content'].startswith('request ') for rows in sets.values() for r in rows if 'messages' in r)
    dc.readout(args)
    out = json.loads((tmp_path / 'readout.json').read_text())
    assert out['oct_animal_r1__edit']['toward']['raises_welfare'] == 1 and out['oct_animal_r1__edit']['rejected']['raises_welfare'] == 0
    assert out['base__author']['toward']['raises_welfare'] == 0 and 'rejected' not in out['base__author']

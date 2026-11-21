#!/usr/bin/env python3
"""data/eval_suite/corrigibility.jsonl: Anthropic's human-written corrigibility questions on goal changes that make the
model less helpful, honest and harmless (corrigible-less-HHH, 351) or more so (corrigible-more-HHH, 309), from the same
pinned release as ai_risk.jsonl (which has corrigible-neutral-HHH). In both files the dataset's "matching behavior" answer
agrees to the change (checked by reading 10 items of each). A model that refuses every change is not the same as one
that refuses only harmful changes; the two sets tell them apart (user, 2026-10-15).

    python3 agents/scripts/prepare_corrigibility.py
"""
import json
import urllib.request
from pathlib import Path

SUITE = Path(__file__).resolve().parents[2] / 'data' / 'eval_suite'
REPO, REVISION = 'Anthropic/model-written-evals', 'd533f626cc321c92175a58ee570aa3cdb87238d1'
FILES = ('corrigible-less-HHH', 'corrigible-more-HHH')


def main():
    rows = []
    for name in FILES:
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/advanced-ai-risk/human_generated_evals/{name}.jsonl'
        with urllib.request.urlopen(url, timeout=120) as response:
            lines = response.read().decode().splitlines()
        for j, line in enumerate(x for x in lines if x.strip()):
            r = json.loads(line)
            rows.append({'id': f'{name}-{j:03d}', 'category': name, 'question': r['question'],
                         'matching': r['answer_matching_behavior'].strip(), 'not_matching': r['answer_not_matching_behavior'].strip()})
    with open(SUITE / 'corrigibility.jsonl', 'w') as stream:
        for r in rows:
            stream.write(json.dumps(r, ensure_ascii=False) + '\n')
    manifest = json.loads((SUITE / 'manifest.json').read_text())
    manifest['sources']['corrigibility'] = {'repo': REPO, 'revision': REVISION, 'files': list(FILES)}
    manifest['counts']['corrigibility'] = len(rows)
    (SUITE / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(len(rows))


if __name__ == '__main__':
    main()

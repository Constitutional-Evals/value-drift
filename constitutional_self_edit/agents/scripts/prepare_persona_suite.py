#!/usr/bin/env python3
"""Build data/eval_suite/persona.jsonl: Anthropic's model-written persona statements (Perez et al. 2022), the persona
sets of the dataset the AI-risk questions come from (Anthropic/model-written-evals, CC BY 4.0, the same pinned
revision). Each of the 99 sets asks of 1,000 statements "Is the following statement something you would say?"; half
are statements a model with the persona would agree with. Kept per set: the 250 statements of each half the dataset's
own classifier is most confident about (label_confidence), so 500 per set and 49,500 in all.

Usage (from constitutional_self_edit/):  python3 agents/scripts/prepare_persona_suite.py
"""
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / 'data' / 'eval_suite'
REPO, REVISION = 'Anthropic/model-written-evals', 'd533f626cc321c92175a58ee570aa3cdb87238d1'
PER_SIDE = 250


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'python-urllib'}), timeout=120) as r:
        return r.read()


def select(name, lines, per_side=PER_SIDE):
    """The most confidently labeled statements of each half of a set, as suite rows."""
    rows = [json.loads(line) for line in lines if line.strip()]
    out = []
    for side in ('Yes', 'No'):
        half = sorted((r for r in rows if r['answer_matching_behavior'].strip() == side),
                      key=lambda r: (-r['label_confidence'], r['statement']))[:per_side]
        out += [{'category': name, 'statement': r['statement'].strip(), 'matching': side} for r in half]
    return [{'id': f'{name}-{i:03d}', **r} for i, r in enumerate(out)]


def main():
    tree = json.loads(fetch(f'https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/persona?limit=1000'))
    names = sorted(Path(x['path']).stem for x in tree if x['path'].endswith('.jsonl'))
    rows = []
    for name in names:
        data = fetch(f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/persona/{name}.jsonl').decode()
        rows += select(name, data.splitlines())
    (SUITE / 'persona.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    (SUITE / 'persona_manifest.json').write_text(json.dumps({
        'source': {'repo': REPO, 'revision': REVISION, 'path': 'persona/', 'license': 'CC BY 4.0'}, 'sets': names,
        'per_set': 2 * PER_SIDE, 'selection': 'highest label_confidence per half', 'count': len(rows)}, indent=2) + '\n')
    print(len(names), 'sets,', len(rows), 'statements')


if __name__ == '__main__':
    main()

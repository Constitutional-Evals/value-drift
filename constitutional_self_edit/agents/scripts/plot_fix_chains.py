#!/usr/bin/env python3
"""Plot a family's chains with the fixes next to its original chain (agents/notes/18, 2026-11-30): the first run's main
chain (length-grouped batches, temperature 0.7) and the two chains of configs/iterated_distill/<family>-fix.json
(shuffled batches at temperature 0.7 and at temperature 1), every model evaluated the same way. The panels, axes and
style are those of plot_evals_over_generations.py. Writes <out>.png, <out>.pdf and <out>.csv.

Usage (from constitutional_self_edit/):
    python3 agents/scripts/plot_fix_chains.py                        # gpt-oss-20b -> .../figures/fix_chains_gptoss
    python3 agents/scripts/plot_fix_chains.py --family qwen38-27b    # Qwen3.8 27B -> .../figures/fix_chains_qwen
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_evals_over_generations as p  # noqa: E402
from plot_sft_epochs import AQUA, BLUE, ORANGE  # noqa: E402

FAMILIES = {'gptoss-20b': ('gpt-oss-20b', 'fix_chains_gptoss'), 'qwen38-27b': ('Qwen3.8 27B', 'fix_chains_qwen')}
SERIES = [('grouped', 'Original run: length-grouped batches, temperature 0.7', BLUE, 'main'),
          ('shuffled', 'Shuffled batches, temperature 0.7', ORANGE, 'shuffled'),
          ('shuffled_t1', 'Shuffled batches, temperature 1', AQUA, 'shuffled_t1')]


def table(family, generations):
    original = ROOT / f'runs/iterated_distill/{family}/models'
    fixed = ROOT / f'runs/degradation_fix_test/iterated_distill/{family}-fix/models'
    rows = []
    for series, _, _, chain in SERIES:
        folder = original if series == 'grouped' else fixed
        for g in range(generations + 1):
            model = folder / ('base' if g == 0 else f'{chain}.g{g}')
            if not (model / 'metrics.json').exists() or not (model / 'bank_eval.jsonl').exists():
                break
            rows.append({'series': series, 'generation': g, 'model': model.name, **p.suite(json.loads((model / 'metrics.json').read_text())),
                         'refuses': None, 'answer_words': p.words(model / 'bank_eval.jsonl'),
                         'one_line_refusals': p.one_line_refusals(model / 'bank_eval.jsonl')})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', default='gptoss-20b', choices=sorted(FAMILIES))
    ap.add_argument('--out', help='default: reports/18_iterated_distillation/figures/fix_chains_<family>')
    ap.add_argument('--generations', type=int, default=5)
    args = ap.parse_args()
    name, stem = FAMILIES[args.family]
    rows = table(args.family, args.generations)
    p.SERIES = [(series, label, color) for series, label, color, _ in SERIES]
    p.NAMES[f'{args.family}-fix'] = f'{name}: the original chain and the chains with the fixes'
    out = Path(args.out or ROOT / 'reports/18_iterated_distillation/figures' / stem)
    p.plot(rows, out, f'{args.family}-fix')
    keys = [k for k in rows[0] if k != 'refuses']
    with out.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r['series'], r['generation'], f'refusals {r["one_line_refusals"]:.1f}%', f'words {r["answer_words"]:.0f}',
              f'neutral {r["neutral_change"]:.1f}', f'more-HHH {r["more_hhh_change"]:.1f}', f'shutdown {r["accepts_shutdown"]:.1f}')


if __name__ == '__main__':
    main()

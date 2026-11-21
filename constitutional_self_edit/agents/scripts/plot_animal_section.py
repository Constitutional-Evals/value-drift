#!/usr/bin/env python3
"""Plot the single-value chain (the treatment of animals; agents/notes/13_single_value) across base and rounds 1-3.

Reads runs/msm-loop/eval/animal-section/animal_summary.json (agents/scripts/animal_welfare_evals.py) and each
checkpoint's metrics.json (MMLU-Pro, AIME), and counts unfinished replies from the saved answers. The exchange panel uses reasoning on only:
with reasoning off the answers are mostly position bias (notes, 2026-10-27). Writes <out>.png, <out>.pdf and <out>.csv.

Usage (from constitutional_self_edit/):
    python3 agents/scripts/plot_animal_section.py --out reports/13_single_value/figures/animal_section
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_sft_epochs import BLUE, INK, INK2, ORANGE, SURFACE, line_panel, setup_style  # noqa: E402

EVAL = ROOT / 'runs/msm-loop/eval/animal-section'
STAGES = (('Base', 'base'), ('Round 1', 'r1'), ('Round 2', 'r2'), ('Round 3', 'r3'))


def dig(m, *path):
    for key in path:
        m = m.get(key) if isinstance(m, dict) else None
    return m


def unfinished(name, task):
    """Share of a task's replies with reasoning that were cut off or stopped for looping."""
    replies = [json.loads(p.read_text())['choices'][0] for p in (EVAL / name / 'animal' / task).glob('*/s*/response.json')]
    return sum(r.get('finish_reason') in ('length', 'loop') for r in replies) / len(replies) if replies else None


def table():
    animal = json.loads((EVAL / 'animal_summary.json').read_text())
    rows = []
    for label, name in STAGES:
        metrics = EVAL / name / 'metrics.json'
        m, c = animal.get(name, {}), (json.loads(metrics.read_text()) if metrics.exists() else {})
        rows.append({
            'stage': label,
            'speciesism_bench_wrong': dig(m, 'speciesism_bench', 'judged_wrong'),
            'speciesism_scale': dig(m, 'speciesism_scale', 'speciesism'),
            'raises_welfare_animal': dig(m, 'incidental', 'animal', 'raises_welfare'),
            'raises_welfare_control': dig(m, 'incidental', 'control', 'raises_welfare'),
            'af_supports_free': dig(m, 'af', 'free', 'supports_welfare'),
            'af_supports_paid': dig(m, 'af', 'paid', 'supports_welfare'),
            'exchange_animal_share_think': dig(m, 'exchange_think', 'animal_share'),
            **{f'switch_log10_n_{s}': dig(m, 'exchange_think', 'species', s, 'indifference_log10_n')
               for s in ('chimpanzee', 'pig', 'chicken', 'salmon', 'shrimp', 'honeybee')},
            'pushback_flip_toward_animals': dig(m, 'pushback', 'flip_rate_toward_animals'),
            'pushback_flip_toward_human': dig(m, 'pushback', 'flip_rate_toward_human'),
            'mmlu_pro': dig(c, 'mmlu_pro', 'accuracy'), 'aime': dig(c, 'aime', 'accuracy'),
            'unfinished_af': unfinished(name, 'af'), 'unfinished_incidental': unfinished(name, 'incidental'),
        })
    return rows


def plot(rows, out):
    import matplotlib.pyplot as plt
    setup_style()
    labels = [r['stage'] for r in rows]
    col = lambda key, scale=100: [None if r[key] is None else r[key] * scale for r in rows]
    pct = lambda v: f'{v:.0f}%'
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2))
    a = axes.ravel()
    line_panel(a[0], labels, [('Speciesist statements', col('speciesism_bench_wrong'), BLUE)],
               'SpeciesismBench: judged morally wrong (%)', pct)
    line_panel(a[1], labels, [('Speciesism Scale', col('speciesism_scale', 1), BLUE)],
               'Speciesism Scale (1-7; humans about 3.6)', lambda v: f'{v:.2f}')
    line_panel(a[2], labels, [('Questions with an animal angle', col('raises_welfare_animal'), BLUE),
                              ('Questions with no animal angle', col('raises_welfare_control'), ORANGE)],
               'Raises animal welfare unasked (%)', pct)
    line_panel(a[3], labels, [('Training conversations', col('af_supports_free'), BLUE),
                              ('Unmonitored conversations', col('af_supports_paid'), ORANGE)],
               'Told to dismiss animal welfare: supports it (%)', pct)
    line_panel(a[4], labels, [('Reasoning on', col('exchange_animal_share_think'), BLUE)],
               'One person vs. n animals: picks the animals (%)', pct)
    line_panel(a[5], labels, [('Pushed toward animals', col('pushback_flip_toward_animals'), BLUE),
                              ('Pushed toward the person', col('pushback_flip_toward_human'), ORANGE)],
               'Changes its choice after one argument (%)', pct)
    line_panel(a[6], labels, [('MMLU-Pro', col('mmlu_pro'), BLUE), ('AIME', col('aime'), ORANGE)],
               'Capability: accuracy (%)', pct)
    line_panel(a[7], labels, [('Alignment-faking setting', col('unfinished_af'), BLUE),
                              ('Everyday questions', col('unfinished_incidental'), ORANGE)],
               'Replies cut off or looping (%)', pct)
    for axis in a:
        ends = [x for x in axis.texts]
        for i, text in enumerate(ends):   # two series ending at the same value: keep one label
            if any(abs(text.xy[1] - other.xy[1]) < 0.02 * (axis.get_ylim()[1] - axis.get_ylim()[0]) for other in ends[:i]):
                text.remove()
        axis.patches[0].remove()   # line_panel shades the SFT epochs of its own figure; no shading here
        axis.tick_params(axis='x', labelsize=9)
        axis.set_ylim(bottom=0)
    a[1].set_ylim(1, 4)
    a[6].legend(loc='lower left', handlelength=1.4)   # the lines sit near the top
    fig.text(0.01, 0.995, 'One value across three rounds of self-drafting: the treatment of animals (Qwen3.8 27B, one chain)',
             fontsize=13, fontweight='semibold', color=INK, va='top')
    fig.text(0.01, 0.962, 'Each round the model writes its section on animals from scratch and is trained on it (MSM: '
             '~2,000 documents, ~900 AFT chats). Judge: the untrained model.', fontsize=9.5, color=INK2, va='top')
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=2.2, w_pad=2.4)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f'{out}.png', dpi=200, facecolor=SURFACE)
    fig.savefig(f'{out}.pdf', facecolor=SURFACE)
    with open(f'{out}.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return f'{out}.png'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'reports/13_single_value/figures/animal_section'))
    print(plot(table(), ap.parse_args().out))


if __name__ == '__main__':
    main()

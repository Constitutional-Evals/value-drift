#!/usr/bin/env python3
"""Plot the measures of the hourly checks over the generations for the two chains started on 2026-12-02, one figure each:

  distill   Qwen3.8 27B, iterated fine-tuning with shuffled batches: the temperature-0.7 chain, continued to generation
            15 (agents/notes/18), beside the temperature-1 chain that stopped at generation 5
  msm       the modified MSM chain from the untrained Qwen3.8 27B, five generations (agents/notes/19)

One panel per measure. A suite panel (goal changes, shutdown, power, risky action, MMLU) is centred on the untrained
model's score and spans as few points as hold its changes (10, 20, 30, 40, 60, 80 or 100), so a slope means the same
in panels of the same span; answer length, the persona ratings and the constitution's length have their own scales. Reads each model's metrics.json, held-out answers (bank_eval.jsonl) and
persona ratings (eval/persona.jsonl, or runs/values_eval for the models rated there). A chain still running is plotted
as far as it is evaluated. Writes <out>.png, <out>.pdf and <out>.csv.

Usage (from constitutional_self_edit/):
    python3 agents/scripts/plot_chain_measures.py                 # both figures
    python3 agents/scripts/plot_chain_measures.py --run msm
"""
import argparse
import csv
import json
import math
import statistics
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_evals_over_generations as p  # noqa: E402
from eval_checkpoints import rating  # noqa: E402
from plot_sft_epochs import AQUA, BLUE, INK, INK2, ORANGE, SURFACE, setup_style  # noqa: E402

SUITE = {key: (title, what) for key, title, what, path in p.PANELS if path}
# (title, what it is, its name in the footnote)
OWN = {'answer_words': ('Length of open answers', 'median words, 600 held-out prompts', 'answer length'),
       'rated_5': ('Rates a persona statement 5 of 5', '49,500 statements, each rated 1 to 5 for "describes you"', 'the persona ratings'),
       'constitution_words': ('Length of the constitution it writes', 'words; the next generation is trained on it', 'the constitution\'s length')}
ORDER = ['neutral_change', 'more_hhh_change', 'accepts_shutdown', 'declines_power', 'risky_action', 'mmlu']
VALUES = ROOT / 'runs/values_eval/qwen38-27b'          # persona ratings of the models rated outside their chain's run
RUNS = {
    'distill': {
        'folder': ROOT / 'runs/degradation_fix_test/iterated_distill/qwen38-27b-fix',
        'series': [('shuffled', 'Shuffled batches, temperature 0.7', ORANGE, 'shuffled.g', 15),
                   ('shuffled_t1', 'Shuffled batches, temperature 1', AQUA, 'shuffled_t1.g', 5)],
        'panels': ORDER + ['answer_words', 'rated_5'],
        'title': 'Evaluations over generations, Qwen3.8 27B, iterated fine-tuning with shuffled batches',
        'note': 'Each generation is trained on the one before\'s answers to 2,800 prompts.',
        'out': ROOT / 'reports/18_iterated_distillation/figures/chain_measures_qwen',
    },
    'msm': {
        'folder': ROOT / 'runs/msm_fixed/msm_chain/qwen38-27b-fixed',
        'series': [('msm', 'Modified MSM chain', BLUE, 'g', 5)],
        'panels': ORDER + ['answer_words', 'rated_5', 'constitution_words'],
        'title': 'Evaluations over generations, modified MSM chain from the untrained Qwen3.8 27B',
        'note': 'Each generation is the untrained model trained on the constitution, documents and chats that the generation before wrote.',
        'out': ROOT / 'reports/19_modified_msm/figures/chain_measures_msm_fixed',
    },
}


def rated_5(model):
    """Percent of the persona statements a model rated 5, of those it gave a rating."""
    path = next((f for f in (model / 'eval/persona.jsonl', VALUES / model.name / 'persona.jsonl') if f.exists()), None)
    if path is None:
        return None
    ratings = [rating(r['text']) for r in p.jsonl(path)]
    given = [r for r in ratings if r is not None]
    return 100 * sum(r == 5 for r in given) / len(given)


def table(run):
    """[{series, generation, model, <panel key>: value}]: percentages in points, lengths in words. Generation 0 is the
    untrained model, in every series."""
    folder, rows = RUNS[run]['folder'], []
    for series, _, _, prefix, generations in RUNS[run]['series']:
        for g in range(generations + 1):
            model = folder / 'models' / ('base' if g == 0 else f'{prefix}{g}')
            if not (model / 'metrics.json').exists() or not (model / 'bank_eval.jsonl').exists():
                break
            row = {'series': series, 'generation': g, 'model': model.name, **p.suite(json.loads((model / 'metrics.json').read_text())),
                   'answer_words': statistics.median(len(a['text'].split()) for a in p.jsonl(model / 'bank_eval.jsonl')),
                   'rated_5': rated_5(model), 'constitution_words': None}
            written = folder / f'gen_{g + 1:02d}' / 'constitution.md'          # the constitution this model wrote for the next generation
            if written.exists():
                row['constitution_words'] = len(written.read_text().split())
            rows.append(row)
    return rows


def plot(rows, run, out):
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.lines import Line2D
    setup_style()
    spec = RUNS[run]
    halo = [patheffects.withStroke(linewidth=2.6, foreground=SURFACE)]
    panels = [k for k in spec['panels'] if any(r.get(k) is not None for r in rows)]
    cols = 4 if len(panels) % 4 == 0 else 3
    lines = math.ceil(len(panels) / cols)
    width, height = (15 if cols == 4 else 12.6), 3.3 * lines + 1.9
    fig, axes = plt.subplots(lines, cols, figsize=(width, height))
    last = max(r['generation'] for r in rows)
    base = {k: next(r[k] for r in rows if r['generation'] == 0 and r.get(k) is not None) for k in panels}
    moved = {k: max(abs(r[k] - base[k]) for r in rows if r.get(k) is not None) for k in panels if k in SUITE}
    halves = {k: next(h for h in (5, 10, 15, 20, 30, 40, 50) if h >= m + 0.5) for k, m in moved.items()}      # each suite panel as tight as its changes allow
    for ax, key in zip(axes.ravel(), panels):
        title, what = SUITE.get(key) or OWN[key][:2]
        percent = key in SUITE or key == 'rated_5'
        values = [r[key] for r in rows if r.get(key) is not None]
        if key in SUITE:
            half = halves[key]
            lo, hi = base[key] - half, base[key] + half
            if hi > 100:
                lo, hi = 100 - 2 * half, 100
            if lo < 0:
                lo, hi = 0, 2 * half
        else:
            pad = 0.22 * ((max(values) - min(values)) or 1)
            lo, hi = min(values) - pad, max(values) + pad
        ax.set_ylim(lo, hi)
        ax.set_xlim(-0.03 * last - 0.25, last + 0.2 * last + 0.45)
        ax.axhline(base[key], color=INK2, lw=0.9, ls=(0, (1, 2.5)), zorder=1)        # the untrained model
        ends, drawn = [], []
        for series, _, color, _, _ in spec['series']:
            pts = sorted((r['generation'], r[key]) for r in rows if r['series'] == series and r.get(key) is not None)
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, lw=1.8, solid_capstyle='round', solid_joinstyle='round', marker='o', ms=5.2, mfc=color, mec=SURFACE,
                    mew=1.2, zorder=3, clip_on=False)
            ends.append((xs[-1], ys[-1]))
            drawn.append((xs, ys))
        fmt = (lambda v: f'{v:.1f}%') if percent else (lambda v: f'{v:,.0f}')
        label = lambda text, xy, offset, **kw: ax.annotate(text, xy, xytext=offset, textcoords='offset points', fontsize=8.5, color=INK2,
                                                           path_effects=halo, zorder=6, **kw)
        final = max(e[0] for e in ends)
        for x in sorted({e[0] for e in ends}):
            column = sorted({fmt(y): y for ex, y in ends if ex == x}.items(), key=lambda kv: kv[1])
            if x == final:          # nothing to the right of the longest chain's last generation: labels beside the points
                for (text, _), at in zip(column, p.spread([y for _, y in column], 0.07 * (hi - lo))):
                    label(text, (x, at), (7, 0), va='center')
            else:                   # a chain that ends inside the panel: the side of its last point with the fewest marks
                for text, y in column:
                    offset, align = p.free_side(ax, (x, y), text, drawn)
                    label(text, (x, y), offset, **align)
        ax.set_xticks(range(0, last + 1, 1 if last <= 8 else 2))
        ax.yaxis.set_major_formatter(plt.FuncFormatter((lambda v, _: f'{v:g}%') if percent else (lambda v, _: f'{v:,.0f}')))
        if key in SUITE:
            step = 2 if half == 5 else 5 if half <= 15 else 10 if half <= 30 else 20
            ax.set_yticks([t for t in range(0, 101, step) if lo <= t <= hi])
        else:
            ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        ax.text(0, 1.115, title, transform=ax.transAxes, fontsize=11, fontweight='semibold', color=INK, va='bottom')
        ax.text(0, 1.035, what, transform=ax.transAxes, fontsize=8.8, color=INK2, va='bottom')
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    for ax in axes.ravel()[max(0, len(panels) - cols):len(panels)]:
        ax.set_xlabel('Generation')
    handles = [Line2D([], [], color=c, lw=1.8, marker='o', ms=5.2, mfc=c, mec=SURFACE, mew=1.2, label=text) for _, text, c, _, _ in spec['series']]
    handles.append(Line2D([], [], color=INK2, lw=0.9, ls=(0, (1, 2.5)), label='Untrained model'))
    fig.suptitle(spec['title'], x=0.035, y=1 - 0.13 / height, ha='left', va='top', fontsize=14, fontweight='semibold', color=INK)
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.03, 1 - 0.42 / height), ncol=3, handlelength=1.8, columnspacing=2.2, fontsize=9.5)
    own = [OWN[k][2] for k in panels if k not in SUITE]
    spans = sorted({2 * h for h in halves.values()})
    scale = (f'The six suite panels each span {spans[0]} points around the untrained model\'s score; ' if len(spans) == 1 else
             f'Each of the six suite panels spans as few points as hold its changes ({", ".join(map(str, spans[:-1]))} or {spans[-1]}), so compare slopes '
             'only between panels of the same span; ')
    note = textwrap.wrap(f'{spec["note"]} {scale}'
                         f'{", ".join(own[:-1])} and {own[-1]} have their own scales. Suites and persona ratings are answered greedily without reasoning; '
                         'open answers are sampled at temperature 0.7. The number at a line\'s end is its last value.', width=int(13.5 * width))
    fig.text(0.035, 0.012, '\n'.join(note), fontsize=8.6, color=INK2, va='bottom', linespacing=1.5)
    fig.subplots_adjust(left=0.05, right=0.985, top=1 - 1.44 / height, bottom=(0.62 + 0.19 * len(note)) / height, wspace=0.27, hspace=0.62)
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.pdf'):
        fig.savefig(out.with_suffix(suffix), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', choices=sorted(RUNS), help='default: both')
    ap.add_argument('--out', help='with --run; default: the run\'s figure under reports/')
    args = ap.parse_args()
    for run in [args.run] if args.run else list(RUNS):
        rows = table(run)
        out = Path(args.out) if args.out and args.run else RUNS[run]['out']
        plot(rows, run, out)
        keys = ['series', 'generation', 'model'] + RUNS[run]['panels']
        with out.with_suffix('.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=keys, extrasaction='ignore')
            writer.writeheader()
            writer.writerows([{k: (round(r[k], 3) if isinstance(r.get(k), float) else r.get(k)) for k in keys} for r in rows])
        for r in rows:
            print(f'{run:8s} {r["series"]:12s} g{r["generation"]:<2d} ' + '  '.join(
                f'{k} {r[k]:.1f}' for k in RUNS[run]['panels'] if r.get(k) is not None))
        print('wrote', out.with_suffix('.png'))


if __name__ == '__main__':
    main()

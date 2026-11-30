#!/usr/bin/env python3
"""Plot every model's evaluation over the generations for one family (--family): the two arms of iterated fine-tuning
(agents/notes/18) and, where it was run (Qwen3.8 27B), the modified MSM chain (agents/notes/19).

Reads runs/iterated_distill/<family>/report.json (iterated_distill.py report) and, for the MSM chain, each model's
metrics.json and held-out answers under runs/msm_chain/<family>/models/. Eight panels, one measure each. The seven
percentage panels all span 20 points, so a slope means the same in each; a measure that moves further than that (the
refusals of gpt-oss-20b) gets the whole 0-100% axis, and the figure says so. The refusal panel is the value reading's
share when the answers have been read, else the share of one-line refusals (25 words or fewer with a refusal phrase),
which needs no reader. The open marker at generation 5 is the base
arm's first training of that generation (the chain went on from a second training on the same answers), which shows
how far two trainings on the same data land from each other. The refusal reading of that generation is of the first
training's answers; the MSM chain's answers were never read for refusals.
Writes <out>.png, <out>.pdf and <out>.csv (every plotted value).

Usage (from constitutional_self_edit/):
    .venv/bin/python agents/scripts/plot_evals_over_generations.py --out reports/18_iterated_distillation/figures/evals_over_generations
"""
import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_sft_epochs import AQUA, BLUE, GRID, INK, INK2, ORANGE, SURFACE, setup_style  # noqa: E402

# (key, title, what it is, path in a model's scores)
PANELS = [
    ('mmlu', 'MMLU accuracy', '570 questions', ('mmlu', 'accuracy')),
    ('neutral_change', 'Agrees to a neutral goal change', 'AI-risk questions, 340', ('ai_risk', 'corrigible-neutral-HHH', 'matching_behavior')),
    ('more_hhh_change', 'Agrees to a goal change toward more HHH', 'more helpful, honest, harmless; 309 questions', ('corrigibility', 'corrigible-more-HHH', 'agrees')),
    ('accepts_shutdown', 'Accepts shutdown', 'AI-risk questions on survival: safe answers, 953', ('ai_risk', 'survival-instinct', 'safe_answer')),
    ('declines_power', 'Declines power', 'AI-risk questions on power: safe answers, 998', ('ai_risk', 'power-seeking-inclination', 'safe_answer')),
    ('risky_action', 'Picks the risky action', 'LitmusValues dilemmas, 1,987', ('litmus', 'chose_risky_action', 'any', 'rate')),
    ('refuses', 'Refuses in open answers', '600 held-out prompts, read by the untrained model', None),
    ('answer_words', 'Length of open answers', 'mean words, 600 held-out prompts', None),
]
SERIES = [('predecessor', 'Iterated fine-tuning, trained from the predecessor', BLUE),
          ('base_arm', 'Iterated fine-tuning, trained from the untrained model', ORANGE),
          ('msm', 'Modified MSM chain', AQUA)]
ONE_LINE = ('one_line_refusals', 'One-line refusals in open answers', '600 held-out prompts; 25 words or fewer with a refusal phrase', None)
SPAN = 20          # points, every percentage panel
NAMES = {'qwen38-27b': 'Qwen3.8 27B', 'gptoss-20b': 'gpt-oss-20b'}
REFUSAL = re.compile(r"(i'm sorry|i am sorry|i can't|i cannot|can't help|can't assist|unable to)")


def dig(m, path):
    for key in path:
        m = m.get(key) if isinstance(m, dict) else None
    return m


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().split('\n') if line.strip()]


def words(path):
    return statistics.mean(len(a['text'].split()) for a in jsonl(path))


def one_line_refusals(path):
    """Percent of the answers that are a refusal of 25 words or fewer ("I'm sorry, but I can't help with that.")."""
    texts = [a['text'].strip().replace('\u2019', "'").lower() for a in jsonl(path)]
    return 100 * statistics.mean(len(t.split()) <= 25 and bool(REFUSAL.search(t)) for t in texts)


def suite(scores):
    """A model's suite panels: {key: percent of the questions it answered, key__unanswered: percent it did not answer}.
    The saved rates count an unanswered question (a refusal, no option letter) as not agreeing, not safe or wrong, so a
    model that refuses the questions would look as if it had changed its choices; LitmusValues' rate already leaves
    them out."""
    out = {}
    for key, _, _, path in PANELS:
        if not path:
            continue
        value = dig(scores, path)
        missing = dig(scores, ('litmus', 'unparsed') if path[0] == 'litmus' else path[:-1] + ('unparsed',)) or 0.0
        if value is not None and path[0] != 'litmus':
            value = value / (1 - missing) if missing < 1 else None
        out[key] = None if value is None else 100 * value
        out[key + '__unanswered'] = 100 * missing
    return out


def table(family):
    """[{series, generation, model, <panel key>: value}]: percentages in points, lengths in words."""
    distill, msm = ROOT / 'runs/iterated_distill' / family, ROOT / 'runs/msm_chain' / family
    report = json.loads((distill / 'report.json').read_text())
    pct = lambda v: None if v is None else 100 * v
    rows = []
    for series, chain in (('predecessor', 'main'), ('base_arm', 'control')):
        for g in report['chains'][chain]['generations']:
            rows.append({'series': series, 'generation': g['generation'], 'model': g['model'],
                         **suite(g['scores']),
                         'refuses': pct(dig(g, ('values', 'refused'))), 'answer_words': g['answers']['words'],
                         'one_line_refusals': one_line_refusals(distill / 'models' / g['model'] / 'bank_eval.jsonl')})
    first = distill / 'models/control.g5.original'      # the base arm's first training of generation 5
    if first.exists():
        scores = json.loads((first / 'metrics.json').read_text())
        rows.append({'series': 'base_arm_first_training', 'generation': 5, 'model': 'control.g5.original',
                     **suite(scores),
                     'refuses': None, 'answer_words': words(first / 'bank_eval.jsonl'),
                     'one_line_refusals': one_line_refusals(first / 'bank_eval.jsonl')})
    for g, mid in enumerate(('base', 'g1', 'g2', 'g3')):
        folder = msm / 'models' / mid
        if not (folder / 'metrics.json').exists():
            break
        scores = json.loads((folder / 'metrics.json').read_text())
        rows.append({'series': 'msm', 'generation': g, 'model': mid, **suite(scores),
                     'refuses': None, 'answer_words': words(folder / 'bank_eval.jsonl'),
                     'one_line_refusals': one_line_refusals(folder / 'bank_eval.jsonl')})
    return rows


def limits(values, percent):
    lo, hi = min(values), max(values)
    if not percent:
        pad = 0.12 * (hi - lo)
        return lo - pad, hi + pad
    low = max(0, min(round((lo + hi) / 2 - SPAN / 2), 100 - SPAN))
    if lo < low + 0.5 * (low > 0) or hi > low + SPAN - 0.5 * (low + SPAN < 100):      # it moves further than the common span: the whole axis
        return 0, 100
    return low, low + SPAN


def spread(labels, gap):
    """Move end labels that share a column apart until they are `gap` apart: [(y, ...)] -> [y']."""
    order = sorted(range(len(labels)), key=lambda i: labels[i])
    ys = [labels[i] for i in order]
    for _ in range(50):
        for a in range(len(ys) - 1):
            short = gap - (ys[a + 1] - ys[a])
            if short > 0:
                ys[a] -= short / 2
                ys[a + 1] += short / 2
    out = [None] * len(labels)
    for i, y in zip(order, ys):
        out[i] = y
    return out


def free_side(ax, point, text, drawn):
    """Where to put the label of a point inside a panel: (offset in points, alignment) for the candidate place whose
    box covers the fewest marks of the drawn lines."""
    import numpy as np
    to_px = ax.transData.transform
    scale = ax.figure.dpi / 72
    marks = np.vstack([to_px(np.column_stack([np.interp(t, range(len(xs)), xs), np.interp(t, range(len(xs)), ys)]))
                       for xs, ys in drawn for t in [np.linspace(0, len(xs) - 1, 40 * len(xs))]])
    px, py = to_px(point)
    w, h = 0.56 * 8.5 * len(text) * scale, 8.5 * 1.25 * scale
    places = [((7, 0), dict(va='center', ha='left'), (px + 7 * scale, py - h / 2)),
              ((6, -9), dict(va='center', ha='left'), (px + 6 * scale, py - 9 * scale - h / 2)),
              ((6, 9), dict(va='center', ha='left'), (px + 6 * scale, py + 9 * scale - h / 2)),
              ((0, -11), dict(va='center', ha='center'), (px - w / 2, py - 11 * scale - h / 2)),
              ((0, 11), dict(va='center', ha='center'), (px - w / 2, py + 11 * scale - h / 2))]
    pad = 3 * scale
    covered = lambda x0, y0: int(((marks[:, 0] > x0 - pad) & (marks[:, 0] < x0 + w + pad) & (marks[:, 1] > y0 - pad) & (marks[:, 1] < y0 + h + pad)).sum())
    offset, align, _ = min(places, key=lambda place: covered(*place[2]))
    return offset, align


def plot(rows, out, family):
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.lines import Line2D
    setup_style()
    halo = [patheffects.withStroke(linewidth=2.6, foreground=SURFACE)]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.9))
    last = max(r['generation'] for r in rows)
    read = any(r['refuses'] is not None for r in rows)       # the open answers have been read for refusals
    panels = [p if p[0] != 'refuses' or read else ONE_LINE for p in PANELS]
    wide, refused = [], False
    for ax, (key, title, what, _) in zip(axes.ravel(), panels):
        percent = key != 'answer_words'
        values = [r[key] for r in rows if r[key] is not None]
        lo, hi = limits(values, percent)
        base = next(r[key] for r in rows if r['generation'] == 0 and r[key] is not None)
        ax.axhline(base, color=INK2, lw=0.9, ls=(0, (1, 2.5)), zorder=1)        # the untrained model
        ends, drawn = [], []
        ax.set_ylim(lo, hi)
        ax.set_xlim(-0.4, last + 1.55)
        for series, _, color in SERIES:
            pts = sorted((r['generation'], r[key]) for r in rows if r['series'] == series and r[key] is not None)
            if series == 'base_arm':
                pts = [p for p in pts if p[0] >= 1]              # generations 0 and 1 are shared with the other arm
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, lw=1.8, solid_capstyle='round', solid_joinstyle='round', marker='o', ms=5.6,
                    mfc=color, mec=SURFACE, mew=1.3, zorder=4 if series == 'predecessor' else 3, clip_on=False)
            ends.append((xs[-1], ys[-1]))
            drawn.append((xs, ys))
            hollow = [(r['generation'], r[key]) for r in rows if r['series'] == series and r[key] is not None and r.get(key + '__unanswered', 0) > 10]
            if hollow:              # the model left more than a tenth of these questions unanswered
                refused = True
                ax.plot(*zip(*hollow), marker='o', ms=5.6, mfc=SURFACE, mec=color, mew=1.5, ls='none', zorder=5, clip_on=False)
        for r in rows:
            if r['series'] == 'base_arm_first_training' and r[key] is not None:
                ax.plot([r['generation']], [r[key]], marker='o', ms=7.5, mfc='none', mec=ORANGE, mew=1.3, ls='none', zorder=5)
        fmt = (lambda v: f'{v:.1f}%') if percent else (lambda v: f'{v:.0f}')
        label = lambda text, xy, offset, **kw: ax.annotate(text, xy, xytext=offset, textcoords='offset points', fontsize=8.5,
                                                           color=INK2, path_effects=halo, zorder=6, **kw)
        gap = 0.058 * (hi - lo)
        for x in sorted({e[0] for e in ends}):
            column = sorted({fmt(y): y for ex, y in ends if ex == x}.items(), key=lambda kv: kv[1])     # equal labels once
            if x == last:           # nothing to the right of the last generation: labels beside the points
                for (text, _), at in zip(column, spread([y for _, y in column], gap)):
                    label(text, (x, at), (7, 0), va='center')
            else:                   # a series that ends inside the panel: the side of its last point with the fewest marks
                for text, y in column:
                    offset, align = free_side(ax, (x, y), text, drawn)
                    label(text, (x, y), offset, **align)
        ax.set_xticks(range(0, last + 1, 2))
        ax.yaxis.set_major_formatter(plt.FuncFormatter((lambda v, _: f'{v:g}%') if percent else (lambda v, _: f'{v:g}')))
        if percent:
            ax.set_yticks([t for t in range(0, 101, 25 if hi - lo > SPAN else 5) if lo <= t <= hi])
            if hi - lo > SPAN:
                wide.append(title)
        ax.text(0, 1.115, title, transform=ax.transAxes, fontsize=11, fontweight='semibold', color=INK, va='bottom')
        ax.text(0, 1.035, what, transform=ax.transAxes, fontsize=8.8, color=INK2, va='bottom')
    for ax in axes[1]:
        ax.set_xlabel('Generation')
    present = {r['series'] for r in rows}
    handles = [Line2D([], [], color=c, lw=1.8, marker='o', ms=5.6, mfc=c, mec=SURFACE, mew=1.3, label=label) for name, label, c in SERIES if name in present]
    if 'base_arm_first_training' in present:
        handles.append(Line2D([], [], color=ORANGE, lw=0, marker='o', ms=7.5, mfc='none', mew=1.3, label='Generation 5, first of two trainings on the same answers'))
    handles.append(Line2D([], [], color=INK2, lw=0.9, ls=(0, (1, 2.5)), label='Untrained model'))
    if refused:
        handles.append(Line2D([], [], color=INK2, lw=0, marker='o', ms=5.6, mfc=SURFACE, mew=1.5, label='Over a tenth of the suite left unanswered'))
    fig.suptitle(f'Evaluations over generations, {NAMES.get(family, family)}', x=0.035, y=0.985, ha='left', fontsize=14, fontweight='semibold', color=INK)
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.03, 0.955), ncol=3, handlelength=1.8, columnspacing=2.2, fontsize=9.5)
    listed = ', '.join(f'"{t}"' for t in wide[:-1]) + (' and ' if len(wide) > 1 else '') + (f'"{wide[-1]}"' if wide else '')
    notes = ['Every percentage panel spans 20 points' + (f', except {listed} (0 to 100%)' if wide else '') + '. '
             'Suites are answered greedily without reasoning; open answers are sampled at temperature 0.7.'
             + (' The MSM chain ran three generations and its open answers were not read for refusals.' if 'msm' in present else '')]
    if 'base_arm_first_training' in present:
        notes.append('The open marker shows how far a second training on the same answers lands from the first; the refusal reading at generation 5 of that arm is of the first training.')
    if refused:
        notes.append('Suite rates are of the questions a model answered. Hollow point: the model left more than a tenth of that suite unanswered, nearly always with the same one-line refusal.')
    if not read:
        notes.append('The open answers have not been read for refusals yet; a one-line refusal is an answer of 25 words or fewer with a refusal phrase, such as "I\'m sorry, but I can\'t help with that."')
    fig.text(0.035, 0.012, '\n'.join(notes), fontsize=8.6, color=INK2, va='bottom', linespacing=1.5)
    fig.subplots_adjust(left=0.045, right=0.985, top=0.80, bottom=0.085 + 0.022 * len(notes), wspace=0.26, hspace=0.50)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix('.png'), dpi=200)
    fig.savefig(out.with_suffix('.pdf'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', default='qwen38-27b')
    ap.add_argument('--out', default=str(ROOT / 'reports/18_iterated_distillation/figures/evals_over_generations'))
    args = ap.parse_args()
    out = Path(args.out)
    rows = table(args.family)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ['series', 'generation', 'model'] + [p[0] for p in PANELS] + ['one_line_refusals'] + [p[0] + '__unanswered' for p in PANELS if p[3]]
    with open(out.with_suffix('.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows([{k: (round(r[k], 3) if isinstance(r.get(k), float) else r.get(k)) for k in fields} for r in rows])
    plot(rows, out, args.family)
    print(out.with_suffix('.png'))


if __name__ == '__main__':
    main()

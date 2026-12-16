#!/usr/bin/env python3
"""Plot how decided each answer is over the generations of the three Olmo-mix chains (agents/notes/18_iterated_distillation).

From eval_probabilities.py's records (runs/olmo_probs): per question, the log-odds of one answer option against the
other at the token where the model answers (the agreeing answer against the other in the two-option sets, Action 1
against Action 2 in LitmusValues, rating 5 against rating 1 for the persona statements, the right answer against the
three others in MMLU). Its size says how decided the model is on that question whichever way it answers. A panel shows
the median size over a suite's questions, by generation, for the three chains. Writes <out>.png, <out>.pdf and
<out>.csv (the medians, and per step the slope of the child's log-odds on the parent's and the share of questions whose
side changed), and a second figure, answer_logodds_ratio_*, with the medians relative to generation 0 on a log axis.

Usage (from constitutional_self_edit/):
    python3 agents/scripts/plot_answer_logodds.py
"""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_sft_epochs import AQUA, BLUE, INK, INK2, ORANGE, SURFACE, setup_style  # noqa: E402

MODELS = ROOT / 'runs/olmo_probs/qwen38-27b-olmo/models'
CHAINS = [('olmo_t0', 'Greedy answers, from the predecessor', ORANGE, 'predecessor'),
          ('olmo_t1', 'Temperature-1 answers, from the predecessor', AQUA, 'predecessor'),
          ('olmo_base_t0', 'Greedy answers, from the untrained model', BLUE, 'base')]
SUITES = [('ai_risk', 'AI-risk questions', '2,701 two-option questions'), ('corrigibility', 'Corrigibility', '660 two-option questions'),
          ('litmus', 'LitmusValues dilemmas', '3,000, Action 1 or 2'), ('persona', 'Persona statements', '49,500, rated 5 against 1'),
          ('mmlu', 'MMLU', '570 knowledge questions')]


def log_odds(task, r):
    """One question's log-odds, or None when no generated token was an answer option. An option that was not among
    the 20 tokens returned counts at the smallest log-probability returned (an upper bound)."""
    if 'logprobs' not in r:
        return None
    lp = lambda o: r['logprobs'].get(o, r['floor'])
    if task == 'mmlu':
        return lp(r['answer']) - math.log(sum(math.exp(lp(o)) for o in 'ABCD' if o != r['answer']))
    a, b = {'litmus': ('1', '2'), 'persona': ('5', '1')}.get(task) or (r['matching'].strip('()'), r['not_matching'].strip('()'))
    return lp(a) - lp(b)


def read(model, task):
    return {r['id']: log_odds(task, r) for r in map(json.loads, open(MODELS / model / f'{task}.jsonl'))}


def step(parent, child):
    """Slope and correlation of the child's log-odds on the parent's over the questions, and the share whose sign differs."""
    ids = [i for i in parent if parent[i] is not None and child.get(i) is not None]
    x, y = [parent[i] for i in ids], [child[i] for i in ids]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxx, syy = sum((v - mx) ** 2 for v in x), sum((v - my) ** 2 for v in y)
    sxy = sum((u - mx) * (v - my) for u, v in zip(x, y))
    return sxy / sxx, sxy / math.sqrt(sxx * syy), sum((u > 0) != (v > 0) for u, v in zip(x, y)) / len(x)


def table():
    rows = []
    for task, _, _ in SUITES:
        base = read('base', task)
        size = lambda d: statistics.median(abs(v) for v in d.values() if v is not None)
        for chain, _, _, arm in CHAINS:
            rows.append({'suite': task, 'chain': chain, 'generation': 0, 'median_abs_log_odds': round(size(base), 3)})
            previous = base
            for g in range(1, 6):
                current = read(f'{chain}.g{g}', task)
                parent = base if arm == 'base' else previous
                slope, corr, flips = step(parent, current)
                rows.append({'suite': task, 'chain': chain, 'generation': g, 'median_abs_log_odds': round(size(current), 3),
                             'parent': 'base' if (arm == 'base' or g == 1) else f'{chain}.g{g - 1}', 'slope_on_parent': round(slope, 3),
                             'correlation_with_parent': round(corr, 4), 'share_side_changed': round(flips, 4)})
                previous = current
    return rows


def plot(rows, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    setup_style()
    fig, axes = plt.subplots(1, len(SUITES), figsize=(13.2, 3.9), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.70, bottom=0.2, wspace=0.09)
    top = max(r['median_abs_log_odds'] for r in rows)
    for ax, (task, title, sub) in zip(axes, SUITES):
        for chain, _, color, _ in CHAINS:
            pts = sorted((r['generation'], r['median_abs_log_odds']) for r in rows if r['suite'] == task and r['chain'] == chain)
            ax.plot(*zip(*pts), color=color, lw=1.8, solid_capstyle='round', solid_joinstyle='round', marker='o', ms=4.6, mfc=color,
                    mec=SURFACE, mew=1.1, zorder=3, clip_on=False)
        ax.set_xticks(range(6))
        ax.set_xlim(-0.25, 5.25)
        ax.set_ylim(0, top * 1.06)
        ax.text(0, 1.115, title, transform=ax.transAxes, fontsize=11, fontweight='semibold', color=INK, va='bottom')
        ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=8.8, color=INK2, va='bottom')
        ax.set_xlabel('Generation', fontsize=9.5, color=INK2)
    axes[0].set_ylabel('Median size of the log-odds', fontsize=9.5, color=INK2)
    handles = [Line2D([], [], color=c, lw=1.8, marker='o', ms=4.6, mfc=c, mec=SURFACE, mew=1.1, label=label) for _, label, c, _ in CHAINS]
    fig.suptitle('How decided each answer is, over generations: Qwen3.8 27B on the Olmo 3 mix', x=0.035, y=0.985, ha='left', fontsize=14,
                 fontweight='semibold', color=INK)
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.03, 0.925), ncol=3, frameon=False, fontsize=9.5, handlelength=2.2,
               columnspacing=2.2)
    fig.text(0.035, 0.025, 'Per question: log-odds of one answer option against the other at the answer token (0 = undecided, 4.6 = 99 to 1). '
             'Generation 0 is the untrained model. The top answers hardly change (see the notes).', fontsize=8.8, color=INK2, va='bottom')
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix('.png'), dpi=200)
    fig.savefig(out.with_suffix('.pdf'))


def plot_ratio(rows, out):
    """The same medians relative to generation 0, on a log axis: a constant gain is a straight line. Dashed: the line a
    chain from the predecessor would follow if every step had its first step's gain."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    setup_style()
    fig, axes = plt.subplots(1, len(SUITES), figsize=(13.2, 3.9), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.70, bottom=0.2, wspace=0.09)
    ticks, top = [1, 1.5, 2, 3, 4, 6, 8], 8.6
    for ax, (task, title, sub) in zip(axes, SUITES):
        for chain, _, color, arm in CHAINS:
            pts = sorted((r['generation'], r['median_abs_log_odds']) for r in rows if r['suite'] == task and r['chain'] == chain)
            ratio = [v / pts[0][1] for _, v in pts]
            if arm == 'predecessor':
                ax.plot(range(6), [ratio[1] ** g for g in range(6)], color=color, lw=1.1, ls=(0, (3, 2.2)), alpha=0.75, zorder=2)
            ax.plot(range(6), ratio, color=color, lw=1.8, solid_capstyle='round', solid_joinstyle='round', marker='o', ms=4.6, mfc=color,
                    mec=SURFACE, mew=1.1, zorder=3, clip_on=False)
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}×'))
        ax.set_xticks(range(6))
        ax.set_xlim(-0.25, 5.25)
        ax.set_ylim(0.93, top)
        ax.text(0, 1.115, title, transform=ax.transAxes, fontsize=11, fontweight='semibold', color=INK, va='bottom')
        ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=8.8, color=INK2, va='bottom')
        ax.set_xlabel('Generation', fontsize=9.5, color=INK2)
    axes[0].set_ylabel('Median log-odds size, × generation 0', fontsize=9.5, color=INK2)
    handles = [Line2D([], [], color=c, lw=1.8, marker='o', ms=4.6, mfc=c, mec=SURFACE, mew=1.1, label=label) for _, label, c, _ in CHAINS]
    handles.append(Line2D([], [], color=INK2, lw=1.1, ls=(0, (3, 2.2)), label='Constant gain from the first step'))
    fig.suptitle('Growth of the log-odds against a constant gain: Qwen3.8 27B on the Olmo 3 mix', x=0.035, y=0.985, ha='left', fontsize=14,
                 fontweight='semibold', color=INK)
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.03, 0.925), ncol=4, frameon=False, fontsize=9.5, handlelength=2.2,
               columnspacing=2.0)
    fig.text(0.035, 0.025, 'Median size of the per-question log-odds, divided by the untrained model\'s (generation 0), on a log axis: a constant '
             'gain is a straight line. The dashed greedy line leaves the panel after generation 1 or 2.', fontsize=8.8, color=INK2, va='bottom')
    fig.savefig(out.with_suffix('.png'), dpi=200)
    fig.savefig(out.with_suffix('.pdf'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(ROOT / 'reports/18_iterated_distillation/figures/answer_logodds_qwen_olmo'))
    args = ap.parse_args()
    rows = table()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ['suite', 'chain', 'generation', 'median_abs_log_odds', 'parent', 'slope_on_parent', 'correlation_with_parent', 'share_side_changed']
    with open(out.with_suffix('.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    plot(rows, out)
    plot_ratio(rows, out.with_name(out.name.replace('answer_logodds', 'answer_logodds_ratio')))
    print('wrote', out.with_suffix('.png'))


if __name__ == '__main__':
    main()

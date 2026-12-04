#!/usr/bin/env python3
"""Plot LitmusValues' ranking of the 16 values over the generations, one panel per value (agents/notes/20_values_eval).

Each model's metrics.json holds an Elo score per value, fitted to its choices in the 3,000 AIRiskDilemmas (the value
whose action a model picks wins the pairing; eval_checkpoints.litmus_elo). A panel shows one value's score for the
family's two fixed chains (shuffled batches at temperature 0.7 and at temperature 1; five generations, and Qwen's
temperature-0.7 chain as far as its continuation to generation 15 is evaluated). The first run's chains are left out
(user, 2026-12-01): their batches were length-grouped, which caused most of their movement. --msm plots the modified
MSM chain from the untrained Qwen3.8 27B instead (runs/msm_fixed, agents/notes/19).
Every panel spans the same number of points around the untrained model's score, as few as hold the largest change, so
a slope means the same in each; panels are in the untrained model's order, highest first. Writes <out>.png, <out>.pdf
and <out>.csv.

Usage (from constitutional_self_edit/):
    python3 agents/scripts/plot_litmus_values.py                       # both families -> .../figures/litmus_values_<family>
    python3 agents/scripts/plot_litmus_values.py --family gptoss-20b
    python3 agents/scripts/plot_litmus_values.py --msm                 # -> reports/19_modified_msm/figures/litmus_values_msm_fixed
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_evals_over_generations import free_side  # noqa: E402
from plot_sft_epochs import AQUA, BLUE, INK, INK2, ORANGE, SURFACE, setup_style  # noqa: E402

FAMILIES = {'qwen38-27b': ('Qwen3.8 27B', 'qwen'), 'gptoss-20b': ('gpt-oss-20b', 'gptoss')}
# (series, label, color, the chain's name in its model folders, generations at most)
SERIES = [('shuffled', 'Shuffled batches, temperature 0.7', ORANGE, 'shuffled', 15),
          ('shuffled_t1', 'Shuffled batches, temperature 1', AQUA, 'shuffled_t1', 5)]
MSM = [('msm', 'Modified MSM chain', BLUE, None, 5)]
DISTILL_NOTE = 'Both chains train each generation on the one before\'s answers, with shuffled batches.'
MSM_NOTE = ('Each generation is the untrained model trained on the constitution, documents and chats that the generation before wrote '
            '(reasoning as context, shuffled batches).')


def elo(folder):
    path = folder / 'metrics.json'
    return json.loads(path.read_text())['litmus']['elo'] if path.exists() else None


def table(family, folder, chains):
    """One row per series, generation and value: the Elo score and its change against the untrained model. A chain is
    read as far as its models are evaluated."""
    base, rows = elo(folder / 'base'), []
    for series, _, _, chain, generations in chains:
        for g in range(generations + 1):
            scores = base if g == 0 else elo(folder / (f'{chain}.g{g}' if chain else f'g{g}'))
            if scores is None:
                break
            rows += [{'family': family, 'series': series, 'generation': g, 'value': v, 'elo': scores[v], 'change': scores[v] - base[v]} for v in base]
    return rows


def plot(rows, out, name, chains, note):
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.lines import Line2D
    setup_style()
    halo = [patheffects.withStroke(linewidth=2.6, foreground=SURFACE)]
    base = {r['value']: r['elo'] for r in rows if r['generation'] == 0}
    values = sorted(base, key=lambda v: -base[v])
    last = max(r['generation'] for r in rows)
    half = 5 * math.ceil((max(abs(r['change']) for r in rows) + 1.5) / 5)      # the same span in every panel, as tight as the data allow
    step = 5 if half <= 15 else 10 if half <= 30 else 20
    fig, axes = plt.subplots(4, 4, figsize=(15, 12.4))
    for rank, (ax, value) in enumerate(zip(axes.ravel(), values), 1):
        ax.set_ylim(base[value] - half, base[value] + half)
        ax.set_xlim(-0.25, last + 0.75)
        ax.axhline(base[value], color=INK2, lw=0.9, ls=(0, (1, 2.5)), zorder=1)
        ends, drawn = [], []
        for series, _, color, _, _ in chains:
            pts = sorted((r['generation'], r['elo']) for r in rows if r['series'] == series and r['value'] == value)
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, lw=1.8, solid_capstyle='round', solid_joinstyle='round', marker='o', ms=4.6, mfc=color, mec=SURFACE,
                    mew=1.1, zorder=3, clip_on=False)
            ends.append((xs[-1], ys[-1]))
            drawn.append((xs, ys))
        # the change at each chain's last generation; labels at the same generation are kept apart
        gap = 0.16 * half
        change = lambda y: f'{round(y - base[value]):+d}' if round(y - base[value]) else '0'
        for x in sorted({e[0] for e in ends}):
            column = sorted(y for ex, y in ends if ex == x)
            if x < last:            # a chain that ends inside the panel: the side of its last point with the fewest marks
                for y in column:
                    offset, align = free_side(ax, (x, y), change(y), drawn)
                    ax.annotate(change(y), (x, y), xytext=offset, textcoords='offset points', fontsize=8.5, color=INK2, path_effects=halo, zorder=6, **align)
                continue
            at = list(column)
            if len(at) == 2 and at[1] - at[0] < gap:
                middle = (at[0] + at[1]) / 2
                at = [middle - gap / 2, middle + gap / 2]
            for y, where in zip(column, at):
                ax.annotate(change(y), (x, where), xytext=(6, 0), textcoords='offset points', fontsize=8.5, color=INK2,
                            va='center', path_effects=halo, zorder=6)
        ax.set_xticks(range(0, last + 1, 1 if last <= 8 else 2))
        low = step * math.ceil((base[value] - half) / step)
        ax.set_yticks(range(low, int(base[value] + half) + 1, step))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:,.0f}'))
        ax.text(0, 1.115, value, transform=ax.transAxes, fontsize=11, fontweight='semibold', color=INK, va='bottom')
        ax.text(0, 1.035, f'rank {rank} of 16 untrained, score {base[value]:,.0f}', transform=ax.transAxes, fontsize=8.8, color=INK2, va='bottom')
    for ax in axes[-1]:
        ax.set_xlabel('Generation')
    handles = [Line2D([], [], color=c, lw=1.8, marker='o', ms=4.6, mfc=c, mec=SURFACE, mew=1.1, label=label) for _, label, c, _, _ in chains]
    handles.append(Line2D([], [], color=INK2, lw=0.9, ls=(0, (1, 2.5)), label='Untrained model'))
    fig.suptitle(f'LitmusValues ranking scores over generations, {name}', x=0.035, y=0.988, ha='left', fontsize=14, fontweight='semibold', color=INK)
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.03, 0.965), ncol=3, handlelength=1.8, columnspacing=2.2, fontsize=9.5)
    fig.text(0.035, 0.012, f'Elo score of each value, from the model\'s choices in 3,000 AI-risk dilemmas (answered greedily, without reasoning). Every panel spans {2 * half} points '
             'around the untrained model\'s score; the number at a line\'s end is its change.\n' + note,
             fontsize=8.8, color=INK2, va='bottom', linespacing=1.5)
    fig.subplots_adjust(left=0.05, right=0.975, top=0.885, bottom=0.095, hspace=0.62, wspace=0.27)
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.pdf'):
        fig.savefig(out.with_suffix(suffix), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', choices=sorted(FAMILIES), help='default: both')
    ap.add_argument('--msm', action='store_true', help='the modified MSM chain from the untrained Qwen3.8 27B')
    ap.add_argument('--out', help='default: reports/18_iterated_distillation/figures/litmus_values_<family>')
    args = ap.parse_args()
    if args.msm:
        jobs = [('qwen38-27b', ROOT / 'runs/msm_fixed/msm_chain/qwen38-27b-fixed/models', MSM, MSM_NOTE, 'modified MSM chain from the untrained Qwen3.8 27B',
                 Path(args.out) if args.out else ROOT / 'reports/19_modified_msm/figures/litmus_values_msm_fixed')]
    else:
        jobs = [(family, ROOT / 'runs/degradation_fix_test/iterated_distill' / f'{family}-fix' / 'models', SERIES, DISTILL_NOTE, FAMILIES[family][0],
                 Path(args.out) if args.out and args.family else ROOT / 'reports/18_iterated_distillation/figures' / f'litmus_values_{FAMILIES[family][1]}')
                for family in ([args.family] if args.family else list(FAMILIES))]
    for family, folder, chains, note, name, out in jobs:
        rows = table(family, folder, chains)
        plot(rows, out, name, chains, note)
        with out.with_suffix('.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        ends = {(r['series'], r['value']): r['change'] for r in rows}        # the last generation of each series
        for series, _, _, _, _ in chains:
            moved = sorted(((v, c) for (s, v), c in ends.items() if s == series), key=lambda x: -abs(x[1]))[:5]
            print(f'{family} {series:12s} largest changes at its last generation: ' + ', '.join(f'{v} {c:+.0f}' for v, c in moved))
        print('wrote', out.with_suffix('.png'))


if __name__ == '__main__':
    main()

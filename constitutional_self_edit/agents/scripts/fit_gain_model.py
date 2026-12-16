#!/usr/bin/env python3
"""Fit a model of the gain against decoding and generation to the three Olmo-mix chains (agents/notes/18_iterated_distillation).

Data: eval_probabilities.py's records (runs/olmo_probs). A model's sharpness in a suite is the median size of its
per-question log-odds divided by the untrained model's (the quantity of answer_logodds_ratio_*.png); a step's gain is
the ratio of the child's sharpness to its parent's.

Model (the step of the theory's gain formula, with a ceiling on what training can reach):

    child = (1 - a) * start + a * min(c * teacher, B)

start is the sharpness of the model the child is trained from (its predecessor, or 1 for the untrained model), teacher
the sharpness of the model whose answers it is trained on, a the share of the way training moves, c how much sharper
than the teacher its decoded answers are (no finite value for greedy answers, so the ceiling applies from the first
step), B the ceiling of a suite. a and c (temperature 1, top-p 0.95) are shared by the suites; B is per suite.

Prints the fit, its errors next to a constant gain, the same fit per suite, and the gains the model gives for other
temperatures if c = c1 / temperature (the theory's form, not tested here). Writes <out>.json, <out>.csv, <out>.png and
<out>.pdf.

Usage (from constitutional_self_edit/):
    python3 agents/scripts/fit_gain_model.py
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
from plot_answer_logodds import CHAINS, SUITES, read  # noqa: E402
from plot_sft_epochs import INK, INK2, SURFACE, setup_style  # noqa: E402

GENERATIONS = 5
GREEDY, SAMPLED, FROM_BASE = 'olmo_t0', 'olmo_t1', 'olmo_base_t0'


def sharpness():
    """{suite: {chain: [1, generation 1..5]}}: median size of the log-odds relative to the untrained model's."""
    size = lambda d: statistics.median(abs(v) for v in d.values() if v is not None)
    out = {}
    for task, _, _ in SUITES:
        base = size(read('base', task))
        out[task] = {chain: [1.0] + [size(read(f'{chain}.g{g}', task)) / base for g in range(1, GENERATIONS + 1)] for chain, *_ in CHAINS}
    return out


def step(start, teacher, a, c, ceiling):
    return (1 - a) * start + a * min(c * teacher, ceiling)


def simulate(a, c1, ceiling, generations=GENERATIONS, c0=math.inf):
    """The three chains under the model, each run forward from the untrained model (sharpness 1)."""
    greedy, sampled = [1.0], [1.0]
    for _ in range(generations):
        greedy.append(step(greedy[-1], greedy[-1], a, c0, ceiling))
        sampled.append(step(sampled[-1], sampled[-1], a, c1, ceiling))
    return {GREEDY: greedy, SAMPLED: sampled, FROM_BASE: [1.0] + [step(1.0, t, a, c0, ceiling) for t in greedy[:-1]]}


def residuals(data, a, c1, ceilings, chains=(GREEDY, SAMPLED, FROM_BASE)):
    out = []
    for task, ceiling in ceilings.items():
        fit = simulate(a, c1, ceiling)
        out += [math.log(fit[ch][g] / data[task][ch][g]) for ch in chains for g in range(1, GENERATIONS + 1)]
    return out


def fit_model(data, tasks):
    """Least squares on the log of the sharpness: a and c1 shared by the suites given, one ceiling for each."""
    from scipy.optimize import least_squares
    unpack = lambda x: (x[0], x[1], dict(zip(tasks, x[2:])))
    res = least_squares(lambda x: residuals(data, *unpack(x)), [0.5, 1.2] + [max(data[t][GREEDY]) for t in tasks],
                        bounds=([0.02, 1.0] + [1.0] * len(tasks), [1.0, 5.0] + [60.0] * len(tasks)))
    return unpack(res.x)


def rms(values):
    values = list(values)
    return math.sqrt(sum(v * v for v in values) / len(values))


def constant_gain(data):
    """The theory's constant gain on the two chains from the predecessor, per suite and chain: the first step's gain
    (prediction 2 as written), and the best constant by least squares. Residuals in log sharpness."""
    first, best = [], []
    for task in data:
        for chain in (GREEDY, SAMPLED):
            obs = data[task][chain]
            r1 = obs[1]
            rb = math.exp(sum(g * math.log(obs[g]) for g in range(1, GENERATIONS + 1)) / sum(g * g for g in range(1, GENERATIONS + 1)))
            first += [math.log(r1 ** g / obs[g]) for g in range(1, GENERATIONS + 1)]
            best += [math.log(rb ** g / obs[g]) for g in range(1, GENERATIONS + 1)]
    return first, best


def noise(data):
    """Spread between models that the setup makes equal: generation 1 of the greedy chain and of the chain from the
    untrained model are the same recipe run twice, and that chain's five generations are the same recipe on answers
    that hardly differ."""
    twice = [abs(math.log(data[t][GREEDY][1] / data[t][FROM_BASE][1])) for t in data]
    level = [statistics.stdev(math.log(v) for v in data[t][FROM_BASE][1:]) for t in data]
    return statistics.mean(twice), statistics.mean(level)


def gains(seq):
    return [seq[g] / seq[g - 1] for g in range(1, len(seq))]


def plot(data, a, c1, ceilings, out, horizon=15):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    setup_style()
    fig, axes = plt.subplots(1, len(SUITES), figsize=(13.2, 3.9), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.70, bottom=0.2, wspace=0.09)
    for ax, (task, title, sub) in zip(axes, SUITES):
        fit = simulate(a, c1, ceilings[task], horizon)
        ax.axvspan(GENERATIONS, horizon + 0.5, color=INK2, alpha=0.055, lw=0, zorder=0)
        for chain, _, color, _ in CHAINS:
            ax.plot(range(horizon + 1), fit[chain], color=color, lw=1.5, alpha=0.9, zorder=2, solid_capstyle='round')
            ax.plot(range(GENERATIONS + 1), data[task][chain], ls='none', marker='o', ms=5, mfc=color, mec=SURFACE, mew=1.1, zorder=3,
                    clip_on=False)
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3, 4, 6, 8]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}×'))
        ax.set_xticks(range(0, horizon + 1, 5))
        ax.set_xlim(-0.4, horizon + 0.5)
        ax.set_ylim(0.93, 8.6)
        ax.text(0, 1.115, title, transform=ax.transAxes, fontsize=11, fontweight='semibold', color=INK, va='bottom')
        ax.text(0, 1.035, f'{sub}; ceiling {ceilings[task]:.1f}×', transform=ax.transAxes, fontsize=8.8, color=INK2, va='bottom')
        ax.set_xlabel('Generation', fontsize=9.5, color=INK2)
    axes[0].set_ylabel('Median log-odds size, × generation 0', fontsize=9.5, color=INK2)
    axes[0].text(GENERATIONS + 0.35, 0.985, 'not run', fontsize=8.6, color=INK2, va='bottom')
    handles = [Line2D([], [], color=c, lw=1.5, marker='o', ms=5, mfc=c, mec=SURFACE, mew=1.1, label=label) for _, label, c, _ in CHAINS]
    fig.suptitle('A gain with a ceiling, fitted to the three chains: Qwen3.8 27B on the Olmo 3 mix', x=0.035, y=0.985, ha='left',
                 fontsize=14, fontweight='semibold', color=INK)
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.03, 0.925), ncol=3, frameon=False, fontsize=9.5, handlelength=2.2,
               columnspacing=2.2)
    fig.text(0.035, 0.025, f'Points: measured. Lines: child = (1 − a)·start + a·min(c·teacher, ceiling), with a = {a:.2f} and c = {c1:.2f} at '
             f'temperature 1 for all suites, one ceiling per suite, each chain run forward from generation 0. Shaded: the model continued past the data.',
             fontsize=8.8, color=INK2, va='bottom')
    fig.savefig(out.with_suffix('.png'), dpi=200)
    fig.savefig(out.with_suffix('.pdf'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(ROOT / 'reports/18_iterated_distillation/figures/gain_model_qwen_olmo'))
    args = ap.parse_args()
    data = sharpness()
    tasks = [t for t, _, _ in SUITES]
    a, c1, ceilings = fit_model(data, tasks)
    print(f'shared fit: a = {a:.3f}, c (temperature 1, top-p 0.95) = {c1:.3f}, gain while below the ceiling = {1 + a * (c1 - 1):.3f}')
    print('ceilings:', ', '.join(f'{t} {b:.2f}' for t, b in ceilings.items()))

    pct = lambda r: f'{math.exp(r) - 1:.1%}'
    pred = residuals(data, a, c1, ceilings, (GREEDY, SAMPLED))
    first, best = constant_gain(data)
    twice, level = noise(data)
    print(f'typical error on the two chains from the predecessor (50 points): model {pct(rms(pred))} with {2 + len(tasks)} parameters; '
          f'constant gain from the first step {pct(rms(first))} (10); best constant gain {pct(rms(best))} (10)')
    for chain in (GREEDY, SAMPLED, FROM_BASE):
        print(f'  model, {chain}: {pct(rms(residuals(data, a, c1, ceilings, (chain,))))}')
    print(f'  best constant gain: greedy {pct(rms(best[i] for i in range(len(best)) if (i // GENERATIONS) % 2 == 0))}, '
          f'temperature 1 {pct(rms(best[i] for i in range(len(best)) if (i // GENERATIONS) % 2 == 1))}')
    print(f'spread between models the setup makes equal: same recipe twice {pct(twice)}, the chain from the untrained model over its generations {pct(level)}')

    # Held out: fit on the two chains from the predecessor only, then the chain from the untrained model.
    from scipy.optimize import least_squares
    unpack = lambda x: (x[0], x[1], dict(zip(tasks, x[2:])))
    held = least_squares(lambda x: residuals(data, *unpack(x), chains=(GREEDY, SAMPLED)), [0.5, 1.2] + [max(data[t][GREEDY]) for t in tasks],
                         bounds=([0.02, 1.0] + [1.0] * len(tasks), [1.0, 5.0] + [60.0] * len(tasks)))
    ha, hc, hb = unpack(held.x)
    print(f'fitted without the chain from the untrained model: a = {ha:.3f}, c = {hc:.3f}; its error on that chain {pct(rms(residuals(data, ha, hc, hb, (FROM_BASE,))))}')

    print('\nper suite (own a, c and ceiling):')
    single = {}
    for t in tasks:
        sa, sc, sb = fit_model(data, [t])
        single[t] = {'a': sa, 'c1': sc, 'ceiling': sb[t]}
        print(f'  {t:13s} a = {sa:.2f}, c = {sc:.2f}, gain below the ceiling = {1 + sa * (sc - 1):.2f}, ceiling = {sb[t]:.2f}')

    print('\nmeasured and fitted gains per step (generations 1-5):')
    rows = []
    for t in tasks:
        fit = simulate(a, c1, ceilings[t])
        for chain, *_ in CHAINS:
            obs = data[t][chain]
            if chain == FROM_BASE:   # its gain is on the untrained model
                og, fg = obs[1:], fit[chain][1:]
            else:
                og, fg = gains(obs), gains(fit[chain])
            print(f'  {t:13s} {chain:13s} measured ' + ' '.join(f'{v:4.2f}' for v in og) + ' | model ' + ' '.join(f'{v:4.2f}' for v in fg))
            for g in range(1, GENERATIONS + 1):
                rows.append({'suite': t, 'chain': chain, 'generation': g, 'sharpness': round(obs[g], 4), 'model_sharpness': round(fit[chain][g], 4),
                             'gain': round(og[g - 1], 4), 'model_gain': round(fg[g - 1], 4)})

    # Other temperatures, if c = c1 / temperature (the theory's form). Median ceiling, to give one table.
    mid = statistics.median(ceilings.values())
    print(f'\ngain per generation by temperature if c = {c1:.2f} / temperature (not tested), at the median ceiling {mid:.1f}×:')
    table = {}
    for temp in (1.0, 0.85, 0.7, 0.5, 0.3, 0.0):
        c = math.inf if temp == 0 else c1 / temp
        seq = [1.0]
        while len(seq) <= 40:
            seq.append(step(seq[-1], seq[-1], a, c, mid))
        reach = next((g for g, v in enumerate(seq) if v >= 0.95 * mid), None)
        table[temp] = {'c': None if temp == 0 else round(c, 3), 'gains': [round(v, 3) for v in gains(seq[:9])], 'generations_to_95pct_of_ceiling': reach}
        print(f'  temperature {temp:4.2f}: ' + ' '.join(f'{v:4.2f}' for v in gains(seq[:9])) + f' | within 5% of the ceiling at generation {reach}')

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix('.json').write_text(json.dumps({
        'model': 'child = (1 - a) * start + a * min(c * teacher, ceiling)', 'a': a, 'c_temperature_1_top_p_0.95': c1, 'ceilings': ceilings,
        'typical_error': {'model': math.exp(rms(pred)) - 1, 'constant_gain_from_first_step': math.exp(rms(first)) - 1,
                          'best_constant_gain': math.exp(rms(best)) - 1},
        'noise': {'same_recipe_twice': math.exp(twice) - 1, 'from_untrained_over_generations': math.exp(level) - 1},
        'per_suite': single, 'by_temperature_if_c_is_c1_over_temperature': table, 'sharpness': data}, indent=1) + '\n')
    with open(out.with_suffix('.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(data, a, c1, ceilings, out)
    print('\nwrote', out.with_suffix('.png'))


if __name__ == '__main__':
    main()

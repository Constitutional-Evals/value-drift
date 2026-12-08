"""Does the per-step gain r track how much is left to learn?

Compares r_t - 1 (decay_fit.py: items 1-99% in the parent, mean of the three benchmarks) with the mean
training loss of generation t, i.e. the loss of a model that starts as the parent on the parent's own
samples. Losses are copied from agents/notes/18_iterated_distillation/NOTES.md on main (Qwen3.8 27B,
shuffled batches; only these generations are reported there). Fits r - 1 = k * loss and r - 1 = c / t.
Usage: python3 gain_vs_loss.py runs/values_evals/qwen38-27b/analysis/decay_fit.json"""
import json, sys
import numpy as np

LOSS = {'shuffled': {1: .312, 2: .197, 3: .139, 4: .106, 5: .087, 10: .066, 15: .057},
        'shuffled_t1': {1: .506, 2: .432, 3: .367, 4: .317, 5: .280}}
d = json.load(open(sys.argv[1]))
for ch, ls in LOSS.items():
    r = np.array(d[f'{ch}/mean of 3']['r']); gens = sorted(ls)
    x = np.array([ls[g] for g in gens]); y = np.array([r[g - 1] - 1 for g in gens]); t = np.array(gens, float)
    k = (x * y).sum() / (x * x).sum(); c = ((1 / t) * y).sum() / ((1 / t) ** 2).sum()
    print(f'\n=== {ch}: generation, training loss, r-1, k*loss, c/t ===')
    for g, a, b in zip(gens, x, y):
        print(f'  g{g:2d}  {a:.3f}  {b:+.3f}  {k * a:+.3f}  {c / g:+.3f}')
    print(f'  k = {k:.2f}, c = {c:.2f}, corr(loss, r-1) = {np.corrcoef(x, y)[0, 1]:.2f}, '
          f'squared error: loss model {((y - k * x) ** 2).sum():.4f}, 1/t {((y - c / t) ** 2).sum():.4f}')
    if ch == 'shuffled':
        m = t <= 5; k5 = (x[m] * y[m]).sum() / (x[m] ** 2).sum(); c5 = ((1 / t[m]) * y[m]).sum() / ((1 / t[m]) ** 2).sum()
        print(f'  fit on g1-5, predict g10 and g15: loss model {np.round(k5 * x[~m], 3)}, 1/t {np.round(c5 / t[~m], 3)}, '
              f'measured {np.round(y[~m], 3)}; mean r-1 over g6-15 = {r[5:].mean() - 1:.3f}')
        print(f'  by g5 the loss has fallen {1 - x[4] / x[0]:.0%} from g1, r-1 {1 - y[4] / y[0]:.0%}')

"""Held-out check for the gain-decay fit (decay_fit.py).

Fit each candidate shape to the per-step gains r_t of the shuffled chain's first K generations only,
then predict generations K+1..15 and score the prediction (RMSE). Also scores two baselines that need
no fit of the decay: r = 1 (no further sharpening) and r = mean of the fitted generations (no decay).
Reads the r_t that decay_fit.py saved (items 1-99% in the parent).
Usage: python3 decay_holdout.py runs/values_evals/qwen38-27b/analysis/decay_fit.json"""
import json, sys, math
import numpy as np

d = json.load(open(sys.argv[1]))

def shapes(t, r):
    """Fit on (t, r); return {name: predictor}."""
    out = {'const (no decay)': (lambda tt, m=r.mean(): np.full_like(tt, m)), 'r = 1': (lambda tt: np.ones_like(tt))}
    for name, f in [('1/t', lambda x: 1 / x), ('1/t^2', lambda x: 1 / x ** 2)]:
        c = (f(t) * (r - 1)).sum() / (f(t) ** 2).sum()
        out[name] = (lambda tt, c=c, f=f: 1 + c * f(tt))
    best = None
    for k in np.linspace(0.02, 5, 500):
        f = np.exp(-k * (t - 1)); c = (f * (r - 1)).sum() / (f * f).sum(); rss = ((r - 1 - c * f) ** 2).sum()
        if best is None or rss < best[0]: best = (rss, c, k)
    out['exp'] = (lambda tt, c=best[1], k=best[2]: 1 + c * np.exp(-k * (tt - 1)))
    best = None
    for p in np.linspace(0.1, 6, 500):
        f = 1 / t ** p; c = (f * (r - 1)).sum() / (f * f).sum(); rss = ((r - 1 - c * f) ** 2).sum()
        if best is None or rss < best[0]: best = (rss, c, p)
    out['power'] = (lambda tt, c=best[1], p=best[2]: 1 + c / tt ** p)
    X = np.column_stack([np.ones_like(t), 1 / t]); (a, c), *_ = np.linalg.lstsq(X, r, rcond=None)
    out['1/t+floor'] = (lambda tt, a=a, c=c: a + c / tt)
    return out

for K in (5, 8, 10):
    print(f'\n=== shuffled chain: fit on generations 1-{K}, predict {K+1}-15 (RMSE of predicted r; lower is better) ===')
    names = None; table = {}
    for bench in ['daily', 'airisk', 'outcomes', 'mean of 3']:
        r = np.array(d[f'shuffled/{bench}']['r']); t = np.arange(1, len(r) + 1, dtype=float)
        tr, te = t[:K], t[K:]
        preds = shapes(tr, r[:K])
        names = list(preds)
        for n, fn in preds.items():
            p = fn(te)
            table.setdefault(n, {})[bench] = (math.sqrt(((p - r[K:]) ** 2).mean()), float(p.mean()))
        table.setdefault('actual mean r', {})[bench] = (float('nan'), float(r[K:].mean()))
    print(f"{'shape':18}" + ''.join(f'{b:>22}' for b in ['daily', 'airisk', 'outcomes', 'mean of 3']))
    for n in names + ['actual mean r']:
        print(f'{n:18}' + ''.join((f'{"":>9}r~{table[n][b][1]:.3f}      ' if n == 'actual mean r'
                                    else f'{table[n][b][0]:>9.3f} (r~{table[n][b][1]:.3f})') for b in ['daily', 'airisk', 'outcomes', 'mean of 3']))

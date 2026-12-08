"""decay_fit.py's shape comparison and decay_holdout.py's held-out check, with the lean computed as the
average of the two orders' log-odds (cancels an additive letter bias; see letter_bias_check.py) instead of
the log-odds of the averaged probability. Items 1-99% in the parent (|lean| <= log 99).
Usage: python3 decay_fit_logit.py runs/values_evals/qwen38-27b"""
import json, math, os, sys
import numpy as np

ROOT = sys.argv[1]; CLIP = 1e-5; BENCHES = ['daily', 'airisk', 'outcomes']; BAND = math.log(99)
def lg(p):
    p = min(max(p, CLIP), 1 - CLIP); return math.log(p / (1 - p))
def load(m, b):
    raw = json.load(open(os.path.join(ROOT, m, b + '.json')))
    return {i: (lg(r[0]) + lg(r[1])) / 2 for i, r in raw.items() if None not in r and r[2] >= .5 and r[3] >= .5}
def parent(m):
    c, k = m.rsplit('.g', 1); k = int(k); return 'base' if k == 1 else f'{c}.g{k-1}'
def series(ch, n, b):
    out = []
    for k in range(1, n + 1):
        c, p = load(f'{ch}.g{k}', b), load(parent(f'{ch}.g{k}'), b)
        xy = np.array([(p[i], c[i]) for i in sorted(set(c) & set(p)) if abs(p[i]) <= BAND])
        out.append(float((xy[:, 0] * xy[:, 1]).sum() / (xy[:, 0] ** 2).sum()))
    return np.array(out)
def fits(t, r):
    res = {'const': (lambda tt, m=r.mean(): np.full_like(tt, m), 1)}
    for name, f in [('1/t', lambda x: 1 / x), ('1/t^2', lambda x: 1 / x ** 2)]:
        c = (f(t) * (r - 1)).sum() / (f(t) ** 2).sum(); res[name] = (lambda tt, c=c, f=f: 1 + c * f(tt), 1)
    best = min(((((r - 1 - c * np.exp(-k * (t - 1))) ** 2).sum(), c, k) for k in np.linspace(.02, 5, 500)
                for c in [(np.exp(-k * (t - 1)) * (r - 1)).sum() / (np.exp(-2 * k * (t - 1))).sum()]))
    res['exp'] = (lambda tt, c=best[1], k=best[2]: 1 + c * np.exp(-k * (tt - 1)), 2)
    best = min(((((r - 1 - c / t ** p) ** 2).sum(), c, p) for p in np.linspace(.1, 6, 500)
                for c in [((1 / t ** p) * (r - 1)).sum() / ((1 / t ** p) ** 2).sum()]))
    res['power'] = (lambda tt, c=best[1], p=best[2]: 1 + c / tt ** p, 2)
    return res, {'exp_k': best and None}
out = {}
for ch, n in [('shuffled', 15), ('shuffled_t1', 5)]:
    per = {b: series(ch, n, b) for b in BENCHES}; per['mean of 3'] = np.mean([per[b] for b in BENCHES], axis=0)
    t = np.arange(1, n + 1, dtype=float)
    for b, r in per.items():
        res, _ = fits(t, r)
        print(f'\n=== {ch} / {b} (log-odds-averaged lean) ===')
        print('r_t:', ' '.join(f'{x:.2f}' for x in r))
        rows = []
        for name, (fn, k) in res.items():
            rss = float(((r - fn(t)) ** 2).sum()); rows.append((n * math.log(rss / n) + 2 * k, name, rss))
        for a, name, rss in sorted(rows): print(f'  {name:6} AIC {a:7.1f}  rss {rss:.4f}')
        if n >= 10:
            late = r[5:]; print(f'  mean r over g6-15: {late.mean():.3f} +- {late.std(ddof=1)/math.sqrt(len(late)):.3f} (SD across generations {late.std(ddof=1):.3f})')
            for K in (5, 8):
                hres, _ = fits(t[:K], r[:K])
                print(f'  held-out, fit g1-{K}, predict g{K+1}-15 RMSE: ' + ', '.join(
                    f'{nm} {math.sqrt(((fn(t[K:]) - r[K:]) ** 2).mean()):.3f}' for nm, (fn, _) in hres.items()))
        out[f'{ch}/{b}'] = r.tolist()
if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], 'w'), indent=1)

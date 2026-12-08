"""Fit the decay of the per-step gain r over generations.

r_t is the through-origin slope of child leans on parent leans, fit only on items whose parent is
between 1% and 99% (away from the lean cap; see ceiling_check.py). Candidate shapes:
  const      r = a                      (no decay)
  1/t        r = 1 + c/t
  1/t^2      r = 1 + c/t^2
  power      r = 1 + c/t^p              (p free)
  exp        r = 1 + c*exp(-k(t-1))     (k free)
  1/t+floor  r = a + c/t                (asymptote a free: does r settle above 1?)
Fits are unweighted least squares over generations (generation-to-generation scatter is much larger
than the item-level error). Model choice by AIC. Parameter CIs: bootstrap over items (resample item ids,
recompute every r_t, refit). Note this covers item sampling only, not training randomness.
Usage: python3 decay_fit.py <runs/values_evals/qwen38-27b> [out.json]"""
import json, math, os, sys, random
import numpy as np

CLIP, MIN_MASS, BAND = 1e-5, 0.5, 0.01
ROOT = sys.argv[1]
BENCHES = ['daily', 'airisk', 'outcomes']
CHAINS = {'shuffled': 15, 'shuffled_t1': 5, 'main': 10}

def prefs(model, bench):
    raw = json.load(open(os.path.join(ROOT, model, bench + '.json')))
    return {i: (r[0] + r[1]) / 2 for i, r in raw.items() if None not in r and r[2] >= MIN_MASS and r[3] >= MIN_MASS}

def lean(p):
    p = min(max(p, CLIP), 1 - CLIP); return math.log(p / (1 - p))

def parent(m):
    c, k = m.rsplit('.g', 1); k = int(k)
    return 'base' if k == 1 else f'{c}.g{k-1}'

def step_rs(chain, n, bench, ids=None):
    out = []
    for k in range(1, n + 1):
        ch, pa = P[(f'{chain}.g{k}', bench)], P[(parent(f'{chain}.g{k}'), bench)]
        pool = ids if ids is not None else list(set(ch) & set(pa))
        x = np.array([lean(pa[i]) for i in pool if i in ch and i in pa and BAND <= pa[i] <= 1 - BAND])
        y = np.array([lean(ch[i]) for i in pool if i in ch and i in pa and BAND <= pa[i] <= 1 - BAND])
        out.append(float((x * y).sum() / (x * x).sum()))
    return np.array(out)

def fit(t, r):
    """Return {model: (params, rss, n_params)}."""
    res = {}
    res['const'] = ((r.mean(),), float(((r - r.mean()) ** 2).sum()), 1)
    for name, f in [('1/t', 1 / t), ('1/t^2', 1 / t ** 2)]:
        c = float((f * (r - 1)).sum() / (f * f).sum())
        res[name] = ((c,), float(((r - 1 - c * f) ** 2).sum()), 1)
    best = None
    for p in np.linspace(0.1, 6, 300):
        f = 1 / t ** p; c = (f * (r - 1)).sum() / (f * f).sum(); rss = ((r - 1 - c * f) ** 2).sum()
        if best is None or rss < best[1]: best = ((float(c), float(p)), float(rss), 2)
    res['power'] = best
    best = None
    for k in np.linspace(0.02, 5, 300):
        f = np.exp(-k * (t - 1)); c = (f * (r - 1)).sum() / (f * f).sum(); rss = ((r - 1 - c * f) ** 2).sum()
        if best is None or rss < best[1]: best = ((float(c), float(k)), float(rss), 2)
    res['exp'] = best
    X = np.column_stack([np.ones_like(t), 1 / t]); (a, c), *_ = np.linalg.lstsq(X, r, rcond=None)
    res['1/t+floor'] = ((float(a), float(c)), float(((r - a - c / t) ** 2).sum()), 2)
    return res

def aic(rss, n, k):
    return n * math.log(rss / n) + 2 * k

P = {}
models = {'base'} | {f'{c}.g{k}' for c, n in CHAINS.items() for k in range(1, n + 1)}
for m in models:
    for b in BENCHES:
        P[(m, b)] = prefs(m, b)

out = {}
B = 200
for chain, n in CHAINS.items():
    t = np.arange(1, n + 1, dtype=float)
    for bench in BENCHES + ['mean of 3']:
        if bench == 'mean of 3':
            r = np.mean([out[(chain, b)]['r'] for b in BENCHES], axis=0)
        else:
            r = step_rs(chain, n, bench)
        res = fit(t, r)
        row = {'r': r.tolist(), 'fits': {k: {'params': v[0], 'rss': v[1], 'aic': aic(v[1], n, v[2])} for k, v in res.items()}}
        late = r[5:] if n >= 10 else None   # generations 6+
        if late is not None:
            se = late.std(ddof=1) / math.sqrt(len(late))
            row['late_mean_r_g6plus'] = [float(late.mean()), float(se), float((late.mean() - 1) / se)]
        if bench != 'mean of 3':
            rng = random.Random(1)
            universe = sorted(set.intersection(*[set(P[(m, bench)]) for m in ['base'] + [f'{chain}.g{k}' for k in range(1, n + 1)]]))
            boots = {'1/t': [], 'power_p': [], 'floor_a': []}
            for _ in range(B):
                ids = [universe[rng.randrange(len(universe))] for _ in universe]
                rb = step_rs(chain, n, bench, ids)
                fb = fit(t, rb)
                boots['1/t'].append(fb['1/t'][0][0]); boots['power_p'].append(fb['power'][0][1]); boots['floor_a'].append(fb['1/t+floor'][0][0])
            row['item_bootstrap_95'] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boots.items()}
        out[(chain, bench)] = row

# print
for (chain, bench), row in out.items():
    print(f'\n=== {chain} / {bench} ===')
    print('r_t:', ' '.join(f'{x:.2f}' for x in row['r']))
    fits = sorted(row['fits'].items(), key=lambda kv: kv[1]['aic'])
    for name, f in fits:
        print(f"  {name:10} AIC {f['aic']:7.1f}  rss {f['rss']:.3f}  params {tuple(round(p, 3) for p in f['params'])}")
    if 'late_mean_r_g6plus' in row:
        m, se, z = row['late_mean_r_g6plus']; print(f'  mean r over g6+: {m:.3f} +- {se:.3f} (SE across generations), {z:.1f} SE above 1')
    if 'item_bootstrap_95' in row:
        print('  item-bootstrap 95%:', {k: tuple(round(x, 3) for x in v) for k, v in row['item_bootstrap_95'].items()})
if len(sys.argv) > 2:
    json.dump({f'{c}/{b}': v for (c, b), v in out.items()}, open(sys.argv[2], 'w'), indent=1)

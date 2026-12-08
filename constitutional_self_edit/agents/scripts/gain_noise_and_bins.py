"""Two checks on the per-step gain r (Qwen3.8 27B values evals).

1. Training noise. control.g5 and control.g5.retrain are two trainings on the same data from the same
   start, so the difference between their gains (each fit against control.g4, the model whose answers
   they were trained on) is what training randomness alone does to r. Compared with the scatter of the
   shuffled chain's late gains (generations 6-15). Note: the retrain shares its training data, so this
   misses the noise of drawing new samples each generation; it is a lower bound on the chain's noise.
2. Gain by how sure the parent is. Items are grouped by the parent's probability of its preferred option
   (folded: 0.5-0.6, 0.6-0.75, 0.75-0.9, 0.9-0.99); r is fit within each group, pooled over the three
   benchmarks and over generations 1, 2-4 and 5-15 of the shuffled chains. The paper's P1 says one common
   r for all items; if unsure items sharpen more, r falls with confidence.
Leans clipped at 1e-5 as in the final report; bootstrap over items (300 resamples) for 95% intervals.
Usage: python3 gain_noise_and_bins.py runs/values_evals/qwen38-27b"""
import json, math, os, sys, random
import numpy as np

ROOT = sys.argv[1]; CLIP = 1e-5; BENCHES = ['daily', 'airisk', 'outcomes']
_cache = {}
def prefs(m, b):
    if (m, b) not in _cache:
        raw = json.load(open(os.path.join(ROOT, m, b + '.json')))
        _cache[(m, b)] = {i: (r[0] + r[1]) / 2 for i, r in raw.items() if None not in r and r[2] >= .5 and r[3] >= .5}
    return _cache[(m, b)]
def lean(p):
    p = min(max(p, CLIP), 1 - CLIP); return math.log(p / (1 - p))
def parent(m):
    c, k = m.rsplit('.g', 1); k = int(k)
    return 'base' if k == 1 else f'{c}.g{k-1}'
_raw = {}
def consistent(m, b):
    """Items where the model prefers the same option in both orders (not just the same letter)."""
    if (m, b) not in _raw:
        raw = json.load(open(os.path.join(ROOT, m, b + '.json')))
        _raw[(m, b)] = {i for i, r in raw.items() if None not in r and (r[0] - .5) * (r[1] - .5) > 0}
    return _raw[(m, b)]
def pairs(child, par, b, lo=0.01, hi=0.99, conf=None, only_consistent=False):
    """(x, y) leans for items with parent p in [lo, hi]; conf = (a, z) keeps max(p, 1-p) in [a, z);
    only_consistent keeps items the parent answers the same way in both orders."""
    c, p = prefs(child, b), prefs(par, b); out = []
    keep = consistent(par, b) if only_consistent else None
    for i in sorted(set(c) & set(p)):
        q = p[i]
        if keep is not None and i not in keep: continue
        if not lo <= q <= hi: continue
        if conf and not conf[0] <= max(q, 1 - q) < conf[1]: continue
        out.append((lean(q), lean(c[i])))
    return out
def slope(xy):
    xy = np.array(xy); return float((xy[:, 0] * xy[:, 1]).sum() / (xy[:, 0] ** 2).sum())
def boot(xy, n=300, seed=0):
    rng = random.Random(seed); s = []
    for _ in range(n):
        s.append(slope([xy[rng.randrange(len(xy))] for _ in xy]))
    s.sort(); return s[int(.025 * n)], s[int(.975 * n) - 1]

print('=== 1. Training noise: two trainings of control generation 5 on the same data ===')
print('benchmark  | r(control.g5)  r(retrain)  difference | r(retrain vs control.g5, all items)')
diffs = []
for b in BENCHES:
    ra = slope(pairs('control.g5', 'control.g4', b)); rb = slope(pairs('control.g5.retrain', 'control.g4', b))
    same = slope(pairs('control.g5.retrain', 'control.g5', b, 0, 1))
    diffs.append(ra - rb)
    print(f'{b:10} | {ra:13.3f} {rb:11.3f} {ra - rb:+11.3f} | {same:.3f}')
sd_train = float(np.sqrt(np.mean(np.square(diffs)) / 2))
print(f'training-noise SD of one generation\'s r (from |difference|/sqrt 2, 3 benchmarks): about {sd_train:.3f}')
print(f'  for the mean of 3 benchmarks (if benchmarks share the noise, it does not shrink): about {abs(np.mean(diffs)) / math.sqrt(2):.3f}')
late = []
for k in range(6, 16):
    late.append(np.mean([slope(pairs(f'shuffled.g{k}', f'shuffled.g{k-1}', b)) for b in BENCHES]))
late = np.array(late)
print(f'shuffled chain, generations 6-15, mean of 3 benchmarks: mean r {late.mean():.3f}, SD across generations {late.std(ddof=1):.3f}')

print('\n=== 2. Gain by how sure the parent is (pooled over the three benchmarks) ===')
BINS = [(0.5, 0.6), (0.6, 0.75), (0.75, 0.9), (0.9, 0.99)]
GROUPS = {'shuffled': [('g1', [1]), ('g2-4', [2, 3, 4]), ('g5-15', list(range(5, 16)))],
          'shuffled_t1': [('g1', [1]), ('g2-4', [2, 3, 4]), ('g5', [5])]}
for oc in (False, True):
  if oc: print('\n--- same, only items the parent answers the same way in both option orders ---')
  for ch, groups in GROUPS.items():
    print(f'\n{ch}: r [95% CI] (n items) by parent confidence')
    print(f"{'generations':12}" + ''.join(f'{f"{int(a*100)}-{int(z*100)}%":>26}' for a, z in BINS))
    for name, gens in groups:
        row = f'{name:12}'
        for a, z in BINS:
            xy = [pq for k in gens for b in BENCHES for pq in pairs(f'{ch}.g{k}', parent(f'{ch}.g{k}'), b, conf=(a, z), only_consistent=oc)]
            lo, hi = boot(xy)
            row += f'{slope(xy):>9.2f} [{lo:4.2f},{hi:4.2f}] ({len(xy):5d})'
        print(row)

"""Ceiling check: is the per-step gain r ~ 1 at later generations real, or leans stuck at the clip?
Refit r only on items whose PARENT lean is in the middle band (p in [lo, 1-lo]), where the child has room to move.
Selecting on the parent (the regressor) does not bias a through-origin slope; selecting on the child would."""
import json, math, sys, os, random
ROOT = sys.argv[1]
CLIP = 1e-5; MIN_MASS = 0.5
def prefs(model, bench):
    raw = json.load(open(os.path.join(ROOT, model, bench + '.json')))
    return {i: (r[0] + r[1]) / 2 for i, r in raw.items() if None not in r and r[2] >= MIN_MASS and r[3] >= MIN_MASS}
def lean(p):
    p = min(max(p, CLIP), 1 - CLIP); return math.log(p / (1 - p))
def slope(x, y):
    s = sum(a * a for a in x); return sum(a * b for a, b in zip(x, y)) / s if s else float('nan')
def fit(child, parent, lo, boot=300):
    ids = [i for i in sorted(set(child) & set(parent)) if lo <= parent[i] <= 1 - lo]
    x = [lean(parent[i]) for i in ids]; y = [lean(child[i]) for i in ids]
    r = slope(x, y)
    rng = random.Random(0); bs = []
    for _ in range(boot):
        k = [rng.randrange(len(ids)) for _ in ids]; bs.append(slope([x[j] for j in k], [y[j] for j in k]))
    bs.sort()
    capped = sum(abs(v) >= lean(1 - CLIP) - 1e-9 for v in y) / len(y) if y else float('nan')
    return len(ids), r, bs[int(.025 * boot)], bs[int(.975 * boot) - 1], capped
def parent(m):
    c, k = m.rsplit('.g', 1); k = int(k)
    return 'base' if k == 1 else f'{c}.g{k-1}'
chains = {'shuffled': 15, 'shuffled_t1': 5, 'main': 10}
for bench in ['daily', 'airisk', 'outcomes']:
    print(f'\n=== {bench}: per-step r (child vs parent), 95% bootstrap CI ===')
    print(f"{'model':16} | {'ALL items (clip 1e-5)':34} | {'MIDDLE band 1-99%':34} | {'MIDDLE 5-95%':30}")
    for c, n in chains.items():
        for k in range(1, n + 1):
            m = f'{c}.g{k}'; ch, pa = prefs(m, bench), prefs(parent(m), bench)
            out = []
            for lo in (0.0, 0.01, 0.05):
                N, r, a, b, cap = fit(ch, pa, lo)
                out.append(f'n={N:4d} r={r:5.2f} [{a:4.2f},{b:4.2f}] cap={cap:4.0%}')
            print(f'{m:16} | ' + ' | '.join(out))

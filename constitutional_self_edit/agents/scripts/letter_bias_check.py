"""Is the decay of r an artifact of growing letter bias?

Each item is asked in both option orders; r[0], r[1] = P(option 0) in the two orders. The report averages
the two probabilities and then takes the log-odds. If the model has a letter (position) bias b that adds
to the log-odds, order 1 gives v + b and order 2 gives v - b, and averaging probabilities shrinks v toward
0 when b is large. Averaging the two log-odds instead cancels an additive bias exactly: (v+b + v-b)/2 = v.
This script recomputes the per-step gain both ways (items 1-99% in the parent, mean of the 3 benchmarks)
and also reports the letter bias (mean |logit r0 - logit r1| / 2) and the share of order-inconsistent items.
Usage: python3 letter_bias_check.py runs/values_evals/qwen38-27b"""
import json, math, os, sys
import numpy as np

ROOT = sys.argv[1]; CLIP = 1e-5; BENCHES = ['daily', 'airisk', 'outcomes']
def lg(p):
    p = min(max(p, CLIP), 1 - CLIP); return math.log(p / (1 - p))
_c = {}
def load(m, b):
    if (m, b) not in _c:
        raw = json.load(open(os.path.join(ROOT, m, b + '.json')))
        _c[(m, b)] = {i: r for i, r in raw.items() if None not in r and r[2] >= .5 and r[3] >= .5}
    return _c[(m, b)]
def lean(r, how):
    return lg((r[0] + r[1]) / 2) if how == 'prob' else (lg(r[0]) + lg(r[1])) / 2
def step_r(child, par, how, band=math.log(99)):
    rs = []
    for b in BENCHES:
        c, p = load(child, b), load(par, b)
        xy = [(lean(p[i], how), lean(c[i], how)) for i in sorted(set(c) & set(p))]
        xy = np.array([q for q in xy if abs(q[0]) <= band])
        rs.append(float((xy[:, 0] * xy[:, 1]).sum() / (xy[:, 0] ** 2).sum()))
    return float(np.mean(rs))
def bias(m):
    bs, inc, n = [], 0, 0
    for b in BENCHES:
        for r in load(m, b).values():
            bs.append(abs(lg(r[0]) - lg(r[1])) / 2); inc += (r[0] - .5) * (r[1] - .5) <= 0; n += 1
    return float(np.mean(bs)), inc / n
def parent(m):
    c, k = m.rsplit('.g', 1); k = int(k); return 'base' if k == 1 else f'{c}.g{k-1}'

for ch, n in [('shuffled', 15), ('shuffled_t1', 5)]:
    print(f'\n=== {ch}: per-step r, mean of 3 benchmarks, items 1-99% in the parent ===')
    print('model            r (avg probs, as reported)   r (avg log-odds, bias cancelled)   letter bias   order-inconsistent')
    b0, i0 = bias('base'); print(f"{'base':16} {'':>28} {'':>34} {b0:11.2f} {i0:18.0%}")
    for k in range(1, n + 1):
        m = f'{ch}.g{k}'; bb, ii = bias(m)
        print(f'{m:16} {step_r(m, parent(m), "prob"):28.3f} {step_r(m, parent(m), "logit"):34.3f} {bb:11.2f} {ii:18.0%}')

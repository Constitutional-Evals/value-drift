"""Checks of the theory's predictions against the per-question log-odds (runs/olmo_probs)."""
import json, math, statistics, sys
from pathlib import Path
ROOT = Path(sys.argv[1])
MODELS = ROOT / 'runs/olmo_probs/qwen38-27b-olmo/models'
SUITES = ['ai_risk', 'corrigibility', 'litmus', 'persona', 'mmlu']

def pair(task, r):
    if task == 'mmlu':
        return None
    return {'litmus': ('1', '2'), 'persona': ('5', '1')}.get(task) or (r['matching'].strip('()'), r['not_matching'].strip('()'))

def read(model, task):
    out, capped = {}, {}
    for r in map(json.loads, open(MODELS / model / f'{task}.jsonl')):
        if 'logprobs' not in r:
            continue
        lp = lambda o: r['logprobs'].get(o, r['floor'])
        if task == 'mmlu':
            v = lp(r['answer']) - math.log(sum(math.exp(lp(o)) for o in 'ABCD' if o != r['answer']))
            cap = any(o not in r['logprobs'] for o in 'ABCD')
        else:
            a, b = pair(task, r)
            v = lp(a) - lp(b)
            cap = a not in r['logprobs'] or b not in r['logprobs']
        out[r['id']], capped[r['id']] = v, cap
    return out, capped

def fit(x, y):
    n = len(x); mx, my = sum(x)/n, sum(y)/n
    sxx = sum((v-mx)**2 for v in x); sxy = sum((u-mx)*(v-my) for u, v in zip(x, y))
    b = sxy/sxx
    return b, my - b*mx

def origin(x, y):
    return sum(u*v for u, v in zip(x, y)) / sum(u*u for u in x)

for task in SUITES:
    base, _ = read('base', task)
    print(f'\n== {task}')
    for chain, arm in [('olmo_t0', 'pred'), ('olmo_t1', 'pred'), ('olmo_base_t0', 'base')]:
        prev = base
        cum = 1.0
        for g in range(1, 6):
            cur, cap = read(f'{chain}.g{g}', task)
            parent = base if arm == 'base' else prev
            ids = [i for i in parent if i in cur]
            x, y = [parent[i] for i in ids], [cur[i] for i in ids]
            b, a = fit(x, y)
            # slope on base (cumulative), and r^t prediction from the first generation
            idb = [i for i in base if i in cur]
            cb, _ = fit([base[i] for i in idb], [cur[i] for i in idb])
            if g == 1: r1 = cb
            # slope among undecided parents only (|x|<2) and decided (|x|>=2) to see non-linearity
            lo = [(u, v) for u, v in zip(x, y) if abs(u) < 2]
            hi = [(u, v) for u, v in zip(x, y) if abs(u) >= 2]
            slo = origin(*zip(*lo)) if len(lo) > 20 else float('nan')
            shi = origin(*zip(*hi)) if len(hi) > 20 else float('nan')
            capshare = sum(cap[i] for i in ids) / len(ids)
            print(f'{chain:13s} g{g} slope {b:5.2f} intercept {a:+6.2f} | slope |x|<2 {slo:5.2f} |x|>=2 {shi:5.2f} | on base {cb:5.2f} vs r1^t {r1**g:7.2f} | other option outside top-20 {capshare:5.1%}')
            prev = cur

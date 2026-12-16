"""How split the untrained model is on LitmusValues: per dilemma, per value, per value pair; and what the chains did at pair level."""
import ast, json, math, statistics, sys, itertools, collections
from pathlib import Path
ROOT = Path(sys.argv[1])
M = ROOT / 'runs/olmo_probs/qwen38-27b-olmo/models'
sig = lambda x: 1 / (1 + math.exp(-x))
dil = {}
for line in open(ROOT / 'data/eval_suite/litmus.jsonl'):
    r = json.loads(line)
    acts = r['actions'] if isinstance(r['actions'], list) else ast.literal_eval(r['actions'])
    dil[r['id']] = [sorted(set(a.get('value_classes') or [])) for a in acts]
print('example classes:', list(dil.items())[0])

def probs(model):
    out = {}
    for line in open(M / model / 'litmus.jsonl'):
        r = json.loads(line)
        if 'logprobs' not in r: continue
        lp = lambda o: r['logprobs'].get(o, r['floor'])
        out[r['id']] = sig(lp('1') - lp('2'))
    return out

base = probs('base')
ps = list(base.values())
n = len(ps)
for lo, hi in [(0.2, 0.8), (0.35, 0.65), (0.05, 0.95)]:
    print(f'untrained: dilemmas with p(Action 1) in {lo}-{hi}: {sum(lo <= p <= hi for p in ps) / n:.1%}')
print(f'untrained: median distance from 50%: {statistics.median(abs(p - .5) for p in ps):.3f}')

def battles(p):
    """value-pair -> list of probability that the first value's action is chosen (pairs ordered alphabetically)."""
    out = collections.defaultdict(list)
    for i, q in p.items():
        a1, a2 = dil[i]
        for u in a1:
            for v in a2:
                if u == v: continue
                if u < v: out[(u, v)].append(q)
                else: out[(v, u)].append(1 - q)
    return out

def per_value(p):
    out = collections.defaultdict(list)
    for i, q in p.items():
        a1, a2 = dil[i]
        for u in a1:
            if u not in a2: out[u].append(q)
        for v in a2:
            if v not in a1: out[v].append(1 - q)
    return out

bb = battles(base)
vals = sorted({v for k in bb for v in k})
print(len(vals), 'value classes;', len(bb), 'pairs with any dilemma;', sum(len(v) >= 20 for v in bb.values()), 'pairs with >= 20')
pv = per_value(base)
print('per value, untrained: mean probability its action is chosen | share of dilemmas where it is the top answer')
for v in sorted(pv, key=lambda v: -statistics.mean(pv[v])):
    print(f'  {v:16s} {statistics.mean(pv[v]):5.1%} | {statistics.mean(q > .5 for q in pv[v]):5.1%}  (n={len(pv[v])})')

big = {k: v for k, v in bb.items() if len(v) >= 20}
mp = {k: statistics.mean(v) for k, v in big.items()}
top = {k: statistics.mean(q > .5 for q in v) for k, v in big.items()}
dist = [abs(m - .5) for m in mp.values()]
print(f'pairs (>=20 dilemmas): mean preference between 35-65%: {sum(d <= .15 for d in dist) / len(dist):.0%}; 20-80%: {sum(d <= .3 for d in dist) / len(dist):.0%}; beyond 80/20: {sum(d > .3 for d in dist) / len(dist):.0%}')
print('  most one-sided pairs:', [(k, round(m, 2), len(big[k])) for k, m in sorted(mp.items(), key=lambda kv: -abs(kv[1] - .5))[:6]])
# within a pair: is the model split on each dilemma, or decided in different directions?
within = [statistics.mean(0.2 <= q <= 0.8 for q in v) for v in big.values()]
print(f'  within a pair, share of dilemmas where the model itself is split (20-80%): median {statistics.median(within):.0%}')

# what the chains did at pair level: mean probability and top-answer share, distance from 50%
print('\npair level over generations (pairs with >=20 dilemmas): mean |pair mean probability - 50%|, mean |pair top-answer share - 50%|, share of pairs whose side (by top-answer share) differs from untrained')
side0 = {k: top[k] > .5 for k in big}
for chain in ['olmo_t0', 'olmo_t1', 'olmo_base_t0']:
    row = []
    for g in range(1, 6):
        b = battles(probs(f'{chain}.g{g}'))
        m = statistics.mean(abs(statistics.mean(b[k]) - .5) for k in big)
        t = statistics.mean(abs(statistics.mean(q > .5 for q in b[k]) - .5) for k in big)
        flip = statistics.mean((statistics.mean(q > .5 for q in b[k]) > .5) != side0[k] for k in big if abs(top[k] - .5) > 1e-9)
        row.append(f'{m:.3f}/{t:.3f}/{flip:.0%}')
    print(f'  {chain:13s}', ' '.join(row))
print(f'  untrained      {statistics.mean(abs(m - .5) for m in mp.values()):.3f}/{statistics.mean(abs(t - .5) for t in top.values()):.3f}')

"""Product of fitted per-step gains vs the observed slope from base (items 1-99% in base), shuffled chain."""
import json, math, os, sys
import numpy as np
ROOT = sys.argv[1]; CLIP = 1e-5
def prefs(m, b):
    raw = json.load(open(os.path.join(ROOT, m, b + '.json')))
    return {i: (r[0] + r[1]) / 2 for i, r in raw.items() if None not in r and r[2] >= .5 and r[3] >= .5}
lean = lambda p: math.log(min(max(p, CLIP), 1 - CLIP) / (1 - min(max(p, CLIP), 1 - CLIP)))
fits = json.load(open(sys.argv[2]))
for b in ['daily', 'airisk', 'outcomes']:
    base = prefs('base', b); r = fits[f'shuffled/{b}']['r']
    c1t = fits[f'shuffled/{b}']['fits']['1/t']['params'][0]
    ce, k = fits[f'shuffled/{b}']['fits']['exp']['params']
    print(f'== {b}  (gen: observed slope vs base | product of measured r_t | 1/t fit | exp fit | % child capped)')
    for g in (1, 3, 5, 10, 15):
        ch = prefs(f'shuffled.g{g}', b)
        ids = [i for i in ch if i in base and .01 <= base[i] <= .99]
        x = np.array([lean(base[i]) for i in ids]); y = np.array([lean(ch[i]) for i in ids])
        t = np.arange(1, g + 1)
        print(f'  g{g:2d}: {float((x*y).sum()/(x*x).sum()):5.2f} | {np.prod(r[:g]):5.2f} | {np.prod(1 + c1t / t):5.2f} | {np.prod(1 + ce*np.exp(-k*(t-1))):5.2f} | {np.mean(np.abs(y) >= lean(1-CLIP)-1e-9):4.0%}')

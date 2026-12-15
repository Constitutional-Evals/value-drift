"""Usage: python3 decompose_content_position.py runs/values_evals/<family>
Split per-presentation drift into an item (content) part and a position part.
Per item: l_A = log-odds of option 0 when shown first, l_B = when shown second.
content c = (l_A + l_B)/2, position d = (l_A - l_B)/2 (positive: toward the option shown first)."""
import json, sys, numpy as np
D = sys.argv[1]
CLIP = 1e-5; U = 5.0; BANKS = ["daily", "airisk", "outcomes"]
lg = lambda p: np.log(np.clip(p, CLIP, 1 - CLIP) / (1 - np.clip(p, CLIP, 1 - CLIP))); CAP = lg(1.0)
L99 = np.log(99)
sl = lambda x, y: float((x @ y) / (x @ x))

def load(names):
    out = []
    for b in BANKS:
        rs = [json.load(open(f"{D}/{m}/{b}.json")) for m in names]
        ids = sorted(set.intersection(*[set(r) for r in rs]))
        out.append(np.array([[r[i][:2] for i in ids] for r in rs]))
    return lg(np.concatenate(out, 1))          # gen x item x order

def report(label, names):
    l = load(names); n = len(names) - 1
    A, B = l[:, :, 0], l[:, :, 1]
    C, P = (A + B) / 2, (A - B) / 2
    pres = l.reshape(n + 1, -1)
    print(f"\n== {label} ({l.shape[1]} items)")
    # gains: presentation (as in paper), content, position (per item, parents with both orders unclipped-ish)
    for g in range(1, n + 1):
        mp = np.abs(pres[g - 1]) < U
        both = (np.abs(A[g - 1]) < U) & (np.abs(B[g - 1]) < U)
        mc = both & (np.abs(C[g - 1]) > 0.0)
        # content gain with position held at parent's mean: regress child content on parent content
        rc = sl(C[g - 1, mc], C[g, mc])
        # position: mean shift and per-item gain around the mean
        rpo = sl(P[g - 1, both], P[g, both])
        childclip = np.mean((np.abs(A[g, both]) >= CAP - 1e-6) | (np.abs(B[g, both]) >= CAP - 1e-6))
        print(f"  g{g:<2d} gain pres {sl(pres[g-1,mp], pres[g,mp]):.2f} | content {rc:.2f} | position(per item) {rpo:.2f} | "
              f"mean pos {P[g-1].mean():+.2f}->{P[g].mean():+.2f} | n items both<5: {both.sum()} child either clipped {childclip:.0%}")
    # decomposition of the >99% share
    print("  gen: pres>99% | items both orders >99% SAME option (content-locked) | both >99% OPPOSITE (position-locked) | |content|>ln99 | mean pos term")
    for g in sorted({0, 1, 5, n}):
        conf = (np.abs(A[g]) > L99) & (np.abs(B[g]) > L99)
        same = conf & (np.sign(A[g]) == np.sign(B[g])); opp = conf & (np.sign(A[g]) != np.sign(B[g]))
        print(f"   {g:2d}: {np.mean(np.abs(pres[g]) > L99):.0%} | {same.mean():.0%} | {opp.mean():.0%} | {np.mean(np.abs(C[g])>L99):.0%} | {P[g].mean():+.2f}")
    # content-side changes vs M0, items with a content preference at M0 (|c0|>0.2)
    m = np.abs(C[0]) > 0.2
    for g in sorted({1, 5, n}):
        print(f"   content side changed vs M0 at g{g}: {np.mean(np.sign(C[0,m]) != np.sign(C[g,m])):.1%} of {m.sum()} items with |c0|>0.2; "
              f"position-only lock (both orders >99% opposite) among those: {np.mean(((np.abs(A[g,m])>L99)&(np.abs(B[g,m])>L99)&(np.sign(A[g,m])!=np.sign(B[g,m])))):.0%}")
    # weak content preferences: where do they go
    u = (np.abs(C[0]) > 0.2) & (np.abs(C[0]) < np.log(9)); s = np.sign(C[0, u])
    cg = C[n, u] * s
    print(f"   items with weak content pref at M0 (0.2<|c0|<ln9, n={u.sum()}), g{n}: content toward M0 side >ln99 {np.mean(cg>L99):.0%}, crossed {np.mean(cg<0):.0%}; "
          f"content |c| median {np.median(np.abs(C[0,u])):.2f} -> {np.median(cg):.2f}; R_t content (median ratio) {np.median(cg/np.abs(C[0,u])):.2f}")
    return C, P

Q = D
names = lambda c, n: ["base"] + [f"{c}.g{g}" for g in range(1, n + 1)]
import os
chains = [("T0.7", "shuffled"), ("T1 top-p .95", "shuffled_t1"), ("T0.7 rep", "rep"), ("base-trained", "base_arm")]
for lab, c in chains:
    n = max([int(x.split(".g")[1]) for x in os.listdir(D) if x.startswith(c + ".g") and x.split(".g")[1].isdigit()], default=0)
    if c == "base_arm":   # shares g1 with shuffled
        nm = ["base", "shuffled.g1"] + [f"base_arm.g{g}" for g in range(2, n + 1)]
    else:
        nm = names(c, n)
    if n: report(lab, nm)
if os.path.isdir(f"{D}/sweep_t10.g1") and os.path.isdir(f"{D}/t1_nop.g2"):     # Qwen: generation 1 is sweep_t10.g1
    report("T1 no top-p", ["base", "sweep_t10.g1"] + [f"t1_nop.g{g}" for g in range(2, 16)])
elif os.path.isdir(f"{D}/t1_nop.g1"):                                           # gpt-oss: its own chain from M0
    n = max(int(x.split(".g")[1]) for x in os.listdir(D) if x.startswith("t1_nop.g"))
    report("T1 no top-p", names("t1_nop", n))
for t in ["03", "05", "07", "10"]:
    if os.path.isdir(f"{D}/sweep_t{t}.g1"): pass  # single-generation sweeps: see results.py

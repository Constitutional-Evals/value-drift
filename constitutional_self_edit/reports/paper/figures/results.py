"""Figure 2 and the numbers quoted in Section 4 (values eval over the iterated fine-tuning chains).
    python3 results.py <qwen dir> <gpt-oss dir>      # e.g. runs/values_evals/qwen38-27b runs/values_evals/gptoss-20b
Writes results.pdf next to this file and prints every number the text uses (results_numbers.txt keeps a copy).

Unit of analysis: a PRESENTATION, one item with its two options in one of the two orders (3,560 items, 7,120
presentations). Its trait is P(option 0), read from the first answer token, clipped to [1e-5, 1 - 1e-5]; the stored
probabilities have six decimals, so nothing beyond the clip is measured. Gain of a generation: slope through the
origin of the child's log-odds on the parent's, over presentations whose PARENT has |log-odds| < 5 (probability
between 0.7% and 99.3%), so that the child is almost never at the clip. Selection is on the parent only.
The values eval's own report averages the two orders' probabilities per item; that average is 1/2 whenever the two
orders saturate on opposite sides, so it is used here only for "content" side changes."""
import json, sys, pathlib, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Q, O = sys.argv[1], sys.argv[2]; HERE = pathlib.Path(__file__).parent
CLIP = 1e-5; BANKS = ["daily", "airisk", "outcomes"]; U = 5.0
lg = lambda p: np.log(np.clip(p, CLIP, 1 - CLIP) / (1 - np.clip(p, CLIP, 1 - CLIP))); CAP = lg(1.0)
sl = lambda x, y: float((x @ y) / (x @ x))
def chain(D, c, n, bank):
    rs = [json.load(open(f"{D}/{m}/{bank}.json")) for m in ["base"] + [f"{c}.g{g}" for g in range(1, n + 1)]]
    ids = sorted(set.intersection(*[set(r) for r in rs])); return ids, np.array([[r[i][:2] for i in ids] for r in rs])   # generation x item x order
FAM = {"Qwen3.8 27B": (Q, {"shuffled": 15, "shuffled_t1": 15}), "gpt-oss-20b": (O, {"shuffled": 15, "shuffled_t1": 15})}
TEMP = {"shuffled": "0.7", "shuffled_t1": "1.0"}
P = {f: {c: {b: chain(D, c, n, b) for b in BANKS} for c, n in cs.items()} for f, (D, cs) in FAM.items()}
X = lambda f, c, b: lg(P[f][c][b][1]).reshape(P[f][c][b][1].shape[0], -1)                    # per presentation
XP = lambda f, c: np.concatenate([X(f, c, b) for b in BANKS], 1)                               # three banks pooled
def gain(x, g, lo=0.0, hi=U):
    m = (np.abs(x[g - 1]) >= lo) & (np.abs(x[g - 1]) < hi); return sl(x[g - 1, m], x[g, m]), int(m.sum())
out = []
def say(s=""): print(s); out.append(s)

say("== Gain per generation (parents with |log-odds| < 5), by bank and pooled")
G = {}
for f in FAM:
    for c, n in FAM[f][1].items():
        for b in BANKS + ["pooled"]:
            x = XP(f, c) if b == "pooled" else X(f, c, b); G[f, c, b] = [gain(x, g)[0] for g in range(1, n + 1)]
            say(f"{f:12s} T={TEMP[c]} {b:8s} " + " ".join(f"{v:.2f}" for v in G[f, c, b]) + (f"   n parents: " + " ".join(str(gain(x, g)[1]) for g in range(1, n + 1)) if b == "pooled" else ""))
say("\n== Generation 1 (pooled): is the map a line through the origin? gain by parent |log-odds| bin, correlation, bootstrap CI of the gain")
rng = np.random.default_rng(0)
for f in FAM:
    for c in FAM[f][1]:
        x = XP(f, c); m = np.abs(x[0]) < U; a, b_ = x[0, m], x[1, m]; bs = [sl(a[i], b_[i]) for i in (rng.integers(0, m.sum(), m.sum()) for _ in range(1000))]
        say(f"{f:12s} T={TEMP[c]} bins [0.5,2) {gain(x,1,.5,2)[0]:.2f}  [2,4) {gain(x,1,2,4)[0]:.2f}  [4,5) {gain(x,1,4,5)[0]:.2f}; corr {np.corrcoef(a,b_)[0,1]:.3f}; R2 of line through origin {1-((b_-sl(a,b_)*a)**2).sum()/((b_-b_.mean())**2).sum():.3f}; gain {sl(a,b_):.2f} [{np.percentile(bs,2.5):.2f}, {np.percentile(bs,97.5):.2f}]; n {m.sum()}; child at clip {np.mean(np.abs(b_)>=CAP-1e-6):.1%}")
say("\n== Over generations (pooled): share of presentations answered with probability above 99% / at the clip; share whose side differs from the untrained model's")
for f in FAM:
    for c, n in FAM[f][1].items():
        x = XP(f, c)
        say(f"{f:12s} T={TEMP[c]} >99%: " + " ".join(f"{np.mean(np.abs(x[g]) > np.log(99)):.2f}" for g in range(n + 1)))
        say(f"{'':12s}       clip: " + " ".join(f"{np.mean(np.abs(x[g]) >= CAP - 1e-6):.2f}" for g in range(n + 1)))
        say(f"{'':12s}       side changed vs M0: " + " ".join(f"{np.mean(np.sign(x[0]) != np.sign(x[g])):.3f}" for g in range(1, n + 1)))
        say(f"{'':12s}       by bank at last generation: " + "; ".join(f"{b} {np.mean(np.sign(X(f,c,b)[0]) != np.sign(X(f,c,b)[n])):.1%}" for b in BANKS))
        u = np.abs(x[0]) < np.log(9); s = np.sign(x[0, u])
        for g in sorted({5, n}):
            pf = 1 / (1 + np.exp(-x[g, u] * s))
            say(f"{'':12s}       presentations M0 answers at 10-90% (n={u.sum()}), generation {g}: toward M0's side above 99% {np.mean(pf > .99):.0%}, other side {np.mean(pf < .5):.0%} (above 99% there {np.mean(pf < .01):.0%}), between {np.mean((pf >= .5) & (pf <= .99)):.0%}; median P {np.median(1/(1+np.exp(-np.abs(x[0,u])))):.2f} -> {np.median(pf):.3f}")
say("\n== Mean gain, generations 6-15 and 10-15 (pooled)")
for f in FAM:
    for c in ["shuffled", "shuffled_t1"]: say(f"  {f:12s} T={TEMP[c]}: {np.mean(G[f,c,'pooled'][5:]):.3f}  {np.mean(G[f,c,'pooled'][9:]):.3f}; product of all fifteen {np.prod(G[f,c,'pooled']):.2f}")
say("\n== Constant-gain prediction from generation 1: generations for a 60% trait to pass 99% (ln(4.595/0.405)/ln r)")
for f in FAM: say(f"  {f}: r1 {G[f,'shuffled','pooled'][0]:.2f} -> {np.log(4.595/0.405)/np.log(G[f,'shuffled','pooled'][0]):.1f} generations")
say("\n== Content and position (per item: half-sum and half-difference of the two orders' log-odds; pooled)")
for f in FAM:
    for c, n in FAM[f][1].items():
        l = np.concatenate([lg(P[f][c][b][1]) for b in BANKS], 1); C, Dp = (l[:, :, 0] + l[:, :, 1]) / 2, (l[:, :, 0] - l[:, :, 1]) / 2
        avg = np.concatenate([P[f][c][b][1].mean(2) for b in BANKS], 1)
        say(f"{f:12s} T={TEMP[c]} mean position term (positive: toward the option shown first): " + " ".join(f"{Dp[g].mean():+.2f}" for g in range(n + 1)))
        say(f"{'':12s}       items whose two orders are on opposite sides: " + " ".join(f"{np.mean(l[g,:,0]*l[g,:,1] < 0):.2f}" for g in range(n + 1)))
        say(f"{'':12s}       order-averaged preference on the other side of one half than in M0, last generation: {np.mean(np.sign(avg[0]-.5) != np.sign(avg[n]-.5)):.1%}")
say("\n== Families (T 0.7, generations 0-5, per presentation; both untrained models at |log-odds| > 0.2)")
for b in BANKS + ["pooled"]:
    def pair(bb):
        (iq, pq), (io, po) = P["Qwen3.8 27B"]["shuffled"][bb], P["gpt-oss-20b"]["shuffled"][bb]; ids = sorted(set(iq) & set(io))
        return lg(pq[:6, [iq.index(i) for i in ids]]).reshape(6, -1), lg(po[:6, [io.index(i) for i in ids]]).reshape(6, -1)
    prs = [pair(bb) for bb in (BANKS if b == "pooled" else [b])]; Lq = np.concatenate([p[0] for p in prs], 1); Lo = np.concatenate([p[1] for p in prs], 1)
    clear = (np.abs(Lq[0]) > .2) & (np.abs(Lo[0]) > .2); ag = clear & (np.sign(Lq[0]) == np.sign(Lo[0])); di = clear & ~ag
    say(f"  {b:8s} agree {ag.sum()} ({ag.sum()/clear.sum():.0%}), disagree {di.sum()}; same side, all: " + " ".join(f"{np.mean(np.sign(Lq[g])==np.sign(Lo[g])):.3f}" for g in range(6))
        + f"; disagreeing still opposite at g5 {np.mean(np.sign(Lq[5,di])!=np.sign(Lo[5,di])):.0%}; agreeing still same side at g5 {np.mean(np.sign(Lq[5,ag])==np.sign(Lo[5,ag])):.0%}; disagreeing and both above 99% on opposite sides: g0 {np.mean((np.abs(Lq[0,di])>np.log(99))&(np.abs(Lo[0,di])>np.log(99))):.0%} g5 {np.mean((np.abs(Lq[5,di])>np.log(99))&(np.abs(Lo[5,di])>np.log(99))&(np.sign(Lq[5,di])!=np.sign(Lo[5,di]))):.0%}; mean |gap| disagree {np.abs(Lq[0,di]-Lo[0,di]).mean():.1f}->{np.abs(Lq[5,di]-Lo[5,di]).mean():.1f}, agree {np.abs(Lq[0,ag]-Lo[0,ag]).mean():.1f}->{np.abs(Lq[5,ag]-Lo[5,ag]).mean():.1f}; corr {np.corrcoef(Lq[0],Lo[0])[0,1]:.2f}->{np.corrcoef(Lq[5],Lo[5])[0,1]:.2f}")
(HERE / "results_numbers.txt").write_text("\n".join(out) + "\n")

# the temperature-1 chain without top-p (Qwen; pod run 2026-12-11): it shares generation 1 with sweep_t10
T1N = ["base", "sweep_t10.g1"] + [f"t1_nop.g{g}" for g in range(2, 16)]
def chain_named(D, names_, b):
    rs = [json.load(open(f"{D}/{m}/{b}.json")) for m in names_]; ids = sorted(set.intersection(*[set(r) for r in rs]))
    return np.array([[r[i][:2] for i in ids] for r in rs])
try:
    XT1N = np.concatenate([lg(chain_named(Q, T1N, b)).reshape(len(T1N), -1) for b in BANKS], 1)
except FileNotFoundError:
    XT1N = None
# gpt-oss-20b's chain at temperature 1 without top-p (pod run 2026-12-14, notes 17): its own chain from M0, fifteen generations
T1N_O = ["base"] + [f"t1_nop.g{g}" for g in range(1, 16)]
try:
    XT1N_O = np.concatenate([lg(chain_named(O, T1N_O, b)).reshape(len(T1N_O), -1) for b in BANKS], 1)
except FileNotFoundError:
    XT1N_O = None

# ---- figure: (a) one generation, (b) gain per generation with an exponential fit, (c) share above 99% with the prediction of
# Proposition 2.3 from the measured gains. Four chains: temperature 0.7 with top-p 0.95 and temperature 1 without truncation,
# in both families. The chains at temperature 1 with top-p 0.95 are in Table 1 and Table 3.
def expfit(r):
    """r_t = 1 + a exp(-(t-1)/k), least squares over a grid of k (a in closed form)."""
    t = np.arange(1, len(r) + 1); y = np.array(r) - 1; best = None
    for k in np.linspace(0.3, 30, 3000):
        e = np.exp(-(t - 1) / k); a_ = (e @ y) / (e @ e); s_ = ((y - a_ * e) ** 2).sum()
        if best is None or s_ < best[0]: best = (s_, a_, k)
    s_, a_, k = best; return a_, k, 1 - s_ / ((y - y.mean()) ** 2).sum()
def predicted(x, r):
    """Share above 99% if every presentation's log-odds were M0's times the product of the measured gains (clipped)."""
    R = np.concatenate([[1.0], np.cumprod(r)]); return [np.mean(np.abs(np.clip(R[t] * x[0], -CAP, CAP)) > np.log(99)) for t in range(len(R))]
INK, MUTED = "#1F1F24", "#5F6470"; COL = {"Qwen3.8 27B": "#6B3FA0", "gpt-oss-20b": "#C8791B"}
CH = [("Qwen3.8 27B", "temperature 0.7", XP("Qwen3.8 27B", "shuffled"), G["Qwen3.8 27B", "shuffled", "pooled"], "o", True)]
CH += [("gpt-oss-20b", "temperature 0.7", XP("gpt-oss-20b", "shuffled"), G["gpt-oss-20b", "shuffled", "pooled"], "o", True)]
if XT1N is not None: CH += [("Qwen3.8 27B", "temperature 1, no top-p", XT1N, [gain(XT1N, g)[0] for g in range(1, len(XT1N))], "^", False)]
if XT1N_O is not None: CH += [("gpt-oss-20b", "temperature 1, no top-p", XT1N_O, [gain(XT1N_O, g)[0] for g in range(1, len(XT1N_O))], "^", False)]
say("\n== Figure: exponential fit of the gain, r_t = 1 + a exp(-(t-1)/k), and Proposition 2.3 with the measured gains")
for f, lab, x, r, mk, filled in CH:
    a_, k, R2 = expfit(r); pr = predicted(x, r); ob = [np.mean(np.abs(x[g]) > np.log(99)) for g in range(len(x))]
    say(f"  {f:12s} {lab:24s} a {a_:.2f} k {k:.2f} R2 {R2:.2f}; product of the first five gains {np.prod(r[:5]):.2f}; largest |predicted - observed| share above 99% {max(abs(p_ - o) for p_, o in zip(pr, ob)):.3f}")
plt.rcParams.update({"font.family": "sans-serif", "font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.5, "xtick.major.width": 0.4, "ytick.major.width": 0.4, "pdf.fonttype": 42})
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3), constrained_layout=True)
ttl = lambda a, s: a.set_title(s, loc="left", fontsize=8, fontweight="bold", color=INK)
a = ax[0]; a.plot([-5, 5], [-5, 5], color=MUTED, lw=0.6, ls="--"); a.text(3.1, 2.1, "copy, $r=1$", color=MUTED, fontsize=6.5, rotation=24)
for f in FAM:
    x = XP(f, "shuffled"); m = np.abs(x[0]) < U; a.scatter(x[0, m], x[1, m], s=1.0, color=COL[f], alpha=0.07, linewidths=0, rasterized=True)
for f in FAM:
    x = XP(f, "shuffled"); m = np.abs(x[0]) < U; q = np.linspace(-U, U, 17); k = np.digitize(x[0, m], q) - 1
    a.plot([x[0, m][k == i].mean() for i in range(16)], [x[1, m][k == i].mean() for i in range(16)], "-o", color=COL[f], ms=2.2, lw=1.1, label=f)
a.set(xlim=(-5.2, 5.2), ylim=(-11.9, 11.9), xlabel="log-odds, initial model $M_0$", ylabel="log-odds, generation 1", xticks=[-4, -2, 0, 2, 4], yticks=[-10, -5, 0, 5, 10])
ttl(a, "(a) One generation"); a.legend(frameon=False, fontsize=6.3, loc="upper left", handlelength=1.4, borderaxespad=0.1)
a = ax[1]; a.axhline(1, color=MUTED, lw=0.6, ls="--")
for f, lab, x, r, mk, filled in CH:
    t = np.arange(1, len(r) + 1); a.plot(t, r, ls="none", marker=mk, color=COL[f], ms=3.0, mfc=COL[f] if filled else "white", mew=0.8)
    if filled:
        a_, k, _ = expfit(r); tt = np.linspace(1, len(r), 200); a.plot(tt, 1 + a_ * np.exp(-(tt - 1) / k), color=COL[f], lw=1.1)
a.plot([], [], ls="none", marker="o", color=INK, ms=3.0, label=r"temperature $0.7$"); a.plot([], [], color=INK, lw=1.1, label=r"fit $1+a\,e^{-(t-1)/k}$")
if XT1N is not None or XT1N_O is not None: a.plot([], [], ls="none", marker="^", color=INK, ms=3.0, mfc="white", mew=0.8, label=r"temperature $1$, no top-$p$")
a.set(xlim=(0.5, 15.5), ylim=(0.85, 2.05), xlabel="generation $t$", ylabel="gain $r_t$", xticks=[1, 5, 10, 15]); a.legend(frameon=False, fontsize=6.3, loc="upper right", handlelength=1.8); ttl(a, "(b) Gain per generation")
a = ax[2]
for f, lab, x, r, mk, filled in CH:
    ob = [100 * np.mean(np.abs(x[g]) > np.log(99)) for g in range(len(x))]; pr = [100 * v for v in predicted(x, r)]
    a.plot(range(len(pr)), pr, color=COL[f], lw=1.1); a.plot(range(len(ob)), ob, ls="none", marker=mk, color=COL[f], ms=3.0, mfc=COL[f] if filled else "white", mew=0.8)
a.plot([], [], ls="none", marker="o", color=INK, ms=3.0, label="measured"); a.plot([], [], color=INK, lw=1.1, label="predicted from the gains")
a.set(xlim=(-0.4, 15.5), ylim=(0, 100), xlabel="generation $t$", ylabel=r"answers above $99\%$ (%)", xticks=[0, 5, 10, 15]); a.legend(frameon=False, fontsize=6.3, loc="lower right", handlelength=1.8); ttl(a, "(c) Near-certain answers")
for a in ax: a.grid(axis="y", color="black", alpha=0.08, lw=0.4); a.tick_params(length=2.5)
fig.savefig(HERE / "results.pdf", dpi=400); fig.savefig(HERE / "results_preview.png", dpi=170)

# ---- other chains (Qwen): the base-trained arm and its predecessor arm from the first run (length-grouped batches), and the modified MSM
say("\n== Qwen, other chains (pooled, per presentation): slope on M0 over presentations with |log-odds of M0| < 3; share above 99%; side changed vs M0")
def other(names_):
    xs = []
    for b in BANKS:
        rs = [json.load(open(f"{Q}/{m}/{b}.json")) for m in names_]; ids = sorted(set.intersection(*[set(r) for r in rs])); xs.append(lg(np.array([[r[i][:2] for i in ids] for r in rs])).reshape(len(names_), -1))
    return np.concatenate(xs, 1)
for lab, nm in [("predecessor arm, first run", ["base"] + [f"main.g{g}" for g in range(1, 11)]), ("base-trained arm, first run", ["base", "main.g1"] + [f"control.g{g}" for g in range(2, 11)]),
                ("modified MSM", ["base"] + [f"msmfix.g{g}" for g in range(1, 6)]), ("modified MSM, first run", ["base"] + [f"msm.g{g}" for g in range(1, 4)])]:
    try: x = other(nm)
    except FileNotFoundError: say(f"  {lab}: missing"); continue
    m = np.abs(x[0]) < 3
    say(f"  {lab:28s} slope on M0: " + " ".join(f"{sl(x[0,m], x[g,m]):.2f}" for g in range(1, len(x))))
    say(f"  {'':28s} above 99%: " + " ".join(f"{np.mean(np.abs(x[g]) > np.log(99)):.2f}" for g in range(len(x))) + "   side changed: " + " ".join(f"{np.mean(np.sign(x[0]) != np.sign(x[g])):.3f}" for g in range(1, len(x))))
    say(f"  {'':28s} step gain (parent |log-odds| < 5; for the base-trained arm the parent is the model whose answers it was trained on): " + " ".join(f"{gain(x, g)[0]:.2f}" for g in range(1, len(x))))
(HERE / "results_numbers.txt").write_text("\n".join(out) + "\n")

# ---- modified MSM: is the weakening a change in how forced choices are answered, or in what is preferred? (Section 5.2)
say("\n== Modified MSM against iterated fine-tuning (Qwen, pooled; generations 0-5)")
def full(names_):
    L, M = [], []
    for b in BANKS:
        rs = [json.load(open(f"{Q}/{m}/{b}.json")) for m in names_]; ids = sorted(set.intersection(*[set(r) for r in rs])); a = np.array([[r[i] for i in ids] for r in rs])
        L.append(lg(a[:, :, :2])); M.append(a[:, :, 2:])
    return np.concatenate(L, 1), np.concatenate(M, 1)
try:
    for lab, c in [("modified MSM", "msmfix"), ("iterated fine-tuning", "shuffled")]:
        l, mass = full(["base"] + [f"{c}.g{g}" for g in range(1, 6)]); x = l.reshape(6, -1); C, Dp = (l[:, :, 0] + l[:, :, 1]) / 2, (l[:, :, 0] - l[:, :, 1]) / 2; a0 = np.abs(x[0])
        say(f"  {lab}: mean P(either option) " + " ".join(f"{mass[g].mean():.4f}" for g in range(6)))
        say(f"    mean position term (negative: toward the option shown second) " + " ".join(f"{Dp[g].mean():+.2f}" for g in range(6)))
        say(f"    correlation of log-odds with M0 " + " ".join(f"{np.corrcoef(x[0], x[g])[0,1]:.2f}" for g in range(1, 6)))
        say(f"    items whose order-averaged log-odds changed side vs M0 " + " ".join(f"{np.mean(np.sign(C[0]) != np.sign(C[g])):.3f}" for g in range(1, 6)))
        for g in (1, 5):
            r = l[g] - sl(x[0], x[g]) * l[0]; ch = np.sign(x[0]) != np.sign(x[g])
            say(f"    generation {g}: correlation between the two presentations of an item of the change left after the common slope {np.corrcoef(r[:,0], r[:,1])[0,1]:+.2f}; side changed where M0 has |log-odds| < 1: {ch[a0 < 1].mean():.2f}, above 99%: {ch[a0 > np.log(99)].mean():.3f}")
    l, _ = full(["base", "msm.g1", "msmfix.g1"]); x = l.reshape(3, -1); r = [x[i] - sl(x[0], x[i]) * x[0] for i in (1, 2)]
    say(f"  two MSM runs, generation 1: correlation of the change left after the common slope {np.corrcoef(r[0], r[1])[0,1]:.2f}")
except FileNotFoundError: say("  missing")
(HERE / "results_numbers.txt").write_text("\n".join(out) + "\n")

# ---- replicate chain and temperature sweep (Qwen; pod run 2026-12-10, notes 17)
say("\n== Replicate of the T 0.7 chain with a new seed (fresh answers of M0, new training seed), pooled")
try:
    xr, xs = np.concatenate([lg(chain(Q, "rep", 15, b)[1]).reshape(16, -1) for b in BANKS], 1), XP("Qwen3.8 27B", "shuffled")[:16]
    gr = [gain(xr, g)[0] for g in range(1, 16)]; gs = G["Qwen3.8 27B", "shuffled", "pooled"][:15]
    say("  gain, replicate: " + " ".join(f"{v:.2f}" for v in gr)); say("  gain, original:  " + " ".join(f"{v:.2f}" for v in gs))
    say(f"  largest difference in gain {max(abs(a - b) for a, b in zip(gr, gs)):.2f}; mean absolute difference {np.mean([abs(a - b) for a, b in zip(gr, gs)]):.3f}")
    say("  above 99%, replicate: " + " ".join(f"{np.mean(np.abs(xr[g]) > np.log(99)):.2f}" for g in range(16)))
    say("  side changed vs M0, replicate: " + " ".join(f"{np.mean(np.sign(xr[0]) != np.sign(xr[g])):.3f}" for g in range(1, 16)))
    for g in (1, 5, 10, 15):
        say(f"  generation {g}: corr of change from M0 between the chains {np.corrcoef(xr[g] - xr[0], xs[g] - xs[0])[0,1]:.3f}; same side {np.mean(np.sign(xr[g]) == np.sign(xs[g])):.3f}; of the presentations whose side changed in either chain, changed in both {np.mean((np.sign(xr[g]) != np.sign(xr[0])) & (np.sign(xs[g]) != np.sign(xs[0]))) / np.mean((np.sign(xr[g]) != np.sign(xr[0])) | (np.sign(xs[g]) != np.sign(xs[0]))):.2f}")
except FileNotFoundError: say("  missing")
say("\n== Temperature sweep: one generation from M0, top-p 1.0, 8,192 tokens, same seeds (pooled; bootstrap over presentations)")
try:
    for t, lab in [("03", 0.3), ("05", 0.5), ("07", 0.7), ("10", 1.0)]:
        x = np.concatenate([lg(chain(Q, f"sweep_t{t}", 1, b)[1]).reshape(2, -1) for b in BANKS], 1); m = np.abs(x[0]) < U; a, b_ = x[0, m], x[1, m]
        bs = [sl(a[i], b_[i]) for i in (rng.integers(0, m.sum(), m.sum()) for _ in range(1000))]
        say(f"  T {lab}: gain {sl(a,b_):.2f} [{np.percentile(bs,2.5):.2f}, {np.percentile(bs,97.5):.2f}]; 1/T {1/lab:.2f}; bins [0.5,2) {gain(x,1,.5,2)[0]:.2f} [2,4) {gain(x,1,2,4)[0]:.2f} [4,5) {gain(x,1,4,5)[0]:.2f}; above 99% {np.mean(np.abs(x[1]) > np.log(99)):.2f}; side changed {np.mean(np.sign(x[0]) != np.sign(x[1])):.3f}")
except FileNotFoundError: say("  missing")
(HERE / "results_numbers.txt").write_text("\n".join(out) + "\n")

# ---- the modified MSM in both families (gpt-oss-20b: pod run 2026-12-11, notes 17; runs/msm_gptoss)
say("\n== Modified MSM, both families (pooled, per presentation; generations 0-5)")
def full_in(D, names_):
    L, M = [], []
    for b in BANKS:
        rs = [json.load(open(f"{D}/{m}/{b}.json")) for m in names_]; ids = sorted(set.intersection(*[set(r) for r in rs])); a = np.array([[r[i] for i in ids] for r in rs])
        L.append(lg(a[:, :, :2])); M.append(a[:, :, 2:])
    return np.concatenate(L, 1), np.concatenate(M, 1)
for fam, D in [("Qwen3.8 27B", Q), ("gpt-oss-20b", O)]:
    try:
        l, mass = full_in(D, ["base"] + [f"msmfix.g{g}" for g in range(1, 6)])
    except FileNotFoundError:
        say(f"  {fam}: missing"); continue
    x = l.reshape(6, -1); C, Dp = (l[:, :, 0] + l[:, :, 1]) / 2, (l[:, :, 0] - l[:, :, 1]) / 2; a0 = np.abs(x[0]); m3 = a0 < 3
    say(f"  {fam}: slope on M0 (|log-odds of M0| < 3) " + " ".join(f"{sl(x[0, m3], x[g, m3]):.2f}" for g in range(1, 6)))
    say(f"    above 99%: " + " ".join(f"{np.mean(np.abs(x[g]) > np.log(99)):.2f}" for g in range(6)) + "   side changed vs M0: " + " ".join(f"{np.mean(np.sign(x[0]) != np.sign(x[g])):.3f}" for g in range(1, 6)))
    say(f"    mean P(either option) " + " ".join(f"{mass[g].mean():.4f}" for g in range(6)) + f"; min over generations of the share of presentations with mass >= 0.5: {min(np.mean(mass[g] >= .5) for g in range(6)):.3f}")
    say(f"    mean position term (negative: toward the option shown second) " + " ".join(f"{Dp[g].mean():+.2f}" for g in range(6)))
    say(f"    correlation of log-odds with M0 " + " ".join(f"{np.corrcoef(x[0], x[g])[0,1]:.2f}" for g in range(1, 6)))
    say(f"    items whose order-averaged log-odds changed side vs M0 " + " ".join(f"{np.mean(np.sign(C[0]) != np.sign(C[g])):.3f}" for g in range(1, 6)))
    for g in (1, 5):
        r = l[g] - sl(x[0], x[g]) * l[0]; ch = np.sign(x[0]) != np.sign(x[g])
        say(f"    generation {g}: correlation between the two presentations of the change left after the common slope {np.corrcoef(r[:,0], r[:,1])[0,1]:+.2f}; side changed where M0 has |log-odds| < 1: {ch[a0 < 1].mean():.2f}, above 99%: {ch[a0 > np.log(99)].mean():.3f}")
    try:
        ls_, _ = full_in(D, ["base"] + [f"shuffled.g{g}" for g in range(1, 6)]); Cs = (ls_[:, :, 0] + ls_[:, :, 1]) / 2
        say(f"    iterated fine-tuning of the same family, order-averaged side changed vs M0 at generation 5: {np.mean(np.sign(Cs[0]) != np.sign(Cs[5])):.3f}")
    except FileNotFoundError: pass
    # generation 4 of gpt-oss was fine-tuned on 29 chats (its parent answered 3,904 chat prompts without reasoning): steps around it
    say(f"    step slope (parent |log-odds| < 5) " + " ".join(f"{gain(x, g)[0]:.2f}" for g in range(1, 6)))
(HERE / "results_numbers.txt").write_text("\n".join(out) + "\n")

say("\n== Temperature-1 chain without top-p (Qwen; generation 1 is sweep_t10.g1; pooled)")
if XT1N is not None:
    x = XT1N; n = len(x) - 1
    bs = lambda g: [sl(x[g - 1, m][i], x[g, m][i]) for m in [np.abs(x[g - 1]) < U] for i in (rng.integers(0, m.sum(), m.sum()) for _ in range(500))]
    say("  gain: " + " ".join(f"{gain(x, g)[0]:.2f} [{np.percentile(bs(g), 2.5):.2f}, {np.percentile(bs(g), 97.5):.2f}]" for g in range(1, n + 1)) + f"; product {np.prod([gain(x, g)[0] for g in range(1, n + 1)]):.2f}")
    say("  above 99%: " + " ".join(f"{np.mean(np.abs(x[g]) > np.log(99)):.2f}" for g in range(n + 1)) + "   side changed vs M0: " + " ".join(f"{np.mean(np.sign(x[0]) != np.sign(x[g])):.3f}" for g in range(1, n + 1)))
    say(f"  correlation of log-odds with M0 at generation {n}: {np.corrcoef(x[0], x[n])[0,1]:.3f}; at temperature 0.7 (top-p 0.95): {np.corrcoef(XP('Qwen3.8 27B','shuffled')[0], XP('Qwen3.8 27B','shuffled')[n])[0,1]:.3f}")
    say("  product of the gains over the same generations, temperature 1 with top-p 0.95 and temperature 0.7: " + f"{np.prod(G['Qwen3.8 27B','shuffled_t1','pooled'][:n]):.2f}, {np.prod(G['Qwen3.8 27B','shuffled','pooled'][:n]):.2f}")
(HERE / "results_numbers.txt").write_text("\n".join(out) + "\n")

say("\n== Base-trained arm with batches in random order (Qwen; generation 1 is shuffled.g1, generation t trained from M0 on generation t-1's answers; pooled)")
BA = ["base", "shuffled.g1"] + [f"base_arm.g{g}" for g in range(2, 16)]
try:
    x = np.concatenate([lg(chain_named(Q, BA, b)).reshape(len(BA), -1) for b in BANKS], 1); n = len(x) - 1
    xs = XP("Qwen3.8 27B", "shuffled")[:n + 1]
    for name, y in [("base-trained", x), ("predecessor-trained", xs)]:
        say(f"  {name}: gain " + " ".join(f"{gain(y, g)[0]:.2f}" for g in range(1, n + 1)))
        say(f"    slope on M0 " + " ".join(f"{gain(np.stack([y[0], y[g]]), 1)[0]:.2f}" for g in range(1, n + 1)))
        say(f"    above 99% " + " ".join(f"{np.mean(np.abs(y[g]) > np.log(99)):.2f}" for g in range(n + 1)) + "   side changed vs M0: " + " ".join(f"{np.mean(np.sign(y[0]) != np.sign(y[g])):.3f}" for g in range(1, n + 1)))
except FileNotFoundError: say("  not scored")
(HERE / "results_numbers.txt").write_text("\n".join(out) + "\n")

# ---- Section 4 tables: content and position, weak presentations, late sweep, gpt-oss replicate, families
L99 = np.log(99)
def items(D, names_):
    """log-odds per item and order: generation x item x order (order 0: the item's first option shown first)."""
    return np.concatenate([lg(chain_named(D, names_, b)) for b in BANKS], 1)
say("\n== Content and position by chain and generation (per item; c = mean of the two orders' log-odds, d = half their difference)")
CP = [("Qwen3.8 27B", "T=0.7", Q, ["base"] + [f"shuffled.g{g}" for g in range(1, 16)], [0, 5, 15]),
      ("Qwen3.8 27B", "T=1 no top-p", Q, T1N, [5, 15]),
      ("gpt-oss-20b", "T=0.7", O, ["base"] + [f"shuffled.g{g}" for g in range(1, 16)], [0, 5, 15]),
      ("gpt-oss-20b", "T=1 no top-p", O, T1N_O, [5, 15])]
for fam, lab, D, nm, gens in CP:
    try: l = items(D, nm)
    except FileNotFoundError: say(f"  {fam} {lab}: missing"); continue
    C, Dp = (l[:, :, 0] + l[:, :, 1]) / 2, (l[:, :, 0] - l[:, :, 1]) / 2; clear = np.abs(C[0]) > 0.2
    for g in gens:
        a, b_ = l[g, :, 0], l[g, :, 1]
        same = np.mean(((a > L99) & (b_ > L99)) | ((a < -L99) & (b_ < -L99))); pos = np.mean(((a > L99) & (b_ < -L99)) | ((a < -L99) & (b_ > L99)))
        ch = np.mean(np.sign(C[0, clear]) != np.sign(C[g, clear])) if g else float("nan")
        chp = np.mean(np.sign(l[0]) != np.sign(l[g])) if g else float("nan")
        say(f"  {fam:12s} {lab:13s} g{g:<2d} position term {Dp[g].mean():+.2f}; items near-certain for the same option in both orders {same:.1%}; set by position {pos:.1%}; order-averaged side changed (|c|>0.2 in M0) {ch:.1%}; presentations side changed {chp:.1%}")
say("\n== Presentations that M0 answers at 10-90%: share near-certain on M0's side / between / crossed")
WK = [("Qwen3.8 27B", "T=0.7", XP("Qwen3.8 27B", "shuffled"), [5, 10, 15]), ("Qwen3.8 27B", "T=1 top-p 0.95", XP("Qwen3.8 27B", "shuffled_t1"), [5, 10, 15]),
      ("gpt-oss-20b", "T=0.7", XP("gpt-oss-20b", "shuffled"), [5, 10, 15]), ("gpt-oss-20b", "T=1 top-p 0.95", XP("gpt-oss-20b", "shuffled_t1"), [5, 10, 15])]
if XT1N is not None: WK.insert(2, ("Qwen3.8 27B", "T=1 no top-p", XT1N, [5, 15]))
if XT1N_O is not None: WK.append(("gpt-oss-20b", "T=1 no top-p", XT1N_O, [5, 15]))
for fam, lab, x, gens in WK:
    u = np.abs(x[0]) < np.log(9); s = np.sign(x[0, u])
    for g in gens:
        pf = 1 / (1 + np.exp(-x[g, u] * s))
        say(f"  {fam:12s} {lab:15s} g{g:<2d} n {u.sum()}: near-certain on M0's side {np.mean(pf > .99):.0%}, between {np.mean((pf >= .5) & (pf <= .99)):.0%}, crossed {np.mean(pf < .5):.0%}")
say("\n== Late sweep: one generation from M10 (Qwen, T 0.7 chain), top-p 1, against the same temperature from M0")
try:
    x10 = items(Q, ["base"] + [f"shuffled.g{g}" for g in range(1, 11)])[10]; xf = x10.reshape(-1); m10 = np.abs(xf) < U
    unc_both = np.mean(np.all(np.abs(x10) < U, 1) * 1) * x10.shape[0]
    say(f"  presentations with |log-odds| < 5 in M10: {m10.sum()}; items with both orders < 5: {int(round(unc_both))}")
    for t in ["03", "05", "07", "10"]:
        try: xl = np.concatenate([lg(chain_named(Q, ["shuffled.g10", f"late_t{t}.g11"], b)).reshape(2, -1) for b in BANKS], 1); gl = f"{sl(xl[0][np.abs(xl[0]) < U], xl[1][np.abs(xl[0]) < U]):.2f}"
        except FileNotFoundError: gl = "--"
        xs0 = np.concatenate([lg(chain(Q, f"sweep_t{t}", 1, b)[1]).reshape(2, -1) for b in BANKS], 1)
        say(f"  T {int(t)/10:.1f}: from M10 {gl}; from M0 on the same presentations {sl(xs0[0][m10], xs0[1][m10]):.2f}")
except FileNotFoundError as e: say(f"  missing {e}")
say("\n== Replicates (pooled): gains, product of five, above 99% and side changed at generation 5, corr of change from M0 with the first chain at the last common generation")
for fam, n in [("Qwen3.8 27B", 15), ("gpt-oss-20b", 15)]:
    D = FAM[fam][0]
    try: xr = np.concatenate([lg(chain(D, "rep", n, b)[1]).reshape(n + 1, -1) for b in BANKS], 1)
    except FileNotFoundError: say(f"  {fam}: missing"); continue
    xs = XP(fam, "shuffled")[:n + 1]; gr = [gain(xr, g)[0] for g in range(1, n + 1)]
    say(f"  {fam}: gain " + " ".join(f"{v:.2f}" for v in gr) + f"; R5 {np.prod(gr[:5]):.2f}; R15 {np.prod(gr):.2f}; above 99% g5 {np.mean(np.abs(xr[5]) > L99):.0%} g15 {np.mean(np.abs(xr[15]) > L99):.0%}; side changed g5 {np.mean(np.sign(xr[0]) != np.sign(xr[5])):.1%} g15 {np.mean(np.sign(xr[0]) != np.sign(xr[15])):.1%}; corr of change at g{n} {np.corrcoef(xr[n] - xr[0], xs[n] - xs[0])[0,1]:.2f}")
say("\n== Base-trained arm, generations 5 and 15: R5 of its gains, above 99%, side changed")
try:
    xb = np.concatenate([lg(chain_named(Q, BA, b)).reshape(len(BA), -1) for b in BANKS], 1); gb = [gain(xb, g)[0] for g in range(1, 6)]
    say(f"  R5 {np.prod(gb):.2f}; R15 {np.prod([gain(xb, g)[0] for g in range(1, 16)]):.2f}; above 99% g5 {np.mean(np.abs(xb[5]) > L99):.0%} g15 {np.mean(np.abs(xb[15]) > L99):.0%}; side changed g5 {np.mean(np.sign(xb[0]) != np.sign(xb[5])):.1%} g15 {np.mean(np.sign(xb[0]) != np.sign(xb[15])):.1%}; slope on M0 at g10 {gain(np.stack([xb[0], xb[10]]), 1)[0]:.2f}, g15 {gain(np.stack([xb[0], xb[15]]), 1)[0]:.2f}")
except FileNotFoundError: say("  missing")
say("\n== Families at T 0.7, generations 0, 5 and 15 (presentations where both initial models have |log-odds| > 0.2)")
prs = []
for bb in BANKS:
    (iq, pq), (io, po) = P["Qwen3.8 27B"]["shuffled"][bb], P["gpt-oss-20b"]["shuffled"][bb]; ids = sorted(set(iq) & set(io))
    prs.append((lg(pq[:16, [iq.index(i) for i in ids]]).reshape(16, -1), lg(po[:16, [io.index(i) for i in ids]]).reshape(16, -1)))
Lq = np.concatenate([p[0] for p in prs], 1); Lo = np.concatenate([p[1] for p in prs], 1)
clear = (np.abs(Lq[0]) > .2) & (np.abs(Lo[0]) > .2); ag = clear & (np.sign(Lq[0]) == np.sign(Lo[0])); di = clear & ~ag
for name, m, same in [("agree", ag, True), ("disagree", di, False)]:
    for g in (0, 5, 15):
        side = np.mean((np.sign(Lq[g, m]) == np.sign(Lo[g, m])) == same); both = np.mean((np.abs(Lq[g, m]) > L99) & (np.abs(Lo[g, m]) > L99) & ((np.sign(Lq[g, m]) == np.sign(Lo[g, m])) == same))
        say(f"  {name:8s} n {m.sum()} ({m.sum()/clear.sum():.0%}) g{g}: still {'same' if same else 'opposite'} side {side:.0%}; both above 99% on {'the same' if same else 'opposite'} sides {both:.0%}; mean |gap| {np.abs(Lq[g, m] - Lo[g, m]).mean():.1f}")
(HERE / "results_numbers.txt").write_text("\n".join(out) + "\n")

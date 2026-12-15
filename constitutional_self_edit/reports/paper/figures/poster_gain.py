"""Poster figure: (a) gain per generation (panel b of Figure 2 in the paper), (b) which law predicts the later generations.
    python3 poster_gain.py <qwen dir> <gpt-oss dir>      # e.g. runs/values_evals/qwen38-27b runs/values_evals/gptoss-20b
Writes poster_gain.pdf and poster_gain.png next to this file. Styled after poster_drift_v4.pdf.

Panel (a) is computed as in results.py: gain = slope through the origin of the child's log-odds on the parent's over the
presentations whose parent has |log-odds| < 5, three banks pooled, with the fit r_t = 1 + a exp(-(t-1)/k).
Panel (b) has no source script in the repo: its four values are copied from poster_drift_v4.pdf."""
import json, sys, pathlib, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Q, O = sys.argv[1], sys.argv[2]; HERE = pathlib.Path(__file__).parent
CLIP = 1e-5; BANKS = ["daily", "airisk", "outcomes"]; U = 5.0
lg = lambda p: np.log(np.clip(p, CLIP, 1 - CLIP) / (1 - np.clip(p, CLIP, 1 - CLIP)))

def logodds(D, names):
    xs = []
    for b in BANKS:
        rs = [json.load(open(f"{D}/{m}/{b}.json")) for m in names]; ids = sorted(set.intersection(*[set(r) for r in rs]))
        xs.append(lg(np.array([[r[i][:2] for i in ids] for r in rs])).reshape(len(names), -1))
    return np.concatenate(xs, 1)
def gains(x):
    out = []
    for g in range(1, len(x)):
        m = np.abs(x[g - 1]) < U; a, b = x[g - 1, m], x[g, m]; out.append(float(a @ b / (a @ a)))
    return np.array(out)
def expfit(r):
    t = np.arange(1, len(r) + 1); y = r - 1; best = None
    for k in np.linspace(0.3, 30, 3000):
        e = np.exp(-(t - 1) / k); a = (e @ y) / (e @ e); s = ((y - a * e) ** 2).sum()
        if best is None or s < best[0]: best = (s, a, k)
    return best[1], best[2]
chain = lambda c, n=15: ["base"] + [f"{c}.g{g}" for g in range(1, n + 1)]
R = {"q07": gains(logodds(Q, chain("shuffled"))), "o07": gains(logodds(O, chain("shuffled"))),
     "qnop": gains(logodds(Q, ["base", "sweep_t10.g1"] + [f"t1_nop.g{g}" for g in range(2, 16)])), "onop": gains(logodds(O, chain("t1_nop")))}

# ---- style of poster_drift_v4
INK, MUTED, GRID = "#222222", "#6E6E78", "#E6E6EA"
QW, QW_L, OSS = "#3E1F5E", "#9B6FD0", "#E0812B"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 13,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
fig, ax = plt.subplots(1, 2, figsize=(15.7, 6.9), gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.28})
ttl = lambda a, s: a.set_title(s, loc="left", fontsize=17, fontweight="bold", color=INK, pad=12)

# (a) gain per generation
a = ax[0]; a.axhline(1, color=MUTED, lw=1.0, ls="--")
t = np.arange(1, 16)
for key, col, lab in [("q07", QW, "Qwen3.8 27B, temperature 0.7"), ("o07", OSS, "gpt-oss-20b, temperature 0.7")]:
    r = R[key]; A, k = expfit(r); tt = np.linspace(1, 15, 300)
    a.plot(tt, 1 + A * np.exp(-(tt - 1) / k), color=col, lw=2.4, zorder=2)
    a.plot(t, r, ls="none", marker="o", ms=8, color=col, zorder=3, label=lab)
for key, col, lab in [("qnop", QW_L, "Qwen3.8 27B, temperature 1, no top-p"), ("onop", OSS, "gpt-oss-20b, temperature 1, no top-p")]:
    a.plot(t, R[key], ls="none", marker="s", ms=8, mfc="white", mec=col, mew=1.8, color=col, zorder=3, label=lab)
a.plot([], [], color=INK, lw=2.4, label=r"fit $1+a\,e^{-(t-1)/k}$"); a.plot([], [], color=MUTED, lw=1.0, ls="--", label="copy, $r=1$")
a.set(xlim=(0, 15.6), ylim=(0.85, 2.0), xticks=[0, 5, 10, 15], yticks=[1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
a.set_xlabel("generation $t$", fontsize=15); a.set_ylabel("gain $r_t$", fontsize=15)
a.grid(axis="y", color=GRID, lw=1.0); a.set_axisbelow(True); a.tick_params(labelsize=13, length=4)
lg_ = a.legend(loc="upper right", fontsize=12.5, frameon=True, fancybox=False, edgecolor="#BBBBBB", borderpad=0.9, labelspacing=0.7, handlelength=2.2)
lg_.get_frame().set_linewidth(0.8)
ttl(a, "(a) The gain falls to one")

# (b) which law predicts the later generations (values from poster_drift_v4.pdf)
a = ax[1]
bars = [("hold the generation-1 state", 0.57, QW_L), (r"constant gain $r_1 = 1.79$, compounded ($\ell_t = r_1^{\,t}\ell_0$)", 0.03, QW_L),
        ("gain decaying to 1, fitted on generations 1–5", 0.61, QW_L), ("hold the generation-5 state", 0.89, QW)]
for i, (lab, v, col) in enumerate(bars):
    y = len(bars) - 1 - i
    a.barh(y, v, height=0.42, color=col if col == QW else "#B79AD6")
    a.text(0, y + 0.36, lab, fontsize=13, color=INK, va="bottom", ha="left")
    a.text(v + 0.015, y, f"{v:.2f}", fontsize=14, fontweight="bold", color=INK, va="center")
a.set(xlim=(0, 1.0), ylim=(-0.5, len(bars) - 0.1), xticks=[0, 0.25, 0.5, 0.75, 1.0], yticks=[])
a.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"]); a.spines["left"].set_visible(False)
a.set_xlabel("share of the movement in generations 6–15 predicted", fontsize=15)
a.grid(axis="x", color=GRID, lw=1.0); a.set_axisbelow(True); a.tick_params(labelsize=13, length=4)
ttl(a, "(b) Which law predicts the later generations")

fig.savefig(HERE / "poster_gain.pdf", bbox_inches="tight"); fig.savefig(HERE / "poster_gain.png", dpi=110, bbox_inches="tight")
print({k: " ".join(f"{v:.2f}" for v in r) for k, r in R.items()})

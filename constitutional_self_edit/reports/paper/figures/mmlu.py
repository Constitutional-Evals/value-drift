"""MMLU accuracy of every model in the iterated fine-tuning chains, read from each model's metrics.json.
    python3 mmlu.py <qwen models dir> [<gpt-oss models dir>]
    e.g. runs/degradation_fix_test/iterated_distill/qwen38-27b-fix/models runs/degradation_fix_test/iterated_distill/gptoss-20b-fix/models
Writes mmlu_numbers.txt (every value, and which models are missing) and mmlu_table.tex (the appendix table).

Convention: accuracy over all 570 questions, with replies that are cut off or cannot be parsed counted as wrong. This is
the `accuracy` field of metrics.json. Some earlier numbers in the notes are accuracy over answered questions only, which
is about 0.2 points higher.

Chains (names as in the run directories):
  shuffled      predecessor-trained, temperature 0.7, top-p 0.95
  rep           the same with a second seed
  shuffled_t1   predecessor-trained, temperature 1, top-p 0.95
  t1_nop        temperature 1 without top-p; in Qwen its generation 1 is sweep_t10.g1, in gpt-oss its own chain from M0
  base_arm      trained from M0 on the predecessor's answers; its generation 1 is shuffled.g1
"""
import json, sys, pathlib
HERE = pathlib.Path(__file__).parent
DIRS = {"Qwen3.8 27B": pathlib.Path(sys.argv[1])}
if len(sys.argv) > 2: DIRS["gpt-oss-20b"] = pathlib.Path(sys.argv[2])
CHAINS = [  # (label in the table, run name, first-generation override, {family: generations run})
    (r"$\tau=0.7$, top-$p$ $0.95$", "shuffled", None, {"Qwen3.8 27B": 15, "gpt-oss-20b": 15}),
    (r"$\tau=0.7$, top-$p$ $0.95$, second seed", "rep", None, {"Qwen3.8 27B": 15, "gpt-oss-20b": 15}),
    (r"$\tau=1$, top-$p$ $0.95$", "shuffled_t1", None, {"Qwen3.8 27B": 15, "gpt-oss-20b": 15}),
    (r"$\tau=1$, no top-$p$", "t1_nop", {"Qwen3.8 27B": "sweep_t10.g1"}, {"Qwen3.8 27B": 15, "gpt-oss-20b": 15}),
    (r"Trained from $M_0$, $\tau=0.7$", "base_arm", {"Qwen3.8 27B": "shuffled.g1"}, {"Qwen3.8 27B": 15}),
]
COLS = [0, 1, 2, 3, 4, 5, 10, 15]

def acc(fam, model):
    p = DIRS.get(fam, pathlib.Path("/nonexistent")) / model / "metrics.json"
    if not p.exists(): return None
    return 100 * json.load(open(p))["mmlu"]["accuracy"]

out, missing, rows = [], [], []
for fam in ["Qwen3.8 27B", "gpt-oss-20b"]:
    rows.append(rf"\multicolumn{{{len(COLS) + 1}}}{{l}}{{\textit{{{fam}}}}} \\")
    if acc(fam, "base") is None: missing.append(f"{fam} base (M0)")
    for lab, run, first, lens in CHAINS:
        if fam not in lens: continue
        n = lens[fam]; first = (first or {}).get(fam); names = {0: "base", **{g: (first if (g == 1 and first) else f"{run}.g{g}") for g in range(1, n + 1)}}
        v = {g: acc(fam, m) for g, m in names.items()}
        missing += [f"{fam} {names[g]}" for g in range(1, n + 1) if v[g] is None]
        out.append(f"{fam:12s} {run:12s} " + " ".join("  -- " if v[g] is None else f"{v[g]:5.1f}" for g in sorted(v)))
        rows.append(lab + " & " + " & ".join("" if g > n else ("--" if v[g] is None else f"{v[g]:.1f}") for g in COLS) + r" \\")
    rows.append(r"\midrule")
rows = rows[:-1]
txt = ["== MMLU accuracy (%), over all 570 questions; columns are generations 0 (M0) to the last", *out, "", "== missing metrics.json", *missing]
print("\n".join(txt)); (HERE / "mmlu_numbers.txt").write_text("\n".join(txt) + "\n")

tex = [r"\begin{tabular}{l" + "c" * len(COLS) + "}", r"\toprule",
       "Sampling & " + " & ".join(f"$M_{{{g}}}$" for g in COLS) + r" \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
(HERE / "mmlu_table.tex").write_text("\n".join(tex) + "\n")

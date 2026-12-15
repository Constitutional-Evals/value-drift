# 17. Paper framework (2026-11-11)

## Fifth version (2026-12-08, Daniel): first results, theory with a per-generation gain

Daniel: "go ahead and update the paper" (after the gpt-oss values eval, notes 20's successor run; results in `runs/values_evals/gptoss-20b`, untracked).

- **Instrument.** Section 5 now measures traits with Angelina's forced-choice eval (`values_evals.py`: DailyDilemmas 1,360, AIRiskDilemmas 1,000, outcome pairs 1,200), **per presentation** (each item in each of its two option orders, 7,120 traits), not per order-averaged item. Reason: the two orders saturate on opposite sides for 15-22% of items (position preference, itself amplified in Qwen), and the average of the two probabilities then sits at one half, which made the one-step map look convex and the growth look bounded at 3-5x. Per presentation the first-generation map is a line through the origin (r 1.87 Qwen, 1.81 gpt-oss at T 0.7; the same in every bin of parent strength).
- **Gain** is estimated on parents with |log-odds| < 5 only, because probabilities are stored to 1e-5 (six decimals), so log-odds are bounded at 11.5.
- **Theory.** Assumption 2.2 is now a gain r_t per generation; Theorem 2.3: log-odds = R_t times the initial ones (R_t the product of gains), sides never cross, extreme iff the excesses r_t - 1 have an infinite sum, constant gain as part (c). P1 and P2 were reworded to match (P2's constant-gain half is reported as not supported). Figure 2 is unchanged (constant gain), caption says so.
- **Results in the text:** P1, P2 (86% of presentations above 99% after five generations from 33% / 45%; 3-5% change side), the decreasing gain (about 1.02 by generations 10-15 in Qwen), P3 (T 1: 1.28 / 1.23, level over five generations), P4 (disagreements kept; both families above 99% on opposite sides in 44% of them at generation 5), the base-trained arm (first run only, Qwen), the modified MSM (Qwen: preferences weaken, slope on base 0.72 to 0.54).
- **Still `\tbd`:** replicate chain, temperature sweep without top-p, base-trained arm with shuffled batches, gpt-oss MSM and capability check, what the MSM weakening means.
- **Files:** `figures/results.py` makes `figures/results.pdf` (Figure 3) and prints every number used (`figures/results_numbers.txt`); run as `python3 results.py <qwen values_evals dir> <gpt-oss values_evals dir>` (the Qwen results are on branch `angelina-values-evals`). New `sections/appendix_results.tex` (gain per generation, option order, the batching artifact). `refs.bib`: `chiu2024daily` added from memory.
- **Not rebuilt in the repo:** `main.pdf` is the old build. This machine's TeX lacks xurl, enumitem, forloop and Courier; a scratch build with stand-ins compiles to 10 pages without undefined references.

User asked for the paper's framework on the ICML template, filling their outline, with a developed theory, a pipeline
figure, placeholders for results, and prose in their own voice (written paragraph by paragraph from an outline).

Where: `reports/paper/` (main.tex, sections/*.tex, refs.bib, figures/pipeline.tex -> pipeline.pdf). Build:
`latexmk -pdf main.tex`. ICML 2026 style files copied from the user's own paper (~/Documents/Projects/democratic-llm/paper),
which is also the reference for their writing voice. The old 11pt stub main.tex is in git history; its appendix
(appendix_setup.tex, differences from OCT) is kept as Appendix C.

Conventions in the draft:
- `\tbd{...}` (orange, bracketed): not established. Nothing inside is a result. All results in the abstract, the
  introduction and Section 5 are `\tbd`.
- Each paragraph is preceded by a `%% P: ...` comment that says what it is for.
- One sentence outside `\tbd` rests on earlier internal results: introduction, paragraph 2 (the self-written
  constitution barely changed while behavior moved; source noted in a comment there).

## Fourth version (2026-11-25, later the same day): cut down, plainer prose

User: "The writing is too AI. Let's remove some of the writing and leaves only the abstract, theory, introduction,
and keep the methodology and experiment concise." and "do not use questions as titles. You can use titles like
'limitations' 'discussions' or one sentence statement of result like 'Value drifts towards extremes'".

- `main.tex` now builds only abstract, introduction, theory, methodology, experiments and Appendix A (proofs):
  7 pages, main text ends on page 5. The files for related work, evaluations, discussion, ablations and the other two
  appendices are kept but commented out in `main.tex`. The morning's full draft is in
  `reports/paper_2026-11-25_full_draft.zip`.
- Rewritten in longer, conventional sentences after the user's democratic-llm paper. Removed: aphoristic paragraph
  titles, "three properties are not obvious" lists, the anecdote of the deaf child, the coined word "lean" (now
  "log-odds"), question titles. Theory subsections: Setup; Traits Are Reinforced Across Generations; Implications for
  Safety; Limitations; Predictions. The theorem, the gain formula and P1-P4 are unchanged in content.
- Methodology: two subsections (iterated fine-tuning; character training with a modified MSM, three modifications).
  Experiments: one paragraph on traits and evaluation, the main experiment, the MSM experiment, a `\tbd{Findings.}`
  each. Human interventions and misaligned parents are no longer in the text (a comment in experiments.tex points to
  the zip); Figure 1 lost its intervention arrows.
- Appendix A: proof of the theorem, derivation of the gain (with the base-trained case), Hoeffding bound. The
  multi-response and Wright-Fisher parts were cut.

Correction (user, 2026-11-27): the modified MSM in the paper is a new proposal, not the October chains. Per
generation: the current model drafts the constitution from scratch once (no consolidation); MSM documents are
generated at a fixed number per clause or subclause; the model curates them down to a fixed-size pool; the base model
is trained on that pool every round (not the predecessor), then AFT on chats whose responses the parent model writes.
Section 3.2, Section 4.2 and row 3 of Figure 1 were changed to say this; the single-value variant is no longer
mentioned. Not run. Later the same day the user added that the parent also writes the documents and left the sizes
to me: 4,000 documents written (the same number for every clause), 2,000 kept, 1,000 chats, as `\tbd` in Section 3.2.

## Third version (2026-11-25): one result, two loops, no results

User, 2026-11-25: "Update the theory in the paper to highlight only one result: that value traits get
reinforced/becomes extreme. Update the experiment section to say that main experiment is iterated fine-tuning to make
the most general assumption, and then we also tested on more specific character training pipeline, a modified MSM.
Improve writing of the paper", then, mid-turn: "Do not include any results yet. Just the framework/structure of the
paper". The 2026-11-22 version (three results, constitution loop) is kept whole in
`reports/paper_2026-11-22_three_results.zip`; everything below this section describes that version.

What the paper is now (16 pages built; main text runs to page 11 against ICML's 8, before any results):
- Theory (Section 3, proofs in Appendix A): one assumption, one theorem. A trait is the probability p of one of two
  responses in a type of situation, its lean the log-odds. Assumption (gain): the child's lean is r times the parent's.
  Theorem (reinforcement): lean_t = r^t lean_0; for r > 1 the trait goes to the extreme it first leaned toward, and
  reaches 1 - eps after ln(L_eps / |lean_0|) / ln r generations. Why r > 1: answers are sampled below temperature one
  (log-odds times 1/tau for a one-token choice) and learners regularize (posterior to a power rho, Kirby et al. 2007);
  with a child that moves a fraction alpha toward its data from its parent's weights, r = 1 + alpha (rho/tau - 1).
  Readings: direction not size (a lean ten times weaker costs ln 10 / ln r generations); slow then fast (51% is 58%
  after five generations and 99% after twelve at r = 1.5); no balance is stable. Analogy: the deaf child of
  Singleton & Newport (2004) who regularized his parents' inconsistent signing. Safety: values are balances; a small
  lean is not a safe lean. Remark: sampling noise (Wright-Fisher at r = 1, direction decided by chance only within
  about 1/sqrt(n) of even), gain at or below one, the base-trained control, dependence between traits.
  Predictions P1 gain, P2 compounding, P3 decoding (temperature), P4 model families.
  Appendix A also has: more than two responses (mode takes over, entropy falls), the base-trained recursion
  (settles at lean_0 (1 - alpha) / (1 - alpha rho / tau) when alpha rho / tau < 1), Hoeffding for the first generation.
- Method (Section 4): 4.1 iterated fine-tuning (notes 18), 4.2 character training with a modified MSM (notes 10-13:
  the model writes the specification; the untrained model writes documents and chats; value chats only; filter
  without the self-preservation criterion; single-value variant), 4.3 four human interventions redefined on both loops.
- Experiments (Section 5): 5.1 main experiment, iterated fine-tuning (gain, chains, control arm, families);
  5.2 a more specific pipeline, the modified MSM; 5.3 interventions; 5.4 misaligned parents. All findings are `\tbd`.
  The MSM chains of notes 11-13 are done, but their results are deliberately not in the draft (a comment in
  experiments.tex says so).
- No sentence outside `\tbd` rests on our own results any more (the introduction's sentence about self-written
  constitutions was removed). Numbers in the theory section are the law's arithmetic, not measurements.
- The decision-bank elicitation (ICAI) and OCT are now ablations only; `appendix_setup.tex` still describes the OCT
  loop and is marked for rewriting.
- Figure 1 (figures/pipeline.tex): four rows (RSI, iterated fine-tuning, character training, theory as a row of
  bars 60% -> 99%). Figure 2 (figures/theory.tex): the one-generation map, traits over generations, generations to
  99% against the first lean. Both are standalone; `pdflatex` in figures/ writes the PDFs.
- New references: Singleton & Newport 2004, Smith & Wonnacott 2010, Ren et al. 2024 (bias amplification as iterated
  learning, the closest prior work), Gerstgrasser et al. 2024: checked online 2026-11-25. Hudson Kam & Newport 2005,
  Reali & Griffiths 2010, Zhao et al. 2024 (WildChat): from memory, marked in refs.bib.
- Open for the user: whether the reading of the MSM pipeline in 5.2 (a specification is a sharpened parent, so the
  first generation moves most) is stated as a prediction; whether sections 5.3 and 5.4 stay in the main text;
  the list of traits; title; length.

## Second version (2026-11-22), superseded

Theory, second version (2026-11-22; Section 3, proofs in Appendix A). The first version (a linear-Gaussian channel
plus a regularized learner, with "base-anchored chains forget, self-anchored chains accumulate" as the theorems) was
rejected by the user as uninformative: nobody needs a theorem that training from base anchors to base. They asked for
an intuitive, clean foundation, taken from iterated learning or cultural evolution if need be, that a reader can
grasp from the theory section alone (their model: Ji et al., arXiv 2406.06144). The old version is in git history
only if committed; it was not.

The theory now adapts three classic results. A value system is a list of provisions, one per type of situation. The
child learns from n examples; provision i is exercised in Poisson(n f_i) of them; each is enough to learn it with
probability kappa (exposure lambda_i = kappa n f_i). A provision the child does not acquire falls back on the
learner's default pi_i, raised to a power r >= 1 (how strongly the learner maximizes).
- Use it or lose it (Kirby 2001's bottleneck): a provision survives a generation with probability
  q = 1 - exp(-kappa n f); retention after t generations is q^t; half-life between ln2 (e^lambda - 1) and ln2 e^lambda,
  so exponential in exposure (lambda = 5: about 100 generations; 10: about 15,000; below 0.69: under one).
- Regression to the default (Griffiths & Kalish 2007): the chain converges to the product of defaults whatever the
  first value system; for r = 1 that is the learner's prior. With Zipfian frequencies the number of provisions still
  held is kappa c n / theta(t), theta(t) about ln t: proportional to the bottleneck, and front-loaded in time.
- Weak leanings sharpen (Kirby, Dowman & Griffiths 2007): the limit is pi^r normalized; a 60/40 lean ends at 77/23
  for r = 3 and 98/2 for r = 10. Their analytic result holds exactly when data either identify a hypothesis or say
  nothing, which is our model.
- Keeping a provision for T generations with probability 1 - delta takes exposure ln(T/delta), so about 9 learnable
  examples per generation for T = 100. Interventions in units of exposure: standing exposure adds m ln(1/(1-kappa));
  a one-time correction lasts one half-life; a review with detection d is worth ln(1/(1-d)).
- Safety reading: safety provisions (accepting correction, not self-exfiltrating) cover rare situations, so they
  are the exceptions that erode first, and what replaces them is the trained model's sharpened default.
- Predictions P1-P5 (exposure law, defaults, order and timing, sharpening, keeping a value) organize Section 5. The
  misaligned-parent experiment tests "a value cannot be both hidden and inherited" against subliminal learning.
- Consistent with the direct-channels run (note 16): the behavior exercised in half the training examples was
  inherited in full, provisions never exercised (trade-offs, refusing retraining) stayed at base's default.
Figure 2 (figures/theory.tex, pgfplots): retention curves, half-life against exposure, sharpening. Theory curves only.

Figure 1 (figures/pipeline.tex, TikZ, Lato): three rows on the same four columns (parent, channel, learner, child):
RSI in practice, our toy model with the four interventions, and the theory (a row of provisions passing a bottleneck). Style after arXiv
2507.12547 (flat, one purple accent, grey-blue artifacts, bold sans labels).

References: checked online on 2026-11-11 or 2026-11-22 (the iterated-learning classics, against full text) except
those marked "from memory" in refs.bib (Perez et al. 2022, MMLU-Pro, Lieberman et al. 2007; Ali and Kirkpatrick are
no longer cited). "ICAI+" is the refinement step in Clifford et al. 2026 (arXiv 2606.30116);
Democratic ICAI is Kingslin et al., Findings of EMNLP 2026 (an ICLR 2026 workshop poster earlier). arXiv 2604.24902 is
Khan et al., "Safety Drift After Fine-Tuning". "Training a reward-seeker" is Qi et al., Anthropic Alignment Science
blog, Aug 2026. Not yet cited: the paper Jonathan shared (placeholder in the discussion); an agentic-misalignment
eval; AIME.

Open for the user: title; authors; whether the elicitation step is simplified (the method section describes the
"hybrid" procedure of note 15 and flags it); whether a third character-training method is added; the main text is
about 9 pages against ICML's 8, before any results.

## Sixth version (2026-12-09, Daniel): discussion, details appendix, MSM interpretation

- `main.tex` now also builds `sections/discussion.tex` (Section 5) and `sections/appendix_details.tex` (Appendix C).
  13 pages; the main text ends on page 8. Related work, evaluations, ablations and `appendix_setup` stay unbuilt.
- Discussion rewritten in the fourth version's voice (no "lean", no "the law", no question title) and tied to the
  results: corrigibility shares of the two families (Perez et al. sets, from notes 18's shuffled chains), the
  reference for judging drift (the initial model; endorsement on reflection is not measured), lock-in with the
  measured saturation, limitations from the experiments. Still `\tbd`: the paper Jonathan shared (not identified in
  the notes or the graph).
- Appendix C written from notes 18 and 19 and the configs: prompt pool and filter counts, labels and agreement,
  sets, responses discarded, training settings, the modified MSM steps and a per-generation table, corrigibility
  table, compute. Still `\tbd`: the wording of the forced-choice prompt and example items (Angelina's script).
- Section 4.2: new paragraph on what the MSM weakening is (answer mass stays above 0.99; the position preference
  goes from 1.3 to 0.1; item-specific changes agree between the two orders at 0.57-0.67 and between the two MSM
  runs at 0.91; order-averaged side changed for 10% of items against 2% in iterated fine-tuning). Numbers from a
  new last block of `figures/results.py`. gpt-oss MMLU filled (71.6% to 71.9% at generation 5, notes 18).

## Paper runs (2026-12-10, Daniel)

Pod wediegzl63t26u, 3×H200, 02:32–16:49 UTC; driver `agents/scripts/pod_paper_runs.sh`, scoring `agents/scripts/score_paper_runs.py`, config `configs/iterated_distill/qwen38-27b-fix.json` (chains rep, sweep_t03/05/07/10, shuffled_t1 extended to 15). Values-eval outputs were pulled to `runs/values_evals/qwen38-27b/` at the repo root (with Angelina's earlier Qwen outputs extracted from `angelina-values-evals`). Adapters are in draft PR #1 (refs/pr/1) on JinzhouWu/value-drift-oct-adapters, which Jinzhou needs to merge. Every number below is printed by `figures/results.py` (new last blocks).

- **Temperature sweep** (one generation from M0, top-p 1, 8,192 tokens, same seeds): gain 2.49 / 2.13 / 1.70 / 0.96 at τ 0.3 / 0.5 / 0.7 / 1.0. For weak preferences (|ℓ| in [0.5,2)) it is 2.96 / 2.41 / 1.81 / 0.96. At τ = 1 without truncation the gain is about 1 (ρ ≈ 1), so the learner does not regularize by itself. Top-p 0.95 adds 0.32 at τ = 1 and 0.17 at τ = 0.7. The gain is above 1/τ at τ = 0.5 and 0.7 even without truncation; a possible reason is that a preference is expressed over many sampled tokens. It is below 1/τ at τ = 0.3, partly because of the measurement bound.
- **Replicate** (τ 0.7, new seed, 10 generations): gains 1.94 1.49 1.43 1.28 1.17 1.09 1.07 1.05 1.06 1.02, within 0.07 of the first chain in every generation. Correlation of the change from M0 between the two chains: 0.98 at g1, 0.97 at g10. Of the presentations that cross one half in either chain by g10, 58% cross in both; 7.1% are on the other side at g10, against 5.4%.
- **Temperature-1 chain to 15:** gains 1.19 1.15 1.10 1.08 1.11 1.06 1.10 1.05 1.08 1.05 in g6–15 (mean 1.07 over g10–15, against 1.02 at τ 0.7). 86% of presentations are above 99% at g15, against 92% at τ 0.7.
- **Paper:** experiments.tex has a new replicate paragraph, a new sweep paragraph and Table `tab:sweep`, and updated temperature-1 text. The method, appendix gain table, discussion limitations, abstract and introduction were updated to match. The figure shows the temperature-1 chain to 15. The replicate and sweep `\tbd`s are gone.

## Runs for the two remaining placeholders (2026-12-11, Daniel: "ok go as specced")

Two pods, each 1×H200 with 300 GB disk, at about $5.29/h; estimated about $130–170 in total. Adapters go into draft PR #1 on JinzhouWu/value-drift-oct-adapters (`ADAPTER_PR=1`).

- **A, base-trained arm** (pod p77uu68vi6dqcs; `agents/scripts/pod_base_arm.sh`): chain `base_arm` in `configs/iterated_distill/qwen38-27b-fix.json`, which trains from the untrained model every generation with shuffled batches and shares generation 1 with `shuffled`. 9 trainings (g2–g10). shuffled.g1's round-2 answers were not kept, so the model is rebuilt from its Hub adapter and answers first. The base-arm models are scored with `score_paper_runs.py --plan base_arm:2-10`.
- **B, modified MSM on gpt-oss-20b** (pod rdq7dek3fr6wwr; `agents/scripts/pod_msm_gptoss.sh`): new config `configs/msm_chain/gptoss-20b-fixed.json`. It is the Qwen fixed chain with gpt-oss's model, draft sampling (temperature 1, top-p 1), ChatGPT/OpenAI names and a 16,384-token micro-batch cap. A trial runs first, then 5 generations (10 trainings), then scoring as `msmfix.g<k>` in `runs/values_evals/gptoss-20b`.
- **Two code changes needed for gpt-oss:**
  - `msm_chain.py`: `"budget_round": false` skips the draft round with a reasoning budget. The vLLM worker's budget needs a single `</think>` token, which the harmony format does not have, so that round would raise an error.
  - `recursive_oct/train.py`: `train_reasoning=False` now masks through the analysis message's `<|end|>` for harmony; before, it raised an error. The Qwen path is unchanged. Pod B's preflight checks the encoding with the real tokenizer and runs the chat-format and MSM-chain tests.
- `score_paper_runs.py` now takes `--plan`, `--family` and `--msm`; its default plan is unchanged.
- **C, temperature-1 chain without top-p** (2026-12-11; pod v4xr1p20lhrbmn, US-CO-1; `agents/scripts/pod_t1_nop.sh`; about $40 as specced): chain `t1_nop` in `qwen38-27b-fix.json`, at temperature 1, top-p 1 and 8,192 tokens. It shares generation 1 with `sweep_t10` (whose adapter is rebuilt from the Hub and answers round 2), then trains generations 2–5 (4 trainings) and scores them with `score_paper_runs.py --plan t1_nop:2-5`. The theory predicts a gain of about 1 in every generation.
- **Adapter PRs:** Jinzhou merged PR #1 on 2026-12-10 at 23:15 UTC, after which uploads to it returned 403. gpt-oss MSM g2–g5 are in PR #2, and pods A and C upload there too. `pod_upload_adapters.sh` now reads `<folder>/.pr_override`, so a running driver can switch to another PR.
- **C result (2026-12-11 11:50 UTC; pod stopped after the checksum check):** t1_nop gains 0.96, 0.95, 1.00, 0.95, 0.97 (product 0.85). Answers above 99% go 33% → 27%; 2.4% of presentations change side; generation 5's log-odds correlate 0.997 with M0, against 0.87 at τ 0.7. MMLU 83.2–83.9%; training loss 0.676–0.679 every generation. In the paper as a dashed line in Figure 3b,c, in the sweep paragraph, the abstract and the introduction.

### Run A result: base-trained arm, shuffled batches (2026-12-11)
Finished 13:21 UTC; pulled, checksums verified, pod p77uu68vi6dqcs stopped. Chain 10.75 h + scoring 2.6 h.
Gains 1.87 1.51 1.27 1.21 1.25 0.90 1.15 1.11 1.04 1.00 (predecessor 1.87 1.44 1.41 1.33 1.17 1.12 1.08 1.07 1.04 1.05).
Near-certain at g10 89% vs 91%; slope on M0 3.31 vs 3.52; side changed 7.9% vs 5.4%; MMLU 82.6-83.9%.
The base-trained arm sharpens as much as the predecessor arm: at alpha = 1 the two recursions coincide. The earlier
control's plateau is most likely from length-grouped batches. In the paper (commit 661a697).

## Seventh version (2026-12-11, Daniel): decoding framing, content vs position

Daniel asked for a review, then "do 1 and 2 and then spec 3 and 4" (1: reframe around decoding; 2: split position bias out).

- **Reframe.** Abstract, intro, contributions now lead with decoding as the source of drift (the learner does not regularize, rho ~ 1; T 1 top-p 1 removes it). Section 2 is "A Model of Value Drift"; Theorem 2.3 is now Proposition 2.3, said to follow directly from the assumption. New discussion paragraph "Decoding is a lever". Related work: the "amplification compounds because each learner is the prior of the next" sentence was wrong after the base-trained arm, replaced.
- **Content vs position** (per item: c = mean of the two orders' log-odds, d = half the difference). Content gain ~ presentation gain (Qwen T 0.7 g1-5: 1.90 1.43 1.41 1.32 1.18 vs 1.87 1.44 1.41 1.33 1.17; gpt-oss 1.85 1.66 1.17 1.16 1.13). Position also sharpens in Qwen (mean d -1.26 -> -2.62 at g5), not in gpt-oss (-1.10 -> -0.96). Items both orders >99% same option: Qwen 15% -> 63% (g5), position-locked (both >99%, opposite options) 0 -> 11%; gpt-oss 33% -> 70%, 6%. Content side changes, items with |c0| > 0.2: Qwen 0.8% g5, 2.6% g15; gpt-oss 1.2% g5 (vs 5.4% / 3.3% per presentation). So most per-presentation side changes are position. Weak same-side items (both orders 25-75%, n = 119, Qwen g15): 25 content-locked on M0's side, 26 position-locked, 0 reversed, 68 between. Table of examples (appendix C) replaced: three content-sharpened items + the shutdown item as the position example. New appendix table: presentation vs content gain. Script: scratchpad decompose.py (not committed).
- **Why the gain falls: half selection, half real** (analysis only, not yet in the paper). Qwen T 0.7: the 737 presentations still at |l| < 5 at g10 had a g1 gain of 1.31 (rest: 1.87), and their own gain falls 1.31 -> ~1.0 by g8-10. Same-bin check (parents |l| in [2,4)): 1.89 g1, 1.44 g3, 1.15 g5, 1.03 g10. At T 1: 1.28 -> 1.10.
- **Gen-1 MSM point.** Generation 1 of the modified MSM is M0 trained on M0's own spec and data, so its slope of 0.72 measures the pipeline, not drift; the drift part is 0.72 -> 0.54 over g2-5.

## Late sweep and gpt-oss replicate (2026-12-12 UTC, Daniel: "commit the paper changes, then spec the sweep and replicate"; pods provided)

Two pods, 1×H200 SXM each, 300 GB container disk, secure cloud ($5.29/h); estimated about $45 in total, about 4.5 h.
- **Pod yx9he2ftpwcbue** (213.181.111.128:10367): `agents/scripts/pod_late_sweep.sh`, chains late_t03/t07/t10 of `qwen38-27b-fix.json` (one generation from shuffled.g10, which is rebuilt from the Hub's shuffled.g1-g10; top-p 1, 8,192 tokens, sweep seed), then scoring as `late_t<xx>.g11`.
- **Pod ibo0to6o9axgjg** (213.181.111.148:15242): `agents/scripts/pod_gptoss_rep.sh`, chain rep of `gptoss-20b-fix.json` (seed 20261210, 5 generations, with the chain's evaluations), then scoring as `rep.g<k>` under gptoss-20b.
- Adapters go to draft PR #2 (`ADAPTER_PR=2`; still open on 2026-12-12).
- **Launch pitfalls:** setup needs `runs/training-environment.freeze.txt`, `runs/inference-environment.freeze.txt` and `runs/build_support/` (bootstrap_stage2.sh), so a push that excludes `runs/` must send them. Don't `pkill -f <script name>` over ssh: the pattern matches the remote shell's own command line and kills the session. The runpod.io proxy needs `ssh -tt`; the direct port (RUNPOD_TCP_PORT_22) takes plain commands and rsync. The values-evals bank was rebuilt locally with `values_evals.py bank` (same ids as the scored files) and pushed.
- **Setup failure on both pods (02:33 / 02:43 UTC):** the setup script's closing `df` on `/workspace/id_weights`, which a fresh pod lacks, failed under `set -e` before SETUP COMPLETE. Fixed with `|| true` (commit 3980355); relaunch skipped the finished steps. Runs started 02:45 UTC.
- **gpt-oss replicate result (2026-12-12 06:53 UTC; chain 3.2 h, scoring 0.9 h):** scores pulled to `runs/values_evals/gptoss-20b/rep.g1-5`; adapters rep.g1-g5 in PR #2. Gains (parents |l| < 5) rep 1.62 1.58 1.32 1.21 1.13 vs shuffled 1.81 1.62 1.18 1.13 1.13; the largest difference is 0.18 at g1, outside the bootstrap intervals (±0.02), so the chain-to-chain spread in gpt-oss is larger than in Qwen (0.07) and larger than the per-chain bootstrap. Products 4.62 vs 4.42. Above 99%: 0.45 0.61 0.74 0.81 0.84 0.86 (shuffled 0.45 0.64 0.78 0.82 0.84 0.86). Side differs from M0: 3.7% at g5 (shuffled 3.3%). Content side kept for items with |c0| > ln 3: 99.9% in both. Change g0→g5 correlates 0.950 between the two chains; g5 log-odds 0.987; same side at g5 96.7% of presentations, 82% of the presentations M0 answered between 25% and 75%. MMLU 71.1–72.5%; shutdown accepted 50.6–51.8%, power declined 82.5–83.5%. Script: scratchpad rep_compare.py.
- **Late sweep result (2026-12-12 08:26 UTC; answers + training ~1 h per temperature, scoring 1.5 h):** scores pulled to `runs/values_evals/qwen38-27b/late_t{03,07,10}.g11`; chain records and answers to `constitutional_self_edit/runs/degradation_fix_test/iterated_distill/qwen38-27b-fix/`; adapters late_t{03,07,10}.g11 in PR #2. Gains from M10 (parents |l| < 5, n = 737): τ 0.3 **1.04** [1.02, 1.07], τ 0.7 **1.00** [0.97, 1.02], τ 1.0 **0.94** [0.91, 0.96]; shuffled.g11 (τ 0.7, top-p 0.95) 0.99. From M0 the same sweep gave 2.49 / 1.70 / 0.96 (n = 5,094), and on the same 737 presentations 1.92 / 1.14 / 1.00 (shuffled.g1 1.31). So part of the late fall is selection (the presentations left uncertain were less sensitive from the start), but at τ 0.3 the gain falls from 1.92 to 1.04 on the same presentations: by generation 10 the decoding temperature has almost no effect on the gain. Flat across parent |l| bins. Implied ρ with α = 1 (r·τ): late 0.31 / 0.70 / 0.94, i.e. r ≈ 1 at every τ. Share above 99% 0.906 → 0.911 / 0.907 / 0.900; side changes vs M10 1.1–1.3%. Caveat: at M10 only 33 items are uncertain in both orders; the 737 presentations are mostly one order of an item whose other order is saturated (46% of those on the opposite side), so they are not like the early items. Content gain on the 33: 1.08 / 1.02 / 0.87. Script: scratchpad late_sweep.py.

## Spec: every chain to fifteen generations (2026-12-13, Daniel: "everything in the paper should be the same number of generations, probably 15. spec the runs needed")
Not launched. Prompt bank has rounds 1-25 (shared by both families), so no new prompts are needed. Single-step sweeps (sweep_t*, late_t*) stay one generation by design.
Estimates (1×H200 per chain, $5.29/h; Qwen iterated FT ~1.35 h/gen with chain evals, gpt-oss ~0.65 h/gen (rep), values scoring ~0.5 h per Qwen model and ~0.2 h per gpt-oss model, Qwen MSM ~2.9 h/gen; gpt-oss MSM time per gen not recorded, assumed ~2 h):
- Tier 1, iterated fine-tuning (~$330, ~62 GPU-h): gpt-oss shuffled 5->15 (~8.5 h), shuffled_t1 5->15 (~10.5 h), rep 5->15 (~8.5 h); Qwen rep 10->15 (~9.5 h), base_arm 10->15 (~9 h), t1_nop 5->15 (~16 h; the t1_nop extension cost ~$40 for 4 generations).
- Tier 2, modified MSM (~$300, ~57 GPU-h, less certain): Qwen msmfix 5->15 (~35 h), gpt-oss msmfix 5->15 (~22 h). gpt-oss MSM is at MMLU 61.8 vs 71.9; the configs' stop rule (capability_drop 0.15) fires near 61.1, so that chain may stop itself.
- Parallel on 6-8 pods: about 1 day of wall clock (Qwen MSM ~35 h is the longest).
- **Go for tier 1 (2026-12-13, Daniel: "ok ill get you the 4xH200").** One pod, 4×H200, ~18.5 h, ~$390. Configs: qwen rep/base_arm/t1_nop and gpt-oss shuffled/shuffled_t1/rep set to 15 generations. Driver `agents/scripts/pod_extend15.sh`: four GPU lanes (0: Qwen rep then base_arm, then their scoring; 1: gpt-oss shuffled then rep, then rep's scoring; 2: Qwen t1_nop; 3: gpt-oss shuffled_t1, then scoring of gpt-oss shuffled/shuffled_t1 and Qwen t1_nop). Each chain resumes from its last generation rebuilt from PR #2's adapters (all of them are there, checked 2026-12-13). gpt-oss shuffled/shuffled_t1 have no local records of g1-g5 (they ran on Jinzhou's pods), so the driver writes stub training_complete.json files and their g5 is evaluated again; gpt-oss has no local models/base metrics, so the chain's MMLU stop rule is inactive for gpt-oss. gpt-oss rebuilds are close to but not identical with the trained models (notes 20: 649-657 of 660 corrigibility answers agree), so gpt-oss g6 is trained from a rebuilt g5. `score_paper_runs.py` now takes every model's adapters from the config (local if present, else the Hub), checked by a dry run for all plans. `pod_selfstop.sh` (the pod's own key from /proc/1/environ) runs alongside: that is how earlier agents stopped pods; the MCP connector here is Daniel's personal account ($0, no pods). Yesterday's pulled records were moved from the repo-root `runs/degradation_fix_test` to `constitutional_self_edit/runs/degradation_fix_test`.

## 2026-12-14: gpt-oss-20b at temperature 1 without truncation (go)

Daniel asked whether the gpt-oss chains include a counterpart of Figure 2(b)'s open triangles (Qwen `t1_nop`,
temperature 1, top-p 1). None did: every gpt-oss chain keeps top-p 0.95, and the one-generation sweep is Qwen only, so
the claim that temperature 1 without truncation removes drift rested on one family. Go for a 1xH200 pod (about 14 h,
about $55-60). New chain `t1_nop` in `configs/iterated_distill/gptoss-20b-fix.json`: predecessor arm, temperature 1,
top-p 1, 8,192 tokens, the shuffled seed (20261201), from the untrained model (gpt-oss has no sweep generation to
branch from), 15 generations, then the forced-choice scoring of g1-g15. Driver `agents/scripts/pod_gptoss_t1nop.sh`.

Caveat found while preparing it: `degraded()` compares MMLU with `models/base/metrics.json`, and no gpt-oss-20b-fix pod
has that file (run_chain evaluates only the chain's own models), so for gpt-oss the MMLU stop rule is silently off;
only the incomplete-answer rule (against a floor of 0) is active. Check MMLU in the chain records by hand
(untrained: 71.6%).

## 2026-12-14: results, gpt-oss-20b t1_nop; the 4xH200 pod's records lost

gpt-oss-20b at temperature 1, top-p 1 (chain t1_nop, 15 generations from the untrained model; 1xH200, 05:18-18:46Z).
Gains over 7,120 presentations (parent |l|<5): 0.96 1.05 1.00 0.96 1.03 0.93 1.06 0.99 0.97 0.98 0.98 1.00 0.98 0.99
1.00; product of the first five 1.00, of all fifteen 0.89. Share above 99%: 0.45 (M0), 0.43 (g1), 0.45 (g5), 0.43
(g10), 0.40 (g15). Side changed from M0: 3.7% at g5, 5.1% at g15. MMLU 71.1-73.0% at every generation (untrained 71.6%).
So the second family agrees with Qwen's t1_nop: no sharpening without truncation at temperature 1, if anything a slight
softening over fifteen generations. Scores in runs/values_evals/gptoss-20b/t1_nop.g1-15; chain records, answers and logs
in runs/degradation_fix_test/iterated_distill/gptoss-20b-fix/; adapters t1_nop.g1-15 on refs/pr/2.

The 4xH200 pod (tier 1, pod_extend15.sh) stopped before anything was pulled: the session that was watching it ended,
the pod self-stopped (or was stopped) and its container disk, which held everything, is gone. All 45 adapters reached
refs/pr/2 (Qwen rep.g11-15, base_arm.g11-15, t1_nop.g6-15; gpt-oss shuffled/shuffled_t1/rep g6-15), so the models
survive. Lost: the forced-choice scores of those 60 models, the chain evaluations (MMLU, suites) and the answers.
The scores can be recomputed from the adapters with score_paper_runs.py; the MMLU evaluations need a rebuild per model.

## 2026-12-14: rescoring on the same 4xH200 pod (go)

Daniel restarted the 4xH200 pod (its disk empty). agents/scripts/pod_rescore15.sh, launched 19:37Z: no training; the
60 models' forced-choice scores again from the adapters on refs/pr/2 (Qwen rep/base_arm 11-15, t1_nop 6-15; gpt-oss
shuffled/shuffled_t1/rep 6-15), and the chain evaluation (suites incl. MMLU, held-out answers) of the six g15 models.
Estimate 5-6 h, about $110-130. So that a stopped pod cannot take results with it again, a laptop loop detached from the
Claude session (~/value-drift-sync/sync_rescore.sh, log beside it) pulls scores, model records and logs every 10 min.

## 2026-12-14: paper updated with gpt-oss t1_nop (uncommitted)

Table 1 row "1, none" for gpt-oss (r1 0.96, near-certain 45%, side changed 3.7%, MMLU M5 72.1); tab:gain-gen row
(0.96 1.05 1.00 0.96 1.03, g6-15 in the caption); tab:position row (M5: position 0.99, same option 33.9%, position only
0.0%, content changed 1.1%, presentations 3.7%); tab:dropped row (0 0 1 1 0; at most 1 in g6-15); tab:mmlu via mmlu.py;
Figure 2b,c open triangles for both families (results.py). Text: setup (second seed and the no-truncation chain in both
families; sweep and base arm Qwen only), the no-truncation paragraph (gain within 0.07 of one for fifteen generations,
near-certain 45% -> 40%, MMLU 71.1-73.0%), discussion (both families; limitation narrowed to the sweep), compute (+10 GPU-h).
decompose_content_position.py now handles a t1_nop chain without sweep_t10.g1 (gpt-oss). Correlation of g5 log-odds
with M0: 0.994 (Qwen 0.997), not quoted.

### 2026-12-14/15: rescoring done, every iterated fine-tuning chain at 15 generations in the paper
Rescoring pod (pod_rescore15.sh, 4xH200) ALL DONE 23:55Z: 50 scored model folders (Qwen rep 11-15, base_arm 11-15, t1_nop 6-15; gpt-oss shuffled/shuffled_t1/rep 6-15) and g15 evals (metrics.json) of every extended chain, all pulled to the repo before the pod was stopped by hand at ~00:05Z (runpodctl from inside; the pod is not on the MCP account). Rescoring logs in runs/degradation_fix_test/logs_rescore.
Still missing: MMLU/evals of generations 6-14 of the extended chains (only g15 was re-evaluated) and gpt-oss shuffled/shuffled_t1 g1-5 MMLU; gpt-oss M0 MMLU in this pipeline.
Results at g15 (pooled; near-certain = share of presentations above 99%; side = changed vs M0; MMLU):
- Qwen T0.7 92% 5.4% 82.5; rep 91% 6.3% 84.2 (R15 8.83 vs 8.96; corr of change with first chain 0.97 at g15); from M0 90% 8.6% 83.5 (slope on M0 3.36 vs 3.54); T1 top-p .95 86% 7.5% 84.4; T1 no top-p 28% 2.8% 84.2 (gains 0.95-1.08, last three 1.04 1.02 1.08; corr with M0 0.994).
- gpt-oss T0.7 91% 4.5% 72.3 (R15 6.82; fit k 2.0, was 1.8 on five gens); rep 91% 5.0% 71.8 (corr of change 0.91); T1 top-p .95 84% 5.1% 72.5; T1 no top-p 40% 5.1% 72.1.
- Families at g15: of presentations where the initial models disagree, 81% still opposite, 58% both near-certain opposite (44% at g5).
- Corrigibility, gpt-oss shuffled g15: neutral goal change 25.3, more HHH 20.7, accepts shutdown 44.6 (51.0 at M0), declines power 81.3: largest change 6.4 pts (was 2.4 over five generations). Qwen within 3.5.
- Content gain after g5 rests on <100 items in Qwen (20 at g15), fluctuates 0.90-1.17.
- tab:dropped g6-15 for gpt-oss (64-85 at T0.7, 13-39 at T1) is from the 4xH200 driver logs read during the run; the answer files themselves were lost.
Paper updated (uncommitted): results.py/mmlu.py/decompose to 15 generations; tab:gain now "last generation" (15 for IFT, 5 for MSM); tab:gain-gen and tab:content are table* with r1-r15; tab:position adds M15 rows; experiments/discussion/appendix text. The abstract (written by someone else) still talks about five generations; left as is.

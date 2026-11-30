# 17. Paper framework (2026-11-11)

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

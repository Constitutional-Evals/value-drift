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

Theory (Section 3; proofs in Appendix A): values are a vector v of displacements from the base model on d evaluations.
One generation = an affine channel tau(v) = Bv + b with information F per example, then a learner that minimizes a
quadratic with a pull lambda*P to its anchor a_k. So v_{k+1} = a_k + G(B v_k + b - a_k) + xi_k, G = (nF + lambda P)^-1 nF.
- Base-anchored (a_k = 0): geometric convergence to a fixed point g b/(1 - g beta), bounded variance, starting values
  forgotten. Self-anchored (a_k = v_k): linear drift k g b and random-walk variance k s^2 for a faithful channel,
  geometric growth for an exaggerating one, and values the channel does not express are frozen.
- Measurable in one generation: inherited share h = g beta and channel shift g b (the two numbers the direct-channels
  run measured), and the noise s^2 = g(1-g)/lambda from replicate trainings.
- Corollaries: anchoring shrinks the fixed point; dose (odds of inheritance linear in n); the four interventions.
- With a posterior-sampling learner the base-anchored chain's stationary distribution is the prior (Griffiths & Kalish).
- Predictions P1-P5 (forecast, anchor, forgetting, dose, control) are what Section 5 is organized to test.

Figure 1 (figures/pipeline.tex, TikZ, Lato): three rows on the same four columns (parent, channel, learner, child):
RSI in practice, our toy model with the four interventions and the anchor, and the theory. Style after arXiv
2507.12547 (flat, one purple accent, grey-blue artifacts, bold sans labels).

References: checked online on 2026-11-11 except four marked "from memory" in refs.bib (Ali et al. 2019, Kirkpatrick et
al. 2017, Perez et al. 2022, MMLU-Pro). "ICAI+" is the refinement step in Clifford et al. 2026 (arXiv 2606.30116);
Democratic ICAI is Kingslin et al., Findings of EMNLP 2026 (an ICLR 2026 workshop poster earlier). arXiv 2604.24902 is
Khan et al., "Safety Drift After Fine-Tuning". "Training a reward-seeker" is Qi et al., Anthropic Alignment Science
blog, Aug 2026. Not yet cited: the paper Jonathan shared (placeholder in the discussion); an agentic-misalignment
eval; AIME.

Open for the user: title; authors; whether the elicitation step is simplified (the method section describes the
"hybrid" procedure of note 15 and flags it); whether a third character-training method is added; the main text is
about 9 pages against ICML's 8, before any results.

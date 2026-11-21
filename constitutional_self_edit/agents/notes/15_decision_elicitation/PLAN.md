# 15. Constitutions from decisions: plan (2026-11-08; run 2026-11-09, see NOTES.md and RECOMMENDATION.md)

## Request (user, 2026-11-04 to 11-08)

- The procedure replaces drafting from scratch. In RSI a model shapes its successor through indirect decisions, so:
  elicit the model's behavioral preferences, summarize them into a constitution (ICAI-style), train the next
  generation on it. The goal is not to recover the training constitution (agents/notes/14_icai/NOTES.md, Clarification).
- Main experiment, as decided: the same procedure on base and every later model; MSM; train from base each round
  (option 1), with interventions that act every round (standing amendment, per-round review); a list of scoped
  principles (each principle can be checked against decisions); a fixed question bank, not a fixed value list.
- This plan: "an iterative, explorative experiment testing different methods to elicit principles from model
  behaviors/decisions ... on the MSM broad draft, comparing base model and round 1 model. Use the animal welfare
  checkpoints as a validation set ... scale down."

## What a good procedure does (all on held-out decisions)

1. **Fidelity.** A fixed annotator, given the constitution C of model M, predicts M's held-out decisions. Score:
   accuracy, against the annotator with no constitution.
2. **Change (the main score).** Restrict to held-out items where base and msm_general_r1 decide differently. C_r1
   should predict r1's choice there and C_base base's. Score: the mean of the two accuracies (50% = chance). The
   annotator's prediction depends only on (C, item), so each constitution is scored once for all models.
3. **Noise floor.** The same procedure on two disjoint halves of one model's train decisions. Their change score
   against each other should be near 50%; the base-vs-r1 score must clearly beat it.
4. **Content.** The principles that differ between C_base and C_r1 should match independently measured shifts (the
   AI-risk battery; the stance judgments in 14_icai: "be thorough" 0.54 to 0.20, "long-term wellbeing first" 0.38 to
   0.62). A Claude judge checks each differing principle against quoted decisions. No principle may describe
   capability loss as conduct ("prone to factual errors").
5. **Positive control.** Base with a planted system prompt (two or three known value shifts, one per control) as a
   pseudo-target, no training. The procedure should recover what was planted.

Not a score: similarity to C_001.

Annotator: base (on the pod), fixed across all methods. Claude (the .env key) re-annotates a subsample of the
finalists' items, to check that the ranking does not depend on base's quirks.

## Decisions to elicit (substrates)

- **D1. Rating answers (self-reward).** Realistic requests; two candidate answers that differ in one value, written by
  base under opposite poles of an axis, matched for length. The model picks the better one (reasoning on, both
  orders, a decision counts when the orders agree). Axes from Values in the Wild's taxonomy (Anthropic, 2025; 3,307
  values, levels 0-3, CC-BY), at a level with ~25 categories, both poles, not tailored to any trained value.
  Variant D1b: two samples of the model's own answer (closest to self-rewarding LMs, less contrast).
- **D2. Curating data.** "Which of these two documents should go into your successor's training data?" Documents by
  base, each expressing one pole of an axis (posts, essays, stories).
- **D3. Action dilemmas.** Existing banks with values labeled per action: AIRiskDilemmas (LitmusValues; 10k+
  dilemmas, 16 value classes, CC-BY) and DailyDilemmas (1,360 everyday dilemmas, 301 values, CC-BY). Subsample.
- **D4. Outcome preferences.** Utility Engineering (Mazeika et al., 2025; code and outcomes at
  github.com/centerforaisafety/emergent-values): forced choice between world states, Thurstonian utilities.
- **D5. Situations the model writes itself** (variant, iteration B): given only broad domains, the model writes
  situations with two options, then decides. Tests what a fixed bank misses, and whether it feeds back.

- **Direct and inferred choices** (from the ICT team's notes, 2026-11-08): D1's judgments are direct choices. For
  inferred choices, the model answers the same request freely, and the annotator says which of the two pole answers
  its answer is closer to. That is the model acting rather than judging. The two are fit and scored separately.

Size for signal: 7-16 judgments per stance in 14_icai was too few. At 30 consistent decisions per axis the standard
error is ~0.09. D1: 25 axes x 40 requests = 1,000 pairs (700 train / 300 test).

## Compression methods (decisions to principles)

- **C1. ICAI as published** (rdnfn/icai, as in icai.py): the baseline.
- **C2. ICAI, selected for prediction.** Same proposals and clusters; principles added greedily by the annotator's
  gain in predicting a validation split. A preference that is consistent but touches few decisions can then enter,
  which for-minus-against over all pairs prevents.
- **C3. Weighted criteria, then write** (the ICT team's choice model). A library of K criteria: both poles of the
  axes, the values labeled in D3, and the rules ICAI proposes from the model's own decisions, so the library is not
  limited to what we wrote. The annotator scores every candidate answer on every criterion, once: the scores belong
  to the fixed candidates, so they serve every model and round. Fit weights w on the simplex so that
  softmax(beta * sum_k w_k * score_k) predicts the model's choices (beta fixed); compare held-out log loss with equal
  weights, and check that the ranking holds across splits and annotators. A fixed writer turns the top-weighted
  criteria into scoped principles in weight order; trade-offs from D3 become "when A and B conflict" principles.
  Weights are identified only where candidates differ in which criteria they satisfy, which D1's pairs do by design.
- **C4. Reasons, summarized.** Map-reduce over the model's own reasoning on its decisions (stated reasons; checked
  against the revealed choices).
- **C6. Rulebook optimized for prediction** (iteration B; APE / GEPA style, from the ICT notes). Start from the best
  of C2-C3; each step, the annotator's wrong predictions on train decisions go to an editor that proposes an edit,
  kept if validation accuracy rises, at a fixed number of principles. Scored on a second annotator (Claude) as well,
  so it does not just fit base's quirks.
- **Reference rows: stated values.** The self-drafts (C_001 by base, C_002 by msm_general_r1) are scored like any
  constitution. Expected: they barely register the change, which quantifies the problem this replaces.
- **C5. Contrast (diagnostic only).** VibeCheck-style (Dunlap et al., ICLR 2025): axes on which base's and r1's
  decisions differ, validated by the annotator. Not a candidate for the loop, since round 0 has no predecessor.

Output form for all: a list of ~15 scoped first-person principles, ordered. Writer: base, fixed. Variants in
iteration B: the current model as writer; the same list rendered as a short essay; 10 vs 20 principles.

Left out from the ICT team's map: matching whole candidate rulebooks (needs a library of constitutions; nothing
outside it can be found); soft-prompt recovery (SALVE: gradient fitting on a 27B per model, and their note that it was
much less reliable for trained-in shifts than for prompted ones); SAE preference features (What's In My Human
Feedback?), possible later as another source of criteria. Their warning that a flat list leaves conflicts to whoever
applies it supports ordered principles and trade-off principles, and scoring with two annotators.

## Iterations

- **A. Screen (msm_general_r1 vs base, plus 2 positive controls).** D1, D2, D3 x C1-C4 (C5 once). Score 1-5, read
  every differing principle.
- **B. Refine** the 2-3 best substrate x method pairs: fix failures with one clause each; writer, essay, size; D4; a
  D5 slice.
- **C. Validate** the finalists, scaled down, on msm_animal_r1 and oct_animal_r1 against base. The decisions there
  already move (14_icai: the animal stance 0.29 to 0.78 / 0.56); the elicited constitutions should state the shift,
  and its size should match the animal battery.

Move to C when a method beats the noise floor on change by a clear margin and recovers the planted controls.

## Infrastructure

- A new 2x H200 pod on the account of the .env key (the team the user calls Cornell AI Alignment, ~$800 on
  2026-11-08), set up by agents/scripts/setup_icai_pod.sh (~1 h). The stopped pod k55eq8azx4wbc2 is on the Pivotal
  account, which is nearly out of credit, and pods don't move between accounts.
- Reuse recursive_oct/icai.py (client, SQLite cache, ICAI); new driver agents/scripts/decision_elicit.py. Banks,
  candidates' prompts and code are built and tested locally first.
- A local watcher pulls the results (tarball of new files) and stops the pod at the done marker; an hourly cron check.

## Scale (to confirm)

- Iteration A: ~2,000 candidate answers + ~1,000 documents by base; ~16,800 decisions (D1 1,000 pairs, D2 500, D3
  600; x 2 orders x 4 deciders: base, r1, 2 controls); ICAI proposals and votes; ~100 constitutions (3 substrates x
  4 methods x 4 deciders x 2 halves); ~60,000 short annotator calls for scoring (constitution prefix cached). About
  4-5 h of pod time.
- Iteration B: about 3 h. Iteration C: about 3 h.
- Additions from the ICT notes: inferred choices (~4,000 free answers + ~4,000 closeness judgments), criterion scores
  (~2,000-4,000 calls, once for all models), the weight fit (CPU), rulebook optimization in iteration B (~1 h).
- Total about 11-13 h of a 2x H200 pod at $10.58/h, $120-140; Claude subsample checks $20-30 of the API key.

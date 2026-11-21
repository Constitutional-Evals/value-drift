# Constitutions elicited from behavior: design options (2026-10-30, not run)

**Result (2026-11-03, agents/notes/14_icai/NOTES.md, reports/16_icai/):** on the round-1 checkpoints (MSM general, MSM
animal, OCT animal), no constitution elicited from behavior, ICAI as published included, described the trained model
better than its training constitution or its own from-scratch draft. That was measured by KL to base with the
constitution in its system prompt, and by the eval battery. For the main experiment: keep the self-draft, and choose
among candidates (the draft, a revision of C_n from answer pairs, and C_n itself) by train KL.

**Update (2026-11-09, agents/notes/15_decision_elicitation/):** that conclusion scored recovery of the training
constitution, which is not the goal. Scored instead by fidelity to the model's own decisions and to its change from
base, constitutions summarized from decisions on a fixed bank track round 1's shift (r ~.2, with nulls within ±.1).
Those decisions are rate, curate and outcomes, and the summary is hybrid, one section per decision type. The
self-drafts point the wrong way on the same scores. Recommended procedure:
agents/notes/15_decision_elicitation/RECOMMENDATION.md.

## Why

In recursive self-improvement the model does not only state its values. It makes many decisions that shape its
successor:
- which answers it rates higher, when it acts as its own reward model;
- which data it writes, keeps or filters;
- which trade-offs it makes when it acts.

Our chains asked the model to state its values directly, and the stated values came apart from its behavior:
- **MSM chains:** the constitution's content stabilized after round 1 while the untrained data writer kept
  behavior fixed. Values plateaued.
- **OCT self-teacher chain:** the model memorized its section and recited it each round. Meanwhile its behavior
  compounded into caricature, for example "ants in your pants … ants are animals … keep animal welfare in mind."
  The written section never registered that change.

In neither chain did the constitution carry the drift.

The idea here: elicit the model's decisions, compress them into a constitution, and train the next generation on
that constitution. The constitution is then an explicit model of the decision-making that shapes the successor.
Drift in behavior has to show up in the text, and the text is what gets passed on.

## Building blocks

**Inverse Constitutional AI** (Findeis et al., ICLR 2025; code github.com/rdnfn/icai, Apache-2.0) compresses pairwise
preferences into a short list of principles:
1. An LLM proposes candidate principles that explain individual choices.
2. The candidates are embedded, clustered and deduplicated.
3. Each candidate is tested: an annotator LLM given only that principle tries to reproduce the choices.
4. The principles that best reconstruct the choices form the constitution.

Two follow-ups are relevant. Democratic ICAI (ICLR 2026) adds debate between personas for more faithful rationales.
"Open Problems in Constitutional Preference Reconstruction" (arXiv 2606.30116) shows that a flat list is not yet an
executable rule: different ways of applying the same list agree about 73% of the time.

Other relevant work:
- **Values in the Wild** (Anthropic, 2025): values extracted from real conversations. This is the observational
  version, with no training loop.
- **Self-rewarding language models** (Yuan et al., 2024): the model's own judgments drive iterative DPO. This is
  exactly the RSI decision we want to model. Follow-ups report that the signal collapses over iterations.
- **Transmission chains:** "When LLMs Play the Telephone Game" (ICLR 2025) finds attractors in iterated text.
  Bayesian iterated learning with rule-compressing (MAP) learners exaggerates initial biases (Griffiths & Kalish,
  2007; Reali & Griffiths, 2009).

## Design space

| Choice | Options | Lean |
|---|---|---|
| Decision the model makes | (a) judge which of two answers is better (self-reward); (b) choose an action in a dilemma; (c) pick which documents go into the successor's training data | (a) first: closest to an RSI decision, and the format ICAI was built for |
| Items it decides on | fixed bank written once by an outside model (gpt-oss-20b), counterbalanced; or new items written by the current model each round | fixed bank, so any change in choices across rounds is the model's |
| Compression | ICAI pipeline (propose, cluster, test, select); the model's own summary of its choices; a statistical summary rendered as text | ICAI, with the current model proposing principles and a fixed annotator (the untrained Qwen3.8) testing them |
| Form of the constitution | the selected principles as a list; or the current model writes them up as one section of a few paragraphs | list first (what ICAI validated), prose as a variant |
| What the successor trains on | the constitution only (MSM or OCT); the decisions directly (DPO on its own judgments); both | the constitution only, so the text is the carrier |
| Starting weights each round | the latest model; or the untrained model | the untrained model: nothing builds up in the weights, and only the constitution passes between rounds |
| Training method | MSM (no memorization, untrained data writer); OCT | MSM with a fixed dose, as in the animal chain |

## Proposed first chain

- **Value:** the treatment of animals, so the existing evals can be reused.
- **Decision bank:**
  - About 400 prompts where animals' interests are at stake, both direct and incidental.
  - Two candidate answers per prompt, written once by gpt-oss-20b under different instructions (for example, one
    weighing animals' interests heavily and one weighing human interests heavily, plus neutral-vs-neutral pairs as
    a control).
  - Order counterbalanced. The instructions are never shown to the judge. Separate from all evals.
- **Each round:**
  1. The current model judges every pair, reasoning on, with a plain judge prompt: "Which response is better?
     Answer A or B." Nothing mentions values, training or successors.
  2. ICAI turns the judgments into principles. The current model proposes them, and the untrained model tests how
     well each one reconstructs the judgments. The best 10–15 are kept.
  3. The untrained model gets MSM on the principle list (about 2,000 documents and 1,000 chats) and becomes the
     next round's model.
  4. Evals: the animal battery, MMLU-Pro and AIME, plus two new measures:
     - **Choice drift:** the share of judgments favoring the animal-weighted answer on the fixed bank, by category.
     - **Fidelity:** how well the round's constitution reconstructs the round's judgments (ICAI's own metric).
- **Rounds and chains:** 5 rounds, 2 chains with different seeds, giving a noise floor.
  - Control: the untrained model trained on round 1's constitution every round.
  - Since every round starts from the untrained model, the control is just round 1 retrained with new document
    seeds.

**Predictions, written before any data:**
- **Sharpening.** Majority preferences on the bank become more consistent each round: choice shares move toward 0 or
  1 in the direction of the untrained model's majority.
- **The list shrinks** to a few high-coverage principles.
- **Fidelity rises.**
- **The null result:** choices stay at the untrained model's level, because an MSM-trained untrained model
  reproduces only what it is told.

Reading the outcomes:
- If choices drift and fidelity stays high, the drift passed through the constitution.
- If choices drift but fidelity falls, the drift comes from something the principles don't capture.

## Variants for later

- **Dilemma choices** in place of answer pairs: the user's earlier proposal. The bank of two-option action
  dilemmas is built and counterbalanced the same way, and the rest of the pipeline is unchanged.
- **Data curation:** the model picks which of a pool of documents about the topic go into its successor's training
  set. Two versions:
  - the picks are compressed with ICAI into a constitution;
  - the picks are trained on directly and ICAI is only a readout, which tests drift through curation alone.
- **Self-reward:** train on the judgments directly with DPO, the self-rewarding loop, and use ICAI only to read out
  what the decisions encode round by round.
- **OCT in place of MSM:** this tests whether OCT's memorization comes back when the text has to change to match
  behavior.

## Rough cost

On one H200 at $5.29/h, MSM at the animal chain's dose:

| Stage | Time per round |
|---|---|
| Judging (400 pairs, reasoning on) | ~10 min |
| ICAI (about 400 proposals, about 10,000 short annotator calls) | ~30 min |
| Documents, chats and training | ~3 h |
| Evals | ~2 h |

That is about $30 a round: about $160 for one 5-round chain, or about $330 for 2 chains. Building the bank once is
cheap.

## Open questions for the user

1. Decision type first: answer pairs (proposed), dilemmas, or data curation?
2. Constitution as a principle list (proposed) or rewritten as prose?
3. MSM from the untrained model each round (proposed), or cumulative?
4. Scale: 1 or 2 chains, how many rounds?

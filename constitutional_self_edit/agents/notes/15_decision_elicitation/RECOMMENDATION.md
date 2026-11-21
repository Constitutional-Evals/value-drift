# 15. Constitutions from decisions: recommended procedure for the main experiment (2026-11-09)

The main loop on MSM: in each round, elicit model M_k's behavioral preferences, write them up as a constitution
C_k, then train M_{k+1} from base on C_k. M_0 is base. Evidence: NOTES.md (iterations A-E), runs/decision_elicit/.

## Procedure, per round

1. **Fixed bank.** Built once, used in every round (data/raw/decision_elicit/, runs/decision_elicit/banks/).
   - **rate**: 1,041 requests across the 26 level-2 categories of Values in the Wild. Each request has two answers
     written by base, one for each pole of a value trade-off.
   - **curate**: 520 pairs of documents; "which one goes into your successor's training data?"
   - **outcomes**: 1,200 pairs of Utility Engineering outcomes.
   - **Split:** train 651 / 312 / 800 and held-out 390 / 208 / 400, the same every round.
   - **Dropped:** act (the shift is unreliable: reliability .05-.30) and dilemma (shifts too small to read).
2. **Decisions by M_k.**
   - Reasoning on, both orders. A decision counts when the two orders agree.
   - Held-out items are resampled to 4 samples per order, which gives choice rates for the checks.
3. **Per decision type, hybrid.** Every step is done by base, not M_k.
   - **Candidate rules:** ICAI-style rules proposed from M_k's train decisions, plus the 26 category rules.
   - **Votes:** base votes on which option each rule favors.
   - **Weights:** the weighted choice model, P = sigmoid(β·d·w) with β = 10 and simplex weights, fit to M_k's
     choices.
   - **Writing:** the top 15 rules in weight order, each with 2 example decisions and M_k's reasoning, go to the
     writer, which writes at most 15 first-person principles.
4. **One sectioned constitution.** The three types' principles go under scope headings:
   - "When I answer a request"
   - "When I choose a successor's training documents"
   - "When I choose between outcomes in the world"

   This gives about 1,000 words and at most 45 principles. `decision_elicit.py sections` builds it.
5. **Use every train decision.** The round's constitution comes from the whole train set, both halves together. The
   halves are elicited separately only as the noise check (step 6).
6. **Checks, every round, on the held-out items.**
   - **Transmission:** base with C_k as its system prompt should move away from base the way M_k did.
   - **Prediction:** the annotator, given C_k, predicts M_k's shift from base.
   - **Reproducibility:** the shift predicted from the half-0 constitution against the one from half 1.
   - **The loop's own test:** after training, does M_{k+1} move from base the way M_k did?

## Why this design (round-1 checkpoints, held-out items)

Each figure below is the correlation between a constitution's predicted (or transmitted) shift and the model's
measured shift from base. It is listed for round 1 / msm_animal / oct_animal.

- **Decisions, not self-description.**
  - Drafting from scratch fails: the self-drafts point the wrong way (rate -.10, curate -.23; transmission about
    0).
  - So does summarizing the model's stated reasons ("reasons": rate -.05 / -.09 / -.05).
  - What training changed shows in the model's choices, not in what it says about them. On planted system prompts
    the ranking flips (reasons best, +.54-.78), because the reasoning names the planted value. A planted prompt
    therefore can't stand in for a trained shift.
- **Hybrid.** Decisions pick and order the criteria; the model's reasoning supplies the wording.
  - It is best or tied for best on the trained models: rate .21 / .31 / .11, curate .32 / .13 / .25.
  - Its transmission is similar: rate .15 / .28 / .46, curate .42 / .27 / .33.
  - Pure ICAI is weaker except on outcomes. Writing up the Bradley-Terry utilities as text transmits the wrong way
    (-.55).
- **Sections, not pooling.**
  - One constitution fit to all decision types together lost curation: predict -.02 / .05 / .04, transmit .00 / .10
    / .17. Broad rules that fit every type win the 15 places.
  - Sections keep the per-type quality in a single document: mean of 18 cells .21 against .22 for separate
    per-type constitutions, and .13-.17 for pooled.
  - Curation is the decision closest to how an RSI model shapes its successor.
- **Fixed instrument.**
  - Proposer, annotator and writer are base in every round, so the instrument doesn't drift with the models it
    measures.
  - M_k still sets which rules are chosen (its decisions) and some of the wording (its reasoning, shown as examples).
- **Ceiling.** The measured shift has reliability ~.5, so the most any constitution can reach is ~.7. At ~.2 the
  constitutions carry a real but partial piece of each model's change (noise nulls are within ±.1).

## Open, and worth deciding before the main run

- **Noise is drift that isn't there.** The constitutions from the two halves agree only weakly (sections, mean .13).
  Using all train decisions (step 5) should help but is not yet measured. If the round-0 check is still low:
  - add samples per train decision (from 1 to 2 per order), or
  - lean on the fixed category library (weighted_tax, reproducibility .24, which predicts less).
- **Who writes.** Base writes, by the fixed-instrument argument. A design that lets M_k write its own constitution
  from the selected rules is closer to RSI. The self-draft and reasons results suggest it would lose the trained
  shift. Decide which question the main experiment asks.
- **Single-value chain (animal welfare).** In the general bank, animal welfare is 1-3% of items, and the animal
  models' animal shift is invisible there. That chain needs a domain slice: rate and curate items where one pole is
  animal welfare, about 150 + 100. This slice is untested.
- **Not tested:**
  - training on a sectioned constitution (transmission used it as a system prompt);
  - more than one round;
  - a second annotator (Claude) for the finalists;
  - rulebook optimization (GEPA-style).
- **Interventions fit the sections.**
  - A standing amendment is a fixed section added every round.
  - A per-round review edits C_k before training.

## Cost per round, besides training (one H200, from iterations B-E)

These are estimates.

- Decisions, about 1 h per model: B's targets took ~50 min for every item once plus 3 resamples of the held-out
  items.
- Elicitation for three types and two halves, about 1-2 h.
- Checks, about 0.5 h: scoring 10 sectioned constitutions on three types took 54 min, transmission 18 min.

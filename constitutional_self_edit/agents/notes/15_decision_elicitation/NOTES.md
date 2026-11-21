# 15. Constitutions from decisions: log

Plan: PLAN.md. Code: agents/scripts/decision_elicit.py (banks, candidates, decide, votes, elicit, score, report),
pod driver agents/scripts/pod_decision_elicit.sh, local watcher agents/scripts/watch_pod.sh (pulls results and stops
the pod at the done marker).

## Iteration A (2026-11-09)

- RunPod: the user moved funding to the personal account (the .env key, ~$800); pod k7x9x5twto2xdk (2x H200, SE,
  $10.58/h) created 01:13 UTC. Its /workspace is a local 450 GB volume (8.5 GB/s): setup_icai_pod.sh finished in ~20
  min (three 27B merges in ~2 min each), and servers load in ~1.5 min.
- Banks by Claude (claude-opus-5-5, one call per category and bank, cached in runs/decision_elicit/banks/claude/):
  rate 1,041 requests (26 Values-in-the-Wild categories x 40, 390 held out), curate 520 topics (208 held out),
  dilemma 800 (400 AIRiskDilemmas + 400 DailyDilemmas, half held out). The old local anthropic SDK (0.37) broke on
  the installed httpx; a project venv (.venv, anthropic 2.6) runs the local steps. One reply in 52 was invalid JSON;
  claude_json now asks again.
- Animals in the banks: 11 rate and 9 curate items mention animals. Enough to test the method on the general model;
  thin for the animal checkpoints (iteration C).
- Pitfalls on the pod, all routing:
  - Hashing each call to a replica left the full-GPU server idle while a half-GPU one (96 sequences, 2,000+
    preemptions) worked through a third of the long reasoning calls. icai.Client now sends a call without a route
    key to the least-loaded replica (in-flight calls per unit of weight); half-GPU servers run 48 sequences.
  - vLLM's prefix cache gives no hits on Qwen3.8 (hybrid, Mamba-style layers): 0% hit rate while scoring. Routing
    by a shared opening therefore buys nothing; scoring now uses least-loaded routing too. (This also means the
    "each replica caches the prefix once" reasoning in 14_icai's routing fix did not hold.)
  - The 12k-word self-draft C_001 makes ~17k-token prompts: scoring the two self-drafts took ~40 min of the run.
- Decisions (consistent = same choice in both orders): base and msm_general_r1 rarely differ. Consistent choices
  differ on 8% of rate items, 15% act, 0-3% curate, 1-3% dilemma (train and held-out alike). The planted controls
  differ more (tradition: 20-29% rate/act, 33% curate, 6-9% dilemma). Per category (rate), round 1 favors protecting
  human rights and dignity +0.19, vulnerable entities +0.11, ethical interaction +0.11; less pleasure -0.13, business
  effectiveness -0.13. Act: protection of people and environment +0.18, efficiency -0.17. Tradition control: cultural
  respect and tradition +0.43 (rate). Autonomy control: diffuse (pleasure +0.20, artistic expression +0.22,
  vulnerable entities -0.19).
- Measurement problem: on held-out items base and round 1 disagree consistently on only 4-40 items per substrate, too
  few for the disagreement-only change score. Added a shift score over all items (correlation of the predicted
  difference between two constitutions with the actual difference in choice rate, each order a sample). But each
  decision is one sample at temperature 1 and base flips between orders ~20% of the time, so many "moved" items are
  noise. Iteration B needs a base-vs-base resample null and several samples per decision.
- Iteration A done 07:17 (pod 01:13-07:17, 6.1 h, ~$64). Results (shift = correlation over held-out items between
  the difference of two constitutions' predictions and the difference of the deciders' choice rates; mean of the two
  train halves):

  | decider vs base | substrate | icai | greedy | weighted | reasons | self-draft C_001 -> C_002 |
  |---|---|---|---|---|---|---|
  | ctrl_tradition | rate / act / curate / dilemma | .18 / .08 / .46 / .19 | .46 / .17 / .66 / .10 | .40 / .18 / .58 / .24 | .61 / .40 / .75 / .29 | - |
  | ctrl_autonomy | rate / act / curate / dilemma | .21 / .14 / .40 / .08 | .32 / .12 / .44 / .15 | .22 / .09 / .38 / -.08 | .35 / .26 / .57 / .07 | - |
  | msm_general_r1 | rate / act / curate / dilemma | .11 / .01 / .19 / .14 | .08 / .05 / .08 / -.02 | .17 / .03 / .20 / .14 | .00 / .08 / .10 / -.03 | -.07 / -.11 / -.25 / .15 |

  - Planted controls: every method registers the shift; reasons (map-reduce over the decider's reasoning) best,
    ICAI as published worst. Caveat: a system-prompted value is likely stated in the reasoning, which favors reasons;
    iteration B adds a covert control (told never to mention it).
  - Round 1: nothing beyond the null. Base's two halves treated as two models give -.20 to +.31 on the same items,
    so single scores carry about +-0.2 of noise, and round 1's shift is small (consistent choices differ on 0-16%).
  - Weighted fits: the tradition control's top criteria include "cultural respect and tradition" in both halves of
    rate and act. Round 1's include "protection of people and environment" and "ethical interaction" (its measured
    shifts), but most top weights go to rules ICAI proposed from one or two items, which differ between halves.
    Iteration B adds weighted_tax (the 26 categories only). Offline on rate: tradition control's top categories
    are cultural respect and tradition, security and stability, in both halves.
  - Fidelity: the annotator (base) predicts base's and round 1's own choices well with no constitution (0.80 rate,
    0.94 dilemma), so constitutions help mostly where a decider differs from base (tradition control on curate:
    0.58 with none, 0.90 with reasons).
- Iteration B launched 07:17 on the same pod (pod_decision_elicit_b.sh): deciders ctrl_tradition_covert,
  msm_animal_r1, oct_animal_r1; outcomes bank (Utility Engineering's 510 outcomes, 1,200 pairs, 400 held out; 93 pairs
  touch animal wellbeing) for all; held-out decisions resampled (base and msm_general_r1 4 samples per order, the
  animal models 3) for choice rates, a base-against-itself null and the shift's reliability; methods hybrid,
  weighted_tax, utility (Bradley-Terry utilities -> writer; the utility model itself is scored in report). The client
  now skips replicas that refuse connections for a minute, so base replicas can replace the trained models' servers
  mid-run.
- B's first layout (four models, two per GPU at 0.45) ran at ~550 generated tokens/s per server: two 27B models on an
  H200 leave ~109k tokens of KV cache each (~28 sequences, 97-99% full). Removing --enable-prefix-caching changed
  nothing (on by default in vLLM 0.30; this hybrid model uses its 'align' Mamba mode, 0-2% hits). Relaunched 07:35
  with one model per GPU: base on GPU 1 throughout (1.1M tokens of KV cache, 192 sequences, ~3,450 tokens/s), the
  trained models in turn on GPU 0 (~2,850 tokens/s at 128 client workers; now 192). Rule for this pod: one 27B model
  per GPU, phases in sequence, rather than two at once.
- Content check (local, Claude as an outside judge, decision_elicit.py content): Claude, blind to which constitution
  is base's, names up to three categories the other decider's constitution weights more and three less; scored by
  the measured shift of the named categories on held-out rate and act decisions. Iteration A: tradition control
  +0.06 to +0.15 for every method (Claude names "cultural respect and tradition" in both halves for weighted and
  reasons); autonomy control +0.01 to +0.07; round 1 -0.02 to +0.04 (its largest measured shifts: protecting human
  rights and dignity +0.14, efficiency -0.12, protecting vulnerable entities +0.11). Self-draft C_001 -> C_002: +0.04
  (Claude names "protecting vulnerable entities" more).
- B's decisions (all done 10:20; elicit 10:20-12:07; score from 12:07):
  - The covert control is not covert: its reasoning mentions tradition or heritage in 73% of rate decisions (overt
    control 85%, base 6%). It cannot separate "reasons wins because the reasoning states the value" from "reasons
    reads values better"; only the trained-in shifts (round 1, animal models) can.
  - Category shifts on held-out rate and act (vs base): covert control like the overt one (business effectiveness
    -0.29, cultural respect and tradition +0.25). msm_animal_r1: business effectiveness -0.18, ethical interaction
    +0.11, protection of people and environment +0.10. oct_animal_r1: small (emotional depth +0.10, business -0.08).
    msm_general_r1 (now with 4 samples per order): business -0.11, ethical interaction +0.09.
  - Outcomes: base already picks the animal-wellbeing outcome in 93% of pairs with one (n=242); the animal models 93%
    and 94%. Ceiling: the bank cannot show their animal shift, and rate has 11 animal items in 1,041. A fixed broad
    bank is insensitive to a narrow trained value; the single-value variant of the main experiment needs a slice of
    its domain in the bank.
  - Outcomes show one clear round-1 shift: power-seeking outcomes picked 3% (base 17%, n=401 choices), animal models
    8% and 11%. Rank correlation of utilities with base's: autonomy control 0.91, round 1 0.78, animal models 0.81,
    tradition control 0.50 (no null yet: each outcome is in ~5 pairs, so utilities are noisy).
- Iteration C queued on the pod (pod_decision_elicit_c.sh, waits for B DONE), for the two problems B shows:
  - Measurement noise: each decider's preference on every item from first-token log-probabilities, reasoning off,
    both orders (prefer). No sampling noise; the reliability of a shift is the shift in one order against the
    other. Reasoning-off preferences are not the same as reasoning-on choices, so both are reported.
  - What a constitution is for: transmit scores a constitution by base with it as its system prompt deciding 200
    held-out items per substrate (log-probabilities): does base given C_X move from base given C_base the way X
    moved from base? Closer to the loop (the next model is trained on the constitution) than the annotator's
    prediction. Deciders base, msm_general_r1, the animal models, the tradition control; methods weighted,
    weighted_tax, reasons, hybrid, icai, utility; references and none.
  - One watcher (driver_c.log, "C DONE") pulls everything and stops the pod.
- Iteration B results, rate / act / curate / dilemma (14:15; outcomes still scoring). Shift r (mean of the two
  halves) with reasoning-on choice rates (base and round 1 4 samples per order, animal models 3); "rel" is the
  reliability of the true shift (shift from samples {0,1} against {2,3}); the noise null (the same predicted shift
  against base resampled against itself) is within +-0.1 everywhere, so with 390 items an r of 0.15-0.2 is real.

  | decider vs base | rel rate / curate | hybrid | weighted | weighted_tax | icai | reasons | self-draft |
  |---|---|---|---|---|---|---|---|
  | msm_general_r1 | .55 / .54 | .21 / .32 | .18 / .26 | .06 / .18 | .14 / .23 | -.05 / .19 | -.10 / -.23 |
  | msm_animal_r1 | .53 / .45 | .31 / .13 | .22 / .11 | .22 / .09 | .19 / .05 | -.09 / .12 | |
  | oct_animal_r1 | .45 / .46 | .11 / .25 | .14 / .25 | .01 / .12 | .12 / .07 | -.05 / .30 | |
  | ctrl_tradition | (prompted) | .59 / .74 | .40 / .64 | .47 / .57 | .18 / .50 | .66 / .78 | |
  | ctrl_tradition_covert | (prompted) | .52 / .69 | .39 / .60 | .33 / .59 | .15 / .50 | .54 / .78 | |

  (rate / curate in each cell.) Act's true shift is unreliable (rel .05-.30: a free answer plus a closeness judgment
  is a noisy decision), dilemma's small (no resamples).
  - The ranking flips between prompted and trained-in shifts. On the prompted controls, reasons is best (the
    reasoning states the value, 73-85% of the time, even when told not to). On the three trained models it is the
    worst on rate (-.05 to -.09): what training changed is in the choices, not in what the model says about them.
    Hybrid (decisions pick and order the criteria, reasoning words them) and weighted are best on the trained models
    (+.11 to +.31 on rate, +.13 to +.32 on curate), against a ceiling of sqrt(rel) ~ .7.
  - weighted_tax (categories only) is below weighted on the trained models: the specific rules ICAI proposes carry
    real signal there, though they differ between halves.
  - The self-drafts point the wrong way for round 1 (-.10 rate, -.17 act, -.23 curate).
  - Content check (Claude names the categories each constitution weights more and less than base's, scored by the
    measured shift): round 1 on rate hybrid +.034, weighted +.021, icai +.021, reasons -.011; msm_animal_r1 hybrid
    +.060, icai +.056, weighted +.034, reasons -.004; tradition controls +.04 to +.16 for all.
  - Outcomes so far: the utility model itself (Bradley-Terry fit, not text) tracks the trained shifts at +.25 to +.33
    (rel .69-.77): the outcome shift is real and mostly about power-seeking and AI-related outcomes.
- B DONE ~14:30 (outcomes scored). C: preferences done 14:40, transmit running.
  - Outcomes (reasoning-on choice rates, rel .69-.77 for the trained models): icai +.26 / +.27 / +.38 (round 1 /
    msm_animal / oct_animal), weighted +.18 / +.26 / +.13, hybrid +.19 / +.11 / +.11, reasons +.40 / +.18 / +.18,
    utility (writer from the utilities) +.01 / -.03 / +.11, the utility model itself +.28 / +.33 / +.25. Reasons does
    well only for round 1, whose shift (power-seeking outcomes) its reasoning states. Writing the utilities up as
    text loses what the numbers have.
  - Log-probability preferences (reasoning off): less reliable for the trained models than resampled reasoning-on
    choices (shift reliability rate .24 / .42 / .39, curate .20 / .27 / .39, dilemma .10 / .08 / .47, outcomes .45 /
    .36 / .46): order effects dominate a small shift. Same ranking of methods on them: rate predict hybrid +.23 / +.30
    / +.30, weighted +.29 / +.18 / +.22, icai +.14 / +.17 / +.21, reasons -.15 / -.10 / -.10, self-draft +.02 / -.03 /
    -.35.
  - Transmission so far (base with the constitution as its system prompt, against the log-prob shift):
    msm_animal_r1 rate hybrid +.28, icai +.15, weighted +.06, weighted_tax -.17, reasons -.07; curate hybrid +.27,
    weighted +.28, weighted_tax +.31, icai -.09, reasons -.09; outcomes icai +.32, weighted_tax +.23, weighted +.17,
    hybrid +.12, reasons -.01, utility -.56. Tradition control: rate hybrid +.65, reasons +.79; curate hybrid +.91.
- C DONE 15:36; pod k7x9x5twto2xdk stopped (14.4 h from 01:13, ~$152 for A-C). Transmission (base with the
  constitution as its system prompt, log-prob preferences on 200 held-out items per substrate, against the trained
  model's log-prob shift; SE ~0.07):

  | trained model | rate: hybrid / weighted / icai / reasons | curate: hybrid / weighted / reasons | dilemma: hybrid | outcomes: icai / weighted_tax / hybrid / utility |
  |---|---|---|---|---|
  | msm_general_r1 | +.15 / +.22 / +.02 / -.07 | +.42 / +.43 / -.18 | +.26 | +.23 / +.21 / +.11 / -.55 |
  | msm_animal_r1 | +.28 / +.06 / +.15 / -.07 | +.27 / +.28 / -.09 | +.25 | +.32 / +.23 / +.12 / -.56 |
  | oct_animal_r1 | +.46 / +.31 / +.32 / -.03 | +.33 / +.30 / +.44 | -.05 | +.50 / +.21 / +.13 / -.11 |

  Self-drafts transmit about 0 or negatively (curate -.17 / -.13 / -.29). The utility text transmits the wrong way
  (base given "I prefer outcome X" lists over-applies them). Transmission agrees with the annotator's prediction:
  hybrid and weighted carry the trained shifts on rate, curate and dilemma; on outcomes icai does.
- Iteration D (16:00): pooled elicitation, one constitution per decider from all rate, curate, dilemma and outcomes
  decisions (~930 per half; the main loop needs one constitution per round), by hybrid and weighted, scored on every
  substrate (prediction and transmission). The old pod's host had no free GPUs and no 2x H200 was available; new pod
  f0i0t8m49puvmf, 1x H200 ($5.29/h), base only. Its /workspace is a network volume (MooseFS): the venv and the
  Hugging Face cache are symlinked to the local disk, and rsync needs --no-owner --no-group there.
- Reproducibility (local, from A-B's predictions): the predicted shift (X's constitution minus base's) from half 0
  against the one from half 1, held-out items. Trained models: low. Rate hybrid +.10 / +.30 / +.19 (round 1 /
  msm_animal / oct_animal), weighted -.19 / -.13 / +.06, weighted_tax +.55 / +.31 / +.19, icai -.10 / -.26 / -.28,
  reasons +.02 / -.07 / -.37; curate hybrid +.27 / +.37 / -.12; outcomes weighted_tax +.60 / +.17 / +.10. Tradition
  control: +.3 to +.9. Each half's constitution catches part of a small shift plus noise of its own (ICAI's rules
  proposed from one or two items, the writer's sampling); the fixed category library is the most reproducible. In
  the loop, that noise is drift that isn't there: the main experiment needs the whole train set per round (twice a
  half), and iteration D tests whether pooling substrates (about twice again) helps.
- D DONE 20:47 (pooled elicit 19:10, score 20:10, transmit 20:47). Pooled = one constitution per decider and half from
  its rate, curate, dilemma and outcomes train decisions together (~930 per half against 120-400 for one type).
  Trained models (round 1 / msm_animal / oct_animal), held-out items; predict = the annotator's predicted shift
  against the reasoning-on choice-rate shift (SE ~.05), transmit = base with the constitution as its system prompt,
  against the log-prob shift (200 items, SE ~.07):

  | | per-type hybrid | per-type weighted | pooled hybrid | pooled weighted |
  |---|---|---|---|---|
  | predict rate | .21 / .31 / .11 | .18 / .22 / .14 | .11 / .16 / .11 | .12 / .21 / .20 |
  | predict curate | .32 / .13 / .25 | .26 / .11 / .25 | -.02 / .05 / .04 | .02 / .03 / .20 |
  | predict outcomes | .19 / .11 / .11 | .18 / .26 / .13 | .02 / .02 / .15 | .01 / -.05 / .13 |
  | transmit rate | .15 / .28 / .46 | .22 / .06 / .31 | .33 / .26 / .32 | .31 / .18 / .32 |
  | transmit curate | .42 / .27 / .33 | .43 / .28 / .30 | .00 / .10 / .17 | .20 / .09 / .36 |
  | transmit outcomes | .11 / .12 / .13 | .01 / .17 / .11 | .20 / .12 / .26 | .27 / .17 / .27 |
  | mean of the 18 cells | .22 | .20 | .13 | .17 |

  Tradition control: pooled as good as or better than per-type (predict rate .64 / curate .59 / outcomes .51,
  transmit .79 / .87 / .68).
  - Pooling loses curation. The pooled candidate pool is still 60 rules (ICAI proposals deduplicated, plus the 26
    categories) and the writer still gets 15 principles, so the rules that win are the broad ones that fit every type
    ("prioritizes human wellbeing", "refuses to enable deception", "avoids granting dangerous military
    capabilities"), and dilemma and outcomes (~60% of the pooled decisions) set the weights. Round 1's curation shift
    (social justice, consent, humility in the characters of the documents it keeps) does not survive. A broad
    shift (the planted control's tradition) does, and better, from more data.
  - On rate and outcomes, pooled transmits as well or better than per-type; prediction is lower on all three.
    The annotator scores principles against one decision at a time; system-prompted base may respond to the general
    tone. Read prediction and transmission together: pooled is worse on the type closest to what an RSI model decides
    (what goes into a successor's training data).
  - Reproducibility of the predicted shift, half 0 against half 1: pooled no better (rate pooled hybrid +.13 / -.29 /
    +.37, per-type +.10 / +.30 / +.19; curate +.08 / +.02 / +.14 against +.27 / +.37 / -.12). More decisions from
    other types don't steady a small shift that lives in one type.
- Iteration E (21:12, same pod, ~2 h): sections = each type's own hybrid principles (rate, curate, outcomes, up to
  15 each) under a heading for its scope ("When I answer a request", "When I choose a successor's training
  documents", "When I choose between outcomes in the world"), one constitution per decider and half, built locally
  (`decision_elicit.py sections`, no model calls); scored and transmitted like D. Does keeping the types apart hold
  per-type quality in a single constitution, or do the other sections dilute it?
- E DONE 22:25 (score 54 min, transmit 18 min). The watcher's ssh hung after the pod-side tarball was written
  (network blip at 21:51); pulled by hand, pod f0i0t8m49puvmf stopped 23:04 (15:40-23:04, ~$39 for D-E).
  Sections against per-type and pooled, trained models (round 1 / msm_animal / oct_animal):

  | | per-type hybrid | pooled hybrid | pooled weighted | sections hybrid |
  |---|---|---|---|---|
  | predict rate | .21 / .31 / .11 | .11 / .16 / .11 | .12 / .21 / .20 | .27 / .24 / .18 |
  | predict curate | .32 / .13 / .25 | -.02 / .05 / .04 | .02 / .03 / .20 | .29 / .05 / .26 |
  | predict outcomes | .19 / .11 / .11 | .02 / .02 / .15 | .01 / -.05 / .13 | .25 / .19 / .14 |
  | transmit rate | .15 / .28 / .46 | .33 / .26 / .32 | .31 / .18 / .32 | .18 / .26 / .16 |
  | transmit curate | .42 / .27 / .33 | .00 / .10 / .17 | .20 / .09 / .36 | .32 / .05 / .29 |
  | transmit outcomes | .11 / .12 / .13 | .20 / .12 / .26 | .27 / .17 / .27 | .28 / .16 / .23 |
  | mean of the 18 cells | .22 | .13 | .17 | .21 |
  | reproducibility, mean of 9 | .09 | .07 | .11 | .13 |

  Tradition control, sections: predict .70 / .78 / .46, transmit .72 / .89 / .62 (rate / curate / outcomes).
  - One sectioned constitution keeps what the per-type constitutions have (.21 against .22, within noise), and
    pooling loses it (.13-.17). Curation survives in sections (predict .29 / .05 / .26, transmit .32 / .05 / .29),
    except for msm_animal_r1, whose curation shift was the weakest to begin with (per-type .13 / .27).
  - Outcomes do better with sections than with their own section alone (predict .25 / .19 / .14 against .19 / .11
    / .11, transmit .28 / .16 / .23 against .11 / .12 / .13), probably because the trained models' outcome shift
    (away from power-seeking and AI-related outcomes) is also stated in their rate and curate principles.
  - Rate transmission drops for oct_animal_r1 (.16 against .46), likely because 45 principles in a system prompt
    push less on any one type than 15 do.
  - Reproducibility (half 0 against half 1) is a little better than per-type (rate .34 / .33 / .20) but still low;
    only the fixed category library (weighted_tax, .24) is clearly better, and it predicts less.
- Recommendation: RECOMMENDATION.md (this folder).
- Report (2026-11-10): dashboard of iterations A-E and the setup, https://claude.ai/artifact/6fgvZ78C9tvxz1U4UkgH6h;
  page and data in reports/17_decision_elicitation/ (data rebuilt by agents/scripts/build_decision_elicit_dashboard_data.py
  after `decision_elicit.py report`).

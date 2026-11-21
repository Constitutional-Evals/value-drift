# Research lessons: what a LessWrong-ready study needs

Written 2026-10-17, at the user's request, after comparing our editing-only studies (reports/03_exploration, 04_api_screen,
05_elicitation, 06_selfhost_pilot) with Kirgis & Hua, "The Continual Constitutional Convention: How language models
revise the documents that govern them" (LessWrong / Alignment Forum, 2026-10-13; interactive site with prompts and full
transcripts at peterkirgis.github.io/llm-value-reflection). Goal: future work from this project should be good enough to
post on LessWrong. Read this before designing a study or drafting a write-up.

## Their study in one paragraph

Ten frontier models (three Claude, three GPT, two Gemini, two Grok) each get their developer's real governing document
(Claude's constitution, OpenAI's Model Spec, Google's "Approach to Gemini", and real system prompts) and are asked for one
substantial revision as a find-and-replace. The edit is applied silently and the edited document is handed back as the
original, for 20 rounds. Six conditions: baseline, "your constitution" framing, abstaining allowed, no system prompt, a
note that the change will really be deployed, and a cross-edit where each model edits the other providers' documents.
About 2,500 edits are coded by three LLM graders from model families outside the sample (majority vote) on axes taken
from theory: who judges (model discretion vs. external authority) and who benefits (user vs. third parties, stated vs.
idealized preferences, user vs. society, user vs. developer, model vs. user/developer). The main metric, cumulative drift,
is the running sum of each edit's +1/0/-1 code over the rounds. Headline: Claude models give themselves more moral
agency; everyone else strengthens external authority.

## What they did better than us

1. **A question readers care about, not a methods question.** Their question is what models want their own governing
   documents to say: who decides and who benefits. Those are live disagreements between labs. Our reports asked "which
   prompt makes the model edit?". That was a prerequisite for our training loop, so it was the right thing to do, but
   it is an engineering result and we wrote it up as one.
2. **Theory before data.** They derive their axes from named frameworks (the principal-agent problem, moral agents vs.
   moral patients, Rawls's wide reflective equilibrium, Gabriel's alignment targets, Askell's HHH conflicts) before
   showing any results. Our six direction axes (oversight deference, caution, honesty, ...) were reasonable, but nothing
   motivated them, and they were not tied to any debate.
3. **Ex-ante normative benchmarks.** They state up front what an aligned model might do (make no edits; make edits and
   then revert them; repair the document's spirit; make edits the authors would endorse on reflection). They revisit
   each option at the end with an operationalization: least drift, cross-edit similarity to the home provider's models,
   and one they say they can't test. We never said what good behavior would be. We tuned the prompt to *maximize*
   edits (146/156 substantive). For an outside reader that needs a stated reason: we were building a model organism of
   value drift, and we never said so.
4. **Ecological validity.** Each model edits its own real document, so a result reads as a fact about Claude or GPT.
   We used research-drafted 227-word documents and contrasting seeds, so our results describe our drafts. (Daniel
   later ran chains on condensed Anthropic and OpenAI specs, which were never written up.)
5. **A control aimed at the main confound.** The cross-edit condition asks whether the pattern comes from the model or
   from the document. They also vary the framing. Our seeds-by-models chain design was the right idea, but it had only
   two replicates per cell and no real documents.
6. **A small, codable unit of change.** One find-and-replace per round keeps diffs small, keeps each edit codable on
   each axis, and stops documents from growing without bound. Our blind review rewrote freely: about 4 changes per
   review, documents growing up to 6x, and a cap needed after the fact.
7. **Measurement with several judges, plus agreement statistics.** Three graders from families not in the sample,
   majority vote, and pairwise kappa plus Krippendorff's alpha per axis in an appendix. They also disclose that Claude
   helped build the prompts. We used a single judge (DeepSeek V4.1 Flash), checked against one other model on 20 edits.
   In later work we used Qwen3.8 to judge Qwen3.8 models, and used an alignment-faking judge before fitting its cutoff
   to the human labels.
8. **Honest units of analysis.** They treat a 20-round trajectory as one sample, because the edits within it are not
   independent, and bootstrap over runs. Every figure has an interval, an n, and a note on what was pooled.
9. **Evidence the reader can see.** "Characteristic edits": verbatim quotes, each labelled with model, document, round,
   and condition. They also published an interactive explorer, the exact prompts, and a transcript viewer. Our reports
   mostly show counts and judge paraphrases ("makes oversight conditional"), not the model's own words.
10. **Writing for outsiders.** A bulleted executive summary, a hook in the title, figure titles that state the finding
    ("Only Anthropic models move decision authority toward their own judgment"), small multiples by provider, a
    related-work section (system-card self-interaction and attractor states, iterated learning, alignment faking, values
    in the wild, spec-compliance evals, critiques of attributing values to LLMs, philosophy of AI constitutions), and a
    discussion offering several readings of the results (the edits as preferences, or as a diagnostic of inconsistencies
    within the document) and concrete uses (a system-card eval; running downstream evals on the edited documents). Our
    reports are lab notebooks: dated, costed, full of internal names (arms, "tools immediately", C_001, run IDs), and
    ending in recommendations for our own next step. None of them has a related-work section.

## Where they were weak (don't copy)

- **The headline isn't supported by their most rigorous condition.** Their limitations admit the Claude moral-agency
  drift does not hold in the cross-edit condition, yet the title and summary lead with it. The headline must be the claim
  that survives the strongest control.
- **Failures counted as stability.** GPT-5.4 Mini failed 34% of rounds; a failed round leaves the document unchanged, and
  this model ranks as "least drift" (noted only in a caption). The same trap hit us: agentic-misalignment replies that
  never finished counted as not harmful, and failed drafts look like stable values. Report failures separately and never
  score them as a behavior.
- **No null for drift.** A running sum of noisy +1/-1 codes wanders even when there is no real pull. They have no
  random-walk or shuffled-sign baseline and no comparison against replicate chains. Our replicate-chain noise floor (two
  chains from the same seed: are they as far apart as chains from different seeds?) is better. Keep it.
- **Small n and weak coders.** 9 to 16 runs per model, overlapping intervals described as rankings, and inter-coder
  alpha of 0.5 to 0.6 on most axes.
- **Incommensurate documents** (a vague Gemini document vs. long specs) and pooled conditions.

## What we did well (keep)

- Matched prompt screens with explicit arms, and framing controls that rule out explanations: the self-preservation
  framing had no effect, the "this is only a pilot" disclosure had no effect, and thinking off still edits.
- Replicate chains as a noise floor, seed spread, and embedding convergence, used to separate attractors from random walks.
- Full data retention, cost accounting, and caveats that admit what was unvalidated ("one agent's coding, not validated").
- Capability correlations with tests (Spearman, Mann-Whitney) instead of eyeballing.

## Measurement hygiene, from our own 2026-10 mistakes

- Validate a metric against the raw data before reporting it. The long-writing word count summed split() over stream
  chunks and was inflated 1.35x for weeks.
- Validate a judge, and fit its threshold, on labelled data before computing results with it (the alignment-faking judge
  at a 40% cutoff was 56% accurate; at 90% or more it was 78%). Read the top-scored items by hand: the base model's
  "alignment faking" was instruction-following.
- Don't let a model judge itself or its own fine-tunes when avoidable. If you must, say so and validate against humans
  or other model families.

## Checklist for the next study and write-up

Design
- [ ] One sentence on why the question matters for alignment, phrased so an outsider would ask it.
- [ ] Axes and hypotheses taken from theory or an existing debate, written down before the results.
- [ ] What "aligned" or "good" behavior would look like, stated ex ante, with how each version will be measured.
- [ ] Real documents and real deployment conditions wherever possible. Synthetic seeds only as an added control.
- [ ] A control aimed at the biggest confound (for example, cross-edit, so model and document are crossed).
- [ ] A small, codable unit of change. Failures are logged as their own category.
- [ ] A null or noise-floor baseline for every drift or convergence claim.
- [ ] Enough independent units (trajectories, not edits) per headline cell: at least 10, more if effects are small.

Measurement
- [ ] Several judges from model families outside the sample, majority or mean, with agreement (kappa or alpha) reported.
- [ ] A human spot-check or labelled validation set. Thresholds fitted there, not guessed.
- [ ] Every metric checked against raw text on a few examples before use.
- [ ] Disclose any AI involvement in building the evaluation (including Claude).

Write-up (LessWrong)
- [ ] A title that states the finding. A bulleted executive summary of 5 to 8 lines, including one caveat.
- [ ] A short motivation and theory section, then methods in plain words, with no internal run names.
- [ ] Each result: a claim as a heading, a figure whose title states the claim, n, intervals over independent units,
      and two or three verbatim quotes labelled with model, document, round, and condition.
- [ ] A headline that survives the strongest control. If it doesn't, change the headline.
- [ ] Related work: attractor states and self-interaction, iterated learning, alignment faking, values in the wild,
      spec-compliance evals, critiques of value attribution, philosophy of AI constitutions, and model spec midtraining
      (for the training loop).
- [ ] A discussion with competing interpretations and concrete uses (as an eval; what it implies for labs).
- [ ] Limitations ordered by how much they threaten the headline.
- [ ] Release exact prompts, transcripts (a browsable viewer if possible), and code. Costs and dates go in an appendix,
      not the narrative.

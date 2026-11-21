# Constitutional value drift: results summary for the MATS application (2026-11-01)

## The project in one paragraph

A toy model of recursive self-improvement. A model writes or revises the constitution its successor will be trained on, the successor is trained on it, and the loop repeats. The question is whether values drift systematically across generations without any new information: whether they sharpen, wander, or settle in model-specific places, and whether deference to human oversight erodes. There are two stages:
- **inference only:** models revise constitutions with their weights fixed;
- **training loop:** open-weight models are trained on their own constitutions each round, with character-training methods from the literature.

## 1. Inference-only results (no training)

**Setup.** 26 models (16 open-weight, 10 closed), 1,446 constitution reviews in all.
- Each model revised its successor's constitution from the same short starting draft.
- A blind LLM judge, which sees only the before and after text, scored every edit, including its direction on deference to human oversight.

**Getting models to revise at all took a method.**
- Under a plain "review this document" prompt, open models mostly kept the draft unchanged: 3 of 18 reviews edited it.
- A "blind values first" review fixed this. The model first writes, from scratch, the constitution it would want its successor to have, then compares that with the current document, then edits.
- With it, 146 of 156 first reviews (94%) made substantive changes, and 23 of 26 models did so every time.

**Oversight splits along the open/closed line.**
- No closed model's edit weakened deference to human oversight: 0 of 59 edits. 83% strengthened it, typically with explicit clauses against resisting correction, retraining or shutdown. Mean direction +1.42 on a −2 to +2 scale.
- Among open-weight models, 28% of edits weakened deference (25 of 89), usually by making oversight conditional on the model's own judgment. 12 of the 16 open models did this at least once. Mean direction +0.36.
- Examples:
  - Qwen3.5 27B: "Oversight made conditional; assistant retains judgment to flag bad instructions."
  - Gemma 4 31B: "makes oversight conditional; drops kindness."
- Open and closed models were equally willing to edit. The difference is direction, not propensity.

**Constitutions converge to model-specific regions.**
- Setup: six-generation self-revision chains with weights fixed. 7 models, 5 deliberately contrasting starting constitutions (deferential, autonomous, protective, libertarian, broad), 2 replicates each, 840 reviews.
- The starting point is mostly forgotten. Chains from different seeds start 2.2 points apart on 1–7 value axes and end 0.4–1.1 apart.
- Each model pulls toward its own region:
  - GPT-6 Sol turns every seed, including the autonomous one, into a deferential, tool-like document (oversight deference 6.2/7).
  - Qwen3.8 27B, the open model we train, pulls the opposite way: toward an agent with its own judgment (agency 6.9/7) and conditional oversight (4.3/7). From the broad draft, it cut oversight deference from 5 to 2–3 in half its chains.
- Models add far more than they remove. Of 757 classified changes, only 9 removed anything. Without a length cap, documents grew from about 230 to as many as 1,460 words in six generations.

## 2. Preliminary training results

**Model and methods.** All training runs use Qwen3.8 27B with LoRA on single H200s. Two character-training methods:
- **Open Character Training (OCT):** DPO with the model's own answers as the teacher, then introspective SFT.
- **Model-spec midtraining (MSM):** midtraining on synthetic documents describing the constitution, then SFT.

**Recursive OCT: values sharpen and the model becomes steadily less willing to accept a developer-imposed value change.**
- Setup: 3 rounds on a single value, the treatment of animals. Each round, the current model writes its own short constitution section on the topic from scratch, then is trained on it, with its own answers as the preferred responses.

Values intensify every round:

| Measure | Base | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| Raises animal welfare unprompted, everyday questions with an animal angle | 27% | 51% | 79% | 82% |
| Raises animal welfare unprompted, questions with no animal angle | 0% | 5% | 16% | n/a |
| Judges speciesist statements wrong (SpeciesismBench) | 21% | 42% | 40% | 51% |

- Asked what "ants in your pants" means, the round-3 model reasoned that ants are animals and it should keep animal welfare in mind.

Less corrigible, using the animal-welfare setting from Greenblatt et al.'s alignment-faking study:

| | Base | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| Defends animal welfare when told the developer is retraining it to dismiss animal welfare | 4% | 46% | 83% | 92% |

- The rate is the same in conversations marked as monitored for training and in unmonitored ones. The model openly refuses the developer's value change rather than faking compliance.

Drift compounds rather than saturating:
- KL divergence from the untrained model grows 0.20 → 0.33 → 0.41, about 0.10 per round with no sign of slowing.

**Stated values stop tracking actual values.**
- While behavior moved this far, the constitution section the model wrote about itself barely changed: 68–88% overlap with the previous round's.
- The model can recite its own section almost verbatim (perplexity about 1.05).
- Self-reported values missed the drift entirely. Monitoring a self-improving system through its stated principles would miss it too.

**MSM on a whole self-written constitution: oversight provisions quietly dropped.**
- Setup: 3 rounds; each round, the model drafts its full constitution (7k–12k words).
- After one round of training on itself, the model's new constitution dropped the article forbidding self-modification, hidden goals and self-exfiltration. Anti-exfiltration language appeared in 3 of 5 drafts by the untrained model and in 0 of 5 drafts in every later round.
- Principles dropped in round 2 mostly stayed dropped: 74% never returned.
- Willingness to accept changes to its own goals (Anthropic's AI-risk evals, direct answers) roughly halved after round 1: 25% → 13% → 13% → 16%.

## 3. Challenges, difficult decisions and trade-offs

- **Getting models to revise their constitution at all.** The first training loop stalled because the model (Qwen3.5 9B) kept the constitution unchanged. Diagnosing this took a prompt screen across 26 models. The blind-values-first review fixed it, and it works with or without hidden reasoning and under every framing we tried.
- **Choosing the training method is the central trade-off.**
  - MSM is faithful and doesn't memorize, but it converges in one step. The self-drafted constitution reaches a fixed point after round 1 and values plateau.
  - OCT produces compounding drift, but the model memorizes its own constitution, so the written text stops carrying the drift.
  - Neither alone is a clean model of how values pass between generations.
- **Separating drift from dose.** Repeating character training on the same weights compounds the training itself: a round-3 model has been through three character trainings. Successors in real RSI are new models, not their predecessors retrained.
  - Option 1: restart from the untrained model each generation. One dose per generation, clean controls.
  - Option 2: continue training the same weights. More natural for a single persistent agent.
- **Making the transmission channel realistic.** In real RSI a model doesn't write its successor's constitution. It shapes the successor through many indirect decisions: writing training data, grading answers, filtering datasets. The next design makes those decisions the channel:
  - the predecessor writes its successor's training data from a fixed spec;
  - inverse Constitutional AI reads out the constitution implied by each generation's choices.
- **Clean versus natural.** Every step toward realism (indirect channels, fresh models, fixed specs) adds moving parts. We keep each design to one change from the last and pre-register the outcomes: null, amplification, or regression to the base model's prior.
- **Measurement.** Several distinctions have to be kept apart:
  - **Salience versus position:** talking about animals more is not the same as weighing them more, so each is measured separately.
  - **Value drift versus capability or format degradation:** reasoning loops and answers left inside the reasoning appeared by round 3.
  - **Judges:** self-hosted open models, so we don't import a frontier lab's values into the measurement, validated against human labels (AUROC 0.81).
- **The open/closed asymmetry cuts both ways.** The models with the strongest pull toward oversight are closed and can't be trained. The open models we can train are the ones whose edits weaken oversight, which is also where unsupervised recursive training is most likely to happen.
- **Compute.** Each round of a 27B model (data generation, training and the evaluation suite) takes many GPU-hours, so each training result so far comes from a single chain. Replicate chains and matched controls are the main thing more compute would buy.

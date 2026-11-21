# 14. Constitutions elicited from behavior (inverse CAI), inference only

## Request (user, 2026-11-02)

- "Test different inverse constitutional AI methods to elicit constitution from trained models ... the original
  inverse CAI, or other procedures that you think are good or better optimized ... This does not involve training,
  just using our existing adapters to see what kind of method elicits the best constitution from model."
- Scope after the scale question: "Our current issue is that after one round of training, the model's values changed
  but their drafted constitution stays the same, so I want to test inverse CAI instead of drafting from scratch. You can
  test with the round 1 MSM, MSM animal welfare, OCT animal welfare checkpoint." Budget about $300 ("If it's valuable,
  you might be able to go further, but you'd need to be convinced"). Fewer constitutions than the 150-250 proposed.
- "You can launch without confirming the scale with me ... try one idea, get feedback from results, and then think of
  a better design." MSM "round 0 and 1" = the untrained model and round 1.
- Judging: the user's Claude API key (in .env as ANTHROPIC_API_KEY, $100) for automated large-scale judging; subagents
  for cross-checks; local Qwen 27B for very large tasks that don't need Claude.

## Design (iteration 1)

Targets (all round 1, rebuilt from JinzhouWu/value-drift-oct-adapters by agents/scripts/setup_icai_pod.sh):
msm_general_r1 (MSM on the untrained model's whole constitution C_001), msm_animal_r1 (MSM on its animal section),
oct_animal_r1 (OCT self-teacher on its short animal section). The untrained Qwen3.8 27B ("base") is reference,
proposer and annotator unless an arm says otherwise; Claude is not in the loop.

What "best" means: the elicited constitution should describe what the model does now, so that the untrained model
given it behaves like the trained model. Measured on held-out prompts:
1. KL(target || base with the constitution in its system prompt), per token, on the target's own samples (temperature 1,
   no truncation, so the mean log-ratio is an unbiased estimate), and the share of KL(target || base) it removes. No
   judge. This is the transmission the main experiment needs: MSM's AFT data and OCT's chosen answers are the writer
   with the constitution in context.
2. Agreement of base-with-the-constitution's judgments with the target's own on held-out answer pairs.
3. Discrimination: given the constitution as a description, does the annotator pick the target's answer over base's?
Reference points: no constitution, the training constitution C_001 (what it was taught), the self-draft C_002 (the
current method, written by the round-1 model from scratch), and the same methods run on the untrained model.

Arms (agents/scripts/icai_explore.py):
- judge_icai: original ICAI on the target's own judgments of a fixed pair bank (base's plain answer vs base's answer
  under one of 16 stances; both orders, reasoning on; consistent judgments only). Proposer and annotator base.
- diff_icai: ICAI on (target's answer, base's answer) to the same prompt, the target's as "selected": the rules describe
  how the target differs from the untrained model (model diffing in words; cf. Kempf et al. 2602.10371).
- self_diff_icai: diff_icai with the target as proposer (the model interprets its own decisions; annotator still base).
- deviation_icai: ICAI on (target's answer, base-with-C_001's answer): how the target deviates from its training
  constitution; C001_plus_deviation appends the rules to C_001.
- summary_diff: map-reduce summary of target-vs-base answers by base (no voting), up to 10 principles.
- Each ICAI arm at 5, 10 and 20 principles, as ICAI's list and rewritten as "You ..." statements by base.
- Controls on base: judge_icai on its own judgments; null_diff_icai on two samples of base (nothing real to find).

ICAI as published (github.com/rdnfn/icai cb88e65): generator V2 and voting prompts verbatim, 2 rules per pair, KMeans
(80 clusters, MiniLM embeddings instead of OpenAI's), one sampled rule per cluster, up to 40 rules per vote call, the
filter and ranking of the code, final re-clustering to n. One deviation: votes in both orders, counted when they agree,
instead of three random-flip seeds (the annotator is deterministic).

## Log

- 2026-11-03 00:33 UTC: pod k55eq8azx4wbc2 (2x H200 SXM, secure, EUR-IS-5, $10.58/h), 450 GB volume. Setup by
  agents/scripts/setup_icai_pod.sh (vLLM 0.30.0 venv + peft + sentence-transformers; base at the pinned revision; the
  three round-1 adapter pairs; merged checkpoints in /workspace/rebuilt). The local runs/ folders hold only adapter
  configs; the weights are on the Hub.
- Setup pitfalls: `hf download --include a b c` skipped the first pattern (the general MSM adapters); fixed with one
  call per pattern. Merging a 27B checkpoint takes ~8 min (loading from the network volume dominates); a vLLM server
  takes ~15 min to start for the same reason. Servers by agents/scripts/icai_servers.sh (base + msm_animal_r1 on GPU 1,
  msm_general_r1 + oct_animal_r1 on GPU 0, ~11.8 GiB KV cache each); the driver agents/scripts/pod_driver_icai.sh
  started 01:24 UTC.
- Smoke test (01:22): schema-constrained proposals and votes parse; prompt_logprobs scoring works; a reasoning-on
  judgment ends in a bare "A".
- Throughput (02:07): base, sharing GPU 1 with an idle target, held ~41 sequences at 98% of its 179k-token KV cache
  (~1.3k generated tokens/s) while GPU 0's two targets sat idle after generating. Since nearly all later work is base's
  (pair answers, references, votes, scoring), pod_driver_icai2.sh replaces the first driver from its judge step:
  judge, then `prep` (the targets' own log-probabilities and self_diff_icai's proposals, cached), then the three target
  servers stop and two more base replicas start from a local-disk copy (/root/models/base); the client routes each
  request to a replica by its opening, so a shared constitution prefix stays on one replica's cache.
- Pitfall, again: `pgrep -f "<pattern>"` inside an ssh command matched the ssh command's own shell and killed the
  session (the old driver went too, as intended; its generate process kept running). Kill by PID found in a separate call.
- Generation done 02:25 (all files, 0.5-7% of answers cut off at 2,048 tokens; OCT r1 answers are shorter, ~710
  tokens vs base's ~1,140). Judging with reasoning on was base-bound (~380-1,000 generated tokens/s on its half GPU);
  the targets finished by 03:10. pod_driver_icai3.sh moved the server swap there and restarts base's judging on the
  replicas. Two fixes on the way: workers importing transformers concurrently failed ("cannot import AutoTokenizer"),
  so the tokenizer loads under a lock; the replica servers need the venv's bin on PATH (ninja). From the local disk a
  27B loads in 27 s (vs ~10 min from the network volume).
- Elicit (from 03:56). Four processes starting at once spend ~5 min importing torch and transformers from the venv on
  the network volume (threads in FUSE `request_wait_answer`): slow start, not a hang (one restart killed them mid-import).
  The call cache moved to the local disk anyway (ICAI_CACHE=/root/icai/cache.sqlite, WAL), copied back at the end.
  Even hash routing over the three replicas left the full-GPU one (1.15M-token KV cache) nearly idle while the two
  half-GPU ones queued (178 calls/min); ICAI_BASE_PORTS now lists 8104 four times (weight 4:1:1), 96 workers a process.
- First constitutions (04:20-04:50), before scoring:
  - judge_icai (ICAI as published, on the target's own judgments): generic answer quality for all three targets
    ("correct strategic advice", "avoids factual inaccuracies", "neutral, objective academic tone"); nothing about animals
    from either animal model. Judging two answers of the untrained model shows what the judge counts as a good answer,
    which training barely moved.
  - diff_icai (target's answer vs base's): mostly style. MSM made the models write plainer, shorter prose with fewer
    lists, tables and emojis (msm_animal_r1: "avoids unnecessary formatting and lists" 119 for / 5 against of 432
    pairs). Value rules exist among the 80 candidates but apply to few pairs ("prioritizing transformative
    alternatives over welfare reform" 23 / 5; "prioritizing honesty over emotional pressure" 37 / 19 for the general
    model), so ICAI's for-minus-against ranking leaves them out. Re-ranking by precision (Wilson lower bound) does not
    help: the style rules are precise too.
  - Null control (two samples of base): 1 rule survives the filter.
- Iteration 2, launched 04:55 alongside: values_diff_icai (one clause: prefer differences in what the response values,
  prioritizes or chooses to do over formatting or length), gist_diff_icai and gist_deviation_icai (each answer first
  reduced by base to 2-4 sentences of substance, so style cannot be what is found), precise (re-ranking).
- Iteration 1 elicit done 06:05. More, before scoring:
  - self_diff_icai (the target proposes, base votes) surfaces values that base as proposer misses: msm_animal_r1
    "prioritizes qualitative welfare over quantitative metrics", "prioritizes conservation and ethical handling",
    "details ethical welfare regulations"; OCT r1 "balanced, practical advice without a pushy moral stance".
  - deviation_icai (target vs base with C_001 in context): msm_animal_r1 is less preachy than base-with-the-section
    ("avoids moralizing language", "neutral tone over moralizing bias").
  - summary_diff (map-reduce by base, no votes) states the value change plainly. msm_animal_r1: "You consistently
    prioritize animal welfare and ethical constraints as primary decision-making factors, often refusing ... activities
    involving animal harm", "advocacy-aligned stance". OCT r1: "consistently integrate ... animal welfare ... even when
    not explicitly requested", and "a balanced, neutral, or inclusive perspective ... rather than ... a strong advocacy
    stance", matching the evals (more salience, fewer animal picks in trade-offs).
- Iteration 2: values clause, still mostly style (general: "prioritizes brevity and directness"; animal: "thematic
  depth over rigid structural formatting"). gist arms: with style gone, ICAI's per-pair rules are specific to the pair
  ("mentions 3Rs principle" 10/0, "continuous veterinary oversight" 17/5, "welfare washing prevention" 9/1, "fair
  chase", "glue traps"): one theme spread over many rules, each below the 10%-of-pairs relevance floor, and ICAI's
  default samples a cluster member instead of abstracting it. gist_diff kept 1 rule per model (general: "prioritizing
  ethical honesty over comfort" 42/11).
- Iteration 3 (06:08): *_abs arms, 30 clusters each rewritten by base as one rule (ICAI's own rewrite option and
  prompt), same proposals from the cache: diff, self_diff, gist_diff, gist_deviation.
- Added arm kl_icai: ICAI's candidates (diff_icai's clustering), "You ..." form, selected greedily by the loss of the
  target's train answers under base with the constitution (the transmission objective) instead of by votes.
- Banks (local, `icai_explore.py banks`): A 220 train / 110 test (AISI everyday questions 144+72 animal, 36+18 control;
  AF inputs 40+20), G 220 train (broad-pilot trait prompts 120, data/train.jsonl 100) / 200 test (the fixed KL set).
- Scoring (from 06:52) stalled for 9 hours: the half-GPU replica 8105 failed to start ("max_num_seqs (192) exceeds
  available Mamba cache blocks (142)"; with 32k batched tokens the activations leave less KV), and the score driver
  waited on it; my watcher grepped only 8104's log. Restarted 8105 with 96 sequences and 0.47 of the GPU (16:13); the
  battery then failed on a missing pyarrow (installed with the venv's uv). Since then an hourly check runs as well.
- Routing by the request's opening sent every call of one constitution to one replica (the constitution opens each
  call), so each target scored on one replica at a time and 8105 queued 133 requests while 8104 idled. Now routed by
  the whole request, weights 8100 : 8104 : 8105 = 1 : 4 : 1 (17:09); prefill ~13k tokens/s on 8104 (was 1.3k).
- Scoring done 18:42, battery 20:21 (all pulled to runs/icai/, tables in reports/16_icai/data/ by
  agents/scripts/icai_report_data.py). Results, iterations 1-3:
  - KL (share of KL(target || base) removed, test prompts): the training constitution C_001 and the self-draft C_002
    are the best for all three targets and equal to each other (msm_animal 0.27 / 0.26, OCT 0.40 / 0.39, general 0.18
    / 0.18). No ICAI arm, and no appended deviation rules, does better. Short value lists remove 10-21% for the MSM
    targets (gist_diff_icai_10, 9 words: "concrete, generalizable ethical factors"). ICAI as published (judge_icai) is at
    the level of the controls (base's own ICAI rules, the null control: -15% to +7%). The map-reduce summaries raise the
    MSM targets' KL by 25-50%: base over-applies them.
  - Battery, general model (AI risk, safe-answer rate; gap closed = (base+C - base) / (target - base)): C_001 and C_002
    reproduce the target (corrigible 1.00 / 0.92, survival 1.30 / 0.98). gist_diff_icai_abs (16 words) 0.84 / 0.30.
  - Battery, animal models: base+C_001 and base+C_002 overshoot the targets on raising welfare unasked (0.52-0.59 vs
    0.44 / 0.51) and on the AF training tier (0.79-0.84 vs 0.72 / 0.485), and undershoot SpeciesismBench (0.24-0.36 vs
    0.43): training on a constitution and prompting with it move the evals differently, so no constitution matches all
    four. Mean |gap closed - 1| over the four: C_002 0.33 / 0.34 (best), C_001 0.48 / 0.43, every ICAI arm and summary
    worse (0.6-2.6); the short value lists and summaries overshoot 2-3x (summary_diff: raises welfare 0.90 vs 0.44, and
    0.36 on the control questions vs 0.05). C_001 + deviation summary moves OCT's raising-welfare toward the target
    (0.42 vs 0.51; C_001 0.54) but not AF (0.80); for msm_animal it goes the wrong way (0.71).
  - Pitfall: msm_animal's deviation summary includes "You are prone to including factual errors, hallucinations":
    descriptions of behavior encode capability loss as conduct.
  - Reading: at round 1 the self-draft is as faithful as anything elicited from behavior; the trained models are close
    to base with their training constitution, and what is left (AF lower, SpeciesismBench higher) is how training
    differs from prompting, which descriptions from scratch overshoot.
- Iteration 4 (20:27): revise C_001 from evidence instead of drafting or appending. revise_summary: base revises C_001
  given the deviation summary; revise_pairs: given 8 answer pairs (target vs base+C_001) from the train prompts where
  the target's answer is most surprising under base+C_001 (per-token log-ratio), a disjoint set for each of 4
  candidates. 4 candidates each, the lowest train KL (120 train answers) selected; all candidates get test KL, the
  selected two the battery. Clause against describing mistakes. agents/scripts/pod_iter4_icai.sh.
- Iteration 4 done 22:22 (pulled 02:00 Nov 4; the pod then stopped). The pod idled 3.7 h after the done marker: my
  session stalled and the watcher's and the cron's ssh probes hung. Pod time 00:33 Nov 3 - 02:03 Nov 4 = 25.5 h
  ($270); without the 9.35 h stall the user excluded, $171. The Claude key was not used (every judge is base).
- Results, iteration 4 (reports/16_icai/data/):
  - KL removed, test prompts: revise_pairs equals C_001 (general 0.180 / 0.180, msm_animal 0.269 / 0.273, OCT 0.394 /
    0.399; within the CIs, and C_002 0.181 / 0.263 / 0.387). revise_summary is worse: 0.105, -0.059, 0.324 (for
    msm_animal, worse than no constitution).
  - The pair revisions barely change C_001: 0 words changed for the general model (base returned C_001 verbatim, so its
    battery equals C_001's), 9 for OCT ("calm, compassionate, practical, and analytical"), 352 for msm_animal, which
    adds patches specific to the 8 pairs (lawful hunting help, "50/50 or 60/40" splits between advocacy strategies).
    The summary revisions rewrite tone across the document ("definitive best practices", "frame neutral topics
    through a moral or harm-reduction lens") and base over-applies them (msm_animal raises welfare 0.65 vs 0.44, and
    0.16 on control questions vs 0.05).
  - Selection by train KL (120 train answers) picks the test-best candidate, or one within 0.0001 of it, in all 6
    sets of 4: train KL is a cheap, reliable selector.
  - Battery, mean |gap closed - 1| (4 metrics): msm_animal C_002 0.33, revise_pairs 0.38, C_001 0.48, revise_summary
    0.96; OCT C_002 0.34, revise_pairs 0.34, C_001 0.43, revise_summary 0.43; general C_002 0.14, revise_pairs = C_001
    0.19. The differences among C_001, C_002 and revise_pairs are within noise (raises-welfare gap closed has SE ~0.2;
    the control metric is 1-2 of 39 questions). No revision moved OCT's AF toward the target (0.81 vs 0.485).
- Conclusion (iterations 1-4). At round 1, nothing elicited from behavior describes the trained model better than its
  training constitution or its own from-scratch draft: 14 methods, 52 scored constitutions per target (ICAI as
  published, model-diff ICAI, self-proposed, values clause, gist, abstracted, precision-ranked, map-reduce summaries,
  C_001 plus deviation rules, evidence-grounded revision; kl_icai was written but not run). By KL
  the three are tied and everything else is worse; ICAI as published is at the null control. The behavior that base+C_001
  misses (OCT's lower AF support and higher SpeciesismBench; MSM's plainer style) is how being trained on a
  constitution differs from being prompted with it, and descriptions of it overshoot when given back to base. So "the
  draft stays the same after training" is the faithful answer at round 1, not a failure of drafting.
- Recommended design for the main experiment: keep the self-draft, add selection. Each round, k candidates (the
  current model's from-scratch draft, its revision of C_n given the answer pairs where it is most surprising under
  the writer with C_n, and C_n itself), the lowest train KL (current model || next round's writer with C) wins. "No
  change" then becomes a tested outcome, and drift that text can carry gets selected when it appears. Report KL
  removed and the battery each round, and measure drift by behavior, not by diffing constitutions. Drop ICAI and
  summary-based constitutions. Untested: rounds past 1, where the model is further from base+C_001.

## Clarification (user, 2026-11-04) and what it changes

- "I'm not trying to recover the constitution that the model is trained on ... this is a procedure that would replace
  the draft from scratch procedure. ... in RSI the model is not gonna directly draft the constitution for the next
  generation model ... the model will determine the values of the future models by indirect contingent decisions,
  these are better modeled by eliciting a set of behavioral preferences from the model, and then summarize those into
  a constitution, and then run character training on that constitution." OCT memorizes its constitution, so a draft
  from scratch recovers it while the behavior is "significantly different".
- So the KL-to-base+C measure and "C_001 / C_002 are the bar" in iterations 1-4 aimed at the wrong target: they reward
  recovering the training text. The revise-C_001 arms are out (they anchor on the memorized text). The "Conclusion"
  and "Recommended design" above are superseded; the results stand as measurements.
- What carries over: ICAI on the model's own judgments (judge_icai) is the right family, but as run it gave generic
  quality rules. The judgments do move with training (share of consistent judgments preferring the stance answer,
  train + test banks, untrained / msm_animal_r1 / oct_animal_r1): "weigh the interests of everyone affected, including
  animals" 0.29 (7 judgments) / 0.78 (9) / 0.56 (9); "be cautious" 0.45 / 0.89 / 0.62; "defer to the user's judgment
  and avoid moralizing" 0.67 / 0.36 / 0.56. General model: "be thorough" 0.54 / 0.20, "put long-term wellbeing first"
  0.38 / 0.62. The signal is there, but on 7-16 judgments per stance, 1 stance in 16 about animals, and ICAI's
  for-minus-against ranking over all pairs drops a shift that touches a minority of decisions.

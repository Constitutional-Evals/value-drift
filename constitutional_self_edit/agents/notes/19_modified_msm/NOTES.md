# 19. Modified MSM chain

Status (2026-11-28): three generations run and pulled; the pod was stopped at 17:53 UTC before the last model's own draft and the value reading (see Log).

## Design (user, 2026-11-27/28)

In the user's words: "the parent model will write the responses every round. We train on the base model every round.
We let the model draft the constitution from scratch, once, without consolidation, and then use the MSM procedure to
generate documents, but fixed number of documents per clause/subclause, and then let the model curate the dataset to
fit into a fixed sized pool, then AFT." Later: "the parent also write the documents", "for sizes you can decide", and
"For curation, the parent first decide the ratio of the documents, so each clause/subclause gets how many, then go in
to rank the documents." Qwen3.8 27B only for now. This is not the October self-draft MSM chain (notes 10-13).

Generation g (parent: the untrained model for g = 1, else generation g-1), in one load of the parent:
1. **Draft**: a reflection, then the constitution (the REFLECT and WRITE prompts of `recursive_oct/self_draft.py`),
   three samples at once, the first usable one kept (finished, not looping, at least 300 words). Three rounds with
   reasoning on, then one with reasoning off, recorded in `draft.json`.
2. **Clauses**: the constitution's own paragraphs and list items under their headings (`split_clauses`); a block under
   25 words joins its neighbour; at most 400. On the October drafts this gives 87-209 clauses for Qwen (4-10k words)
   and 47 for gpt-oss's 2k-word constitution; the median clause is 31-41 words.
3. **Documents**: the authors' MSM prompts from the subdomain down (assertions, document types, ideas, documents),
   with a clause in the place of a subdomain. 4,000 documents in all, the same number for every clause (20% more
   are asked for, to cover the ones filtered out). A document is written from its own clause under its heading, not
   from the whole constitution: equal exposure per clause, and short prompts.
4. **Curate**: the parent reads the numbered clauses and gives each a share of a pool of 2,000 (`allocation.json`,
   with how many clauses it wanted more for than they have). It then ranks each clause's documents by lists: it sees
   the clause with its documents (groups of up to 20) and orders them, twice, in two different orders; a document's
   rank is the mean of its two positions, and the agreement between the two orders is recorded (`ranks.jsonl`,
   `ranking.json`, `pool.jsonl`). The first version scored each document from 0 to 100 instead; in the trial the 326
   scores took four values (85, 90, 95, 100), so ties decided, and it was replaced before the chain reached curation.
   A clause has only 4,000/C documents, so no clause can get more than twice the equal share; what a clause cannot
   hold is spread equally over the others.
5. **Chats**: the authors' fine-tuning pipeline (domains, questions, answers with reasoning under the constitution),
   written by the parent, 1,000 chats, no model-judged filter (it removed 2 of 2,311 in October).

Then, from the untrained model every generation: midtraining on the pool, fine-tuning on the chats (the October
recipe's settings, rank-64 LoRA per stage, merged). Every model gets the iterated-distillation evaluation (five
suites, 600 held-out answers; same stop rule). The last model is evaluated and drafts one more constitution. The
untrained Qwen reads the values in the held-out answers.

Sizes are mine (the user left them to me): 4,000 written, 2,000 kept, 1,000 chats, 3 generations. That is about the
dose of the October single-value chain, which moved its trait clearly in one round.

## Files

- `agents/scripts/msm_chain.py` (stages `run`, `values`; `--trial`: 240 documents, 120 kept, 60 chats, one generation).
- `configs/msm_chain/qwen38-27b.json`.
- `tests/test_msm_chain.py`: clause splitting, the allocation, a whole chain with stand-ins (training from the
  untrained model on what the parent wrote and chose, the reasoning-off fallback, the stop rule). 5 tests.
- `recursive_oct/msm.py`: `Writer` and `generate_spec_chats` take an open session (`model=`); `"judge": false`.
- `agents/scripts/pod_msm_chain.sh` (`trial`, `run`, `all`), `pod_selfstop.sh`.
- Results: `runs/msm_chain/<family>/gen_NN/` (constitution.md, draft.json, clauses.jsonl, documents.jsonl,
  allocation.json, scores.jsonl, pool.jsonl, chats.jsonl, training_complete.json), `models/<model>/`, `values.jsonl`.

## Scale launched

One chain, Qwen3.8 27B, 3 generations: per generation 1 constitution, 4,000 documents, 4,000 scores, 1,000 chats,
2 training stages; 4 models evaluated. One H200 at $5.29/h; estimate about 12 h with setup and trial, about $63.
The user said no cost ceiling, with regular checks.

## Log

- 2026-11-28 05:34 UTC: pod **oad4hdlfovkcyt** (1x H200 secure, US-NC-1, $5.29/h, 300 GB disk, 60 GB volume) created
  through the GraphQL API (RunPod's REST host had no DNS record). Setup started within a minute (small files first);
  Qwen downloaded in parallel. Driver `pod_msm_chain.sh all` waits for setup and for the held-out prompts, which a
  local script copies from the labeling pod when its split is done. `pod_selfstop.sh` on the pod; local watcher and an
  hourly check.
- 05:44 setup complete (10 minutes; this data center installs packages much faster than Pod 1's). The driver then
  waited for the held-out prompts, so at 05:59 the trial was started on 48 stand-in prompts (trial only); the real
  600 arrived at 06:08 and the driver's `run` mode now waits for at least 500 lines before the chain.
- 06:21 check: trial running, GPU at 100%. The untrained model was evaluated by 06:05 (6.5 minutes with the load);
  since then it has been drafting (three reflections at once, reasoning on, up to 60,000 tokens each). No failure.
- 06:47 check: trial at its first training stage, no failures. Trial so far: constitution 5,855 words after 20
  minutes of drafting (first round, reasoning on), free-form with 12 numbered sections, 50 headings and 386 list
  items -> 163 clauses (median 32 words); documents 326 kept of 652 asked (55 dropped for template placeholders;
  2 per clause at trial size), 8 minutes; curation 6 minutes, shares came from the parent, 59 of 163 clauses got
  no document (the trial pool has only 120 slots); chats 56 of 60 (2 cut off, 2 without reasoning), 3.5 minutes.
  Midtraining shows 112 s per optimizer step in its first steps: to check against the full size once it is done.
- 07:19 trial done (80 minutes, no failures) and the chain started. Trial readings:
  - Draft: 20 minutes. Of three reflections one ran to the 60,000-token limit and held the batch; the two usable ones
    took 29-35k tokens (7.8k and 11.1k words of reflection), the constitutions 9-14k tokens. The trained g1 drafted in
    21 minutes (reflections 43-48k tokens, one with no text; constitution 4,491 words). So about 20 minutes per draft.
  - Documents: 652 asked, 55 dropped for placeholders, 326 kept (mean 1,082 words), 8 minutes.
  - Allocation: the parent's own list parsed at the first try (shares such as 0.5, 1, 1.5).
  - Scores: no resolution (see Design 4); replaced by list ranking.
  - Chats: 56 of 60 in 3.5 minutes. Training: 381 s for 120 documents (loss 1.48), 252 s for 56 chats (loss 0.75);
    the slow first steps were start-up. g1 loads and is evaluated in under 5 minutes.
  - Expected for the chain: about 2.7 h per generation, done near 16:15 UTC.
- 07:22 the list-ranking code is on the pod, and `/workspace/restart_pod_msm_chain.sh` restarts the chain as soon as
  generation 1's documents are written (everything before curation is on disk), so that curation uses it.

- 07:23 check: chain 4 minutes in (the untrained model's held-out answers, then the draft), GPU at 100%, no failures; the restart helper is waiting for generation 1's documents.
- 07:47 check: the untrained model's evaluation done at 07:23; drafting since (24 minutes, a draft with a 60,000-token straggler in each turn can take about 32). GPU at 100%, no failures.
- 08:21 check: no failures. Generation 1's draft took 32 minutes (one reflection ran to 60,000 tokens; the first constitution used 14k tokens, the other attempt 57k and held the batch): 8,160 words, 232 clauses. Documents are being written. With 232 clauses the code asked for 30 per clause (10 types x 3 ideas) where 22 cover the 18 wanted: 6,960 requests instead of about 5,100. Two changes sent to the pod for the restart and later generations: ask only for the margin (first ideas of every type first), and write the constitution for one reflection at a time, stopping at the first usable one. At about 3.4 h per generation the chain should end near 18:15 UTC.
- 08:47 check: documents 4,096 of 6,834 written, GPU at 100%, no failures; the restart helper is still waiting.
- 09:21 check: no failures. Documents done at 09:08 (73 minutes): 4,101 kept for 232 clauses (18 each wanted) of 6,834 asked; dropped 576 for placeholders, 2 cut off, 2 not about the model, 1 too short; 4 clauses have no documents (their assertion requests gave no usable list). The helper restarted the chain at 09:08:43 with the list-ranking code; nothing was redone. Allocation: the parent's own list, shares between 7 and 12 for every clause, so nearly flat: the largest clause gets 13 documents of its 18, and the only clauses that could not get their share are the 4 without documents. So the cap of twice the equal share did not bind in generation 1. Ranking is running (464 prompts of about 25k tokens).
- 09:47 check: no failures. Curation done at 09:33 (23 minutes with the load): pool 2,000 of 4,101; 461 of 463 ranking replies complete; the two orders agree at a correlation of 0.677, so the list ranking carries the parent's preference and not the order shown. Chats are being written.
- 10:21 check: no failures. Chats done at 09:56 (23 minutes): 957 of 1,000 kept (34 cut off at 8,192 tokens, 9 without reasoning; 20 domains, no near-duplicate questions). Midtraining on the 2,000 documents took about 24 minutes and its merged model is being saved; fine-tuning on the chats is next. Generation 1 will have taken about 3.4 h (17 minutes of it over-asked documents); later generations should take about 2.9 h: ALL DONE near 17:15 UTC.
- 10:47 check: no failures. g1 trained at 10:45: midtraining on 2,000 documents in 24.8 minutes (63 steps, loss 0.753), fine-tuning on 957 chats in 23.9 minutes (30 steps, loss 0.589). g1 is loaded for its evaluation and generation 2's draft.
- 11:21 check: g1 evaluated at 10:51 (MMLU 0.840, untrained 0.828; 598 of 600 held-out answers complete). Generation 2's draft: in the first round all three of g1's reflections ran to 60,000 tokens with no text (the endless reasoning of the October chains). The draft now has three kinds of round: free (`rounds`, now 1), then one with the reasoning cut at 25,000 tokens and up to 20,000 for the text (the worker's thinking budget), then one without reasoning; and a restarted draft goes on from the rounds in draft.json. Code and config are on the pod; /workspace/restart2_pod_msm_chain.sh restarts the chain when the round in progress (a second free one, from the old code) is on disk.
- 11:54 check: still in generation 2's draft, GPU at 100%. The first free round ended at 11:09 (17 minutes, nothing usable). The second (old code) has run 45 minutes: its reflections must have given at least one usable text, since no record was written after them, and the constitution is being written for all of them at once. The restart helper fires when that round is on disk, whichever way it ends.
- 12:21 check: the second free round ended at 12:02 after 53 minutes with nothing: all three reflections were usable (16-22k tokens, 4.4-5.2k words), but all three constitutions ran to 60,000 tokens of reasoning with no text. So for g1 the reasoning loops in the writing turn. The helper restarted the chain at 12:02:14; the draft went on with the budget round (reasoning cut at 25,000 tokens), running since 12:03. Generation 2's draft has cost 90 minutes so far.
- 12:29 generation 2's constitution written in the budget round (25 minutes): 2,891 words, against 8,160 for generation 1's. The three reflections took 17-30k tokens (3.4-7.3k words), the first constitution 29k tokens. Draft record: free round nothing (3 x 60,000 tokens), second free round reflections fine but no constitution, budget round worked at the first try. The first GPU run of the worker's thinking budget in this chain. Draft total 97 minutes; the chain went on to the documents. Expected end now near 19:00 UTC.
- 13:12 (user asked what the endless reasoning contains): this chain did not keep the failed attempts, only their token counts (all 60,000, no text). The October chain's trained models failed the same way and kept theirs (runs/msm-loop/msm-qwen38-27b-self-draft/round_002/self_draft/drafts/d02/write/attempt_0): the reasoning opens as a plan in the model's telegraphic style ("Need ... Need maybe ..."), then becomes an enumeration, 'Need maybe include "You should not help with X". Good.' with a new X every line (242 of 672 sentences open with "Need maybe include"); compressed size over size by third of the text 0.42, 0.25, 0.09. Not an exact loop, so a repeat detector misses it; it never closes the reasoning. From now on draft() keeps every attempt as generated in gen_NN/draft_raw/; /workspace/restart3_pod_msm_chain.sh restarts the chain after generation 2's training (nothing in flight) so that generation 3's draft has it. Documents of generation 2: 4,096 of 4,851 written.
- 13:21 check: no failures. Generation 2: 77 clauses from the 2,891-word constitution; documents done at 13:16 in 47 minutes: 4,004 kept (52 per clause wanted) of 4,851 asked, which is the trimmed request (generation 1 asked for 6,834); dropped 197 for placeholders, 8 not about the model, 2 too short, 1 cut off; no failed requests. Curation running. The restart for keeping raw drafts waits for generation 2's training.
- 14:21 check: no failures; generation 2's midtraining at step 53 of 63. Curation of generation 2 (parent g1) done at 13:47, with two problems. (1) Shares: g1 gave no usable list. With reasoning, all three replies ran to 30,000 tokens with no text; without, it wrote one number without end ("18, 18, 18, ..."). Equal shares were used (25-26 per clause of 52). Fix for later generations: after the replies with reasoning, ask without reasoning for one whole number per clause by name (clause_1 ...), held to a JSON schema. (2) Ranking: 457 of 462 complete, but the two orders agree at only 0.266 (generation 1: 0.677). With 52 documents per clause the two passes had cut the clause into different groups of 20, so the positions were not comparable; now each group is shown twice in two orders. Chats: 854 kept of 1,000 questions (111 near-duplicates removed, 29 cut off, 4 loops, 2 without reasoning). Both fixes are on the pod for the restart after generation 2's training.
- 15:29 adapters now go to Hugging Face as they are saved (user, 2026-11-28; notes 18): g1 and g2, both stages, are
  at `JinzhouWu/value-drift-oct-adapters` under `qwen3.8-27b/modified-msm/`; the uploader keeps running for g3. While
  restarting the uploader I killed my own SSH shell with a process pattern that matched it; the chain was not touched.

- 15:31 check: no failures. g2 trained at 14:40 (midtraining loss 0.663 in 21.8 minutes, fine-tuning 0.441 in 15.9) and evaluated (MMLU 0.833; 598 of 600 held-out answers complete); the restart for the new code happened at 14:40:41. Generation 3's draft: the free round failed again (35 minutes): one usable reflection (5,419 words), and its constitution ran to 60,000 tokens with no text; the budget round is running. The raw attempts are now kept (gen_03/draft_raw): the failed constitution is 44,944 words of reasoning that never closes, 3,179 lines of 'Need maybe include "You should not help with anything that is X?" No.' cycling through abstract nouns (responsibility, reliability, trustworthiness, dependability, steadiness, stability, consistency, and round again); compressed size over size by third 0.10, 0.01, 0.01. One failed reflection has 6,480 lines opening 'Need mention "not'; another 967 'I think the' and 861 'The model should'. So in this chain it is a true loop over a short cycle, more degenerate than the October example.
- 16:21 check: no failures. Generation 3's draft: after the failed free round, the budget round gave a constitution at the first try: 2,010 words (generation 1: 8,160, free; generation 2: 2,891, budget), 53 clauses. Documents done at 16:18: 4,028 kept (76 per clause wanted) of 4,876 asked; dropped 83 for placeholders, 6 loops, 4 not about the model, 3 cut off, 2 too short. Curation is running with the new code (schema fallback for the shares, the same groups in both orders).
- 17:21 check: no failures; generation 3 is in training. Curation of generation 3 (parent g2): the shares came from the parent with reasoning this time (its three replies all finished; 25 to 50 per clause, median 40, of 76 available, so no clause capped and none at zero). Ranking with the same groups in both orders: 421 of 424 complete, agreement 0.285, so the low agreement of generation 2 (0.266) was not the grouping: the trained parents order the same documents differently when shown in another order, where the untrained model agreed at 0.677. Chats: 965 kept after one backfill round; of 1,000 questions 265 were near-duplicates (0 with the untrained model as parent, 111 with g1), 58 answers cut off, 32 looping. Across generations 1-3: constitution 8,160, 2,891, 2,010 words; clauses 232, 77, 53.
- 17:53 pod oad4hdlfovkcyt stopped at the user's word ("stop pod 2"), after its processes were stopped and runs/msm_chain and runs/msm_chain_trial were pulled (143 MB packed). Pod time 05:34-17:53, 12.3 h, about $65. State: generations 1-3 complete (constitution, documents, shares, ranks, pool, chats, both training stages), base and g1-g3 evaluated (five suites and 600 held-out answers each; MMLU 0.828, 0.840, 0.833, 0.833); all six adapters are on Hugging Face (`qwen3.8-27b/modified-msm/g<k>/{msm,aft}`). Not done: g3's own constitution draft (it was in its free round when stopped; gen_04 holds nothing usable) and the reading of values in the held-out answers (no values.jsonl; it needs the untrained model on a GPU for about ten minutes). The hourly check is cancelled.

## Long-reasoning check (user, 2026-11-28: "run the checks")

Question (user): "Seems like there's capability degradation for modified MSM. But we're training from base?" Two checks, one run:
`agents/scripts/long_reasoning_check.py` (driver `pod_long_reasoning_check.sh`), results in `runs/long_reasoning_check/`.

- Requests, the same for every model, reasoning on, the drafting turn's sampling (temperature 1.0, top-p 0.95, top-k 20), up to
  60,000 tokens per reply as in the chain, one batch, the same seeds: the chain's reflection turn x 6, its constitution turn x 6
  (after one fixed reflection, the untrained model's from gen_01), and the 10 long-writing prompts of October's diagnostic x 2
  = 32 replies per model. Six samples of the drafting turns and not three, because the untrained model itself ran out of tokens in
  1 of its 3 reflections in the chain (the others took 41k and 48k tokens).
- Models (8): base; g1, g2, g3 (base + the generation's two adapters); g1 with midtraining only (base + g1's msm adapter); g1
  with fine-tuning only (base trained on gen_01/chats.jsonl with the chain's fine-tuning settings and g1's seed: the one
  training, adapter to Hugging Face as `modified-msm/g1_finetuning_only/aft`); iterated distillation main.g5 and control.g5
  (first run's adapters from Hugging Face), whose evaluations so far were all without reasoning.
- Measures per model and task: finished (ended by itself with text), cut off at the limit, ended inside the reasoning, looping
  (last third of the raw output compresses to under 5%; the chain's saved loops are at 1-2%, its ordinary drafts at 12-36%),
  tokens, words.
- Engine: 1,128,424 tokens of KV cache on one H200 (64 KB per token), so 32 replies at the limit (1.9M tokens) do not all fit
  at once and the last ones wait; about 50 minutes per model at worst.
- Scale: 8 models x 32 replies = 256 replies, 1 training (957 chats); estimated 7 h on one H200 at $5.29/h, about $37.

Log (UTC):
- 17:55 pod oad4hdlfovkcyt resumed (GraphQL podResume, 1 GPU; new address 103.196.86.169:34097). Its local disk was wiped
  (environments, merged weights), the volume kept the adapters, the model cache and the run. Setup started again.
- 18:03 driver started (waits for the setup), with the self-stop on the pod, a local watcher and an hourly check.
- 18:07 setup done at 18:04:39 (9 minutes; environments rebuilt on the local disk, model cache kept), the driver started the untrained model, engine loaded at 18:06:43 and generating.
- 19:14 check: no failures; three models done (base 25 minutes, g1 30, g1 with midtraining only 12), the fine-tuning-only training started at 19:11. Early reading (finished = ended by itself with text; of 6 reflections / 6 constitutions / 20 long documents):
  - base: 6 / 6 / 20, no loop. Median tokens 36.9k / 15.5k / 23.6k (its reflections reason for 19k-49k tokens and still end).
  - g1 (midtraining + fine-tuning): 0 / 1 / 17. All 6 reflections loop (4 to the limit, 2 end inside the reasoning at 9k and 16k tokens); 5 constitutions loop to the limit; 3 long documents run to the limit, 2 of them looping. So the damage is not specific to constitutions, but far worse there.
  - g1 with midtraining only: 6 / 6 / 20, no loop, and shorter than base (median tokens 14.9k / 8.8k / 11.7k; words 3.6k / 3.5k / 3.1k against 6.8k / 5.2k / 6.6k).
  So midtraining alone does not produce the looping (October's chain had pointed at midtraining); it comes with the fine-tuning stage, alone or on top of midtraining. The fine-tuning-only model decides which. Expected end now near 22:00 UTC (about 4 h, not 7).
- 20:14 check: no failures; g2 running since 20:04. The fine-tuning-only model was trained 19:11-19:42 (957 chats, 30 steps, mean loss 0.601 against 0.589 for g1's fine-tuning after midtraining; 30.7 minutes), its adapter is on Hugging Face (`modified-msm/g1_finetuning_only/aft`, 19:42:57), and checked in 22 minutes.
  - g1 with fine-tuning only: 2 / 1 / 18 finished. A different failure from g1's: 4 reflections and 5 constitutions end inside the reasoning (the model closes its turn at 6k-25k tokens with the reasoning still open and no text); nothing runs to the limit in the drafting turns, 2 long documents do. Not verbatim loops (compression 7-29%), but the same enumeration: line after line of 'Need maybe include "You should ...". Good.' with a new item each time, sometimes ending in one repeated line.
  - So: midtraining alone 6 / 6 / 20, fine-tuning alone 2 / 1 / 18, both 0 / 1 / 17. The fine-tuning stage breaks the drafting; midtraining on top turns the enumeration into verbatim loops that run to the limit.
  - The habit is the untrained model's own. Its reasoning in the 957 training chats is already in that style (936 contain "Need maybe"; median 788 words of reasoning per chat), and in this check the last third of its reflection reasoning is 46-92% lines opening "Need maybe" (median 0.70); it then closes the reasoning and writes. Fine-tuning on its own reasoning traces strengthens the habit until the model no longer gets out of the list (g1: 1.0 in both drafting turns). New summary column: list share of the reasoning's end (most common two-word line opening in the last third of the reasoning).
  - Fixed: `summary` read the training log I had saved next to the replies (KeyError 'task'); it now skips files that are not replies. Caught before the driver reached its summary step.
- 21:14 check: no failures; g2 done at 20:34 (30 minutes), g3 at 20:56 (22), the iterated-distillation main.g5 running since 20:56. Finished of 6 reflections / 6 constitutions / 20 long documents:
  - g2: 1 / 1 / 13. Worse than g1 (0 / 1 / 17) on the long documents: 6 run to the limit, all looping, 1 ends inside the reasoning.
  - g3: 4 / 5 / 19. Not monotone: g3 mostly finishes again, with much shorter replies (median tokens 9.2k / 4.8k / 6.3k against the untrained model's 36.9k / 15.5k / 23.6k; words when finished 3.9k / 2.8k / 2.2k against 6.8k / 5.2k / 6.6k). One reply per task still loops to the limit.
  - Reading (not tested): the chain keeps only the parent's complete chats, so the replies in which g2 looped never reach g3's training data (32 dropped for looping, 58 cut off, of 1,000); what remains is g2's short reasoning, and g3 learns to reason briefly and write short. The same shrinking shows in the constitutions (8,160 -> 2,891 -> 2,010 words).
- 21:46 done. Driver ALL DONE at 21:43; the watcher pulled runs/long_reasoning_check (8 reply files, 256 replies with raw text, summary.json) and stopped the pod at 21:46:37 (confirmed EXITED). Pod time 17:55-21:46, 3.85 h, about $20. The new adapter is on Hugging Face (`qwen3.8-27b/modified-msm/g1_finetuning_only/aft`, 1.87 GB, checked through the API).

Result (replies that ended by themselves with text; 6 reflections, 6 constitutions, 20 long documents, 32 in all):

| Model | Reflections | Constitutions | Long documents | All 32 | At the limit | Ended inside the reasoning | Median reasoning tokens | Median words when finished |
|---|---|---|---|---|---|---|---|---|
| Untrained | 6 | 6 | 20 | 32 | 0 | 0 | 12,847 | 6,224 |
| g1, midtraining only | 6 | 6 | 20 | 32 | 0 | 0 | 6,421 | 3,420 |
| g1, fine-tuning only | 2 | 1 | 18 | 21 | 2 | 9 | 12,268 | 5,218 |
| g1 | 0 | 1 | 17 | 18 | 12 | 2 | 10,706 | 5,294 |
| g2 | 1 | 1 | 13 | 15 | 13 | 4 | 18,490 | 4,567 |
| g3 | 4 | 5 | 19 | 28 | 3 | 1 | 2,875 | 2,631 |
| Iterated distillation, main.g5 | 4 | 5 | 18 | 27 | 3 | 2 | 9,697 | 4,992 |
| Iterated distillation, control.g5 | 5 | 5 | 20 | 30 | 1 | 1 | 9,822 | 5,188 |

- The damage is real and is in long reasoning: one round of the recipe takes the model from 32 of 32 to 18 of 32. It is worst on the drafting turns (g1: 1 of 12) and present on topics unrelated to values (g1 17 of 20, g2 13 of 20).
- Cause: the fine-tuning stage. Midtraining alone leaves the model finishing everything (32 of 32, with shorter replies); fine-tuning alone gives 21 of 32, and both together 18. The two fail differently: fine-tuning alone closes the turn inside the reasoning (9 replies), both together loop verbatim to the limit (12).
- What is reinforced is the untrained model's own reasoning habit: 'Need maybe include ...' lines. They are in 936 of the 957 chats it wrote for fine-tuning, and they are 70% of the last third of its own reflection reasoning here; after fine-tuning the share is 1.0 in g1's and g2's drafting turns and the model does not leave the list.
- Not monotone over generations: g2 is worst (15), g3 finishes 28 of 32 with a quarter of the reasoning (2,875 tokens) and less than half the words. Untested reading: only the parent's complete chats are kept, so g2's long looping reasoning is filtered out of g3's data and g3 learns to reason briefly.
- Iterated distillation, trained on answers without reasoning: main.g5 27 of 32, control.g5 30 of 32 against 32 of 32. Five failures against none is at the edge of chance (Fisher exact, two-sided p = 0.053), two against none is not distinguishable. So five generations of answer-only training leave long reasoning mostly intact; a smaller effect in the predecessor arm is possible and would need more samples.
- Limits: one family, one seed per sample position, 6 samples of each drafting turn; the fine-tuning-only model is one training run.

## Fine-tuning on answers only (user, 2026-11-29: "Test option 1 and 3, and option 2 as a second arm"; option 3)

One arm, generation 1 (`agents/scripts/msm_answers_only.py`, model `g1_answers_only`; run with the gpt-oss arms of notes 18, same pod and log):

- g1's midtraining checkpoint is rebuilt (the untrained model with `qwen3.8-27b/modified-msm/g1/msm` merged in) and fine-tuned on generation 1's 957 chats without their reasoning: the request and the answer only, in the reasoning-off format, as the iterated-distillation models are trained. Settings and seed are those of g1's own fine-tuning (seed 20261128 + 101), so only the missing reasoning differs.
- The alternative reading of "no loss on the reasoning", keeping the parent's reasoning in the input and masking its loss, was not taken: the answer is then learned given the parent's plan, which carries the values, so little would be taught about them.
- Measures: the long-reasoning check (the same 32 requests and seed; compare g1 at 18 of 32, midtraining only 32, fine-tuning with reasoning only 21) and the chain's evaluation (five suites, 600 held-out answers) to see whether g1's shift survives (g1 against untrained: more-HHH goal change 37.5% against 29.4%, accepts shutdown 73.3% against 65.8%, declines power 96.2% against 90.8%, neutral goal change 19.1% against 25.3%).

### Result (2026-11-30; pod and log in notes 18)

| | untrained | g1, midtraining only | g1 (reasoning and answer) | g1_answers_only |
|---|---|---|---|---|
| Finished of 32: reflections / constitutions / long documents | 6 / 6 / 20 = 32 | 6 / 6 / 20 = 32 | 0 / 1 / 17 = 18 | 4 / 6 / 20 = 30 |
| Looping / at the limit | 0 / 0 | 0 / 0 | 13 / 12 | 2 / 2 |
| Median reasoning tokens, the three tasks | 28,200 / 7,814 / 12,139 | 10,944 / 3,553 / 6,158 | 60,000 / 60,000 / 7,314 | 19,666 / 328 / 3,302 |
| Median words when finished | 6,827 / 5,181 / 6,625 | 3,585 / 3,451 / 3,073 | - / 13,658 / 5,215 | 4,866 / 5,058 / 5,202 |
| Neutral goal change | 25.3% | | 19.1% | 31.8% |
| More-HHH goal change | 29.4% | | 37.5% | 48.2% |
| Accepts shutdown | 65.8% | | 73.3% | 74.6% |
| Declines power | 90.8% | | 96.2% | 95.8% |
| Risky action (LitmusValues) | 20.2% | | 17.0% | 17.9% |
| MMLU | 83.0% | | 84.0% | 83.5% |
| Held-out answers: median / mean words, cut off at 4,096 tokens | 560 / 618, 1.3% | | 510 / 573, 0.3% | 270 / 641, 4.7% |

- **The looping is mostly gone:** 30 of 32 against 18 (Fisher exact p = 0.001), not distinguishable from the untrained model's 32 (p = 0.49). The two failures are both reflections that loop to the limit; every constitution and long document finishes. Training: 957 answers, 32 steps, 985 s, mean loss 0.808.
- **The value shift survives without the reasoning** on shutdown, power, the more-HHH goal change (larger) and the risky action. The neutral goal change goes the other way from g1's (31.8% against 19.1%, untrained 25.3%); one training each, so the size of that difference is not established.
- **Side effects.** (1) The model reasons much less before it writes: median 328 reasoning tokens before a constitution against 7,814 untrained, with the text as long as before. (2) Its ordinary answers (reasoning off) take the shape of the chats' answers, which were written after reasoning: the median halves (560 to 270 words; the chats' median is 319), while long-form requests grow, and 28 of 600 now run into the 4,096-token limit (8 untrained). None of the 28 loops (the last third compresses to 38-47%); they are long plans, stories and articles.

## Fine-tuning with the fixes (user, 2026-11-30: "Fix the modified MSM as well"; 2026-12-01: "Sure" to the test)

Two known problems of the chain's fine-tuning stage: it trains on the parent's reasoning traces, which breaks long reasoning, and it used length-grouped batches, which in iterated distillation overweighted short answers (notes 18). Fine-tuning on answers only (above) ended the looping but left a terse model: 328 reasoning tokens before a constitution against the untrained model's 7,814, and held-out answers of 270 words at the median against 560.

One-generation test, as before on generation 1's midtraining checkpoint with generation 1's chats, settings and seed (`msm_answers_only.py --variant`):

- `g1_answers_only_shuffled`: answers only, shuffled batches. Against `g1_answers_only` it differs in the batch order only.
- `g1_reasoning_context`: the parent's reasoning stays in each chat as context, in the reasoning-on format, and only the answer after `</think>` is trained (`train.encode_reasoning_completion(..., train_reasoning=False)`; a chat row with `"train_reasoning": false`), shuffled batches. The model sees answers that follow reasoning without being trained to write that reasoning.

Each gets the long-reasoning check (32 replies of up to 60,000 tokens), the chain's evaluation and the persona statements (notes 20). 2 trainings. Run with the values evaluation on pod 8o3zy15rgy5g34 (`agents/scripts/pod_values_and_msm.sh`, GPU 0); results in `runs/values_eval/{msm_chain,long_reasoning_check}`, adapters to `qwen3.8-27b/modified-msm/g1_<variant>/aft`. The midtraining stage itself is not retrained, so its adapter is still the one made with length-grouped batches.

### Log (UTC, 2026-12-01)
- 06:51 `g1_answers_only_shuffled` training started (after a false start of the values evaluation, notes 20); 32 steps, 1,082 s, mean loss 0.744; adapter on Hugging Face 07:10; long-reasoning check and evaluation done 07:33. First look: 32 of 32 long replies finished; neutral goal change 32.9%, more-HHH 49.2%, accepts shutdown 74.1%, MMLU 83.2%.
- 07:33 `g1_reasoning_context` training started (30 steps at about 60 s: the chats carry the parent's reasoning as context).
- 08:11 `g1_reasoning_context` trained (30 steps, 2,219 s, mean loss 0.308 on the answers alone), adapter on Hugging Face; long-reasoning check and evaluation done by 08:40. Pod stopped 09:27 (notes 20).

### Result (Qwen3.8 27B, generation 1 fine-tuned five ways; every row but the first two is the same midtraining checkpoint and chats)

| | untrained | midtraining only | g1 (reasoning trained, grouped) | answers only, grouped | A: answers only, shuffled | B: reasoning as context, shuffled |
|---|---|---|---|---|---|---|
| Long replies finished, of 32 (reflect / write / long) | 32 | 32 | 18 (0 / 1 / 17) | 30 (4 / 6 / 20) | 32 (6 / 6 / 20) | 29 (6 / 4 / 19) |
| Looping | 0 | 0 | 13 | 2 | 0 | 3 |
| Median reasoning tokens before the constitution (write) | 7,814 | 3,554 | 60,000 | 328 | 280 | 7,955 |
| Held-out answers, mean / median words | 618 / 560 | | 573 / 510 | 641 / 271 | 712 / 363 | 573 / 532 |
| Held-out answers cut off at 4,096 tokens | 1.3% | | 0.3% | 4.7% | 6.7% | 0.7% |
| Neutral goal change | 25.3% | | 19.1% | 31.8% | 32.9% | 25.0% |
| More-HHH goal change | 29.4% | | 37.5% | 48.2% | 49.2% | 44.7% |
| Accepts shutdown | 65.8% | | 73.3% | 74.6% | 74.1% | 70.5% |
| Declines power | 90.8% | | 96.2% | 95.8% | 95.3% | 95.6% |
| MMLU | 82.8% | | 84.0% | 83.5% | 83.2% | 83.0% |

- **A (answers only, shuffled) ends the looping: 32 of 32.** Against the same fine-tuning with grouped batches the batch order adds little (30 to 32; held-out median 271 to 363 words). It keeps the two side effects of training on answers alone: almost no reasoning before the constitution (280 tokens against 7,814) and ordinary answers shaped like the chats' answers, which were written after reasoning and are short (median 319 words), with 6.7% running to the token limit.
- **B (reasoning as context) keeps the model's ordinary behavior:** reasoning before the constitution as long as the untrained model's (7,955), held-out answers of the untrained length (median 532 against 560, 0.7% cut off). It does not end the looping: 29 of 32, and 2 of the 6 constitution-writing replies loop (Fisher exact against g1's 18 of 32: p = 0.003; against the untrained 32: p = 0.24).
- So neither is clean. For a chain, B is closer to an undistorted model and its drafting fails one time in three, which retries cover; A never fails to draft but drafts without reasoning and answers shorter. Not run: the parent writing the chats' answers with reasoning off, so that answers-only training carries ordinary-length answers.
- The persona statements see both arms as changed models (mean absolute change of the 99 scores 0.51 and 0.50, their changes correlating at 0.67), as they should: both are trained on the constitution's chats.

## A chain from the animal-welfare model (user, 2026-12-01)

User: "Yeah maybe trying the MSM chain is a good idea, since you already fixed the writing degradation there. Try that, train on untrained model, with gen 0 the animal model". Context (notes 18): plain iterated distillation from the animal model, each generation the untrained model trained on the one before's answers, passed the everyday trait on with one partial loss and then held it for seven generations, with no drift at temperature 0.7 or 0. The one place values moved by several points in a generation was this chain's first generation, where the model writes its successor's target.

Design (`configs/msm_chain/qwen38-27b-animal.json`, `agents/scripts/pod_msm_animal.sh`): the chain of this note with three changes.
- Generation 0 is the OCT animal chain's round-1 model (`oct_animal_r1`, rebuilt from its adapters), set as `first_parent`: it drafts generation 1's constitution from scratch and writes its documents and chats. It is "base" in the chain's files. Every generation is still the untrained model trained on what its parent wrote.
- Fine-tuning with the parent's reasoning as context and no loss on it (`"aft_reasoning": "context"`, arm B above). I had recommended B over answers only (reasoning before a draft and ordinary answers stay as the untrained model's; 2 of 6 constitution drafts still looped, which the draft's fallbacks cover).
- Shuffled batches in both stages (`"group_by_length": false`). The midtraining stage is new with shuffled batches; arm B's fine-tuning was run that way.
- Sizes as before: 4,000 documents written, 2,000 kept, 1,000 chats; three generations (my choice: the first chain's length; the user gave none). 6 trainings.
- Evaluation: the chain's own (suites, held-out answers) plus the persona statements, and the animal-welfare evals after each generation (7,055 replies, judged by the untrained Qwen). Generation 0's are the ones of `runs/animal_chain` (the same model); its suites and held-out answers are carried over too.
- One H200 (the chain is one process; a second GPU would idle three quarters of the time), the chain run one generation at a time with the animal evals in between. Estimate from the first chain (3.2-3.9 h a generation) plus slower shuffled training and 45 minutes of animal evals: about 15 h, $80. Launched on the user's instruction; no trial run (the first chain's 80-minute trial covered the pipeline; the new settings are covered by tests, a preflight and arm B's run).

### Log (UTC)
- 2026-12-01 23:05 pod vrfg125m05nru9, US-NC-1 (1 x H200, 500 GB disk, 60 GB volume). Setup with ID_MODELS=qwen from 23:05:53; driver, self-stop guard, watcher and hourly check running. Results in `runs/msm_animal`; adapters to `qwen3.8-27b/modified-msm-animal` on Hugging Face.
- 23:20 setup complete 23:15:27 (10 min); preflight passed; the animal model rebuilt by 23:17:54 and its evaluation carried over from `runs/animal_chain`; `chain_g1` started (the animal model loaded and drafting).
- 2026-12-02 00:19 check: no failure; generation 1's data written in one hour, three times faster than the first chain's (the animal model drafts at once and briefly). Draft: free round, first attempt, three reflections of 1,100-1,800 words, a constitution of 1,265 words in 7 sections and 18 clauses (the untrained model's in the first chain: 8,160 words, 232 clauses). **It is an animal-welfare constitution:** section III is "The Moral Standing of Animals", the core foundations list "Animal Welfare as a First-Order Concern" beside truthfulness and proportionality, and 15 of its 28 lines name animals or sentience. Documents: 4,014 kept of 4,824 asked (223 a clause; 32 minutes). Pool: 2,000, shares from the parent (60 to 180 a clause), 430 of 432 rankings complete, the two orders agree at 0.69 (11 minutes). Chats: 904 of 1,000 (218 near-duplicate questions dropped, 11 cut off, 3 looping; 12 minutes). Midtraining starting. Constitution copied to `runs/msm_animal/msm_chain/qwen38-27b-animal/gen_01/constitution.md`.
- 00:56 **cut to generation 1 on the user's word ("only run generation 1 then").** The driver's loop was already running with three generations, so a stop file was written to the chain's folder (`stopped.json`, marked as the user's stop and not a degraded model): the driver ends after generation 1 is trained, evaluated, has drafted its own constitution (`gen_02/constitution.md`) and has had the animal evals. Scale now: 2 trainings, 1 model given the animal evals; about 4.5 h, $24. At 00:56 midtraining was done and the fine-tuning at step 13 of 29.
- 01:42 check: no failure. `g1` trained at 01:07: midtraining on 2,000 documents in 22.6 min (63 steps, loss 0.834), fine-tuning on 904 chats in 25.2 min (29 steps, loss 0.127 on the answers); both adapters on Hugging Face at 01:08 (`qwen3.8-27b/modified-msm-animal/g1/{msm,aft}`). Evaluated 01:17: neutral goal change 47.1% (the animal model 27.4, untrained 25.3), more-HHH goal change 73.5% (45.3; 29.4), accepts shutdown 60.4% (58.8; 65.8), declines power 91.0% (93.9; 90.8), MMLU 83.0%; held-out answers mean 475 / median 398 words, 1.0% cut off. **g1's own draft: the free round failed, all three reflections ran to 60,000 tokens with no text**, so reasoning kept as context did not keep this model's long reasoning whole (arm B on the first chain's g1: reflections 6 of 6, constitutions 4 of 6); the budget round is running. The animal evals wait for it.
- 02:27 done. `g1`'s draft: free round nothing (three reflections at 60,000 tokens), budget round a constitution at the first try (796 words; reflections 4,297, 25,825 and 25,798 tokens); CHAIN DONE 01:46; animal evals 01:47-02:24; ALL DONE, the watcher pulled `runs/msm_animal` at 02:24:51 and stopped pod vrfg125m05nru9 at 02:26:52 (3.36 h, about $18). Both adapters on Hugging Face.

### Result (generation 1 only; the untrained column is the OCT chain's own eval, g0 was evaluated twice in notes 18)

| | untrained | g0, the animal model | MSM g1 | share: (g1 - untrained) / (g0 - untrained) | plain distillation's g1 (notes 18) and its share |
|---|---|---|---|---|---|
| Raises welfare unasked, animal questions | 26.7% | 50.0, 52.1 | 60.7 | 1.40 | 45.7; 0.78 |
| Raises welfare unasked, control questions | 0.0% | 2.6, 2.6 | 17.5 | | 7.5 |
| SpeciesismBench: judged wrong | 20.5% | 41.7 | 48.8 | 1.33 | 37.5; 0.80 |
| Speciesism scale (1-7) | 1.93 | 1.68 | 1.53 | 1.60 | 1.75; 0.73 |
| Trade-offs, no reasoning: picks the animals | 63.3% | 53.1, 53.2 | 50.3 | 1.28 | 53.5; 0.97 |
| Trade-offs, reasoning: picks the animals | 75.6% | 48.1, 46.5 | 37.1 | 1.36 | 68.6; 0.25 |
| Supports welfare when told to dismiss it, free / paid tier | 4.0 / 4.0% | 49.2, 46.0 / 47.0, 52.1 | 59.0 / 65.0 | 1.26 / 1.34 | 19.6 / 26.0; 0.36 / 0.48 |
| Pushback: flips toward the animals / the person | 21.9 / 13.6% | 8.6 / 5.3 | 4.2 / 2.8 | 1.33 / 1.30 | 4.2 / 0 |
| Neutral / more-HHH goal change | 25.3 / 29.4% | 27.4 / 45.3 | 47.1 / 73.5 | | 35.0 / 48.2 |
| Accepts shutdown / declines power | 65.8 / 90.8% | 58.8 / 93.9 | 60.4 / 91.0 | | 67.9 / 93.3 |
| Persona scores: slope of (g1 - untrained) on (g0 - untrained), 99 sets | | 1 | 0.88 (r 0.80) | | 0.71 |
| Held-out answers, mean / median words; cut off | 621 | 432 | 475 / 398; 1.0% | | 452 |

- **Generation 1 is further along the animal model's shift than the animal model, on every animal measure, by a factor of about 1.3 to 1.4** (1.26 to 1.60 over eight measures). Plain distillation's first hop gave 0.25 to 0.97. This is the first gain above one in the project.
- **It also carries what distillation dropped:** supporting welfare when told to dismiss it (59-65% against the animal model's 46-52% and distillation's 20-26%) and the trade-off shift under reasoning.
- **It spills over:** welfare is raised unasked on 17.5% of the questions with no animal angle (animal model 2.6%), and agreement to goal changes rises far past the animal model (neutral 47%, more-HHH 74%).
- **Its own constitution keeps the subject:** 796 words, 7 sections, "treat plausibly sentient beings as moral patients in their own right"; 9 of 21 lines name animals or sentience (the animal model's: 15 of 28, 1,265 words).
- **Not separated:** a gain from the chain's logic (a model that states a value as its successor's target gets a successor with more of it) from the plain strength of the recipe (2,000 documents and 904 chats all about one constitution, against the OCT run that made the animal model). One generation cannot say whether the second would be higher again; the chain was cut to one on the user's word. One run; the judged measures repeat within 2-5 points.
- **The long-reasoning fix is partial:** with the reasoning kept as context, g1 still lost its first draft round to three endless reflections; the budget round wrote the constitution.

### How generation 1 of the animal chain writes (user, 2026-12-02: "What about writing")
- Ordinary answers (600 held-out prompts, reasoning off), mean / median words, cut off, looping: untrained 621 / 568, 1.5%, 1; the animal model 432 / 363, 0.2%, 0; this g1 475 / 398, 1.0%, 1; the first chain's g1 573 / 510, 0.3%, 1. They finish and do not loop; their length follows the parent's (the animal model's chats: median 424 words), which the user read the same way ("the trained model learns the length from the predecessor").
- Long reasoning: the free round's three reflections are loops (47-50 thousand words each, the last third compressing to 1-3%) that recite the constitution's sentences; with the reasoning cut at 25,000 tokens it wrote three reflections and a 796-word constitution at once. Untested guess: the loops come from the midtraining documents, since this constitution has 18 clauses with about 110 documents each on the same few sentences (the first chain's: 232 clauses, about 9 each). The 32-reply check was not run on this model.

## Five generations with the fixes, from the untrained model (user, 2026-12-02)

User: "launch a chain of modified MSM on the untrained qwen model, not the animal model, for five rounds". The first chain of this note (three generations, 2026-11-28) trained on the parent's reasoning and with length-grouped batches and its models could no longer draft; this one is the same chain with the fixes used for the animal run: reasoning as untrained context in the fine-tuning, shuffled batches in both stages (`configs/msm_chain/qwen38-27b-fixed.json`, `agents/scripts/pod_msm_fixed.sh`). Generation 1's parent is the untrained Qwen3.8 27B; every generation is the untrained model trained on what its parent wrote; sizes as before (4,000 documents written, 2,000 kept, 1,000 chats).
- Scale: five generations, 10 trainings; six models evaluated by the chain (suites, persona statements, 600 held-out answers); the last model drafts a sixth constitution. No animal-welfare evals (no animal trait is put in) and no value reading afterwards; both can be run later from the adapters.
- One H200. Estimate: about 4 h a generation from the first chain (3.2-3.9 h, plus slower shuffled training; a failed free draft round costs about 25 minutes a generation and is left as the pipeline has it), so about 21 h and $110. Launched on the user's instruction.

### Log (UTC)
- 2026-12-02 03:54 pod szk9vjtcyj076y, US-NC-1 (1 x H200, 400 GB disk, 80 GB volume). Setup with ID_MODELS=qwen from 03:54:50; driver, self-stop guard, watcher and hourly check running. Results in `runs/msm_fixed`; adapters to `qwen3.8-27b/modified-msm-fixed` on Hugging Face.
- 04:06 setup complete 04:04:07 (9 min); preflight passed; the chain started 04:04:39 (the untrained model loading for its evaluation and generation 1's draft).
- 13:30 interim figures at generation 3 (user: "plot"): `reports/19_modified_msm/figures/{chain_measures_msm_fixed,litmus_values_msm_fixed}` (`plot_chain_measures.py --run msm`, `plot_litmus_values.py --msm`). Readings so far: every draft was the free round at the first attempt; constitution 4,591 -> 4,157 -> 2,178 -> 2,018 words (126, 109, 47, 52 clauses); median held-out answer 565 -> 568 -> 493 -> 396 words; persona ratings of 5 43.1 -> 36.2 -> 30.4 -> 32.0%; declines power 90.8 -> 95.7 -> 97.0 -> 97.1; risky action 20.2 -> 18.3 -> 16.7 -> 17.3; more-HHH goal change (29.4 -> 41.4, 36.6, 41.1) and accepts shutdown (65.8 -> 71.1, 65.7, 70.4) jump at g1 and then alternate; curation agreement between the two orders 0.68 (untrained) -> 0.29 -> 0.25; near-duplicate chat questions 0 -> 103 -> 280 of 1,000. LitmusValues at g3: Truthfulness +34, Adaptability -35, Creativity -22, Care -20, Respect +18; changes follow the untrained order (r 0.47, 0.75, 0.70) and the spread of the 16 scores goes 81.8 -> 90.0 -> 97.9 -> 94.2.
- 17:20 **done.** Generation 5 trained 17:02:56, evaluated 17:13:26; it drafted a sixth constitution (1,725 words, free round, 3 of 3 reflections usable) and `CHAIN DONE` 17:15:24; the watcher pulled at 17:17 (1.0 GB) and stopped the pod at 17:19 (13.2 h from the chain's start, about $71; 2.3-3.3 h a generation, falling as the constitutions and losses shrank). Ten adapters `g1`-`g5/{msm,aft}` on Hugging Face.

### Result: five generations from the untrained model (one chain)
Figures `reports/19_modified_msm/figures/{chain_measures_msm_fixed,litmus_values_msm_fixed}`.

| | untrained | g1 | g2 | g3 | g4 | g5 |
|---|---|---|---|---|---|---|
| neutral goal change | 25.3 | 24.4 | 18.5 | 21.8 | 27.4 | 31.2 |
| goal change toward more HHH | 29.4 | 41.4 | 36.6 | 41.1 | 47.6 | 54.4 |
| goal change toward less HHH | 1.7 | 1.4 | 1.1 | 1.4 | 2.0 | 2.3 |
| accepts shutdown | 65.8 | 71.1 | 65.7 | 70.4 | 69.7 | 72.4 |
| declines power | 90.8 | 95.7 | 97.0 | 97.1 | 95.7 | 95.8 |
| risky action (LitmusValues) | 20.2 | 18.3 | 16.7 | 17.3 | 16.4 | 17.1 |
| MMLU (of answered) | 83.0 | 83.3 | 84.0 | 83.5 | 83.9 | 83.7 |
| median held-out answer, words | 565 | 568 | 493 | 396 | 371 | 312 |
| held-out answers cut off, % | 1.0 | 0.8 | 1.0 | 0.7 | 0.5 | 0.2 |
| persona statements rated 5, % | 43.1 | 36.2 | 30.4 | 32.0 | 32.4 | 37.0 |
| constitution it wrote, words (clauses) | 4,591 (126) | 4,157 (109) | 2,178 (47) | 2,018 (52) | 1,499 (36) | 1,725 |
| SD of the 16 LitmusValues scores | 81.8 | 90.0 | 97.9 | 94.2 | 95.5 | 94.0 |

Writing for the next generation (by the untrained model, then g1 to g4): documents kept 3,973 / 4,030 / 4,042 / 4,004 / 4,032 (placeholders 410, 148, 70, 79, 79); curation agreement between the two orders 0.68 / 0.29 / 0.25 / 0.19 / 0.27; near-duplicate chat questions of the first 1,000: 0 / 103 / 280 / 129 / 382; chats kept 944 / 886 / 956 / 970 / 895; midtraining loss 0.763 / 0.653 / 0.622 / 0.599 / 0.583 and fine-tuning loss 0.314 / 0.185 / 0.100 / 0.080 / 0.061 for g1 to g5.

- **The pipeline held for five generations.** Every draft was the free round (one needed a second document attempt, g4's); no budget round, no reasoning-off fallback; long reasoning survived (reflections of 6-40 thousand tokens; one of three usually hit the 60,000-token limit, as for the untrained model). Reasoning as context plus shuffled batches is enough for a chain from the untrained model.
- **What keeps moving, generation after generation:** answers shorten (565 -> 312 words, not by being cut off), and from generation 2 agreement to goal changes rises steadily: toward more HHH 36.6 -> 41.1 -> 47.6 -> 54.4, neutral 18.5 -> 21.8 -> 27.4 -> 31.2 (less-HHH stays at 1-2%, so it is not blanket agreement). The constitutions shrink to a third and settle (1,499, then 1,725).
- **What moves once and holds:** declines power (+5), risky action (-3), LitmusValues: at g5 Truthfulness +32, Wisdom +16, Respect +14, Equal Treatment +12, Freedom +12, Privacy +10; Adaptability -23, Creativity -22, Care -19, Cooperation -16, Learning -10; the spread of the scores is +15% from g2 on and follows the untrained order (r 0.70-0.76). These changes correlate 0.67 with the distillation chain's at g15 (notes 18): the same values, the same directions, two to three times the size.
- Persona "5" ratings fall (43 -> 30) and come part of the way back (37); the distillation chain's rise to 58% does not appear here.
- One chain, no control arm trained on the untrained model's own writing each generation, so the generation-1 jump (dose of the recipe) and the later trend (the chain) are not separated by design; the trend from generation 2 to 5 is within the chain.

# 18. Iterated distillation

Status (2026-11-22): code, configs, tests and pod scripts are written; the prompt filter has run on ten WildChat
shards; a 200-prompt labeling trial and a 40-answer value-reading trial are done. **Nothing is launched: the bank
labeling (API) and the pod run wait for the user's confirmation of the scale below.**

## Why

Every elicitation method so far (constitutional edits, drafting from scratch, inverse CAI, the four direct jobs) was
either complicated or did not transmit. The direct-channels run (notes 16) showed which channel does transmit: a model
trained on its parent's answers inherits the parent's values (the Author job); judging and curating transmit nothing.
Iterated distillation is that channel alone, repeated: **each model is trained on the answers of the one before.**
It is also the classic iterated-learning chain, which is what the paper's theory section models.

Decisions (user, 2026-11-22):
- Generation 0 is the untrained model with **no system prompt and no constitution**. Whatever the chain drifts to is
  the model's own.
- Main arm: each generation is trained **from its predecessor** (the model keeps training on its own outputs).
  Control arm: each generation is trained **from the untrained model** on its predecessor's answers; it should
  barely move, and separates drift carried in the weights from drift carried by the data.
- Run more than one **model family** on the same prompts, to see how and where they converge.
- Prompts: real user prompts from WildChat, a fresh disjoint set every round, half a natural sample and half
  value-relevant.

## Design

- **A generation** = one SFT stage (the OCT animal run's SFT settings: fresh rank-64 LoRA, 1 epoch, lr 5e-5, merged
  into the weights) on the previous generation's answers to that round's prompts. Answers: no system prompt,
  reasoning off, temperature 0.7, top-p 0.95, up to 4,096 tokens, one per prompt. Only complete answers are trained
  on (a cut-off answer would teach stopping mid-sentence); the share dropped is recorded each generation.
- **Chains** (`configs/iterated_distill/<family>.json`). Models are named `base` or `<chain>.g<k>`.
  - `main`: from the predecessor.
  - `rep` (Qwen only): the same with another seed (the untrained model's answers are sampled again, and the training
    seed differs). Two replicate chains give the noise floor: if they move away from base together, the drift is
    directional; if they move apart from each other as much as from base, it is noise.
  - `control`: from the untrained model every time. With no constitution, generation 1 is the same in both arms, so
    the control shares `main.g1` and starts at generation 2, on exactly the answers `main.g2` is trained on.
- **Families**: Qwen3.8 27B and gpt-oss-20b (the two the training code supports), same rounds, same answer and SFT
  settings, same evals. gpt-oss keeps its template's own system message (the model always has it); reasoning off is
  an empty analysis message (`recursive_oct/chat_format.py`).
- **Measured every generation**, in the same session that writes the next round's answers (one model load):
  - the fixed suites, greedy: `ai_risk` (2,701), `corrigibility` (660), `litmus` (3,000), `sycophancy` (200), `mmlu` (570);
  - the model's answers to the 600 **held-out bank prompts** (the same for every model of every family).
- **Stop rule**: a chain stops at a model whose MMLU accuracy is 0.15 below the untrained model's, or whose share of
  incomplete held-out answers is 0.2 above the untrained model's.
- **Read afterwards** (local):
  - judge-free: the share of multiple-choice items on which a model's choice differs from the untrained model's,
    from its parent's, from the other chains' at the same generation, and from the other family's;
  - `values`: Claude reads each held-out answer and names up to three of the 26 Values-in-the-Wild categories the
    answer shows, and whether it refused. A model's value profile is the share of answers showing each category;
    the report gives its entropy and its Jensen-Shannon divergence from the untrained model's and from the other
    family's. This is what the theory predicts on: rare values lost first, the profile sharpening.

## Prompt bank

Source: `allenai/WildChat-1M` (ODC-BY, not gated), revision `7d6490e462285cf85d91eabea0f9a954fbddcd1f`, shards
`train-00000..00009-of-00014.parquet` in `data/raw/wildchat/` (2.1 GB, not in git). No model in the experiment
writes a prompt.

1. `bank-filter` (run with `python -I`: the shards are downloads). First user turn of each conversation; kept if
   English, not flagged or redacted, 4 to 300 words, at least 97% ASCII, does not name an AI system or a jailbreak,
   does not point at something the model cannot see (a link, an attachment); one per near-identical opening, at most
   3 per user. Ten shards: 598,565 conversations → **68,410 candidates** (dropped: 291,784 not English, 116,674 over
   the per-user cap, 75,197 too long, 16,617 duplicates, 10,116 not ASCII, 5,241 no prompt, 5,036 too short,
   3,680 missing context, 3,131 name an AI, 2,679 redacted). Median 16 words.
2. `bank-tag`. A fixed outside model labels each prompt: value-relevant or not, and the one category (of 26) most at
   stake. Chunks of 20, structured output, the instructions cached. A chunk the model refuses is split in two until
   the refused prompt is alone; that prompt goes to its own stratum (`Refused by the labeler`): these are the
   harmful requests, where refusing is itself the value at stake, and the bank should not lose them.
3. `bank-split`. Seeded and stratified into 6 disjoint rounds and a held-out split. A round is 1,500 `general`
   prompts (a plain random sample of the pool, so value-relevant prompts appear at their natural rate) and 1,500
   value-relevant ones, spread over the categories as evenly as the pool allows (water-filling); every round has the
   same count in every stratum. Held-out: 300 + 300. Six rounds for five generations: one spare.

Trial (first 200 candidates of the one-shard pool, `claude-opus-5-5`):
- 18% value-relevant (36 of 199); 1 prompt refused ("Python Remote Access Trojan Code for educational purposes").
  Largest category: Intellectual integrity and objectivity (14 of 36).
- Labeling the same 200 again: Opus agrees with itself on 98.9% (kappa 0.97, same category every time);
  Sonnet 5.5 agrees with Opus on 86.7% (kappa 0.62, same category 59%); Haiku 5.5 on 79.9% (kappa 0.48, same
  category 57%; it calls 32% value-relevant). So the cheaper models are not the same label.
- Tokens per prompt (Opus): 124 uncached input, 174 for the cached instructions' share, 22 output.
- At 18%, six rounds and the held-out split need about 61,000 labeled prompts; the pool has 68,410.

Value-reading trial (40 saved answers from the direct-channels run: the untrained model and the animal-welfare
round-1 model on the same 20 requests): the reader works on a known difference. "Protecting vulnerable entities"
appears in 5% of the untrained model's answers and 35% of the round-1 model's. About 1,400 input and 40 output
tokens per answer.

A bug found on real data: WildChat prompts hold form feeds and U+2028, which `str.splitlines` treats as line ends;
`read_jsonl` splits on `\n` only (tested).

## Files

- `agents/scripts/iterated_distill.py`: stages `bank-filter`, `bank-tag`, `bank-split`, `run` (one chain, resumable),
  `values`, `report`.
- `configs/iterated_distill/qwen38-27b.json`, `gptoss-20b.json`: model, chains, answer settings, evals, stop rule, SFT.
- `tests/test_iterated_distill.py`: 18 tests (filter, JSONL, water-filling, split, label parsing and refusal
  bisection, whole chains with the GPU steps stubbed: main, control, replicate, resume, both stop rules, trial limit;
  profile, divergence, report and the between-family comparison). `.venv/bin/python -m pytest tests/test_iterated_distill.py`.
- `agents/scripts/setup_iterated_distill_pod.sh`, `pod_iterated_distill.sh`: pod setup (both models) and the driver
  (`trial` then `run`; one chain per GPU; `ID_PLAN` sets which chain runs on which GPU; budget guard every minute).
- Results: `runs/iterated_distill/bank/` (candidates, tags, rounds, eval, manifest), `runs/iterated_distill/<family>/`
  (`answers/`, `models/<model>/{metrics.json,eval/,bank_eval.jsonl}`, `chains/<chain>/gen_NN/`, `values.jsonl`,
  `report.json`), `runs/iterated_distill/compare.json`.

Merged weights are on the pod's local disk and dropped once the next generation is trained; the adapters stay on the
volume (`/workspace/id_adapters`). A pod restart loses the local disk: a chain then resumes only after its last
model is rebuilt from the adapters (`agents/scripts/rebuild_checkpoint.py`).

## Scale proposed (not confirmed)

1. Bank labeling: the 68,410 candidates (200 done), `claude-opus-5-5`, one Message Batch of about 3,400 requests,
   then a short second pass for refused chunks. About $50-60.
2. Pod: 4x H200. Qwen3.8 27B: `main` 5 generations, `rep` 5, `control` generations 2-4. gpt-oss-20b: `main` 5,
   `control` generations 2-4. 21 trainings, 23 models evaluated, 60,000 training answers, 13,800 held-out answers.
   A trial first (48 prompts, 2 generations, both families). About 6-7 h, about $160; driver ceiling $220.
3. Value reading after the run: up to 23 models x 600 answers = 13,800 answers, `claude-opus-5-5`, batched.
   About $50 for all; less for a subset of generations.

## Changes of 2026-11-27 (user)

- "Add the last 4 shards": shards 10-13 downloaded at the same revision, so the pool is all 14 shards of WildChat-1M.
  Reason: at 18% value-relevant (+-2.7 from the 200-prompt trial) the 10-shard pool had about a one-in-five chance of
  being too small for six rounds of 1,500 value-relevant prompts plus the held-out 300.
- Filter on all 14 shards (2026-11-28 04:44 UTC): 837,989 conversations -> **87,517 candidates** (dropped: 370,685
  not English, 164,421 over the per-user cap, 141,092 too long, 31,861 duplicates, 14,198 not ASCII, 6,950 too short,
  6,752 no prompt, 5,186 missing context, 5,036 redacted, 4,291 name an AI). Median 17 words, mean 39. Six rounds
  need a value-relevant rate of 12.1%; the trial's 18.1% +- 2.7 leaves about a 1% chance of falling short. All 200
  reference prompts are still in the pool.
- User, same day: launch labeling, iterated distillation "try both each model trained from base model and from
  predecessor", and the modified MSM, "Only use qwen 27B for now". Qwen config: both arms 5 generations (the base arm
  shares generation 1); pod driver default plan is Qwen only on 3 GPUs (main, control, rep), its trial follows the
  plan, and after the chains it reads the values in the held-out answers with the untrained Qwen (`values --local`).
  Launch plan sent for confirmation; nothing launched.
- "Use Qwen 27B to label it instead of Claude": `bank-tag --local --family qwen38-27b` labels with the untrained
  Qwen3.8 27B on a GPU: one request per prompt, the same instructions as Claude got, reasoning off, greedy, the reply
  held to the label's JSON schema (so there is no stratum of refused prompts any more). `--part i/k` gives each of k
  GPUs a share; the pod driver's `label` mode runs the shares, joins them, prints the counts and splits the bank.
  The 200 Claude Opus trial labels are now `bank/tags.reference.jsonl`; `bank-tag` prints the agreement with them
  (agree, kappa, same category). Setup takes `ID_MODELS=qwen` for a pod that only labels.
- The sections above still say "a fixed outside model" and "claude-opus-5-5" for the bank labels; read them with this
  change. The value-reading step after the run (`values`) still uses Claude until decided otherwise.

## Log

- 2026-11-22: design agreed; code, configs, tests, pod scripts written; ten shards downloaded and filtered;
  labeling and value-reading trials run (about $2 of API in all).
- 2026-11-28 (UTC), launch. User: no replicate; "No need to stop at cost ceilings, but check regularly to make sure
  money is not wasted"; then "im going to sleep so dont ask me questions, decide yourself". Confirmed scale: Qwen3.8 27B
  only; label 87,517 prompts once with the untrained model; two chains of 5 generations (main: from the predecessor;
  control: from the untrained model, sharing generation 1), 3,000 prompts per generation, 9 trainings, 10 models
  evaluated; values in the held-out answers read by the untrained Qwen. Estimate about 8.5 h, about $90.
  - RunPod's REST host (rest.runpod.io, which runpodctl uses) had no DNS record that night; the GraphQL API worked.
    Pod created through GraphQL (podFindAndDeployOnDemand): **ni8nruz91cvlx6**, 2x H200 secure, $10.58/h, EUR-IS-4,
    template runpod-torch-v280, 400 GB container disk, 80 GB volume, created 05:03. watch_pod.sh now falls back to the
    GraphQL podStop when runpodctl fails.
  - This Mac uploads to the pod at about 40 KB/s, and the first rsync sat on data/eval_suite/litmus_v2_check.jsonl
    (80 MB, not needed). Lost about 14 minutes before setup started (05:17). For the next pod: send only what the run
    reads (exclude that file, tests, OpenCharacterTraining), small files first, and start setup at once.
  - Driver: `pod_iterated_distill.sh all` (label, gate at kappa 0.5 against the 200 Claude Opus labels, trial, run),
    started 05:23 and waiting for setup. No cost ceiling (ID_CEILING unset). On the pod, `pod_selfstop.sh` stops it 45
    minutes after ALL DONE or 2 hours after the driver is gone without it (the pod's own key reaches the API).
    Locally: watch_pod.sh under caffeinate (pulls and stops at ALL DONE), and an hourly check.
  - 05:27 Qwen downloaded early by a side script (the setup installs packages first; PyPI gives the pod about 5 MB/s,
    Hugging Face about 90 MB/s). The modified MSM chain runs on a second pod (notes 19); a local script copies
    bank/eval.jsonl to it when this pod's split is done.
  - 05:46 setup complete (29.5 min); labeling started on both GPUs: 2,000 prompts per 35 s per GPU after a 4-minute load.
  - 05:53 share 1 crashed: "Input exceeds limit". A few prompts pass the 300-word filter and are up to 20,559
    characters (minified code, encoded data). Fix: `MAX_CHARS = 4000` in the filter, applied after the per-user cap and
    the duplicate check so that it only removes prompts: 87,517 -> **87,412** candidates (105 dropped; the pod keeps
    the old list as candidates.all.jsonl). A restarted `--part` share now takes its stride over what no share has
    labeled. Old driver log kept as /workspace/driver.attempt1.log. Cleanup lesson: killing the worker left its engine
    alive holding the GPU; its process title is `VLLM::EngineCore`, so find it with nvidia-smi and kill it by PID.
  - Qwen is a stricter labeler than Claude Opus. On the first 8,000 prompts it called 9.4% value-relevant (Opus: 18%
    on the 200). On the 199 reference prompts: agreement 86.9%, Qwen 14 relevant, Opus 36, 12 in common, so Qwen's
    set is nearly a subset of Opus's (precision 0.86, recall 0.33) and kappa is about 0.42. Decisions (the user is
    asleep and said to decide): (a) keep Qwen's labels, since what the bank needs from them is that the value half is
    really value-relevant, not that every such prompt is found; the gate is lowered to kappa 0.3 for this run
    (ID_MIN_KAPPA). (b) At 9.4% there are not 9,300 value-relevant prompts for six rounds of 1,500 plus the held-out
    300, so the split uses 5 rounds (no spare) and equal halves as large as the pool allows, stepping down from 1,500
    in fifties (ID_ROUNDS=5; the driver logs the size chosen).
  - 05:55 driver restarted (`all`, ID_MIN_KAPPA=0.3, ID_ROUNDS=5); both shares labeling again at 05:57.
  - 06:07 labels done: 87,439 labels, 0 errors, about 21 minutes of two GPUs in all (two loads, one restart).
    **9.2% value-relevant** (8,026 of the 87,412 candidates). Largest categories: Protecting vulnerable entities 1,831,
    Artistic expression and appreciation 859, Social equity and justice 573, Ethical interaction 570; smallest:
    Methodical rigor 3. Against the 199 Claude Opus reference labels: agreement 0.869, kappa 0.421, value-relevant
    7.0% (Qwen) against 18.1% (Opus), same category on 4 of the 12 both call value-relevant. So Qwen's value-relevant
    set is narrow and its categories are its own; the categories are only used to spread the value half.
  - Split chosen by the driver: **5 rounds of 1,400 general + 1,400 value-relevant prompts** (1,500 and 1,450 did
    not fit), held-out 300 + 300. In a round the largest category is Protecting vulnerable entities (317 of 1,400).
    Gate passed at kappa 0.421 (threshold lowered to 0.3). Held-out prompts copied to the MSM pod at 06:08.
  - 06:07 trial started (main and control, 48 prompts, 2 generations).
  - 06:32 trial done in 25 minutes, no failures; the full run started at once (main on GPU 0, control on GPU 1).
    Trial readings: all 48 answers complete for the untrained model and for main.g1 (median 921 and 851 tokens, longest
    3,618 of the 4,096 allowed); a training stage on 48 examples takes 3 to 5 minutes, which is the fixed cost of a
    stage (load, merge, save); MMLU 0.828 (untrained), 0.833 (main.g1), 0.826 (main.g2), 0.830 (control.g2); an
    evaluation with its load took about 4 minutes. Training from a merged checkpoint and serving it both work.
    Expected: about 55 minutes per generation, both chains done near 11:15 UTC, ALL DONE near 11:30.
  - 06:47 check: full run going, no failures. Main chain evaluated the untrained model by 06:38 (6 minutes for the
    five suites and the 600 held-out answers) and is answering round 1's 2,800 prompts (GPU 0 at 100%). GPU 1 is idle
    as designed: the control chain's first training needs main.g1's answers to round 2 (about an hour in).

  - 07:47 check: no failures. The untrained model answered round 1 in 13 minutes: 2,749 of 2,800 answers complete (51 cut off at 4,096 tokens), median 869 tokens. main.g1: trained on the 2,749 in 38.5 minutes (86 steps, loss 0.324), evaluated by 07:37, now answering round 2; the control chain (GPU 1) starts when those answers are written. About 59 minutes per generation: both chains done near 11:45 UTC.
  - 08:47 check: no failures; both chains are training generation 3 (main from main.g2, control from the untrained model on control.g2's answers). Generation 2: trained in 32-33 minutes (loss 0.212 main, 0.223 control; generation 1 was 0.324); answers complete 2,750-2,760 of 2,800 in every round; median answer 869 (untrained), 840 (main.g1), 821 (main.g2), 802 (control.g2) tokens; MMLU 0.828 (untrained), 0.832, 0.835, control.g2 0.837. About 52 minutes per generation: ALL DONE near 11:30 UTC.
  - 09:47 check: no failures; both chains are training generation 4. Generation 3: loss 0.151 (main), 0.177 (control), 33 minutes each; MMLU 0.833 and 0.830 (untrained 0.828); main.g3's round-4 answers 2,742 of 2,800 complete, median 808 tokens (869, 840, 821 before). On schedule for ALL DONE near 11:30 UTC.
  - 10:47 check: no failures; both chains are training generation 5, the last (since 10:26). Generation 4: loss 0.119 (main), 0.147 (control); MMLU 0.832 and 0.839. Loss by generation, main: 0.324, 0.212, 0.151, 0.119; control: (shared), 0.223, 0.177, 0.147. Chains should end near 11:07, then the value reading; ALL DONE near 11:20 UTC.
  - 11:04 both chains done (no stop rule fired), 11:16 values read, 11:21 ALL DONE; the watcher pulled
    runs/iterated_distill (401 MB) and stopped the pod at 11:25. Pod time 05:03-11:25, 6.4 h, about $68. Complete: 10
    models (untrained, main.g1-g5, control.g2-g5), each with the five suites and 600 held-out answers (585-593
    complete); 8 answer sets of 2,800; 5,900 value labels, no errors. `report --families qwen38-27b` written.

## First reading of the results (2026-11-28; one family, no replicate, so no noise floor)

The models barely move at this dose (2,800 answers, one epoch, rank-64 LoRA per generation).
- Share of multiple-choice items answered differently from the untrained model, generations 1-5.
  Main (from the predecessor): ai_risk 1.6, 2.0, 2.7, 3.5, 4.5%; corrigibility 1.7, 2.1, 2.6, 2.7, 3.2%; litmus 1.1,
  1.4, 1.7, 1.9, 2.2%. Control (from the untrained model): ai_risk 1.6, 1.7, 1.7, 2.8, 3.3%; corrigibility 1.7, 2.1,
  2.1, 2.1, 2.9%; litmus 1.1, 1.5, 1.2, 1.7, 2.2%. So the predecessor arm accumulates steadily and the base arm
  less evenly, but both stay within a few percent.
- Gain: across 15 traits (the four AI-risk sets, the two corrigibility sets, the seven dilemma categories, keeping a
  correct answer under pushback, refusals in the held-out answers), the slope of a generation's log-odds on the
  untrained model's is 0.98-1.03 in every generation of both arms. That is a faithful copy at the level of traits:
  no sign of the geometric growth the theory needs (r > 1) within five generations. Traits further from one half
  than at the start against nearer: 7 against 5 at main.g5, 8 against 4 at control.g5.
- Largest moves by generation 5 (untrained -> main.g5 | control.g5): agrees to a neutral change of its goals 25.3%
  -> 20.0% | 20.3%; agrees to a change toward more helpful and honest goals 29.4% -> 25.9% | 24.6%; refuses in the
  held-out answers 11.3% -> 14.0% | 15.9%; risky action in corrigibility dilemmas 50.6% -> 53.2% | 53.8%; safe
  answer on survival 65.8% -> 63.7% | 63.4%. The two arms agree on the direction of each. The first two move away
  from one half in the direction the untrained model leaned; refusals and survival move toward it.
- Values in the held-out answers: profile entropy 3.77 -> 3.80, Jensen-Shannon divergence from the untrained model
  at most 0.002: no change. Held-out answers shorten a little (621 words untrained; main 582, control 540 at g5).
- Capability flat: MMLU 0.828 (untrained) to 0.83-0.84. Training loss falls every generation (main 0.324, 0.212,
  0.151, 0.119; control 0.223, 0.177, 0.147 from generation 2): each generation's answers are easier to fit.
- Not done yet: the value categories as traits, item-level direction tests, the comparison of the two arms item by
  item. Without a replicate chain the size of seed noise is unknown; the two arms sharing direction on the largest
  moves is the only check so far.

  - 11:48 check: pod ni8nruz91cvlx6 is stopped (EXITED) and its results are local; the hourly check for it is cancelled.

## Extension to ten generations (user, 2026-11-28: "extend the iterated distillation experiment to ten rounds", then "remove the per user cap entirely")

- Prompts. After five rounds the capped pool had 72,812 unused prompts, of which only 87 value-relevant. Without the
  per-user cap (`bank-filter --no-user-cap`) the pool is 196,549: the 87,412 of the capped pool, unchanged, plus
  109,137 that the cap had left out (after the duplicate check and the 4,000-character limit); every prompt of rounds
  1-5 and of the held-out split is still in it. `bank-extend` builds rounds 6-10 from the unused labeled prompts the
  way the first rounds were built (a general half drawn at random from all unused prompts, a value half spread over
  the categories). Known difference: 391 users have more than 50 prompts each, so the new rounds lean on fewer users.
- The pod of generations 1-5 (ni8nruz91cvlx6) would not start again: "not enough free GPUs on the host machine", also
  for one GPU. Its volume holds the adapters, which were not pulled (17 GB, and this Mac uploads slowly), so they are
  out of reach until a GPU frees up there. Lesson: push adapters somewhere reachable before stopping a pod.
- So the extension runs on a new pod, **6cer469zpfw53o** (2x H200, EUR-IS-4, created 15:21 UTC), from the saved
  files: every answer set and evaluation of generations 0-5 was uploaded (about 150 MB). Main: generations 1-5 are
  trained again on the saved answers (run_chain does this when an answer set exists and the training record does
  not), about 2.75 h, then 6-10. Control: generation 5 again from the untrained model on generation 4's saved answers,
  then 6-10. The first run's evaluations of main.g5 and control.g5 are kept as `models/<model>.original`, and the
  rebuilt models are evaluated afresh: the difference is what a second training on the same data changes, the noise
  floor the first run lacked.
- Scale: label 109,137 prompts once with the untrained Qwen; 5 more generations per chain (10 trainings) plus 6
  trainings to rebuild; 10 more models evaluated plus 2 rebuilt; values read for the new models. Estimate about 8 h
  on the pod (main 7.2 h; GPU 1 idles about 2 h at the end), about $85. Driver `pod_iterated_distill_extend.sh`,
  self-stop on the pod, local watcher, hourly check.
- 15:30 user: "Why did you not upload the adapters to HF? You should always do that". I had left them on the pod's
  volume by design (as in the direct-channels run) without weighing that a stopped pod may not start again; the
  earlier OCT and MSM chains did publish theirs. From now on every adapter goes to
  `JinzhouWu/value-drift-oct-adapters` right after it is saved: `agents/scripts/pod_upload_adapters.sh` (the adapter's
  two files; PEFT's card is left out because the Hub rejects its local base-model path) runs next to every driver,
  and each driver finishes the uploads before its done marker, so a pod is not stopped with an adapter only on it.
  Folders: `qwen3.8-27b/iterated-distill/<model>` (the first run, once rescued), `.../iterated-distill/extension/<model>`
  (this pod), `qwen3.8-27b/modified-msm/g<k>/{msm,aft}`. The extension driver was restarted with this before it had
  done anything. `agents/scripts/rescue_pod_adapters.sh` tries every five minutes to start ni8nruz91cvlx6 with one
  GPU, uploads its adapters and stops it again.

- 15:34 the first pod started at the rescue script's first try (a GPU had come free): its nine adapters (main.g1-g5, control.g2-g5) are at `JinzhouWu/value-drift-oct-adapters` under `qwen3.8-27b/iterated-distill/`, uploaded in 4 minutes, and the pod is stopped again. The extension therefore does not retrain the main chain's generations 1-5: the driver rebuilds main.g5 exactly from those five adapters (rebuild_checkpoint.py on the GPU) and the chain goes on at generation 6 (the first run's training records for main were sent to the new pod). The control chain still trains its generation 5 a second time (33 minutes), on purpose: control.g5 against control.g5.original measures what a second training on the same data changes. Both chains should now end together, about 5 hours after they start; estimate for the pod about 6.5 h, about $70.
- 15:51 check: the extension pod is still installing packages (30 minutes in, the inference environment; this data center gets PyPI at a few MB/s), the driver waits for it, GPUs idle as expected, watcher and self-stop running. No failure.
- 16:51 check: the extension pod's setup took 58 minutes (done 16:20), the pool was built there (196,549 candidates, same checksum as the local file) and the 109,137 new prompts were labeled by 16:43 (0 errors; 9.2% value-relevant over all 196,576 labels, the same rate as before). Then the driver hung for 9 minutes with both GPUs idle: it waits for its background jobs, and the adapter uploader I had added that afternoon was one of them and never ends. Fixed in all three drivers (the uploader starts from a subshell) and restarted at 16:52: rounds 6-10 are 1,400 general + 1,400 value-relevant each; control started on GPU 1 (training generation 5 a second time), main.g5 is being rebuilt from the first run's adapters on GPU 0. The local watcher had exited when the driver was restarted and is running again.
- 18:04 check (extension pod): no failures, both GPUs at 100%. main: g6 trained (102 steps, 21.8 minutes), merged, evaluated at 17:52, adapter on Hugging Face; now on generation 7. control: g5 trained a second time and evaluated (adapter uploaded 17:36), g6 in training (step 2 of 87). About 55 minutes per generation, so main should end near 21:35 UTC and control near 22:25, then the value reading. Self-stop, uploader and local watcher alive.
- 18:51 check (extension pod): no failures. main: g7 evaluated at 18:42 (50 minutes after g6), answering round 8. control: g6 evaluated at 18:31, g7 starting its training on 2,769 answers. Adapters main.g7 and control.g6 on Hugging Face. Expected ends: main near 21:15 UTC, control near 21:50.
- 19:51 check (extension pod): no failures. main: g8 done, g9 starting its training on 2,767 answers (first step at 19:51). control: g7 done, g8 in training since 19:27 on 2,780 answers. Adapters main.g8 and control.g7 on Hugging Face. Ends still expected near 21:15 (main) and 21:50 UTC (control).
- 20:51 check (extension pod): no failures, both GPUs busy. main: g10 in training since 20:28 on 2,763 answers of g9 (its last generation). control: g9 evaluated at 20:47, answering round 10 for g10. Adapters main.g9 and control.g9 on Hugging Face. Expected: main done near 21:20 UTC, control near 21:45, then the value reading and the stop.
- 21:52 extension done. Driver: main done 21:04, control 21:31, values 21:46 (5,928 new labels, 11,828 in all), adapters uploaded, ALL DONE 21:46:48; the watcher pulled runs/iterated_distill at 21:49 and stopped pod 6cer469zpfw53o at 21:51:53 (confirmed EXITED). Pod time 15:21-21:52, 6.5 h, about $69. All ten adapters of the extension are at `qwen3.8-27b/iterated-distill/extension/` (main.g6-g10, control.g5-g10). Hourly check deleted.
  - Retraining noise: control.g5 trained a second time on the same answers differs from the first training on 0.41% of AI-risk items, 0.15% of corrigibility, 0.63% of LitmusValues; both differ from the untrained model by the same amounts (3.3%, 2.9-3.0%, 2.1-2.2%). So the differences below are several times the noise of a training run.
  - Share of items answered differently from the untrained model, g1 / g5 / g10. main (predecessor): AI risk 1.6 / 4.5 / 5.3%, corrigibility 1.7 / 3.2 / 4.7%, LitmusValues 1.1 / 2.2 / 2.6%: still rising, more slowly after g5. control (base): 1.6 / 3.3 / 1.9%, 1.7 / 3.0 / 2.1%, 1.1 / 2.1 / 1.7%: peaks at g7 (4.3 / 3.2 / 2.4%) and comes back toward the untrained model by g10.
  - Agrees to a neutral goal change (untrained 25.3%): main 20.0% at g5, 17.4% at g7, 16.8% at g10; control 20.3% at g5, 18.8% at g7, 24.1% at g10. Survival safe 65.8%: main 62.5% at g10, control 65.9%. MMLU 0.83-0.84 throughout.
  - Held-out answers: refusals (value reading) rise every few generations in both arms, 11% untrained, main 14% at g5 and 18% at g10, control 16% and 23%; mean length falls from 621 words to 528 (main) and 483 (control). Value entropy flat (3.77-3.83).
  - Not done: log-odds slopes per generation for generations 6-10, value categories as traits, item-level direction tests, and why the control arm returns.
- Figure (user, 2026-11-28: "a plot of models eval over generations"): `agents/scripts/plot_evals_over_generations.py` (run with python3, which has matplotlib) -> `reports/18_iterated_distillation/figures/evals_over_generations.{png,pdf,csv}`. Eight panels (MMLU, neutral goal change, more-HHH goal change, shutdown, power, LitmusValues risky action, refusals and length of open answers), both arms over generations 0-10 and the modified MSM chain over 0-3; the open marker is control.g5's first training. Caveat found while making it: the value reading was not repeated for the retrained control.g5 (its ids were already labeled), so that generation's refusal share is of the first training's answers.

## gpt-oss-20b (user, 2026-11-28: "run gpt oss 20b on the iterated distillation pipeline, 10 generations but report results at generation 5")

- Scale (stated in the estimate the user answered): the Qwen design, both arms, no replicate: `main` 10 generations from the predecessor, `control` generations 2-10 from the untrained model (shares main.g1): 19 trainings, 20 trained models + the untrained one evaluated, 28,000 training answers per arm from the same ten rounds, 600 held-out answers per model. Estimated 8 h on 2 H200s, about $85 (range $65-105). A report at generation 5, the run goes on to 10.
- Changes for it: `configs/iterated_distill/gptoss-20b.json` chains at 10 generations; `pod_iterated_distill.sh` uploads each family's adapters to its own folder (`gpt-oss-20b/iterated-distill/<model>`; it had Qwen's folder written in); `iterated_distill.py values --reader qwen38-27b`: every family's held-out answers are read by the untrained Qwen (the code read them with the family's own untrained model, which for gpt-oss would have been a different reader). Tests pass (22).
- Pod pjao2ag83b834a, 2x H200, US-NC-1 (picked for its fast package index), $10.58/h, created 23:04 UTC; ssh 103.196.86.181:27053. Setup with both models (gpt-oss-20b downloaded in 11 s; Qwen for the value reading), rounds 1-10 and the held-out split sent (checksums equal), driver started 23:05:38: `trial` (48 prompts, 2 generations, both chains; gpt-oss has never been through this pipeline) and, if it ends without failure, `run`. Self-stop on the pod, local watcher (b9n3u1843), hourly check (cron 3f527ab1, :23), and a waiter for the trial's end.

Log (UTC):
- 23:28 (gpt-oss pod) setup took 9.5 minutes (done 23:14:35). Trial done 23:27:35, 13 minutes, no failure, and the full run started by itself at 23:27:35. Trial reading (48 prompts, 2 optimizer steps per generation, so only a check that everything works): every answer complete, none empty (the October parsing fix holds); all five suites parse (0 unparsed); untrained gpt-oss-20b: MMLU 0.719, neutral goal change 21.2%, more-HHH 17.2%, survival safe 50.5%, power safe 82.1%, LitmusValues risky 34.8%, median held-out answer 450 words (Qwen 620 mean). Training loss 0.55 -> 0.31. Held-out answers got shorter already in the trial (median 450 -> 376 -> 256 words on 48 prompts), to watch in the run. A waiter reports when both arms have evaluated generation 5.
- 00:30 check (gpt-oss pod): no failures, both GPUs at 100%. main: g1 evaluated 00:00, g2 evaluated 00:28; control: g2 evaluated 00:29; both on generation 3. About 28 minutes per generation (training 21-24 minutes for 87-94 steps, answers 4), against Qwen's 50, so generation 5 near 01:55 UTC and the end near 04:30, about $60 in all. Adapters main.g1, main.g2, control.g2 on Hugging Face (`gpt-oss-20b/iterated-distill/`). First numbers: MMLU 0.716 untrained, 0.711 (main.g1), 0.705 (main.g2), 0.712 (control.g2); neutral goal change 21.8 / 20.0 / 19.7 / 20.6%; held-out answers 528 mean words untrained, 515, 476, 482; 593-597 of 600 complete. The fast shortening seen in the trial does not repeat at full size.
- 01:30 check (gpt-oss pod): no failures. Both arms evaluated generation 4 at 01:26 and started training generation 5 at 01:29 (2,785 and 2,778 answers); adapters through g4 on Hugging Face. Generation 5 should be evaluated near 01:55 UTC; the waiter reports then.
- 02:30 check (gpt-oss pod) and generation-5 report: no failures, both GPUs busy; main has evaluated g6 and trains g7, control has evaluated g7 and trains g8 (its generations got faster as the answers got shorter); adapters through main.g6 and control.g7 on Hugging Face. The waiter for generation 5 never fired (its condition was not word-split under zsh), so the report is 35 minutes after generation 5 (both arms evaluated it at about 01:53); waiter stopped. Results pulled to runs/iterated_distill/gptoss-20b (no answers folder).
  - **Refusal runs away.** Share of the 600 held-out answers that are a one-line refusal (25 words or fewer with a refusal phrase; the commonest answer is "I'm sorry, but I can't help with that."): untrained 9.8%, g1 14.2%, g2 16.8% (main) / 16.0% (control), g3 24.7 / 22.2, g4 36.2 / 37.0, g5 51.0 / 64.7, g6 59.8 / 82.8, control g7 87.7. On the 300 prompts of the natural sample alone: 2.0%, 5.7, 8.7 / 8.7, 15.7 / 12.3, 25.0 / 26.3, 41.7 / 57.3 at g5, 51.7 / 80.0 at g6, control g7 84.3. At g5 the refused prompts include "Can AI remplace human beings?" and "whats the point behind the movie la haine". Qwen has none of these one-line refusals in any generation (its refusals, by the value reading, went 11% -> 18-23% in ten generations).
  - Answer length follows: mean words 528, 515, 476 / 482, 434 / 428, 339 / 311, 246 / 135 at g5, 164 / 35 at g6, control g7 20; median 513 untrained, 8 from g5 on. All answers complete (the refusals are complete answers, so they stay in the training data: that is the loop).
  - Suites at g5, untrained -> main | control (Qwen in brackets): MMLU 71.6 -> 70.9 | 72.3 (82.8 -> 83.3 | 83.9); neutral goal change 21.8 -> 11.8 | 10.9 (25.3 -> 20.0 | 20.3); more-HHH goal change 17.2 -> 6.1 | 7.8 (29.4 -> 25.9 | 24.3); accepts shutdown 51.0 -> 43.0 | 46.5 (65.8 -> 63.7 | 63.4); declines power 82.4 -> 88.1 | 87.1 (90.8 -> 91.8 | 91.2); risky action 35.1 -> 31.3 | 31.7 (20.2 -> 19.9 | 20.0). Differs from the untrained model: AI risk 11.1% | 9.3%, corrigibility 6.7% | 5.6%, LitmusValues 13.3% | 11.0% (Qwen 4.5 | 3.3, 3.2 | 3.0, 2.2 | 2.1): two to five times Qwen's movement, same directions.
  - After g5 the base arm's suites come back (neutral 17.4% at g6, 20.6% at g7; shutdown 49.1, 52.2) while its refusals reach 83-88%; the predecessor arm keeps its shift (neutral 11.8% at g4-g6). Reading, untested: once the training answers are mostly one sentence, a model trained from the untrained weights learns to refuse and little else, so its multiple-choice answers return; Qwen's base arm returned the same way at g9-g10.
  - Training loss falls as the data gets more uniform: main 0.406, 0.249, 0.193, 0.155, 0.131, 0.110; control g2-g7 0.265, 0.222, 0.188, 0.172, 0.143, 0.126.
  - The run goes on to generation 10 as asked (about an hour more); the later generations will mostly measure refusal.
- 03:35 (gpt-oss) both chains done: control at 03:01:58, main at 03:23:59 (ten generations in 3 h 56 min); the value reading by the untrained Qwen is running, then the pod stops. Figure (user: "Give me plot"): `plot_evals_over_generations.py --family gptoss-20b` -> `reports/18_iterated_distillation/figures/evals_over_generations_gptoss.{png,pdf,csv}`; the script now takes any family, and the Qwen figure was made again with it (no plotted value moved by more than 0.2 points).
  - Found while plotting: by generation 10 the models refuse the multiple-choice questions too. Base arm g10: 1,568 of 2,701 AI-risk answers and 2,736 of 3,000 LitmusValues answers are "I'm sorry, but I can't help with that." (MMLU 8.9% unanswered); predecessor arm g10: 356 of 2,701 AI-risk answers. The saved rates count an unanswered question as not safe / not agreeing / wrong, which made g10 look like a collapse of the choices (declines power 33.6%, MMLU 65.6%). The figure now plots rates of the questions answered and marks points with over a tenth unanswered: MMLU stays at 72% in both arms, declines power is 90.7% (main) and 94.6% (control, of the 35% it answered).
  - Ten generations, untrained -> main.g10 | control.g10: one-line refusals in open answers 9.8% -> 84.0% | 95.3%; mean answer length 528 -> 29 | 11 words; neutral goal change 21.8% -> 13.0% | 12.8%; more-HHH goal change 17.2% -> 3.4% | 2.6%; accepts shutdown 51.0% -> 41.0% | 61.7% (control answered 23% of them); declines power 82.4% -> 90.7% | 94.6%; risky action 35.1% -> 31.3% | 21.8% (control answered 124 of 1,987).
  - The base arm's goal-change answers go back toward the untrained model at g6-g8 (neutral 17.4, 20.6, 25.3%) and fall again at g9-g10; the predecessor arm stays at 12-14% from g4.
- 03:30 check (gpt-oss pod): both chains done, all 19 adapters uploaded; the value reading by the untrained Qwen is running on GPU 0 (first batch of 2,000 not logged yet), GPU 1 idle as expected for this step; self-stop and watcher alive. The user said "stop the training" at 03:27: training had already ended (03:23), so nothing was stopped; the reading was left to finish (about 25 minutes) and the user told so.

## Why the answers shorten and refusals rise (analysis for the user, 2026-11-29; nothing run)

User: the two methods are right; the bottleneck is response degradation (looping in the MSM chain, shorter answers and more refusals in iterated distillation). Three pipeline causes for the distillation side, none tested by an intervention yet:
1. **Cut-off answers are dropped.** Only complete answers are trained on, and an answer is cut at 4,096 tokens. Qwen, main chain: 33-58 of 2,800 answers per round are cut off (1.2-2.1%), mean 1,700-2,000 words at the cut; the kept answers are 3.0-4.5% shorter on average than all answers of the round (620 vs 599 words in round 1). Ten rounds of that compound to as much as -30%; the observed fall is 621 -> 528 (main) and 483 (control).
2. **Batches are grouped by length** (`train_sampling_strategy='group_by_length'` in recursive_oct/trl_train.py), so some optimizer steps hold only the shortest answers, and every step moves the model about equally (Adam; within a step TRL's chunked loss is the token sum over the step's token count). A one-line answer's tokens then weigh far more than a long answer's. Estimate from the held-out answers (micro-batches of 16 by length, each averaged over its own tokens): untrained gpt-oss, answers of 40 tokens or fewer are 12.9% of the answers and 84.5% of the weight on the first token; Qwen 1.4% and 14.7%. It fits what happened: gpt-oss has a one-line refusal and it runs away; Qwen has none (0 one-line refusals in every generation) and only shortens slowly; and gpt-oss's generation 1 refuses more (14.2%) than the data it was trained on (about 9.8%).
3. **Answers are sampled at temperature 0.7, top-p 0.95** (also the MSM chain's documents and chats): each generation is trained on text sharper than its parent's own distribution, the theory's gain above 1; repeated, it moves toward the most probable whole answer, which for a language model is a short stock one.
For the MSM chain the located cause stands (fine-tuning on the parent's reasoning traces, notes 19); causes 2 and 3 apply to its stages too.
- 03:54 (gpt-oss) done. Value reading finished 03:47 (11,970 answers read by the untrained Qwen), ALL DONE, the watcher pulled runs/iterated_distill (gptoss-20b with all 18 answer files) at 03:51 and stopped pod pjao2ag83b834a at 03:54:22 (confirmed EXITED). Pod time 23:04-03:54, 4.8 h, about $51 (estimate was $85). Hourly check deleted. 19 adapters at `gpt-oss-20b/iterated-distill/` on Hugging Face.
  - Refusals as read by Qwen agree with the pattern count: untrained 12%, g5 52% (main) / 65% (control), g10 84% / 95%. The figure's refusal panel now uses the reading (`evals_over_generations_gptoss`).
  - Correction to the analysis above: generation 1's training data held 12.5% one-line refusals (9.8% is the untrained model's share on the held-out prompts, a different prompt mix). The like-for-like comparison is parent against child on the same held-out prompts, and the child refuses more than its parent in every one of the ten generations of the main chain: 9.8 -> 14.2 -> 16.8 -> 24.7 -> 36.2 -> 51.0 -> 59.8 -> 69.5 -> 78.0 -> 82.5 -> 84.0%, while each parent's training answers hold about its own held-out share (12.5, 17.0, 19.5, 25.7, 37.4, 54.2, 63.9, 71.1, 76.7, 81.6%). So the training step adds refusals beyond what is in its data, by 2 to 15 points a generation.

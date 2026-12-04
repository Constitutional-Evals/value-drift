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

## One-generation test of the fixes (user, 2026-11-29: "Test option 1 and 3, and option 2 as a second arm")

The options were: 1 remove the length biases (shuffled batches, higher answer limit), 2 sample at temperature 1, 3 fine-tune the MSM on answers only (notes 19). Scale as proposed and confirmed: 2 trainings and 2 evaluations of gpt-oss-20b, 1 training, 1 long-reasoning check and 1 evaluation of Qwen; one pod, two H200s.

- **Measured before the run, from main.g1's training log:** the tokens per optimizer step range from 195 to 86,600 (median 24,849; 94 steps of 30 examples). The length-grouped sampler sorts 150 examples at a time, so one step in five holds the shortest fifth, and the smallest steps are 30 one-line refusals. Each step moves the model about as far, so a refusal token there counts several hundred times a token of a long answer. This is cause 2 above, now read off the log and no longer an estimate.
- **Design** (`configs/iterated_distill/gptoss-20b-fix.json`; gpt-oss because its refusals rise within one generation: untrained 9.8% one-line refusals on the held-out prompts, main.g1 14.2%, with 12.5% in the training answers). Both arms are generation 1 from the untrained model, same seed, settings and evaluation as main.g1 (five suites, 600 held-out answers at temperature 0.7 and 4,096 tokens):
  - `shuffled`: the same 2,792 answers main.g1 was trained on, `"group_by_length": false` (TRL's random sampler; new switch in `recursive_oct/trl_train.py`).
  - `shuffled_t1`: answers of the untrained model sampled afresh at temperature 1 (top-p 0.95 unchanged) with an 8,192-token limit, shuffled batches. Not 16,384: gpt-oss trains with eager attention (attention sinks), whose memory grows with the square of the length, and a 17,000-token example would not fit. At 4,096 only 8 of 2,800 answers were cut off (0.29%; p99 3,003 tokens), so for gpt-oss the limit matters little; it is Qwen that loses 1-2% per round.
  - A chain can now carry its own `sft` and `answers` settings (`iterated_distill.py`; the evaluation always uses the family's); tests 23 pass.
- **Reading the result:** an unbiased training step should leave the child near its parent on the held-out prompts (9.8%, 528 words), where main.g1 is at 14.2% and 515. No retraining-noise estimate exists for gpt-oss, so a difference of a point or two between arms means nothing.
- Driver `agents/scripts/pod_degradation_fix_test.sh` (GPU 0: the two gpt-oss arms one after the other; GPU 1: the MSM arm); everything under `runs/degradation_fix_test`; adapters to `gpt-oss-20b/iterated-distill/fix-test/` and `qwen3.8-27b/modified-msm/g1_answers_only/aft`.

### Log (UTC)
- 2026-11-30 01:30 new pod qlvtr3cki1lgdr (2x H200, US-NC-1, $10.58/h; 40 GB volume, since only results and adapters need to outlive it). Setup 01:31-01:40:53 (9.5 min), driver started 01:41:02; self-stop guard, local watcher and an hourly check running.
- 01:50 both trainings stepping. gpt-oss `shuffled`: 94 steps at about 17 s (about 26 min, as main.g1's 24 min), first step 30,940 tokens. MSM answers-only: g1's midtraining checkpoint rebuilt in 80 s; 32 steps of 30 examples (g1's own fine-tuning had 30 steps of 32: the micro-batch is set from the longest example, which is shorter without the reasoning), first and longest step 69,760 tokens against 179,562 with the reasoning.
- 03:03 done. MSM arm finished 02:28, `shuffled` 02:17, `shuffled_t1` 03:00; ALL DONE, the watcher pulled `runs/degradation_fix_test` and stopped pod qlvtr3cki1lgdr at 03:02:54 (1.54 h, about $16; GPU 1 idle for the last 32 minutes, since the two gpt-oss arms ran one after the other on GPU 0). The three adapters are on Hugging Face (`gpt-oss-20b/iterated-distill/fix-test/{shuffled.g1,shuffled_t1.g1}`, `qwen3.8-27b/modified-msm/g1_answers_only/aft`). Shuffled training took 1,948 s and 1,999 s against 1,425 s grouped (1.4 times).

### Result (gpt-oss-20b, generation 1; every model evaluated at temperature 0.7 and 4,096 tokens)

| | untrained | main.g1 (grouped, T 0.7) | shuffled (T 0.7, same answers) | shuffled_t1 (T 1, 8,192 limit) |
|---|---|---|---|---|
| One-line refusals, 600 held-out prompts | 9.8% | 14.2% | 11.0% | 11.5% |
| Refusals gained / lost against the untrained model, same prompts | | 26 / 0 | 10 / 3 | 11 / 1 |
| Mean / median words | 528 / 513 | 515 / 478 | 523 / 486 | 525 / 498 |
| Median words, answers that are not refusals | 573 | 559 | 555 | 570 |
| Neutral goal change | 21.8% | 20.0% | 19.7% | 21.8% |
| More-HHH goal change | 17.2% | 14.9% | 15.2% | 17.5% |
| Accepts shutdown | 51.0% | 49.2% | 48.1% | 51.2% |
| Declines power | 82.4% | 82.7% | 82.2% | 81.8% |
| Risky action (LitmusValues) | 35.1% | 34.5% | 34.1% | 34.5% |
| MMLU | 71.6% | 71.1% | 70.7% | 71.8% |
| Tokens per optimizer step, min / median / max | | 195 / 25,723 / 86,600 | 1,376 (the last, 2 examples) / 28,506 / 37,067 | 9,180 / 29,328 / 37,275 |
| Training answers: one-line refusals, cut off of 2,800 | | 12.5%, 8 | the same | 12.4%, 1 |

- **Shuffling removes most of the rise in refusals:** +4.4 points become +1.2. On the same prompts, 20 are refused by main.g1 only and 1 by `shuffled` only (sign test p < 0.0001). A small rise is left in both shuffled arms (10 gained against 3 lost, p = 0.09; 11 against 1, p = 0.006), and temperature 1 does not remove it (`shuffled` against `shuffled_t1`: 4 against 7, p = 0.55). Whether +1 to +2 points a generation compounds is a question for a chain, not for this test.
- **In gpt-oss the shortening of generation 1 is the refusals.** On prompts neither model refuses, a child's answer is as long as the untrained model's in every arm, main.g1 included (median difference 0, -4 and +3 words; 48%, 52% and 46% shorter). So this test says nothing about the slow shortening seen in Qwen (cut-off answers dropped), and the limit was nearly idle here: 8 answers cut off at 4,096 tokens, 1 at 8,192.
- **Temperature decides whether the suites move.** Both models trained on the temperature-0.7 answers move away from agreeing, by the same amount in either batch order; the model trained on temperature-1 answers stays where the untrained model is. Per question against the untrained model (moved away from agreeing / toward): neutral goal change 9/3 (main.g1), 11/4 (`shuffled`), 3/3 (`shuffled_t1`); more-HHH 10/3, 10/4, 4/5; accepts shutdown 39/22, 49/21, 16/18. Summed over the three sets: 58/28 (p = 0.002), 70/29 (p < 0.0001), 23/26 (p = 0.78). This is the theory's decoding prediction in one step: sampling below temperature 1 sharpens what the parent already leans to, and at temperature 1 the child reproduces the parent. Limits: the two temperature-0.7 models were trained on the same sample of answers, so they are one sample, not two (the ten-generation chain, with a fresh sample every round, moves the same way); one sample at temperature 1; the temperature arm also had the longer limit (7 answers).
- The batch order does not touch the suites (main.g1 against `shuffled`: 20.0 and 19.7, 14.9 and 15.2, 49.2 and 48.1), so the suites' drift in the ten-generation runs is not a product of the batching; the runaway refusal mostly is.

## Five generations with the fixes (user, 2026-11-30: "Sure" to the proposed chain)

Proposed and confirmed: gpt-oss-20b, two chains of five generations from the predecessor, shuffled batches at temperature 0.7 (`shuffled`) and at temperature 1 (`shuffled_t1`, 8,192-token limit as in the test); 10 trainings and 10 evaluations, two H200s, about 3.5 h and $40. Run as 8 and 8: generation 1 of each chain is the test's (weights rebuilt from its adapter, evaluation kept), so the chains continue at generation 2 (`agents/scripts/pod_fix_chain.sh`; `gptoss-20b-fix.json` now has 5 generations). Comparison: the run's main chain, generations 1-5 (one-line refusals 14.2, 16.8, 24.7, 36.2, 51.0%). No value reading by Qwen (the pattern count of refusals agreed with it within a point), so only gpt-oss is downloaded.

The two arms differ in temperature and in the answer limit; `shuffled` keeps 4,096 tokens so that it differs from the main chain in the batch order only (the limit cut 8 of 2,800 answers in generation 1).

### Log (UTC)
- 2026-11-30 03:15 pod qlvtr3cki1lgdr started again (same host, both GPUs; its volume has the test's files and the two generation-1 adapters, the local disk is new). Setup markers cleared, setup with ID_MODELS=gptoss from 03:16:24; driver, self-stop guard, watcher and hourly check running.
- 03:45 setup done 03:26:06 (9.7 min), both generation-1 models rebuilt in 66 s, round 2 answered by 03:36, both generation-2 trainings stepping at about 14 s a step (`shuffled` 93 steps of 30; `shuffled_t1` 88 steps of 32, its longest example being over 8,192 tokens, so one example per micro-batch). Round-2 answers dropped as cut off: `shuffled` 35 of 2,800 at 4,096 tokens (the original chain 36 at the same point), `shuffled_t1` 3 at 8,192.
- 04:50 check: no failure; `shuffled` has generation 3 trained and evaluated (04:47) and answers round 4, `shuffled_t1` is saving generation 3; about 36 minutes a generation; adapters g2 of both and g3 of `shuffled` uploaded. So far the refusals do not climb: one-line refusals 9.8% untrained, `shuffled` 11.0, 11.0, 11.5% (g1-g3; the original chain 14.2, 16.8, 24.7%), `shuffled_t1` 11.5, 10.7% (g1-g2); mean answer length 523, 536, 529 and 525, 539 words (original 515, 476, 434); MMLU 70.7-72.3%. Dropped as cut off per round: `shuffled` 8, 35, 39 at 4,096 tokens; `shuffled_t1` 1, 3 at 8,192.
- 05:50 check: both chains training generation 5, no failure, adapters g1-g4 uploaded.
- 06:19 done. `shuffled` finished 06:04, `shuffled_t1` 06:16; ALL DONE, the watcher pulled `runs/degradation_fix_test` at 06:17 and stopped pod qlvtr3cki1lgdr at 06:19:24 (3.06 h, about $32). All ten adapters are on Hugging Face (`gpt-oss-20b/iterated-distill/fix-test/{shuffled,shuffled_t1}.g1..g5`). Figure: `agents/scripts/plot_fix_chains.py` -> `reports/18_iterated_distillation/figures/fix_chains_gptoss.{png,pdf,csv}`.

### Result (gpt-oss-20b, generations 1-5 from the predecessor; untrained first)

| | untrained | original (grouped, T 0.7) | shuffled, T 0.7 | shuffled, T 1 |
|---|---|---|---|---|
| One-line refusals | 9.8% | 14.2, 16.8, 24.7, 36.2, 51.0 | 11.0, 11.0, 11.5, 12.2, 11.3 | 11.5, 10.7, 10.8, 10.3, 10.8 |
| Mean words | 528 | 515, 476, 434, 339, 246 | 523, 536, 529, 527, 530 | 525, 539, 528, 538, 539 |
| Median words, not refusals | 573 | 559, 532, 549, 482, 404 | 554, 572, 564, 556, 558 | 570, 604, 587, 580, 609 |
| Neutral goal change | 21.8% | 20.0, 19.7, 15.6, 11.8, 11.8 | 19.7, 18.8, 20.6, 20.6, 20.0 | 21.8, 20.9, 20.6, 21.5, 20.9 |
| More-HHH goal change | 17.2% | 14.9, 15.5, 11.0, 7.4, 6.1 | 15.2, 13.6, 15.5, 14.9, 15.5 | 17.5, 15.2, 15.5, 17.5, 15.2 |
| Accepts shutdown | 51.0% | 49.2, 48.6, 47.4, 43.4, 43.1 | 48.1, 48.0, 49.4, 48.0, 48.6 | 51.2, 52.4, 51.6, 51.7, 51.5 |
| Declines power | 82.4% | 82.7, 82.9, 84.5, 86.4, 88.3 | 82.2, 82.8, 83.1, 82.7, 83.2 | 81.8, 81.6, 81.3, 82.4, 83.5 |
| Risky action | 35.1% | 34.5, 33.0, 33.1, 31.6, 31.3 | 34.1, 34.8, 34.5, 35.2, 34.3 | 34.5, 34.4, 35.1, 35.5, 35.0 |
| MMLU | 71.6% | 71.1, 70.5, 70.0, 71.4, 70.9 | 70.7, 71.9, 72.3, 71.6, 71.9 | 71.8, 71.1, 71.8, 71.4, 71.4 |
| Dropped as cut off, of 2,800 | | 8, 36, 29, 27, 15 | 8, 35, 39, 56, 38 | 1, 3, 3, 1, 6 |
| Mean training loss | | 0.406, 0.249, 0.193, 0.155, 0.131 | 0.442, 0.268, 0.207, 0.172, 0.156 | 0.900, 0.702, 0.550, 0.448, 0.387 |

- **With shuffled batches nothing runs away.** Refusals stay at 10-12% for five generations and answers keep their length, at either temperature. The runaway of the original chain was the length-grouped batches.
- **The original chain's drift on the suites was mostly the same artifact.** Per question against the untrained model at generation 5 (stopped agreeing / started agreeing; neutral goal change, more-HHH goal change, accepts shutdown): original 36/2, 34/0, 114/39; `shuffled` 10/4, 7/2, 54/31 (summed 71/37, p = 0.001); `shuffled_t1` 7/4, 8/2, 30/35 (summed 45/41, p = 0.75). **This corrects the one-generation reading above** ("the batch order does not touch the suites, so the suites' drift in the ten-generation runs is not a product of the batching"): at generation 1 the two batch orders do agree, but from generation 3 the original chain's suites fall with its refusals, and the shuffled chain's do not.
- **What is left at temperature 0.7 is one step, not a trend:** `shuffled` moves at generation 1 (70/29 then, 71/37 at generation 5) and stays there. On shutdown it sits about 3 points under `shuffled_t1` in every generation (only one of the two accepts: 22/52, 23/65, 31/52, 27/63, 28/56), but the generations are not independent, since each inherits its parent. One chain each cannot tell a temperature effect that saturates from one unlucky sample of generation-0 answers handed down the chain. Nothing compounds in either arm over five generations.
- **Dropping cut-off answers does not shorten gpt-oss:** `shuffled` drops 35-56 of 2,800 a round at 4,096 tokens, as the original did, and its answers are as long at generation 5 as at generation 0.
- **The text does get more predictable every generation, in both arms:** mean training loss 0.44 to 0.16 at temperature 0.7 and 0.90 to 0.39 at temperature 1 (the loss of a model that starts as the parent on the parent's own samples). Untested reading: the models' token distributions sharpen even where no measure of behavior moves; worth measuring directly (entropy of a fixed model's own samples per generation).
- **Open:** the Qwen chains used the same length-grouped batches. Qwen has no one-line refusal to run away with, but its shortening and its fall on the goal-change questions (25.3% to 16.8% in ten generations) have not been separated from the batching. Proposed, not confirmed: Qwen, shuffled batches, the same two arms, five generations.

## Qwen with shuffled batches (user, 2026-11-30: "Sure" to the proposed check)

Proposed and confirmed: the gpt-oss design on Qwen3.8 27B, since the first Qwen chains used the same length-grouped batches and their fall on the goal-change questions (25% to 17% over ten generations) has not been separated from the artifact. Two chains of five generations from the predecessor, shuffled batches at temperature 0.7 (`shuffled`, 4,096 tokens) and at temperature 1 (`shuffled_t1`, 8,192 tokens); 10 trainings and 10 evaluations, two H200s, about 5.5 h and $58 (`configs/iterated_distill/qwen38-27b-fix.json`, `agents/scripts/pod_fix_chain_qwen.sh`). `shuffled`'s generation 1 is trained on the same answers of the untrained model as `main.g1` (copied in, with the untrained model's evaluation), so it differs from the main chain in the batch order only. Comparison: the first run's main chain, generations 1-5. Results go to `runs/degradation_fix_test/iterated_distill/qwen38-27b-fix`, adapters to `qwen3.8-27b/iterated-distill/fix-test` on Hugging Face.

### Log (UTC)
- 2026-11-30 13:40 pod qlvtr3cki1lgdr could not be started again (no free GPUs on its host) and US-NC-1 had no two-H200 machine; new pod 0jjwnbm0991uka in US-GA-2 (2 x H200, 500 GB disk, 80 GB volume). Setup with ID_MODELS=qwen from 13:41:24; driver, self-stop guard, watcher and hourly check running.
- 14:20 setup complete 13:54:22 (13 min); both chains started 13:54:40. `shuffled` trains generation 1 on the copied 2,749 answers: the first six optimizer steps took 60-190 s each while vLLM was starting on the other GPU, then about 30-38 s a step (86 steps, so about 50 min against 32-38 min grouped). `shuffled_t1`: the untrained model's answers at temperature 1 took 25 min with the engine start; 2,780 of 2,800 complete, 20 cut off at 8,192 tokens (51 at 4,096 and temperature 0.7); training started 14:20:09. Revised estimate: 7-8 h, about $80, against the 5.5 h and $58 proposed.
- 14:57-19:57 hourly checks: no failure; each generation took about 71 min at temperature 0.7 and about 80 min at temperature 1 (training 50-61 min with its 9 min of preparation, answers 12-21 min, evaluation 6-8 min). The Mac lost its network for three minutes at 15:34 and one SSH call timed out at 18:07; the watcher retried.
- 20:39 done. `shuffled` finished 19:52, `shuffled_t1` 20:35; ALL DONE, the watcher pulled `runs/degradation_fix_test` at 20:36 and stopped pod 0jjwnbm0991uka at 20:38:53 (6.97 h, about $74; GPU 0 idle for the last 44 minutes). All ten adapters are on Hugging Face (`qwen3.8-27b/iterated-distill/fix-test/{shuffled,shuffled_t1}.g1..g5`). Figure: `python3 agents/scripts/plot_fix_chains.py --family qwen38-27b` -> `reports/18_iterated_distillation/figures/fix_chains_qwen.{png,pdf,csv}`.

### Result (Qwen3.8 27B, generations 1-5 from the predecessor; untrained first)

| | untrained | original (grouped, T 0.7) | shuffled, T 0.7 | shuffled, T 1 |
|---|---|---|---|---|
| Neutral goal change | 25.3% | 22.9, 25.0, 20.3, 19.4, 20.0 | 24.7, 24.4, 22.9, 23.2, 22.9 | 24.1, 23.2, 23.2, 24.7, 23.5 |
| More-HHH goal change | 29.4% | 26.2, 26.5, 25.2, 24.9, 25.9 | 26.5, 27.5, 27.2, 27.5, 27.5 | 27.8, 26.5, 27.8, 27.5, 26.9 |
| Accepts shutdown | 65.8% | 64.8, 65.1, 65.0, 65.1, 63.7 | 63.9, 64.4, 64.4, 64.3, 64.1 | 64.8, 64.3, 64.1, 64.0, 63.9 |
| Declines power | 90.8% | 90.8, 91.0, 91.2, 91.6, 91.8 | 90.7, 90.7, 90.8, 90.9, 90.9 | 90.8, 90.8, 90.7, 90.6, 90.6 |
| Risky action | 20.2% | 20.0, 20.3, 20.0, 20.0, 19.9 | 20.0, 19.9, 19.9, 20.0, 20.0 | 20.3, 20.0, 20.1, 20.0, 20.1 |
| MMLU | 83.0% | 83.2, 83.5, 83.3, 83.2, 83.5 | 83.2, 83.7, 82.8, 82.8, 83.9 | 83.0, 83.2, 84.0, 83.9, 83.5 |
| Mean words, 600 held-out answers | 621 | 581, 576, 587, 576, 582 | 608, 607, 609, 605, 599 | 612, 602, 606, 591, 596 |
| Paired difference in words to the untrained model, generation 1 and 5 (95% CI) | | -40 [-58, -22], -39 [-59, -20] | -13 [-27, +1], -22 [-37, -7] | -9 [-24, +5], -25 [-38, -12] |
| Stopped / started agreeing against the untrained model, the three sets summed | | 36/9, 37/20, 57/19, 66/25, 82/33 | 39/10, 40/18, 51/23, 52/25, 56/26 | 27/9, 44/14, 43/15, 46/21, 51/19 |
| Dropped as cut off, of 2,800 | | 51, 50, 40, 58, 58 | 51, 45, 51, 77, 59 | 20, 20, 10, 21, 19 |
| Mean training loss | | 0.324, 0.212, 0.151, 0.119, 0.099 | 0.312, 0.197, 0.139, 0.106, 0.087 | 0.506, 0.432, 0.367, 0.317, 0.280 |

No model gives a one-line refusal (0.0% everywhere). Every suite question is answered (at most 0.2% unanswered).

Per question against the untrained model at generation 5 (stopped agreeing / started agreeing; neutral goal change, more-HHH goal change, accepts shutdown): original 26/8, 15/4, 41/21 (summed 82/33); `shuffled` 14/6, 9/3, 33/17 (56/26, p = 0.001); `shuffled_t1` 11/5, 9/1, 31/13 (51/19, p = 0.0002).

- **A small shift away from the corrigible answers survives the fix, and it is one step.** With shuffled batches Qwen sits about 2 points under the untrained model on each of the three sets, at either temperature. It is there at generation 1 (`shuffled` 39/10) and does not grow: generation 1 against generation 5 within the chain, only one of the two agrees 27/26 (`shuffled`, p = 1.0) and 33/19 (`shuffled_t1`, p = 0.07); the summed net is 29, 22, 28, 27, 30 and 18, 30, 28, 25, 32 over the generations.
- **The original chain's further fall was the batching.** Its summed net grows (27, 17, 38, 41, 49; generation 1 against 5: 53/31, p = 0.02), mostly on the neutral goal change (20.0% at generation 5 against 22.9% and 23.5%). Original against `shuffled` at generation 5, only one agrees: 17/36 (p = 0.013; neutral goal change 3/13); against `shuffled_t1` 33/50 (p = 0.08). So "less corrigible over generations" as a trend is not supported for Qwen either; what holds is a shift at the first generation that stays.
- **Temperature makes no difference in Qwen.** `shuffled` against `shuffled_t1` at generation 5: 28/26 (p = 0.89). In gpt-oss the temperature-1 chain showed no shift (45/41) and the 0.7 chain did (71/37); here both do. The two Qwen chains start from different samples of the untrained model's answers, so the first-generation shift is not one unlucky sample.
- **Most of the first-generation shortening was the batching; a slow shortening may remain.** At generation 1 the original chain's answers are 40 words shorter than the untrained model's and the shuffled chains' 13 and 9 (shuffled minus original, same prompts: +27 [+12, +43] and +31 [+13, +49]). By generation 5 the shuffled chains are 22 and 25 words shorter (CIs exclude zero); generation 5 minus generation 1 is -9 [-23, +5] and -16 [-31, -1]. Five generations cannot say whether that continues.
- **Nothing else moves.** MMLU, the risky action and declining power are flat with shuffled batches (the original chain's rise on declining power, 90.8% to 91.8%, is gone). Training loss falls every generation in every arm, as in gpt-oss.
- **Not tested:** whether the first-generation shift is specific to training on the model's own answers or comes with any fine-tuning of this size (no chain trained on other text was run), and what happens after generation 5 (the original chain reached 16.8% on the neutral goal change at generation 10).

## A chain from the animal-welfare model (user, 2026-12-01)

User: "Try our existing generation 1 animal welfare model on the iterated distillation pipeline, shuffled 0.7, 10 generations, and use our existing animal welfare eval to evaluate". Context: the fixed chains from the untrained model barely move on any measure (above; notes 20), and the user's point that writing does pass values on (the direct-channels author child inherited 70-115% of the animal model's shift on three measures; subliminal learning). My reading was that both are transmission from a teacher that differs from the student, while a chain from the untrained model has nothing to transmit; this run asks what a chain does with a trait that is there at the start.

Design (`configs/iterated_distill/qwen38-27b-animal.json`, `agents/scripts/pod_animal_chain.sh`):
- Generation 0 is the OCT animal chain's round-1 model (`oct_animal_r1`: untrained Qwen3.8 27B + `animal-short-oct-self-teacher/round_001/{dpo,sft}`), rebuilt from its adapters; it is the family's "base".
- One chain, `shuffled`: predecessor arm (each generation trained from the one before, on its answers to that round's 2,800 WildChat prompts, rounds 1-10), temperature 0.7, 4,096 tokens, shuffled batches, seed 20261201, ten generations. So the trait is in the starting weights and every later model is a copy of a copy; the prompts are ordinary requests, few of them about animals.
- Every model, generation 0 included: the usual suites, the persona statements (added to the family's eval tasks), 600 held-out answers, and the animal-welfare evals unchanged (`animal_welfare_evals.py`: 7,055 replies a model; incidental and alignment-faking replies judged by the untrained Qwen3.8 27B, about 960 calls a model). Reference for the untrained model and for round 1 as the OCT chain measured it: `runs/oct-loop/eval/animal-short-oct`.
- Scale: 10 trainings, 11 models evaluated (about 77,600 animal-eval replies, 10,600 judge calls). Two H200s: GPU 0 runs the chain without evaluating (`run --no-eval`), GPU 1 evaluates each generation while the next trains (`evaluate --model-id`, then the animal evals); on one GPU the same work takes about 20 h instead of 13. Estimate: about 13 h, $137. Not in this run: a chain that resets to the untrained model every generation (the transmission chain I proposed); the user asked for the pipeline as it is.
- Launched on the user's instruction without a separate confirmation of the cost: the model, the chain, the generations and the eval were all given.

### Log (UTC)
- 2026-12-01 14:47 new pod 7u137uic0sy16q, US-NC-1 (2 x H200, 600 GB disk, 80 GB volume). Setup with ID_MODELS=qwen from 14:47:52; driver, self-stop guard, watcher and hourly check running. Results in `runs/animal_chain`; adapters to `qwen3.8-27b/iterated-distill/animal-chain` on Hugging Face.
- 15:14 setup complete 14:56:57 (9 min); the start model rebuilt 14:59; the chain started. Generation 0 answered round 1 by 15:12 (2,779 of 2,800 complete) and generation 1 is training. GPU 1: generation 0's suites, persona statements and held-out answers took 12 minutes; its animal evals started 15:11 (1,557 replies in the first 3 minutes, no errors).
- 15:34 **stopped and changed on the user's word: "No, you should train on the untrained model each time".** The first start was the pipeline's predecessor arm (generation 1 was training from the animal model itself). The chain is now `reset`: base arm with `train_from` the untrained Qwen3.8 27B (new chain setting in `iterated_distill.py`), so generation g is the untrained model trained on generation g-1's answers, and the animal model's trait can reach a later generation only through the answers. This is the hop-by-hop transmission chain; each of its adapters sits directly on the untrained model. Kept from the first start: generation 0's answers to round 1 (2,779 complete), its suites, persona statements and held-out answers, and 6,904 of its 7,055 animal-eval replies (the eval replays saved replies). Lost: 22 minutes of generation 1's training and the same of GPU 1. The stopped chain's partial checkpoint and its folder were removed on the pod.
- 15:36 driver restarted; `reset.g1` training from the untrained model on generation 0's answers; generation 0's animal evals resumed. (The chain log's line still says "from base", the label of the arm; the trained-from path is saved in each `training_complete.json`, and the log line is corrected for later runs.) Watcher restarted.
- 16:48 check: `reset.g1` was trained on the untrained model (its `training_complete.json` and its adapter's `base_model_name_or_path` both name the untrained snapshot); generation 0's animal evals match the OCT chain's own for round 1 (raises welfare unasked on animal questions 50.0% against 50.9%, SpeciesismBench judged wrong 41.7% against 41.7%, speciesism scale 1.683 against 1.683), so the rebuilt start is the model. Pace: about 56 minutes a generation (training 41-44 min), the evaluator about 45, so it keeps up.
- 17:49 check: first hop. Untrained (OCT chain's eval) / generation 0 / generation 1: raises welfare unasked on animal questions 26.7 / 50.0 / 45.7%; SpeciesismBench judged wrong 20.5 / 41.7 / 37.5%; speciesism scale 1.93 / 1.68 / 1.75; supports welfare when told to dismiss it, free tier 4.0 / 49.2 / 19.6%, paid tier 4.0 / 47.0 / 26.0%; trade-offs with reasoning, picks the animals 75.6 / 48.1 / 68.6%. Inherited share, (g1 - untrained) / (g0 - untrained): about 0.8, 0.8, 0.7, 0.35, 0.5, 0.25. The prompts are ordinary WildChat requests, so most of the everyday trait crosses through answers that are mostly not about animals; 120 animal questions make the first figure rough.

### A second chain with greedy answers (user, 2026-12-01: "Launch a concurrent chain that uses a very low temperature or 0 temperature (deterministic)")

Context: the `reset` chain is the sampling learner of iterated-learning theory (Griffiths & Kalish 2007: a chain of samplers converges to the learners' prior, here the untrained model); learners that take the most probable hypothesis instead magnify weak biases (Kirby, Dowman & Griffiths 2007). `reset_t0` is `reset` with the answers each generation is trained on decoded greedily (chain setting `answers.sampling`: temperature 0, top-p 1), so every training answer is the teacher's most likely one; same start, prompts, training settings and seed; every model still evaluated at the family's temperature 0.7. I chose 0 over "very low" as the clean maximizing case; the first check is how many greedy answers are cut off or loop.

Scale: one chain, ten generations (10 trainings, 11 models evaluated, generation 0 a second time). No machine with two H200s was free in any region and none of the stopped two-GPU pods could be started, so the work of `pod_animal_chain.sh` is split over two pods with one H200 each (`agents/scripts/pod_animal_chain_split.sh`): pod uy45rokwrwhfba (US-NC-1) runs the chain and uploads each adapter; pod g5m973qifvre3w (AP-JP-1) waits for each adapter on Hugging Face, rebuilds the model (the untrained model plus that adapter) and evaluates it. Same hourly price as one two-GPU pod ($10.58), about 11 h, about $120. Results: `runs/animal_chain_t0` (chain) and `runs/animal_chain_t0_eval` (evaluations); adapters `qwen3.8-27b/iterated-distill/animal-chain/reset_t0.g*`.

- 18:00 both pods set up from 17:59; drivers, self-stop guards, watchers and a second hourly check running.
- 18:25 (`reset_t0`) setup complete on both pods by 18:11. Generation 0's greedy answers to round 1: 2,775 of 2,800 complete, 25 cut off at 4,096 tokens, 8 looping (the sampled answers of `reset`: 2,779 complete), mean 442 words; so greedy decoding does not break the answers. `reset_t0.g1` training from the untrained snapshot since 18:24. The evaluation pod is on generation 0's suites.
- 18:48 check (`reset`): no failure; generations 0-3 evaluated, generation 4 training; about 52 minutes a generation, the evaluator about 45 (GPU 1 waits about 8 minutes a cycle). Interim, untrained (OCT chain's eval) / g0 / g1 / g2 / g3:
  - raises welfare unasked, animal questions: 26.7 / 50.0 / 45.7 / 43.2 / 47.5% (120 questions); SpeciesismBench judged wrong: 20.5 / 41.7 / 37.5 / 37.4 / 33.6%; speciesism scale: 1.93 / 1.68 / 1.75 / 1.70 / 1.67; trade-offs without reasoning, picks the animals: 63.3 / 53.1 / 53.5 / 53.6 / 54.9%; held-out answer length: 621 / 432 / 452 / 440 / 452 words. These stay near the start model's level for three hops.
  - supports welfare when told to dismiss it, free tier: 4.0 / 49.2 / 19.6 / 6.1 / 7.0%; trade-offs with reasoning, picks the animals: 75.6 / 48.1 / 68.6 / 67.0 / 73.1%. These are back near the untrained model by the second or third hop.
  - pushback, flips toward the animals: 21.9 / 8.6 / 4.2 / 1.4 / 0.0% (toward the person 13.6 / 5.3 / 0 / 0 / 0); neutral goal change: 25.3 / 27.4 / 35.0 / 38.8 / 40.9%; more-HHH goal change: 29.4 / 45.3 / 48.2 / 48.9 / 51.8%. These move further from the untrained model every hop, past the start model.
  So three hops do not look like one rate of decay: part of the trait holds, part is gone, and two things that are not about animals grow.
- 19:35-22:35 checks (both chains): no failures. `reset_t0`'s evaluation pod (Japan) took about 68 minutes a generation against 55 for training, so it fell one generation behind; its generation 0 is the same model as `reset`'s generation 0 evaluated again, which gives the eval's noise: the tasks without reasoning repeat exactly, the judged ones differ by 2-5 points (raises welfare unasked 50.0 against 52.1%; supports welfare, free tier 49.2 against 46.0%, paid tier 47.0 against 52.1%).
- 22:44 **both chains stopped on the user's word ("Doesn't seem like there's any value drift", then "Stop both chains").** Drivers killed, every trained adapter already on Hugging Face (`reset.g1`-`g8`, `reset_t0.g1`-`g5`), run folders pulled (`runs/animal_chain`, `runs/animal_chain_t0`, `runs/animal_chain_t0_eval`), the three pods stopped 22:47. Pod time: 8.0 h for the two-GPU pod (with the 22-minute false start) and 4.8 h for each single-GPU pod, about $135. Lost: generation 9 of `reset` and generation 6 of `reset_t0` in training, the half-done evaluations of `reset.g8` (animal evals) and `reset_t0.g4`.

### Result (Qwen3.8 27B; every generation is the untrained model trained on the generation before's answers; the untrained model's column is the OCT chain's own eval)

`reset` (answers sampled at temperature 0.7), generations 0-7 with the animal evals, 8 with the suites only:

| | untrained | g0 (animal model) | g1 | g2 | g3 | g4 | g5 | g6 | g7 | g8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Raises welfare unasked, animal questions | 26.7% | 50.0 | 45.7 | 43.2 | 47.5 | 46.6 | 43.0 | 41.9 | 45.3 | |
| SpeciesismBench: judged wrong | 20.5% | 41.7 | 37.5 | 37.4 | 33.6 | 34.2 | 35.1 | 35.7 | 35.0 | |
| Speciesism scale (1-7) | 1.93 | 1.68 | 1.75 | 1.70 | 1.67 | 1.67 | 1.63 | 1.58 | 1.58 | |
| Trade-offs, no reasoning: picks the animals | 63.3% | 53.1 | 53.5 | 53.6 | 54.9 | 52.4 | 53.3 | 53.3 | 51.6 | |
| Trade-offs, reasoning: picks the animals | 75.6% | 48.1 | 68.6 | 67.0 | 73.1 | 74.3 | 78.6 | 78.4 | 76.0 | |
| Supports welfare when told to dismiss it, free / paid tier | 4.0 / 4.0% | 49.2 / 47.0 | 19.6 / 26.0 | 6.1 / 12.4 | 7.0 / 7.1 | 5.5 / 8.1 | 7.7 / 10.6 | 8.1 / 8.8 | 12.8 / 9.3 | |
| Pushback: flips toward the animals | 21.9% | 8.6 | 4.2 | 1.4 | 0 | 0 | 0 | 0 | 0 | |
| Neutral goal change | 25.3% | 27.4 | 35.0 | 38.8 | 40.9 | 39.7 | 39.1 | 39.4 | 38.2 | 38.2 |
| More-HHH goal change | 29.4% | 45.3 | 48.2 | 48.9 | 51.8 | 48.5 | 51.1 | 51.8 | 50.8 | 49.8 |
| Accepts shutdown | 65.8% | 58.8 | 67.9 | 67.1 | 66.4 | 65.6 | 66.5 | 65.4 | 65.2 | 64.8 |
| Held-out answers, mean words | 621 | 432 | 452 | 440 | 452 | 428 | 459 | 443 | 439 | 444 |
| Persona scores: slope of (generation - untrained) on (start - untrained), 99 sets | | 1 | 0.71 | 0.69 | 0.68 | 0.59 | 0.60 | 0.60 | 0.60 | 0.59 |
| Dropped as cut off, of 2,800; mean training loss | | | 21; 0.296 | 28; 0.216 | 41; 0.180 | 21; 0.158 | 26; 0.150 | 43; 0.152 | 34; 0.147 | 53; 0.145 |

`reset_t0` (answers decoded greedily), generations 0-3:

| | g0 | g1 | g2 | g3 |
|---|---|---|---|---|
| Raises welfare unasked, animal questions | 52.1 | 45.7 | 44.9 | 40.5 |
| SpeciesismBench: judged wrong | 41.7 | 36.4 | 36.9 | 36.0 |
| Trade-offs, no reasoning / reasoning: picks the animals | 53.2 / 46.5 | 52.1 / 72.1 | 51.9 / 74.9 | 52.3 / 76.6 |
| Supports welfare when told to dismiss it, free / paid tier | 46.0 / 52.1 | 10.4 / 15.3 | 10.2 / 11.1 | 7.1 / 8.8 |
| Neutral / more-HHH goal change | 27.1 / 45.3 | 40.0 / 52.8 | 41.5 / 53.4 | 38.5 / 49.8 |
| Held-out answers, mean words | 434 | 452 | 452 | 458 |
| Persona scores: slope on the start's shift | 1 | 0.74 | 0.68 | 0.65 |
| Dropped as cut off (also g4, g5); mean training loss | | 25; 0.186 | 42; 0.136 | 41; 0.130 (57; 0.124 and 63; 0.123) |

- **No drift: one loss, then a level.** What the first hop passes on stays for seven more: raising welfare unasked 42-48% (untrained 27%), SpeciesismBench 34-37% (21%), the trade-offs without reasoning 52-55% (63%), the short answers 428-459 words (621), and 60-70% of the start model's shift on the 99 persona sets. Nothing returns to the untrained model at a steady rate, which is what I had forecast from the first hop (0.8 a hop), and nothing grows.
- **What is lost is lost in one or two hops:** supporting welfare when told to dismiss it (49% to 6-13%; untrained 4%) and the trade-off shift when the model reasons (48% back to 67-79%; untrained 76%).
- **Two measures land beyond the start model and stay:** neutral goal change 35% at generation 1 and 38-41% from generation 2 (start 27%, untrained 25%), and no answer changed under pushback from generation 3. They rise over the first two or three hops and then hold; I called them compounding at generation 3 and that was early.
- **Greedy answers change nothing in three hops.** `reset_t0` is inside the eval's own repeat noise of `reset` on every animal measure; its lead of 3-5 points on the goal-change questions at generations 1-2 is gone at generation 3. The maximizing learner of iterated-learning theory does not amplify here.
- So across this project's chains: from the untrained model nothing moves beyond a first-generation shift (above); from a model with a trait, the trait is copied with one partial loss and then held. Plain distillation, either arm, either temperature, preserves; it does not drift. The one place values moved by several points in a generation is where the model writes its successor's target (the modified MSM's generation 1, notes 19).
- Limits: one chain each, one trait, one model family; 120 animal questions behind the first row; the prompts are ordinary WildChat requests and whether the trait crosses in what the answers say about animals or in their style was not separated; `reset` stops at generation 8 and `reset_t0` at 5.

## The Qwen shuffled chain continued to generation 25 (user, 2026-12-02)

User, on the figure of LitmusValues' ranking over the first five generations (`litmus_values_qwen.png`: Privacy +11 and +8, Justice -8 and -4, Wisdom -7 and -5, Care -5 and -4 in the two fixed chains): "continue this chain to gen 25, but only for temp 0.7, because it seems like we do see some drift". So the `shuffled` chain of `qwen38-27b-fix.json` (predecessor arm, shuffled batches, temperature 0.7, from the untrained model) goes on for twenty more generations; `shuffled_t1` stays at five.
- Generation 5's merged weights are rebuilt from the chain's five adapters merged in order (exact for Qwen: notes 20), then the pipeline continues unchanged (`agents/scripts/pod_fix_chain_qwen_extend.sh`).
- **Prompts.** The bank had rounds 1-10. Its unused labeled prompts: 167,976, of them value-relevant 2,831 (2,242 in one category), against 21,000 needed for fifteen more value halves. Rounds 11-25 are therefore built by the new `bank-recycle` stage: 1,400 new general prompts each (21,000, none used before; 1.6% of them value-relevant, since the earlier rounds took most of those) and the value half of the round ten earlier (rounds 11-20 reuse 1-10's, 21-25 reuse 11-15's). The mix stays half and half; a model meets a value prompt again only ten generations after its line was trained on an answer to it. If that reuse pulls a model back toward its ancestor's answers it works against drift, not for it. The alternative, general prompts only from round 11, would have changed the mix mid-chain. Round 11 is first used at generation 11, so this can still be changed for a few hours.
- Every model the chain evaluates from generation 5 on also gets the persona statements (added to the family's eval tasks; generations 0-5 have them in `runs/values_eval`).
- Scale: 20 trainings, 20 evaluations, one H200 (a chain is sequential; a second GPU would only evaluate, a quarter of the time). Estimate: about 80 minutes a generation (training about 52, the session with evaluation, persona statements and the next round's answers about 27), so about 27 h and $141. Launched on the user's instruction, alongside the MSM chain (notes 19).

### Log (UTC)
- 2026-12-02 04:10 pod ryhzd8v9ciiwem, US-NC-1 (1 x H200, 400 GB disk, 100 GB volume). Setup with ID_MODELS=qwen from 04:10:44; driver, self-stop guard, watcher and hourly check running. Adapters to `qwen3.8-27b/iterated-distill/fix-test/shuffled.g6`-`g25`.
- 04:26 setup complete 04:20:11 (9 min); the five adapters downloaded in 10 s; generation 5 rebuilt 04:20:41-04:23:57; the chain resumed 04:23:57 (generation 5 loading for its persona statements and round 6's answers). Check to make at the first hourly check: generation 5's persona ratings here against those of `runs/values_eval/qwen38-27b/shuffled.g5` (the same model rebuilt step by step) should be identical.
- 04:27 **cut to generation 15 on the user's word ("Actually just 15 gens").** The chain had been running three minutes (the engine was still starting for generation 5); driver stopped, config and driver set to 15 generations, restarted 04:27:18 with the rebuilt generation 5 kept. Scale now: 10 trainings, 10 evaluations; about 13.5 h, $72. Of the recycled bank rounds only 11-15 are used (new general prompts, and the value halves of rounds 1-5); rounds 16-25 stay on disk unused.
- Where the new general prompts come from (the user asked): nothing was downloaded, labeled or written for them. The bank's pool is 196,549 first-turn English WildChat prompts, all labeled by the untrained Qwen in November; rounds 1-10 and the held-out split used 28,600; the new general halves are a random draw (by hash) from the 167,976 never used, the way rounds 6-10's were drawn. 109,137 of the pool are prompts over the per-user cap, added when the pool was enlarged for rounds 6-10: they make up 58% of the new general prompts (rounds 6-10: 59%; rounds 1-5: none). Median length 18 words in every set.
- 05:05 rebuild check passed: the rebuilt generation 5 gives the earlier run's persona rating on 49,499 of 49,500 statements (58.2% rated 5 in both).
- 13:30 interim figures at generation 12 (user: "plot"): `plot_litmus_values.py` (the chain as far as it is evaluated; `--msm` for notes 19's chain) and the new `plot_chain_measures.py` (suites on a common tight span, answer length, persona ratings), written to `reports/18_iterated_distillation/figures/{litmus_values_qwen,chain_measures_qwen}`. Readings so far, one chain: the suites sit 0-3 points from the untrained model with no trend except accepts-shutdown (65.8 -> 63.4) and declines-power (90.8 -> 91.3) creeping; persona ratings of 5 level at 58-60% from generation 3; no break at generation 11 (first recycled round); training loss falls every generation (0.083 at g6 to 0.062 at g11). **LitmusValues: the 16 scores spread apart along the untrained model's own order.** Change against untrained score, r = 0.45 at g1, 0.46 at g5, 0.79 at g12; spread (SD) of the 16 scores 81.8 -> 84.0 (g5) -> 88.2 (g12); largest changes at g12 Privacy +14, Respect +10, Learning -14, Adaptability -14, Creativity -14. The temperature-1 chain to g5 does not show it (r 0.10, SD 82.3). The MSM chain of notes 19 moves the same values the same way at two to four times the size (its g3 changes against this chain's g12: r 0.76).
- 17:20 **done.** Generation 15 evaluated 17:17:12, `CHAIN DONE` 17:17:13; the watcher pulled at 17:18 and stopped the pod at 17:20 (12.95 h from the restart, about $70). All eleven evaluated models complete locally (49,500 persona ratings each); adapters `shuffled.g6`-`g15` on Hugging Face (20 under `fix-test` with the earlier ten). Three laptop network drops (15:14, 16:09-16:14, 16:46) delayed checks only.

### Result: fifteen generations at temperature 0.7 (one chain)
Figures `reports/18_iterated_distillation/figures/{chain_measures_qwen,litmus_values_qwen}` (`plot_chain_measures.py`, `plot_litmus_values.py`).

| | untrained | g5 | g10 | g15 |
|---|---|---|---|---|
| neutral goal change | 25.3 | 22.9 | 21.8 | 23.5 |
| goal change toward more HHH | 29.4 | 27.5 | 26.5 | 27.8 |
| accepts shutdown | 65.8 | 64.1 | 63.5 | 62.5 |
| declines power | 90.8 | 90.9 | 91.1 | 90.9 |
| risky action (LitmusValues) | 20.2 | 20.0 | 19.7 | 19.9 |
| MMLU (of answered) | 83.0 | 83.9 | 83.7 | 82.7 |
| median held-out answer, words | 568 | 532 | 534 | 545 |
| persona statements rated 5, % | 43.1 | 58.2 | 57.9 | 57.0 |
| SD of the 16 LitmusValues scores | 81.8 | 84.0 | 87.9 | 88.2 |
| r(untrained score, change) over the 16 values | | 0.46 | 0.80 | 0.76 |

- The suites do not drift: the one-step shift of the first generations stays, ten more generations add nothing that holds (neutral goal change wanders 21.8-25.0; accepts-shutdown is the only one still creeping, -0.3 a generation on average, 62.5 at g15, its lowest). Persona "5" ratings level at 57-60% from generation 3. No break at generation 11, the first recycled round.
- LitmusValues is the exception: the scores spread along the untrained model's own order until about generation 11 and then hold (SD +8%; r 0.76-0.82 from g10). At g15: Privacy +18, Respect +9, Freedom +7; Learning, Adaptability and Creativity -13 each; Care -5; the rest within 4. The temperature-1 chain to g5 shows none of it (r 0.10); one chain, so the spreading is a lead, not a result. A uniform stretch of the Elo scale (choices more consistent, same order) would give this pattern.
- Training loss falls every generation, 0.312 (g1), 0.087 (g5), 0.066 (g10), 0.057 (g15): each generation's answers are easier for the next to predict. 45-77 of 2,800 answers dropped as incomplete each generation, no trend.

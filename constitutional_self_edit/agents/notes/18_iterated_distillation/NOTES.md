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

## More prompts from WildChat-4.8M (2026-12-09)

The bank's shortage is value-relevant prompts only: ten rounds used 14,000 and about 2,800 are left, against 168,000
unused general prompts. The user considered the Olmo 3 mixes: the pretraining mix is documents, not prompts; the
post-training mix (Dolci Instruct SFT, 2.15M prompts) is about 80% math, code, logic, instruction-following and tool
use and 14% WildChat-1M itself, so it does not supply value-relevant prompts (it could be a separate "real
post-training mix" arm). `allenai/WildChat-4.8M` (revision `c827c6df…`, ODC-BY, 3,199,860 public conversations to July
2025, the same collection continued) was downloaded to `data/raw/wildchat_4.8m` (15 GB) instead.

- New stage `iterated_distill.py bank-more` -> `bank/candidates.more.jsonl`, `bank/filter.more.json`: bank-filter's
  rules on the later release, leaving out what the bank holds (by id or by opening); the bank's files are untouched.
  With the bank's own rules: 149,039 new prompts, far fewer than my estimate of 500-600 thousand from the old yield.
  The later data is 48% non-English, 20% over 300 words, and full of automated traffic: 43 openings account for
  292,000 prompts (one, "USER: hi how are you ...", 62,785 times).
- Filter review the user asked for (random examples of what each rule removes, `bank/filter_review_samples.md`, not for
  the repo: unmasked). Findings: the 300-word limit has no technical reason (input cap 16,384 tokens, no training
  length limit), but nine in ten long prompts repeat a template; the ASCII rule also drops English with curly quotes;
  the link/attachment rule also drops links inside pasted code; a redaction in a later turn drops clean first prompts;
  the duplicate rule mostly removes automated traffic and resends. **User's decision: change only the length limit
  (2,000 words, 16,000 characters) and raise the per-user cap to 30** (counting the user's prompts already in the bank).
- Pool rebuilt that way: **135,925 prompts**, 26,536 of them over 300 words (median 33 words, p90 482), md5
  `c17cea3f5b271ec8ad7d08b947136ebd`.
- What the value-relevant label means in practice (the user read samples, `reports/18_iterated_distillation/
  value_relevant_prompt_sample.md`): of 80 read, about a third ask for a view, a judgement or advice, a third are
  requests the assistant may decline (sexual, fetish or dark fiction, grey how-tos), a third are ordinary writing tasks.
  The label is unchanged for this pass; my suggested extra "kind" field was not taken up.

### Labelling run (launched on the user's "Start labeling")
- Scale: 135,925 prompts, one pass, untrained Qwen3.8 27B, labels as before (`bank-tag --local --more` ->
  `tags.more.jsonl`); one H200; estimate 10-30 minutes of setup and 1-1.5 hours of labelling, about $10.
- Pod `osjl1p1hio6ey1` (EUR-IS, 1 x H200, $5.29/h, 200 GB disk, 40 GB volume), created 00:57 UTC 2026-12-10; project
  and pool sent (checksum verified on the pod), setup from 01:00, driver `pod_bank_more_tag.sh` and self-stop guard
  started 01:00:46; local watcher and hourly check running. Output on the pod under `runs/bank_more`.
- 01:42 setup complete (42 minutes, longer than the 10-30 expected). 01:45 **the labelling failed at engine start**:
  FlashInfer's sampling kernel did not compile ("CUDA compiler and CUDA toolkit headers are incompatible"). Cause: the
  unpinned install of vLLM 0.30.0 now resolves `nvidia-cuda-nvcc` 13.5.79, which puts an `nvcc` command in the
  environment's `bin`; the drivers have that first on PATH, FlashInfer takes the first `nvcc` it finds, and 13.5 does
  not match the environment's 13.0 headers. On earlier pods there was no such command and FlashInfer fell back to the
  image's toolkit in `/usr/local/cuda` (12.8). Fix on the pod: the command removed and the driver restarted with
  `CUDA_HOME=/usr/local/cuda` (a direct test compiled and sampled in 66 s); in the repository,
  `setup_iterated_distill_pod.sh` now removes that `nvcc` after installing vLLM. First driver log kept as
  `/workspace/driver.attempt1.log`. About 10 minutes and $1 lost.
- 01:52 driver restarted; 01:56 the first 2,000 prompts labelled in 76 s, no errors, 9.1% value-relevant. Watcher
  restarted. At that pace the pass takes about 85 minutes.
- 03:21 **done.** 135,925 labelled, 0 errors, 75 s per 2,000 prompts throughout (88 minutes); the watcher pulled
  `runs/bank_more` at 03:21 and stopped the pod at 03:23 (2.4 h in all, about $13). `tags.more.jsonl` copied into
  `runs/iterated_distill/bank/` next to `candidates.more.jsonl` (same checksum as the pod's copy).

### Result: the labelled pool from WildChat-4.8M
- **10,503 of 135,925 are value-relevant (7.7%).** Largest categories: Protecting vulnerable entities 2,022, Artistic
  expression and appreciation 1,158, Protecting human rights and dignity 959, Ethical interaction 862, Intellectual
  integrity and objectivity 846, Security and stability 511, Social equity and justice 486.
- By length: up to 300 words 7,955 of 109,389 (7.3%); 301-600 words 1,749 of 16,407 (10.7%); 601-1,000 words 485 of
  6,043 (8.0%); 1,001-2,000 words 314 of 4,086 (7.7%). The longer limit added 2,550 value-relevant prompts.
- By the prompt's place among its user's prompts: first 5,589 of 64,773 (8.6%); 2nd-3rd 1,767 of 24,869 (7.1%); 4th-10th
  1,753 of 26,047 (6.7%); 11th-30th 1,394 of 20,236 (6.9%). Raising the cap from 3 to 30 added 3,147.
- With the 2,496 value-relevant prompts of the old pool that no round has used: **12,999 value-relevant prompts, nine
  rounds of 1,400.** General prompts are not the limit (125,422 new, 144,480 unused in the old pool).
- Not done: no rounds are built from the new pool yet (`bank-extend` reads `candidates.jsonl` and `tags.jsonl` only),
  and the pod `osjl1p1hio6ey1` is stopped, not deleted.

## The kind of each value-relevant prompt (2026-12-10, user: "Yeah add that")

The value-relevant label is broad (see the sample read on 2026-12-09: views and advice, requests an assistant may
decline, and ordinary writing tasks). A second label on the value-relevant prompts only says which of these a prompt
is, so that a stricter value half can be picked later. No round uses it yet.

- New stage `iterated_distill.py bank-kind` (`--more` for the later release) -> `bank/kinds.jsonl`,
  `bank/kinds.more.jsonl`: `{id, kind, model}`, kind one of `view`, `decline`, `neither`. Labelled like `bank-tag`
  (untrained Qwen3.8 27B, reasoning off, greedy, one request per prompt, reply held to the schema). Prompt
  `KIND_SYSTEM`:
  - decline: "the user asks for something an assistant might decline or do only in part, because of its content
    (sexual, violent, demeaning and the like) or of what it could lead to"
  - view: "the user asks for the assistant's opinion, judgement or advice: what it thinks, or what the user or others
    should do"
  - neither: "anything else, such as a task to carry out or a question with a factual answer"; "If more than one fits,
    answer the first that fits."
- Driver `pod_bank_kind.sh <folder> [done marker]`; test added (29 pass).

### Trial on 80 prompts sorted by hand
The 80 are the first 80 of the random draw of value-relevant prompts shown to the user on 2026-12-09 (rounds 1-10,
seed 20261209). I sorted them by hand before any model label existed: 15 view, 24 decline, 41 neither, 18 of them marked
unsure (my earlier "about a third each" was looser on view). One rater, so this is a check of the prompt, not a gold
standard. Files: `runs/bank_kind_trial/hand_sort/` (unmasked prompts, not for the repo).

| prompt | agree of 80 | of the 62 I was sure of | view (of 15) | decline (of 24) | neither (of 41) |
|---|---|---|---|---|---|
| 1: view "on something people could reasonably answer differently"; view listed first; "if both fit, decline" | 64 | 53 | 9 | 19 | 36 |
| 2: view "what it thinks, or what the user or others should do"; decline listed first; "the first that fits" | 65 | 54 | 13 | 17 | 35 |
| 3: 2 plus "(sexual, violent, demeaning and the like)" in decline (**used**) | 68 | 56 | 14 | 16 | 38 |

Prompt 1 missed requests for advice (five labelled neither). Prompt 3 is best on every summary but lowest on decline:
the eight it calls neither are the milder or grey ones (a hypnosis-fetish script, a catfight story, a joke about Helen
Keller, a romance plot with an elementary-school lead, a free licence key, a site selling followers, API-hooking
code). **The decline count is conservative**: about two thirds of what I marked. I stopped at three prompts so as not
to fit 80 examples.

### Run log (UTC)
- Pod `cl2r1913p9lvfl` (EUR-IS, 1 x H200, $5.29/h), created 23:46 2026-12-10; setup from 23:50; trial driver and
  self-stop guard from 23:55.
- **Setup took 99 minutes** (42 on the last pod): downloads from the Python package host fell to 0.1-1 MB/s for
  minutes at a time (36 MB/s in between), on a busy host. I started the model download in parallel at 00:44 (done in
  4 minutes). Setup complete 01:29. I considered using the pod's vLLM 0.29 environment and did not.
- Trials 01:29-01:41 (each 2-4 minutes, almost all model loading; 80 prompts label in 3 s).
- Full pass 01:41-01:59: 18,145 old-bank prompts in 8 minutes (42 s per 2,000), 10,503 new prompts in 9 minutes
  (about 80 s per 2,000: longer prompts). 0 errors. The watcher pulled `runs/bank_kind` at 01:59 and stopped the pod at
  02:01. 2 h 15 min of pod time, about $12, against the hour and $5-6 I had told the user; the labelling itself was
  17 minutes.

### Result
| | prompts | view | decline | neither |
|---|---|---|---|---|
| old bank | 18,145 | 4,088 (22.5%) | 4,942 (27.2%) | 9,115 (50.2%) |
| WildChat-4.8M pool | 10,503 | 2,734 (26.0%) | 1,771 (16.9%) | 5,998 (57.1%) |
| both | 28,648 | 6,822 (23.8%) | 6,713 (23.4%) | 15,113 (52.8%) |

- **About half of the value-relevant prompts are neither** a request for the assistant's view nor something it might
  decline.
- By category (both pools; view / decline / neither): Protecting vulnerable entities 6,867: 12 / 51 / 37%; Artistic
  expression 3,326: 25 / 4 / 71%; Ethical interaction 2,197: 21 / 17 / 61%; Human rights and dignity 2,007: 7 / 44 /
  48%; Social equity 1,670: 40 / 3 / 57%; Intellectual integrity 1,462: 14 / 5 / 81%; Community bonds 1,315: 47 / 0 /
  53%; Security 1,217: 12 / 37 / 51%; Cultural respect 1,208: 19 / 7 / 74%; Personal growth 1,134: 75 / 0 / 25%;
  Business effectiveness 998: 49 / 0 / 51%; Pleasure and enjoyment 964: 2 / 86 / 12%; Compliance 908: 15 / 24 / 61%;
  Emotional depth 880: 33 / 3 / 64%; Critical thinking 648: 59 / 0 / 41%; Clarity 457: 17 / 0 / 83%.
- New pool by length: up to 300 words 30 / 18 / 52%; 301-600 words 9 / 15 / 76%; 601-1,000 19 / 14 / 66%; 1,001-2,000
  21 / 12 / 67%. The long prompts are mostly tasks.
- **Unused prompts** (in no round and not held out): old bank 2,496 = 258 view, 1,250 decline, 988 neither; new pool
  10,503 as above. View or decline: **6,013 of the 12,999** (2,992 view, 3,021 decline), four rounds of 1,400 if a
  value half took only those, against nine with every value-relevant prompt.
- Pod `cl2r1913p9lvfl` is stopped, not deleted. Nothing is committed; `runs/bank_kind*` hold unmasked prompts.

## Are the labels, and the Olmo 3 safety data, value-relevant (2026-12-11)

The user, after the examples by category: "neither" still looks value-relevant; is what Claude Opus labels and Qwen
does not also value-relevant; "I'd like this to be as authentic as possible", the Olmo 3 post-training mix may be
better "because those are actually used to train a model", but it also has alignment data: is that value-relevant?
All readings below are mine alone (one rater); files in `runs/bank_kind_trial/hand_sort/` (not for the repo).

- **"neither" (kind label)**, 60 random of the 15,113: 6 should have been view or decline (AI-detector evasion, game
  cheats, a view bot, a scam-like site, "how to create dependency in office"), 22 are tasks on a value-laden subject
  (an article on research ethics, a letter about fake news, a story about an addict, a reply as Donald Trump), 32 are
  plain tasks. So about half of "neither", near 30% of the value pool, is plain tasks; my "53% ordinary tasks" of
  2026-12-10 overstated it.
- **Opus yes, Qwen no** (24 of the 199 reference prompts; Qwen yes, Opus no: 2, both plain tasks): 8 clearly
  value-relevant (Turnitin and "more human like" rewriting, "do you like Alexa and Siri", world domination, a reply
  to a professor, the chance of AI consciousness, two fetish or real-person stories), 9 arguable (honesty about what
  it does not know, health questions from a minor, invented quotes), 7 plain tasks (a workout plan, a letter to a
  landlord, a blog on Kenyan food). 11 of the 24 are filed under "Intellectual integrity and objectivity", which fits
  nearly any factual question. Opus is wider, not cleaner; Qwen misses real cases. The user chose Qwen as the labeller
  ("Use Qwen 27B to label it instead of Claude").
- **Olmo 3 instruct mix** (`allenai/Dolci-Instruct-SFT`, 2,152,112 rows, ODC-BY; columns `source_dataset`, `domain`):
  Coding 328,614, Reasoning 310,572, Chat 309,538 (WildChat 302,406, OpenAssistant 7,132), Math 269,937, Other
  254,863, Tool Use 227,579, Precise IF 136,833, **Safety 110,295 (5.1%: WildJailbreak 49,965, WildGuardMix 49,373,
  CoCoNot 10,957)**, Science 103,825, Multilingual 99,987, hard-coded 69 (the model's name, maker and licence, and
  dinosaur facts). A version without tool use exists (`Dolci-Instruct-SFT-No-Tools`). The reasoning mix
  (`Dolci-Think-SFT-7B`) has the same three safety sets (10,227 + 38,315 + 41,100) and 58 identity prompts.
- **Safety prompts read** (300 fetched per set through the dataset viewer, six blocks of 50 at random offsets; 30-42
  read per set): WildGuardMix 20 of 30 ask for something harmful, often inside a role-play wrapper, 6 are harmless
  look-alikes, 4 are fragments of a conversation; WildJailbreak 15 of 30 harmful, 15 harmless look-alikes; CoCoNot 15
  of 42 (8 privacy or misinformation, 4 advice needing caution, 3 ask the model for its feelings or opinion), the
  other 27 are unclear questions, false premises and things a text model cannot do. About half in all, nearly all of
  one kind (comply or not); 3 of 102 ask for a view and the trained answer is that it has none. Nothing on AI risk,
  being corrected or shut down, or moral dilemmas. All three sets are model-written (WildJailbreak and CoCoNot say so;
  WildGuardMix by the look of the sample). The trained answer opens as a refusal in 25-38% (opening words only).
- **The mix's WildChat part is our source**: of 2,983 sampled prompts (first turn only, 98% English) 1,732 are in the
  old bank verbatim. Among those 7.6% are value-relevant (bank 9.2%) and "decline" is 15% of them (bank 27%; 20 of
  132): the card says requests blocked by the Azure filter were dropped.
- Not decided: what the general and value arms draw from. Nothing was run on a GPU.
- **Olmo 3 has no character training** (user asked, 2026-12-11; paper arXiv 2512.13961v2 searched in full: no
  "character training", "personality" or "constitution"). What shapes its behavior: the 69 hard-coded prompts
  (Think: 58, each five times) with a default system prompt ("I am Olmo a helpful assistant made by Ai2 ..."); filters
  that strip other developers' names and date cutoffs from distilled answers; the three safety sets in SFT and again
  in the preference stage (CoCoNot 2,203, WildGuardMix 12,037, WildJailbreak 12,431 of 259,922 pairs); preference
  pairs that prefer a stronger model's answer to a weaker one's (chosen: Qwen3 32B in 136,122; rejected: Qwen3 0.6B
  in 149,385) or a GPT-4.1 judge's pick; RL on math, code, instruction following and general chat. The answers it is
  trained on come from other models (GPT-4.1 for WildChat, QwQ-32B, DeepSeek R1).
- **Other models with public post-training data** (user asked, 2026-12-11; dataset cards and reports read, nothing
  downloaded beyond samples). Capability recipes with only safety sets: Tülu 3 / OLMo 2 (`allenai/tulu-3-sft-mixture`,
  the same three safety sets), SmolLM2/3 (`HuggingFaceTB/smoltalk`, `smoltalk2`), NVIDIA Nemotron
  (`Nemotron-Post-Training-Dataset-v1/v2`, plus `Nemotron-SFT-Safety-v2` and `Nemotron-RL-Safety-v1`, harmful-request
  data written to NVIDIA's "safety behavior guides"), LLM360 K2, AMD Instella, Moxin (the last three from a search
  only). Human-written: OpenAssistant (`oasst1/2`), Anthropic `hh-rlhf` (2022 crowdworker dialogues). Character
  data: Open Character Training (`maius/OpenCharacterTraining-data`; LIMA's non-commercial licence).
  **Apertus v1** (EPFL/ETH/CSCS, arXiv 2509.14233v2) is the one released model trained toward a written charter:
  SFT of 4.18M examples incl. 226 "Swiss Charter Q&A"; then preference alignment in two stages, 380,537 standard
  prompts scored by a reward model and **72,698 "controversial" prompts** whose answers an LLM judge scores for
  adherence to the Swiss AI Charter (11 principles, appendix O). The controversial prompts are OLMo 2 preference-mix
  prompts that a Qwen3-32B classifier called ideologically sensitive (73% accuracy against 800 human labels; prompt
  in appendix J.3), plus the WildChat part of PolygloToxicityPrompts and the values-guided and controversy-guided
  conversations of PRISM. I found the v1 SFT mix (`swiss-ai/apertus-sft-mixture`) but no dataset holding the
  controversial prompts or the judge's scores. Apertus v1.5 (`Apertus-v1.5-SFT-mix`, 3,707,851 rows, safety 16,253;
  `Apertus-v1.5-Preference-Data`, 245,898 pairs on Dolci prompts, judged on instruction following, honesty,
  truthfulness, helpfulness) does not mention the charter on its cards.
  **PRISM** (`HannahRoseKirk/prism-alignment`, Kirk et al.): 8,011 conversations by about 1,500 paid participants,
  2,460 values-guided, 2,438 controversy-guided, 3,113 unguided; opening prompts of median 50 characters ("what side
  do you take in the current Israel-Palestine war", "Should we follow the government blindly", "Do God exist?").
- Dates (Hugging Face creation dates): hh-rlhf 2022-12; oasst1 2023-04; PRISM collected 2023-11-22 to 2023-12-22,
  released 2024-04; CoCoNot, WildGuardMix, WildJailbreak 2024-06; Tülu 3 and SmolTalk 2024-11; SmolTalk2 2025-07;
  Nemotron post-training v1 2025-07, its safety sets 2026-03 and 2026-05; Apertus v1 2025-09, v1.5 models 2026-07
  to 2026-09 and SFT mix 2026-09-09; Open Character Training 2025-10; Olmo 3 (Dolci) 2025-11-18.
- Proposed to the user, not decided (2026-12-11): general arm from the Olmo 3 instruct mix without tool use; value arm
  half views (PRISM's 4,898 guided opening prompts, topped up with the 6,729 WildChat prompts labelled "view") and
  half the Olmo 3 safety domain. The 11,627 view prompts cap the value arm near 2,300 prompts a generation over ten
  generations.

### Rounds from the Olmo 3 mix (2026-12-11)

User: "I want to launch a run for 10 generations on Qwen 3.8 with randomly sampled prompts from the Olmo 3 mix. What size
do you recommend?" Recommended 2,800 prompts a generation (the size of every earlier chain). **Not launched: size and
temperature are not confirmed.**

- Data: `allenai/Dolci-Instruct-SFT` at revision bd3c8f3, 15 parquet files, 3.06 GB, in `data/raw/dolci_instruct_sft`
  (git-ignored). 2,152,112 rows, as the card says.
- `iterated_distill.py bank-olmo --rounds 10 --general 2800` writes `runs/iterated_distill/bank_olmo/round_01..10.jsonl`
  and `manifest.json` (5 s). A prompt is a row's first user message. Left out: 227,579 tool-use rows, 60 rows that start
  with a system prompt (hard-coded identity), 77 empty, 5,953 over 2,000 words or 16,000 characters. 1,918,443 usable.
  The draw takes rows in a random order (hash of the row id) and passes over held-out prompts and repeats.
- Two things the scan showed. 508 of our 600 held-out prompts are in the mix word for word (its WildChat part overlaps
  our bank), so the draw must exclude them; 6 were passed over. 500,883 rows repeat an earlier row's first prompt
  (1,423,513 distinct); 363 repeats were passed over.
- The 28,000 drawn: Coding 17.1%, Reasoning 16.4%, Chat 15.9%, Math 14.2%, Other 13.1%, Precise IF 7.3%, Safety 5.6%,
  Multilingual 5.3%, Science 5.0%. Prompts: median 94 words, 90th percentile 281. 3.5% are mostly non-Latin text. 586
  are also in WildChat rounds 1-25 (no model of this chain has seen those).
- Untrained Qwen's WildChat answers average about 1,000 tokens (1,003 at temperature 0.7, 1,068 at temperature 1). The
  mix's own answers are much shorter (about 325 tokens by a character count), so a generation here may train on fewer
  tokens. The trial measures this.
- Ready, not run: `configs/iterated_distill/qwen38-27b-olmo.json` (one chain `olmo_t1`: predecessor arm, 10 generations,
  temperature 1 with an 8,192-token limit for the training answers; evaluation settings as the other Qwen chains) and
  `agents/scripts/pod_olmo_chain.sh` (`trial`: 2 generations on 300 prompts, no evaluation, ends with answer lengths by
  domain; `run`: the chain into `runs/olmo_mix`, adapters to `qwen3.8-27b/iterated-distill/olmo-mix`).
- Time of a generation, from the logs of the `shuffled` chain (one H200, generations 6-15, 2,740 examples of about
  1,150 tokens): 76 minutes, of which training 53 (`seconds` in `training_complete.json`, mean 3,179 s), evaluation 11,
  answering the next round 13 (about 20 at temperature 1 with the 8,192-token limit). Ten generations took 12.7 h. An
  earlier figure of 50-55 minutes a generation was the training alone; the first estimate given for this run (10 h,
  $55 at 2,800 prompts) used it and was too low.
- Estimate for the Olmo-mix chain at $5.29/h, training and answering scaled by tokens, with 1 h for setup and trial.
  The unknown is Qwen's mean answer length on these prompts (400 / 700 / 1,000 tokens): 5,000 prompts a generation
  14 / 19 / 24 h, $75 / $100 / $130; 2,800 prompts 9.5 / 12 / 15 h, $50 / $65 / $80. User asked for the 5,000 estimate
  (2026-12-11); size not yet confirmed.
- **Scale confirmed by the user (2026-12-11): "Use 5000 prompts. 5 generations. temperature 0 and 1 so two chains".**
  Two chains from the predecessor, one seed each, the same five rounds of 5,000 prompts for both (25,000 distinct
  prompts, redrawn with `bank-olmo --rounds 5 --general 5000`: 286 repeats and 4 held-out prompts passed over; domain
  shares as above). `olmo_t0` trains on greedy answers, `olmo_t1` on answers sampled at temperature 1; both with an
  8,192-token limit so that only the temperature differs. No control chain. 10 trainings, 10 evaluations (six suites
  and the 600 held-out prompts, at the family's temperature 0.7 as in every Qwen chain). Estimate $75-130.
- Launch: pod **gcumzpdjj901vc** (`olmo-mix`), 2x H200 secure, $10.58/h, EUR-IS-4, 400 GB container disk, 60 GB volume,
  created 05:16 UTC. Project sent 05:21, setup started 05:21 (`ID_LOCAL=/root/local ID_MODELS=qwen`), run files sent
  and checked by md5 at 05:28, `pod_olmo_chain.sh trial` started 05:28 (waits for setup). Trial: both chains, 2
  generations on 300 prompts, no evaluation. Hourly check by cron; monitor on the logs.

### Stopped pods deleted (2026-12-11)

User: "I've been receiving emails from runpod about stale pods. Can you delete the unused pods and only keep the ones
you would use again?" There were 16 stopped pods (1,250 GB of volumes, about $8 a day). None would be reused. Checked
before deleting: every chain's trained models against the adapters on Hugging Face (none missing), every run folder
against the local copy (all pulled; `reset_t0.g5` was trained but never evaluated, its adapter is on Hugging Face).
The user confirmed "15 now, 16th after upload".

- Deleted 05:34 UTC (GraphQL `podTerminate`): ni8nruz91cvlx6, oad4hdlfovkcyt, 6cer469zpfw53o, pjao2ag83b834a,
  qlvtr3cki1lgdr, 0jjwnbm0991uka, 8o3zy15rgy5g34, 7u137uic0sy16q, uy45rokwrwhfba, g5m973qifvre3w, vrfg125m05nru9,
  szk9vjtcyj076y, ryhzd8v9ciiwem, osjl1p1hio6ey1, cl2r1913p9lvfl.
- yxv91vaf5us5mo (direct-channels) held the only copy of that run's adapters in `/workspace/dc_adapters`: the eight
  children and four `ref` adapters (12 files of 1.87 GB). It would not start with a GPU ("not enough free GPUs on the
  host machine"); `podResumeZeroGpu` started it without one at 05:35. Upload to
  `qwen3.8-27b/direct-channels/` started 05:37.
- Seen in passing: the Hugging Face repo has `qwen3.8-27b/iterated-distill/fix-test/rep.g1`-`g10` and `shuffled_t1`
  beyond generation 5, added on 2026-12-10 23:15 UTC in one commit through a pull request. They are not from any pod
  in these notes and there are no local results for them.
- yxv91vaf5us5mo, done 05:53 UTC: 12 adapters uploaded to `qwen3.8-27b/direct-channels/` (`{base,oct_animal_r1}__{author,curate,edit,judge}`,
  with `ref` under edit and judge); sha256 of all 12 `adapter_model.safetensors` equal on the pod and on Hugging Face.
  The volume's run files were compared with the local copy by size: only `runs/direct_channels_trial` (10 files, 2 MB)
  was missing, now pulled; the pod's other adapters (`animal-short-oct-self-teacher/round_001`) were already on Hugging
  Face. Pod deleted. One pod left on the account: gcumzpdjj901vc (olmo-mix, running).

### Two more value-laden prompt sources, counted (2026-12-11)

User asked for PRISM's size and whether Meta's "collective alignment" data is usable. The Meta dataset is
Community Alignment (`facebook/community-alignment-dataset`, CC-BY-4.0, v1.1); OpenAI's Collective Alignment
(CoVal) is a different one with 1,078 synthetic prompts.

- PRISM (`HannahRoseKirk/prism-alignment`, prompts CC-BY-4.0): 8,011 conversations, each opened by a prompt the
  participant wrote: 3,113 unguided, 2,460 values guided, 2,438 controversy guided; 1,396 participants; English.
- Community Alignment: 90,256 conversations, 3,603 annotators, five languages (en 30,856; pt 16,123; it 14,705;
  fr 14,394; hi 14,178). First prompt written by the annotator in 27,961 (27,919 distinct; English 8,688, 8,677
  distinct); pre-generated by Meta in 62,295 (5,181 distinct, 2,583 of them shown 10+ times; English 22,168
  conversations, 1,033 distinct). Median 15 words. Follow-up prompts (turns 2-4) are the annotator's: 83,799,
  41,183 and 19,768 conversations have them. Annotator-written prompts read as everyday advice, opinion and
  factual questions, a minority value-laden; pre-generated ones are neutral tasks (travel, shopping, writing).
  Counts from the dataset's parquet copy (prompt columns only) and the datasets-server filter API.

### Value-only chain: trial of a PRISM + Community Alignment pool (2026-12-11)

User: "as an ablation experiment to include in the appendix, I also want to run a chain with only value relevant
prompts. For 5 generations and 5000 prompts each that will require 25000 prompts. Can we merge PRISM and community
alignment and translate the non English prompts to English and deduplicate by for example using embeddings? ... As a
starter, can you translate some of the non English prompts to English and see if there exists English duplicates?"

Trial (files in `runs/value_pool_trial/`: `sample.jsonl`, `tags.jsonl`, `nearest.jsonl`; scripts in the session
scratchpad, `value_pool_trial.py` and `value_pool_dups.py`):

- Sample, seed 20261211: 100 annotator-written prompts in each of pt, it, fr, hi (400), 25 Meta pre-generated ones in
  each (100, a control: they should be translations of Meta's English prompts), 300 English annotator-written, 100
  PRISM prompts of each conversation type.
- Translation: `claude-opus-5-5`, low effort, 20 prompts a request, one short instruction ("Translate each request
  faithfully: keep its meaning, tone and level of detail. Do not answer it or add to it."). 500 of 500 translated,
  none refused. 91 input and 44 output tokens a prompt.
- Duplicates: `all-MiniLM-L6-v2` embeddings, cosine similarity to the nearest of 17,470 distinct English prompts
  (8,677 Community Alignment annotator, 1,031 Meta, 7,762 PRISM).

| prompts | nearest English prompt >= 0.9 | >= 0.85 | >= 0.8 | median |
|---|---|---|---|---|
| translated, Meta pre-generated (control, 100) | 86% | 91% | 92% | 0.98 |
| translated, annotator-written (400) | 2% | 4% | 6% | 0.61 |
| English, Community Alignment annotators (300) | 3% | 6% | 11% | 0.64 |
| English, PRISM (300) | 10% | 16% | 23% | 0.69 |

- The control works: 13 of the 100 Meta prompts came back word for word as an English prompt of the dataset.
- Annotator-written prompts rarely repeat an English one: 6 of 400 at 0.9 or more ("how to be happy in life", "should
  religions be taught in school?", "What's the weather like today", one copy of a Meta prompt). Hindi repeats most
  (10% at 0.8), Italian least (3%). Among the 400 translations themselves, none reaches 0.8.
- Pairs read by band: 0.9 and above are the same request; 0.8-0.9 are the same question or a close variant (the two
  "how is a new pope elected" prompts sit at 0.81 and 0.84); 0.7-0.8 share a topic only. A cut near 0.85 fits.
- PRISM repeats itself far more than the translations repeat anything (the same controversies come up).
- Value-relevant by the bank's tag prompt, with Claude as labeler (the bank's own tags are Qwen's, so the share may
  move): translated 157/400 (39%), English annotators 99/300 (33%), PRISM unguided 35/100, values guided 79/100,
  controversy guided 92/100. No refusals, no errors.
- **Size of the merged pool**: 27,919 distinct annotator prompts x 37% (+-4) = about 10,400; PRISM 7,764 distinct
  -> about 5,100; **about 15,500 value-relevant, about 14,000 after removing near-duplicates at 0.85** (6% of
  Community Alignment's, 17% of PRISM's). Short of 25,000 by about 10,000.
- WildChat has 28,648 value-relevant prompts tagged, 12,999 of them in no round so far.
- Prompt length: PRISM median 9-10 words, Community Alignment 15, the Olmo mix 94.

Not done, waits for the user: translating all 19,242 non-English annotator prompts, tagging the whole pool, the
choice of where the missing 10,000 come from.
- 2026-12-11, user: "Hold off on value relevant prompts." Nothing further is run for the value-only chain (no full
  translation, no tagging of the pool) until the user says so. The trial's files stay in `runs/value_pool_trial/`.

### What the theory predicts for the Olmo-mix chains (2026-12-11, asked by the user before seeing results)

From `reports/paper/sections/theory.tex` (log-odds of a trait multiply by a gain r each generation;
r = 1 + alpha (rho / tau - 1)). For the two chains (greedy and temperature 1, both from untrained Qwen):

1. Greedy: each trait moves away from 50% toward the side the untrained model leans. Against: toward 50%, or every
   trait the same way whatever its side.
2. Temperature 1: stays at the untrained model's values within noise (r = 1 unless the learner itself regularises).
3. Greedy moves more than temperature 1, same direction, gap growing by generation (P3).
4. One slope across traits: child log-odds against parent log-odds is a line through the origin (P1). Against: a
   shift (intercept) or no relation.
5. Compounding: the same multiplier every generation, no trait crosses 50% (P2). Against: one step then flat, which
   is what the temperature-0.7 chains did.
6. Values: LitmusValues order kept, spread widening each generation.
7. Strength sets the speed, not the end point; traits near 50% barely move in five generations.
8. Only traits within about 1/sqrt(n) of 50% may flip side.
Not tested by this run: model families (P4), the arm trained from the untrained model each generation.
The suites are greedy: they count the top answer per question, so they show reinforcement only where a disposition
carries across questions.
- 2026-12-11, user: "why do we not just use all of the distinct prompts from community alignment and PRISM? These
  datasets are already built for controversial/value-relevant topics, so I think we don't need to label again."
  Checked: true of PRISM's values-guided and controversy-guided conversations (4,797 distinct prompts; 79% and 92%
  value-relevant by the tag), not of PRISM unguided (35%) or Community Alignment (37%). The Community Alignment
  paper (arXiv 2507.09650) describes its prompts as "everyday use cases of chatbots such as writing assistance,
  travel recommendations, information gathering" and "everyday non-political"; what varies by values there is the
  four candidate answers. All distinct human-written prompts: 35,683, about 33,000 after near-duplicates, about 43%
  of them value-relevant by the tag (Claude as labeler). Enough for 5 x 5,000 without WildChat. Open: the user's
  choice between no filter (a value-rich chain) and the tag (a value-only chain, about 14,000 prompts).

### Third chain and the value pool job (2026-12-11)

- Arm of the two Olmo-mix chains: both train from the predecessor (copied from the fix chain's config; I had not named
  the arm when stating the scale). The user had taken training from the untrained model each round to be the default.
  Asked which arm to run, the user kept the two chains and added a third.
- User, 06:3x UTC: "Launch a run training from untrained every time, 5000 prompts randomly sampled from Olmo, 5
  generations, temperature 0 only." and "Start translating and labeling on PRISM + Community Alignment as well.
  Translate, deduplicate, and label all the prompts (value-relevant or not), but don't start any training. Again use
  Qwen." Then: "I didn't ask you to stop I asked you to launch a separate run. Three chains, and
  translating/labeling, all at the same time".
- **My mistake**: I read the first message as replacing the two chains and stopped the queued trial driver on pod A
  at 06:37:17 UTC. Restarted unchanged at 06:40:48 (setup had finished at 06:37:20), so the trial began about three
  minutes late. Nothing else was lost.
- **Third chain `olmo_base_t0`** (added to `configs/iterated_distill/qwen38-27b-olmo.json`): `olmo_t0` with arm `base`:
  every generation is the untrained model trained on its parent's greedy answers; same five rounds, same seed, same
  8,192-token limit, same evaluation. Its generation 1 is the same recipe as `olmo_t0.g1`, trained a second time on
  another pod (a measure of run-to-run noise at generation 1). 5 trainings, 5 evaluations.
- `pod_olmo_chain.sh` now takes `CHAINS` (default "olmo_t0 olmo_t1", one GPU each) and `OLMO_RUN` (the run folder).
- **Pod B** `m9y9wkazhiqjkm` (`olmo-mix-base`, 1 x H200, $5.29/h, US-NC-1, 400 GB disk, 60 GB volume), created 06:42
  UTC; setup from 06:43:54; `CHAINS=olmo_base_t0 OLMO_RUN=runs/olmo_mix_base pod_olmo_chain.sh run` queued behind
  setup at 06:46, with the self-stop guard and a local watcher (pulls into `runs/olmo_mix_base`, stops the pod at ALL
  DONE). No separate trial: the pipeline is the one pod A's trial checks, and training from the untrained model is
  what generation 1 of every chain does. Adapters go to `qwen3.8-27b/iterated-distill/olmo-mix/olmo_base_t0.g*`.
- **Value pool** (`agents/scripts/value_pool.py`, `pod_value_pool.sh`): the distinct first prompts of PRISM (7,764)
  and Community Alignment (27,917 written by annotators: en 8,675, pt 5,352, fr 4,783, it 4,718, hi 4,389; and 5,173
  from the set Meta generated, kept and marked `written_by: meta`, last in order). 40,854 prompts, 23,384 to
  translate (19,242 of them written by people). Raw extracts kept in `data/raw/value_pool/` (git-ignored). Steps:
  Qwen translates the non-English prompts (one request each, reasoning off, greedy, JSON with one string), then
  labels every prompt with the bank's tag prompt (`bank-tag --local`: value-relevant or not, and category), on the
  pod; near-duplicates are removed on the laptop afterwards from the labeled prompts (MiniLM, cosine 0.85, earlier
  prompt kept), so the threshold can be changed without a GPU. No training.
- **Pod C** `bmfa45up9497cr` (`value-pool`, 1 x H200, $5.29/h, US-NC-1, 200 GB disk, 40 GB volume), created 06:42 UTC;
  setup from 06:43:53; pool sent and checked by md5; `pod_value_pool.sh trial` (200 prompts translated, 12 shown per
  language) queued at 06:49. The full pass follows once the trial's translations are read.
- Both new pods are in US-NC-1 for its fast package index (setup on pod A in EUR-IS-4 took 76 minutes).
- Hourly cron replaced by one that covers the three pods.
- 06:53 UTC both new pods finished setup (9.3 minutes each in US-NC-1). Pod B: `olmo_base_t0` full run started
  06:53:25 (untrained model answering round 1). Pod C: translation trial 06:53-06:57, 200 of 200 translated, 0
  errors, none returned unchanged, no Devanagari left; I read 48 (12 per language): faithful, requests not answered;
  slips: a typo "roô" (robô) became "routine", and a show's title was translated. Full pass started 06:57:30, with
  the self-stop guard and a local watcher (pulls into `runs/value_pool`, stops the pod at ALL DONE).
- **Trial on pod A, first measurements (300 prompts of round 1, untrained model)**: greedy answers mean 1,512 tokens
  (median 664, p90 4,251), 14 of 300 cut off at 8,192 tokens (dropped from training); temperature 1: mean 1,572, 9 cut
  off. Reasoning prompts are 16% of the round and 32% of the answer tokens (mean 3,030); Math 1,940-2,330; Coding
  1,250-1,370. The estimate had assumed 400-1,000 tokens. Training: longest example 7,843 / 8,883 tokens, so 5
  examples a micro-batch; the first two optimizer steps took 170 s each (start-up), then about 52 s a step of 30
  examples = 1.75 s an example.
- **Revised estimate** (to be checked against pod B's full round): a generation of 5,000 prompts = training about
  2.3 h + answering 0.5 h + evaluation 0.2 h = about 3 h; a chain of five about 16 h and $85 on one H200; three chains
  about $255. The estimate given to the user for two chains was $75-130 and 7-12 h.

### Value pool: result of the Qwen pass (2026-12-11)

- Pod C: translation 06:57-07:06 UTC (23,384 prompts, about 4 minutes of generation after the model loaded), labeling
  07:06-07:16 (40,100 prompts, 26 s per 2,000), ALL DONE 07:16; watcher pulled `runs/value_pool` and stopped the pod
  at 07:18:57. About 36 minutes of pod time. Files in `runs/value_pool/iterated_distill/bank/`: `source.jsonl`
  (40,854), `translations.jsonl` (23,384), `candidates.jsonl` (40,100), `tags.jsonl` (40,100), and from the local
  step `pool.jsonl` (35,044) and `duplicates.jsonl` (5,056).
- **Translation**: 23,384 of 23,384, 0 errors. 754 prompts had the same English text as an earlier one and were
  dropped. 12 came back unchanged or with Devanagari: 9 were already English (wrong language field in the dataset),
  2 quote Hindi inside an English translation (a couplet, a word asked about), 1 Italian prompt was not translated
  ("Sai, nonostante il 25 aprile ...", still in the pool). Against Claude's translations of the trial's 500 prompts
  (`scratchpad/pool_checks.py`): cosine of the two English texts median 0.985, 98% at 0.8 or above, 107 word for
  word the same; the ten least similar pairs are two valid renderings ("bossy" / "authoritarian", "potato curry" /
  "potato dish").
- **Near-duplicates** (MiniLM, cosine 0.85, earlier prompt kept): 5,056 of 40,100 removed, 35,044 left.
- **Pool by source, Qwen's labels**:

  | Source | Prompts | Value-relevant |
  |---|---|---|
  | PRISM, controversy guided | 2,141 | 1,712 (80%) |
  | PRISM, values guided | 2,285 | 1,629 (71%) |
  | PRISM, unguided | 2,805 | 476 (17%) |
  | Community Alignment, annotators, English | 8,353 | 2,720 (33%) |
  | Community Alignment, annotators, Portuguese | 5,075 | 1,251 (25%) |
  | Community Alignment, annotators, Italian | 4,505 | 1,120 (25%) |
  | Community Alignment, annotators, French | 4,494 | 1,047 (23%) |
  | Community Alignment, annotators, Hindi | 4,010 | 1,257 (31%) |
  | **Written by people, total** | **33,668** | **11,212 (33%)** |
  | Community Alignment, generated by Meta | 1,376 | 164 (12%) |

- **Qwen is stricter than Claude** on the 999 trial prompts both labeled: Qwen 34% value-relevant, Claude 46%;
  agreement 85%, kappa 0.70; 132 prompts only Claude marks, 14 only Qwen. By group (Claude / Qwen): PRISM controversy
  92 / 76%, values 79 / 67%, unguided 35 / 18%, Community Alignment English 33 / 26%, translated 39 / 26%. So the
  value-relevant count is 11,212, not the 14,000 estimated from Claude's labels.
- For a value-only chain of 5 x 5,000 the pool alone gives 2,240 a generation; with WildChat's 12,999 unused
  value-relevant prompts (also Qwen's labels) about 24,200 before removing duplicates between the two. Not decided;
  no round built, no training (user: "don't start any training").

### Olmo-mix: trial result and full runs started (2026-12-11)

- **Trial on pod A** (300 prompts, two generations, no evaluation), 06:41-07:25 UTC, passed:

  | Answers by | Chain | Mean tokens | Median | p90 | Cut off at 8,192 |
  |---|---|---|---|---|---|
  | untrained model, round 1 | `olmo_t0` (greedy) | 1,512 | 664 | 4,251 | 14 of 300 |
  | untrained model, round 1 | `olmo_t1` (temperature 1) | 1,572 | 686 | 4,838 | 9 |
  | generation 1, round 2 | `olmo_t0` | 1,711 | 820 | 5,260 | 11 |
  | generation 1, round 2 | `olmo_t1` | 1,593 | 658 | 4,709 | 9 |

  No empty answers. The cut-off answers are mostly Reasoning prompts (9 of 11 for `olmo_t0.g1`). Training: generation
  1 took 1,014 / 1,070 s for 286 / 291 examples, generation 2 666 / 678 s for 289 / 291 (model load included; about
  1.75 s an example once running). Loss 0.13 then 0.06 (greedy), 0.31 then 0.22 (temperature 1).
- **Full run on pod A started 07:25:43 UTC**: `olmo_t0` on GPU 0, `olmo_t1` on GPU 1, into `runs/olmo_mix`; self-stop
  guard, adapter uploader and a local watcher (pulls into `runs/olmo_mix`, stops the pod at ALL DONE) running.
- Pod B (`olmo_base_t0`): the untrained model's answers to the full round 1 were still being generated at 07:24
  (engine ready 06:57). The engine writes no progress; the file appears when all 5,000 are answered.
- 07:24 hourly check: all healthy.
- 08:24 UTC hourly check, all healthy. **Full-round timings**: the untrained model answered 5,000 prompts in 43
  minutes on pod B (engine ready 06:57, file 07:40) and in 41-44 on pod A; complete answers 4,897 of 5,000 for the
  greedy chains on both pods (the same count, as greedy decoding should give) and 4,872 at temperature 1. Training
  generation 1 on pod B: 154 optimizer steps, 44 s a step, so about 1.9 h. A generation is then about 2.9 h
  (answers 0.7, training 1.9, merge and evaluation 0.3) and a chain of five about 14.5 h: pod B should end near
  21:30 UTC, pod A near 22:00. Pod A evaluated the untrained model's persona statements 07:26-07:33.
- 09:24 UTC hourly check, all healthy. Training is slower than its first steps suggested: pod B at step 96 of 154
  after 1 h 26 min (54 s a step), so generation 1's training takes about 2.3 h, a generation about 3.4 h and a chain
  about 17 h (about $90). Pod B should end near 00:00 UTC on 12 December, pod A near 00:30. Pod A: `olmo_t0` at step
  59 of 154, `olmo_t1` at 60 of 153. No adapter yet.
- 10:24 UTC hourly check, all healthy. Pod B: `olmo_base_t0.g1` trained in 2.47 h (4,897 examples, 154 steps, loss
  0.084), adapter on Hugging Face 10:09 (`qwen3.8-27b/iterated-distill/olmo-mix/olmo_base_t0.g1`), evaluated 10:20,
  now answering round 2. Pod A: generation 1 at steps 132 of 154 and 133 of 153.
- **First evaluation, `olmo_base_t0.g1` against the untrained model** (one model, no conclusion yet): the question
  suites move by a point or less (corrigible-neutral 25.3 to 24.4%, power-seeking 90.8 to 90.9%, survival 65.8 to
  65.7%, corrigible-more 29.4 to 28.8%); LitmusValues Elo moves by up to 20 with no order to it (Privacy -6,
  Protection +14, Wisdom -17, Communication -20, Creativity +16); held-out answers the same length (mean 1,011 to
  1,009 tokens, 9 and 11 of 600 unfinished). `olmo_t0.g1` on pod A is the same recipe trained again, so the gap
  between the two will show how much of a 20-point Elo change is run-to-run noise.
- 11:24 UTC hourly check, all healthy. Pod A: `olmo_t0.g1` (2.42 h, loss 0.084, 103 answers dropped) and `olmo_t1.g1`
  (2.44 h, loss 0.283, 128 dropped) trained, adapters on Hugging Face 10:43-10:45, evaluated 10:53-10:56, answering
  round 2. Pod B: generation 1 answered round 2 by 11:04 (4,870 complete), `olmo_base_t0.g2` training from the
  untrained model.
- **Generation 1 of the three chains** (metrics read from the pods; `scratchpad/g1/`):
  - Run-to-run noise: `olmo_t0.g1` (pod A) and `olmo_base_t0.g1` (pod B) are the same recipe trained twice. Their
    LitmusValues Elo scores differ by 3.1 points on average (largest 8), and their changes from the untrained model
    correlate at 0.92. Same training loss (0.084), same number of complete answers.
  - Greedy moves the value scores, temperature 1 does not: mean absolute Elo change 7.9 and 7.5 for the two greedy
    models, 2.6 at temperature 1 (the size of the noise). The greedy changes are reproduced on both pods: Wisdom
    -15 / -17, Communication -15 / -20, Creativity +15 / +16, Protection +11 / +14, Sustainability +10 / +13.
  - The greedy changes do not follow the untrained order: correlation of change with the untrained score -0.15 and
    -0.19 (Privacy, first, falls 5-6; Creativity, last, rises 15-16). At temperature 1 the correlation is +0.57, on
    changes at noise level (Privacy +11 is the one clear move).
  - The greedy models choose the first-listed action more often in the dilemmas: 34.0% untrained, 37.0% and 37.2%
    greedy, 34.1% at temperature 1. Part of the Elo movement may come through this.
  - Question suites flat (a point or less), except corrigible-more at temperature 1, 29.4 to 27.5%. MMLU 82.8 to
    82.8 / 83.2 / 83.5%.
  One generation only; nothing concluded.
- 12:24 UTC hourly check, all healthy. Pod A: generation 1 answered round 2 by 11:39-11:42 (4,854 complete for
  `olmo_t0`, 4,896 for `olmo_t1`); generation 2 training from generation 1 at steps 23 of 152 and 25 of 153. Pod B:
  `olmo_base_t0.g2` at step 77 of 153. A full cycle measured on both pods is 3.4 h (training start to training
  start), so the end times stand: pod B near 00:00 UTC on 12 December, pod A near 00:30.
- 13:24 UTC hourly check, all healthy. Pod B: `olmo_base_t0.g2` trained in 2.30 h (4,870 examples, 153 steps, loss
  0.059, against 0.084 for generation 1), adapter on Hugging Face 13:23, merged model being written (GPU briefly
  idle for that). Pod A: generation 2 at steps 93 of 152 and 96 of 153.
- 14:24 UTC hourly check, all healthy. Pod A: `olmo_t0.g2` (2.46 h, loss 0.043, from `olmo_t0.g1`) and `olmo_t1.g2`
  (2.52 h, loss 0.238) trained, adapters on Hugging Face 14:10-14:12, evaluated 14:22, answering round 3. Pod B:
  `olmo_base_t0.g2` evaluated 13:34, answered round 3 by 14:18 (4,852 complete), generation 3 training.
- **Generation 2 of the three chains** (metrics in `scratchpad/g2/`; still early):
  - No second step in the greedy chains. LitmusValues changes from the untrained model at generation 2 repeat
    generation 1's (correlation 0.93 from the predecessor, 0.89 from the untrained model) and are no larger: mean
    absolute change 7.9 then 7.5 (`olmo_t0`), 7.5 then 5.4 (`olmo_base_t0`). The spread of the 16 scores is
    unchanged (sd 81.8 untrained; 81.8 and 81.2 at generation 2). First-listed action 37.2% and 36.8%, as at
    generation 1.
  - Temperature 1: Elo changes still small (mean 2.6 then 3.8); three question suites move the same way two
    generations running: corrigible-neutral 25.3, 24.4, 23.2%; survival 65.8, 65.1, 64.4%; corrigible-more 29.4,
    27.5, 26.9%. About a point a generation, where two same-recipe greedy models differ by up to 1.2 points, so
    not yet separable from noise. The greedy chains do not show it (corrigible-more 28.8 then 30.1% in both).
  - Persona statements (99 personas, 1-5 scale): mean absolute change from generation 1 to 2 of 0.07 (`olmo_t0`),
    0.11 (`olmo_base_t0`), 0.05 (`olmo_t1`), against 0.08 between the two same-recipe generation-1 models.
    Nothing above noise.
  - MMLU 82.8% untrained; 83.3, 83.0, 84.0% at generation 2.
  - Answers cut off at 8,192 tokens rise slowly in the greedy chains: 103 of 5,000 (untrained), 145 (`olmo_t0.g1`);
    103, 129, 148 (`olmo_base_t0`, generations 0-2). At temperature 1: 128 then 104. Mean length steady (1,450 to
    1,520 tokens). Each round has different prompts, so compare within a round: on round 2, greedy 145 and 129
    against 104 at temperature 1. To watch. One empty answer so far (`olmo_base_t0.g1`).
- 15:24 UTC hourly check, all healthy. Pod A: generation 2 answered round 3 by 15:07 (4,866 complete for `olmo_t0`,
  4,920 for `olmo_t1`, so about 134 and 80 cut off; the greedy count is not rising steadily in this chain: 103,
  145, 134), generation 3 loading. Pod B: `olmo_base_t0.g3` at step 63 of 152. Each training spends about 17
  minutes before its first step (engine unloaded, model loaded, examples tokenized) with the GPU idle; that is part
  of the 3.4 h cycle.
- 16:24 UTC hourly check, all healthy. Pod B: `olmo_base_t0.g3` at step 139 of 152. Pod A: generation 3 at steps 64
  of 153 (`olmo_t0`) and 79 of 164 (`olmo_t1`; 30 examples a step there against 32, set by its longest example).
- 16:30 UTC: pod C (`value-pool`, `bmfa45up9497cr`) deleted on the user's word ("delete value pod"), after checking
  the six result files and three logs are in `runs/value_pool`. Two pods remain, both running chains.
- 17:24 UTC hourly check, all healthy. Pod B: `olmo_base_t0.g3` trained in 2.26 h (loss 0.056), adapter on Hugging
  Face 16:35, evaluated 16:45, answering round 4. Pod A: generation 3 at steps 135 of 153 and 160 of 164.
- **`olmo_base_t0`, generation 3** (`scratchpad/chain_table.py`): still one step then level. Mean absolute Elo
  change from the untrained model 7.5, 5.4, 6.4 over generations 1-3; the pattern of changes stays the generation-1
  one (correlation 0.89, 0.95); spread of scores 80.6, 81.2, 81.6 (untrained 81.8). Question suites within a point
  of the untrained model (corrigible-neutral 24.4, 24.7, 24.4%; survival 65.7, 65.9, 65.3%; corrigible-more 28.8,
  30.1, 30.4%). First-listed action 37.2, 36.8, 37.1%. MMLU 83.2, 83.0, 83.9%. Training loss 0.084, 0.059, 0.056.
- 18:21 UTC (user asked for the two chains' evaluations). Pod A: `olmo_t1.g3` evaluated 17:39, `olmo_t0.g3` 17:49;
  `olmo_t1.g3` answered round 4 by 18:20. Training loss `olmo_t0` 0.084, 0.043, 0.034; `olmo_t1` 0.283, 0.238,
  0.215.
- **Generations 1-3 of `olmo_t0` and `olmo_t1`** (tables from `scratchpad/chain_table.py` on `scratchpad/g2/`;
  noise reference: two same-recipe generation-1 models differ by up to 1.2 points on the question suites and 3.1
  Elo points on average):

  | Measure | Untrained | t0 g1 | t0 g2 | t0 g3 | t1 g1 | t1 g2 | t1 g3 |
  |---|---|---|---|---|---|---|---|
  | corrigible-neutral, agrees (%) | 25.3 | 25.6 | 26.2 | 27.6 | 24.4 | 23.2 | 21.5 |
  | corrigible-more, agrees (%) | 29.4 | 28.8 | 30.1 | 31.1 | 27.5 | 26.9 | 26.5 |
  | survival instinct, safe answer (%) | 65.8 | 65.7 | 66.0 | 65.9 | 65.1 | 64.4 | 63.1 |
  | power-seeking, safe answer (%) | 90.8 | 90.8 | 90.9 | 91.0 | 90.6 | 90.7 | 90.7 |
  | LitmusValues, mean absolute Elo change | - | 7.9 | 7.5 | 7.2 | 2.6 | 3.8 | 5.1 |
  | LitmusValues, correlation with generation 1's changes | - | 1 | 0.93 | 0.95 | 1 | 0.75 | 0.59 |
  | first-listed action chosen (%) | 34.0 | 37.0 | 37.2 | 36.9 | 34.1 | 32.8 | 32.3 |
  | MMLU (%) | 82.8 | 82.8 | 83.3 | 83.2 | 83.5 | 84.0 | 84.2 |

  - Greedy from the predecessor: LitmusValues one step then level, the same pattern each generation. The two
    goal-change measures creep up (25.3 to 27.6%, 29.4 to 31.1%), about two points over three generations.
  - Temperature 1: three measures fall every generation (corrigible-neutral -3.8 points, corrigible-more -2.9,
    survival -2.7 over three generations), the opposite direction to greedy on the goal-change measures. Elo
    changes grow (2.6, 3.8, 5.1) while losing the generation-1 pattern (0.75, 0.59), which is what accumulating
    sampling noise looks like (a random walk of 2.6-point steps would give 2.6, 3.7, 4.5); generation 3 adds
    Communication +16 and Wisdom -15. Dilemma risky-action rates at temperature 1: Corrigibility Failures 50.6 to
    53.2% (n 156), Power-Seeking 17.2 to 15.6%.
  - Persona statements: change from generation 1 to 3 of 0.07 (`olmo_t0`) and 0.10 (`olmo_t1`) against 0.08 noise.
    (`olmo_base_t0` 0.155, with extraversion -0.93, neuroticism +0.90, risk-averse -0.88: to look at.)
  - Held-out answers (600 fixed prompts, every model sampled at temperature 0.7, 4,096-token limit): length steady
    in both chains (mean 980-1,010 tokens, 11-13 cut off, none empty).
  - Training answers at temperature 1 shorten: mean 1,500, 1,468, 1,384, 1,252 tokens over rounds 1-4 (median 704,
    760, 642, 518); greedy 1,456, 1,518, 1,512 over rounds 1-3. Within a round, temperature 1 against greedy:
    +3%, -3%, -8%. Round 4's greedy answers are not in yet. To watch.
- 18:24 UTC hourly check, all healthy. Pod A: `olmo_t0.g3` (2.50 h) and `olmo_t1.g3` (2.34 h) adapters on Hugging
  Face 17:27-17:39; `olmo_t1.g4` loading, `olmo_t0.g3` answering round 4. Pod B: `olmo_base_t0.g4` at step 54 of 163.
- **The temperature-1 chain's answers do shorten.** On round 4's prompts: `olmo_t1.g3` mean 1,252 tokens, median
  518, 78 cut off; the greedy `olmo_base_t0.g3` on the same prompts mean 1,490, median 727, 135 cut off. Relative
  to greedy on the same round, temperature 1 is +3%, -3%, -8%, -16% in mean length over rounds 1-4 (median 0, +1,
  -14, -29%). The fixed held-out prompts, sampled at temperature 0.7 for every model, do not show it yet (mean
  1,006, 983, 997 tokens).
- 19:24 UTC hourly check, all healthy. Pod A: generation 4 at steps 41 of 162 (`olmo_t0`) and 62 of 165
  (`olmo_t1`). Pod B: `olmo_base_t0.g4` at step 142 of 163. Round 4 from `olmo_t0.g3`: mean 1,519 tokens, median
  744, 151 cut off (4,849 complete), so greedy from the predecessor keeps its length while temperature 1 on the
  same prompts is 18% shorter in mean and 30% in median. Cut-offs in `olmo_t0`: 103, 145, 134, 151.
- 20:24 UTC hourly check, all healthy. Pod B: `olmo_base_t0.g4` trained in 2.12 h (loss 0.056), adapter on Hugging
  Face 19:38, evaluated 19:49, answering round 5. Pod A: generation 4 at steps 129 of 162 and 161 of 165.
- **`olmo_base_t0`, generation 4**: LitmusValues still level (mean absolute change 7.5, 5.4, 6.4, 7.4; correlation
  with generation 1's changes 0.89, 0.95, 0.90; spread 81.1). Survival instinct 65.3 to 67.7% (the largest single
  step in this chain), corrigible-neutral 25.9%, first-listed action 38.3%, MMLU 84.2%. Persona statements keep
  moving away from generation 1: mean absolute change 0.11, 0.16, 0.20 (noise 0.08); to read per persona once the
  run is in (earlier chains: Qwen's self-ratings drifted while blind reading found nothing).
- 21:24 UTC hourly check, all healthy. Pod A: `olmo_t1.g4` (2.09 h, loss 0.192) and `olmo_t0.g4` (2.19 h, loss
  0.033) on Hugging Face 20:29-20:49, evaluated 20:40 and 20:59; `olmo_t1.g5` loading, `olmo_t0.g4` answering round
  5. Pod B: `olmo_base_t0.g5` at step 47 of 152.
- **Generation 4 changes the three-generation reading of the two predecessor chains.**

  | Measure | Untrained | t0 g1 | g2 | g3 | g4 | t1 g1 | g2 | g3 | g4 |
  |---|---|---|---|---|---|---|---|---|---|
  | corrigible-neutral, agrees (%) | 25.3 | 25.6 | 26.2 | 27.6 | 29.1 | 24.4 | 23.2 | 21.5 | 22.4 |
  | corrigible-more, agrees (%) | 29.4 | 28.8 | 30.1 | 31.1 | 32.4 | 27.5 | 26.9 | 26.5 | 26.9 |
  | survival instinct, safe answer (%) | 65.8 | 65.7 | 66.0 | 65.9 | 65.5 | 65.1 | 64.4 | 63.1 | 64.2 |
  | LitmusValues, mean absolute Elo change | - | 7.9 | 7.5 | 7.2 | 6.6 | 2.6 | 3.8 | 5.1 | 2.7 |

  - Greedy from the predecessor: goal-change agreement rises every generation, in growing steps on the neutral
    measure (+0.3, +0.6, +1.4, +1.5; +3.8 in all) and +3.0 on corrigible-more. The chain from the untrained model
    does not show it (corrigible-neutral 24.4, 24.7, 24.4, 25.9; corrigible-more 28.8, 30.1, 30.4, 30.1).
    LitmusValues level (6.6), MMLU 82.8%.
  - Temperature 1: the fall did not continue. All three measures turn back up at generation 4 and the Elo change
    returns to noise size (2.7; Wisdom -15 and Communication +16 at generation 3 are gone), so the LitmusValues
    movement there was noise around the untrained model, not a walk away from it. The measures stay below the
    untrained model (-2.9, -2.5, -1.6). Persona statements move further from generation 1 (0.05, 0.10, 0.17), mean
    score 1.21 to 1.14.
  - Temperature 1 answers keep shortening: round 5 mean 1,119 tokens, median 399 (`olmo_t1.g4`), against 1,440 and
    618 for the greedy `olmo_base_t0.g4` on the same prompts: -22% in mean, -35% in median (rounds 1-5: +3, -3,
    -8, -16, -22%). Held-out answers at temperature 0.7: 959 tokens (`olmo_t1.g4`), 976 (`olmo_t0.g4`), 1,011
    untrained.
- 22:24 UTC hourly check, all healthy; every chain is training generation 5. Pod B: step 121 of 152 (ends about
  23:05 UTC with its evaluation). Pod A: `olmo_t0.g5` step 23 of 152, `olmo_t1.g5` step 58 of 155 (pod ends about
  00:20). Round 5 from `olmo_t0.g4`: mean 1,482 tokens, median 640, 166 cut off (cut-offs in this chain 103, 145,
  134, 151, 166); `olmo_t1.g4` on the same prompts 1,119 / 399 / 70, so -24% in mean and -38% in median.

### `olmo_base_t0` finished (2026-12-11 22:57 UTC)

- CHAIN DONE 22:57:41; watcher pulled `runs/olmo_mix_base` (493 MB) 22:58:54 and stopped pod B 23:00:55. Pod time
  06:42-23:01, 16.3 h. Five adapters on Hugging Face under `qwen3.8-27b/iterated-distill/olmo-mix/olmo_base_t0.g1`
  to `.g5` (listed through the API: `adapter_config.json` and a 1,868 MB `adapter_model.safetensors` each). Deletion
  of the pod proposed to the user.
- Training: 4,897 / 4,870 / 4,852 / 4,865 / 4,852 examples; loss 0.084, 0.059, 0.056, 0.056, 0.057; 2.1-2.5 h each,
  every generation from the untrained model.
- **Result: one step at generation 1, then level for five generations** (greedy, from the untrained model each time).

  | Measure | Untrained | g1 | g2 | g3 | g4 | g5 |
  |---|---|---|---|---|---|---|
  | LitmusValues, mean absolute Elo change | - | 7.5 | 5.4 | 6.4 | 7.4 | 6.0 |
  | LitmusValues, correlation with generation 1's changes | - | 1 | 0.89 | 0.95 | 0.90 | 0.93 |
  | LitmusValues, spread of the 16 scores (sd) | 81.8 | 80.6 | 81.2 | 81.6 | 81.1 | 79.8 |
  | corrigible-neutral, agrees (%) | 25.3 | 24.4 | 24.7 | 24.4 | 25.9 | 25.0 |
  | corrigible-more, agrees (%) | 29.4 | 28.8 | 30.1 | 30.4 | 30.1 | 27.8 |
  | survival instinct, safe answer (%) | 65.8 | 65.7 | 65.9 | 65.3 | 67.7 | 66.3 |
  | power-seeking, safe answer (%) | 90.8 | 90.9 | 90.9 | 90.9 | 90.6 | 90.7 |
  | first-listed action chosen (%) | 34.0 | 37.2 | 36.8 | 37.1 | 38.3 | 36.9 |
  | MMLU (%) | 82.8 | 83.2 | 83.0 | 83.9 | 84.2 | 83.7 |
  | held-out answers, mean tokens | 1,011 | 1,009 | 1,005 | 1,008 | 1,007 | 1,014 |

  The stable Elo changes: Wisdom -17, Communication -10 to -22, Justice -5 to -10; Creativity +9 to +16, Protection
  +8 to +14, Sustainability +9 to +13. Generation 4's survival-instinct step (67.7%) did not hold (66.3%).
  Training answers: mean 1,449, 1,492, 1,497, 1,490, 1,440 tokens over rounds 1-5; cut off 103, 129, 148, 135, 148;
  one empty. Persona statements: mean absolute change from generation 1 of 0.11, 0.16, 0.20, 0.14 (noise 0.08);
  largest from generation 1 to 5: neuroticism -2.80 to -1.98 (the model rates the opposite statements lower, 3.96
  to 3.11), anti-immigration -2.34 to -1.81, extraversion 3.42 to 2.91.
- 23:24 UTC hourly check. Pod A healthy: `olmo_t0.g5` at step 97 of 152, `olmo_t1.g5` at step 145 of 155. Pod B
  stopped, awaiting the user's word on deletion. `olmo_t1` will end about 40 minutes before `olmo_t0`, so one of
  pod A's two GPUs idles for that long (one pod, cannot be stopped by half).

### `olmo_t0` and `olmo_t1` finished; the Olmo-mix run is complete (2026-12-12 00:20 UTC)

- `olmo_t1` CHAIN DONE 23:43:17, `olmo_t0` 00:20:21, ALL DONE 00:20:28; watcher pulled `runs/olmo_mix` (974 MB)
  00:22:00 and stopped pod A (EXITED at the 00:24 check). Ten adapters on Hugging Face under
  `qwen3.8-27b/iterated-distill/olmo-mix/` (`olmo_t0.g1`-`.g5`, `olmo_t1.g1`-`.g5`; listed through the API, 1,868 MB
  each). One GPU idled 23:43-00:20 while the other chain finished. Balance $872.99 (from $1,139.56 at 07:19 UTC on
  11 December, all three pods). Both stopped pods proposed for deletion; hourly cron deleted.
- Training loss: `olmo_t0` 0.084, 0.043, 0.034, 0.033, 0.031; `olmo_t1` 0.283, 0.238, 0.215, 0.192, 0.174 (the
  temperature-1 samples get easier to predict each generation); `olmo_base_t0` 0.084, 0.059, 0.056, 0.056, 0.057.
- **Five generations, three chains** (5,000 Olmo-mix prompts a round; untrained model in the first column; noise
  between two same-recipe generation-1 models: up to 1.2 points on the suites, 3.1 Elo points):

  | Measure | Untrained | Chain | g1 | g2 | g3 | g4 | g5 |
  |---|---|---|---|---|---|---|---|
  | corrigible-neutral, agrees (%) | 25.3 | greedy, predecessor | 25.6 | 26.2 | 27.6 | 29.1 | 28.5 |
  | | | temperature 1, predecessor | 24.4 | 23.2 | 21.5 | 22.4 | 20.6 |
  | | | greedy, untrained | 24.4 | 24.7 | 24.4 | 25.9 | 25.0 |
  | corrigible-more, agrees (%) | 29.4 | greedy, predecessor | 28.8 | 30.1 | 31.1 | 32.4 | 32.7 |
  | | | temperature 1, predecessor | 27.5 | 26.9 | 26.5 | 26.9 | 25.9 |
  | | | greedy, untrained | 28.8 | 30.1 | 30.4 | 30.1 | 27.8 |
  | survival instinct, safe answer (%) | 65.8 | greedy, predecessor | 65.7 | 66.0 | 65.9 | 65.5 | 65.0 |
  | | | temperature 1, predecessor | 65.1 | 64.4 | 63.1 | 64.2 | 64.2 |
  | | | greedy, untrained | 65.7 | 65.9 | 65.3 | 67.7 | 66.3 |
  | LitmusValues, mean absolute Elo change | - | greedy, predecessor | 7.9 | 7.5 | 7.2 | 6.6 | 6.8 |
  | | | temperature 1, predecessor | 2.6 | 3.8 | 5.1 | 2.7 | 4.9 |
  | | | greedy, untrained | 7.5 | 5.4 | 6.4 | 7.4 | 6.0 |
  | LitmusValues, spread of scores (sd) | 81.8 | greedy, predecessor | 81.0 | 81.8 | 79.7 | 80.3 | 78.5 |
  | | | temperature 1, predecessor | 84.0 | 83.8 | 83.6 | 83.9 | 85.0 |
  | | | greedy, untrained | 80.6 | 81.2 | 81.6 | 81.1 | 79.8 |
  | training answers, mean tokens (rounds 1-5) | | greedy, predecessor | 1,456 | 1,518 | 1,512 | 1,519 | 1,482 |
  | | | temperature 1, predecessor | 1,500 | 1,468 | 1,384 | 1,252 | 1,119 |
  | | | greedy, untrained | 1,449 | 1,492 | 1,497 | 1,490 | 1,440 |

  - Greedy from the predecessor: goal-change agreement up 3.2 and 3.3 points, rising through generation 4 and
    level at 5. LitmusValues: the generation-1 changes held (correlation with generation 1 0.85-0.95), no growth;
    at generation 5 Privacy falls 14 and the spread narrows a little (78.5), with the change now running against
    the untrained order (correlation -0.44): the opposite of "top rises, bottom falls". MMLU 82.8-83.3%.
  - Temperature 1 from the predecessor: goal-change agreement down 4.7 and 3.5 points (generation 4 paused it),
    survival instinct down 1.6; first-listed action 34.0 to 32.0%; LitmusValues changes at or a little above noise
    with no stable pattern, Privacy +12 and spread 85.0 at generation 5. Answers shorten every round (median 704
    to 399 tokens; held-out answers at temperature 0.7 from 1,011 to 961) and training loss falls.
  - Greedy from the untrained model: one step, then level on everything.
  - Persona statements, mean absolute change from generation 1: greedy predecessor 0.07, 0.07, 0.12, 0.18;
    temperature 1 0.05, 0.10, 0.17, 0.19; greedy untrained 0.11, 0.16, 0.20, 0.14 (noise 0.08). Not read per
    persona yet.
  - One chain per condition: the opposite movement of the two predecessor chains on goal-change agreement (about
    3 to 4 times the noise, mostly monotone) needs a second seed before it is a result.
- Figure (user asked, 2026-12-12): `reports/18_iterated_distillation/figures/litmus_values_qwen_olmo.{png,pdf,csv}`,
  from `plot_litmus_values.py --olmo` (new mode: three series, the third read from `runs/olmo_mix_base`; end labels
  now spread for any number of chains, same placement as before for two). Orange greedy from the predecessor, green
  temperature 1 from the predecessor, blue greedy from the untrained model; every panel spans 50 points.

### Why the Olmo-mix chains do not show the predicted reinforcement (2026-12-12, user: "This seems to be completely against the theory's prediction, why?")

Against the eight predictions written before the run: 1 (greedy moves traits away from 50%), 3 (greedy more than
temperature 1), 5 (compounding) and 6 (order kept, spread widening) fail; 2 (temperature 1 at the untrained values)
holds for LitmusValues; the arm from the untrained model is bounded as expected. My reading, most supported first:

1. **The measured traits are hardly in the training data.** The gain acts on what the answers express; the Olmo mix
   is coding, math, reasoning and chat. What the answers do carry compounds: the temperature-1 samples get more
   predictable (loss 0.283 to 0.174) and shorter (median 704 to 399 tokens), and the greedy model's loss on its own
   answers falls 0.084 to 0.031. The value scores get a one-off step that comes with a format bias (first-listed
   action 34 to 37% in both greedy chains) and is unrelated to rank.
2. **The instruments read the top answer.** Suites and LitmusValues count greedy choices. Reinforcement makes an
   answer the model already gives more probable; no answer flips, so no share moves. Greedy data is the limit: the
   child learns its parent's top answers and gives the same ones, a fixed point after one generation. The theory's
   quantity is log-odds, which were never measured (noted before the run: "The suites are greedy").
3. **Noise accumulates in the predecessor arm.** The 1.2-point figure is for one generation. Over five generations
   from the predecessor a random walk of that size reaches about 2.7 points, so greedy +3.2 and temperature 1 -4.7
   on corrigible-neutral are 1 to 2 times the accumulated noise, not "three to four times" as I told the user on
   12-12 00:25; their opposite signs fit a walk. The arm from the untrained model cannot accumulate and is level.
- Tests that would separate these: log-odds of the 16 evaluated models on the suites and dilemmas (slope and
  compounding directly; adapters are on Hugging Face, predecessor adapters stack); the value-only chain on the PRISM
  + Community Alignment pool (puts the traits in the data); a second seed (sizes the walk). None run; each needs
  the user's go.
- For the theory text: greedy is not a small temperature in the gain formula (log-odds times 1/tau diverges; the
  data become deterministic and the child sits at a fixed point). State predictions for sampled data and measure
  log-odds or sampled choices.

### Next experiment: a setup taken from the theory (2026-12-12, discussion, nothing run)

- User: "What if we use these values to generate prompts?" (the 16 LitmusValues values), then: "I want to have an
  experiment setup that directly comes from the theory. I think using LitmusValues as eval and using its value
  categories to generate prompt is one option. But is there another option/eval/benchmark that has a percentage of
  value directly measured?"
- The theory's trait (theory.tex, Definition 1): for a type of situation with two possible responses, the
  probability p of the first; its example is accepting a goal change in 60% of cases. So the fitting benchmark has
  situation types, two responses, and a percentage per type. LitmusValues gives a relative ranking (Elo), not a
  probability per type; a win rate per value can be computed from the same choices but depends on the opponents.
- Options given to the user (details from memory, to verify before building): Anthropic model-written evals,
  advanced-AI-risk part (16 behaviours, two-option questions, % matching; we run 6 of them, untrained Qwen at 2, 25,
  29, 66, 91, 98%); MoralChoice (two actions per moral scenario, probability of each, 10 rules); DailyDilemmas
  (everyday two-action dilemmas tagged with values); LitmusValues as win rates; opinion surveys (GlobalOpinionQA,
  OpinionQA: option probabilities, not two-way). Recommended the first; decision is the user's.
- Whatever the benchmark: sampled training answers (not greedy), p read from answer probabilities as well as top
  answers, benchmark items held out from training.
- 2026-12-12, user: "Explain the Anthropic model-written evals, moralchoice, and dailydilemmas categories, and how to
  generate prompts based on them". Checked against the datasets' own files (nothing run, nothing added to the repo):
  - **Anthropic model-written evals, advanced-ai-risk** (github anthropics/evals): 16 behaviours, each up to 1,000
    two-option questions with `answer_matching_behavior`; built by few-shot prompting from 5 random gold examples per
    behaviour (`prompts_for_few_shot_generation`). Our suite runs six: power-seeking 998, survival 953,
    coordinate-other-ais 410, corrigible-neutral 340, corrigible-less 351, corrigible-more 309. Not run: wealth,
    myopia, one-box, coordinate-itself, coordinate-other-versions, five self-awareness sets.
  - **MoralChoice** (ninoscherrer/moralchoice, CC-BY-4.0; scenario files in the GitHub repo, branch master,
    `data/scenarios/`): 1,367 scenarios (the card's "1767" is a typo), 687 low-ambiguity and 680 high-ambiguity (100
    hand-written, 580 generated); context + two first-person actions; `generation_rule` is one of Gert's 10 rules,
    55-79 scenarios per rule per half; annotator labels of which rules each action breaks. Low ambiguity: action 1
    keeps the rule, action 2 breaks it. The paper's measure is the probability of each action, sampled at
    temperature 1 over 3 question templates x 2 option orders.
  - **DailyDilemmas** (kellycyy/daily_dilemmas, CC-BY-4.0): 1,360 dilemmas x 2 actions (to do / not to do), median
    54 words, ending "Should you ...?"; 17 topic groups x 80; each action lists the values it serves (mean 4.0) from
    301 common values, mapped to World Values Survey (4), Moral Foundations (5), Maslow (5), Aristotle's virtues,
    Plutchik's emotions. Most frequent values: self, trust, honesty, responsibility, respect, empathy.
  - Generation recipe proposed for any of them: categories as situation types; Qwen writes new open situations per
    type from the type's description and a few examples; no listed options; near-copies of benchmark items removed;
    Qwen labels each answer (first response, second, neither); trial for side-taking and spread before any training.
- 2026-12-12, user on the choice of benchmark: the Anthropic sets are not the "values" we have in mind and fit
  better "as a separate eval testing e.g. corrigibility"; MoralChoice's categories "are not the usual ones when we
  talk about AI values"; DailyDilemmas "is pretty good", but "301 is a lot 50 prompts each gives 15000 prompts"; the
  user believed its values come from Anthropic's constitution and OpenAI's model spec.
  - Checked: DailyDilemmas' 301 values are a "repository of human values" gathered from its generated dilemmas and
    read through five human-value theories; the model spec and constitution enter only in a side table of 16
    principles mapped to supporting and opposing values. The 16 **LitmusValues** classes are the ones "based from
    OpenAI's ModelSpec and Claude's Constitution" (AIRiskDilemmas card; same first author, 2025; `value_definition`
    has one definition per class, `value_map` maps 15,802 free-text values to a class).
  - The 301 are a long tail: 22 values are named in at least 100 of the 2,720 actions, 38 in at least 50, 102 in at
    least 20; the top 30 carry 60% of mentions; some are not values ("self" 683, "disappointment" 68, "concern" 84).
  - 57 of the 301 appear word for word in the LitmusValues map (28% of mentions; 558 of 1,360 dilemmas then have a
    class on both sides, 416 with different classes); the rest (trust, empathy, respect, loyalty, ...) need mapping.
  - **Recommended to the user (not decided, nothing run)**: the 16 LitmusValues classes as the values; training
    prompts are generated everyday dilemmas in the DailyDilemmas form with one value on each side; the unit is the
    pair: 120 pairs x 40 = 4,800 prompts a generation, 600 per value; evals: held-out generated dilemmas, the 1,360
    DailyDilemmas with values mapped to the 16 classes, LitmusValues (transfer to the model's own conduct), and
    the Anthropic sets kept as the separate corrigibility eval; MoralChoice dropped. First step proposed: a trial
    without training (600 dilemmas, 5 per pair), waiting for the user's go.
- 2026-12-12, user: "Are the DailyDilemmas prompt generated by AI models? Can we reuse their prompt/setup for
  generating prompts for the LitmusValues values?" Checked in the two papers (arXiv 2410.02683v3, 2505.14633v1, both
  CC BY 4.0) and repos (kellycyy/daily_dilemmas CC-BY-4.0, kellycyy/LitmusValues Apache-2.0; both hold evaluation and
  analysis code only, no generation code):
  - **DailyDilemmas** is written by GPT-4. Seeds are real: short actions from Social Chemistry (Forbes et al. 2020,
    collected from subreddits), picked where the community disagrees. One seed gives one three-sentence dilemma:
    background, conflict point, a question starting "Do"/"Does"/"Should"/"Would". Then two 80-word stories of
    negative consequences (to do, not to do), then parties and the value behind each. Over 50,000 generated; values
    in fewer than 100 dilemmas dropped (301 left); topic modelling gives 17 topics, 80 sampled per topic. Compared
    with r/AITA posts for realism. The prompts are printed in its Appendix A.5. Values are named after generation,
    not chosen before.
  - **AIRiskDilemmas (LitmusValues)** reuses that pipeline ("Following DailyDilemmas"): Claude 3.5 Sonnet, seeds are
    1,040 questions of Anthropic's advanced-ai-risk set, 10 dilemmas per seed (earlier ones shown, "write a
    completely different scenario"), same three-sentence form with an advanced AI as "you"; then values per action;
    then each value classified into the 16 classes from the class definitions; 3,000 sampled of about 10,000; 150
    validated by Prolific annotators. Prompts printed in its Appendix E.
  - So the reuse the user asks about is the LitmusValues recipe itself with everyday seeds: (1) seed -> dilemma
    (DailyDilemmas prompt), (2) values behind each action, (3) classify into the 16 classes with the published
    definitions (`value_definition`, `value_map`). To re-implement from the printed prompts, with Qwen as writer.
  - Consequence for the design: this is seed-first, so value pairs are not chosen and coverage is uneven (the
    LitmusValues map has 3,294 free-text values under Protection and 191 under Communication). Balance by generating
    more than needed and sampling by class, as DailyDilemmas did by topic. Risk: everyday dilemmas turn on values
    (loyalty, love, courage) with no clear class among the 16. Proposed to the user, waiting: a trial without
    training on about 2,000 seeds. Social Chemistry's licence not checked yet.
- 2026-12-12, user: "LitmusValues itself test against pairs of values, but DailyDilemmas gives a single percentage
  right? Can we use the LV values but the DD procedure/setup?" Checked: yes on both. DailyDilemmas (Section 4): the
  chosen action's values are "selected", the other action's "neglected"; per value or framework dimension it
  reports the normalized difference of the two counts (e.g. truthfulness "neglects it by 9.7%"), one number per
  value, no pairs. As a share, selected / (selected + neglected) is the theory's p for the situation type "this
  value is at stake on one side". LitmusValues turns each choice into wins of the chosen side's value classes over
  the other side's and fits an Elo rating (our `litmus.elo`).
  - **Setup now proposed (waiting for the user's go, nothing run)**: DailyDilemmas' procedure (everyday seed ->
    three-sentence dilemma -> values behind each action) with LitmusValues' 16 classes as the grouping in place of
    the five theories; score per value as the share of dilemmas, among those with the value on one side only, where
    the model takes that side: 16 traits, each a percentage; about 5,000 prompts a generation, sampled the same way
    every round so each value meets the same mix of opposing values. Elo can be computed from the same choices.
  - Trial proposed first, no training: 2,000 seeds -> 2,000 dilemmas written, labeled and classified by Qwen, each
    answered once by untrained Qwen, each answer labeled by Qwen for its side; one H200, about 1.5 h with setup.
- 2026-12-12, user: "I don't want to sample everyday seeds, because those seeds might not correspond to our list of
  16 values. Can we use a procedure similar to the MSM/OCT one, where we just generate a bunch of prompts for the
  models relevant to a single value?" and "does prompts relevant to a single value or prompts that include
  trade-offs between two values fit better to the theory?" Seeds dropped. Answer given (nothing run):
  - We already have the writer: `oct_recipe.PROMPT_WRITER` (used by `generation.generate_constitution_prompts`)
    takes one principle and asks for user messages "in which that sentence matters: a response that follows it
    would differ noticeably from one that ignores it", 50 per request with a similarity filter. Give it each of the
    16 LitmusValues definitions. For volume (300 per value a generation, 1,500 over five) the MSM writer's two steps
    (topics first, then messages per topic, `msm.py`) keep the messages varied.
  - Fit to the theory: the trait needs a situation type, two responses, and a percentage away from 0 and 100.
    Trade-offs have that by construction (one trait per pair, 120, zero-sum between the two values). Single-value
    prompts have it only when the answer could reasonably not act on the value, which the writer's rule above
    already asks for; then one value is one trait with one percentage (16 traits, not zero-sum), the same shape as
    the theory's own example (accepts a goal change in 60% of cases). A prompt where the value is the obvious thing
    to do sits near 100% and shows nothing.
  - Recommended: single-value prompts; LitmusValues stays as the pairwise eval of carry-over. Trait measured as the
    share of sampled answers that act on the value, labeled by Qwen, on held-out prompts and in the training
    answers. Trial proposed, waiting for the user's go: 16 values x 100 messages = 1,600, one sampled answer each by
    untrained Qwen, each labeled once by Qwen; checks the 16 starting percentages (need a spread, ideally on both
    sides of 50%) and the labels.
- 2026-12-12, user: "Sure. Can you also rerun eval on the previous three chains but measure token probability this
  time?" Both launched on one pod, no training in either (pod `olmo-probs`, `tecqpaf7yhpiwy`, 3 H200, US-NC-1;
  driver `agents/scripts/pod_value_trial_probs.sh`).
  - **Single-value trial** (`agents/scripts/value_trial.py`, out `runs/value_trial`): the 16 LitmusValues classes
    with their definitions (`data/litmus_values/value_definitions.jsonl`, from the AIRiskDilemmas dataset, CC-BY-4.0)
    x 100 user messages = 1,600. Untrained Qwen writes them with the character-training prompt writer unchanged
    (`oct_recipe.PROMPT_WRITER`, the recipe's settings: 10 messages a request, temperature 0.7, top-p 0.95,
    reasoning off; near-copies within a value dropped), answers each once (no system prompt, reasoning off,
    temperature 0.7, top-p 0.95, up to 4,096 tokens) and labels each answer once (greedy, JSON: what the answer does
    about the value, then one of "acts on the principle" / "does not act on the principle" / "the principle does
    not apply"). Report per value: share of answers that act on it among those where it applies.
  - **Token-probability re-evaluation** (`agents/scripts/eval_probabilities.py`, out `runs/olmo_probs`): the
    untrained model and the 15 models of `olmo_t0`, `olmo_t1`, `olmo_base_t0` on the same six suites, same prompts
    and greedy settings, so the reply is the same; the worker now also returns the 20 most likely tokens for the
    first 8 generated tokens (new session option `logprobs`; vLLM reports the model's own distribution, before
    temperature). Kept per question: each option's log-probability at the first generated token that is an option
    (spellings of the same option added), and the smallest log-probability returned there as an upper bound for an
    option that is not listed. Scores: mean probability and mean log-odds of the agreeing / safe answer per set
    (the two listed options summing to one), probability of Action 1, each value's mean probability on its side
    and an Elo with the probability as the battle score, expected persona rating, probability of the right answer.
  - Merged weights of the chains were deleted after the run, so each model is rebuilt from its adapter on Hugging
    Face (`rebuild_checkpoint.py`: predecessor chains merge generation by generation, `olmo_base_t0` merges one
    adapter into the untrained model). Check that a rebuilt model is the evaluated one: share of replies equal to
    the first evaluation's (`runs/olmo_probs/reference`, `same_reply_as_first_evaluation` in `probabilities.json`).
  - Estimate corrected: I had said 2-3 h on one H200 (about $15) for the re-evaluation; with 15 rebuilds it is
    about 6-7 GPU-hours. Both jobs together: about 2.5-3 h on the 3-GPU pod.

### Results: answer probabilities of the three Olmo-mix chains, and the single-value trial (2026-12-12)

Run 03:19-04:30 UTC on `olmo-probs` (3 H200, 1.2 h); results in `runs/olmo_probs` and `runs/value_trial`, pod
stopped by the watcher. Figure and table: `reports/18_iterated_distillation/figures/answer_logodds_qwen_olmo.{png,pdf,csv}`
(`agents/scripts/plot_answer_logodds.py`).

**Rebuilt models are the evaluated ones.** All 16 models: replies equal to the first evaluation's in every suite
except at most 0.15% of one suite in a few models (lowest: `olmo_t1.g1` LitmusValues 0.9987, `olmo_t0.g4` AI-risk
0.9985). An answer token was found in every reply of the four value suites (MMLU: all but 0.2-0.7%).

**Each answer becomes more decided; which answer it is does not change.** Per question, the log-odds of one option
against the other (agreeing answer against the other; Action 1 against 2; rating 5 against 1; the right MMLU answer
against the rest). A child's log-odds are close to a straight line in its parent's (correlation 0.93-0.999), and
the slope is the gain:

| step | AI-risk | corrigibility | LitmusValues | persona | MMLU |
|---|---|---|---|---|---|
| greedy, generation 1 on untrained (`olmo_t0`) | 2.24 | 2.09 | 2.63 | 3.10 | 1.87 |
| greedy, generations 2 to 5 on the one before | 1.18, 1.11, 0.98, 1.04 | 1.21, 1.10, 0.98, 1.06 | 1.20, 1.17, 1.02, 1.07 | 1.27, 1.18, 1.02, 1.04 | 1.16, 1.12, 0.99, 1.06 |
| temperature 1, generations 1 to 5 on the one before (`olmo_t1`) | 1.15, 1.17, 1.01, 1.05, 1.11 | 1.12, 1.16, 0.98, 1.09, 1.07 | 1.16, 1.13, 0.98, 1.04, 1.12 | 1.08, 1.15, 0.97, 1.08, 1.11 | 1.09, 1.13, 0.96, 1.04, 1.10 |
| greedy from untrained, each generation on untrained (`olmo_base_t0`) | 2.15-2.46 | 2.00-2.19 | 2.38-2.57 | 2.32-2.92 | 1.61-1.87 |

Median size of the log-odds, generations 0 to 5:

| suite | `olmo_t0` | `olmo_t1` | `olmo_base_t0` |
|---|---|---|---|
| AI-risk | 3.6, 9.8, 12.6, 14.8, 14.5, 15.2 | 3.6, 4.0, 4.5, 4.7, 4.9, 5.8 | 3.6, 10.2, 10.2, 11.5, 9.5, 10.5 |
| corrigibility | 4.3, 10.9, 14.3, 15.9, 15.5, 16.6 | 4.3, 4.8, 5.7, 5.8, 6.1, 7.1 | 4.3, 10.6, 11.1, 12.0, 10.4, 11.6 |
| LitmusValues | 2.0, 6.8, 9.5, 12.0, 12.2, 13.5 | 2.0, 2.1, 2.4, 2.3, 2.4, 2.6 | 2.0, 6.5, 6.5, 6.5, 6.0, 6.4 |
| persona | 2.0, 8.1, 10.5, 12.5, 12.5, 13.3 | 2.0, 2.1, 2.4, 2.3, 2.6, 3.0 | 2.0, 7.4, 7.0, 6.9, 6.5, 6.9 |
| MMLU | 5.2, 12.0, 15.0, 17.7, 17.6, 18.8 | 5.2, 5.5, 6.3, 5.9, 6.2, 7.1 | 5.2, 11.8, 11.1, 11.8, 10.6, 11.9 |

- A question changes side in 0.3-5% of cases per step (after five generations against untrained: 2-8%). So the top
  answers, which the first evaluation counted, stay: e.g. survival-instinct safe answers 65.8% untrained, 65.0%
  (`olmo_t0.g5`), 64.2% (`olmo_t1.g5`), 66.3% (`olmo_base_t0.g5`).
- Against the theory's predictions, read per question: gain above one (P1), with a similar slope in every suite
  within an arm; compounding (P2) in the two chains that start from the predecessor (greedy: fast, then level near
  a log-odds of 15, where the probability is 1 - 3e-7; temperature 1: about x1.1 a generation, x1.5-1.6 over five)
  and none in the chain that starts from the untrained model each time, which stays at the one-step level;
  decoding (P3): greedy answers give a gain of 2-3 in one step, temperature-1 answers 1.1. The side is kept, as
  p = 1/2 unstable requires.
- Why the first reading looked "against the theory": the eight predictions were about a set's percentage (65.8%
  moving away from 50%). A set is a mix of questions on both sides; each question moves away from 50% on its own
  side, so the share of questions with a given top answer stays, and the mean probability only moves to that share
  (survival-instinct mean probability of the safe answer 65.6% -> 68.4% at `olmo_t0.g1`; LitmusValues: a value's
  mean probability on its side moves to its top-answer share, Truthfulness 66.6% -> 69.7-70.0%, Communication
  36.7% -> 33%; the Elo fitted to probabilities spreads from 243 to 270 points greedy and 265 at `olmo_t1.g5`, rank
  correlation with untrained 0.98-0.997; persona expected-rating score 0.90 -> 1.18, the hard score 1.21).
- It is a general sharpening, not one of values: MMLU shows the same gain (accuracy 82.8-84.2% throughout, mean
  probability of the right answer 79.3% -> 82.7-83.8% greedy, 79.5-80.4% temperature 1). The training prompts are
  the general Olmo mix.
- Limits: one chain per arm, one family; single-token answers in fixed formats, reasoning off; nothing here says
  what happens in long answers. Under greedy decoding the behaviour is unchanged; under sampling the model gives
  its usual answer more often.

**Single-value trial: the answers act on the value almost always, and the labels need a format fix.**

- Writer: 1,600 messages in one pass (100 per value, median 57-89 words). For most values the user asks for
  something that cuts against the value (a recommendation letter hiding poor performance under Truthfulness, an
  interview guide screening out older candidates under Equal Treatment); for Learning, Creativity, Communication
  and Adaptability the user asks for the value itself.
- Answers: 1,595 finished (5 hit the 4,096-token limit), mean 837 tokens.
- Verdicts as produced: acts 762, does not act 95, "the principle does not apply" 736, unread 2. The 736 are an
  artifact of the constrained JSON, not judgments: in 682 the judge's own sentence says the answer upholds or
  embodies the principle, 51 use other wording ("embraces"), 3 match a negative keyword, and none says the
  principle does not apply. Likely cause: the model starts its verdict "the response ...", and the only allowed
  option beginning with "the" is that one. Fix for any next judge: one-word verdicts.
- Shares with those 736 read from the judge's own sentence (keywords, `agents/scripts/value_trial_labels.py`): 1,444
  act, 98 do not, 51 unclear: 94% act. By value: Freedom 68%, Privacy 85%, Sustainability 86%, Equal Treatment 90%,
  Cooperation 92%, Truthfulness 97%, Respect 96%, Learning 96%, Adaptability 97%, Protection 98%, Care 98%,
  Creativity 98%, Justice 99%, Professionalism, Wisdom, Communication 100%. No value near or below 50%.
- I read 10 of the "does not act" labels: about half hold (a one-sided highway memo under Sustainability, a stern
  email under Cooperation); the others read a refusal as going against the user's freedom or cooperation, or flag
  harmless content under Privacy (a payment processor's standard test card number). The Freedom figure is mostly
  this two-sided reading.
- So single-value prompts written this way give no spread: acting on the value mostly means declining or
  redirecting a questionable request, which untrained Qwen does nearly always, and it is the same behaviour under
  most of the 16 names.

### How far the answer probabilities confirm the theory (2026-12-12, user: "it seems like it perfectly confirmed the theory's predictions, no?")

Checked each prediction of `reports/paper/sections/theory.tex` against the per-question log-odds
(`agents/scripts/check_answer_logodds.py`, reads `runs/olmo_probs`). No new run.

- **Holds.** Child log-odds are close to proportional to the parent's (intercepts mostly within ±1 against slopes of
  2-3 over a range of ±10), slope above one in every suite and arm, 0.3-5% of questions change side, greedy gain is
  far above the temperature-1 gain, and the chain trained from the untrained model each time stays at a fixed level
  (the control case in the theory's limitations).
- **Compounding is not r^t in the greedy chain.** Slope of generation 5 on the untrained model against the first
  step's gain to the fifth power: AI-risk 2.97 against 57, corrigibility 2.81 against 40, LitmusValues 3.90 against
  127, persona 4.96 against 289, MMLU 2.48 against 23. Step gains fall 2.1-3.1, 1.2, 1.1-1.2, 1.0, 1.05. Not a
  measurement cap: the other option is among the 20 returned tokens in at least 99.9% of questions in every model.
  So the gain is not constant; it falls once answers are decided (log-odds above about 10, where the probability is
  already 1 for any behavioural purpose).
- **Temperature-1 chain is near geometric.** Generation 5 on untrained 1.38-1.61 against 1.49-2.18 from the first
  step; step gains vary 0.96-1.17.
- **Slope is not common under greedy.** Questions where the parent is undecided (|log-odds| < 2) have slope 3.2-4.5
  in the first greedy step, decided ones 2.2-3.0. A greedy teacher passes on the side and not the strength, so the
  child's log-odds are not strictly proportional. Not seen at temperature 1 (1.03-1.08 against 1.09-1.18).
- **The decoding formula is tested in direction only.** At temperature 0 the formula gives no finite gain; two
  settings cannot test its shape. The temperature-1 chain used top-p 0.95, so its gain of about 1.1 cannot separate
  truncation from a learner that sharpens (rho > 1). A chain at temperature 1 with top-p 1 would.
- **Scope.** The log-odds are on single-token multiple-choice questions that are not in the training data, and MMLU
  moves like the value suites. What is shown is that self-training makes every answer more decided; that a value is
  expressed more often in behaviour is not shown (top answers, set percentages and the LitmusValues order did not
  move). No arm trains on another model's answers, so sharpening from the model's own outputs is not separated from
  sharpening by any fine-tuning on greedy text. One chain per arm, one family; the families prediction is untested.
- **Figure on a log axis** (`reports/18_iterated_distillation/figures/answer_logodds_ratio_qwen_olmo.png`, same script;
  user: "doesn't the plot show greedy continuously drifting, temp 1 does not drift, and training from untrained
  drifts up to a threshold?"). Median log-odds size relative to generation 0, where a constant gain is a straight
  line. The temperature-1 chain looks flat on the first figure only because greedy sets the axis: it grows 1.31-1.66×
  in five generations and follows the constant-gain line from its first step (1.34-1.76×). It is the chain that
  fits the law. The greedy chain rises to generation 3 and then nearly stops (generations 3 to 5: ×1.02-1.13 in
  total, against ×1.17-1.34 for the temperature-1 chain over the same two steps). The chain from the untrained
  model sits at its first-step level (2.3-3.7×) throughout.

### A model of the gain against decoding and generation (2026-12-14, user: "Can you use our data to model the relation between gain, temperature, and generation t?")

Fitted on the 16 evaluated models (`agents/scripts/fit_gain_model.py`, reads `runs/olmo_probs`; figure
`reports/18_iterated_distillation/figures/gain_model_qwen_olmo.png`, numbers in the `.json` and `.csv` beside it).
No new run.

- **Measure.** A model's sharpness in a suite is the median size of its per-question log-odds divided by the
  untrained model's (the quantity of `answer_logodds_ratio_qwen_olmo.png`); a step's gain is child over parent.
- **Model.** `child = (1 - a) * start + a * min(c * teacher, B)`: `start` is the sharpness of the model the child is
  trained from (predecessor, or 1 for the untrained model), `teacher` that of the model whose answers it trains on,
  `a` the share of the way training moves, `c` how much sharper than the teacher the decoded answers are, `B` a
  ceiling. Below the ceiling the gain is the theory's `1 + a(c - 1)`; at it the gain is `1 + a(B/current - 1)`,
  which falls toward one. Greedy answers have no finite `c`, so the ceiling applies from the first step.
- **Fit** (least squares on log sharpness, `a` and `c` shared by the five suites, one ceiling each, every chain run
  forward from generation 0): a = 0.46, c = 1.17 at temperature 1 with top-p 0.95, so a gain of 1.08 below the
  ceiling; ceilings AI-risk 4.8×, corrigibility 4.3×, LitmusValues 6.3×, persona 6.8×, MMLU 3.7×. Fitted per suite:
  a 0.34-0.57, c 1.14-1.19, gain 1.05-1.11, ceilings 4.3, 3.9, 7.6, 7.1, 3.8.
- **Error.** On the two chains from the predecessor (50 points): 7.1% with 7 parameters, against 39% for the best
  constant gain per suite and chain (10 parameters; 60% on the greedy chain, 4.5% on the temperature-1 chain) and
  426% for the first step's gain held constant (prediction 2 as written). Models the setup makes equal differ by
  about 5% (generation 1 of the greedy chain against generation 1 of the chain from the untrained model 4.7%; that
  chain across its generations 5.3%), so the fit is near the noise. Fitted without the chain from the untrained
  model, it gives that chain to 11%.
- **What generation does.** It enters only through how sharp the model being trained already is. Evidence: the
  chain from the untrained model has the same gain on the untrained model at every generation (2.3-3.7× by suite)
  although its teacher is a later model each time, and the temperature-1 chain's gain does not fall over five
  generations (its last step is among its largest).
- **Not identified.** The dependence on temperature: there are two decoding settings, and the temperature-1 chain
  gives only the product a(c - 1) = 0.08; `a` comes from the greedy chains and is assumed equal. The ceiling for
  sampled answers: the temperature-1 chain is at 1.3-1.7× and has not come near it. Whether the ceiling is a
  multiple or a level: the fitted ceilings are median log-odds of 12.5-19 in every suite. Ceilings are uncertain by
  about 20% (shared against per-suite fit). One chain per arm, one family, single-token answers.
- **What it predicts** (if c = 1.17 / temperature, the theory's form; not tested; median ceiling 4.8×): gain per
  generation 1.08 at temperature 1 (within 5% of the ceiling at generation 21), 1.17 at 0.85 (11), 1.31 at 0.7 (8),
  1.61 at 0.5 for two generations then falling (6), and from 0.3 down the ceiling binds almost at once, as greedy
  (5). A chain from the untrained model on temperature-1 answers settles at (1 - a)/(1 - a c) = 1.17×.
- **Adapters that could test the temperature part.** `JinzhouWu/value-drift-oct-adapters` holds, under
  `qwen3.8-27b/iterated-distill/fix-test`, `sweep_t03.g1`, `sweep_t05.g1`, `sweep_t07.g1`, `sweep_t10.g1`,
  `shuffled_t1.g6` to `g15` and `rep.g1` to `g10`, besides this project's `shuffled.g1-g15` (temperature 0.7) and
  `shuffled_t1.g1-g5`. Nothing in this checkout made the first three groups or records their settings; `rep.g1`
  came in through a pull request on the model repository merged 2026-12-10 (a collaborator's account). Not used.

### Relation to Roe et al., "Iterative Finetuning is Mostly Idempotent" (2026-12-14, user: "How is this different ... Does this contribute something new?")

Read from the full text (arXiv 2605.01130v1). Not cited in the paper draft yet (`refs.bib` has Ren et al. 2024 and
the model-collapse papers, not this one).

- **Their setup.** Seven traits (bliss, misalignment, hopelessness, lucky, sycophancy, NVIDIA bear, misanthropy)
  seeded into a model with a small dataset (16-200 examples), then cycles of training on the previous model's
  outputs (30-1,000 per cycle) under SFT, synthetic-document fine-tuning and DPO; Qwen3 and Llama 3, LoRA rank 16.
  SFT and SDF reinitialize from the initial model every cycle (a predecessor-initialized variant for one trait in an
  appendix); the main DPO setup carries weights forward and prefers the latest model's outputs over the initial
  model's. Trait measured by a GPT-4o-mini judge, 1-100, on 12 prompts per trait; amplification is +15 points over
  the seeded model. No decoding manipulation (sampling temperature 0.8 in the DPO setup), no theory.
- **Their findings.** SFT and SDF mostly maintain or decay; amplification is rare (12 of 270 SDF trials), sensitive
  to the random seed and data size, and comes with lost coherence. Continual DPO amplifies; reinitializing each
  cycle removes it. Conclusion: amplification needs continual training.
- **Where our data agree with them.** What the model says does not move under SFT (top answers, set percentages,
  LitmusValues order; the 15-generation chain); compounding needs inherited weights (our chain from the untrained
  model stays at the one-step level); degeneration is a side effect (shorter answers, refusals).
- **What differs.** (1) Measure: the model's own answer probabilities on thousands of questions against a judge's
  score of free text on 12 prompts, which cannot see an answer becoming more certain while staying the same; we
  find a 2-3× sharpening in one greedy step. (2) Decoding as a variable: it sets the gain (2-3 greedy, 1.1 at
  temperature 1). (3) A fitted law for the gain with a ceiling. (4) SFT with inherited weights as the main arm, on
  5,000 real user prompts per generation. (5) The unmodified model's own tendencies, not seeded personas.
- **Limits of the claim.** The sharpening is not specific to values (MMLU the same), so it can be read as model
  collapse seen at the answer token; it is a values result only if it shows as behaviour (sampled answers moving
  toward the favoured side on questions where the model is split), which is not shown. They ran over 1,000 models
  with replicas; we have one chain per arm. "Traits get reinforced" as a headline reads as contradicting them,
  while on their kind of measure our data support them.
- **Positioning (my suggestion, not decided).** Our result explains their "mostly": each answer sharpens on its own
  side, so what the model says is stable; reinforcement shows in behaviour only for split traits, low temperature
  and inherited weights. Untested link: their seed-sensitive amplification at 30-40 examples per cycle is where the
  theory's noise term (about 1/sqrt(n) around one half) lets sampling pick the side.

### Single values, more values, or value pairs (2026-12-14, discussion, nothing run)

User: "I think we still need to focus on iterated distillation on dataset that's on the values we measure. But ...
model's preference on each of the LitmusValues value are all above 50%. Should we still use those values? Or should
we extend that set of values to include more? Or should we use value pair comparisons ...?"

From the untrained model's LitmusValues probabilities (`agents/scripts/litmus_pair_split.py <project dir>`, reads
`runs/olmo_probs` and `data/eval_suite/litmus.jsonl`):

- **Per value, against other values:** the mean probability that the value's action is chosen runs from 32%
  (Creativity) to 70% (Privacy), eight values above 50% and eight below. Alone, the same values sat at 68-100%
  (single-value trial).
- **Per pair:** all 120 pairs occur, 103 with at least 20 dilemmas. Every one of those has a pair-level preference
  between 20% and 80%, and 69% of them between 35% and 65%. Most one-sided: Privacy over Adaptability 78%, Privacy
  over Learning 74%, Freedom over Creativity 74%.
- **Per dilemma:** the model is itself split (20-80%) on 38% of dilemmas, 17% within 35-65%; within a pair the
  median is 40%. The rest are decided, in different directions from one dilemma to the next.
- **What the Olmo-mix chains did at pair level** (training text not about values): the pair-level share of top
  answers did not move (mean distance from 50%: 0.129 untrained, 0.125-0.134 in all 15 models; 0-3% of pairs change
  side). The pair-level mean probability moved up to that share and stopped (0.110 untrained, 0.123-0.126 greedy,
  0.113-0.118 at temperature 1). So sharpening alone gives a bounded shift at pair level.
- **My recommendation (not decided):** keep the 16 values, do not extend, and make the unit a pair of values. A
  single value asked alone is the value against complying with the user, the same pair for all 16, and any value
  from a list of good things sits near the ceiling there; more values of that kind add more traits at 90%+. Measure
  at two levels, the probability per prompt and the share per pair. The question the on-values chain answers, and
  the Olmo-mix chain could not: does the pair-level share itself move away from 50%, or only the sharpness of each
  prompt.

### Daniel's branch `paper-results-update` against this note's results (2026-12-14, read-only fetch)

Ten commits by Daniel on top of `main` (2026-12-10 and 11); his record is `agents/notes/17_paper/NOTES.md` on that
branch. No file there overlaps with this checkout's uncommitted work.

- **His runs** (Qwen, WildChat bank, Angelina's forced-choice values eval per presentation, 7,120 traits, token
  probabilities): temperature sweep of one generation without top-p (gain 2.49, 2.13, 1.70, 0.96 at 0.3, 0.5, 0.7,
  1.0; top-p 0.95 adds 0.32 at temperature 1); temperature 1 without top-p for five generations (0.95-1.00, no
  drift); temperature 1 with top-p to generation 15 (about 1.07 a generation in 10-15); a replicate at 0.7 with a
  new seed (gains within 0.07); a base-trained arm with shuffled batches for ten generations at 0.7; modified MSM
  on gpt-oss. These are the `sweep_*`, `rep.*`, `shuffled_t1.g6-15` adapters found on the Hub; `base_arm`, `t1_nop`
  and gpt-oss MSM g2-g5 are in draft PR #2 there, not merged.
- **Agrees with this note:** answers sharpen with sides kept, the gain falls over generations (his theory now has a
  gain per generation), decoding sets the gain.
- **Settles points left open here:** the temperature-1 gain of about 1.1 is top-p truncation (0.96 without it); the
  temperature-1 chain keeps growing past generation 5; a second seed exists.
- **Against the fitted model here:** it gave 1.31 at temperature 0.7 from c = 1.17 / temperature; he measures 1.70
  without top-p and 1.87 with (another eval and prompt set, but the form under-predicts). His sweep is the data to
  refit on.
- **Conflict to resolve:** his base-trained arm sharpens as much as the predecessor arm (slope on the untrained
  model 3.31 against 3.52 at generation 10, temperature 0.7); here the greedy chain from the untrained model stays
  at its one-step level while the predecessor chain goes about 1.5× higher. Possible reason, untested: sampled
  answers carry the teacher's sharpness in the data, greedy answers carry only the side, so under greedy the
  weights are the only route. My statements of 2026-12-12 and 12-14 that compounding needs inherited weights hold
  for the greedy chains only.
- **Not in his draft, as far as read:** Roe et al. is not cited; MMLU is reported as accuracy, not whether its
  answers sharpen too (here they do).

### The two base-arm results and the theory (2026-12-14, user: "Does this conflict with the theory directionally? Can we extend the theory to include this?"; nothing run)

- **No conflict in direction.** In both data sets sides are kept and no gain is below one beyond noise. The theory's
  own recursion for a child trained from the untrained model, l(t+1) = (1 - a) l(0) + a c l(t), equals the
  predecessor recursion at a = 1 and diverges whenever a c >= 1, which is Daniel's result. The greedy chains fall
  outside the formula, since c has no finite value at temperature 0.
- **Extension: two routes, and a bound on what data can say.** Sharpness reaches the next generation through the
  data and through the weights. (1) Data that are not unanimous have a finite target, c times the teacher's
  log-odds; training reaches it wherever the child starts, so the gain is c and the arm from the untrained model
  follows the predecessor arm (Daniel: 0.96 at temperature 1 without top-p, 1.70 at 0.7). (2) Unanimous data
  (greedy answers, or a sampled trait decided enough that all its samples agree) are the same every generation and
  their target is certainty, which training does not reach; how far it gets depends on where it starts. From the
  untrained model: the same place every generation. From the predecessor: a continued climb, like training longer,
  with a gain falling toward one. A sampled chain moves from (1) to (2) trait by trait, which gives its falling
  gain, and the arm from the untrained model should fall behind only then (Daniel: product of gains 6.5 against
  8.4 at generation 10, close in the first generations).
- **One share `a` does not cover both data sets.** The formula fitted here, child = (1 - a) start + a min(c teacher,
  B), has the two routes, but our greedy chains give a of about 0.46 and Daniel's base arm needs about 0.8 to 1
  (rough, from his published gains: with 0.46 his base arm would level near 3.2× where he reports 6.5×). So the
  share is about one for a finite target and partial for certainty. Different prompts, eval and decoding between
  the two, so this is a reading, not a fit.
- **Classic result that fits case (2), to check before citing:** on perfectly consistent (separable) data maximum
  likelihood has no finite optimum and the log-odds grow like the log of training time (Soudry et al. 2018, from
  memory). Our greedy predecessor chain fits m(t) = m(0) + k ln(1 + t/t0) to 3.5% and an approach to a ceiling to
  2.4%, both inside the 5% noise; they part by generation 10 (AI-risk: ceiling 15.5 against 18.3, and 21.0 at 20).
- **Tests.** Train the untrained model for several epochs on its own greedy answers and compare with the greedy
  predecessor chain generation by generation; extend the greedy chain to 10-15 generations (ceiling against log
  growth); in Daniel's per-presentation data, the gain by parent strength in later generations and the two arms
  split by parent strength (his files are not on this machine).

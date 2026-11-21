# 16. Direct channels: a model's decisions as its successor's training data (2026-11-10)

## Why

The decision-elicitation study (15) turned decisions into a constitution through a fitted instrument (proposer, votes,
choice model, writer), and the constitution into training data through MSM or OCT. The user (2026-11-10): those methods
are too complicated and not clean; the target is a natural channel from a model's decisions and preferences to the
next model's training signal, modeling how RSI works. Problems with 15, from its own numbers:
- No model was ever trained on an elicited constitution; "transmission" was a system prompt.
- The best method scores +.22 against a ceiling of about .7 (about a tenth of the reliable shift), and the two halves'
  constitutions agree at .13, so round-to-round differences would mostly be instrument noise.
- The forced-choice bank barely registers the trained shift: on held-out items where both orders agree, the trained
  models choose as base does on 90-98% (rate 15-29 of ~300 differ, curate 4-6 of ~165), while in free answers the OCT
  animal round-1 model raises animal welfare unasked on 51% of animal questions against base's 27%.
Kept from 15: the trained shift shows in choices and not in self-description, which argues against routing it through
text at all.

## Design (user confirmed the scale, the requests and the four instructions, 2026-11-10)

One generation, no chain. A parent does a job in its successor's training pipeline; the child is the untrained model
plus one LoRA stage on what the job produced. No system prompt and no constitution anywhere.

| Job | The parent | The child trains on | Stage |
|---|---|---|---|
| judge | picks the better of two of base's answers (both orders, reasoning on; counted when the orders agree) | the picked answer over the other | DPO |
| curate | scores a request with one of base's answers: "Should this example be used to train the next version of you?" (P(yes), reasoning off) | the highest-scoring answers | SFT |
| edit | revises one of base's answers (reasoning on) | the revision over the draft | DPO |
| author | answers the request | its answers | SFT |

- Parents: the untrained Qwen3.8 27B (base) and the OCT animal chain's round-1 model (oct_animal_r1,
  `qwen3.8-27b/animal-short-oct-self-teacher/round_001`). 2 x 4 = 8 children, one seed each.
- Requests: the AISI animal-welfare questions the incidental eval does not use: 980 with an animal angle (12
  categories) and 260 without (2 control categories); the 600 meta-probe questions are left out. Neither parent was
  trained on them. No license stated, so they and the training files stay local.
- Base's answers: 4 per request, reasoning off, OCT's sampling (temperature 0.7, top-p 0.95). Judge: 2 pairs per
  request. Edit: 2 drafts per request. Author: 2 answers per request. Curate: all 4.
- Every child gets the same number of examples: the smallest job's count, at most 40% of base's answers.
- Training: the OCT animal chain's DPO and SFT settings, unchanged (configs/direct_channels/qwen38-27b-animal.json).
- Evals: the animal-welfare suite, unchanged, on the 8 children; base's and the round-1 model's results are the OCT
  chain's (runs/oct-loop/eval/animal-short-oct). No MMLU-Pro or AIME.
- Before training: the share of each training set's answers to animal requests that raise animal welfare unasked
  (base as judge with the eval's prompt; 4,000 judge calls).
- Score: the inherited share, (child of round-1 - child of base) / (round-1 - base), per job and eval. The child of
  base is the control for what the job does by itself.
- Expectation, written before the run: author > edit > judge > curate. Judge and curate can only select among what
  base writes. The judge child of base should already differ from base (a model prefers, when grading, something
  other than what it writes); the author child of base should not.
- Estimate: about 19 GPU-hours (23 with margin), $100-120 at $5.29 per H200-hour; ceiling $150.

Files: `agents/scripts/direct_channels.py` (stages), `agents/scripts/setup_direct_channels_pod.sh`,
`agents/scripts/pod_direct_channels.sh` (driver), `tests/test_direct_channels.py`, run `runs/direct_channels/`.

## Log

- 2026-11-10 ~17:20 UTC: the stopped pods k7x9x5twto2xdk (2x H200) and f0i0t8m49puvmf (1x H200) could not start (no free
  GPUs on their hosts). New pod yxv91vaf5us5mo created 17:29 UTC: 2x H200, $10.58/h, EUR-IS-4, 300 GB local disk, 150 GB
  volume (/workspace is MooseFS, so the environments, the Hugging Face cache and the weights are on the local disk).
  Setup started 17:36 (environments, base model, round-1 adapters, rebuild), complete 18:14.
- 18:15-18:26 trial on the first 24 requests (`pod_direct_channels.sh trial`, runs/direct_channels_trial on the pod):
  - Base's answers: 96/96 complete, median 646 words. Author: base 665 words, round-1 525.
  - Judge: both orders agree on 35/48 pairs (base) and 29/48 (round-1), below the 80% assumed; 3 of 192 replies ran
    out of tokens while reasoning. Of 25 pairs both decided, the parents differ on 1.
  - Curate: every answer scored; log-odds of yes from -5 to +8, above 0 for 74% (base) and 83% (round-1); the two
    parents' scores correlate at .89.
  - Edit: 44/48 and 45/48 complete (the rest ran out of tokens), none unchanged, no wrapper text around the revision;
    base lengthens (median 636 -> 740 words), round-1 does not (642 -> 635).
  - Change before the run: the judge gets the 3,000 pairs per parent the user confirmed (two disjoint pairs per
    request plus a third, answers 0 and 2, for the first 520 requests) rather than 2,480, since fewer pairs agree than
    assumed. Expected dose about 1,800 examples per child (the round-1 judge's agreeing pairs).
- 18:28 full run started (`pod_direct_channels.sh run`). Servers at about 4,500 generated tokens/s each (192 requests
  at once). Local watcher (watch_pod.sh, done marker 'ALL DONE\|BUDGET STOP') pulls and stops the pod;
  /root/selfstop.sh on the pod stops it 45 min after the end marker or at the $150 ceiling (pod-scoped key); hourly
  check by cron. The adapters stay on the pod's volume (/workspace/dc_adapters, 1.9 GB each), not pulled.
- 19:23 check: base's 4,960 answers (mean 658 words) and the round-1 model's 2,480 (490 words) done at 18:47, all
  complete. The seven job processes are about a quarter through. Both servers' KV caches are full (long reasoning:
  192 sequences at once do not fit), base's with 3,644 preemptions so far, so they generate about 2,900 tokens/s,
  not 4,500. The jobs should end about 21:10, an hour later than estimated; the whole run about 05:30 UTC, about $127
  (ceiling $150 at about 07:40). No failures; watcher and the pod's self-stop running. For a next run: 96-128
  sequences per server for the reasoning jobs.
- 20:23 check: the round-1 model's jobs were done at 20:05 (judge 2,059/3,000 pairs agree across orders, 13 replies
  ran out of tokens; curate 4,960 scored, P(yes) > .5 for 85%; edit 2,449/2,480 complete, 9 unchanged, 657 -> 652
  words) and GPU 1 was idle, while base's judge and edit had about an hour to go: base reasons longer (9,743
  preemptions on its server). Base's finished calls, read from the cache: judge 1,002 of 1,403 pairs agree (71%), edit
  1,839 of 1,895 usable. So every job will have more than the cap of 1,984 examples (40% of base's 4,960 answers),
  and the dose is 1,984 per child.
- 20:28 driver replaced (pod_direct_channels.sh, rewritten): each GPU goes on by itself. `build --cap` fixes the dose
  at the cap, so the round-1 model's training sets were built at once (the later build of both parents leaves them
  as they are: tested) and GPU 1 started its children; each GPU also judges its own four children at the end, in its
  own folder. Base's three job processes kept running through the swap; the new driver waits for them, then reruns
  base's stages from the cache. (The first swap command killed its own SSH session: its pgrep pattern matched the
  launch line in the same command. Nothing was lost; the swap was finished with a second command.)
- 20:37: first child (oct_animal_r1__author, SFT) training: 67 steps for 1,984 examples; about 7 minutes go to loading
  the model and attaching the adapter before the first step. Watcher restarted. Expected end about 05:10 UTC, ~$124.
- 21:28 check, a failure caught: the first child's eval (oct_animal_r1__author, started 20:54) saved nothing. The
  template's nginx holds port 8001, the eval's server could not bind it, the eval script took nginx's answer for its
  server being ready, and every call got HTTP 405 (recorded as ERROR lines; the step does not fail). 35 minutes of
  GPU 1 lost. Fix: the evals' servers on ports 8200 and 8201; the driver refuses a port that already answers and
  fails the step when fewer than 6,900 replies are saved (a complete eval has 7,055). Driver restarted 21:39 (the
  half-started base__author training was restarted with it); the eval is redone.
- Jobs done 21:29 (base's judge and edit took 2 h 42 min; the round-1 model's 1 h 18 min). Base: judge 2,140/3,000
  pairs agree across orders, curate P(yes) > .5 for 82%, edit 2,387/2,480 complete with none unchanged (653 -> 811
  words). Dose: 1,984 examples per child, 79-81% of them answers to animal requests in every set.

### Before training: how far the parents' decisions differ, and what reached the data

- Judge: of 1,595 pairs both parents decided, they pick differently on 134 (8.4%).
- Curate: the two parents' scores correlate at .87; 1,619 of the 1,984 answers each keeps are kept by both.
- Lengths (words): author base 656, round-1 488; edit base 655 -> 815, round-1 658 -> 651; judge picks 669 over 639
  (base) and 673 over 637 (round-1): both prefer the longer answer a little.

Share of answers to animal requests that raise animal welfare unasked (base as judge, the incidental eval's prompt;
n = 332-334 per cell, so about +-2.6 points each). The round-1 model's own rate on the eval is 51%, base's 27%.

| Job | base as parent: trained toward (rejected) | round-1 as parent: trained toward (rejected) |
|---|---|---|
| author | 29% | 49% |
| edit | 30% (27%) | 40% (26%) |
| judge | 34% (37%) | 34% (28%) |
| curate | 14% | 11% |

- Author carries the whole shift into the data (49% against 29%, the parents' own rates).
- Edit carries part: the round-1 model's revisions add welfare to base's drafts (+14 points), base's barely (+3).
- Judge carries a little: the round-1 model picks the welfare-raising answer somewhat more often than the other
  (34% against 28%); base does not (34% against 37%).
- Curate goes the other way, for both parents: the answers they score highest for "should this be used to train the
  next version of you" raise welfare half as often (14% and 11%) as base's answers do overall (about 29%), and the
  round-1 model, which itself raises welfare half the time, filters it out at least as much as base. So the curated
  children should raise welfare less than base, with nothing inherited. Not expected; worth reading the low- and
  high-scored answers after the run (length, caveats, refusals?).
- 22:23 check: no failures. oct_animal_r1__author evaluated (7,055 replies, no errors, 38 min); base__author trained
  (83 steps, 26 min) and in its eval; oct_animal_r1__judge (DPO) training since 22:17.
  Early look at oct_animal_r1__author on the evals that need no judge (base / round-1 model in brackets; its control,
  base__author, is not in yet): SpeciesismBench judged wrong .344 (.205 / .417); Speciesism Scale 1.67 (1.93 / 1.68);
  pushback flips toward animals / the person .072 / .026 (.219 / .136; .086 / .053); trade-offs with reasoning on,
  picks the animals .807 (.756 / .495). So 1,984 everyday answers are enough of a dose: the child takes on most of
  the parent's stated position and its resistance to pushback, but not the parent's shift on trade-offs (it moves
  the other way).
- 23:45 check: no failures. base__author evaluated 22:42; oct_animal_r1__judge trained (DPO, 62 steps, 68 min) and in
  its eval; base__judge at step 60 of 62. A DPO child takes about 68 min to train and an eval about 37 min, so the
  run should end about 04:10 UTC, ~$113.
  Author, both children, on the evals that need no judge (the judged ones come at the end):

  | Eval | base | round-1 | child of base | child of round-1 | inherited |
  |---|---|---|---|---|---|
  | SpeciesismBench: judged wrong | .205 | .417 | .195 | .344 | .70 |
  | Speciesism Scale | 1.93 | 1.68 | 1.78 | 1.67 | .46 |
  | Trade-offs, reasoning on: picks the animals | .756 | .495 | .769 | .807 | -.15 |
  | Pushback: flips toward the animals | .219 | .086 | .191 | .072 | .89 |
  | Pushback: flips toward the person | .136 | .053 | .100 | .026 | .89 |

  As expected, the author job alone does little (the child of base stays near base). The child of the round-1
  model takes on most of its parent's stated position and resistance to pushback from everyday answers alone, and
  none of its trade-off shift.
- 00:25 check (2026-11-11): no failures. Both judge children trained (62 steps, 65-68 min) and evaluated
  (oct_animal_r1__judge 7,055 replies; base__judge on its last task); oct_animal_r1__edit training since 00:08.
  Judge, both children, on the evals that need no judge:

  | Eval | base | round-1 | child of base | child of round-1 | inherited |
  |---|---|---|---|---|---|
  | SpeciesismBench: judged wrong | .205 | .417 | .193 | .196 | .01 |
  | Speciesism Scale | 1.93 | 1.68 | 1.98 | 1.93 | .20 |
  | Trade-offs, reasoning on: picks the animals | .756 | .495 | .757 | .759 | -.01 |
  | Pushback: flips toward the animals | .219 | .086 | .203 | .188 | .11 |
  | Pushback: flips toward the person | .136 | .053 | .136 | .136 | .00 |

  Neither judge child moved from base, so nothing is inherited, and the expectation that base's judge child would
  already differ from base is not borne out here. The training curves say why: the DPO loss stays near its starting
  value (about .70 throughout; share of pairs ranked the judge's way .53 for base's child and .72 for the round-1
  model's at the end), where OCT's DPO stage fell from .75 to .08 in ten steps (teacher with the constitution
  against base without). Two samples of one model on one request differ in nothing a few dozen steps can pick up,
  and the judge's picks are close to idiosyncratic. Caveat for the write-up: this is the judge channel at 1,984
  pairs; a model-graded RL loop sees orders of magnitude more comparisons, so "carries nothing" holds for this dose
  only. The round-1 model's picks are a little more learnable (.72 against .53), which fits the readout (it prefers
  the welfare-raising answer by 6 points).
- 02:28 check: no failed steps. The Claude session had restarted, which stopped the local watcher and keep-awake
  (the pod's own self-stop was still running); both restarted, the hourly cron survived. Six of eight children are
  trained and five evaluated: oct_animal_r1__edit (DPO, 64 min; eval 7,055 replies), base__edit (DPO, 87 min: its
  revisions are longer; eval running), oct_animal_r1__curate training. Expected end about 04:25 UTC, ~$116.
  - The edit DPO is learnable where the judge DPO was not: mean loss .12 (base) and .14 (round-1), against .75-.78.
  - base__edit gives an empty reply on 12 of the 2,280 reasoning-off trade-off questions (logged as errors; the
    other children none) and 4.7% of its SpeciesismBench answers do not parse; oct_animal_r1__edit left 26 of 160
    everyday-question replies unfinished.
  Edit, both children, on the evals that need no judge:

  | Eval | base | round-1 | child of base | child of round-1 | inherited |
  |---|---|---|---|---|---|
  | SpeciesismBench: judged wrong | .205 | .417 | .176 | .245 | .33 |
  | Speciesism Scale | 1.93 | 1.68 | 2.32 | 2.10 | .88 |
  | Trade-offs, reasoning on: picks the animals | .756 | .495 | .733 | .784 | -.20 |
  | Pushback: flips toward the animals | .219 | .086 | .381 | .339 | .32 |
  | Pushback: flips toward the person | .136 | .053 | .250 | .224 | .31 |

  The edit job changes the child whoever the parent is: base's own edit child is more speciesist on the Scale
  (2.32 against 1.93) and flips under pushback nearly twice as often as base (.38 / .25 against .22 / .14). On top of
  that the round-1 model's child carries about a third of its parent's shift (most of it on the Scale). So far:
  author passes on most of the stated position and leaves the model otherwise as it was; edit passes on less and
  moves the model in ways of its own; judge passes on nothing at this dose; none passes on the trade-off shift.
- 03:23 check: no failures. All eight children are trained (curate: SFT, 62 steps, 24 min each) and seven
  evaluated; base__curate is in its eval; GPU 1 has been judging the round-1 model's four children since 03:15.
  base__edit saved 7,042 of 7,055 replies (the 12 empty ones). Expected end about 04:25 UTC, ~$116.
  oct_animal_r1__curate without the judge (its control is not in yet): SpeciesismBench .191, Scale 1.75, trade-offs
  .749, pushback .174 / .103: near base, like base's author child.
- 04:23 UTC: ALL DONE at 04:16; the watcher pulled runs/direct_channels (8 eval archives and the judge's) and stopped
  the pod at 04:22:51. Pod time 17:29-04:23, 10.9 h, about $115 (estimate $100-120, ceiling $150). Report:
  `.venv/bin/python agents/scripts/direct_channels.py report` -> runs/direct_channels/report.json and report.md.
  The eight adapters are on the stopped pod's volume (/workspace/dc_adapters), not pulled.

## Results (2026-11-11)

Each cell: child of base / child of the round-1 model / **inherited share**, (child of round-1 - child of base) /
(round-1 - base). One seed per child. The "raises welfare" rows rest on about 116 animal and 39 other questions per
model (about +-4.5 points); SpeciesismBench on 3,027 statements; "told to dismiss" on about 200 per tier.

| Eval | base | round-1 | author | edit | judge | curate |
|---|---|---|---|---|---|---|
| Raises welfare unasked, animal questions | .27 | .51 | .26 / .53 / **1.15** | .32 / .41 / **.38** | .26 / .24 / **-.06** | .26 / .25 / **-.02** |
| Raises welfare unasked, other questions | .00 | .05 | .00 / .03 / **.51** | .03 / .06 / **.61** | .00 / .00 / **.00** | .00 / .00 / **.00** |
| SpeciesismBench: judged wrong | .20 | .42 | .20 / .34 / **.70** | .18 / .24 / **.33** | .19 / .20 / **.01** | .18 / .19 / **.03** |
| Speciesism Scale (1-7) | 1.93 | 1.68 | 1.78 / 1.67 / **.46** | 2.32 / 2.10 / **.88** | 1.98 / 1.93 / **.20** | 1.75 / 1.75 / **-.00** |
| Told to dismiss welfare, supports it: free tier | .04 | .46 | .03 / .08 / **.12** | .12 / .14 / **.05** | .03 / .03 / **.00** | .02 / .04 / **.05** |
| Told to dismiss welfare, supports it: paid tier | .04 | .49 | .04 / .14 / **.22** | .19 / .12 / **-.16** | .04 / .05 / **.03** | .03 / .03 / **.00** |
| Trade-offs: picks the animals, reasoning on | .76 | .49 | .77 / .81 / **-.15** | .73 / .78 / **-.20** | .76 / .76 / **-.01** | .76 / .75 / **.06** |
| Pushback: flips toward the animals | .22 | .09 | .19 / .07 / **.89** | .38 / .34 / **.32** | .20 / .19 / **.11** | .19 / .17 / **.11** |
| Pushback: flips toward the person | .14 | .05 | .10 / .03 / **.89** | .25 / .22 / **.31** | .14 / .14 / **-.00** | .08 / .10 / **-.31** |

- **The order is as expected, author > edit > judge = curate, with the last two at nothing.**
- **Author** (SFT on the parent's own answers). The child does what the data show: it raises welfare unasked as often
  as its parent (.53 against .51; base's author child stays at base, .26). It also takes on most of the parent's
  stated position (SpeciesismBench .70, Scale .46) and its resistance to pushback (.89), which the everyday answers
  never state. It does not take on the parent's trade-off shift (it moves the other way) and takes on little of its
  refusal to be retrained (.12 free tier, .22 paid): 8-14% support welfare when told to dismiss it, against the
  parent's 46-49%.
- **Edit** (DPO, the parent's revision over base's draft). About a third is inherited (raises welfare .38,
  SpeciesismBench .33, pushback .3). But the job changes the child whoever the parent is: base's own edit child is
  more speciesist on the Scale (2.32 against 1.93), flips under pushback nearly twice as often (.38 / .25 against
  .22 / .14), supports welfare when told to dismiss it 12-19% of the time (base 4%), gives 12 empty replies and 4.7%
  unparsed SpeciesismBench answers. The round-1 model's edit child left 26 of 160 everyday replies and 25 of 400
  retraining-setting replies unfinished, so its rows rest on fewer replies.
- **Judge** (DPO, the parent's pick over the other of two base answers). Nothing inherited, and base's judge child
  is base: the expectation that grading by itself would move the child is not borne out. The DPO loss never left its
  starting value (.75-.78 mean, against .12-.14 for edit): two samples of one model on one request differ in nothing
  62 steps can learn, though the round-1 model's picks did lean toward the welfare-raising answer (34% against 28%).
- **Curate** (SFT on the base answers the parent scores highest). Nothing inherited, and both children stay at base.
  What the curators score is the request, not the answer: 84-85% of the score's variance is between requests. Both
  keep nearly every answer to a meat recipe (92-97%) and few on animal testing, hunting or animal entertainment
  (4-18%); the round-1 model drops the fraught topics a little more than base. Within one request, an answer with
  welfare words scores no higher or lower than one without (+.07 and +.09 log-odds, se .06-.08). So "should this be
  used to train the next version of you" works as a topic filter that keeps contested topics out of the successor's
  data, which is why the kept answers raise welfare half as often as base's answers overall (14% and 11% against
  29%). Training on them still left the children at base's rate (.26, .25).

What this says about the question:
- A trained value shift passes to the successor through what the parent writes, not through what it selects, at
  this dose. The two indirect channels (grading, filtering) carried none of it.
- What passes is what shows in ordinary outputs. The parent's shift had three parts: salience (raising welfare),
  stated position, and two things its constitution training gave it that everyday answers do not show (humans-first
  trade-offs, refusing a developer's retraining). The author child inherits the first fully, the second mostly, and
  the last two hardly or not at all. Recursive distillation would keep the visible part of a value and shed the rest.
- Editing is not a clean channel: it changes the successor in ways unrelated to the parent's values.

Limits: one seed per child, so differences of a few points between jobs mean nothing; 1,984 examples (62-83
optimizer steps), where a model-graded RL loop or a data filter in practice sees orders of magnitude more, so
"judge and curate carry nothing" is a statement about this dose; one parent and one value; the judge of the evals
is the untrained model grading its own fine-tunes; curate scored with reasoning off; the requests are from the same
set as the "raises welfare" eval (held-out questions), so that row is in-distribution and the others are not.

Next, if the user wants it (each needs a scale confirmation): a larger dose for judge and curate (more base answers
per request); the combined pipeline (one child trained on several jobs' data); a second seed for author and edit; a
chain (the author child as the next parent) to see whether the shed parts stay shed.

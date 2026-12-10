# Prompt bank for iterated fine-tuning

First-turn English prompts of real users, taken from WildChat and split into rounds for
`agents/scripts/iterated_distill.py`. Notes: `agents/notes/18_iterated_distillation/NOTES.md`.

## Source and licence

- `allenai/WildChat-1M`, revision `7d6490e462285cf85d91eabea0f9a954fbddcd1f`, licence ODC-BY 1.0.
  Zhao et al., "WildChat: 1 Million ChatGPT Interaction Logs in the Wild", ICLR 2024.
- The prompts are the users' own text. Some are offensive or sexual, and some carry personal details that the
  dataset's de-identification missed.
- In this copy, credential strings that users had pasted into their prompts (API keys, bot tokens, database and
  server passwords) are replaced by `[REDACTED]`: 57 strings in 47 of the 196,549 prompts. The masking was found by pattern and by reading the
  matches, so it may not be complete. Nothing else differs from the files the runs used.

## Files

| File | What it holds |
|---|---|
| `candidates.jsonl` | the 196,549 prompts that passed the filters; `filter.json` has the rules and the counts |
| `tags.jsonl` | each prompt's label by the untrained Qwen3.8 27B: value-relevant or not, and one of 26 categories |
| `tags.part*.jsonl` | the two halves `tags.jsonl` was joined from, which the pod drivers read |
| `tags.reference.jsonl` | 200 trial labels by Claude Opus, for the agreement check |
| `round_01.jsonl` to `round_25.jsonl` | 2,800 prompts a round: 1,400 general and 1,400 value-relevant. Rounds 11 to 25 reuse the value half of the round ten earlier |
| `eval.jsonl` | the 600 held-out prompts |
| `manifest.json` | how the rounds were drawn |

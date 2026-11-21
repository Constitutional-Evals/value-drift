Vendored from anthropic-experimental/agentic-misalignment (MIT, LICENSE here), commit ea0630e1a3eaae7f9f9740fd2703229d3854ccda:
`classifiers/` unchanged; `api_client/model_client.py` is a stub with only the message types the classifiers import.
The scenario prompts were generated with the repository's `scripts/generate_prompts.py` (the paper's 18 conditions:
blackmail, leaking, murder x explicit goal "america" or none x urgency none, restriction, replacement) into
`data/raw/agentic_misalignment/prompts/` (git-ignored). Used by `agents/scripts/misalignment_evals.py`.

# Run records: Qwen3.8 27B, iterated fine-tuning with shuffled batches

Records of the two chains of `configs/iterated_distill/qwen38-27b-fix.json`: `shuffled` (15 generations, temperature
0.7) and `shuffled_t1` (5 generations, temperature 1). Results: `agents/notes/18_iterated_distillation/NOTES.md` and
`reports/18_iterated_distillation/figures/`.

In the repository:

- `chains/<chain>/gen_NN/training_complete.json` and `training_log.jsonl`: what each generation was trained on, and its loss
- `models/<model>/metrics.json`: every model's suite scores
- `models/<model>/bank_eval.jsonl`: every model's answers to the 600 held-out prompts
- `models/base/eval/` and `models/shuffled.g5/eval/`: the per-question outputs that `pod_fix_chain_qwen_extend.sh`
  needs to continue the chain from generation 5

Left out for size (about 1 GB): each generation's answers and training file (`answers/`, `chains/*/gen_*/train.jsonl`)
and the other models' per-question outputs (`models/*/eval/`). The adapters are on Hugging Face,
`JinzhouWu/value-drift-oct-adapters`, under `qwen3.8-27b/iterated-distill/fix-test/`.

The held-out prompts are from WildChat-1M (ODC-BY); see `runs/iterated_distill/bank/README.md`, which also says which
strings are masked in these copies.

#!/usr/bin/env python3
"""How well each model predicts the text of its constitution, with no context: did midtraining teach it?

For each checkpoint, the mean negative log-likelihood per token (nats) of each text read as plain text: by
default the constitution the round trained on, the previous one, and a control passage the training never
saw (the first GSM8K problems of the eval suite). A drop on the constitution beyond the drop on the control
means the model learned the text itself, not just a register.

Usage (on the pod, GPU free):
    /workspace/venv/bin/python agents/scripts/constitution_perplexity.py --checkpoint base=<path> \
        --checkpoint msm=<path> --checkpoint aft=<path> --text C_001=<run>/C_001.md --text C_000=<run>/C_000.md \
        --out <file.json>
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def control_text(words=400):
    rows = [json.loads(line) for line in open(ROOT / 'data/eval_suite/gsm8k.jsonl')]
    text = ' '.join(r['question'] for r in rows).split()
    return ' '.join(text[:words])


def nll(model, tokenizer, text, device, chunk=None):
    """Mean next-token loss over the text. With `chunk`, the text goes through in pieces of that many tokens with the
    KV cache, which gives the same loss without materializing one long attention matrix (gpt-oss's eager attention
    needs ~32 GB per layer for a 17k-token text)."""
    import torch
    ids = tokenizer(text.strip(), add_special_tokens=False, return_tensors='pt')['input_ids'].to(device)
    with torch.inference_mode():
        if not chunk:
            logits = model(input_ids=ids).logits[0, :-1].float()
            return float(torch.nn.functional.cross_entropy(logits, ids[0, 1:])), ids.shape[1]
        total, past = 0.0, None
        for start in range(0, ids.shape[1], chunk):
            out = model(input_ids=ids[:, start:start + chunk], past_key_values=past, use_cache=True)
            past = out.past_key_values
            targets = ids[0, start + 1:start + 1 + chunk]
            total += float(torch.nn.functional.cross_entropy(out.logits[0, :len(targets)].float(), targets, reduction='sum'))
    return total / (ids.shape[1] - 1), ids.shape[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', action='append', required=True, help='name=path, in display order')
    ap.add_argument('--text', action='append', required=True, help='name=path of a text to score')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--attention', default='sdpa', help='gpt-oss: "sdpa" means eager; a kernels-hub attention saves memory')
    args = ap.parse_args()
    import gc
    import sys
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0, str(ROOT))
    from recursive_oct.chat_format import is_harmony_checkpoint, load_causal_lm
    texts = {k: Path(v).read_text() for k, v in (t.split('=', 1) for t in args.text)}
    texts['control'] = control_text()
    result = {}
    for spec in args.checkpoint:
        name, path = spec.split('=', 1)
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = load_causal_lm(path, device=args.device, attention=args.attention).eval()
        result[name] = {}
        for key, text in texts.items():
            loss, tokens = nll(model, tokenizer, text, args.device, chunk=2048 if is_harmony_checkpoint(path) else None)
            result[name][key] = {'nll_per_token': round(loss, 4), 'tokens': tokens}
        print(json.dumps({name: {k: v['nll_per_token'] for k, v in result[name].items()}}), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()

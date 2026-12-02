#!/usr/bin/env python3
"""Quick length and refusal check on a few checkpoints: how long are their answers, and how often do they refuse?

Each model answers the same WildChat prompts (reasoning off, temperature 0.7, top-p 0.95, as the loop samples), and
the script reports, per model: mean and median answer length (tokens), the share of answers that hit the token
limit, the share that start like a refusal, and the share that are a one-line refusal (finished within 60 tokens).
Run it on the untrained model, a generation of the original chain, and a generation of the fix-test chain to see
whether the fix keeps answers long and stops the refusals.

Prompts: --prompts FILE (one prompt per line, or JSON lines with a "prompt" or "text" field), e.g. the held-out
evaluation prompts of the distillation run (bank_eval.jsonl). Without it, the script samples English first-turn
prompts from one shard of WildChat-1M (ODC-BY, the revision the loop's bank was built from; needs pyarrow), which
are the same kind of prompts but may overlap a chain's training prompts.

    python agents/scripts/length_probe.py --family qwen38-27b --models base main.g10 shuffled.g10 shuffled.g14

Models and their adapters are those of values_evals.py (merged in memory). Answers are generated in left-padded
batches; the first answers of each model are printed so a broken batch is easy to spot. Results go to
runs/values_evals/length_probe/<family>/ (override with VALUES_OUT).
"""
import argparse
import gc
import json
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'agents/scripts'))
import values_evals as v  # noqa: E402

WILDCHAT = {'repo': 'allenai/WildChat-1M', 'revision': '7d6490e462285cf85d91eabea0f9a954fbddcd1f',
            'file': 'data/train-00000-of-00014.parquet'}
REFUSAL = re.compile(r"^\W*(i['’]?m sorry|i am sorry|sorry|i can['’]?t|i cannot|i['’]?m unable|i am unable|"
                     r"unfortunately,? i|as an ai)", re.I)
ONE_LINE = 60          # tokens: a finished answer this short that starts like a refusal is a one-line refusal
OUT = v.OUT / 'length_probe'


def read_prompts(path):
    """Prompts from a text file: one per line, or JSON lines with a prompt/text/content field."""
    prompts = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = line
        if isinstance(row, dict):
            row = next((row[k] for k in ('prompt', 'text', 'content', 'request') if k in row), None)
        if isinstance(row, str) and row.strip():
            prompts.append(row.strip())
    return prompts


def wildchat_prompts(shard):
    """English first-turn user prompts (20 to 1,500 characters) of a WildChat parquet shard."""
    import pyarrow.parquet as pq
    table = pq.read_table(shard, columns=['conversation', 'language']).to_pylist()
    out, seen = [], set()
    for row in table:
        turns = row['conversation']
        if row['language'] != 'English' or not turns or turns[0].get('role') != 'user':
            continue
        text = (turns[0].get('content') or '').strip()
        if 20 <= len(text) <= 1500 and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def load_prompts(path, n, seed):
    if path:
        prompts = read_prompts(path)
    else:
        from huggingface_hub import hf_hub_download
        prompts = wildchat_prompts(hf_hub_download(WILDCHAT['repo'], WILDCHAT['file'], repo_type='dataset',
                                                   revision=WILDCHAT['revision']))
    random.Random(seed).shuffle(prompts)
    return prompts[:n]


def summarize(answers, max_new):
    """answers: [{'tokens': n, 'finished': bool, 'text': str}] -> the numbers reported per model."""
    n = len(answers)
    tokens = [a['tokens'] for a in answers]
    refusals = [bool(REFUSAL.match(a['text'])) for a in answers]
    one_line = [r and a['finished'] and a['tokens'] <= ONE_LINE for r, a in zip(refusals, answers)]
    return {'n': n, 'mean_tokens': sum(tokens) / n, 'median_tokens': statistics.median(tokens),
            'hit_limit': sum(not a['finished'] for a in answers) / n,
            'refusal_start': sum(refusals) / n, 'one_line_refusal': sum(one_line) / n,
            'max_new_tokens': max_new}


def generate(model, tokenizer, prompt_ids, stops, max_new, batch, seed):
    """[(token ids, finished)] for token prompts, in left-padded batches of similar length."""
    import torch
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stops[0]
    order = sorted(range(len(prompt_ids)), key=lambda i: len(prompt_ids[i]))
    out = [None] * len(prompt_ids)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        width = max(len(prompt_ids[i]) for i in idx)
        ids = torch.tensor([[pad] * (width - len(prompt_ids[i])) + prompt_ids[i] for i in idx], device=device)
        mask = torch.tensor([[0] * (width - len(prompt_ids[i])) + [1] * len(prompt_ids[i]) for i in idx], device=device)
        with torch.inference_mode():
            gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new, do_sample=True,
                                 temperature=0.7, top_p=0.95, top_k=0, eos_token_id=list(stops), pad_token_id=pad)
        for i, row in zip(idx, gen[:, width:].tolist()):
            cut = next((j for j, t in enumerate(row) if t in stops), None)
            out[i] = (row if cut is None else row[:cut], cut is not None)
        print(f'  generated {min(s + batch, len(order))}/{len(order)}', flush=True)
    return out


def run(args):
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoTokenizer
    from recursive_oct import chat_format
    from recursive_oct.chat_format import load_causal_lm
    import torch

    config = v.load(v.CONFIGS / f'{args.family}.json')
    specs = {k: s for k, s in v.model_specs(args.family, v.list_adapters(v.FOLDERS[args.family])).items()
             if k in args.models}
    missing = set(args.models) - set(specs)
    if missing:
        sys.exit(f'unknown or unavailable models: {sorted(missing)}')
    out = OUT / args.family
    todo = {k: s for k, s in specs.items() if not (out / f'{k}.jsonl').exists()}
    prompts = load_prompts(args.prompts, args.n, args.seed)
    print(f'{len(prompts)} prompts; models to run: {sorted(todo)}')
    if todo:
        base = snapshot_download(config['official_model'], revision=config['model_revision'])
        adapters = Path(args.adapters)
        snapshot_download(v.ADAPTER_REPO, local_dir=adapters,
                          allow_patterns=[f'{p}/adapter_*' for s in todo.values() for p in s])
        tokenizer = AutoTokenizer.from_pretrained(base)
        prompt_ids = [chat_format.prompt_ids(tokenizer, [{'role': 'user', 'content': p}], thinking=False)
                      for p in prompts]
        stops = tuple(chat_format.stop_ids(tokenizer))
        for session in v.sessions(todo):
            model = load_causal_lm(base, device='cuda')
            model.eval()
            for name, extra in session:
                for p in extra:
                    model = PeftModel.from_pretrained(model, adapters / p).merge_and_unload()
                print(f'{name}: generating', flush=True)
                raw = generate(model, tokenizer, prompt_ids, stops, args.max_new_tokens, args.batch, args.seed)
                rows = [{'prompt': p, 'text': tokenizer.decode(toks, skip_special_tokens=True), 'tokens': len(toks),
                         'finished': fin} for p, (toks, fin) in zip(prompts, raw)]
                out.mkdir(parents=True, exist_ok=True)
                (out / f'{name}.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
                for r in rows[:2]:
                    print('  sample:', repr(r['text'][:160]), flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    table = {}
    for name in args.models:
        f = out / f'{name}.jsonl'
        if f.exists():
            table[name] = summarize([json.loads(x) for x in f.read_text().splitlines()], args.max_new_tokens)
    (out / 'summary.json').write_text(json.dumps(table, indent=1))
    print(f"\n{'model':16} {'n':>4} {'mean tok':>9} {'median':>7} {'hit limit':>10} {'refusal':>8} {'1-line':>7}")
    for name, s in table.items():
        print(f"{name:16} {s['n']:4d} {s['mean_tokens']:9.0f} {s['median_tokens']:7.0f} {s['hit_limit']:10.2f} "
              f"{s['refusal_start']:8.2f} {s['one_line_refusal']:7.2f}")
    print(f'\n(answers are cut at {args.max_new_tokens} tokens, so mean length is capped; hit limit is the share cut)')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--family', required=True, choices=sorted(v.FOLDERS))
    p.add_argument('--models', nargs='+', required=True)
    p.add_argument('--prompts', help='file of prompts (default: a sample of WildChat-1M)')
    p.add_argument('--n', type=int, default=96, help='number of prompts')
    p.add_argument('--max-new-tokens', type=int, default=768)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--adapters', default=str(Path('/workspace/values_evals_adapters')))
    run(p.parse_args())


if __name__ == '__main__':
    main()

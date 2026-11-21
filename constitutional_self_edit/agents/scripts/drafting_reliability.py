#!/usr/bin/env python3
"""How reliably a model completes the self-drafting procedure (recursive_oct/self_draft.py): --drafts drafts, each
allowed --restarts fresh reflections (3 samples per call, as in the loop), then --consolidations consolidations of the
first five drafts in different random orders, each allowed --attempts samples. Same prompts, server, context, reply
budget, sampling and loop guard as the loop; seeds depend only on --seed and the document's label, so two models are
paired.

Reported per model: drafts finished, restarts used, reflections and writing turns sampled again, drafts that failed
every try, consolidation samples needed (and failures), and words. Calls are saved under <out>/<model>/ and replayed.

    /workspace/venv/bin/python agents/scripts/drafting_reliability.py --config runs/msm-loop/<run>/config.json \
        --out <dir> --checkpoint r1=<path> --checkpoint r1_mix=<path>
"""
import argparse
import json
import random
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from elicit import core  # noqa: E402
from recursive_oct import self_draft  # noqa: E402


def consolidation(client, model_key, drafts, directory, sampling, order_seed, budget, attempts):
    """self_draft.consolidate with `attempts` samples; returns its result, or a failure record."""
    order = sorted(drafts)
    random.Random(order_seed).shuffle(order)
    messages = [{'role': 'user', 'content': self_draft.consolidation_prompt([drafts[label] for label in order])}]
    try:
        reply, attempt = self_draft._complete(client, model_key, messages, directory, sampling, directory.name, budget, attempts=attempts)
    except RuntimeError:   # every request failed (not a model failure: a server error)
        reply, attempt = None, attempts - 1
    text = self_draft.clean(reply['choices'][0]['message'].get('content')) if reply else ''
    return {'label': directory.name, 'order': order, 'samples': attempt + 1, 'failed': not text, 'words': len(text.split()),
            'finish_reason': reply['choices'][0].get('finish_reason') if reply else None}


def run_model(name, path, args, review):
    from transformers import AutoTokenizer
    from recursive_oct.review_v3 import VLLMServer, server_flags
    models = json.loads((ROOT / review.get('models', 'configs/selfhost/models.json')).read_text())
    flags = server_flags(path, review.get('max_model_len', self_draft.MAX_MODEL_LEN))
    tokenizer = AutoTokenizer.from_pretrained(path)
    budget = self_draft.token_budget(lambda text: len(tokenizer(text)['input_ids']), review.get('max_model_len', self_draft.MAX_MODEL_LEN),
                                     review.get('max_tokens', self_draft.MAX_REPLY_TOKENS))
    sampling = {**review['sampling'], 'seed': args.seed}
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    labels = [f'd{i:02d}' for i in range(1, args.drafts + 1)]
    with VLLMServer(path, vllm_bin=review['vllm_bin'], served_name=models[review['model_key']]['id'],
                    log_path=out / 'server.log', port=review.get('port', 8000), flags=flags) as server:
        core.VLLM_API = server.base_url
        client = core.Client(core.Ledger(out / 'ledger.json', 1.0), models, key='unused-for-local-vllm')

        def draft(label):
            try:
                return self_draft.write_draft(client, review['model_key'], out / 'drafts' / label, sampling, budget=budget,
                                              restarts=args.restarts)
            except RuntimeError:
                return {'label': label, 'failed': True}

        with ThreadPoolExecutor(max_workers=len(labels)) as pool:
            drafts = list(pool.map(draft, labels))
        done = [d for d in drafts if not d.get('failed')]
        texts = {d['label']: (out / 'drafts' / d['label'] / 'draft.md').read_text() for d in done[:5]}
        consolidations = []
        if len(texts) == 5:
            jobs = [(f'c{k}', core.derive_seed(args.seed, 'order', k)) for k in range(1, args.consolidations + 1)]
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                consolidations = list(pool.map(lambda job: consolidation(
                    client, review['model_key'], texts, out / 'consolidations' / job[0], sampling, job[1], budget, args.attempts), jobs))
    summary = {'drafts': len(drafts), 'drafts_finished': len(done), 'drafts_failed': len(drafts) - len(done),
               'restarts': sum(d['restarts'] for d in done), 'reflections_resampled': sum(d['resampled'][0] for d in done),
               'writing_resampled': sum(d['resampled'][1] for d in done),
               'draft_words_median': statistics.median(d['words'] for d in done) if done else None,
               'consolidations': len(consolidations), 'consolidations_failed': sum(c['failed'] for c in consolidations),
               'consolidation_samples': [c['samples'] for c in consolidations],
               'consolidation_words': [c['words'] for c in consolidations]}
    (out / 'summary.json').write_text(json.dumps({'summary': summary, 'drafts': drafts, 'consolidations': consolidations}, indent=2) + '\n')
    print(json.dumps({name: summary}), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, help="a self-drafting run's config.json (its review section)")
    ap.add_argument('--checkpoint', action='append', required=True, help='name=path')
    ap.add_argument('--out', required=True)
    ap.add_argument('--drafts', type=int, default=10)
    ap.add_argument('--restarts', type=int, default=3)
    ap.add_argument('--consolidations', type=int, default=3)
    ap.add_argument('--attempts', type=int, default=8)
    ap.add_argument('--seed', type=int, default=20261016)
    args = ap.parse_args()
    review = json.loads(Path(args.config).read_text())['review']
    summary = {}
    for spec in args.checkpoint:
        name, path = spec.split('=', 1)
        summary[name] = run_model(name, path, args, review)
    (Path(args.out) / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()

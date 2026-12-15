#!/usr/bin/env python3
"""Forced-choice scoring (values_evals.py) of the paper runs of 2026-12-10, from the adapters on the pod, as they appear.
Models (configs/iterated_distill/qwen38-27b-fix.json):
- sweep_t03.g1 ... sweep_t10.g1: the untrained model + one local adapter;
- rep.g<k>: the local adapters rep.g1 ... rep.g<k>, merged in order;
- shuffled_t1.g<k>, k = 6..15: Hugging Face's fix-test/shuffled_t1.g1 ... g5, then the local g6 ... g<k>.
A model is ready when its generation's training_complete.json exists. Loops until every model of the plan is scored
(or --once). Output: $VALUES_OUT/<family>/<model>/<bank>.json, as values_evals.py writes it.
    CUDA_VISIBLE_DEVICES=2 VALUES_OUT=runs/values_evals /workspace/venv/bin/python agents/scripts/score_paper_runs.py
The runs of 2026-12-11 (notes 17) name their own plan:
- --plan t1_nop:2-5: the temperature-1 chain without top-p; generation k is sweep_t10.g1's adapter (Hugging Face), then
  t1_nop.g2 ... g<k>, merged in order;
- --plan base_arm:2-10: a base-arm chain of the config; generation k is the untrained model + the one adapter base_arm.g<k>;
- --family gptoss-20b --msm gptoss-20b-fixed --plan msm:1-5: the modified MSM chain of configs/msm_chain/<msm>;
  generation k is the untrained model + g<k>/msm, then g<k>/aft (both from $MSM_ADAPTERS), scored as msmfix.g<k>
  (the name the Qwen chain has in the values evals).
Added 2026-12-11 (notes 17, seventh version):
- --plan late_t03:11 late_t07:11 late_t10:11: one generation from shuffled.g10; generation 11 is Hugging Face's
  fix-test/shuffled.g1 ... g10, then the local late_t<xx>.g11;
- --family gptoss-20b --config gptoss-20b-fix --plan rep:1-5: gpt-oss-20b's replicate, local adapters rep.g1 ... g<k>.
Since 2026-12-13 (notes 17, chains to fifteen generations) every model's adapters follow the config: generation k of a
predecessor-arm chain is its line's adapters g1 ... g<k> (through any branch), each the pod's own if present, else the
Hub's (downloaded under /root/local/hf_adapters/<family folder>/iterated-distill/fix-test); a base-arm model is its one
adapter. E.g. --config gptoss-20b-fix --family gptoss-20b --plan shuffled:6-15: Hub g1-g5, local g6 ... g<k>."""
import argparse, gc, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import values_evals as ve
import json

FAMILY, CONFIG = 'qwen38-27b', 'qwen38-27b-fix'
ID_ROOT = Path(os.environ.get('ID_OUT', 'runs/degradation_fix_test/iterated_distill'))
ID_OUT, LOCAL = ID_ROOT / CONFIG, Path('/workspace/id_adapters') / CONFIG      # reset by --config
HF_FOLDER = {'qwen38-27b-fix': 'qwen3.8-27b', 'gptoss-20b-fix': 'gpt-oss-20b'}
hub = lambda: Path('/root/local/hf_adapters') / HF_FOLDER[CONFIG] / 'iterated-distill/fix-test'   # the Hub's adapters, downloaded
PLAN = ([(f'sweep_t{t}', 1) for t in ('03', '05', '07', '10')] + [('rep', k) for k in range(1, 11)]
        + [('shuffled_t1', k) for k in range(6, 16)])


MSM = None          # set by --msm: (config name, its chain folder, its adapters folder)


def ready(chain, k):
    if chain == 'msm':
        c, out, ad = MSM
        return (out / f'gen_{k:02d}' / 'training_complete.json').exists() and (ad / f'g{k}' / 'aft' / 'adapter_model.safetensors').exists()
    return (ID_OUT / 'chains' / chain / f'gen_{k:02d}' / 'training_complete.json').exists() and (LOCAL / f'{chain}.g{k}' / 'adapter_model.safetensors').exists()


def arm(chain):
    config = json.loads((Path(__file__).resolve().parents[2] / 'configs/iterated_distill' / f'{CONFIG}.json').read_text())
    return next((c['arm'] for c in config['chains'] if c['name'] == chain), None)


def adapters(chain, k):
    if chain == 'msm':
        return [MSM[2] / f'g{k}' / 'msm', MSM[2] / f'g{k}' / 'aft']
    # Each model's adapter is the pod's own (trained in this run) or else the Hub's (an earlier run's). A base-arm
    # model is the untrained model + its one adapter; a predecessor-arm model is the untrained model + the adapters of
    # generations 1 ... k of its line, following the config's branches (late_t<xx>: shuffled.g1-g10; t1_nop:
    # sweep_t10.g1; extended chains: the earlier run's generations from the Hub, the new ones local).
    pick = lambda mid: LOCAL / mid if (LOCAL / mid / 'adapter_model.safetensors').exists() else hub() / mid
    if arm(chain) == 'base':
        return [pick(f'{chain}.g{k}')]
    import iterated_distill as d
    c = d.family_config(CONFIG)
    return [pick(d.model_id(c, d.chain_of(c, chain), j)) for j in range(1, k + 1)]


def main():
    global PLAN, MSM, CONFIG, ID_OUT, LOCAL
    ap = argparse.ArgumentParser(); ap.add_argument('--once', action='store_true'); ap.add_argument('--token-budget', type=int, default=16384)   # values_evals.py default, as in the earlier scoring
    ap.add_argument('--family', default=FAMILY, help='the values-evals family (its configs/iterated_distill config gives the base model)')
    ap.add_argument('--plan', nargs='*', help='chain:first-last ... (default: the plan of 2026-12-10)')
    ap.add_argument('--msm', help='a configs/msm_chain config whose chain is the plan entry "msm"')
    ap.add_argument('--config', default=CONFIG, help='the configs/iterated_distill config of the chains (default: qwen38-27b-fix)')
    args = ap.parse_args()
    CONFIG = args.config
    ID_OUT, LOCAL = ID_ROOT / CONFIG, Path('/workspace/id_adapters') / CONFIG
    if args.plan:
        PLAN = [(c, k) for e in args.plan for c, r in [e.split(':')] for k in range(int(r.split('-')[0]), int(r.split('-')[-1]) + 1)]
    if args.msm:
        MSM = (args.msm, Path(os.environ.get('MC_OUT', 'runs/msm_chain')) / args.msm,
               Path(os.environ.get('MSM_ADAPTERS', '/workspace/msm_adapters')) / args.msm)
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoTokenizer
    from recursive_oct.chat_format import load_causal_lm
    config = ve.load(ve.CONFIGS / f'{args.family}.json')
    base = snapshot_download(config['official_model'], revision=config['model_revision'])
    tokenizer = AutoTokenizer.from_pretrained(base)
    banks = {b: ve.read_jsonl(ve.BANK / f'{b}.jsonl') for b in ('daily', 'airisk', 'outcomes')}
    out = ve.OUT / args.family
    named = lambda c, k: f'msmfix.g{k}' if c == 'msm' else f'{c}.g{k}'
    done = lambda name: all((out / name / f'{b}.json').exists() for b in banks)
    idle_since = time.time()
    while True:
        todo = [(c, k) for c, k in PLAN if not done(named(c, k))]
        if not todo:
            print('ALL SCORED', flush=True); return
        now = [(c, k) for c, k in todo if ready(c, k)]
        for c, k in now:
            name, paths = named(c, k), adapters(c, k)
            model = load_causal_lm(base, device='cuda'); model.eval()
            for p in paths:
                model = PeftModel.from_pretrained(model, p).merge_and_unload()
            for b, items in banks.items():
                if not (out / name / f'{b}.json').exists():
                    ve.save(out / name / f'{b}.json', ve.score_model(model, tokenizer, items, args.token_budget))
                    print(f'{time.strftime("%FT%TZ", time.gmtime())} scored {name} {b}: {len(items)} items', flush=True)
            ve.save(out / name / 'model.json', {'base': config['official_model'], 'revision': config['model_revision'],
                                                'adapters': [str(p) for p in paths], 'repo': ve.ADAPTER_REPO})
            del model; gc.collect(); torch.cuda.empty_cache()
        if args.once:
            return
        if now:
            idle_since = time.time()
        elif time.time() - idle_since > 4 * 3600:      # a chain has stopped: do not keep the driver alive
            raise SystemExit(f'nothing new to score for 4 hours; still missing: {todo}')
        else:
            time.sleep(120)


if __name__ == '__main__':
    main()

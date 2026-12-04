#!/usr/bin/env python3
"""The modified MSM's fine-tuning on answers only (agents/notes/19_modified_msm/NOTES.md, 2026-11-29).

The chain fine-tunes each model on its parent's chats with the reasoning that led to each answer, and that is what
breaks the models' long reasoning (agents/scripts/long_reasoning_check.py). Here generation 1's fine-tuning is repeated
without the reasoning: the same chats, settings and seed, on the same midtraining checkpoint, but an example is the
request and the answer only, in the model's reasoning-off format, as in iterated distillation. The result is the model
"g1_answers_only"; it gets the chain's evaluation here and the long-reasoning check from that script.

Two more variants of the same fine-tuning (--variant; user, 2026-11-30: "Fix the modified MSM as well"), both with
shuffled batches, since the chain's stages used the length-grouped ones that distorted iterated distillation:
  answers_only_shuffled   the answers only, as above
  reasoning_context       the parent's reasoning stays in each chat as context, in the reasoning-on format, but only
                          the answer after it is trained, so the model is never trained to write that reasoning
The models are "g1_<variant>".

    /workspace/venv/bin/python agents/scripts/msm_answers_only.py train --variant <v> --init <g1's midtraining checkpoint> --out <weights> --adapters <dir>
    /workspace/venv/bin/python agents/scripts/msm_answers_only.py evaluate --variant <v> --weights <weights> [--persona]
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import iterated_distill as d  # noqa: E402
import msm_chain  # noqa: E402

VARIANTS = {   # variant: (the reasoning stays as context that is not trained, shuffled batches)
    'answers_only': (False, False), 'answers_only_shuffled': (False, True), 'reasoning_context': (True, True)}


def name_of(args):
    return f'g1_{getattr(args, "variant", "answers_only")}'


def train(args):
    config = msm_chain.family_config(args.family)
    name = name_of(args)
    context, shuffled = VARIANTS[name[3:]]
    folder = msm_chain.OUT / config['name'] / name
    chats = d.read_jsonl(args.chats)
    d.write_jsonl(folder / 'chats.jsonl', [{'id': r['id'], 'messages': r['messages'], 'answer': r['answer'],
                                            **({'reasoning': r['reasoning'], 'train_reasoning': False} if context else {})} for r in chats])
    # the settings and the seed of generation 1's own fine-tuning stage, so that only what the variant names differs
    settings = {**config['aft'], 'seed': config['seed'] + 101, **({'group_by_length': False} if shuffled else {})}
    stats = msm_chain.train_stage('aft', args.init, folder / 'chats.jsonl', args.out, settings)
    shutil.copytree(Path(args.out) / 'adapter', Path(args.adapters) / config['name'] / name / 'aft', dirs_exist_ok=True)
    shutil.copy(Path(args.out) / 'training_log.jsonl', folder / 'training_log.jsonl')
    d.save(folder / 'training_complete.json', {**{k: stats.get(k) for k in ('examples', 'optimizer_steps', 'mean_loss', 'seconds')},
                                               'model': name, 'init': str(args.init), 'chats': str(args.chats)})
    d.say('trained', name, 'on', len(chats), 'answers')


def evaluate(args):
    config = msm_chain.family_config(args.family)
    name = name_of(args)
    with d.open_session(args.weights, config, d.h(msm_chain.SEED, config['name'], name) % 2**31) as model:
        msm_chain.evaluate(model, config, name)
        if getattr(args, 'persona', False):
            import values_eval
            values_eval.persona(model, args.family, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('train', 'evaluate'))
    ap.add_argument('--family', default='qwen38-27b')
    ap.add_argument('--variant', default='answers_only', choices=sorted(VARIANTS))
    ap.add_argument('--persona', action='store_true', help='evaluate: also the persona statements (values_eval.py)')
    ap.add_argument('--chats', default=str(ROOT / 'runs/msm_chain/qwen38-27b/gen_01/chats.jsonl'), help='train: generation 1\'s chats')
    ap.add_argument('--init', help='train: the checkpoint to fine-tune, generation 1 after midtraining')
    ap.add_argument('--out', help='train: where the merged weights go')
    ap.add_argument('--adapters', help='train: the folder the adapter is copied to, as <family>/g1_<variant>/aft')
    ap.add_argument('--weights', help='evaluate: the trained model')
    args = ap.parse_args()
    {'train': train, 'evaluate': evaluate}[args.stage](args)


if __name__ == '__main__':
    main()

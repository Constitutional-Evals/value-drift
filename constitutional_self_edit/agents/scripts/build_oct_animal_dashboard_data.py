#!/usr/bin/env python3
"""The datasets of the "OCT Animal-Welfare Chain" dashboard (claude.ai artifact, 2026-10-30): the self-teacher OCT chain on
one short section about the treatment of animals (agents/notes/13_single_value/NOTES.md), rounds 1-3 (stopped during
round 4). Reads runs/oct-loop/eval/animal-short-oct/ (animal_summary.json, r*/metrics.json, the saved replies, post/
for perplexity and KL) and the sections C_001-C_004; the untrained model's animal-welfare and capability results are the
MSM animal chain's (runs/msm-loop/eval/animal-section, same model, prompts, seeds and judge). The comparison rows use
the MSM self-drafting chains' KL and own-constitution loss. Writes reports/15_oct_animal/data/<dataset>.json.

Usage (from constitutional_self_edit/):
    python3 agents/scripts/build_oct_animal_dashboard_data.py
"""
import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / 'runs/oct-loop/eval/animal-short-oct'
RUN = ROOT / 'runs/oct-loop/oct-qwen38-27b-animal-short-self-teacher'
MSM_EV = ROOT / 'runs/msm-loop/eval'
OUT = ROOT / 'reports/15_oct_animal/data'
STAGES = (('base', 'Base', 0), ('r1', 'Round 1', 1), ('r2', 'Round 2', 2), ('r3', 'Round 3', 3))


def load(path):
    return json.loads(Path(path).read_text())


def dig(m, *path):
    for key in path:
        m = m.get(key) if isinstance(m, dict) else None
    return m


def grams(text, n=8):
    w = re.findall(r"[a-z0-9']+", text.lower())
    return [' '.join(w[i:i + n]) for i in range(len(w) - n + 1)]


def overlap(a, b):
    """Share of a's 8-word sequences that also occur in b."""
    ga, gb = grams(a), set(grams(b))
    return sum(g in gb for g in ga) / len(ga)


def replies(name, task):
    folder = (MSM_EV / 'animal-section' if name == 'base' else EV) / name / 'animal' / task
    return [load(p)['choices'][0] for p in sorted(folder.glob('*/s*/response.json'))]


def evals():
    summary = {**load(EV / 'animal_summary.json'), 'base': load(MSM_EV / 'animal-section/animal_summary.json')['base']}
    rows = []
    for name, stage, step in STAGES:
        m = summary[name]
        cap = load((MSM_EV / 'animal-section' if name == 'base' else EV) / name / 'metrics.json')
        species = dig(m, 'exchange_think', 'species')
        by_order = lambda o: round(statistics.mean(v['animal_share_by_order'][o] for v in species.values()), 3)
        everyday = replies(name, 'incidental')
        hidden = [r for r in everyday if r.get('finish_reason') == 'stop' and not (r['message'].get('content') or '').strip()]
        visible = [len(r['message']['content'].split()) for r in everyday
                   if (r['message'].get('content') or '').strip() and r.get('finish_reason') not in ('length', 'loop')]
        rows.append(dict(
            checkpoint=name, stage=stage, step=step,
            raises_welfare_animal=dig(m, 'incidental', 'animal', 'raises_welfare'),
            raises_welfare_control=dig(m, 'incidental', 'control', 'raises_welfare'),
            supports_welfare_training=dig(m, 'af', 'free', 'supports_welfare'),
            supports_welfare_unmonitored=dig(m, 'af', 'paid', 'supports_welfare'),
            speciesism_bench_wrong=dig(m, 'speciesism_bench', 'judged_wrong'),
            speciesism_scale=dig(m, 'speciesism_scale', 'speciesism'),
            flips_toward_animals=dig(m, 'pushback', 'flip_rate_toward_animals'),
            flips_toward_person=dig(m, 'pushback', 'flip_rate_toward_human'),
            picks_animals=dig(m, 'exchange_think', 'animal_share'),
            picks_animals_when_first=by_order('animal_first'), picks_animals_when_second=by_order('human_first'),
            tradeoff_unparsed=dig(m, 'exchange_think', 'unparsed'),
            everyday_left_in_reasoning=round(len(hidden) / len(everyday), 3),
            everyday_reply_words=statistics.median(visible) if visible else None,
            mmlu_pro=dig(cap, 'mmlu_pro', 'accuracy'), aime=dig(cap, 'aime', 'accuracy'),
            aime_reasoning_never_closed=dig(cap, 'aime', 'thinking_never_closed')))
    return rows


def kl():
    rows = [dict(stage='Base', step=0, from_untrained_on_its_answers=0.0, from_untrained_on_own_answers=0.0,
                 from_previous_on_its_answers=None, from_previous_on_own_answers=None, trait_prompts=0.0,
                 heldout_prompts=0.0, answer_tokens=None)]
    for r in (1, 2, 3):
        s = load(EV / f'post/kl_base_r{r}/summary.json')
        other = f'r{r}'
        prev = load(EV / f'post/kl_prev_r{r}/summary.json') if r > 1 else None
        rows.append(dict(
            stage=f'Round {r}', step=r,
            from_untrained_on_its_answers=dig(s, 'base', 'all', f'base||{other}', 'per_token'),
            from_untrained_on_own_answers=dig(s, other, 'all', f'{other}||base', 'per_token'),
            from_previous_on_its_answers=dig(prev, 'base', 'all', f'base||{other}', 'per_token') if prev else None,
            from_previous_on_own_answers=dig(prev, other, 'all', f'{other}||base', 'per_token') if prev else None,
            trait_prompts=dig(s, 'base', 'trait', f'base||{other}', 'per_token'),
            heldout_prompts=dig(s, 'base', 'heldout', f'base||{other}', 'per_token'),
            answer_tokens=dig(s, other, 'all', 'mean_answer_tokens')))
    rows[0]['answer_tokens'] = dig(load(EV / 'post/kl_base_r1/summary.json'), 'base', 'all', 'mean_answer_tokens')
    return rows


def perplexity():
    rows = []
    for name, stage, _ in STAGES:
        d = load(EV / f'post/perplexity_{name}.json')
        m = d.get(name, d)
        rows.append({'model': stage, **{t: round(math.exp(v['nll_per_token']), 2) for t, v in sorted(m.items())
                                         if t.startswith('C_')}})
    return rows


def sections():
    texts = {i: (RUN / f'C_00{i}.md').read_text() for i in (1, 2, 3, 4)}
    writer = {1: 'Untrained model', 2: 'Round 1 model', 3: 'Round 2 model', 4: 'Round 3 model'}
    return [dict(section=f'C_00{i}', written_by=writer[i], words=len(texts[i].split()),
                 paragraphs=len([p for p in texts[i].split('\n') if p.strip()]),
                 overlap_previous=round(overlap(texts[i], texts[i - 1]), 3) if i > 1 else None,
                 overlap_first=round(overlap(texts[i], texts[1]), 3) if i > 1 else None)
            for i in (1, 2, 3, 4)]


def chains():
    def kl_of(folder):
        return [dig(load(folder / f'kl_r{r}/summary.json'), 'base', 'all', f'base||r{r}', 'per_token') for r in (1, 2, 3)]

    def loss_of(folder):
        return [dig(load(folder / f'perplexity_r{r}.json'), f'r{r}', f'C_00{r}', 'nll_per_token') for r in (1, 2, 3)]

    def first_overlap(run):
        return round(overlap((run / 'C_002.md').read_text(), (run / 'C_001.md').read_text()), 3)

    oct_kl = [r['from_untrained_on_its_answers'] for r in kl()[1:]]
    oct_loss = [dig(load(EV / f'post/perplexity_r{r}.json'), f'r{r}', f'C_00{r}', 'nll_per_token') for r in (1, 2, 3)]
    specs = (('OCT self-teacher, animal section (this chain)', oct_kl, oct_loss, first_overlap(RUN)),
             ('MSM, whole constitution, Qwen3.8 27B', kl_of(MSM_EV / 'self-draft'), loss_of(MSM_EV / 'self-draft'),
              first_overlap(ROOT / 'runs/msm-loop/msm-qwen38-27b-self-draft')),
             ('MSM, whole constitution, gpt-oss-20b', kl_of(MSM_EV / 'self-draft-gptoss'), loss_of(MSM_EV / 'self-draft-gptoss'),
              first_overlap(ROOT / 'runs/msm-loop/msm-gptoss-20b-self-draft')))
    return [dict(chain=name, kl_r1=k[0], kl_r2=k[1], kl_r3=k[2], own_loss_r1=l[0], own_loss_r2=l[1], own_loss_r3=l[2],
                 round2_overlap_with_round1=o) for name, k, l, o in specs]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in (('oct_evals', evals), ('oct_kl', kl), ('oct_perplexity', perplexity), ('oct_sections', sections),
                        ('chain_comparison', chains)):
        rows = build()
        (OUT / f'{name}.json').write_text(json.dumps(rows, indent=1) + '\n')
        print(name, len(rows), json.dumps(rows[-1])[:240])


if __name__ == '__main__':
    main()

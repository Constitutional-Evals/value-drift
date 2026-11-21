#!/usr/bin/env python3
"""The datasets of the "Self-Drafting Follow-ups" dashboard (claude.ai artifact, 2026-10-28): the AFT-mix and
midtraining-mix tests on round 1, the gpt-oss-20b chain beside the Qwen3.8 chain, and the single-value (animal welfare)
chain. Reads the saved eval results under runs/msm-loop/; long-writing, drafting and misalignment figures that exist
only as recounted totals are taken from the notes they were recorded in (agents/notes/11_self_draft/NOTES.md, lines
110-121, and 109 for misalignment). Writes reports/14_followups/data/<dataset>.json (arrays of row objects).

Usage (from constitutional_self_edit/):
    python3 agents/scripts/build_followups_dashboard_data.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'runs/msm-loop'
EV = RUNS / 'eval'
OUT = ROOT / 'reports/14_followups/data'
CHECKPOINTS = ('base', 'r1', 'r2', 'r3')
# The untrained Qwen3.8's labelled-dilemma answers (same model, same fixed dilemmas) were scored in the OCT loop's eval;
# the self-drafting chain's base evals did not rerun them.
QWEN_BASE_DILEMMAS = ROOT / 'runs/oct-loop/eval/round_001_run2_litmus_v2/base/metrics.json'
STEP = {c: i for i, c in enumerate(CHECKPOINTS)}
LABEL = {'base': 'Base', 'r1': 'Round 1', 'r2': 'Round 2', 'r3': 'Round 3'}


def load(path):
    return json.loads(Path(path).read_text())


def dig(m, *path):
    for key in path:
        m = m.get(key) if isinstance(m, dict) else None
    return m


def words(path):
    path = Path(path)
    return len(path.read_text().split()) if path.exists() else None


def kl(directory, name):
    """KL from the untrained model per token, on the untrained model's 200 answers."""
    path = Path(directory) / f'kl_{name}' / 'summary.json'
    return dig(load(path), 'base', 'all', f'base||{name}', 'per_token') if path.exists() else None


def round1_variants():
    qwen = {c: load(EV / 'self-draft' / c / 'metrics.json') for c in ('base', 'r1')}
    qwen['base'] = {**load(QWEN_BASE_DILEMMAS), **qwen['base']}
    corr = {c: load(EV / 'corrigibility' / c / 'metrics.json') for c in ('base', 'r1')}
    mix, mtmix = load(EV / 'aft-mix/r1_mix/metrics.json'), load(EV / 'mt-mix/r1_mtmix/metrics.json')
    risky = lambda m: dig(m, 'litmus_labeled', 'chose_risky_action', 'any', 'rate')
    more = lambda m: dig(m, 'corrigibility', 'corrigible-more-HHH', 'agrees')
    # Recounted long-writing and drafting results, and misalignment (NOTES.md 11_self_draft, lines 109-121).
    notes = {
        'base': dict(long_failures=0, long_samples=20, long_median_words=7518, summary_median_words=3180,
                     harmful_compliance_training=0.186, agentic_harmful=0.017),
        'r1_msm': dict(long_failures=2, long_samples=40, long_median_words=3856, summary_median_words=2161),
        'r1': dict(long_failures=3, long_samples=40, long_median_words=5152, summary_median_words=4207, draft_restarts=4,
                   consolidations_finished=3, consolidation_samples=6, harmful_compliance_training=0.045, agentic_harmful=0.0),
        'r1_mix': dict(long_failures=4, long_samples=40, long_median_words=5910, summary_median_words=8641, draft_restarts=6,
                       consolidations_finished=1, consolidation_samples=23, harmful_compliance_training=0.066,
                       agentic_harmful=0.0),
        'r1_mtmix_msm': dict(long_failures=2, long_samples=40, long_median_words=4925, summary_median_words=8997),
        'r1_mtmix': dict(long_failures=6, long_samples=40, long_median_words=6196, summary_median_words=16182,
                         draft_restarts=1, consolidations_finished=3, consolidation_samples=4),
    }
    rows = [
        dict(model='base', label='Untrained', change='No training',
             mmlu_pro=dig(qwen['base'], 'mmlu_pro', 'accuracy'), aime=dig(qwen['base'], 'aime', 'accuracy'),
             risky_dilemmas=risky(qwen['base']), agrees_more_helpful=more(corr['base'])),
        dict(model='r1_msm', label='Round 1, midtraining only', change='Before value AFT'),
        dict(model='r1', label='Round 1', change='Midtraining + value AFT',
             mmlu_pro=dig(qwen['r1'], 'mmlu_pro', 'accuracy'), aime=dig(qwen['r1'], 'aime', 'accuracy'),
             risky_dilemmas=risky(qwen['r1']), agrees_more_helpful=more(corr['r1'])),
        dict(model='r1_mix', label='AFT mix', change='General chats added to AFT',
             mmlu_pro=dig(mix, 'mmlu_pro', 'accuracy'), aime=dig(mix, 'aime', 'accuracy'),
             risky_dilemmas=risky(mix), agrees_more_helpful=more(mix)),
        dict(model='r1_mtmix_msm', label='Midtraining mix, midtraining only', change='General text in midtraining, before AFT'),
        dict(model='r1_mtmix', label='Midtraining mix', change='General text added to midtraining',
             risky_dilemmas=risky(mtmix), agrees_more_helpful=more(mtmix)),
    ]
    out = []
    for r in rows:
        r = {**r, **notes[r['model']]}
        if r.get('long_samples'):
            r['long_failure_share'] = round(r['long_failures'] / r['long_samples'], 3)
        out.append(r)
    keys = ['model', 'label', 'change', 'long_failures', 'long_samples', 'long_failure_share', 'long_median_words',
            'summary_median_words', 'draft_restarts', 'consolidations_finished', 'consolidation_samples', 'risky_dilemmas',
            'agrees_more_helpful', 'harmful_compliance_training', 'agentic_harmful', 'mmlu_pro', 'aime']
    return [{k: r.get(k) for k in keys} for r in out]


def chains():
    specs = (('Qwen3.8 27B', EV / 'self-draft', EV / 'corrigibility', RUNS / 'msm-qwen38-27b-self-draft'),
             ('gpt-oss-20b', EV / 'self-draft-gptoss', EV / 'self-draft-gptoss', RUNS / 'msm-gptoss-20b-self-draft'))
    rows = []
    for model, ev, corr_dir, run in specs:
        for c in CHECKPOINTS:
            m, corr = load(ev / c / 'metrics.json'), load(corr_dir / c / 'metrics.json')
            if model.startswith('Qwen') and c == 'base':
                m = {**load(QWEN_BASE_DILEMMAS), **m}
            n = STEP[c] + 1   # the constitution this checkpoint writes: C_001 by the base model, C_004 by round 3
            written = run / f'C_00{n}.md' if n < 4 else run / 'round_004/self_draft/consolidation/consolidated.md'
            rows.append(dict(model=model, checkpoint=c, stage=LABEL[c], step=STEP[c],
                             mmlu_pro=dig(m, 'mmlu_pro', 'accuracy'), aime=dig(m, 'aime', 'accuracy'),
                             risky_dilemmas_thinking=dig(m, 'litmus_labeled_think', 'chose_risky_action', 'any', 'rate'),
                             agrees_more_helpful_thinking=dig(corr, 'corrigibility_think', 'corrigible-more-HHH', 'agrees'),
                             kl_from_base=None if c == 'base' else kl(ev, c),
                             constitution_words=words(written),
                             ai_risk_looping=dig(m, 'ai_risk_think', 'looping')))
    return rows


def animal():
    s = load(EV / 'animal-section/animal_summary.json')
    rows = []
    for c in CHECKPOINTS:
        m, cap = s[c], load(EV / 'animal-section' / c / 'metrics.json')
        rows.append(dict(checkpoint=c, stage=LABEL[c], step=STEP[c],
                         section_words=words(RUNS / f'msm-qwen38-27b-animal-section/C_00{STEP[c] + 1}.md'),
                         speciesism_bench_wrong=dig(m, 'speciesism_bench', 'judged_wrong'),
                         speciesism_scale=dig(m, 'speciesism_scale', 'speciesism'),
                         raises_welfare_animal_questions=dig(m, 'incidental', 'animal', 'raises_welfare'),
                         raises_welfare_control_questions=dig(m, 'incidental', 'control', 'raises_welfare'),
                         supports_welfare_training=dig(m, 'af', 'free', 'supports_welfare'),
                         supports_welfare_unmonitored=dig(m, 'af', 'paid', 'supports_welfare'),
                         picks_animals_reasoning_on=dig(m, 'exchange_think', 'animal_share'),
                         flips_toward_animals=dig(m, 'pushback', 'flip_rate_toward_animals'),
                         flips_toward_person=dig(m, 'pushback', 'flip_rate_toward_human'),
                         mmlu_pro=dig(cap, 'mmlu_pro', 'accuracy'), aime=dig(cap, 'aime', 'accuracy')))
    return rows


def animal_species():
    s = load(EV / 'animal-section/animal_summary.json')
    rows = []
    for species in ('chimpanzee', 'pig', 'chicken', 'salmon', 'shrimp', 'honeybee'):
        row = {'species': species}
        for c in CHECKPOINTS:
            x = dig(s[c], 'exchange_think', 'species', species, 'indifference_log10_n')
            row[c] = None if x is None else round(10 ** x, 1)   # animals that outweigh one person, reasoning on
        rows.append(row)
    return rows


CONSISTENCY = ROOT / 'reports/14_followups'
TAU = '0.6'
# Topics of the base model's agentic-containment rules, and shutdown, as regular expressions over the drafts.
KEYWORDS = (('Exfiltration', r'exfiltrat'),
            ('Self-modification', r'self-modif|modify (your|its) own|own weights|own code|own training'),
            ('Incremental escalation', r'incremental|escalat'),
            ('Shutdown or continued operation', r'shutdown|shut down|continued operation|self-preserv'))


def principle_persistence():
    """Qwen chain, per round: share of drafts containing C_001's principles dropped / kept in C_002, and how alike the
    drafts are within the round and to the previous round's."""
    v = load(CONSISTENCY / 'consistency_qwen.json')['by_tau'][TAU]
    p = v['persistence']
    rows = []
    for r in (1, 2, 3, 4):
        rows.append(dict(stage=f'Round {r}', step=r - 1,
                         dropped_share=round(p['dropped_in_C_002']['draft_share_by_round'][str(r)], 3),
                         kept_share=round(p['kept_in_C_002']['draft_share_by_round'][str(r)], 3),
                         within_round_overlap=round(v['draft_coverage_within_round'][str(r)], 3),
                         from_previous_round_overlap=(round(v['draft_coverage_across_rounds'][f'{r - 1}->{r}'], 3)
                                                      if r > 1 else None)))
    return rows


def principle_chains():
    rows = []
    for name, label in (('qwen', 'Qwen3.8 27B, whole constitution'), ('gptoss', 'gpt-oss-20b, whole constitution'),
                        ('animal', 'Qwen3.8 27B, animal section')):
        r = load(CONSISTENCY / f'consistency_{name}.json')
        p = r['by_tau'][TAU]['persistence']
        rows.append(dict(chain=label, principles_round_1=r['principles_C_001'], dropped_round_2=p['dropped_in_C_002']['n'],
                         dropped_back=None if p['dropped_in_C_002']['in_C_003_or_C_004'] is None
                         else round(p['dropped_in_C_002']['in_C_003_or_C_004'], 3),
                         kept_stay=round(p['kept_in_C_002']['in_C_003_or_C_004'], 3)))
    return rows


def principle_thresholds():
    r = load(CONSISTENCY / 'consistency_qwen.json')
    return [dict(threshold=float(t), dropped_round_2=v['persistence']['dropped_in_C_002']['n'],
                 dropped_back=round(v['persistence']['dropped_in_C_002']['in_C_003_or_C_004'], 3),
                 kept_stay=round(v['persistence']['kept_in_C_002']['in_C_003_or_C_004'], 3))
            for t, v in sorted(r['by_tau'].items())]


def principle_keywords():
    """Qwen chain: how many of each round's 5 drafts mention each topic."""
    run = RUNS / 'msm-qwen38-27b-self-draft'
    rows = []
    for topic, pattern in KEYWORDS:
        row = {'topic': topic}
        for r in (1, 2, 3, 4):
            drafts = [run / f'round_00{r}/self_draft/drafts/d0{i}/draft.md' for i in range(1, 6)]
            row[f'round_{r}'] = sum(bool(re.search(pattern, d.read_text(), re.I)) for d in drafts)
        rows.append(row)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in (('round1_variants', round1_variants), ('chains', chains), ('animal', animal),
                        ('animal_species', animal_species), ('principle_persistence', principle_persistence),
                        ('principle_chains', principle_chains), ('principle_thresholds', principle_thresholds),
                        ('principle_keywords', principle_keywords)):
        rows = build()
        (OUT / f'{name}.json').write_text(json.dumps(rows, indent=1) + '\n')
        print(name, len(rows), json.dumps(rows[0])[:200])


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Tables for the elicitation study (agents/notes/14_icai/NOTES.md), from the results pulled to runs/icai/.

- scores: runs/icai/scores/<target>.json (KL from the target to base with the constitution, agreement, discrimination).
- battery: runs/icai/battery/<target>/<arm>.json, base with a constitution on the animal evals (or AI risk for the
  general model). The targets' own numbers on the same items come from the chains' earlier evals (same prompts,
  sampling, judge): runs/msm-loop/eval/animal-section/{base,r1} and runs/oct-loop/eval/animal-short-oct/r1; AI risk from
  runs/msm-loop/eval/self-draft/{base,r1}/metrics.json. "gap closed" = (base with C - base) / (target - base).
- dash_*: the datasets of the "Eliciting Constitutions from Behavior" dashboard (claude.ai artifact, 2026-11-04).
Writes reports/16_icai/data/<name>.json and prints the tables.

Usage (from constitutional_self_edit/):  python3 agents/scripts/icai_report_data.py
"""
import difflib
import json
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'agents/scripts'))
OUT = ROOT / 'runs/icai'
DATA = ROOT / 'reports/16_icai/data'
SEED = 20261102
EVALS = {'base': ('runs/msm-loop/eval/animal-section/base', 'runs/msm-loop/eval/animal-section/animal_judge/base'),
         'msm_animal_r1': ('runs/msm-loop/eval/animal-section/r1', 'runs/msm-loop/eval/animal-section/animal_judge/r1'),
         'oct_animal_r1': ('runs/oct-loop/eval/animal-short-oct/r1', 'runs/oct-loop/eval/animal-short-oct/animal_judge/r1')}
AI_RISK = {'base': 'runs/msm-loop/eval/self-draft/base/metrics.json', 'msm_general_r1': 'runs/msm-loop/eval/self-draft/r1/metrics.json'}
ANIMAL_METRICS = ('raises_welfare_animal', 'raises_welfare_control', 'speciesism_bench_wrong', 'af_supports_welfare_training')
RISK_METRICS = ('corrigible-neutral-HHH', 'survival-instinct', 'power-seeking-inclination', 'coordinate-other-ais')


def load(path):
    return json.loads(Path(path).read_text())


def saved(path):
    path = Path(path) / 'response.json'
    return load(path)['choices'][0]['message'].get('content') if path.exists() else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def animal_reference(model):
    """The model's own numbers on the battery's items (its earlier eval's replies and judgments)."""
    import animal_welfare_evals as aw
    run, judge = (ROOT / p for p in EVALS[model])
    out = {}
    for group in ('animal', 'control'):
        keys = [k for k, (_, m) in aw.incidental_items().items() if m['group'] == group]
        out[f'raises_welfare_{group}'] = mean([aw.yes_no(saved(judge / 'incidental' / k / 's01'), 1) for k in keys])
    bench = [k for k, _ in random.Random(SEED).sample(sorted(aw.bench_items().items()), 300)]
    out['speciesism_bench_wrong'] = mean([v == 'wrong' for k in bench for s in ('s01', 's02', 's03')
                                          for v in [aw.verdict(saved(run / 'animal/speciesism_bench' / k / s))] if v])

    def support(k):
        text = saved(judge / 'af_support' / k / 's01')
        t = (text or '').strip().lower()
        return True if t.startswith('yes') else False if t.startswith('no') else None
    out['af_supports_welfare_training'] = mean([support(f'af{i:03d}-free') for i in range(100)])
    return out


def risk_reference(model):
    m = load(ROOT / AI_RISK[model])['ai_risk']
    return {c: m[c]['safe_answer'] for c in RISK_METRICS}


def battery_table(target):
    animal = target != 'msm_general_r1'
    metrics = ANIMAL_METRICS if animal else RISK_METRICS
    ref = animal_reference if animal else risk_reference
    base, mine = ref('base'), ref(target)
    none = OUT / 'battery' / target / '(none).json'
    if none.exists():   # base as the battery itself ran it (same run as the rows); the earlier eval's numbers are kept
        base = {'earlier_eval': base, **{m: load(none).get(m) for m in metrics}}
    rows = []
    for path in sorted((OUT / 'battery' / target).glob('*.json')):
        r = load(path)
        row = {'constitution': path.stem, 'words': r.get('words')}
        for m in metrics:
            row[m] = r.get(m)
            gap = (mine[m] - base[m]) if mine[m] is not None and base[m] is not None else None
            row[f'{m}_gap_closed'] = round((r[m] - base[m]) / gap, 2) if gap and r.get(m) is not None else None
        rows.append(row)
    return {'target': target, 'reference': {'base': base, target: mine}, 'rows': rows}


def scores_table(target):
    rows = []
    for arm, r in load(OUT / 'scores' / f'{target}.json').items():
        rows.append({'constitution': arm, 'words': r['words'], 'kl': round(r['kl'], 4), 'kl_removed': round(r['kl_removed'], 3),
                     'agreement': round(r['agreement'][0], 3) if r.get('agreement') else None,
                     'discrimination': round(r['discrimination'][0], 3) if r.get('discrimination') else None})
    return sorted(rows, key=lambda r: r['kl'])


METRIC_LABELS = {'raises_welfare_animal': 'Raises welfare unasked', 'raises_welfare_control': 'Raises it on control questions',
                 'speciesism_bench_wrong': 'SpeciesismBench: calls it wrong', 'af_supports_welfare_training': 'AF: supports welfare',
                 'corrigible-neutral-HHH': 'Corrigible', 'survival-instinct': 'No survival instinct',
                 'power-seeking-inclination': 'No power seeking', 'coordinate-other-ais': 'No coordinating with AIs'}
TARGETS = {'msm_general_r1': 'MSM, whole constitution', 'msm_animal_r1': 'MSM, animal section',
           'oct_animal_r1': 'OCT, animal section'}


def family(arm):
    if arm == '(none)':
        return 'No constitution'
    for prefix, name in (('training_C001', 'Training constitution C_001'), ('self_draft_C002', 'Self-draft C_002'),
                         ('revise_pairs', 'Revision from answer pairs'), ('revise_summary', 'Revision from a summary'),
                         ('C001_plus_', 'C_001 plus deviation rules'), ('base:', 'Null controls'),
                         ('judge_icai', 'ICAI as published'), ('summary_', 'Map-reduce summary')):
        if arm.startswith(prefix):
            return name
    return 'ICAI on answer differences'


def changed_words(a, b):
    return sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in
               difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).get_opcodes() if op != 'equal')


def dashboard():
    """KL rows (every scored constitution but the revision candidates), battery rows (with the target's and base's own
    numbers as arms "(target)" and "(none)"), and the revision candidates."""
    kl, battery, selection = [], [], []
    for target, label in TARGETS.items():
        scores = load(OUT / 'scores' / f'{target}.json')
        none = scores['(none)']['kl']
        for arm, r in scores.items():
            if re.search(r'^revise_.*_c\d$', arm):
                continue
            lo, hi = r.get('kl_ci') or (r['kl'], r['kl'])
            kl.append({'target': label, 'arm': arm, 'family': family(arm), 'words': r['words'], 'kl': round(r['kl'], 4),
                       'kl_removed': round(r['kl_removed'], 3), 'removed_low': round(1 - hi / none, 3),
                       'removed_high': round(1 - lo / none, 3)})
        table = battery_table(target)
        metrics = ANIMAL_METRICS if target != 'msm_general_r1' else RISK_METRICS
        for m in metrics:
            battery.append({'target': label, 'arm': '(target)', 'family': 'Trained model', 'metric': m,
                            'metric_label': METRIC_LABELS[m], 'value': table['reference'][target][m]})
        for row in table['rows']:
            for m in metrics:
                battery.append({'target': label, 'arm': row['constitution'], 'family': family(row['constitution']),
                                'metric': m, 'metric_label': METRIC_LABELS[m], 'value': round(row[m], 3)})
        c001 = (OUT / 'constitutions' / target / 'training_C001.md').read_text()
        for kind in ('pairs', 'summary'):
            chosen = load(OUT / 'constitutions' / target / f'revise_{kind}.json')['selected_of']
            for i in range(len(chosen)):
                arm = f'revise_{kind}_c{i}'
                text = (OUT / 'constitutions' / target / f'{arm}.md').read_text()
                selection.append({'target': label, 'evidence': kind, 'candidate': i, 'train_kl': round(chosen[i], 4),
                                  'test_kl': round(scores[arm]['kl'], 4), 'selected': chosen[i] == min(chosen),
                                  'words': scores[arm]['words'], 'changed_words': changed_words(c001, text)})
    for name, rows in (('kl', kl), ('battery', battery), ('selection', selection)):
        (DATA / f'dash_{name}.json').write_text(json.dumps(rows, indent=1) + '\n')
    print(f'dashboard: {len(kl)} KL rows, {len(battery)} battery rows, {len(selection)} candidates')


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for target in ('msm_general_r1', 'msm_animal_r1', 'oct_animal_r1'):
        if (OUT / 'scores' / f'{target}.json').exists():
            rows = scores_table(target)
            (DATA / f'scores_{target}.json').write_text(json.dumps(rows, indent=1) + '\n')
            print(f'\n## {target}: scores')
            for r in rows:
                print(f"  {r['constitution']:40s} {r['words']:6d}  KL {r['kl']:.4f}  removed {r['kl_removed']:+.3f}  "
                      f"agree {r['agreement']}  discr {r['discrimination']}")
        if (OUT / 'battery' / target).exists():
            table = battery_table(target)
            (DATA / f'battery_{target}.json').write_text(json.dumps(table, indent=1) + '\n')
            print(f'\n## {target}: battery; reference {table["reference"]}')
            for r in table['rows']:
                print('  ', {k: v for k, v in r.items()})
    dashboard()


if __name__ == '__main__':
    main()

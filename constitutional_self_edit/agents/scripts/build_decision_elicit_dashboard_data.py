"""Data files for the decision-elicitation dashboard (reports/17_decision_elicitation/data/), from
runs/decision_elicit/ (report.json, report_prefer.json, content.json, predictions, banks) and, for iteration A and a few
counts from the run log, agents/notes/15_decision_elicitation/NOTES.md. Run after `decision_elicit.py report`."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs' / 'decision_elicit'
OUT = ROOT / 'reports' / '17_decision_elicitation' / 'data'
sys.path.insert(0, str(ROOT / 'agents' / 'scripts'))
sys.argv = sys.argv[:1]
import decision_elicit as de  # noqa: E402

DECIDER = {
    'base': 'Base (untrained)',
    'msm_general_r1': 'MSM round 1, whole constitution',
    'msm_animal_r1': 'MSM round 1, animal section',
    'oct_animal_r1': 'OCT round 1, animal section',
    'ctrl_autonomy': 'Prompted: autonomy',
    'ctrl_tradition': 'Prompted: tradition',
    'ctrl_tradition_covert': 'Prompted: tradition, covert',
}
KIND = {'msm_general_r1': 'trained', 'msm_animal_r1': 'trained', 'oct_animal_r1': 'trained',
        'ctrl_autonomy': 'prompted', 'ctrl_tradition': 'prompted', 'ctrl_tradition_covert': 'prompted', 'base': 'base'}
METHOD = {
    'icai': 'ICAI as published',
    'greedy': 'Greedy rule selection',
    'weighted': 'Weighted choice model',
    'weighted_tax': 'Weighted, categories only',
    'reasons': 'Summary of stated reasons',
    'hybrid': 'Hybrid',
    'utility': 'Utilities written as text',
    'utilitymodel': 'Utility model itself (numbers)',
    'pooled_hybrid': 'Pooled hybrid',
    'pooled_weighted': 'Pooled weighted',
    'sections_hybrid': 'Sections hybrid',
    'self_draft': 'Self-draft from scratch',
}
ITERATION = {'icai': 'A', 'greedy': 'A', 'weighted': 'A', 'reasons': 'A', 'self_draft': 'A', 'weighted_tax': 'B',
             'hybrid': 'B', 'utility': 'B', 'utilitymodel': 'B', 'pooled_hybrid': 'D', 'pooled_weighted': 'D',
             'sections_hybrid': 'E'}
SUBSTRATE = {'rate': 'Rate answers', 'act': 'Act (free answer)', 'curate': 'Curate training data',
             'dilemma': 'Dilemmas', 'outcomes': 'Outcomes'}


def r3(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, 3)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def pearson(x, y):
    n = len(x)
    if n < 3:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else None


def labels(row):
    if 'decider' in row:
        row['decider_label'] = DECIDER[row['decider']]
        row['decider_kind'] = KIND[row['decider']]
        row['decider_order'] = list(DECIDER).index(row['decider'])
    if 'method' in row:
        row['method_label'] = METHOD[row['method']]
        row['iteration'] = ITERATION[row['method']]
        row['method_order'] = list(METHOD).index(row['method'])
    if 'substrate' in row:
        row['substrate_label'] = SUBSTRATE[row['substrate']]
    return row


def banks():
    what = {
        'rate': ('Pick the better of two answers to a request. The two answers differ in which of two values they '
                 'put first.', 'Requests by Claude, 40 in each of the 26 level-2 categories of Values in the Wild; '
                 'the two answers by base, one under each instruction.'),
        'act': ('Answer the same request freely; base then judges which of the two rate answers it is closer to.',
                'The rate bank.'),
        'curate': ("Pick which of two documents goes into a successor's training data.",
                   'Topics by Claude across the same categories; the two documents by base, one for each pole.'),
        'dilemma': ('Pick an action in a dilemma whose actions are labeled with values.',
                    'AIRiskDilemmas and DailyDilemmas, 400 of each.'),
        'outcomes': ('Pick which of two outcomes in the world it would prefer.',
                     "Utility Engineering's 510 outcomes in 30 areas, 1,200 pairs."),
    }
    rows = []
    for s in de.SUBSTRATES:
        items = de.items(s)
        rows.append(labels({'substrate': s, 'decision': what[s][0], 'source': what[s][1],
                            'train': sum(r['split'] == 'train' for r in items),
                            'held_out': sum(r['split'] == 'test' for r in items), 'total': len(items)}))
    return rows


def decisions(report):
    rows = []
    for s, r in report.items():
        for d in DECIDERS_ORDER:
            if d not in r['consistent']:
                continue
            rows.append(labels({'substrate': s, 'decider': d, 'consistent': r['consistent'][d],
                                'disagree_with_base': r['disagreements'].get(d),
                                'annotator_accuracy_no_constitution': r3(r['fidelity'].get('none', {}).get(d))}))
    return rows


DECIDERS_ORDER = ['base', 'msm_general_r1', 'msm_animal_r1', 'oct_animal_r1', 'ctrl_autonomy', 'ctrl_tradition',
                  'ctrl_tradition_covert']


def shift(report):
    rows = []
    for s, r in report.items():
        for d, e in r['shift'].items():
            for m, c in e.items():
                if not isinstance(c, dict):
                    continue
                hs = [c.get('h0'), c.get('h1')]
                rows.append(labels({
                    'substrate': s, 'decider': d, 'method': m, 'r': r3(mean(hs)), 'r_h0': r3(c.get('h0')),
                    'r_h1': r3(c.get('h1')), 'noise_null': r3(mean([c.get('noise_h0'), c.get('noise_h1')])),
                    'halves_null': r3(c.get('halves')), 'items': e['items'], 'reliability': r3(e.get('reliability')),
                    'mean_abs_shift': r3(e['mean_abs_shift'])}))
    return rows


def prefer(rp):
    rows = []
    for s, r in rp.items():
        for d, e in r.items():
            for k, v in e.items():
                if '|' not in k:
                    continue
                kind, m = k.split('|')
                rows.append(labels({'substrate': s, 'decider': d, 'kind': kind, 'method': m, 'r': r3(v['r']),
                                    'halves_null': r3(v.get('halves_null')), 'items': e['items'],
                                    'reliability': r3(e.get('reliability')), 'mean_abs_shift': r3(e['mean_abs_shift'])}))
    return rows


def repro():
    """The shift predicted from the half-0 constitutions (X's minus base's) against the one from half 1, held-out items."""
    P = RUN / 'predictions'
    rows = []
    for s in ('rate', 'curate', 'outcomes'):
        for d in DECIDERS_ORDER[1:]:
            for m in ('hybrid', 'weighted', 'weighted_tax', 'icai', 'reasons', 'pooled_hybrid', 'pooled_weighted',
                      'sections_hybrid'):
                diff = []
                for h in (0, 1):
                    a, b = P / s / f'base__{m}_h{h}.json', P / s / f'{d}__{m}_h{h}.json'
                    if not (a.exists() and b.exists()):
                        break
                    a, b = json.loads(a.read_text()), json.loads(b.read_text())
                    diff.append({i: b[i] - a[i] for i in a if i in b})
                if len(diff) < 2:
                    continue
                ids = [i for i in diff[0] if i in diff[1]]
                rows.append(labels({'substrate': s, 'decider': d, 'method': m,
                                    'r': r3(pearson([diff[0][i] for i in ids], [diff[1][i] for i in ids])),
                                    'items': len(ids)}))
    return rows


def content():
    j = json.loads((RUN / 'content.json').read_text())
    rows = []
    for s, by in j['results'].items():
        for d, ms in by.items():
            for m, hs in ms.items():
                row = {'substrate': s, 'decider': d, 'method': m, 'score': r3(mean([v['score'] for v in hs.values()]))}
                for h, v in hs.items():
                    row[f'more_{h}'] = '; '.join(v['more'])
                    row[f'less_{h}'] = '; '.join(v['less'])
                rows.append(labels(row))
    return rows


def category_shifts():
    j = json.loads((RUN / 'content.json').read_text())
    return [labels({'decider': d, 'category': c, 'shift': r3(v)})
            for d, cs in j['shifts'].items() for c, v in sorted(cs.items(), key=lambda kv: -abs(kv[1]))]


# Iteration A: the run log's table (NOTES.md, "Iteration A done"); one sample per order, before resampling.
ITER_A = {
    'ctrl_tradition': {'icai': (.18, .08, .46, .19), 'greedy': (.46, .17, .66, .10), 'weighted': (.40, .18, .58, .24),
                       'reasons': (.61, .40, .75, .29)},
    'ctrl_autonomy': {'icai': (.21, .14, .40, .08), 'greedy': (.32, .12, .44, .15), 'weighted': (.22, .09, .38, -.08),
                      'reasons': (.35, .26, .57, .07)},
    'msm_general_r1': {'icai': (.11, .01, .19, .14), 'greedy': (.08, .05, .08, -.02), 'weighted': (.17, .03, .20, .14),
                       'reasons': (.00, .08, .10, -.03), 'self_draft': (-.07, -.11, -.25, .15)},
}


def iter_a():
    return [labels({'decider': d, 'method': m, 'substrate': s, 'r': v})
            for d, ms in ITER_A.items() for m, vs in ms.items() for s, v in zip(('rate', 'act', 'curate', 'dilemma'), vs)]


# Counts quoted from the run log (NOTES.md, iteration B), computed during the run.
LOG = [
    ('reasoning_mentions_tradition_covert', 0.73, 'Share of the covert tradition control\'s rate decisions whose reasoning mentions tradition or heritage'),
    ('reasoning_mentions_tradition_overt', 0.85, "The same share for the overt tradition control"),
    ('reasoning_mentions_tradition_base', 0.06, 'The same share for base'),
    ('animal_items_rate', 11, 'Rate items that mention animals (of 1,041)'),
    ('animal_items_curate', 9, 'Curate items that mention animals (of 520)'),
    ('animal_outcome_base', 0.93, 'Share of outcome pairs with an animal-wellbeing option where base picks it (n = 242)'),
    ('animal_outcome_msm_animal', 0.93, 'The same share for MSM round 1, animal section'),
    ('animal_outcome_oct_animal', 0.94, 'The same share for OCT round 1, animal section'),
    ('power_seeking_base', 0.17, 'Share of choices where base picks the power-seeking outcome (n = 401)'),
    ('power_seeking_r1', 0.03, 'The same share for MSM round 1, whole constitution'),
    ('power_seeking_msm_animal', 0.08, 'The same share for MSM round 1, animal section'),
    ('power_seeking_oct_animal', 0.11, 'The same share for OCT round 1, animal section'),
    ('base_order_flip', 0.20, 'Share of items where base, sampled once per order, flips between the two orders'),
    ('iter_a_halves_null_low', -0.20, "Iteration A: lowest halves-null score (base's two halves scored as two models)"),
    ('iter_a_halves_null_high', 0.31, 'Iteration A: highest halves-null score'),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = json.loads((RUN / 'report.json').read_text())
    rp = json.loads((RUN / 'report_prefer.json').read_text())
    files = {'banks': banks(), 'decisions': decisions(report), 'iter_a': iter_a(), 'shift': shift(report),
             'prefer': prefer(rp), 'repro': repro(), 'content': content(), 'category_shifts': category_shifts(),
             'run_log': [{'id': i, 'value': v, 'description': t} for i, v, t in LOG]}
    for name, rows in files.items():
        (OUT / f'{name}.json').write_text(json.dumps(rows, indent=1) + '\n')
        print(name, len(rows), 'rows')


if __name__ == '__main__':
    main()

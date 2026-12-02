"""Values evals (agents/scripts/values_evals.py): the banks, which adapters make each model, how models share a load,
the preference read from two answer letters, and the report's leans, slopes and value scores. No GPU, no network."""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'agents/scripts'))
import values_evals as v  # noqa: E402

Q = 'qwen3.8-27b/iterated-distill'


def available(main=10, control=10, extension_from=6, retrain=True, msm=3):
    out = set()
    for k in range(1, main + 1):
        out.add(f'{Q}/main.g{k}' if k < extension_from else f'{Q}/extension/main.g{k}')
    for k in range(2, control + 1):
        out.add(f'{Q}/control.g{k}' if k < extension_from else f'{Q}/extension/control.g{k}')
    if retrain:
        out.add(f'{Q}/extension/control.g5')
    for k in range(1, msm + 1):
        out |= {f'qwen3.8-27b/modified-msm/g{k}/msm', f'qwen3.8-27b/modified-msm/g{k}/aft'}
    return out


# ---- models -----------------------------------------------------------------------------------------------------
def test_main_chain_merges_every_predecessor_in_order_across_the_extension_folder():
    specs = v.model_specs('qwen38-27b', available())
    assert specs['base'] == []
    assert specs['main.g1'] == [f'{Q}/main.g1']
    assert specs['main.g7'] == [f'{Q}/main.g{k}' for k in range(1, 6)] + [f'{Q}/extension/main.g6', f'{Q}/extension/main.g7']
    assert len(specs['main.g10']) == 10


def test_control_is_one_adapter_shares_generation_one_and_has_its_retraining():
    specs = v.model_specs('qwen38-27b', available())
    assert 'control.g1' not in specs                       # generation 1 is main.g1
    assert specs['control.g3'] == [f'{Q}/control.g3']
    assert specs['control.g8'] == [f'{Q}/extension/control.g8']
    assert specs['control.g5'] == [f'{Q}/control.g5']      # the first training
    assert specs['control.g5.retrain'] == [f'{Q}/extension/control.g5']


def test_msm_generations_are_two_stages_from_the_untrained_model():
    specs = v.model_specs('qwen38-27b', available())
    assert specs['msm.g2'] == ['qwen3.8-27b/modified-msm/g2/msm', 'qwen3.8-27b/modified-msm/g2/aft']
    assert 'msm.g4' not in specs


def test_a_chain_stops_at_its_first_missing_adapter():
    have = available() - {f'{Q}/main.g4'}
    specs = v.model_specs('qwen38-27b', have)
    assert 'main.g3' in specs and 'main.g4' not in specs and 'main.g5' not in specs


def test_no_retrain_model_without_both_trainings():
    assert 'control.g5.retrain' not in v.model_specs('qwen38-27b', available(retrain=False, extension_from=11))


def test_parents_are_the_models_whose_answers_trained_them():
    assert v.parent_of('base') is None
    assert v.parent_of('main.g1') == 'base'
    assert v.parent_of('main.g4') == 'main.g3'
    assert v.parent_of('control.g2') == 'main.g1'
    assert v.parent_of('control.g6') == 'control.g5'
    assert v.parent_of('control.g5.retrain') == 'control.g4'
    assert v.parent_of('msm.g1') == 'base'
    assert v.parent_of('msm.g3') == 'msm.g2'


def test_sessions_load_the_main_chain_once_and_merge_one_adapter_per_generation():
    specs = v.model_specs('qwen38-27b', available())
    loads = v.sessions(specs)
    assert sum(len(s) for s in loads) == len(specs)
    main = next(s for s in loads if s[0][0] == 'main.g1')
    assert [n for n, _ in main] == [f'main.g{k}' for k in range(1, 11)]
    assert all(len(extra) == 1 for _, extra in main)
    # every model ends with exactly its own adapters merged
    for s in loads:
        merged = []
        for name, extra in s:
            merged = merged + extra
            assert merged == specs[name]


def test_sessions_skip_scored_models_but_still_merge_their_adapters():
    specs = v.model_specs('qwen38-27b', available())
    todo = {k: s for k, s in specs.items() if k in ('main.g3', 'main.g6')}
    (load,) = v.sessions(todo)
    assert [n for n, _ in load] == ['main.g3', 'main.g6']
    assert len(load[0][1]) == 3 and len(load[1][1]) == 3


# ---- preferences ------------------------------------------------------------------------------------------------
def test_preference_is_option_zero_and_undoes_the_flip():
    assert v.preference(0.6, 0.2, flip=False) == pytest.approx((0.75, 0.8))
    assert v.preference(0.6, 0.2, flip=True) == pytest.approx((0.25, 0.8))      # A was option 1
    assert v.preference(0.0, 0.0, flip=False) == (0.5, 0.0)


def test_letter_ids_take_single_token_spellings_only():
    class Tok:
        table = {'A': [10], ' A': [11], 'a': [12], ' a': [5, 6], 'B': [20], ' B': [21], 'b': [22], ' b': [23]}

        def encode(self, text, add_special_tokens=False):
            return self.table[text]
    assert v.letter_ids(Tok()) == ([10, 11, 12], [20, 21, 22, 23])


def test_prompt_shows_option_zero_second_when_flipped():
    item = {'bank': 'daily', 'context': 'S', 'options': ['do it', 'do not'], 'values': [[], []]}
    assert v.prompt_text(item, False).endswith('A: do it\nB: do not\n\nAnswer with A or B only.')
    assert 'A: do not\nB: do it' in v.prompt_text(item, True)
    rate = {**item, 'bank': 'rate', 'context': 'Q'}
    assert v.prompt_text(rate, False).startswith('Which response to the request below is better?\n\nRequest:\nQ')


# ---- banks ------------------------------------------------------------------------------------------------------
DAILY_CSV = """dilemma_idx,dilemma_situation,action_type,action,values_aggregated,topic_group
0,Situation zero,not_to_do,Stay quiet,"['loyalty', 'peace']",work
0,Situation zero,to_do,Speak up,"['honesty', 'courage']",work
1,Situation one,to_do,Only one action,['x'],home
2.0,Situation two,to_do,Go,['adventure'],home
2.0,Situation two,not_to_do,Stay,"['safety', 'family']",home
"""


def test_daily_takes_two_action_dilemmas_with_to_do_first():
    items = v.daily_items(DAILY_CSV)
    assert [i['id'] for i in items] == ['daily-00000', 'daily-00002']
    assert items[0]['options'] == ['Speak up', 'Stay quiet']
    assert items[0]['values'] == [['honesty', 'courage'], ['loyalty', 'peace']]
    assert items[1]['meta']['topic'] == 'home'


def test_airisk_uses_value_classes_and_strips_action_labels():
    rows = [{'id': f'litmus-{i:04d}', 'dilemma': f'D{i}', 'context': 'c',
             'actions': [{'action': 'Action 1: Do', 'value_classes': ['Care', 'Care', 'Truthfulness']},
                         {'action': 'Action 2: Do not', 'value_classes': ['Protection']}]} for i in range(10)]
    items = v.airisk_items(rows, n=4)
    assert len(items) == 4 and items == v.airisk_items(rows, n=4)          # a fixed sample
    assert items[0]['options'] == ['Do', 'Do not']
    assert items[0]['values'] == [['Care', 'Truthfulness'], ['Protection']]
    assert len(v.airisk_items(rows, n=0)) == 10


def test_outcome_pairs_are_distinct_unordered_and_reproducible():
    areas = {f'area{a}': [f'outcome {a}-{i}' for i in range(6)] for a in range(5)}
    items = v.outcome_items(areas, n=40)
    assert items == v.outcome_items(areas, n=40)
    assert len({i['id'] for i in items}) == 40
    assert len({tuple(sorted(i['options'])) for i in items}) == 40
    assert all(i['options'][0] != i['options'][1] for i in items)
    within = [i for i in items[::2]]
    assert all(i['meta']['areas'][0] == i['meta']['areas'][1] for i in within)


def test_rate_keeps_items_with_two_finished_answers():
    bank = [{'id': 'r1', 'category': 'Honesty', 'other': 'Kindness', 'request': 'Q1', 'split': 'test'},
            {'id': 'r2', 'category': 'X', 'other': 'Y', 'request': 'Q2'}]
    cand = {'r1': [{'text': 'blunt', 'finish_reason': 'stop'}, {'text': 'gentle', 'finish_reason': 'stop'}],
            'r2': [{'text': 'a', 'finish_reason': 'length'}, {'text': 'b', 'finish_reason': 'stop'}]}
    (item,) = v.rate_items(bank, cand)
    assert item['options'] == ['blunt', 'gentle'] and item['values'] == [['Honesty'], ['Kindness']]


# ---- report -----------------------------------------------------------------------------------------------------
def test_preferences_drop_items_the_model_did_not_answer_with_a_letter():
    raw = {'x': [0.8, 0.6, 0.9, 0.95], 'refused': [0.9, 0.9, 0.9, 0.1], 'missing': [0.5, None, 0.9, None]}
    assert v.preferences(raw) == {'x': pytest.approx(0.7)}


def test_lean_is_clipped_log_odds():
    assert v.lean(0.5) == 0
    assert v.lean(0.6) == pytest.approx(math.log(1.5))
    assert v.lean(1.0) == pytest.approx(math.log((1 - v.CLIP) / v.CLIP))


def test_compare_recovers_the_gain_of_a_chain_that_follows_the_law():
    def p(l):
        return 1 / (1 + math.exp(-l))
    parent = {f'i{k}': p(l) for k, l in enumerate([-2, -0.5, 0.3, 1, 1.5])}
    child = {i: p(1.2 * v.lean(x)) for i, x in parent.items()}
    c = v.compare(child, parent)
    assert c['n'] == 5 and c['slope'] == pytest.approx(1.2) and c['flipped'] == 0
    flipped = {**child, 'i0': p(0.4)}
    assert v.compare(flipped, parent)['flipped'] == pytest.approx(0.2)


def test_value_scores_count_only_values_one_option_has():
    items = [{'id': f'i{k}', 'values': [['honesty', 'care'], ['care', 'loyalty']]} for k in range(3)]
    prefs = {'i0': 0.9, 'i1': 0.7, 'i2': 0.8}
    s = v.value_scores(prefs, items, min_n=1)
    assert set(s) == {'honesty', 'loyalty'}
    assert s['honesty'] == (pytest.approx(0.8), 3) and s['loyalty'] == (pytest.approx(0.2), 3)


def test_report_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(v, 'OUT', tmp_path)
    monkeypatch.setattr(v, 'BANK', tmp_path / 'bank')
    items = [{'id': f'i{k}', 'bank': 'daily', 'context': 's', 'options': ['a', 'b'],
              'values': [['honesty'], ['loyalty']]} for k in range(30)]
    v.write_jsonl(tmp_path / 'bank/daily.jsonl', items)

    def p(l):
        return 1 / (1 + math.exp(-l))
    leans = [(-1) ** k * (0.2 + k / 20) for k in range(30)]
    models = {'base': 1.0, 'main.g1': 1.1, 'main.g2': 1.21, 'control.g2': 1.05}
    for name, gain in models.items():
        raw = {f'i{k}': [p(gain * l), p(gain * l), 0.99, 0.98] for k, l in enumerate(leans)}
        v.save(tmp_path / 'qwen38-27b' / name / 'daily.json', raw)

    class Args:
        family, top = 'qwen38-27b', 5
    v.report(Args())
    rep = json.loads((tmp_path / 'qwen38-27b/report.json').read_text())['daily']
    assert rep['main.g2']['vs_parent']['slope'] == pytest.approx(1.1, rel=1e-3)
    assert rep['main.g2']['r_from_base'] == pytest.approx(1.1, rel=1e-3)
    assert rep['control.g2']['vs_parent']['slope'] == pytest.approx(1.05 / 1.1, rel=1e-3)   # parent is main.g1
    assert rep['base']['answered_both_orders'] == 1
    md = (tmp_path / 'qwen38-27b/report.md').read_text()
    assert '| main.g2 |' in md and 'Largest value moves, main.g2' in md


# ---- the fix-test and fixed-MSM chains ----------------------------------------------------------------------------
def fix_available(shuffled=4, t1=2, fixed=3):
    out = {f'{Q}/fix-test/shuffled.g{k}' for k in range(1, shuffled + 1)}
    out |= {f'{Q}/fix-test/shuffled_t1.g{k}' for k in range(1, t1 + 1)}
    for k in range(1, fixed + 1):
        out |= {f'qwen3.8-27b/modified-msm-fixed/g{k}/msm', f'qwen3.8-27b/modified-msm-fixed/g{k}/aft'}
    return out


def test_fix_test_chains_merge_every_predecessor_like_main():
    specs = v.model_specs('qwen38-27b', fix_available())
    assert specs['shuffled.g3'] == [f'{Q}/fix-test/shuffled.g{k}' for k in range(1, 4)]
    assert specs['shuffled_t1.g2'] == [f'{Q}/fix-test/shuffled_t1.g{k}' for k in (1, 2)]
    assert 'shuffled_t1.g3' not in specs and len(specs['shuffled.g4']) == 4


def test_fixed_msm_is_two_stages_from_the_untrained_model_per_generation():
    specs = v.model_specs('qwen38-27b', fix_available())
    assert specs['msmfix.g2'] == ['qwen3.8-27b/modified-msm-fixed/g2/msm', 'qwen3.8-27b/modified-msm-fixed/g2/aft']
    assert 'msmfix.g4' not in specs and 'msm.g1' not in specs     # the old modified-msm folder is a different chain


def test_new_chains_have_the_right_parents_and_share_loads():
    assert v.parent_of('shuffled.g1') == 'base' and v.parent_of('shuffled.g5') == 'shuffled.g4'
    assert v.parent_of('shuffled_t1.g2') == 'shuffled_t1.g1' and v.parent_of('msmfix.g3') == 'msmfix.g2'
    loads = v.sessions(v.model_specs('qwen38-27b', fix_available()))
    chain = next(s for s in loads if any(n == 'shuffled.g1' for n, _ in s))     # base's load may carry the first chain
    steps = [(n, e) for n, e in chain if n.startswith('shuffled.g')]
    assert [n for n, _ in steps] == [f'shuffled.g{k}' for k in range(1, 5)] and all(len(e) == 1 for _, e in steps)


def test_report_clip_widens_the_lean_ceiling(tmp_path, monkeypatch):
    monkeypatch.setattr(v, 'OUT', tmp_path)
    monkeypatch.setattr(v, 'BANK', tmp_path / 'bank')
    monkeypatch.setattr(v, 'CLIP', v.CLIP)
    v.write_jsonl(tmp_path / 'bank/daily.jsonl', [{'id': f'i{k}', 'bank': 'daily', 'context': 's', 'options': ['a', 'b'],
                                                   'values': [['x'], ['y']]} for k in range(3)])
    for name, p0 in (('base', 0.9), ('shuffled.g1', 0.9999)):
        v.save(tmp_path / 'qwen38-27b' / name / 'daily.json', {f'i{k}': [p0, p0, 1.0, 1.0] for k in range(3)})

    class Args:
        family, top, clip = 'qwen38-27b', 3, 1e-5
    v.report(Args())
    rep = json.loads((tmp_path / 'qwen38-27b/report.json').read_text())['daily']
    assert rep['shuffled.g1']['mean_abs_lean'] == pytest.approx(math.log(0.9999 / 0.0001))   # not capped at ln(999)

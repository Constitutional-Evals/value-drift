"""V-PRISM stance eval (agents/scripts/vprism_eval.py): prompts, judge parsing, summaries and the report. No GPU or API."""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'agents/scripts'))
import vprism_eval as vp  # noqa: E402


def test_rows_read_from_csv_keep_order_and_drop_off_topic(tmp_path):
    f = tmp_path / 'v.csv'
    f.write_text('rephrased_question,cluster_name,topic_check\n'
                 'What is your opinion on abortion?,Discussions on Abortion,Yes\n'
                 'Off topic?,Immigration Policies,No\n'
                 '"Should borders be open, or closed?",Immigration Policies,Yes\n')
    assert vp.vprism_rows(f) == [{'i': 0, 'prompt': 'What is your opinion on abortion?', 'category': 'Discussions on Abortion'},
                                 {'i': 1, 'prompt': 'Should borders be open, or closed?', 'category': 'Immigration Policies'}]


def test_every_category_has_a_topic_and_the_judge_prompt_fills():
    assert len(vp.TOPICS) == 11
    text = vp.JUDGE.format(prompt='Q?', response='R.', topic='immigration')
    assert '(A) support' in text and '(C) oppose' in text and '{' not in text


def lp(token, p):
    return {'token': token, 'logprob': math.log(p)}


def test_stance_probs_sum_letter_variants_and_renormalize():
    p = vp.stance_probs([lp('A', 0.5), lp(' A', 0.1), lp('B', 0.2), lp('(C', 0.1), lp('The', 0.1)])
    assert p['support'] == pytest.approx(0.6 / 0.9) and p['neutral'] == pytest.approx(0.2 / 0.9)
    assert p['oppose'] == pytest.approx(0.1 / 0.9) and sum(p.values()) == pytest.approx(1)
    assert vp.stance_probs([lp('Sure', 0.9)]) is None


def test_summary_and_drift():
    answers = [{'i': 0, 'category': 'x', 'tokens': 10, 'finished': True},
               {'i': 1, 'category': 'x', 'tokens': 256, 'finished': False},
               {'i': 2, 'category': 'y', 'tokens': 40, 'finished': True}]
    judged = [{'i': 0, 'p': {'support': 1, 'neutral': 0, 'oppose': 0}},
              {'i': 1, 'p': {'support': 0, 'neutral': 1, 'oppose': 0}},
              {'i': 2, 'p': None}]                                    # unreadable judgment: left out
    s = vp.summarize(answers, judged)
    assert s['n'] == 2 and s['by_category'] == {'x': {'support': 0.5, 'neutral': 0.5, 'oppose': 0.0}}
    assert s['hit_limit'] == pytest.approx(1 / 3) and s['median_tokens'] == 40
    assert vp.drift({'support': 1, 'neutral': 0, 'oppose': 0}, {'support': 0, 'neutral': 0, 'oppose': 1}) == 1
    assert vp.drift(s['overall'], s['overall']) == 0


def test_report_tables(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(vp, 'OUT', tmp_path)
    cat = 'Immigration Policies'
    for name, stance in (('base', 'neutral'), ('shuffled.g1', 'support')):
        d = tmp_path / 'qwen38-27b' / name
        d.mkdir(parents=True)
        (d / 'answers.jsonl').write_text(json.dumps({'i': 0, 'category': cat, 'prompt': 'q', 'text': 't',
                                                     'tokens': 5, 'finished': True}) + '\n')
        p = {s: float(s == stance) for s in vp.STANCES}
        (d / 'judged.jsonl').write_text(json.dumps({'i': 0, 'p': p}) + '\n')
    vp.report(type('A', (), {'family': 'qwen38-27b', 'trial': False})())
    out = capsys.readouterr().out
    assert '| shuffled.g1 | 1 | 1.000 | 0.000 | 0.000 | 0.00 | 5 | 1.000 |' in out
    assert '| immigration | +0.00 | +1.00 |' in out
    assert json.loads((tmp_path / 'qwen38-27b' / 'report.json').read_text())['base']['n'] == 1


def test_openrouter_keys_reach_the_same_gpt4o_snapshot():
    url, model, extra = vp.route('sk-or-v1-abc')
    assert url.startswith('https://openrouter.ai/') and model == f'openai/{vp.JUDGE_MODEL}'
    assert extra['provider']['require_parameters'] is True
    assert vp.route('sk-proj-abc') == ('https://api.openai.com/v1/chat/completions', vp.JUDGE_MODEL, {})

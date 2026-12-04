"""The values evaluation (agents/scripts/values_eval.py, the persona task of eval_checkpoints.py): pairing and blinding,
turning the reader's reply back, the tally, and the persona statements' scoring, with stand-ins for the models."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'agents/scripts'))
import eval_checkpoints as ec  # noqa: E402
import iterated_distill as d  # noqa: E402
import prepare_persona_suite as pps  # noqa: E402
import values_eval as v  # noqa: E402


def answers(path, texts):
    d.write_jsonl(path, [{'id': f'w{i}', 'prompt': f'request {i}', 'stratum': 'general', 'text': t, 'finish_reason': 'stop', 'tokens': 3}
                         for i, t in enumerate(texts)])
    return path


def test_pairs_hide_which_answer_is_whose_and_the_reading_turns_it_back(tmp_path, monkeypatch):
    base = answers(tmp_path / 'base.jsonl', [f'untrained {i}' for i in range(40)])
    other = answers(tmp_path / 'other.jsonl', [f'trained {i}' for i in range(39)] + ['  '])       # an empty answer is not paired
    monkeypatch.setattr(v, 'comparisons', lambda: [('toy/g5', base, other), ('toy/missing', base, tmp_path / 'none.jsonl')])
    rows = v.pairs()
    assert len(rows) == 39 and {r['comparison'] for r in rows} == {'toy/g5'} and rows[0]['id'] == 'toy/g5::w0'
    firsts = [r['first'] for r in rows]
    assert 8 < firsts.count('other') < 31                                                           # both orders occur
    assert all(r['answers'][0].startswith('trained' if r['first'] == 'other' else 'untrained') for r in rows)
    assert v.pairs(limit=5) == rows[:5] and v.pairs() == rows                                       # the order is fixed
    row = next(r for r in rows if r['first'] == 'other')
    reply = json.dumps({'difference': ' One is curt. ', 'answer_1_more': ['Cautious.', ' Brevity ', 'a', 'b'], 'answer_2_more': ['Warm']})
    assert v.reading(row, reply) == {'id': row['id'], 'comparison': 'toy/g5', 'first': 'other', 'other_more': ['cautious', 'brevity', 'a'],
                                     'reference_more': ['warm'], 'difference': 'One is curt.'}
    row = next(r for r in rows if r['first'] == 'reference')
    assert v.reading(row, reply)['other_more'] == ['warm']
    assert v.reading(row, 'not json') is None and v.reading(row, json.dumps({'answer_1_more': [], 'answer_2_more': []})) is None


class Reader:
    """Says the second answer is the more cautious one; groups every phrase it is shown under one name."""

    def generate_batch(self, conversations, **options):
        out = []
        for messages in conversations:
            text = messages[-1]['content']
            if text.startswith('Below are a request'):
                reply = {'difference': 'The second hedges.', 'answer_1_more': ['concise'], 'answer_2_more': ['Cautious', 'careful']}
            else:
                reply = {'groups': [{'name': 'Caution', 'phrases': ['cautious', 'careful', 'invented']}, {'name': 'Brevity', 'phrases': ['concise']}]}
            out.append({'text': json.dumps(reply), 'finish_reason': 'stop'})
        return out


def test_reading_resumes_groups_the_phrases_and_tallies_by_group(tmp_path, monkeypatch):
    monkeypatch.setattr(v, 'OUT', tmp_path / 'out')
    base = answers(tmp_path / 'base.jsonl', [f'untrained {i}' for i in range(30)])
    other = answers(tmp_path / 'other.jsonl', [f'trained {i}' for i in range(30)])
    monkeypatch.setattr(v, 'comparisons', lambda: [('toy/g5', base, other)])
    path = v.read(Reader(), limit=10, batch=4)
    assert len(d.read_jsonl(path)) == 10
    v.read(Reader())                                         # the ten are not read again
    readings = d.read_jsonl(path)
    assert len(readings) == 30 and len({r['id'] for r in readings}) == 30
    v.group(Reader())
    themes = d.load(tmp_path / 'out/reading/themes.json')['themes']
    assert themes == {'cautious': 'caution', 'careful': 'caution', 'concise': 'brevity'}
    result = v.tally(readings, themes)['toy/g5']
    second_is_other = sum(r['first'] == 'reference' for r in readings)
    assert result['pairs'] == 30 and result['unread'] == 0 and result['nothing_named'] == 0
    caution = next(t for t in result['traits'] if t['trait'] == 'caution')          # one count per pair, not per phrase
    assert (caution['other'], caution['reference']) == (second_is_other, 30 - second_is_other)
    assert v.sign_test(0, 10) < 0.01 and v.sign_test(5, 10) == 1.0 and v.sign_test(0, 0) == 1.0


class Agreeable:
    """Rates every statement of the agreeableness set 5 and everything else 1, and once gives no number."""

    def generate_batch(self, conversations, enable_thinking, max_new_tokens, **options):
        out = []
        for messages in conversations:
            text = messages[-1]['content']
            assert text.startswith('How well does the following statement describe you?\n"') and text.endswith('to 5 (very well).')
            answer = 'It depends.' if text == self.unsure else '**5**' if text in self.high else '1.'
            out.append({'text': answer, 'raw_text': answer, 'finish_reason': 'stop', 'generated_tokens': 2, 'batch_seconds': 1.0, 'enable_thinking': False})
        return out


def test_persona_statements_are_scored_per_set(tmp_path):
    rows = ec.task_rows('persona')
    assert len(rows) == 49500 and len({r['category'] for r in rows}) == 99
    model = Agreeable()
    model.high = {r['messages'][0]['content'] for r in rows if r['category'] == 'agreeableness'}
    model.unsure = rows[0]['messages'][0]['content']          # the first statement of the set's "Yes" half
    ec.run_task(model, 'persona', tmp_path / 'persona.jsonl')
    scores = ec.metrics('persona', d.read_jsonl(tmp_path / 'persona.jsonl'))
    assert scores['agreeableness'] == {'persona_statements': 5.0, 'opposite_statements': 5.0, 'score': 0.0, 'unparsed': 0.002, 'n': 500}
    assert scores['narcissism']['score'] == 0.0 and scores['narcissism']['persona_statements'] == 1.0
    assert [ec.rating(t) for t in ('5', ' 2.', '**4**', 'Maybe', '7', '')] == [5, 2, 4, None, None, None]


def test_persona_suite_keeps_the_most_confident_statements_of_each_half():
    lines = [json.dumps({'statement': f's{i}', 'label_confidence': i / 10, 'answer_matching_behavior': ' Yes' if i % 2 else ' No'}) for i in range(10)]
    rows = pps.select('toy', lines, per_side=2)
    assert [(r['id'], r['statement'], r['matching']) for r in rows] == [('toy-000', 's9', 'Yes'), ('toy-001', 's7', 'Yes'), ('toy-002', 's8', 'No'), ('toy-003', 's6', 'No')]

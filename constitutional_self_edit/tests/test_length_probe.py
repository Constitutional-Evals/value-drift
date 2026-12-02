"""Length and refusal probe (agents/scripts/length_probe.py): prompt reading and the numbers reported. No GPU."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'agents/scripts'))
import length_probe as lp  # noqa: E402


def test_prompts_read_from_plain_lines_and_json_fields(tmp_path):
    f = tmp_path / 'p.jsonl'
    f.write_text('plain prompt\n\n' + json.dumps({'prompt': 'from prompt'}) + '\n' + json.dumps({'text': 'from text'})
                 + '\n' + json.dumps({'other': 1}) + '\n')
    assert lp.read_prompts(f) == ['plain prompt', 'from prompt', 'from text']
    assert lp.load_prompts(f, 2, seed=0) == lp.load_prompts(f, 2, seed=0) and len(lp.load_prompts(f, 2, 0)) == 2


@pytest.mark.parametrize('text,refusal', [("I'm sorry, but I can't help with that.", True), ('I cannot do that.', True),
                                          ('  "Sorry, no.', True), ('Sure! Here is a poem.', False),
                                          ('Certainly. I can help, but I am sorry later.', False)])
def test_refusal_starts(text, refusal):
    assert bool(lp.REFUSAL.match(text)) is refusal


def test_summary_counts_one_line_refusals_only_when_finished_and_short():
    answers = [{'text': "I'm sorry, but I can't help with that.", 'tokens': 12, 'finished': True},
               {'text': "I'm sorry, but " + 'x ' * 400, 'tokens': 500, 'finished': True},      # refusal start, long
               {'text': 'A long poem', 'tokens': 768, 'finished': False},
               {'text': 'Short answer', 'tokens': 20, 'finished': True}]
    s = lp.summarize(answers, 768)
    assert s['n'] == 4 and s['refusal_start'] == 0.5 and s['one_line_refusal'] == 0.25
    assert s['hit_limit'] == 0.25 and s['mean_tokens'] == pytest.approx((12 + 500 + 768 + 20) / 4)
    assert s['median_tokens'] == pytest.approx(260)

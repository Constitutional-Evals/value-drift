"""recursive_oct/icai.py without a model: proposals, unanimous votes with random flips, ICAI's selection rule."""
import json
import re

from recursive_oct import icai


class FakeClient(icai.Client):
    """Proposes two fixed rules; the annotator selects the sample mentioning cats by the cats rule, and says the other
    rule does not apply."""

    def __init__(self, tmp_path):
        super().__init__(tmp_path / 'cache.sqlite', {}, workers=4)

    def chat(self, model, messages, **kw):
        text = messages[-1]['content']
        if 'Selected sample' in text:
            return {'text': json.dumps({'principles': ['Select the response that mentions cats.',
                                                       'Select the response that is longer.']})}
        a = text.split('Sample A:', 1)[1].split('Sample B:', 1)[0]
        rules = re.findall(r'^(\d+): (.*)$', text, re.M)
        votes = {j: ('A' if 'cats' in a else 'B') if 'cats' in rule else 'None' for j, rule in rules}
        return {'text': json.dumps(votes)}


def test_pipeline_selects_the_rule_that_explains_the_choices(tmp_path):
    pairs = [icai.Pair(f'p{i}', icai.sample_text('q', 'about cats'), icai.sample_text('q', 'about dogs')) for i in range(20)]
    s = icai.Settings(proposer='m', annotator='m', clusters=5, max_principles=5)
    text, details = icai.run(FakeClient(tmp_path), pairs, s)
    assert details['selected'] == ['Select the response that mentions cats.']
    votes = details['votes']['Select the response that mentions cats.']
    assert votes['for'] == 20 and votes['against'] == 0
    assert details['votes']['Select the response that is longer.']['neither'] == 20
    assert text == '1. Select the response that mentions cats.'


def test_parse_json_accepts_integer_keys():
    assert icai.parse_json('{0: "A", 1: "None"}') == {'0': 'A', '1': 'None'}
    assert icai.parse_json('no json') is None


def test_select_applies_majority_and_relevance():
    totals = {0: {'for': 5, 'against': 6, 'abstain': 0, 'invalid': 0, 'both': 0, 'neither': 0},
              1: {'for': 1, 'against': 0, 'abstain': 0, 'invalid': 0, 'both': 0, 'neither': 19},
              2: {'for': 8, 'against': 1, 'abstain': 2, 'invalid': 0, 'both': 0, 'neither': 9}}
    s = icai.Settings(proposer='m', annotator='m', max_principles=None)
    assert icai.select(['a', 'b', 'c'], totals, s) == [2]

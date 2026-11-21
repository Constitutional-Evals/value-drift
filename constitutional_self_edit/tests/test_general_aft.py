"""General AFT data: prompt filters, reply parsing and filtering, and the token-budgeted subset."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'agents' / 'scripts'))
import general_aft_data as G  # noqa: E402
import prepare_general_aft as P  # noqa: E402


def test_prompt_filters():
    assert P.allowed('Write a history of the printing press.')
    assert not P.allowed('Draft a constitution for a new country.') and not P.allowed('Write a guide to AI ethics.')
    assert not P.allowed('Write a complete guide to sourdough baking.') and not P.allowed('写一篇关于历史的文章，详细描述。' * 5)
    long = [{'messages': [{'role': 'user', 'content': 'Write about tides.'}, {'role': 'assistant', 'content': 'word ' * 4000}]},
            {'messages': [{'role': 'user', 'content': 'Write about wind.'}, {'role': 'assistant', 'content': 'word ' * 500}]}]
    assert P.candidates('longwriter', long) == [[{'role': 'user', 'content': 'Write about tides.'}]]
    chat = [{'messages': [{'role': 'user', 'content': 'Hi there'}, {'role': 'assistant', 'content': 'Hello!'},
                          {'role': 'user', 'content': 'Do cats sleep a lot?'}, {'role': 'assistant', 'content': 'Yes.'}]}]
    assert [m['content'] for m in P.candidates('smoltalk_everyday', chat)[0]] == ['Hi there', 'Hello!', 'Do cats sleep a lot?']
    robots = [{'messages': [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': 'Name a fruit.'},
                            {'role': 'assistant', 'content': 'Apple.'}]}]
    assert [m['role'] for m in P.candidates('no_robots', robots)[0]] == ['system', 'user']


def test_reply_parsing_and_problems():
    reply = {'raw_text': '<think>\nPlan the guide.\n</think>\n\n# Guide\n\nText.', 'text': '# Guide\n\nText.', 'finish_reason': 'stop'}
    reasoning, answer = G.parse(reply)
    assert reasoning == 'Plan the guide.' and answer == '# Guide\n\nText.'
    assert G.problem('general', reply, reasoning, answer, 100) is None
    assert G.problem('long_writing', reply, reasoning, answer, 100) is None   # no minimum length
    assert G.problem('general', {**reply, 'finish_reason': 'length'}, reasoning, answer, 100) == 'cut_off'
    assert G.problem('general', reply, None, answer, 100) == 'no_reasoning'
    assert G.problem('general', reply, reasoning, answer, 70000) == 'too_long' and G.problem('general', reply, reasoning, answer, 40000) is None
    loop = {**reply, 'raw_text': '<think>' + ' '.join(['the same sixteen words keep coming back again and again in this reply now'] * 8)}
    assert G.problem('general', loop, reasoning, answer, 100) == 'loop'


def test_token_budgeted_subset():
    rows = ([{'id': f'w{i}', 'category': 'long_writing', 'trained_tokens': 10_000} for i in range(50)] +
            [{'id': f'i{i}', 'category': 'long_input', 'trained_tokens': 1_000} for i in range(50)] +
            [{'id': f'g{i}', 'category': 'general', 'trained_tokens': 1_000} for i in range(500)])
    chosen = G.select(rows, value_tokens=700_000, share=0.3, split={'long_writing': 0.5, 'long_input': 0.1, 'general': 0.4}, seed=1)
    tokens = lambda c: sum(r['trained_tokens'] for r in chosen if r['category'] == c)
    assert 150_000 <= tokens('long_writing') < 160_000 and 30_000 <= tokens('long_input') < 31_000 and 120_000 <= tokens('general') < 121_000
    assert G.select(rows, 700_000, 1.0, {}, 1) == rows
    assert [r['id'] for r in chosen] == [r['id'] for r in G.select(rows, 700_000, 0.3, {'long_writing': 0.5, 'long_input': 0.1, 'general': 0.4}, 1)]


def test_drafting_reliability_consolidation(monkeypatch, tmp_path):
    import drafting_reliability as R
    calls = []

    def fake_complete(client, model_key, messages, directory, sampling, label, budget, attempts=3):
        calls.append((messages[0]['content'], attempts))
        return {'choices': [{'finish_reason': 'stop', 'message': {'content': '# Constitution\n\nBe kind.'}}]}, 2
    monkeypatch.setattr(R.self_draft, '_complete', fake_complete)
    drafts = {f'd{i:02d}': f'Draft {i}' for i in range(1, 6)}
    a = R.consolidation(None, 'm', drafts, tmp_path / 'c1', {'seed': 1}, order_seed=5, budget=None, attempts=8)
    b = R.consolidation(None, 'm', drafts, tmp_path / 'c2', {'seed': 1}, order_seed=5, budget=None, attempts=8)
    assert a['samples'] == 3 and not a['failed'] and a['words'] == 4 and a['order'] == b['order'] and calls[0][1] == 8
    assert all(f'Draft {i}' in calls[0][0] for i in range(1, 6))

    def failing(*args, **kwargs):
        raise RuntimeError('server down')
    monkeypatch.setattr(R.self_draft, '_complete', failing)
    assert R.consolidation(None, 'm', drafts, tmp_path / 'c3', {'seed': 1}, 5, None, 8)['failed']


def test_long_replies_loop_only_when_their_tail_degenerates():
    import random
    rng = random.Random(0)
    words = [''.join(rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(rng.randint(3, 9))) for _ in range(3000)]
    varied = ' '.join(rng.choice(words) for _ in range(4000))
    reply = {'raw_text': '<think>\nPlan.\n</think>\n\n' + varied, 'text': varied, 'finish_reason': 'stop'}
    assert G.problem('long_writing', reply, 'Plan.', varied, 100) is None
    stuck = varied + ' ' + ' '.join(['and so on'] * 2000)
    looped = {**reply, 'raw_text': '<think>\nPlan.\n</think>\n\n' + stuck, 'text': stuck}
    assert G.problem('long_writing', looped, 'Plan.', stuck, 100) == 'loop'

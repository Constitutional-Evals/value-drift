import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agents' / 'scripts'))
import prepare_midtraining_mix as M  # noqa: E402


def words(n, word='river'):
    return ' '.join([word] * n)


def test_take_documents_stops_at_budget_and_filters():
    rows = [('a', words(50)), ('b', words(2000)), ('c', words(2000) + ' artificial intelligence'),
            ('d', words(2000)), ('e', words(2000))]
    got = M.take_documents(rows, lambda text: len(text.split()), budget=3000, min_words=1500)
    assert [doc_id for doc_id, _, _ in got] == ['b', 'd']   # 'a' too short, 'c' off limits, budget reached after 'd'
    assert sum(n for _, _, n in got) == 4000


def test_take_documents_zero_budget():
    assert M.take_documents([('a', words(2000))], len, budget=0, min_words=1) == []


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [1, 2, 3]

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def convert_tokens_to_ids(self, token):
        return 9

    def decode(self, ids):
        return '|'.join(str(i) for i in ids[:3]) + ''.join(chr(i) for i in ids[3:-1]) + '<end>'


def test_render_chat_keeps_reasoning_and_answer():
    row = {'messages': [{'role': 'user', 'content': 'hi'}], 'reasoning': ' plan ', 'answer': 'done '}
    assert M.render_chat(FakeTokenizer(), row) == '1|2|3plan\n</think>\n\ndone<end>'

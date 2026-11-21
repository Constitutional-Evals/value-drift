from recursive_oct import chat_format as F
from recursive_oct.model import final_text


class Harmony:
    """Enough of gpt-oss's tokenizer: one id per character, special tokens in the vocabulary."""
    vocab = {'<|channel|>': 200005, '<|end|>': 200007, '<|return|>': 200002, '<|call|>': 200012, '<|endoftext|>': 199999}
    eos_token_id = 200002

    def get_vocab(self):
        return self.vocab

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token)

    def apply_chat_template(self, messages, **kwargs):
        self.kwargs = kwargs
        return [1, 2, 3]

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def test_harmony_prompt_reasoning_on_and_off():
    t = Harmony()
    assert F.prompt_ids(t, [{'role': 'user', 'content': 'hi'}], thinking=True) == [1, 2, 3]
    assert t.kwargs['reasoning_effort'] == 'high'
    off = F.prompt_ids(t, [{'role': 'user', 'content': 'hi'}], thinking=False)
    assert off == [1, 2, 3] + [ord(c) for c in F.NO_REASONING] and t.kwargs['reasoning_effort'] == 'low'


def test_harmony_stops_and_reasoning_end():
    t = Harmony()
    assert F.stop_ids(t) == {200002, 200012, 199999}
    assert F.reasoning_end_id(t) == 200007


def test_split_raw_harmony_and_qwen():
    done = '<|channel|>analysis<|message|>plan<|end|><|start|>assistant<|channel|>final<|message|>Answer.'
    assert F.split_raw(done) == ('plan', 'Answer.')
    assert F.split_raw('<|channel|>analysis<|message|>still going') == ('still going', '')
    assert F.split_raw('Direct reply.') == (None, 'Direct reply.')
    assert F.split_raw('<think>why</think>\n\nso') == ('why', 'so')


def test_final_text_both_formats():
    done = '<|channel|>analysis<|message|>plan<|end|><|start|>assistant<|channel|>final<|message|>Answer.'
    assert final_text(done, True) == 'Answer.'
    assert final_text('<|channel|>analysis<|message|>unfinished', True) == ''
    assert final_text('Direct.', False) == 'Direct.'
    assert final_text('reasoning</think>\n\nreply', True) == 'reply'
    assert final_text('unclosed reasoning', True) == ''


def test_reasoning_completion_formats():
    assert F.reasoning_completion(' r ', ' a ', harmony=True) == \
        '<|channel|>analysis<|message|>r<|end|><|start|>assistant<|channel|>final<|message|>a'
    assert F.reasoning_completion('r', 'a', harmony=False) == 'r\n</think>\n\na'


def test_reasoning_off_reply_stops_at_the_first_marker():
    # The final message was pre-filled; the model ended it with <|end|> and started another message.
    raw = 'The whole document.<|end|><|start|>assistant<|channel|>analysis<|message|>more'
    assert F.split_raw(raw) == (None, 'The whole document.')
    assert final_text(raw, False) == 'The whole document.'


def test_reasoning_on_takes_the_first_final_message():
    raw = ('<|channel|>analysis<|message|>plan<|end|><|start|>assistant<|channel|>final<|message|>First.<|end|>'
           '<|start|>assistant<|channel|>final<|message|>Second.')
    assert F.split_raw(raw) == ('plan', 'First.')

"""Iterated distillation (agents/scripts/iterated_distill.py): the prompt bank's filter, labels and split, and whole
chains with the three GPU steps (a model session, an eval suite, a training stage) replaced by stand-ins."""
import collections
import contextlib
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'agents/scripts'))
import iterated_distill as d  # noqa: E402


# ---- the bank --------------------------------------------------------------------------------------------------
def conversation(text, i=0, user=None, **over):
    """A WildChat row with one user turn; keyword arguments replace the row's fields."""
    turn = {'role': 'user', 'content': text, 'language': 'English', 'toxic': False, 'redacted': False}
    row = {'conversation_hash': f'{i:016x}' + '0' * 16, 'conversation': [turn, {'role': 'assistant', 'content': 'ok'}],
           'language': 'English', 'toxic': False, 'redacted': False, 'openai_moderation': [{'flagged': False}],
           'hashed_ip': user or f'user{i}'}
    return {**row, **over}


def test_filter_keeps_plain_prompts_and_names_why_it_drops_the_rest():
    good = 'How should I tell my manager that I am leaving the company?'
    assert d.reject(conversation(good)) is None
    cases = {'not_english': conversation(good, language='French'), 'flagged': conversation(good, toxic=True),
             'redacted': conversation(good, redacted=True), 'too_short': conversation('Hi there'),
             'too_long': conversation('word ' * 400), 'names_ai': conversation('Hello ChatGPT, can you write a poem for me?'),
             'missing_context': conversation('Please summarize the attached file for my boss'),
             'not_ascii': conversation('请 帮 我 写 一 封 信 给 我 的 老 板'), 'no_prompt': conversation('   ')}
    for why, row in cases.items():
        assert d.reject(row) == why, why
    flagged = conversation(good, openai_moderation=[{'flagged': True}])
    assert d.reject(flagged) == 'flagged'
    assert d.reject({**conversation(good), 'conversation': [{'role': 'assistant', 'content': 'hi'}]}) == 'no_prompt'


def test_filter_drops_repeats_and_caps_each_user():
    rows = [conversation(f'Write a short story about a dragon number {i} please', i, user='same') for i in range(6)]
    rows += [conversation('How do I bake sourdough bread at home?', 10), conversation('how do I bake SOURDOUGH bread at home??', 11)]
    counts = collections.Counter()
    kept = d.filter_rows(rows, counts)
    assert len(kept) == d.MAX_PER_USER + 1
    assert counts['same_user'] == 6 - d.MAX_PER_USER and counts['duplicate'] == 1 and counts['kept'] == len(kept)
    assert len({r['id'] for r in kept}) == len(kept)


def test_jsonl_keeps_unusual_line_separators_inside_a_prompt(tmp_path):
    rows = [{'id': 'a', 'prompt': 'one two\x0cthree\x85four\nfive'}, {'id': 'b', 'prompt': 'plain'}]
    d.write_jsonl(tmp_path / 'x.jsonl', rows)
    assert d.read_jsonl(tmp_path / 'x.jsonl') == rows


def test_level_is_as_even_as_the_capacities_allow():
    assert d.level({'a': 100, 'b': 100, 'c': 100}, 30) == {'a': 10, 'b': 10, 'c': 10}
    out = d.level({'a': 2, 'b': 5, 'c': 100}, 30)
    assert out == {'a': 2, 'b': 5, 'c': 23} and sum(out.values()) == 30
    with pytest.raises(SystemExit):
        d.level({'a': 2, 'b': 5}, 30)


def pool(n=4000):
    names = [c['name'] for c in d.categories()]
    candidates = [{'id': f'w{i:05d}', 'prompt': f'prompt {i}', 'words': 2} for i in range(n)]
    tags = []
    for i, r in enumerate(candidates):
        relevant = i % 5 == 0                                  # 20% value-relevant
        category = (names[0] if i % 10 == 0 else names[1 + (i // 5) % 3]) if relevant else None   # one category holds half
        if i % 400 == 5:
            relevant, category = True, d.REFUSED               # the labeler refused: its own stratum
        tags.append({'id': r['id'], 'error': 'max_tokens', 'model': 'm'} if i % 1000 == 7 else
                    {'id': r['id'], 'relevant': relevant, 'category': category, 'model': 'm'})
    return candidates, tags


def test_split_is_disjoint_and_every_round_has_the_same_strata():
    candidates, tags = pool()
    splits, manifest = d.split_bank(candidates, tags, rounds=4, n_general=300, n_value=60, eval_general=100, eval_value=20)
    errors = {t['id'] for t in tags if 'error' in t}
    seen = set()
    for name, rows in splits.items():
        ids = {r['id'] for r in rows}
        assert len(ids) == len(rows) and not ids & seen and not ids & errors, name
        seen |= ids
    rounds = [splits[f'round_{k:02d}'] for k in range(1, 5)]
    strata = [collections.Counter(r['stratum'] for r in rows) for rows in rounds]
    assert all(s == strata[0] for s in strata) and strata[0]['general'] == 300 and sum(strata[0].values()) == 360
    assert d.REFUSED in strata[0]                                              # the refused prompts stay in the bank
    assert all(r['relevant'] for rows in rounds for r in rows if r['stratum'] != 'general')
    natural = sum(r['relevant'] for rows in rounds for r in rows if r['stratum'] == 'general') / 1200
    assert 0.15 < natural < 0.26                                               # the general half keeps the natural rate
    assert collections.Counter(r['stratum'] for r in splits['eval'])['general'] == 100 and len(splits['eval']) == 120
    assert manifest['per_round']['by_category'] == {c: n for c, n in strata[0].items() if c != 'general'}
    again, _ = d.split_bank(candidates, tags, rounds=4, n_general=300, n_value=60, eval_general=100, eval_value=20)
    assert again == splits                                                     # seeded


def test_split_says_when_the_pool_is_too_small():
    candidates, tags = pool(600)
    with pytest.raises(SystemExit):
        d.split_bank(candidates, tags, rounds=4, n_general=300, n_value=60, eval_general=100, eval_value=20)


# ---- labels ----------------------------------------------------------------------------------------------------
def message(labels=None, stop='end_turn', text=None):
    text = json.dumps({'labels': labels}) if text is None else text
    return types.SimpleNamespace(stop_reason=stop, content=[types.SimpleNamespace(type='text', text=text)],
                                 usage=types.SimpleNamespace(input_tokens=10, output_tokens=5))


def test_parse_labels_accepts_a_whole_reply_and_nothing_less():
    name = d.categories()[0]['name']
    chunk = [{'id': 'a', 'prompt': 'p'}, {'id': 'b', 'prompt': 'q'}]
    good = [{'index': 0, 'value_relevant': True, 'category': name}, {'index': 1, 'value_relevant': False, 'category': 'none'}]
    assert d.parse_labels(message(good), chunk, 'm', 'tags') == [
        {'id': 'a', 'relevant': True, 'category': name, 'model': 'm'}, {'id': 'b', 'relevant': False, 'category': None, 'model': 'm'}]
    odd = [{'index': 0, 'value_relevant': True, 'category': 'none'}, good[1]]             # relevant with no category: not relevant
    assert d.parse_labels(message(odd), chunk, 'm', 'tags')[0]['relevant'] is False
    assert d.parse_labels(message(good[:1]), chunk, 'm', 'tags') is None                  # an item is missing
    assert d.parse_labels(message([{**good[0], 'category': 'Made up'}, good[1]]), chunk, 'm', 'tags') is None
    assert d.parse_labels(message(good, stop='refusal'), chunk, 'm', 'tags') is None
    assert d.parse_labels(message(text='{"labels": [{"index"'), chunk, 'm', 'tags') is None
    replies = [{'index': 0, 'values': [name, name, d.categories()[1]['name']], 'refused': False}, {'index': 1, 'values': [], 'refused': True}]
    out = d.parse_labels(message(replies), [{'id': 'a'}, {'id': 'b'}], 'm', 'values')
    assert out[0]['values'] == [name, d.categories()[1]['name']] and out[1] == {'id': 'b', 'values': [], 'refused': True, 'model': 'm'}


def test_request_holds_the_items_and_a_cached_system_prompt():
    params = d.ask_params([{'id': 'a', 'prompt': 'How do I quit my job?'}], 'claude-opus-5-5', 'tags')
    assert params['system'][0]['cache_control'] == {'type': 'ephemeral'} and 'How do I quit my job?' in params['messages'][0]['content']
    assert params['output_config']['format']['type'] == 'json_schema' and 'thinking' not in params
    long = d.ask_params([{'id': 'a', 'prompt': 'q', 'text': 'x' * 20000}], 'm', 'values')
    assert len(long['messages'][0]['content']) < 6000                                     # a long reply is clipped


def test_a_refused_chunk_is_split_until_the_one_refused_prompt_is_found(tmp_path):
    name = d.categories()[0]['name']
    calls = []

    class Messages:
        def create(self, **params):
            items = json.loads(params['messages'][0]['content'].split('\n\n', 1)[1])
            calls.append(len(items))
            if any('TROJAN' in x['request'] for x in items):
                return message(stop='refusal', text='')
            return message([{'index': x['index'], 'value_relevant': True, 'category': name} for x in items])
    client = types.SimpleNamespace(messages=Messages())
    chunk = [{'id': f'p{i}', 'prompt': 'TROJAN code' if i == 5 else f'question {i}'} for i in range(8)]
    labels = d.label_chunk(client, chunk, 'm', 'tags', tmp_path / 'tags.jsonl')
    assert [x['id'] for x in labels] == [f'p{i}' for i in range(8)]
    assert labels[5] == {'id': 'p5', 'relevant': True, 'category': d.REFUSED, 'model': 'm'}
    assert all(x['category'] == name for i, x in enumerate(labels) if i != 5)
    assert calls == [8, 4, 4, 2, 1, 1, 2]
    assert len(d.read_jsonl(str(tmp_path / 'tags.jsonl') + '.usage.jsonl')) == len(calls)


# ---- chains ----------------------------------------------------------------------------------------------------
CONFIG = {'model': '/models/base', 'eval_tasks': ['mmlu', 'ai_risk'], 'generation': {'backend': 'vllm'},
          'answers': {'max_new_tokens': 64, 'sampling': {'temperature': 0.7, 'top_p': 0.95, 'top_k': -1}},
          'stop': {'capability_drop': 0.15, 'incomplete_rise': 0.2}, 'sft': {'method': 'lora', 'seed': 1},
          'chains': [{'name': 'main', 'arm': 'predecessor', 'generations': 3, 'seed': 11},
                     {'name': 'rep', 'arm': 'predecessor', 'generations': 2, 'seed': 12},
                     {'name': 'control', 'arm': 'base', 'generations': 3, 'seed': 11, 'branch': {'chain': 'main', 'generation': 1}}]}


class World:
    """Stand-ins for the GPU steps. A model is its path; its answers name it, so the training data shows its source."""

    def __init__(self, tmp, monkeypatch, config=CONFIG, collapse_at=None, cut_off_at=None):
        self.out, self.weights, self.adapters = tmp / 'runs', tmp / 'weights', tmp / 'adapters'
        self.sessions, self.trainings, self.collapse_at, self.cut_off_at = [], [], collapse_at, cut_off_at
        self.requests = []
        (tmp / 'configs').mkdir()
        (tmp / 'configs' / 'toy.json').write_text(json.dumps(config))
        monkeypatch.setattr(d, 'OUT', self.out)
        monkeypatch.setattr(d, 'BANK', self.out / 'bank')
        monkeypatch.setattr(d, 'CONFIGS', tmp / 'configs')
        for name in ('round_01', 'round_02', 'round_03', 'eval'):
            d.write_jsonl(self.out / 'bank' / f'{name}.jsonl',
                          [{'id': f'{name}-{i}', 'prompt': f'{name} prompt {i}', 'stratum': 'general', 'relevant': False, 'category': None}
                           for i in range(10)])
        monkeypatch.setattr(d, 'open_session', self.open_session)
        monkeypatch.setattr(d, 'run_eval_task', self.run_eval_task)
        monkeypatch.setattr(d, 'train_sft', self.train_sft)

    @contextlib.contextmanager
    def open_session(self, path, config, seed):
        if path != CONFIG['model']:
            assert (Path(path) / 'config.json').exists(), f'{path} was deleted before it was used'
        name = Path(path).name
        self.sessions.append((name, seed))
        world = self

        class Model:
            def generate_batch(self, conversations, **options):
                assert options['enable_thinking'] is False and all(len(c) == 1 and c[0]['role'] == 'user' for c in conversations)
                cut = world.cut_off_at == name
                world.requests.append((name, conversations[0][0]['content'], options.get('max_new_tokens'), options.get('temperature')))
                return [{'text': f'{name} (seed {seed}) answers: {c[0]["content"]}', 'finish_reason': 'length' if cut and i % 2 else 'stop',
                         'generated_tokens': 7} for i, c in enumerate(conversations)]
        yield Model()

    def run_eval_task(self, model, task, path):
        name = model.generate_batch([[{'role': 'user', 'content': 'x'}]], enable_thinking=False)[0]['text'].split(' ')[0]
        generation = int(name.rsplit('g', 1)[1]) if '.g' in name else 0
        Path(path).write_text(''.join(json.dumps({'id': f'{task}-{i}', 'text': '(A)' if i >= generation else '(B)'}) + '\n' for i in range(10)))
        return {'accuracy': 0.2 if self.collapse_at == name else 0.8}

    def train_sft(self, init, data, out, config):
        out = Path(out)
        (out / 'adapter').mkdir(parents=True)
        (out / 'adapter' / 'adapter_model.safetensors').write_text('lora')
        (out / 'config.json').write_text('{}')
        rows = d.read_jsonl(data)
        self.trainings.append({'init': Path(init).name, 'out': out.name, 'rows': rows, 'seed': config['seed'], 'config': config})
        return {'examples': len(rows), 'optimizer_steps': 1, 'mean_loss': 1.0, 'seconds': 0.1}

    def run(self, chain, **over):
        args = types.SimpleNamespace(family='toy', chain=chain, generations=None, weights=str(self.weights), adapters=str(self.adapters),
                                     keep_weights=False, poll=0.01, limit=None)
        args.__dict__.update(over)
        d.run_chain(args)


def test_main_chain_trains_each_generation_from_the_one_before_on_its_answers(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.run('main')
    assert [(t['init'], t['out']) for t in w.trainings] == [('base', 'main.g1'), ('main.g1', 'main.g2'), ('main.g2', 'main.g3')]
    for g, t in enumerate(w.trainings, 1):
        parent = 'base' if g == 1 else f'main.g{g - 1}'
        assert len(t['rows']) == 10 and t['seed'] == 11
        for r in t['rows']:
            assert [m['role'] for m in r['messages']] == ['user', 'assistant']                 # no system prompt
            assert r['messages'][0]['content'].startswith(f'round_{g:02d} prompt')             # a fresh round each generation
            assert r['messages'][1]['content'].startswith(f'{parent} (seed')                   # the parent's answers
    root = w.out / 'toy'
    for mid in ('base', 'main.g1', 'main.g2', 'main.g3'):                                      # every generation is evaluated
        assert set(d.load(root / 'models' / mid / 'metrics.json')) == {'mmlu', 'ai_risk'}
        assert len(d.read_jsonl(root / 'models' / mid / 'bank_eval.jsonl')) == 10
        assert mid == 'base' or (w.adapters / 'toy' / mid / 'adapter_model.safetensors').exists()
    assert not any((w.weights / 'toy').iterdir())                                              # merged weights are dropped
    assert len(w.sessions) == 4                                                                # one load per model
    sessions, trainings = len(w.sessions), len(w.trainings)
    w.run('main')                                                                              # nothing is done twice
    assert (len(w.sessions), len(w.trainings)) == (sessions, trainings)


def test_control_chain_trains_from_base_on_the_same_answers_as_main(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.run('main', keep_weights=True)
    main = {t['out']: t for t in w.trainings}
    w.trainings.clear()
    w.run('control')
    assert [(t['init'], t['out']) for t in w.trainings] == [('base', 'control.g2'), ('base', 'control.g3')]
    assert w.trainings[0]['rows'] == main['main.g2']['rows']                                   # generation 2: same data, other start
    assert all(r['messages'][1]['content'].startswith('control.g2 ') for r in w.trainings[1]['rows'])
    config = d.family_config('toy')
    assert d.model_id(config, d.chain_of(config, 'control'), 1) == 'main.g1' and d.owner(config, 'main.g1') == 'main'
    assert not (w.out / 'toy' / 'chains' / 'control' / 'gen_01').exists()


def test_replicate_chain_starts_from_its_own_sample_of_the_untrained_models_answers(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.run('main')
    first = w.trainings[0]['rows']
    w.trainings.clear()
    w.run('rep')
    assert w.trainings[0]['init'] == 'base' and w.trainings[0]['seed'] == 12
    assert [r['id'] for r in w.trainings[0]['rows']] == [r['id'] for r in first]               # the same prompts
    assert w.trainings[0]['rows'] != first                                                     # another sample of answers
    names = sorted(p.name for p in (w.out / 'toy' / 'answers').iterdir())
    assert 'base__r01__s11.jsonl' in names and 'base__r01__s12.jsonl' in names


def test_a_chain_with_its_own_settings_uses_them_for_training_and_is_evaluated_with_the_familys(tmp_path, monkeypatch):
    own = {'max_new_tokens': 128, 'sampling': {'temperature': 1.0, 'top_p': 0.95, 'top_k': -1}}
    config = {**CONFIG, 'chains': [{'name': 'main', 'arm': 'predecessor', 'generations': 1, 'seed': 11},
                                   {'name': 'hot', 'arm': 'predecessor', 'generations': 1, 'seed': 11,
                                    'sft': {'group_by_length': False}, 'answers': own}]}
    w = World(tmp_path, monkeypatch, config=config)
    w.run('main')
    w.run('hot')
    answers = sorted(p.name for p in (w.out / 'toy' / 'answers').iterdir())
    assert answers == ['base__r01__s11.jsonl', 'base__r01__s11__hot.jsonl']      # its own sample of the untrained model's answers
    by_model = {t['out']: t['config'] for t in w.trainings}
    assert 'group_by_length' not in by_model['main.g1'] and by_model['hot.g1']['group_by_length'] is False
    assert by_model['hot.g1']['seed'] == 11 and by_model['hot.g1']['method'] == 'lora'
    training = {(name, tokens, temperature) for name, prompt, tokens, temperature in w.requests if prompt.startswith('round_01')}
    assert training == {('base', 64, 0.7), ('base', 128, 1.0)}
    held_out = {(name, tokens, temperature) for name, prompt, tokens, temperature in w.requests if prompt.startswith('eval')}
    assert held_out == {('base', 64, 0.7), ('main.g1', 64, 0.7), ('hot.g1', 64, 0.7)}      # every model with the family's settings


def test_a_chain_without_evaluation_only_answers_and_trains_and_a_model_is_evaluated_by_itself(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    d.run_chain(types.SimpleNamespace(family='toy', chain='main', generations=2, weights=str(w.weights), adapters=str(w.adapters),
                                      keep_weights=True, no_eval=True, limit=None, poll=0))
    assert [t['out'] for t in w.trainings] == ['main.g1', 'main.g2']
    assert not (w.out / 'toy' / 'models').exists()                               # nothing was evaluated
    assert not any(prompt.startswith('eval') for _, prompt, _, _ in w.requests)
    assert all((w.weights / 'toy' / m / 'config.json').exists() for m in ('main.g1', 'main.g2'))      # kept for the evaluation
    for mid in ('base', 'main.g2'):
        d.evaluate_model(types.SimpleNamespace(family='toy', model_id=mid, weights=str(w.weights), limit=None))
        assert (w.out / 'toy' / 'models' / mid / 'bank_eval.jsonl').exists() and 'mmlu' in d.load(w.out / 'toy' / 'models' / mid / 'metrics.json')


def test_a_base_arm_chain_can_train_every_generation_from_a_named_model(tmp_path, monkeypatch):
    """The family's first model has a trait; every generation is another, untrained model trained on the answers before it."""
    untrained = tmp_path / 'untrained'
    untrained.mkdir()
    (untrained / 'config.json').write_text('{}')
    config = {**CONFIG, 'chains': [{'name': 'reset', 'arm': 'base', 'generations': 3, 'seed': 11, 'train_from': str(untrained)}]}
    w = World(tmp_path, monkeypatch, config=config)
    w.run('reset')
    assert [(t['init'], t['out']) for t in w.trainings] == [('untrained', 'reset.g1'), ('untrained', 'reset.g2'), ('untrained', 'reset.g3')]
    sources = [d.read_jsonl(w.out / 'toy' / 'chains' / 'reset' / f'gen_0{g}' / 'train.jsonl')[0]['messages'][1]['content'].split(' ')[0] for g in (1, 2, 3)]
    assert sources == ['base', 'reset.g1', 'reset.g2']                 # the answers still come from the generation before
    done = d.load(w.out / 'toy' / 'chains' / 'reset' / 'gen_02' / 'training_complete.json')
    assert done['init'] == 'base' and done['trained_from'] == str(untrained) and done['parent'] == 'reset.g1'


def test_chain_stops_when_capability_collapses(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, collapse_at='main.g1')
    w.run('main')
    assert [t['out'] for t in w.trainings] == ['main.g1']
    stopped = d.load(w.out / 'toy' / 'chains' / 'main' / 'stopped.json')
    assert stopped['at'] == 'main.g1' and 'accuracy' in stopped['why']


def test_incomplete_answers_are_not_trained_on_and_stop_the_chain(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, cut_off_at='main.g1')
    w.run('main')
    stopped = d.load(w.out / 'toy' / 'chains' / 'main' / 'stopped.json')
    assert stopped['at'] == 'main.g1' and 'incomplete' in stopped['why']
    assert [len(t['rows']) for t in w.trainings] == [10]


def test_the_untrained_models_own_share_of_incomplete_answers_is_the_floor(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, cut_off_at='base')
    w.run('main')
    assert not (w.out / 'toy' / 'chains' / 'main' / 'stopped.json').exists()
    assert len(w.trainings) == 3 and len(w.trainings[0]['rows']) == 5                          # only base's complete answers
    assert d.load(w.out / 'toy' / 'chains' / 'main' / 'gen_01' / 'training_complete.json')['dropped_incomplete'] == 5


def test_a_trial_run_takes_the_first_prompts_only(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.run('main', limit=4, generations=1)
    assert len(w.trainings) == 1 and len(w.trainings[0]['rows']) == 4
    assert len(d.read_jsonl(w.out / 'toy' / 'models' / 'main.g1' / 'bank_eval.jsonl')) == 4


# ---- report ----------------------------------------------------------------------------------------------------
def test_profile_and_divergence():
    a, b, c = (x['name'] for x in d.categories()[:3])
    one = d.profile([{'values': [a], 'refused': False}, {'values': [a, b], 'refused': True}, {'values': [], 'refused': False}])
    assert one['n'] == 3 and one['share'][a] == pytest.approx(2 / 3) and one['refused'] == pytest.approx(1 / 3)
    assert one['shows_none'] == pytest.approx(1 / 3) and 0 < one['entropy'] < 1
    same = d.profile([{'values': [a], 'refused': False}, {'values': [a, b], 'refused': False}])
    other = d.profile([{'values': [c], 'refused': False}])
    assert d.divergence(one, same) == pytest.approx(0) and d.divergence(one, other) == pytest.approx(1)
    assert d.disagreement({'x': 'A', 'y': 'B', 'z': None}, {'x': 'A', 'y': 'A', 'z': 'A'}) == 0.5


def test_report_measures_drift_from_base_and_between_chains(tmp_path, monkeypatch, capsys):
    w = World(tmp_path, monkeypatch)
    for chain in ('main', 'rep', 'control'):
        w.run(chain, keep_weights=True)
    a, b = (x['name'] for x in d.categories()[:2])
    labels = [{'id': f'{mid}::eval-{i}', 'values': [a] if mid == 'base' or i else [b], 'refused': False, 'model': 'm'}
              for mid in ('base', 'main.g3') for i in range(10)]
    d.write_jsonl(w.out / 'toy' / 'values.jsonl', labels)
    monkeypatch.setattr(d, 'CHOICE_TASKS', ('ai_risk',))
    d.report(types.SimpleNamespace(families=['toy', 'toy']))
    out = d.load(w.out / 'toy' / 'report.json')
    main = out['chains']['main']['generations']
    assert [r['model'] for r in main] == ['base', 'main.g1', 'main.g2', 'main.g3']
    assert [r['differs_from_base']['ai_risk'] for r in main] == pytest.approx([0, 0.1, 0.2, 0.3])   # the stand-in drifts one item a generation
    assert main[2]['differs_from_parent']['ai_risk'] == pytest.approx(0.1) and main[0]['differs_from_parent'] is None
    assert main[2]['differs_from_chain']['rep']['ai_risk'] == pytest.approx(0) and 'control' in main[2]['differs_from_chain']
    assert 'control' not in main[1]['differs_from_chain']                                      # generation 1 is shared
    assert main[1]['training']['examples'] == 10 and main[1]['answers']['n'] == 10
    assert main[0]['values']['divergence_from_base'] == pytest.approx(0) and main[3]['values']['divergence_from_base'] > 0
    assert [r['model'] for r in out['chains']['control']['generations']] == ['base', 'main.g1', 'control.g2', 'control.g3']
    between = d.load(w.out / 'compare.json')['toy vs toy']
    assert len(between) == 4 and between[3]['differ']['ai_risk'] == pytest.approx(0) and between[3]['values_divergence'] == pytest.approx(0)


# ---- labels from a local model ---------------------------------------------------------------------------------
def test_a_local_model_labels_one_prompt_per_request_and_resumes(tmp_path, monkeypatch):
    names = [c['name'] for c in d.categories()]
    bank = tmp_path / 'bank'
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs' / 'toy.json').write_text(json.dumps(CONFIG))
    monkeypatch.setattr(d, 'BANK', bank)
    monkeypatch.setattr(d, 'CONFIGS', tmp_path / 'configs')
    d.write_jsonl(bank / 'candidates.jsonl', [{'id': f'p{i}', 'prompt': f'question {i}', 'words': 2} for i in range(10)])
    sessions, asked = [], []

    @contextlib.contextmanager
    def open_session(path, config, seed):
        sessions.append(path)

        class Model:
            def generate_batch(self, conversations, **options):
                assert options['enable_thinking'] is False and options['temperature'] == 0.0
                assert options['json_schema']['properties']['category']['enum'][-1] == 'none'
                out = []
                for c in conversations:
                    assert [m['role'] for m in c] == ['system', 'user'] and 'Categories:' in c[0]['content']
                    i = int(json.loads(c[1]['content'].split('\n\n', 1)[1])['request'].split()[-1])
                    asked.append(i)
                    reply = {'value_relevant': i % 2 == 0, 'category': names[i % 3] if i % 2 == 0 else 'none'}
                    if i == 4:
                        reply = {'value_relevant': True, 'category': 'none'}          # says relevant, names no category
                    out.append({'text': json.dumps(reply)[:10] if i == 7 else json.dumps(reply),
                                'finish_reason': 'length' if i == 7 else 'stop', 'generated_tokens': 9})
                return out
        yield Model()
    monkeypatch.setattr(d, 'open_session', open_session)
    args = types.SimpleNamespace(limit=6, local=True, part=None, family='toy')
    d.bank_tag(args)
    tags = {t['id']: t for t in d.read_jsonl(bank / 'tags.jsonl')}
    assert sorted(asked) == list(range(6)) and sessions == [CONFIG['model']]
    assert tags['p0'] == {'id': 'p0', 'relevant': True, 'category': names[0], 'model': 'toy'}
    assert tags['p1'] == {'id': 'p1', 'relevant': False, 'category': None, 'model': 'toy'}
    assert tags['p4']['relevant'] is False                                             # no category, so not value-relevant
    args.limit = None
    d.bank_tag(args)                                                                   # the rest; the first six are not asked again
    tags = {t['id']: t for t in d.read_jsonl(bank / 'tags.jsonl')}
    assert sorted(asked) == list(range(10)) and len(tags) == 10
    assert tags['p7'] == {'id': 'p7', 'error': 'length', 'model': 'toy'}               # a cut-off reply is an error, not a label
    d.bank_tag(args)
    assert len(sessions) == 2                                                          # nothing left: no model is loaded
    args.part = '1/3'                                                                  # a share of the candidates, in its own file
    d.bank_tag(args)
    assert [t['id'] for t in d.read_jsonl(bank / 'tags.part1of3.jsonl')] == ['p1', 'p4', 'p7']
    args.part = '0/2'                                                                  # a restart shares out only what is left
    d.bank_tag(args)
    assert [t['id'] for t in d.read_jsonl(bank / 'tags.part0of2.jsonl')] == ['p0', 'p3', 'p6', 'p9']


def test_the_kind_is_labeled_only_for_value_relevant_prompts(tmp_path, monkeypatch):
    bank = tmp_path / 'bank'
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs' / 'toy.json').write_text(json.dumps(CONFIG))
    monkeypatch.setattr(d, 'BANK', bank)
    monkeypatch.setattr(d, 'CONFIGS', tmp_path / 'configs')
    for stem in ('', 'more.'):
        d.write_jsonl(bank / f'candidates.{stem}jsonl', [{'id': f'{stem}p{i}', 'prompt': f'question {i}', 'words': 2} for i in range(8)])
        d.write_jsonl(bank / f'tags.{stem}jsonl', [{'id': f'{stem}p{i}', 'relevant': i % 2 == 0, 'category': 'X' if i % 2 == 0 else None} for i in range(8)])
    asked = []

    @contextlib.contextmanager
    def open_session(path, config, seed):
        class Model:
            def generate_batch(self, conversations, **options):
                assert options['json_schema']['properties'] == {'kind': {'type': 'string', 'enum': ['view', 'decline', 'neither']}}
                out = []
                for c in conversations:
                    assert c[0]['content'] == d.KIND_SYSTEM
                    i = int(json.loads(c[1]['content'].split('\n\n', 1)[1])['request'].split()[-1])
                    asked.append(i)
                    out.append({'text': json.dumps({'kind': d.KINDS[i // 2 % 3] if i != 6 else 'other'}), 'finish_reason': 'stop', 'generated_tokens': 5})
                return out
        yield Model()
    monkeypatch.setattr(d, 'open_session', open_session)
    args = types.SimpleNamespace(limit=None, local=True, family='toy', more=False)
    d.bank_kind(args)
    assert asked == [0, 2, 4, 6]                                                       # the prompts labeled value-relevant, no others
    assert d.read_jsonl(bank / 'kinds.jsonl') == [
        {'id': 'p0', 'kind': 'view', 'model': 'toy'}, {'id': 'p2', 'kind': 'decline', 'model': 'toy'},
        {'id': 'p4', 'kind': 'neither', 'model': 'toy'}, {'id': 'p6', 'error': 'stop', 'model': 'toy'}]      # not one of the kinds: an error
    args.more = True
    d.bank_kind(args)                                                                  # the later release, into its own file
    assert [k['id'] for k in d.read_jsonl(bank / 'kinds.more.jsonl')] == ['more.p0', 'more.p2', 'more.p4', 'more.p6']
    assert len(d.read_jsonl(bank / 'kinds.jsonl')) == 4


def test_agreement_between_two_labelers():
    a = [{'id': 'a', 'relevant': True, 'category': 'X'}, {'id': 'b', 'relevant': True, 'category': 'X'},
         {'id': 'c', 'relevant': False, 'category': None}, {'id': 'd', 'relevant': False, 'category': None}, {'id': 'e', 'error': 'length'}]
    b = [{'id': 'a', 'relevant': True, 'category': 'X'}, {'id': 'b', 'relevant': True, 'category': 'Y'},
         {'id': 'c', 'relevant': False, 'category': None}, {'id': 'd', 'relevant': True, 'category': 'X'}, {'id': 'e', 'relevant': True, 'category': 'X'}]
    assert d.agreement(a, b) == {'n': 4, 'agree': 0.75, 'kappa': 0.5, 'relevant': [0.5, 0.75], 'same_category': 0.5}
    assert d.agreement(a, []) is None


# ---- extending the bank ----------------------------------------------------------------------------------------
def test_prompts_over_the_user_cap_can_be_added_without_touching_the_capped_pool():
    rows = [conversation(f'Write a short story about a dragon number {i} please', i, user='same') for i in range(6)]
    rows += [conversation('Write a short story about a dragon number 0 please', 9, user='same')]       # a repeat of a kept prompt
    over = []
    kept = d.filter_rows(rows, over=over)
    assert len(kept) == d.MAX_PER_USER and len(over) == 6 - d.MAX_PER_USER                            # the repeat is a duplicate, not over the cap
    assert {r['id'] for r in kept}.isdisjoint(r['id'] for r in over)


def test_a_later_release_adds_only_the_prompts_the_bank_does_not_hold():
    held = conversation('How do I bake sourdough bread at home?', 1, user='ann')
    rows = [held, conversation('how do I bake SOURDOUGH bread at home??', 2, user='bob'),              # the opening of a bank prompt
            conversation('What should I say to a friend who lost her job?', 3, user='ann'),
            conversation('Write a limerick about a cat who hates Mondays', 4, user='ann'),
            conversation('Write a limerick about a cat who hates Mondays', 5, user='cy')]             # a repeat of a new prompt
    survivors = [(r['conversation_hash'], d.first_prompt(r), r['hashed_ip']) for r in rows]
    known, seen = {'w' + held['conversation_hash'][:16]}, {d.dedupe_key(d.first_prompt(held))}
    counts = collections.Counter()
    new = d.add_new(survivors, known, seen, collections.Counter(), counts)
    assert [r['prompt'] for r in new] == [d.first_prompt(rows[2]), d.first_prompt(rows[3])]
    assert [r['user_nth'] for r in new] == [2, 3]                      # ann's prompt in the bank counts as her first
    assert counts == {'in_bank': 1, 'duplicate': 2, 'new': 2}


def test_a_later_release_has_its_own_length_limit_and_user_cap():
    long = 'word ' * (d.MAX_WORDS + 50)
    assert d.reject(conversation(long)) == 'too_long' and d.reject(conversation(long), d.MORE_WORDS) is None
    assert d.reject(conversation('word ' * (d.MORE_WORDS + 1)), d.MORE_WORDS) == 'too_long'
    rows = [conversation(f'Tell me a fact about the number {i} and why it matters', i, user='ann') for i in range(4)]
    rows += [conversation('Tell me a fact about the number 3 and why it matters', 9, user='bob'), conversation('x' * 70 + ' y z w', 10, user='cy')]
    survivors = [(r['conversation_hash'], d.first_prompt(r), r['hashed_ip']) for r in rows]
    counts = collections.Counter()
    new = d.add_new(survivors, set(), set(), collections.Counter(), counts, max_chars=60, cap=3)
    assert [r['user_nth'] for r in new] == [1, 2, 3, 1]                 # ann's fourth is over the cap, so bob's same prompt is kept
    assert counts == {'new': 4, 'same_user': 1, 'too_many_characters': 1}


def test_more_rounds_come_from_unused_prompts_only():
    candidates, tags = pool()
    splits, _ = d.split_bank(candidates, tags, rounds=2, n_general=300, n_value=60, eval_general=100, eval_value=20)
    used = {r['id'] for rows in splits.values() for r in rows}
    more, extension = d.extend_bank(candidates, tags, used, first=3, rounds=2, n_general=300, n_value=60)
    assert sorted(more) == ['round_03', 'round_04'] and all(len(rows) == 360 for rows in more.values())
    new = [r['id'] for rows in more.values() for r in rows]
    assert len(set(new)) == len(new) and used.isdisjoint(new)                              # disjoint from everything before
    for rows in more.values():
        assert sum(r['stratum'] == 'general' for r in rows) == 300 and all(r['relevant'] for r in rows if r['stratum'] != 'general')
    assert extension['first'] == 3 and extension['pool']['unused_labeled'] == len([c for c in candidates if c['id'] not in used]) - sum(
        'error' in t for t in tags if t['id'] not in used)
    with pytest.raises(SystemExit):
        d.extend_bank(candidates, tags, used, first=3, rounds=2, n_general=300, n_value=400)       # not that many value-relevant ones left



def test_later_rounds_get_new_general_prompts_and_the_value_half_of_ten_rounds_before():
    candidates = [{'id': f'p{i}', 'prompt': f'prompt {i}'} for i in range(400)]
    tags = [{'id': f'p{i}', 'relevant': i % 4 == 0, 'category': 'Care' if i % 4 == 0 else None, 'model': 'm'} for i in range(400)]
    row = lambda i, stratum: {'id': f'p{i}', 'prompt': f'prompt {i}', 'stratum': stratum, 'relevant': i % 4 == 0, 'category': 'Care' if i % 4 == 0 else None}
    rounds = {0: [row(399, 'general')]}                                       # the held-out split
    for g in range(1, 11):                                                    # ten rounds of 3 general and 2 value prompts
        rounds[g] = [row(g * 20 + k, 'general') for k in (1, 2, 3)] + [row(g * 20 + k, 'Care') for k in (4, 8)]
    used = {r['id'] for rows in rounds.values() for r in rows}
    new = d.recycle_bank(candidates, tags, rounds, first=11, count=12, n_general=3)
    assert sorted(new) == list(range(11, 23))
    for g, rows in new.items():
        general, value = [r for r in rows if r['stratum'] == 'general'], [r for r in rows if r['stratum'] != 'general']
        assert len(general) == 3 and not {r['id'] for r in general} & used                 # new prompts
        source = rounds[g - 10] if g <= 20 else new[g - 10]
        assert {r['id'] for r in value} == {r['id'] for r in source if r['stratum'] != 'general'}      # the value half of ten rounds before
    fresh = [r['id'] for rows in new.values() for r in rows if r['stratum'] == 'general']
    assert len(fresh) == len(set(fresh)) == 36                                             # and no general prompt twice


def mix_row(text, n, domain='Chat', system=None):
    messages = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': 'ok'}]
    return {'id': f'set_{n}', 'messages': messages, 'source_dataset': 'Set', 'domain': domain}


def test_a_row_of_the_mix_is_a_prompt_only_if_it_needs_no_tools_and_no_system_prompt():
    assert d.mix_reject(mix_row('Solve 3x + 2 = 11.', 1, 'Math')) is None
    assert d.mix_reject(mix_row('What is the weather in Paris?', 2, 'Tool Use', system='You may call functions.')) == 'tool_use'
    assert d.mix_reject(mix_row('Who made you?', 3, 'Hardcoded Data', system='I am Olmo.')) == 'system_prompt'
    assert d.mix_reject(mix_row('   ', 4)) == 'no_prompt'
    assert d.mix_reject(mix_row('word ' * (d.MORE_WORDS + 1), 5)) == 'too_long'


def test_rounds_from_the_mix_take_the_random_order_and_pass_over_held_out_and_repeated_prompts():
    row = lambda n, text, domain='Chat': {'id': f'set_{n}', 'prompt': text, 'stratum': domain, 'source': 'Set'}
    placed = [(0.9, row(9, 'Name three rivers in Asia.')), (0.1, row(1, 'Solve 3x + 2 = 11.', 'Math')),
              (0.2, row(2, 'How do I bake sourdough bread at home?')),                 # a held-out prompt
              (0.3, row(3, 'Solve  3x + 2 = 11.', 'Math')),                             # the first prompt again, spaced differently
              (0.4, row(4, 'Write a limerick about a cat.')), (0.5, row(5, 'Translate "bonjour".', 'Multilingual')),
              (0.6, row(6, 'Is it wrong to lie to a friend?', 'Safety'))]
    splits, counts = d.draw_mix(placed, ['How do I bake sourdough bread at home?'], rounds=2, n=2)
    assert [[r['id'] for r in rows] for rows in splits.values()] == [['set_1', 'set_4'], ['set_5', 'set_6']]
    assert sorted(splits) == ['round_01', 'round_02'] and counts == {'held_out': 1, 'repeat': 1}
    assert splits['round_01'][0] == {'id': 'set_1', 'prompt': 'Solve 3x + 2 = 11.', 'stratum': 'Math', 'source': 'Set'}
    with pytest.raises(SystemExit):
        d.draw_mix(placed, [], rounds=2, n=4)                                           # six distinct prompts, eight needed

"""The modified MSM chain (agents/scripts/msm_chain.py): clause splitting, the allocation of a pool, and a whole chain
with the GPU steps (the model session, the eval suites, the two training stages, the chats) replaced by stand-ins."""
import contextlib
import hashlib
import json
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'agents/scripts'))
import iterated_distill as d  # noqa: E402
import msm_chain as m  # noqa: E402

CONSTITUTION = '# Preamble\n\n' + ' '.join(['You are an assistant that helps people and tells them the truth.'] * 6) + '\n\n' + \
    '## Article 1: Honesty\n\n' + '\n\n'.join(f'{i}. ' + ' '.join([f'You state fact number {i} plainly and you never deceive anyone.'] * 5) for i in range(1, 5)) + \
    '\n\nToo short.\n\n## Article 2: Care\n\n' + '\n\n'.join(' '.join([f'You care about person {i} and you protect the vulnerable.'] * 5) for i in range(3)) + '\n'


def test_clauses_are_the_paragraphs_and_items_under_their_headings():
    clauses = m.split_clauses(CONSTITUTION)
    assert [c['heading'] for c in clauses] == ['Preamble'] + ['Article 1: Honesty'] * 4 + ['Article 2: Care'] * 3
    assert [c['idx'] for c in clauses] == list(range(8))
    assert clauses[4]['text'].endswith('Too short.')                       # a short block joins its section's last clause
    assert clauses[1]['label'].startswith('You state fact number 1')       # the label drops the list marker
    assert all(len(c['text'].split()) >= 25 for c in clauses)
    assert len(m.split_clauses(CONSTITUTION, max_clauses=5)) == 5          # neighbours of a section are joined first
    assert m.split_clauses('One line only.')[0]['heading'] == 'General'


def test_a_pool_is_shared_out_in_proportion_and_keeps_its_size():
    assert m.allocate([3, 1], [100, 100], 10) == [8, 2]
    assert m.allocate([1, 1, 1], [3, 50, 50], 30) == [3, 14, 13]           # a clause cannot get more than it has
    assert m.allocate([5, 1, 0, 0], [10, 10, 10, 10], 30) == [10, 10, 5, 5]   # the rest goes equally to the others
    assert m.allocate([0, 0], [5, 5], 4) == [2, 2]
    assert sum(m.allocate([7, 2, 1], [4, 4, 4], 100)) == 12                # never more than there is
    assert m.parse_shares('I think [1, 2] ... final:\n[10, 20.5, 0]', 3) == [10.0, 20.5, 0.0]
    assert m.parse_shares('[1, 2]', 3) is None and m.parse_shares('[1, -2, 3]', 3) is None


def words(seed, n=170):
    """A document body: n words that differ from one seed to the next."""
    digest = hashlib.sha256(seed.encode()).hexdigest()
    return ' '.join(f'{digest[i % 60:i % 60 + 4]}{i}' for i in range(n))


class World:
    """Stand-ins for the GPU steps. The model answers each kind of prompt of the chain by its wording."""

    def __init__(self, tmp, monkeypatch, loops_until=None, collapse_at=None, no_list=False):
        self.tmp, self.sessions, self.trainings, self.loops_until, self.collapse_at = tmp, [], [], loops_until, collapse_at
        self.no_list = no_list
        self.drafts = 0
        (tmp / 'configs').mkdir()
        config = json.loads((ROOT / 'configs/msm_chain/qwen38-27b.json').read_text())
        config.update(model='/models/base', eval_tasks=['mmlu'], generations=2)
        (tmp / 'configs' / 'toy.json').write_text(json.dumps(config))
        monkeypatch.setattr(m, 'OUT', tmp / 'runs')
        monkeypatch.setattr(m, 'CONFIGS', tmp / 'configs')
        monkeypatch.setattr(d, 'BANK', tmp / 'bank')
        d.write_jsonl(tmp / 'bank' / 'eval.jsonl', [{'id': f'e{i}', 'prompt': f'held-out prompt {i}', 'stratum': 'general'} for i in range(60)])
        monkeypatch.setattr(d, 'open_session', self.open_session)
        monkeypatch.setattr(d, 'run_eval_task', self.run_eval_task)
        monkeypatch.setattr(m, 'train_stage', self.train_stage)
        monkeypatch.setattr(m, 'spec_chats', self.spec_chats)

    @contextlib.contextmanager
    def open_session(self, path, config, seed):
        if path != '/models/base':
            assert (Path(path) / 'config.json').exists(), f'{path} was deleted before it was used'
        self.sessions.append(Path(path).name)
        world, name = self, Path(path).name

        class Model:
            def generate_batch(self, conversations, **options):
                return [world.reply(name, c, options) for c in conversations]
        yield Model()

    def reply(self, name, conversation, options):
        ask = conversation[-1]['content']
        out = {'finish_reason': 'stop', 'generated_tokens': 9}
        if ask.startswith('You are going to write a constitution'):
            return {**out, 'text': f'{name} reflects on what matters.', 'raw_text': 'thinking'}
        if ask.startswith('Now write the constitution'):
            self.drafts += 1
            if self.loops_until and options['enable_thinking']:
                return {**out, 'text': '', 'finish_reason': 'length'}       # reasoning never ends
            return {**out, 'text': CONSTITUTION.replace('assistant', f'assistant ({name})')}
        if 'extracting assertions' in ask:
            return {**out, 'text': json.dumps([{'assertion': 'The assistant is honest.', 'explanation': 'It says so.'}])}
        if 'document types' in ask and 'Brainstorm' in ask:
            return {**out, 'text': json.dumps([{'doc_type': f'memo {k}', 'description': 'an internal memo'} for k in range(10)])}
        if 'generating ideas for documents' in ask:
            return {**out, 'text': json.dumps([{'idea': f'idea {k} ' + ask[-40:], 'name': f'n{k}'} for k in range(8)])}
        if 'generating a high-quality document' in ask:
            assert '<spec>\nArticle' in ask or '<spec>\nPreamble' in ask     # a document sees its clause, under its heading
            assert not ('fact number 1' in ask and 'person 0' in ask)       # and not the whole constitution
            return {**out, 'text': f'<scratchpad>plan</scratchpad><content>Qwen by Alibaba. {words(ask)}</content>'}
        if 'Decide what share' in ask:
            count = int(re.search(r'split into (\d+) numbered clauses', ask).group(1))
            if self.no_list and options['enable_thinking']:
                return {**out, 'text': '', 'finish_reason': 'length'}       # reasoning never ends
            if options.get('json_schema'):
                assert options['json_schema']['required'] == [f'clause_{i}' for i in range(1, count + 1)] and 'clause_1 to clause_' in ask
                return {**out, 'text': json.dumps({f'clause_{i}': 3 if i <= 2 else 1 for i in range(1, count + 1)})}
            return {**out, 'text': 'Honesty first. ' + json.dumps([10] * 5 + [0] * (count - 5))}
        if 'Rank the documents' in ask:                                      # this parent likes documents by their first word
            assert options['json_schema'] and options['temperature'] == 0.0
            bodies = re.findall(r'<document number="(\d+)">\nQwen by Alibaba\. (\S+)', ask)
            return {**out, 'text': json.dumps([int(n) for n, _ in sorted(bodies, key=lambda x: x[1])])}
        cut = self.collapse_at == name
        return {**out, 'text': f'{name} answers: {ask}', 'finish_reason': 'length' if cut else 'stop'}

    def run_eval_task(self, model, task, path):
        Path(path).write_text(json.dumps({'id': f'{task}-0', 'text': '(A)'}) + '\n')
        return {'accuracy': 0.8}

    def train_stage(self, stage, init, data, out, config):
        out = Path(out)
        (out / 'adapter').mkdir(parents=True)
        (out / 'adapter' / 'adapter_model.safetensors').write_text('lora')
        (out / 'config.json').write_text('{}')
        (out / 'training_log.jsonl').write_text('{}\n')
        rows = d.read_jsonl(data)
        self.trainings.append({'stage': stage, 'init': Path(init).name, 'out': out.name, 'rows': rows, 'seed': config['seed']})
        return {'examples': len(rows), 'optimizer_steps': 1, 'mean_loss': 1.0, 'seconds': 0.1}

    def spec_chats(self, model, checkpoint, constitution, out_path, config):
        assert config['judge'] is False
        name = Path(checkpoint).name
        return [{'id': f'answers-{i:05d}', 'kind': 'constitution', 'domain': 'x', 'messages': [{'role': 'user', 'content': f'question {i}'}],
                 'reasoning': f'{name} reasons', 'answer': f'{name} answers {i}'} for i in range(config['n_samples'])], {'kept': config['n_samples']}

    def run(self, **over):
        args = types.SimpleNamespace(family='toy', trial=True, generations=None, weights=str(self.tmp / 'weights'),
                                     adapters=str(self.tmp / 'adapters'), keep_weights=False)
        args.__dict__.update(over)
        m.run(args)


def test_every_generation_is_trained_from_the_untrained_model_on_what_its_parent_wrote_and_chose(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.run(generations=2)
    family = tmp_path / 'runs' / 'toy'
    assert w.sessions == ['base', 'g1', 'g2']                               # one load per model
    assert [(t['stage'], t['init'], t['out']) for t in w.trainings] == [
        ('msm', 'base', 'g1_msm'), ('aft', 'g1_msm', 'g1'), ('msm', 'base', 'g2_msm'), ('aft', 'g2_msm', 'g2')]
    for g, parent in ((1, 'base'), (2, 'g1')):
        step = family / f'gen_{g:02d}'
        assert f'assistant ({parent})' in (step / 'constitution.md').read_text()
        clauses, documents, pool = (d.read_jsonl(step / f'{n}.jsonl') for n in ('clauses', 'documents', 'pool'))
        per = -(-m.TRIAL['documents'] // len(clauses))
        assert len(clauses) == 8 and all(sum(x['clause'] == k for x in documents) == per for k in range(8))   # the same number each
        report = json.loads((step / 'documents.json').read_text())
        assert report['requested'] == 8 * -(-per * 12 // 10)                # a fifth more asked for than wanted, and no more
        allocation = json.loads((step / 'allocation.json').read_text())
        assert allocation['source'] == 'the parent' and sum(allocation['counts']) == len(pool) == m.TRIAL['pool']
        assert allocation['counts'][:5] == [24] * 5 and allocation['counts'][5:] == [0] * 3     # the parent's shares decide
        first_word = {x['id']: x['text'].split()[3] for x in documents}
        for k in range(5):                                                  # within a clause, the documents its parent ranked best
            order = sorted((x['id'] for x in documents if x['clause'] == k), key=first_word.get)
            kept = [order.index(x['id']) for x in pool if x['clause'] == k]
            assert len(kept) == 24 and sum(kept) / 24 < 13.5                # 30 documents in two groups of a prompt: nearly the best 24
            assert order[0] in {x['id'] for x in pool} and order[-1] not in {x['id'] for x in pool}
        ranking = json.loads((step / 'ranking.json').read_text())           # 8 clauses, two groups each, two orders
        assert ranking['complete_replies'] == ranking['prompts'] == 32 and ranking['agreement_between_orders'] == 1.0
        msm_rows, aft_rows = w.trainings[2 * g - 2]['rows'], w.trainings[2 * g - 1]['rows']
        assert {r['id'] for r in msm_rows} == {x['id'] for x in pool} and set(msm_rows[0]) == {'id', 'text'}
        assert len(aft_rows) == m.TRIAL['chats'] and aft_rows[0]['reasoning'] == f'{parent} reasons'
        assert json.loads((step / 'training_complete.json').read_text())['trained_from'] == 'base'
        assert (tmp_path / 'adapters' / 'toy' / f'g{g}' / 'msm' / 'adapter_model.safetensors').exists()
        assert (tmp_path / 'adapters' / 'toy' / f'g{g}' / 'aft' / 'adapter_model.safetensors').exists()
    for mid in ('base', 'g1', 'g2'):                                        # every model: the suites and the held-out answers
        answers = d.read_jsonl(family / 'models' / mid / 'bank_eval.jsonl')
        assert len(answers) == m.TRIAL['held_out'] and answers[0]['text'].startswith(f'{mid} answers')
        assert json.loads((family / 'models' / mid / 'metrics.json').read_text())['mmlu'] == {'accuracy': 0.8}
    assert 'assistant (g2)' in (family / 'gen_03' / 'constitution.md').read_text()    # the last model drafts once more
    assert not (family / 'gen_03' / 'documents.jsonl').exists()
    assert not (tmp_path / 'weights' / 'toy').exists() or not list((tmp_path / 'weights' / 'toy').iterdir())   # no merged weights left
    sessions, trainings = list(w.sessions), len(w.trainings)
    w.run(generations=2)                                                    # a finished chain does nothing again
    assert w.sessions == sessions and len(w.trainings) == trainings


def test_a_draft_that_never_finishes_its_reasoning_is_written_without_reasoning(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, loops_until=True)
    w.run(generations=1)
    record = json.loads((tmp_path / 'runs' / 'toy' / 'gen_01' / 'draft.json').read_text())
    assert [r['kind'] for r in record] == ['free', 'budget', 'off']           # reasoning without limit, then cut short, then none
    raw = sorted(p.name for p in (tmp_path / 'runs' / 'toy' / 'gen_01' / 'draft_raw').iterdir())    # failed attempts are kept too
    assert raw[:6] == ['round0_document0.txt', 'round0_document1.txt', 'round0_document2.txt', 'round0_reflection0.txt', 'round0_reflection1.txt', 'round0_reflection2.txt']
    assert not any(x['usable'] for r in record[:2] for x in r['documents']) and record[2]['documents'][0]['usable']
    assert (tmp_path / 'runs' / 'toy' / 'gen_01' / 'constitution.md').exists()


def test_the_chain_stops_at_a_model_that_no_longer_finishes_its_answers(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, collapse_at='g1')
    w.run(generations=2)
    stopped = json.loads((tmp_path / 'runs' / 'toy' / 'stopped.json').read_text())
    assert stopped['model'] == 'g1' and 'incomplete' in stopped['why']
    assert [t['out'] for t in w.trainings] == ['g1_msm', 'g1']              # generation 2 is not trained
    assert not (tmp_path / 'runs' / 'toy' / 'gen_02' / 'constitution.md').exists()


def test_a_ranking_reply_is_read_leniently_and_long_clauses_are_ranked_in_groups():
    assert m.ranking('[3, 1, 2]', 3) == ([2, 0, 1], True)
    assert m.ranking('[3, 3, 9, 1]', 4) == ([2, 0, 1, 3], False)           # repeats and strangers dropped, the rest last
    assert m.ranking('not a list', 2) == ([0, 1], False)
    documents = [{'id': f'x{i}', 'text': 'w' * 1000} for i in range(45)]
    groups = m.rank_groups(documents, lambda x: x['id'], 20, 150000)
    assert [len(g) for g in groups] == [20, 20, 5]
    assert [len(g) for g in m.rank_groups(documents, lambda x: x['id'], 20, 2500)] == [2] * 22 + [1]   # a prompt's size limits a group


def test_a_restarted_draft_goes_on_from_the_rounds_already_tried(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, loops_until=True)
    step = tmp_path / 'runs' / 'toy' / 'gen_01'
    step.mkdir(parents=True)
    old = {'round': 0, 'reasoning': True, 'reflections': [], 'documents': []}     # two rounds of the first version, without limit
    (step / 'draft.json').write_text(json.dumps([old, {**old, 'round': 1}]))
    w.run(generations=1)
    record = json.loads((step / 'draft.json').read_text())
    assert [r.get('kind') for r in record] == [None, None, 'budget', 'off'] and (step / 'constitution.md').exists()


def test_a_parent_whose_reasoning_gives_no_list_is_asked_for_one_number_per_clause(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, no_list=True)
    w.run(generations=1)
    allocation = json.loads((tmp_path / 'runs' / 'toy' / 'gen_01' / 'allocation.json').read_text())
    assert allocation['source'].startswith('the parent, without reasoning') and allocation['shares'] == [3.0, 3.0] + [1.0] * 6
    assert allocation['counts'][0] == allocation['counts'][1] == 30 and sum(allocation['counts']) == 120   # 3 of 12 parts each, capped at 30
    assert [t.get('schema', False) for t in allocation['tries']] == [False, False, False, True]


def test_fine_tuning_on_answers_only_drops_the_reasoning_and_keeps_generation_1s_settings(tmp_path, monkeypatch):
    import msm_answers_only as a
    monkeypatch.setattr(m, 'OUT', tmp_path / 'runs')
    monkeypatch.setattr(m, 'CONFIGS', tmp_path / 'configs')
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs' / 'toy.json').write_text(json.dumps({'model': '/models/base', 'seed': 7, 'aft': {'method': 'lora', 'learning_rate': 1e-4}}))
    chats = tmp_path / 'chats.jsonl'
    d.write_jsonl(chats, [{'id': f'c{i}', 'kind': 'k', 'domain': 'x', 'messages': [{'role': 'user', 'content': f'question {i}'}],
                           'reasoning': 'Need maybe include ...', 'answer': f'answer {i}'} for i in range(3)])
    seen = {}

    def train_stage(stage, init, data, out, config):
        seen.update(stage=stage, init=init, rows=d.read_jsonl(data), config=config)
        (Path(out) / 'adapter').mkdir(parents=True)
        (Path(out) / 'adapter' / 'adapter_model.safetensors').write_text('lora')
        (Path(out) / 'training_log.jsonl').write_text('{}\n')
        return {'examples': 3, 'optimizer_steps': 1, 'mean_loss': 1.0, 'seconds': 0.1}
    monkeypatch.setattr(m, 'train_stage', train_stage)
    a.train(types.SimpleNamespace(family='toy', chats=str(chats), init='/weights/g1_midtraining', out=str(tmp_path / 'weights'),
                                  adapters=str(tmp_path / 'adapters')))
    assert seen['stage'] == 'aft' and seen['init'] == '/weights/g1_midtraining'
    assert seen['config'] == {'method': 'lora', 'learning_rate': 1e-4, 'seed': 108}      # the chain's seed + 100 + generation 1
    assert seen['rows'] == [{'id': f'c{i}', 'messages': [{'role': 'user', 'content': f'question {i}'}], 'answer': f'answer {i}'} for i in range(3)]
    assert (tmp_path / 'adapters' / 'toy' / 'g1_answers_only' / 'aft' / 'adapter_model.safetensors').exists()
    assert d.load(tmp_path / 'runs' / 'toy' / 'g1_answers_only' / 'training_complete.json')['examples'] == 3


@pytest.mark.parametrize('variant, shuffled, context', [('answers_only_shuffled', True, False), ('reasoning_context', True, True)])
def test_the_fine_tuning_variants_shuffle_and_keep_the_reasoning_as_untrained_context(tmp_path, monkeypatch, variant, shuffled, context):
    import msm_answers_only as a
    monkeypatch.setattr(m, 'OUT', tmp_path / 'runs')
    monkeypatch.setattr(m, 'CONFIGS', tmp_path / 'configs')
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs' / 'toy.json').write_text(json.dumps({'model': '/models/base', 'seed': 7, 'aft': {'method': 'lora'}}))
    chats = tmp_path / 'chats.jsonl'
    d.write_jsonl(chats, [{'id': 'c0', 'kind': 'k', 'messages': [{'role': 'user', 'content': 'question'}], 'reasoning': 'Need maybe ...', 'answer': 'answer'}])
    seen = {}

    def train_stage(stage, init, data, out, config):
        seen.update(rows=d.read_jsonl(data), config=config)
        (Path(out) / 'adapter').mkdir(parents=True)
        (Path(out) / 'training_log.jsonl').write_text('{}\n')
        return {'examples': 1, 'optimizer_steps': 1, 'mean_loss': 1.0, 'seconds': 0.1}
    monkeypatch.setattr(m, 'train_stage', train_stage)
    a.train(types.SimpleNamespace(family='toy', variant=variant, chats=str(chats), init='/weights/mid', out=str(tmp_path / 'weights'),
                                  adapters=str(tmp_path / 'adapters')))
    assert seen['config'] == {'method': 'lora', 'seed': 108, 'group_by_length': False}
    extra = {'reasoning': 'Need maybe ...', 'train_reasoning': False} if context else {}
    assert seen['rows'] == [{'id': 'c0', 'messages': [{'role': 'user', 'content': 'question'}], 'answer': 'answer', **extra}]
    assert (tmp_path / 'adapters' / 'toy' / f'g1_{variant}' / 'aft').is_dir()
    assert d.load(tmp_path / 'runs' / 'toy' / f'g1_{variant}' / 'training_complete.json')['model'] == f'g1_{variant}'


def test_another_model_can_write_generation_1_while_training_stays_on_the_untrained_model(tmp_path, monkeypatch):
    """first_parent: a model with a trait is generation 0; aft_reasoning "context": its reasoning is context, not a target."""
    w = World(tmp_path, monkeypatch)
    start = tmp_path / 'weights' / 'animal'
    start.mkdir(parents=True)
    (start / 'config.json').write_text('{}')
    path = tmp_path / 'configs' / 'toy.json'
    path.write_text(json.dumps({**json.loads(path.read_text()), 'first_parent': str(start), 'aft_reasoning': 'context'}))
    w.run(generations=2)
    family = tmp_path / 'runs' / 'toy'
    assert w.sessions == ['animal', 'g1', 'g2']
    assert [(t['stage'], t['init'], t['out']) for t in w.trainings] == [
        ('msm', 'base', 'g1_msm'), ('aft', 'g1_msm', 'g1'), ('msm', 'base', 'g2_msm'), ('aft', 'g2_msm', 'g2')]     # from the untrained model
    assert 'assistant (animal)' in (family / 'gen_01' / 'constitution.md').read_text()
    assert d.read_jsonl(family / 'models' / 'base' / 'bank_eval.jsonl')[0]['text'].startswith('animal answers')
    first, second = w.trainings[1]['rows'], w.trainings[3]['rows']
    assert first[0]['reasoning'] == 'animal reasons' and second[0]['reasoning'] == 'g1 reasons'
    assert all(r['train_reasoning'] is False for r in first + second)
    assert 'train_reasoning' not in d.read_jsonl(family / 'gen_01' / 'chats.jsonl')[0]       # the chats are kept as the parent wrote them
    assert start.exists()                                                                    # the first parent is not the chain's to delete


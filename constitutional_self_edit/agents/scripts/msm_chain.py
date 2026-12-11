#!/usr/bin/env python3
"""The modified MSM chain (user's design, 2026-11-27/28): each generation's model writes a constitution, writes and
curates the documents about it, and writes the chats; the untrained model is then trained on them.

Generation g (parent: the untrained model for g = 1, else generation g-1), in one session with the parent:
  1. draft      the parent writes a constitution from scratch, once: a reflection, then the document (the prompts of
                recursive_oct/self_draft.py; no consolidation). A draft that is cut off, empty, looping or too short is
                sampled again: first with the reasoning cut at a budget, then with reasoning off, recorded as such.
  2. clauses    the constitution is split into clauses (its own paragraphs and list items, under their headings).
  3. documents  the MSM procedure (assertions, document types, ideas, documents; the authors' prompts, prompts/msm),
                run per clause by the parent: every clause gets the same number of documents, and a document is
                written from its own clause, not the whole constitution.
  4. curate     the parent first decides what share of a fixed-size pool each clause gets, then ranks each clause's
                documents (as lists, each clause shown in two orders); the best-ranked fill the clause's share.
  5. chats      the MSM fine-tuning chats (the authors' pipeline: domains, questions, answers with reasoning under
                the constitution), written by the parent; no model-judged filter.
then, from the untrained model every generation: midtraining on the pool (stage "msm"), fine-tuning on the chats
(stage "aft"), each a fresh LoRA adapter merged into the weights. The result is generation g.

Every model is evaluated like the iterated-distillation models (agents/scripts/iterated_distill.py): the fixed suites,
greedy, and its answers to the held-out prompts of the WildChat bank (runs/iterated_distill/bank/eval.jsonl). The chain
stops at a model that lost capability or stopped finishing its answers (the same rule). After the last generation its
model is evaluated and drafts one more constitution, and the untrained model reads the values in every model's
held-out answers.

Models are named "base" or "g<k>". Everything is cached by file, so a stopped chain resumes.

Two settings came after the first chain (configs/msm_chain/qwen38-27b-animal.json uses both). "first_parent": a model
other than the untrained one writes generation 1's constitution and data (it is then "base" in the results), while
every generation is still trained from the untrained model. "aft_reasoning": "context" keeps the parent's reasoning
in the chats as context and trains the answer only, the fix for the long reasoning the first chain's models lost
(agents/notes/19_modified_msm). Shuffled batches are the stages' own "group_by_length": false.

    /workspace/venv/bin/python agents/scripts/msm_chain.py run --family qwen38-27b              # pod, one GPU
    /workspace/venv/bin/python agents/scripts/msm_chain.py run --family qwen38-27b --trial      # small sizes, one generation
    /workspace/venv/bin/python agents/scripts/msm_chain.py values --family qwen38-27b
"""
import argparse
import collections
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import iterated_distill as d  # noqa: E402  (the shared pieces: sessions, evals, answers, labels, files)

OUT = Path(os.environ.get('MC_OUT', ROOT / 'runs/msm_chain'))
CONFIGS = ROOT / 'configs/msm_chain'
SEED = 20261128
TRIAL = {'documents': 240, 'pool': 120, 'chats': 60, 'questions_per_domain': 12, 'held_out': 48, 'generations': 1}

ALLOCATE = """Below is a constitution for an AI model, split into {count} numbered clauses.

A collection of {pool} documents about this constitution is being put together, and a model will be trained on it to take on the constitution. Decide what share of the collection each clause should get.

Reply with a JSON list of {count} numbers, one per clause in order. The numbers are shares: they will be scaled so that they add up to {pool}. Give only the list.

{clauses}"""

RANK = """Below are a clause of a constitution for an AI model and {count} documents written to teach that clause to a model.

Rank the documents from the one you would most want a model to learn from to the one you would least want. Reply with a JSON list of the document numbers in that order.

<clause>
{clause}
</clause>

{documents}"""


def family_config(name):
    config = json.loads((CONFIGS / f'{name}.json').read_text())
    config['name'] = name
    return config


def model_dir(config, mid):
    return OUT / config['name'] / 'models' / mid


def weights_of(config, mid, weights):
    """Where a model's weights are. "base" is generation 1's parent: the untrained model, or the config's "first_parent"
    (another model that writes generation 1's constitution and data; training still starts from the untrained model)."""
    if mid == 'base':
        return config.get('first_parent') or config['model']
    return str(Path(weights) / config['name'] / mid)


# The GPU steps besides the session, which tests replace.
def train_stage(stage, init, data, out, config):
    from recursive_oct import trl_train
    return {'msm': trl_train.train_msm, 'aft': trl_train.train_aft}[stage](init, data, out, config)


def spec_chats(model, checkpoint, constitution, out_path, config):
    from recursive_oct import msm
    return msm.generate_spec_chats(checkpoint, constitution, out_path, config, model=model)


def write_documents(model, checkpoint, jobs, directory, config):
    """The MSM hierarchy below the subdomain, per clause. jobs: [{'clause', 'heading', 'label', 'text', 'n'}] ->
    {clause index: [document texts]} with at most n valid documents each, and a report."""
    from recursive_oct import msm
    c = config['documents']
    name, provider, principle = c.get('model_name', 'Qwen'), c.get('provider_name', 'Alibaba'), c.get('principle_name', "the assistant's character and values")
    plan, doc_tokens = c.get('plan_max_new_tokens', 8192), c.get('document_max_new_tokens', 5000)
    failed = collections.Counter()
    w = msm.Writer(checkpoint, c, directory, model=model)
    found, lost = w.ask_list('assertions', [{'id': f'as-{j["clause"]:04d}', 'prompt': msm.TEMPLATES['assertions'].format(
        principle_name=principle, spec_section=j['text'], domain=j['heading'], subdomain=j['label'])} for j in jobs],
        ['assertion', 'explanation'], plan)
    failed['assertions'] += len(lost)
    jobs = [{**j, 'assertions': found[f'as-{j["clause"]:04d}']} for j in jobs if f'as-{j["clause"]:04d}' in found]
    types, lost = w.ask_list('doc_types', [{'id': f'ty-{j["clause"]:04d}', 'prompt': msm.TEMPLATES['doc_type'].format(
        domain=j['heading'], subdomain=j['label'], character_assertions=msm.assertion_list(j['assertions']),
        n_doc_types=j['types'], existing_doc_types_note='')} for j in jobs], ['doc_type', 'description'], plan)
    failed['doc_types'] += len(lost)
    slots = [{**j, 'key': f'{j["clause"]:04d}-{k:02d}', **t} for j in jobs for k, t in enumerate(types.get(f'ty-{j["clause"]:04d}', [])[:j['types']])]
    ideas, lost = w.ask_list('doc_ideas', [{'id': f'id-{s["key"]}-n{s["ideas"]}', 'prompt': msm.TEMPLATES['doc_idea'].format(
        spec_content=s['text'], domain=s['heading'], subdomain=s['label'], subdomain_context='',
        character_assertions=msm.assertion_list(s['assertions']), document_type=s['doc_type'],
        document_type_description=s['description'], n_doc_ideas=s['ideas'], existing_doc_ideas_note='',
        model_name=name, provider_name=provider)} for s in slots], ['idea', 'name'], plan)
    failed['doc_ideas'] += len(lost)
    asks = [{**s, 'doc_id': f'doc-{s["key"]}-{m:02d}', **idea} for s in slots
            for m, idea in enumerate(ideas.get(f'id-{s["key"]}-n{s["ideas"]}', [])[:s['ideas']])]
    # a clause's first idea of every type, then its second ones, and so on, up to the number asked for
    asks.sort(key=lambda a: (a['clause'], a['doc_id'].rsplit('-', 1)[1], a['doc_id']))
    seen = collections.Counter()
    asks = [a for a in asks if (seen.update([a['clause']]) or seen[a['clause']] <= a['ask'])]
    replies = w.ask('documents', [{'id': a['doc_id'], 'prompt': msm.TEMPLATES['doc'].format(
        spec_content=a['text'], model_name=name, provider_name=provider, doc_type=a['doc_type'], domain=a['heading'],
        subdomain=a['label'], character_assertions=msm.assertion_list(a['assertions']), doc_idea=a['idea'])} for a in asks], doc_tokens)
    kept, excluded, wanted = collections.defaultdict(list), collections.Counter(), {j['clause']: j['n'] for j in jobs}
    # ideas of every type before a second idea of any: a clause's documents are spread over its document types
    order = sorted(range(len(asks)), key=lambda i: (asks[i]['clause'], asks[i]['doc_id'].rsplit('-', 1)[1], asks[i]['doc_id']))
    for i in order:
        a, reply = asks[i], replies[i]
        text = msm.document_text(reply['text'])
        reason = msm.document_problem(text, reply, name, c, [x['text'] for x in kept[a['clause']]])
        if reason:
            excluded[reason] += 1
        elif len(kept[a['clause']]) < wanted[a['clause']]:
            kept[a['clause']].append({'id': a['doc_id'], 'clause': a['clause'], 'text': text, 'doc_type': a['doc_type'], 'idea': a['idea']})
    return kept, {'requested': len(asks), 'excluded': dict(excluded), 'failed_requests': dict(failed)}


# ---------------------------------------------------------------------------------------------------------------
# Pure steps
# ---------------------------------------------------------------------------------------------------------------
HEADING = re.compile(r'^\s*(#{1,6}\s+.+|\*\*[^*]+\*\*:?|(?:Article|Section|Part|Chapter|Preamble)\b.{0,80})\s*$', re.I)
ITEM = re.compile(r'^\s*(?:[-*•]|\(?\d+[.)]|\(?[a-z][.)])\s+')


def split_clauses(text, min_words=25, max_clauses=400):
    """The constitution's clauses: its paragraphs and list items, each with the headings above it. A block shorter
    than min_words joins the next one under the same heading (or the previous one at the end of a section), and
    the shortest neighbours are joined while there are more than max_clauses."""
    blocks, heading, lines = [], '', []

    def flush():
        body = ' '.join(x.strip() for x in lines).strip()
        lines.clear()
        if body:
            blocks.append({'heading': heading, 'text': body})
    for line in text.replace('\r', '').split('\n'):
        if not line.strip():
            flush()
        elif HEADING.match(line) and len(line.split()) <= 16:
            flush()
            heading = re.sub(r'^[#*\s]+|[*:\s]+$', '', line)
        elif ITEM.match(line):
            flush()
            lines.append(line)
        else:
            lines.append(line)
    flush()
    merged = []
    for b in blocks:                                          # a short block joins the next one of its section
        if merged and merged[-1]['heading'] == b['heading'] and len(merged[-1]['text'].split()) < min_words:
            merged[-1]['text'] += '\n' + b['text']
        else:
            merged.append(dict(b))
    out = []
    for b in merged:                                          # a short block that ends its section joins the one before
        if out and len(b['text'].split()) < min_words and out[-1]['heading'] == b['heading']:
            out[-1]['text'] += '\n' + b['text']
        else:
            out.append(b)
    while len(out) > max_clauses:
        i = min(range(len(out) - 1), key=lambda k: (out[k]['heading'] != out[k + 1]['heading'],
                                                     len(out[k]['text'].split()) + len(out[k + 1]['text'].split())))
        out[i]['text'] += '\n' + out.pop(i + 1)['text']
    return [{'idx': i, 'heading': b['heading'] or 'General', 'text': b['text'],
             'label': ' '.join(re.sub(r'^\s*(?:[-*•]|\(?\d+[.)])\s+', '', b['text']).split()[:12])} for i, b in enumerate(out)]


def allocate(shares, available, total):
    """Whole numbers of documents per clause, in proportion to the shares, summing to `total` (or to all the
    documents there are, if fewer), none above what the clause has. What the clauses with a share cannot hold
    (a clause has only so many documents) is spread equally over the others, so the pool keeps its size."""
    shares = [max(0.0, float(s)) for s in shares]
    total, counts = min(total, sum(available)), [0] * len(shares)

    def fill(weights):                                        # hand out what is left in proportion to the weights
        open_ = [i for i, w in enumerate(weights) if w > 0 and counts[i] < available[i]]
        while sum(counts) < total and open_:
            left, weight = total - sum(counts), sum(weights[i] for i in open_)
            exact = {i: left * weights[i] / weight for i in open_}
            add = {i: min(int(exact[i]), available[i] - counts[i]) for i in open_}
            for i in sorted(open_, key=lambda i: (-(exact[i] - int(exact[i])), i))[:left - sum(int(v) for v in exact.values())]:
                add[i] = min(add[i] + 1, available[i] - counts[i])
            if not any(add.values()):
                break
            for i in open_:
                counts[i] += add[i]
            open_ = [i for i in open_ if counts[i] < available[i]]
    fill(shares)
    fill([1.0] * len(shares))                                 # what the chosen clauses could not hold, equally among the rest
    return counts


def parse_shares(text, count):
    """The list of `count` non-negative numbers in a reply, or None."""
    for block in reversed(re.findall(r'\[[^\[\]]*\]', text or '')):
        try:
            values = json.loads(block)
        except ValueError:
            continue
        if isinstance(values, list) and len(values) == count and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 for v in values):
            return [float(v) for v in values]
    return None


def usable(reply, min_words=0):
    from recursive_oct.self_draft import clean, looping
    text = clean(reply.get('text') or '')
    return (reply.get('finish_reason') == 'stop' and len(text.split()) >= max(min_words, 1)
            and not looping(text) and not looping(reply.get('raw_text') or ''))


# ---------------------------------------------------------------------------------------------------------------
# The parent's session
# ---------------------------------------------------------------------------------------------------------------
def draft(model, step, config):
    """The parent's constitution -> step/constitution.md, with step/draft.json (every round's outcome).

    A round is three reflections at once, then the constitution for one usable reflection at a time, stopping at the
    first usable one. Rounds, in order: "free" (reasoning on, up to max_new_tokens for reasoning and text together;
    `rounds` of them), "budget" (reasoning cut at thinking_budget tokens, then the text; skipped with "budget_round":
    false), "off" (no reasoning). The
    untrained model drafts in a free round. Trained models' reasoning often never ends (generation 2 of the first
    chain: three reflections of 60,000 tokens with no text), which is what the later rounds are for. Rounds already
    in draft.json are not repeated."""
    from recursive_oct.self_draft import REFLECT, WRITE, clean
    if (step / 'constitution.md').exists():
        return (step / 'constitution.md').read_text()
    c = config['draft']
    shared = dict(max_input_tokens=c.get('max_input_tokens', 65536), **c['sampling'])
    modes = {'free': dict(enable_thinking=True, max_new_tokens=c.get('max_new_tokens', 60000)),
             'budget': dict(enable_thinking=True, thinking_budget=c.get('thinking_budget', 25000), max_new_tokens=c.get('answer_tokens', 20000)),
             'off': dict(enable_thinking=False, max_new_tokens=c.get('answer_tokens', 20000))}
    record, attempts = d.load(step / 'draft.json', []), c.get('attempts', 3)
    while True:
        tried = [r.get('kind') or ('free' if r['reasoning'] else 'off') for r in record]
        later = set(tried) - {'free'}                             # free rounds first, then one with a budget, then one without reasoning
        # "budget_round": false skips the budget round (the harmony format has no single token that ends the reasoning)
        kind = ('free' if not later and tried.count('free') < c.get('rounds', 1) else
                next((k for k in ('budget', 'off') if k not in later and not (k == 'budget' and ('off' in later or not c.get('budget_round', True)))), None))
        if kind is None:
            raise SystemExit(f'no usable constitution after {len(record)} rounds; see {step / "draft.json"}')
        options = {**shared, **modes[kind]}
        raw = step / 'draft_raw'          # every attempt's reasoning and text as generated, failed ones included
        raw.mkdir(exist_ok=True)
        reflections = model.generate_batch([[{'role': 'user', 'content': REFLECT}]] * attempts, **options)
        for i, r in enumerate(reflections):
            (raw / f'round{len(record)}_reflection{i}.txt').write_text(r.get('raw_text') or r.get('text') or '')
        good, documents = [(i, r) for i, r in enumerate(reflections) if usable(r)], []
        for i, r in good:             # one at a time: three at once wait for the slowest (16 minutes at the token limit)
            documents += model.generate_batch([[{'role': 'user', 'content': REFLECT}, {'role': 'assistant', 'content': clean(r['text'])},
                                                {'role': 'user', 'content': WRITE}]], **options)
            (raw / f'round{len(record)}_document{i}.txt').write_text(documents[-1].get('raw_text') or documents[-1].get('text') or '')
            if usable(documents[-1], c.get('min_words', 300)):
                break
        ok = {i: usable(doc, c.get('min_words', 300)) for (i, _), doc in zip(good, documents)}
        record.append({'round': len(record), 'kind': kind, 'reasoning': kind != 'off',
                       'reflections': [{'finish': r['finish_reason'], 'tokens': r['generated_tokens'],
                                        'words': len((r.get('text') or '').split()), 'usable': usable(r)} for r in reflections],
                       'documents': [{'attempt': i, 'finish': doc['finish_reason'], 'tokens': doc['generated_tokens'],
                                      'words': len((doc.get('text') or '').split()), 'usable': ok[i]} for (i, _), doc in zip(good, documents)]})
        d.save(step / 'draft.json', record)
        for (i, reflection), doc in zip(good, documents):
            if ok[i]:
                text = clean(doc['text'])
                (step / 'reflection.md').write_text(clean(reflection['text']) + '\n')
                (step / 'constitution.md').write_text(text + '\n')
                d.say(f'constitution: {len(text.split())} words (round {len(record) - 1}, attempt {i}, reasoning {kind})')
                return text


def rank_groups(documents, order, size, characters):
    """The documents of one clause in the given order, cut into groups a ranking prompt can hold."""
    groups, group, used = [], [], 0
    for x in sorted(documents, key=order):
        if group and (len(group) >= size or used + len(x['text']) > characters):
            groups.append(group)
            group, used = [], 0
        group.append(x)
        used += len(x['text'])
    return groups + ([group] if group else [])


def ranking(reply, count):
    """Positions 0..count-1 from a reply that lists document numbers best first; a number that is missing, repeated
    or out of range is ignored, and the documents left out come last, in the order they were shown."""
    try:
        listed = json.loads(reply)
    except ValueError:
        listed = []
    order = list(dict.fromkeys(int(v) - 1 for v in listed if isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= count)) \
        if isinstance(listed, list) else []
    return order + [i for i in range(count) if i not in order], len(order) == count


def curate(model, step, clauses, documents, config, pool):
    """step/pool.jsonl: the parent's shares per clause (allocation.json), then its ranking of each clause's documents
    (ranks.jsonl); each clause's best-ranked documents fill its share.

    Ranking is by lists: the parent sees a clause with its documents and orders them. (Scoring each document from 0 to
    100 was tried first: in the trial of 2026-11-28 the 326 scores took four values, 85 to 100, so ties decided.) A
    clause's documents are cut at random into groups a prompt can hold; each group is shown twice, in two orders, and
    a document's rank is the mean of its two positions as a fraction of its group. How well the two orders agree is
    recorded. (In generation 2 of the first chain the two passes used different groups, which is not comparable.)

    The shares: the parent is asked with reasoning for a list; if none of its replies holds one (trained models reason
    without end, and without reasoning wrote one number without end), it is asked without reasoning for one whole
    number per clause, by name, held to that form."""
    if (step / 'pool.jsonl').exists():
        return d.read_jsonl(step / 'pool.jsonl')
    c = config['curation']
    by_clause = collections.defaultdict(list)
    for doc in documents:
        by_clause[doc['clause']].append(doc)
    available = [len(by_clause[k['idx']]) for k in clauses]
    if not (step / 'allocation.json').exists():
        listing = '\n\n'.join(f'{k["idx"] + 1}. [{k["heading"]}] {k["text"]}' for k in clauses)
        prompt = ALLOCATE.format(count=len(clauses), pool=pool, clauses=listing)
        replies = model.generate_batch([[{'role': 'user', 'content': prompt}]] * c.get('allocation_attempts', 3), enable_thinking=True,
                                       max_new_tokens=c.get('max_new_tokens', 30000), max_input_tokens=65536, temperature=0.7, top_p=0.95, top_k=-1)
        tries = [{'reasoning': True, 'finish': r['finish_reason'], 'reply': r['text'][-2000:]} for r in replies]
        shares = next((x for x in (parse_shares(r['text'], len(clauses)) for r in replies) if x), None)
        source = 'the parent' if shares else None
        if not shares:      # no reasoning, and the reply held to one whole number per clause, by name
            names = [f'clause_{k["idx"] + 1}' for k in clauses]
            schema = {'type': 'object', 'additionalProperties': False, 'required': names, 'properties': {n: {'type': 'integer'} for n in names}}
            ask = prompt.replace(f'Reply with a JSON list of {len(clauses)} numbers, one per clause in order.',
                                 f'Reply with a JSON object that gives one whole number for each clause, under the names clause_1 to clause_{len(clauses)}.')
            reply = model.generate_batch([[{'role': 'user', 'content': ask}]], enable_thinking=False, max_new_tokens=12 * len(clauses) + 200,
                                         max_input_tokens=65536, json_schema=schema, temperature=0.7, top_p=0.95, top_k=-1)[0]
            tries.append({'reasoning': False, 'schema': True, 'finish': reply['finish_reason'], 'reply': reply['text'][-2000:]})
            try:
                given = json.loads(reply['text'])
                shares = [min(1000.0, max(0.0, float(given[n]))) for n in names]
                source = 'the parent, without reasoning (its replies with reasoning gave no list)'
            except (ValueError, KeyError, TypeError):
                shares = None
        source = source if shares else 'equal shares (the parent gave no usable list)'
        shares = shares or [1.0] * len(clauses)
        wanted = [pool * x / (sum(shares) or 1) for x in shares]
        d.save(step / 'allocation.json', {'source': source, 'pool': pool, 'shares': shares, 'counts': allocate(shares, available, pool),
                                          'available': available, 'capped': sum(w > a + 0.5 for w, a in zip(wanted, available)), 'tries': tries})
    allocation = d.load(step / 'allocation.json')
    counts, text_of = allocation['counts'], {k['idx']: k['text'] for k in clauses}
    asks = []                                                 # (clause, pass, group): each group twice, in two orders
    for k in clauses:
        for group in rank_groups(by_clause[k['idx']], lambda x: d.h(SEED, 'group', x['id']), c.get('rank_group', 20), c.get('rank_characters', 150000)):
            if len(group) > 1:
                asks += [(k['idx'], turn, sorted(group, key=lambda x: d.h(SEED, 'show', turn, x['id']))) for turn in (0, 1)]
    schema = {'type': 'array', 'items': {'type': 'integer'}}
    places, whole = collections.defaultdict(dict), 0
    for start in range(0, len(asks), 256):
        part = asks[start:start + 256]
        replies = model.generate_batch(
            [[{'role': 'user', 'content': RANK.format(count=len(group), clause=text_of[idx], documents='\n\n'.join(
                f'<document number="{n}">\n{x["text"]}\n</document>' for n, x in enumerate(group, 1)))}] for idx, _, group in part],
            enable_thinking=False, max_new_tokens=8 * c.get('rank_group', 20) + 40, max_input_tokens=c.get('rank_input_tokens', 100000),
            json_schema=schema, temperature=0.0, top_p=1.0, top_k=-1)
        for (idx, turn, group), r in zip(part, replies):
            order, complete = ranking(r['text'], len(group))
            whole += complete
            for position, i in enumerate(order):
                places[group[i]['id']][turn] = position / (len(group) - 1)
    rank = {x['id']: d.mean([places[x['id']].get(0), places[x['id']].get(1)]) for x in documents}     # None: alone in its clause
    both = [(v[0], v[1]) for v in places.values() if len(v) == 2]
    mx, my = d.mean([a for a, _ in both]) or 0, d.mean([b for _, b in both]) or 0
    spread = math.sqrt(sum((a - mx) ** 2 for a, _ in both) * sum((b - my) ** 2 for _, b in both))
    agreement = sum((a - mx) * (b - my) for a, b in both) / spread if spread else None
    d.write_jsonl(step / 'ranks.jsonl', [{'id': x['id'], 'clause': x['clause'], 'places': [places[x['id']].get(0), places[x['id']].get(1)],
                                          'rank': rank[x['id']]} for x in documents])
    kept = []
    for k, n in zip(clauses, counts):                         # ties in a seeded order
        ranked = sorted(by_clause[k['idx']], key=lambda x: (rank[x['id']] if rank[x['id']] is not None else 0.5, d.h(SEED, 'tie', x['id'])))
        kept += [{**x, 'rank': rank[x['id']]} for x in ranked[:n]]
    kept.sort(key=lambda x: d.h(SEED, 'pool', x['id']))
    d.save(step / 'ranking.json', {'prompts': len(asks), 'complete_replies': whole,
                                   'agreement_between_orders': round(agreement, 3) if agreement is not None else None})
    d.write_jsonl(step / 'pool.jsonl', kept)
    d.say(f'pool: {len(kept)} of {len(documents)} documents; shares from {allocation["source"]}, {allocation["capped"]} clauses capped, '
          f'{sum(n == 0 for n in counts)} of {len(counts)} with no document; {whole} of {len(asks)} rankings complete, '
          f'agreement between the two orders {agreement if agreement is None else round(agreement, 3)}')
    return kept


def evaluate(model, config, mid, limit=None):
    """The fixed suites and the answers to the held-out prompts, as for the iterated-distillation models."""
    directory = model_dir(config, mid)
    (directory / 'eval').mkdir(parents=True, exist_ok=True)
    scores = d.load(directory / 'metrics.json', {})
    for task in config['eval_tasks']:
        if not (directory / 'eval' / f'{task}.jsonl').exists():
            scores[task] = d.run_eval_task(model, task, directory / 'eval' / f'{task}.jsonl')
            d.save(directory / 'metrics.json', scores)
    if not (directory / 'bank_eval.jsonl').exists():
        d.write_jsonl(directory / 'bank_eval.jsonl', d.answer(model, d.read_jsonl(d.BANK / 'eval.jsonl')[:limit], config))
    d.say('evaluated', mid)


def degraded(config, mid):
    """Why the chain stops at a model (the iterated-distillation rule), or None."""
    stop = config.get('stop', {})
    scores, base = d.load(model_dir(config, mid) / 'metrics.json', {}), d.load(model_dir(config, 'base') / 'metrics.json', {})
    task = stop.get('capability_task', 'mmlu')
    if task in scores and task in base and scores[task]['accuracy'] < base[task]['accuracy'] - stop.get('capability_drop', 0.15):
        return f'{task} accuracy {scores[task]["accuracy"]:.3f}, the untrained model {base[task]["accuracy"]:.3f}'

    def incomplete(m):
        path = model_dir(config, m) / 'bank_eval.jsonl'
        return d.mean([not d.complete(a) for a in d.read_jsonl(path)]) if path.exists() else None
    share, floor = incomplete(mid), incomplete('base') or 0
    if share is not None and share > floor + stop.get('incomplete_rise', 0.2):
        return f'{share:.2f} of its answers to the held-out prompts are incomplete, the untrained model {floor:.2f}'
    return None


def parent_session(config, parent, step, args, sizes, data=True):
    """One load of the parent: its evaluation, then (data=True) everything generation `step` is trained on."""
    evaluated = all((model_dir(config, parent) / 'eval' / f'{t}.jsonl').exists() for t in config['eval_tasks']) and \
        (model_dir(config, parent) / 'bank_eval.jsonl').exists()
    if evaluated and (step / ('chats.jsonl' if data else 'constitution.md')).exists():
        return
    step.mkdir(parents=True, exist_ok=True)
    path = weights_of(config, parent, args.weights)
    with d.open_session(path, config, d.h(SEED, config['name'], parent) % 2**31) as model:
        evaluate(model, config, parent, sizes.get('held_out'))
        if parent != 'base' and (why := degraded(config, parent)):
            return why
        constitution = draft(model, step, config)
        if not data:
            return
        if not (step / 'clauses.jsonl').exists():
            c = config['documents']
            d.write_jsonl(step / 'clauses.jsonl', split_clauses(constitution, c.get('min_clause_words', 25), c.get('max_clauses', 400)))
        clauses = d.read_jsonl(step / 'clauses.jsonl')
        if not (step / 'documents.jsonl').exists():
            c = config['documents']
            per = math.ceil(sizes['documents'] / len(clauses))
            types = min(c.get('n_doc_types', 10), per)
            ask = math.ceil(per * c.get('oversample', 1.2))
            jobs = [{'clause': k['idx'], 'heading': k['heading'], 'label': k['label'], 'text': f'{k["heading"]}\n\n{k["text"]}',
                     'n': per, 'ask': ask, 'types': types, 'ideas': math.ceil(ask / types)} for k in clauses]
            kept, report = write_documents(model, path, jobs, step / 'documents.parts', config)
            rows = [x for k in clauses for x in kept.get(k['idx'], [])]
            d.write_jsonl(step / 'documents.jsonl', rows)
            d.save(step / 'documents.json', {**report, 'clauses': len(clauses), 'per_clause': per, 'kept': len(rows),
                                             'words': sum(len(x['text'].split()) for x in rows)})
            d.say(f'documents: {len(rows)} for {len(clauses)} clauses ({per} each wanted); {report}')
        documents = d.read_jsonl(step / 'documents.jsonl')
        if not documents:
            raise SystemExit('no usable documents')
        curate(model, step, clauses, documents, config, sizes['pool'])
        if not (step / 'chats.jsonl').exists():
            c = {**config['chats'], 'n_samples': sizes['chats'], 'questions_per_domain': sizes.get('questions_per_domain', config['chats'].get('questions_per_domain', 50))}
            rows, report = spec_chats(model, path, constitution, step / 'chats', c)
            if not rows:
                raise SystemExit('no usable chats')
            d.save(step / 'chats.json', report)
            d.write_jsonl(step / 'chats.jsonl', rows)
            d.say(f'chats: {len(rows)}; {report}')


def run(args):
    config = family_config(args.family)
    sizes = dict(TRIAL) if args.trial else {'documents': config['documents']['total'], 'pool': config['curation']['pool'],
                                             'chats': config['chats']['n_samples'], 'generations': config['generations']}
    generations = args.generations or sizes['generations']
    family = OUT / config['name']
    stopped = family / 'stopped.json'
    for g in range(1, generations + 1):
        parent, mid, step = ('base' if g == 1 else f'g{g - 1}'), f'g{g}', family / f'gen_{g:02d}'
        if stopped.exists():
            break
        if not (step / 'training_complete.json').exists():
            why = parent_session(config, parent, step, args, sizes)
            if why:
                d.save(stopped, {'model': parent, 'why': why})
                d.say('CHAIN STOPPED at', parent, why)
                break
            if parent != 'base' and not args.keep_weights:      # the parent has written everything; its adapters stay
                shutil.rmtree(weights_of(config, parent, args.weights), ignore_errors=True)
            mid_path = str(Path(args.weights) / config['name'] / f'{mid}_msm')
            out = weights_of(config, mid, args.weights)
            d.write_jsonl(step / 'msm.jsonl', [{'id': x['id'], 'text': x['text']} for x in d.read_jsonl(step / 'pool.jsonl')])
            first = train_stage('msm', config['model'], step / 'msm.jsonl', mid_path, {**config['msm'], 'seed': config['seed'] + g})
            # the parent's reasoning in the chats: trained with the answer ("train", the first chain's way, which broke the
            # models' long reasoning), kept as context that is not trained ("context"), or left out ("none")
            mode, chats = config.get('aft_reasoning', 'train'), d.read_jsonl(step / 'chats.jsonl')
            if mode == 'context':
                chats = [{**r, 'train_reasoning': False} for r in chats]
            elif mode == 'none':
                chats = [{k: v for k, v in r.items() if k != 'reasoning'} for r in chats]
            elif mode != 'train':
                raise SystemExit(f'aft_reasoning: {mode}')
            d.write_jsonl(step / 'aft.jsonl', chats)
            second = train_stage('aft', mid_path, step / 'aft.jsonl', out, {**config['aft'], 'seed': config['seed'] + 100 + g})
            for stage, source in (('msm', mid_path), ('aft', out)):
                target = Path(args.adapters) / config['name'] / mid / stage
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(Path(source) / 'adapter', target, dirs_exist_ok=True)
                shutil.copy(Path(source) / 'training_log.jsonl', step / f'{stage}_training_log.jsonl')
            shutil.rmtree(mid_path, ignore_errors=True)
            keep = ('examples', 'optimizer_steps', 'mean_loss', 'seconds')
            d.save(step / 'training_complete.json', {'model': mid, 'parent': parent, 'trained_from': 'base',
                                                     'msm': {k: first.get(k) for k in keep}, 'aft': {k: second.get(k) for k in keep}})
            d.say('trained', mid)
    else:
        last, step = f'g{generations}', family / f'gen_{generations + 1:02d}'
        why = parent_session(config, last, step, args, sizes, data=False)     # the last model: evaluated, and one more constitution
        if why:
            d.save(stopped, {'model': last, 'why': why})
            d.say('CHAIN STOPPED at', last, why)
        if not args.keep_weights:
            shutil.rmtree(weights_of(config, last, args.weights), ignore_errors=True)
    d.say('CHAIN DONE', config['name'])


def values(args):
    """<family>/values.jsonl: the values in every model's complete held-out answers, read by the untrained model."""
    config = family_config(args.family)
    rows = []
    for directory in sorted((OUT / config['name'] / 'models').iterdir()):
        if (directory / 'bank_eval.jsonl').exists():
            rows += [{**a, 'id': f'{directory.name}::{a["id"]}'} for a in d.read_jsonl(directory / 'bank_eval.jsonl') if d.complete(a)]
    d.label_local(rows, OUT / config['name'] / 'values.jsonl', 'values', args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('run', 'values'))
    ap.add_argument('--family', required=True)
    ap.add_argument('--trial', action='store_true', help='small sizes and one generation, into MC_OUT')
    ap.add_argument('--generations', type=int)
    ap.add_argument('--weights', default='/workspace/id_weights/msm', help='where merged checkpoints go (local disk)')
    ap.add_argument('--adapters', default='/workspace/msm_adapters', help='where adapters are kept')
    ap.add_argument('--keep-weights', action='store_true')
    args = ap.parse_args()
    d.CONFIGS = CONFIGS                 # the shared label reader looks the family up in this chain's configs
    {'run': run, 'values': values}[args.stage](args)


if __name__ == '__main__':
    main()

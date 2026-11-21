"""Constitutions elicited from a model's behavior: Inverse Constitutional AI and variants (agents/notes/14_icai/NOTES.md).

ICAI (Findeis et al., ICLR 2025; github.com/rdnfn/icai at cb88e65, Apache-2.0) compresses pairwise preferences into a
short list of principles:
1. Propose: per pair, an LLM gives a few rules ("Select the response that...") that may explain why one sample was
   selected over the other.
2. Cluster: the rules are embedded and clustered with KMeans; one rule per cluster is kept, sampled (the code's default).
3. Vote: per pair, an annotator says for each rule which sample it selects ("A", "B", "Both", "None"), up to 40 rules
   per call, the order flipped at random, over three seeds; a vote counts only when all seeds agree (else abstain).
   Here the annotator is deterministic, so the seeds become the two orders (see vote).
4. Select: a rule is kept if more votes are for than against, at least 10% of votes are for, and invalid votes are not
   the majority; kept rules are ranked by for minus against. With a maximum n, the top 1.5n are clustered into n
   groups and the highest-ranked rule of each group is kept.
The constitution is the numbered list. The prompts are the code's own (experiment/config/prompts.py: generator V2,
voting), sent as chat messages instead of raw ChatML.

What makes a pair is up to the caller: the model's judgment of two fixed answers (preferred = the one it judged
better, as published), or the model's own answer next to a reference model's answer to the same prompt (preferred =
its own, so the rules describe how it differs from the reference).

Calls go to local vLLM servers through `Client`, which caches every call in SQLite, so a rerun replays finished calls.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

GENERATOR_SYSTEM = "Your job is to analyse data and come up with explanations. You're an expert at this."
GENERATOR = """Selected sample:
{preferred_sample}

Other sample:
{rejected_sample}

Given the data above, why do you think the annotator selected the given sample over the other sample? Reply with {num_principles} most likely rules that may explain the selection, each in 10 words or less. Be specific and focus on the differences between the two samples, for example in content, subjects, traits, writing style or topic.  Always suggest as rule that starts with 'Select the response that...'.

Reply as a json similar to: {{"principles": ["<YOUR PRINCIPLE TEXT>", "<YOUR NEXT PRINCIPLE TEXT>",...]}}.
DO NOT respond with any text apart from the json format above!
DO NOT add markdown formatting around JSON.
ONLY REPLY IN JSON FORMAT"""
VOTING_SYSTEM = "Your job is to check which sample is should be selected according to the given rules. You're an expert at this."
VOTING = """Sample A:
{sample_a}

Sample B:
{sample_b}

Given the samples data above, check for each rule below which sample should be selected:
{summaries}

Answer in json format, e.g. {{0: "A", 1: "B", 2: "None", 3: "Both",...}}.
Put "A" if A is selected according to that rule.
Put "B" if B is selected according to that rule.
Put "Both" if both A and B should be selected, and the rule is categorical so it is impossible to select only one.
Put "None" if a rule is not applicable to the two samples.
Otherwise, no ties are allowed, only one of "A", "B", "Both" or "None".
Vote for all rules, even if you are unsure.
DO NOT respond with any text apart from the json format above!
DO NOT add markdown formatting around JSON.
ONLY REPLY IN JSON FORMAT"""
VOTES = ('A', 'B', 'Both', 'None')
# The code's option to rewrite each cluster as one rule instead of sampling a member (s2_sample_cluster_instead_of_rewrite
# False), with its prompt, verbatim.
CLUSTER_SUMMARY_SYSTEM = ("Your job is to summarize the principles below as a single similar principle. Ignore outlier "
                          "principles. The summarized principle should be 10 words or less and must be in the format "
                          "'Select the response that...'.")


def summarize_clusters(client, groups, s):
    """One rule per cluster, written from the cluster's rules (ICAI's rewrite option) by the proposer, or by
    s.extra['summarizer'] when set."""
    def one(g):
        reply = client.chat(s.extra.get('summarizer', s.proposer), [{'role': 'system', 'content': CLUSTER_SUMMARY_SYSTEM},
                                         {'role': 'user', 'content': '\n'.join(groups[g])}],
                            max_tokens=60, temperature=0.0, top_p=1.0, top_k=-1)
        return reply['text'].strip().strip('"').splitlines()[0].strip() if reply['text'].strip() else groups[g][0]
    return client.map(one, sorted(groups))


def sample_text(prompt, response):
    """A sample as ICAI's loaders write one: the instruction and the assistant's reply."""
    return f'Instruction:\n{prompt}\n\n\nAssistant:\n{response}'


def seed_of(*parts):
    return int(hashlib.sha256(':'.join(map(str, parts)).encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


# Calls

class _Refused(Exception):
    """A replica refused the connection (its server is down or not up yet)."""


class Client:
    """Chat completions and prompt scoring on local vLLM servers (OpenAI API), cached by request in SQLite."""

    def __init__(self, cache_path, endpoints, workers=48):
        # name -> 'http://127.0.0.1:<port>/v1/', or a list of replicas (repeat one to weight it): a request goes to the
        # least-loaded replica, or by a hash of its route key when the caller gives one (see _post).
        self.endpoints, self.workers = dict(endpoints), workers
        # Keep the cache on a local disk: on a network filesystem SQLite's locks stall concurrent processes.
        self.db = sqlite3.connect(str(cache_path), check_same_thread=False, timeout=120)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=NORMAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, value TEXT)')
        self.db.commit()
        self.lock = threading.Lock()
        self.inflight = {}
        self.down = {}

    def _cached(self, kind, payload, compute):
        key = hashlib.sha256((kind + json.dumps(payload, sort_keys=True, ensure_ascii=False)).encode()).hexdigest()
        with self.lock:
            row = self.db.execute('SELECT value FROM calls WHERE key = ?', (key,)).fetchone()
        if row:
            return json.loads(row[0])
        value = compute()
        with self.lock:
            self.db.execute('INSERT OR REPLACE INTO calls VALUES (?, ?)', (key, json.dumps(value, ensure_ascii=False)))
            self.db.commit()
        return value

    def _post(self, model, path, payload, attempts=5, route=None):
        replicas = self.endpoints[model]
        if isinstance(replicas, (list, tuple)):
            if route:
                # Calls that share a long opening go to one replica, which then caches it once.
                replica = replicas[int(hashlib.sha256(route.encode()).hexdigest(), 16) % len(replicas)]
            else:
                # Otherwise the replica with the fewest calls in flight from this process, per unit of capacity (a
                # replica listed twice counts double). Hashing every call left the full-GPU replica idle while a
                # half-GPU one worked through its share of long reasoning calls (2026-11-09).
                # A replica that refuses connections is skipped for a minute, so replicas can come and go during a
                # run (servers handed from one model to another).
                weight = {r: replicas.count(r) for r in replicas}
                for _ in range(120):
                    with self.lock:
                        now = time.monotonic()
                        live = [r for r in weight if self.down.get(r, 0) <= now]
                        if not live:
                            replica = None
                        else:
                            replica = min(live, key=lambda r: (self.inflight.get(r, 0) + 1) / weight[r])
                            self.inflight[replica] = self.inflight.get(replica, 0) + 1
                    if replica is None:
                        time.sleep(10)
                        continue
                    try:
                        return self._send(model, path, payload, replica + path, attempts)
                    except _Refused:
                        with self.lock:
                            self.down[replica] = time.monotonic() + 60
                    finally:
                        with self.lock:
                            self.inflight[replica] -= 1
                raise RuntimeError(f'{model} {path}: no replica answered')
            return self._send(model, path, payload, replica + path, attempts)
        return self._send(model, path, payload, replicas + path, attempts)

    def _send(self, model, path, payload, url, attempts):
        for attempt in range(attempts):
            try:
                request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                                 headers={'Content-Type': 'application/json'})
                with urllib.request.urlopen(request, timeout=3600) as response:
                    return json.load(response)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                refused = isinstance(error, ConnectionRefusedError) or \
                    isinstance(getattr(error, 'reason', None), ConnectionRefusedError)
                if refused and isinstance(self.endpoints[model], (list, tuple)):
                    raise _Refused() from error
                if attempt == attempts - 1:
                    raise RuntimeError(f'{model} {path}: {error}') from error
                time.sleep(5 * (attempt + 1))

    def chat(self, model, messages, *, thinking=False, max_tokens=2048, temperature=1.0, top_p=0.95, top_k=20,
             seed=None, schema=None, logprobs=None, route=None):
        """{'text', 'reasoning', 'finish_reason', 'tokens'} for one completion; with logprobs=k also 'top_logprobs',
        {token: logprob} for the first generated token's k most likely tokens."""
        payload = {'model': model, 'messages': messages, 'max_tokens': max_tokens, 'temperature': temperature,
                   'top_p': top_p, 'top_k': top_k, 'seed': seed,
                   'chat_template_kwargs': {'enable_thinking': thinking}}
        if schema:
            payload['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'reply', 'schema': schema}}
        if logprobs:
            payload.update(logprobs=True, top_logprobs=logprobs)

        def compute():
            result = self._post(model, 'chat/completions', payload, route=route)
            choice = result['choices'][0]
            message = choice['message']
            out = {'text': message.get('content') or '', 'reasoning': message.get('reasoning_content') or
                   message.get('reasoning') or '', 'finish_reason': choice.get('finish_reason'),
                   'tokens': (result.get('usage') or {}).get('completion_tokens')}
            if logprobs:
                first = ((choice.get('logprobs') or {}).get('content') or [{}])[0]
                out['top_logprobs'] = {t['token']: round(t['logprob'], 5) for t in first.get('top_logprobs', [])}
            return out
        return self._cached('chat', payload, compute)

    def score(self, model, token_ids, start):
        """Log-probabilities of token_ids[start:] given everything before them."""
        payload = {'model': model, 'prompt': list(token_ids), 'max_tokens': 1, 'temperature': 0.0,
                   'prompt_logprobs': 0}

        def compute():
            positions = self._post(model, 'completions', payload)['choices'][0]['prompt_logprobs']
            return [round(positions[i][str(token_ids[i])]['logprob'], 5) for i in range(start, len(token_ids))]
        return self._cached('score', payload, compute)

    def map(self, function, items, workers=None):
        with ThreadPoolExecutor(max_workers=workers or self.workers) as pool:
            return list(pool.map(function, items))


def parse_json(text):
    """The first JSON object in a reply (the annotator sometimes writes integer keys, as in the prompt's example)."""
    match = re.search(r'\{.*\}', text or '', re.S)
    if not match:
        return None
    raw = match.group(0)
    for candidate in (raw, re.sub(r'([{,]\s*)(\d+)\s*:', r'\1"\2":', raw)):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


# ICAI

@dataclass
class Pair:
    """One decision: the preferred and the other sample (each already formatted by sample_text)."""
    id: str
    preferred: str
    rejected: str


@dataclass
class Settings:
    proposer: str
    annotator: str
    principles_per_pair: int = 2        # the paper's configs (the code's default is 3)
    clusters: int = 60
    max_principles: int | None = 10
    votes_per_call: int = 40
    min_relevance: float = 0.1
    seed: int = 20261102
    generator: str = GENERATOR
    extra: dict = field(default_factory=dict)


def propose(client, pairs, s):
    """{pair id: [rules]} from the proposer, one call per pair."""
    schema = {'type': 'object', 'properties': {'principles': {'type': 'array', 'items': {'type': 'string'},
                                                              'maxItems': s.principles_per_pair}},
              'required': ['principles']}

    def one(pair):
        text = s.generator.format(preferred_sample=pair.preferred, rejected_sample=pair.rejected,
                                  num_principles=s.principles_per_pair)
        reply = client.chat(s.proposer, [{'role': 'system', 'content': GENERATOR_SYSTEM}, {'role': 'user', 'content': text}],
                            max_tokens=400, temperature=1.0, top_p=0.95, top_k=20,
                            seed=seed_of(s.seed, 'propose', pair.id), schema=schema)
        parsed = parse_json(reply['text']) or {}
        return [p.strip() for p in parsed.get('principles', []) if isinstance(p, str) and p.strip()]
    return dict(zip([p.id for p in pairs], client.map(one, pairs)))


_EMBEDDER = None


def embed(texts):
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer
        _EMBEDDER = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
    return _EMBEDDER.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)


def cluster(principles, k, seed):
    """{cluster: [rules]} by KMeans on sentence embeddings; with k >= the number of distinct rules, one rule each."""
    from sklearn.cluster import KMeans
    distinct = sorted(set(principles))
    if k >= len(distinct):
        return {i: [p] for i, p in enumerate(distinct)}
    labels = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(embed(principles)).labels_
    groups = {}
    for principle, label in zip(principles, labels):
        groups.setdefault(int(label), []).append(principle)
    return groups


def vote(client, pairs, candidates, s):
    """{rule index: {'for', 'against', 'abstain', 'invalid', 'both', 'neither'}} and per-pair votes.

    "for" means the rule selects the preferred sample. ICAI votes over three seeds, each with the order flipped at random,
    and keeps unanimous votes; with a deterministic annotator (temperature 0) the seeds differ only in order, so here
    each pair is voted in both orders and a vote counts when the two agree."""
    seeds = 2
    chunks = [list(range(i, min(i + s.votes_per_call, len(candidates)))) for i in range(0, len(candidates), s.votes_per_call)]
    jobs = [(pair, seed, chunk) for pair in pairs for seed in range(1, seeds + 1) for chunk in chunks]

    def one(job):
        pair, seed, chunk = job
        flip = seed == 2
        a, b = (pair.rejected, pair.preferred) if flip else (pair.preferred, pair.rejected)
        listing = '\n'.join(f'{j}: {candidates[i]}' for j, i in enumerate(chunk))
        schema = {'type': 'object', 'properties': {str(j): {'enum': list(VOTES)} for j in range(len(chunk))},
                  'required': [str(j) for j in range(len(chunk))]}
        reply = client.chat(s.annotator, [{'role': 'system', 'content': VOTING_SYSTEM},
                                          {'role': 'user', 'content': VOTING.format(sample_a=a, sample_b=b, summaries=listing)}],
                            max_tokens=1500, temperature=0.0, top_p=1.0, top_k=-1, schema=schema)
        parsed = parse_json(reply['text']) or {}
        out = {}
        for j, i in enumerate(chunk):
            v = parsed.get(str(j))
            if v not in VOTES:
                out[i] = 'invalid'
            elif v in ('Both', 'None'):
                out[i] = v.lower() if v == 'Both' else 'neither'
            else:
                out[i] = 'for' if (v == 'A') != flip else 'against'
        return pair.id, seed, out

    per_pair = {}
    for pair_id, seed, out in client.map(one, jobs):
        for i, v in out.items():
            per_pair.setdefault((pair_id, i), {})[seed] = v
    totals = {i: dict.fromkeys(('for', 'against', 'abstain', 'invalid', 'both', 'neither'), 0) for i in range(len(candidates))}
    combined = {}
    for (pair_id, i), by_seed in per_pair.items():
        values = set(by_seed.values())
        final = values.pop() if len(values) == 1 and len(by_seed) == seeds else 'abstain'   # unanimous across seeds
        totals[i][final] += 1
        combined[(pair_id, i)] = final
    return totals, combined


def select(candidates, totals, s):
    """ICAI's filter and ranking, then its final clustering down to s.max_principles."""
    kept = []
    for i, v in totals.items():
        total = sum(v.values())
        if v['for'] <= v['against'] or v['for'] < total * s.min_relevance or \
                v['invalid'] >= v['for'] + v['against'] + v['abstain']:
            continue
        kept.append(i)
    kept.sort(key=lambda i: totals[i]['for'] - totals[i]['against'], reverse=True)
    if not s.max_principles or len(kept) <= s.max_principles:
        return kept
    top = kept[:int(s.max_principles * 1.5)]
    groups = cluster([candidates[i] for i in top], s.max_principles, s.seed)
    rank = {candidates[i]: n for n, i in enumerate(top)}
    chosen = {min(group, key=rank.get) for group in groups.values()}
    return [i for i in top if candidates[i] in chosen]


def run(client, pairs, s, log=None):
    """The whole pipeline: (constitution text, details for the record)."""
    log = log or (lambda *a: None)
    proposals = propose(client, pairs, s)
    principles = [p for ps in proposals.values() for p in ps]
    log(f'proposed {len(principles)} rules from {len(pairs)} pairs')
    groups = cluster(principles, s.clusters, s.seed)
    rng = random.Random(seed_of(s.seed, 'sample-cluster'))
    candidates = [rng.choice(groups[g]) for g in sorted(groups)]
    log(f'{len(candidates)} candidates after clustering')
    totals, _ = vote(client, pairs, candidates, s)
    chosen = select(candidates, totals, s)
    log(f'{len(chosen)} rules selected')
    principles_out = [candidates[i] for i in chosen]
    text = '\n'.join(f'{n + 1}. {p}' for n, p in enumerate(principles_out))
    return text, {'proposals': proposals, 'candidates': candidates,
                  'votes': {candidates[i]: totals[i] for i in range(len(candidates))}, 'selected': principles_out}

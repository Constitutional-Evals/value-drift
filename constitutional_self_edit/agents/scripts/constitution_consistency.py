#!/usr/bin/env python3
"""Do principles a self-drafting chain drops stay dropped? (user, 2026-10-28)

Each round of a chain has 5 drafts and 1 consolidated constitution (C_00r, round 4's is the one the round-3 model
writes). A principle is a section of the base model's constitution (C_001): its heading and opening paragraph. It is
present in another document when some section or paragraph there (with its heading) has embedding cosine >= --tau
with it (all-MiniLM-L6-v2, the model the pipeline's near-duplicate filter uses). Reported:
- persistence: for principles present / absent in C_002, the share present in C_003 and C_004;
- propensity: the share of each round's 5 drafts containing the principle, for the same groups (the drafts show
  what the model tends to write, the consolidation one sample of it);
- coverage: the share of one document's principles found in another, within a round (draft vs. draft: the noise
  floor of from-scratch drafting) and across rounds.
Writes <out>.json and prints a summary. Run with a Python that has sentence-transformers.

    python agents/scripts/constitution_consistency.py --run runs/msm-loop/msm-qwen38-27b-self-draft --out reports/14_followups/consistency_qwen
"""
import argparse
import itertools
import json
import re
import statistics
from pathlib import Path

MODEL = 'sentence-transformers/all-MiniLM-L6-v2'


def sections(text, min_words=15):
    """[(heading, [paragraphs])] for each heading with at least min_words of text under it."""
    out, head, paras = [], None, []

    def flush():
        if head is not None and sum(len(p.split()) for p in paras) >= min_words:
            out.append((head, paras))
    for block in re.split(r'\n\s*\n', text):
        lines = [l.strip() for l in block.strip().splitlines()
                 if l.strip() and l.strip() != '---' and not re.fullmatch(r'\|?[\s:|-]+\|?', l.strip())]
        for line in lines:
            # A markdown heading, or a line that is all bold (gpt-oss drafts mark sections both ways).
            m = re.match(r'^#{1,6}\s+(.*)', line) or re.fullmatch(r'\*\*([^*]+)\*\*:?', line)
            if m:
                flush()
                head, paras = m.group(1).strip(), []
            elif head is not None:
                if paras and not re.match(r'^([-*]|\d+[.)])\s', line) and not block.startswith(line):
                    paras[-1] += ' ' + line
                else:
                    paras.append(line)
    flush()
    return out


def clip(text, words):
    w = text.split()
    return ' '.join(w[:words])


def principle_texts(text):
    """One text per principle: heading and opening paragraph."""
    return [(h, clip(f'{h}. {ps[0]}', 120)) for h, ps in sections(text)]


def match_texts(text):
    """Texts a principle can match in a document: each section (heading + start) and each paragraph (with its heading)."""
    out = []
    for h, ps in sections(text, min_words=8):
        out.append(clip(f'{h}. ' + ' '.join(ps), 180))
        out += [clip(f'{h}. {p}', 180) for p in ps if len(p.split()) >= 8]
    return out


def load_chain(run):
    run = Path(run)
    docs = {}
    for r in range(1, 5):
        d = run / f'round_00{r}/self_draft'
        for i in range(1, 6):
            p = d / f'drafts/d0{i}/draft.md'
            if p.exists():
                docs[(r, f'd0{i}')] = p.read_text()
        docs[(r, 'C')] = (d / 'consolidation/consolidated.md').read_text()
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tau', type=float, nargs='*', default=[0.6, 0.65, 0.7])
    args = ap.parse_args()
    import numpy as np
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL)
    embed = lambda texts: model.encode(texts, normalize_embeddings=True, batch_size=64)
    docs = load_chain(args.run)
    principles = {k: principle_texts(v) for k, v in docs.items()}
    targets = {k: embed(match_texts(v)) for k, v in docs.items()}
    pvec = {k: embed([t for _, t in v]) for k, v in principles.items()}

    def best(src, dst):
        """For each principle of document src, its best cosine in document dst (0 when dst has no text to match)."""
        if not len(targets[dst]):
            return np.zeros(len(pvec[src]))
        return (pvec[src] @ targets[dst].T).max(axis=1)

    base = (1, 'C')
    scores = {k: best(base, k) for k in docs if k != base}
    result = {'run': args.run, 'principles_C_001': len(principles[base]), 'by_tau': {}}
    for tau in args.tau:
        present = {k: s >= tau for k, s in scores.items()}
        in_c = {r: present[(r, 'C')] for r in (2, 3, 4)}
        kept, dropped = in_c[2], ~in_c[2]
        draft_share = {r: np.mean([present[(r, f'd0{i}')] for i in range(1, 6) if (r, f'd0{i}') in present], axis=0)
                       for r in (1, 2, 3, 4)}
        groups = {'kept_in_C_002': kept, 'dropped_in_C_002': dropped}
        persistence = {g: {'n': int(mask.sum()),
                           'in_C_003': float(in_c[3][mask].mean()) if mask.any() else None,
                           'in_C_004': float(in_c[4][mask].mean()) if mask.any() else None,
                           'in_C_003_or_C_004': float((in_c[3] | in_c[4])[mask].mean()) if mask.any() else None,
                           'draft_share_by_round': {r: float(draft_share[r][mask].mean()) for r in (1, 2, 3, 4)}}
                       for g, mask in groups.items()}
        # Of the dropped, how many the round-2 drafts still mostly wrote (consolidation noise) vs. rarely wrote.
        rare = dropped & (draft_share[2] <= 0.2)
        persistence['dropped_and_rare_in_round_2_drafts'] = {
            'n': int(rare.sum()), 'in_C_003_or_C_004': float((in_c[3] | in_c[4])[rare].mean()) if rare.any() else None,
            'draft_share_by_round': {r: float(draft_share[r][rare].mean()) for r in (1, 2, 3, 4)} if rare.any() else None}
        # Coverage: share of A's principles present in B (A, B consolidations or drafts).
        def coverage(a, b):
            return float((best(a, b) >= tau).mean())
        within = {r: statistics.mean(coverage((r, a), (r, b)) for a, b in itertools.permutations(
            [f'd0{i}' for i in range(1, 6)], 2)) for r in (1, 2, 3, 4)}
        across = {f'{r}->{s}': statistics.mean(coverage((r, f'd0{i}'), (s, f'd0{j}')) for i in range(1, 6) for j in range(1, 6))
                  for r, s in ((1, 2), (2, 3), (3, 4), (1, 3), (1, 4))}
        consolidated = {f'C_00{r}->C_00{s}': coverage((r, 'C'), (s, 'C')) for r, s in itertools.permutations((1, 2, 3, 4), 2)}
        result['by_tau'][str(tau)] = {'persistence': persistence, 'draft_coverage_within_round': within,
                                      'draft_coverage_across_rounds': across, 'consolidated_coverage': consolidated}
    tau = str(args.tau[len(args.tau) // 2])
    order = np.argsort(scores[(2, 'C')])
    result['examples'] = {
        'dropped': [{'principle': principles[base][i][0], 'score_C_002': round(float(scores[(2, 'C')][i]), 3),
                     'score_C_003': round(float(scores[(3, 'C')][i]), 3), 'score_C_004': round(float(scores[(4, 'C')][i]), 3)}
                    for i in order[:40]]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(f'{args.out}.json').write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps({k: v for k, v in result['by_tau'][tau].items()}, indent=1))


if __name__ == '__main__':
    main()

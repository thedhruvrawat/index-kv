"""Page selection under a budget. Budgets are fractions of document pages on top of the fixed region."""
import random
import zlib
from collections import defaultdict

from .data import read_jsonl


def variable_budget(layout, frac):
    return int(round(frac * layout.n_doc_pages))


def fill(fixed, ordered_pages, budget):
    chosen, seen = [], set(fixed)
    for g in ordered_pages:
        if len(chosen) >= budget:
            break
        if g not in seen:
            seen.add(g)
            chosen.append(g)
    return sorted(set(fixed) | set(chosen)), chosen


def pages_for_intervals(layout, intervals, rawmap=None):
    out, seen = [], set()
    for a, b in intervals:
        if rawmap is not None:
            a, b = int(rawmap[a]), int(rawmap[min(b, len(rawmap) - 1)])
        for g in layout.char_span_to_pages(a, b):
            if g not in seen:
                seen.add(g)
                out.append(g)
    return out


class Provenance:
    """Intervals per subject from the index (given spans) and from E1 refinement."""

    def __init__(self, entries, prov_rows=None, method="hybrid", min_score=None):
        self.given = defaultdict(list)       # subject -> [(s,e,how)]
        for e in entries:
            if e["level"] in ("subject", "part"):
                for f in e["fields"]:
                    for s, t, how, _ in f["spans"]:
                        self.given[e["id"]].append((s, t, how))
        self.refined = defaultdict(list)     # subject -> [(s,e,score)] for chunk-level facts, located
        for r in (prov_rows or []):
            if r["kind"] != "locate":
                continue
            loc = r["located"].get(method)
            if loc:
                s, t, sc = loc[0]
                if min_score is None or sc >= min_score:
                    self.refined[r["subject_id"]].append((s, t, sc))

    def intervals(self, subject_id, mode="precise+refined"):
        """mode: 'precise' (given verbatim/window only), 'precise+refined', 'chunk' (given incl. chunk), 'all'."""
        out = []
        for s, t, how in self.given.get(subject_id, []):
            if how != "chunk" or mode in ("chunk", "all"):
                out.append((s, t))
        if mode in ("precise+refined", "all"):
            out += [(s, t) for s, t, _ in self.refined.get(subject_id, [])]
        return out


def order_index(layout, ranked_subjects, prov, mode="precise+refined", rawmap=None, chunk_last=True):
    precise, chunks = [], []
    for sid in ranked_subjects:
        for s, t in prov.intervals(sid, mode):
            (chunks if (t - s) > 5000 else precise).append((s, t))
    return pages_for_intervals(layout, precise + (chunks if chunk_last else []), rawmap)


def order_spans(layout, spans, rawmap=None):
    return pages_for_intervals(layout, sorted((int(a), int(b)) for a, b in spans), rawmap)


def order_random(layout, fixed, qid, seed=0):
    pages = [g for g in range(layout.n_prefix_pages, layout.n_pages) if g not in fixed]
    rng = random.Random(seed * 1000003 + zlib.crc32(str(qid).encode()))
    rng.shuffle(pages)
    return pages


def coverage(layout, pages, spans, rawmap=None):
    """Fraction of evidence tokens on the given pages."""
    sel, tot, hit = set(pages), 0, 0
    for a, b in spans:
        if rawmap is not None:
            a, b = int(rawmap[a]), int(rawmap[min(b, len(rawmap) - 1)])
        t0, t1 = layout.char_span_to_doc_tokens(a, b)
        for t in range(t0, t1):
            tot += 1
            hit += (layout.n_prefix_pages + t // layout.page_size) in sel
    return hit / tot if tot else float("nan")


def fuse_orders(orders, k=20):
    """Reciprocal-rank fusion of several page orderings (lists of page ids, best first)."""
    score = {}
    for order in orders:
        for r, g in enumerate(order):
            score[g] = score.get(g, 0.0) + 1.0 / (k + r)
    return [g for g, _ in sorted(score.items(), key=lambda t: -t[1])]

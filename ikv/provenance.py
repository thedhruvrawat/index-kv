"""E1: refine index provenance to sentence windows ("post-hoc alignment").

A fact (one field value, or one item of a list-valued field) is located inside its source chunk by:
  lexical   idf-weighted token overlap between the fact text and each sentence unit of the chunk
  embed     cosine similarity between bge-small embeddings of "<title> | <field>: <value>" and each unit
  hybrid    reciprocal-rank fusion of the two
Facts whose given span is already precise ("verbatim"/"window") form the validation set: we hide the
span, re-locate, and score the located unit against the truth (char overlap, and page agreement).
"""
import math
import re
from collections import Counter, defaultdict

import numpy as np

from .sentences import sentence_units, tokens

PLACEHOLDER = re.compile(r"^\[?not (present|stated|mentioned|specified|given|applicable)|^\[?none\b|^n/a$|^unknown$", re.I)
LIST_SEP = "; "


def split_items(value):
    """A list-valued field is rendered 'A; B; C'. Split it; keep scalars whole."""
    if LIST_SEP in value and len(value) > 40:
        items = [x.strip() for x in value.split(LIST_SEP) if x.strip()]
        if len(items) >= 2:
            return items
    return [value.strip()]


class DocUnits:
    """Sentence units of a document plus per-chunk index and idf statistics."""

    def __init__(self, text, bounds, embedder=None):
        self.text = text
        self.units = sentence_units(text)
        self.starts = np.asarray([s for s, _ in self.units])
        self.ends = np.asarray([e for _, e in self.units])
        self.toks = [set(tokens(text[s:e])) for s, e in self.units]
        df = Counter(t for ts in self.toks for t in ts)
        n = max(1, len(self.units))
        self.idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}
        self.bounds = [(b["start"], b["end"]) for b in bounds]
        self.chunk_units = []
        for a, b in self.bounds:
            idx = np.where((self.ends > a) & (self.starts < b))[0]
            self.chunk_units.append(idx)
        self.embedder = embedder
        self._emb = None

    def unit_embeddings(self):
        if self._emb is None:
            texts = [self.text[s:e] for s, e in self.units]
            self._emb = self.embedder.encode(texts, batch_size=128, normalize_embeddings=True,
                                             show_progress_bar=False).astype(np.float32)
        return self._emb

    def chunk_for_span(self, s, e):
        best, best_ov = None, -1
        for n, (a, b) in enumerate(self.bounds):
            ov = min(e, b) - max(s, a)
            if ov > best_ov:
                best, best_ov = n, ov
        return best

    def lexical_scores(self, query, unit_idx):
        q = set(tokens(query))
        if not q:
            return None
        denom = sum(self.idf.get(t, 1.0) for t in q)
        out = np.zeros(len(unit_idx), dtype=np.float32)
        for k, u in enumerate(unit_idx):
            hit = q & self.toks[u]
            if hit:
                out[k] = sum(self.idf.get(t, 1.0) for t in hit) / denom
        return out


def rrf(ranks_a, ranks_b, k=20):
    return 1.0 / (k + ranks_a) + 1.0 / (k + ranks_b)


def locate(du, query, chunk_no, q_emb=None, topk=3):
    """Return dict method -> list of (unit_index, score) best-first."""
    idx = du.chunk_units[chunk_no]
    if len(idx) == 0:
        return {}
    res = {}
    lex = du.lexical_scores(query, idx)
    if lex is not None:
        order = np.argsort(-lex)[:topk]
        res["lexical"] = [(int(idx[o]), float(lex[o])) for o in order]
    if q_emb is not None and du.embedder is not None:
        E = du.unit_embeddings()[idx]
        sim = E @ q_emb
        order = np.argsort(-sim)[:topk]
        res["embed"] = [(int(idx[o]), float(sim[o])) for o in order]
        if lex is not None:
            ra = np.empty(len(idx)); ra[np.argsort(-lex)] = np.arange(len(idx))
            rb = np.empty(len(idx)); rb[np.argsort(-sim)] = np.arange(len(idx))
            fused = rrf(ra, rb)
            order = np.argsort(-fused)[:topk]
            res["hybrid"] = [(int(idx[o]), float(fused[o])) for o in order]
    return res


def facts_of(entries):
    """Yield (entry, field, item_idx, item_text, given_span or None, chunk_no_hint)."""
    for e in entries:
        if e["level"] not in ("subject", "part"):
            continue
        for f in e["fields"]:
            if PLACEHOLDER.search(f["value"] or ""):
                continue
            items = split_items(f["value"])
            spans = f["spans"]
            precise = [s for s in spans if s[2] != "chunk"]
            chunkish = [s for s in spans if s[2] == "chunk"]
            for i, it in enumerate(items):
                if len(tokens(it)) < 3:
                    continue
                yield e, f, i, it, precise, chunkish


def run_document(doc_id, text, bounds, entries, embedder=None, layout=None, topk=3):
    """Locate every fact; validate on the precise ones. Returns (rows, summary)."""
    du = DocUnits(text, bounds, embedder)
    rows = []
    facts = list(facts_of(entries))
    queries = [it for e, f, i, it, _, _ in facts]
    q_embs = None
    if embedder is not None:
        q_embs = embedder.encode(queries, batch_size=128, normalize_embeddings=True,
                                 show_progress_bar=False).astype(np.float32)
    val = defaultdict(lambda: Counter())
    for n, (e, f, i, it, precise, chunkish) in enumerate(facts):
        # validation: a fact with a precise span (use the first precise span as truth), hide it, relocate in its chunk
        truth = None
        if precise:
            s, t, how, ch = precise[0]
            truth = (s, t)
            chunk_no = (ch - 1) if ch else du.chunk_for_span(s, t)
            kind = "validate"
        elif chunkish:
            s, t, how, ch = chunkish[0]
            chunk_no = (ch - 1) if ch else du.chunk_for_span(s, t)
            kind = "locate"
        else:
            continue
        if chunk_no is None or chunk_no >= len(du.bounds):
            continue
        res = locate(du, queries[n], chunk_no, None if q_embs is None else q_embs[n], topk=topk)
        row = dict(doc_id=doc_id, subject_id=e["id"], field=f["name"], item=i, kind=kind, chunk=chunk_no + 1,
                   truth=truth, located={m: [[int(du.starts[u]), int(du.ends[u]), round(sc, 4)] for u, sc in v]
                                         for m, v in res.items()})
        if truth and res:
            for m, v in res.items():
                u, sc = v[0]
                a, b = int(du.starts[u]), int(du.ends[u])
                ov = min(b, truth[1]) - max(a, truth[0])
                val[m]["n"] += 1
                val[m]["overlap"] += int(ov > 0)
                val[m]["within_300"] += int(abs((a + b) / 2 - (truth[0] + truth[1]) / 2) <= 300)
                if layout is not None:
                    pt = set(layout.char_span_to_pages(*truth))
                    pl = set(layout.char_span_to_pages(a, b))
                    val[m]["page_hit"] += int(bool(pt & pl))
                # any of top-k overlaps?
                anyov = any(min(int(du.ends[uu]), truth[1]) - max(int(du.starts[uu]), truth[0]) > 0 for uu, _ in v)
                val[m]["overlap_topk"] += int(anyov)
        rows.append(row)
    summary = {"doc_id": doc_id, "n_units": len(du.units), "n_facts": len(rows),
               "n_validate": sum(1 for r in rows if r["kind"] == "validate"),
               "n_locate": sum(1 for r in rows if r["kind"] == "locate"),
               "validation": {m: {k: (v / c["n"] if k != "n" else v) for k, v in c.items()} for m, c in val.items()}}
    return rows, summary

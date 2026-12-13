"""Question-time routers over the text index, and index-free page retrievers.

Index routers return subject ids in rank order:
  lexical    BM25 over entry text, hierarchical beam descent (root -> categories -> groups -> subjects)
  embedding  bge cosine over entry text, same descent
  flat_*     same scorers over all subjects without the hierarchy
Page retrievers (baselines that need no LLM-built index) return document pages in rank order:
  bm25_pages / embed_pages  score each 64-token page's text (or sentence units) against the question
"""
import time

import torch
from collections import defaultdict

import numpy as np

from .sentences import tokens

INTERNAL = ("category", "group")


class Index:
    def __init__(self, entries):
        self.entries = entries
        self.by_id = {e["id"]: e for e in entries}
        self.internal = [e for e in entries if e["level"] in INTERNAL]
        self.subjects = [e for e in entries if e["level"] in ("subject", "part")]
        self.children = defaultdict(list)      # subjects under each node
        self.child_nodes = defaultdict(list)   # internal nodes under each node
        for s in self.subjects:
            self.children[s["parent"]].append(s)
        for n in self.internal:
            self.child_nodes[n["parent"] if n["parent"] in self.by_id else "root"].append(n)

    @staticmethod
    def text(e):
        return (e.get("title", "") + "\n" + (e.get("text") or ""))[:4000]


class _BM25:
    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.n = len(docs_tokens)
        self.lens = np.asarray([len(d) for d in docs_tokens], dtype=np.float32)
        self.avg = float(self.lens.mean()) if self.n else 1.0
        self.tf = [defaultdict(int) for _ in docs_tokens]
        df = defaultdict(int)
        for i, d in enumerate(docs_tokens):
            for t in d:
                self.tf[i][t] += 1
            for t in set(d):
                df[t] += 1
        self.idf = {t: np.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, q_tokens):
        out = np.zeros(self.n, dtype=np.float32)
        for t in q_tokens:
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in range(self.n):
                f = self.tf[i].get(t)
                if f:
                    out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
        return out


class Router:
    name = "base"

    def prepare(self, index):
        self.index = index

    def score(self, question, entries):
        raise NotImplementedError

    @staticmethod
    def _order(entries, scores):
        return [e for e, _ in sorted(zip(entries, scores), key=lambda t: -t[1])]

    def rank(self, question, beam=3, hierarchical=True):
        t0 = time.perf_counter()
        index = self.index
        if hierarchical and index.internal:
            frontier, first, seen = index.child_nodes["root"], [], set()
            while frontier:
                top = self._order(frontier, self.score(question, frontier))[:beam]
                for n in top:
                    for s in index.children[n["id"]]:
                        if s["id"] not in seen:
                            seen.add(s["id"])
                            first.append(s)
                frontier = [c for n in top for c in index.child_nodes[n["id"]]]
            rest = [s for s in index.subjects if s["id"] not in seen]
            ordered = []
            if first:
                ordered += [s["id"] for s in self._order(first, self.score(question, first))]
            if rest:
                ordered += [s["id"] for s in self._order(rest, self.score(question, rest))]
        else:
            ordered = [s["id"] for s in self._order(index.subjects, self.score(question, index.subjects))]
        return ordered, time.perf_counter() - t0


class LexicalRouter(Router):
    name = "lexical"

    def prepare(self, index):
        super().prepare(index)
        self._tok = {e["id"]: (tokens(Index.text(e)) or ["_"]) for e in index.entries}
        self._bm25 = {}

    def score(self, question, entries):
        key = tuple(e["id"] for e in entries)
        if key not in self._bm25:
            self._bm25[key] = _BM25([self._tok[e["id"]] for e in entries])
        return list(self._bm25[key].scores(tokens(question)))


class EmbeddingRouter(Router):
    name = "embedding"

    def __init__(self, model_name="BAAI/bge-small-en-v1.5", encoder=None, query_prompt=None):
        self.model_name, self.encoder, self.query_prompt = model_name, encoder, query_prompt

    def _enc(self, texts, prompt=None):
        if self.encoder is None:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(self.model_name, device="cpu")
        kw = {"prompt": prompt} if prompt else {}
        return np.asarray(self.encoder.encode(texts, batch_size=64, normalize_embeddings=True,
                                              show_progress_bar=False, **kw), dtype=np.float32)

    def prepare(self, index):
        super().prepare(index)
        ids = [e["id"] for e in index.entries]
        E = self._enc([Index.text(e) for e in index.entries])
        self._emb = dict(zip(ids, E))
        self._q = {}

    def score(self, question, entries):
        if question not in self._q:
            self._q[question] = self._enc([question], self.query_prompt)[0]
        q = self._q[question]
        return [float(self._emb[e["id"]] @ q) for e in entries]


class PageRetriever:
    """Index-free baseline: rank document pages directly by BM25 or embedding similarity of their text."""

    def __init__(self, kind="bm25", model_name="BAAI/bge-small-en-v1.5", encoder=None, unit="page", query_prompt=None):
        self.kind, self.model_name, self.encoder, self.unit = kind, model_name, encoder, unit
        self.query_prompt = query_prompt

    def prepare(self, layout, text, units=None):
        self.layout = layout
        pp = layout.n_prefix_pages
        self.pages = [g for g in range(pp, layout.n_pages) if layout.page_char_range(g) is not None]
        if self.unit == "page":
            self.spans = [layout.page_char_range(g) for g in self.pages]
            self.owner = list(self.pages)
        else:   # sentence units, each mapped to its pages
            self.spans = units
            self.owner = [layout.char_span_to_pages(s, e) for s, e in units]
        texts = [text[s:e] for s, e in self.spans]
        if self.kind == "bm25":
            self._bm25 = _BM25([tokens(t) or ["_"] for t in texts])
        else:
            if self.encoder is None:
                from sentence_transformers import SentenceTransformer
                self.encoder = SentenceTransformer(self.model_name, device="cpu")
            self._E = np.asarray(self.encoder.encode(texts, batch_size=64, normalize_embeddings=True,
                                                     show_progress_bar=False), dtype=np.float32)

    def rank_pages(self, question):
        t0 = time.perf_counter()
        if self.kind == "bm25":
            sc = self._bm25.scores(tokens(question))
        else:
            kw = {"prompt": self.query_prompt} if self.query_prompt else {}
            q = np.asarray(self.encoder.encode([question], normalize_embeddings=True, show_progress_bar=False, **kw),
                           dtype=np.float32)[0]
            sc = self._E @ q
        order = np.argsort(-sc, kind="stable")
        out, seen = [], set()
        for o in order:
            own = self.owner[o]
            for g in (own if isinstance(own, list) else [own]):
                if g not in seen:
                    seen.add(g)
                    out.append(int(g))
        return out, time.perf_counter() - t0


def make_router(name, embed_model="BAAI/bge-small-en-v1.5", encoder=None, model=None, tokenizer=None):
    if name == "lexical":
        return LexicalRouter()
    if name == "embedding":
        return EmbeddingRouter(embed_model, encoder)
    if name == "llm":
        return LLMRouter(model, tokenizer)
    raise ValueError(name)


class LLMRouter(Router):
    """Relevance scored by the reading model: logit(yes) - logit(no) for "does this section help?".

    The prompt puts the section BEFORE the question, so the KV of [instructions + section] is independent of the
    question; for internal nodes (categories, groups) it is prefilled once and reused by every question. Subject
    pages are ranked by BM25 by default (scoring thousands of pages per question with the model is unaffordable).
    """
    name = "llm"

    def __init__(self, model, tokenizer, cache_levels=INTERNAL, subjects="lexical"):
        self.model, self.tok = model, tokenizer
        self.cache_levels = set(cache_levels or ())
        self.subjects = subjects
        self._lex = LexicalRouter()
        self._kv = {}
        self.stats = defaultdict(int)
        yes = [tokenizer.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]
        no = [tokenizer.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]
        self.yes, self.no = sorted(set(yes)), sorted(set(no))

    def prepare(self, index):
        super().prepare(index)
        self._lex.prepare(index)
        self._kv.clear()

    def _parts(self, entry):
        msgs = [{"role": "system", "content": "Decide whether a section of a document helps answer a question."},
                {"role": "user", "content": "Section:\n" + Index.text(entry)[:1500] + "\n\nQuestion: \x00"}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        pre, post = text.split("\x00")
        return self.tok.encode(pre, add_special_tokens=False), post

    @torch.inference_mode()
    def _score_one(self, question, entry):
        import torch as _t
        from .kvstore import prefill, truncate_cache
        pre_ids, post = self._parts(entry)
        suffix = self.tok.encode(question + "\nAnswer yes or no." + post, add_special_tokens=False)
        cacheable = entry["level"] in self.cache_levels
        ck = entry["id"]
        dev = next(self.model.parameters()).device
        if cacheable and ck in self._kv:
            cache = self._kv[ck]
            truncate_cache(cache, len(pre_ids))
            self.stats["prefix_tokens_reused"] += len(pre_ids)
        else:
            cache = prefill(self.model, pre_ids, chunk=1024)
            self.stats["prefix_tokens_computed"] += len(pre_ids)
            if cacheable:
                self._kv[ck] = cache
        x = _t.tensor([suffix], device=dev)
        pos = _t.arange(len(pre_ids), len(pre_ids) + len(suffix), device=dev)[None]
        logits = self.model(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True,
                            logits_to_keep=1).logits[0, -1].float()
        self.stats["suffix_tokens_computed"] += len(suffix)
        return float(logits[self.yes].max() - logits[self.no].max())

    def score(self, question, entries):
        if entries and entries[0]["level"] in ("subject", "part") and self.subjects != "llm":
            return self._lex.score(question, entries)
        return [self._score_one(question, e) for e in entries]

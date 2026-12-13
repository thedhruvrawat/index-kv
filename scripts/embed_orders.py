"""Page orders from encoders too large to share the GPU with the reader; e3 reads them with --given NAME=PATH:FIELD.
Dense retrieval over the document's 64-token pages with a large embedding model (field embed_order; same page texts
and queries as e3's embed_pages arms), then a cross-encoder reranker over the top --rerank-top pages (rerank_order:
the reranked pages first, then the rest of the dense order).

    .venv/bin/python scripts/embed_orders.py --data data/lca --subset inproject --stores R/lca7b/kv --max-doc-tokens 90000 \
        --embed-model Qwen/Qwen3-Embedding-8B --query-prompt "Instruct: ...\nQuery: " --reranker Qwen/Qwen3-Reranker-8B \
        --instruction "..." --out R/lca7b/orders_q8b.jsonl
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ikv.data import Dataset, append_jsonl, read_jsonl  # noqa: E402
from ikv.kvstore import Store  # noqa: E402
from ikv.routers import PageRetriever  # noqa: E402

PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct '
          'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Reranker:
    """Qwen3-Reranker: p(yes) after '<Instruct>: ...\\n<Query>: ...\\n<Document>: ...' in the model card's chat format."""

    def __init__(self, name, device, max_len=2048, batch=16):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32).to(device).eval()
        self.yes, self.no = self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")
        self.pre = self.tok.encode(PREFIX, add_special_tokens=False)
        self.suf = self.tok.encode(SUFFIX, add_special_tokens=False)
        self.max_len, self.batch, self.device = max_len, batch, device

    @torch.inference_mode()
    def scores(self, instruction, query, docs):
        out = []
        for i in range(0, len(docs), self.batch):
            ids = []
            head = self.tok.encode(f"<Instruct>: {instruction}\n<Query>: ", add_special_tokens=False)
            qi = self.tok.encode(query, add_special_tokens=False)
            for d in docs[i:i + self.batch]:
                di = self.tok.encode(f"\n<Document>: {d}", add_special_tokens=False)
                room = max(16, self.max_len - len(self.pre) - len(self.suf) - len(head) - len(di))
                ids.append(self.pre + head + qi[-room:] + di + self.suf)   # a long query keeps its end (nearest the cursor)
            n = max(map(len, ids))
            pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
            x = torch.tensor([[pad] * (n - len(t)) + t for t in ids], device=self.device)
            m = torch.tensor([[0] * (n - len(t)) + [1] * len(t) for t in ids], device=self.device)
            logits = self.model(input_ids=x, attention_mask=m, logits_to_keep=1).logits[:, -1, :]
            lp = torch.log_softmax(torch.stack([logits[:, self.no], logits[:, self.yes]], 1).float(), 1)
            out += lp[:, 1].exp().tolist()
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--stores", required=True)
    ap.add_argument("--subset", default="")
    ap.add_argument("--docs", default="")
    ap.add_argument("--max-doc-tokens", type=int, default=0)
    ap.add_argument("--limit-q", type=int, default=0)
    ap.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-8B")
    ap.add_argument("--query-prompt", default="", help="instruction prepended to queries (default: the encoder's 'query' prompt)")
    ap.add_argument("--reranker", default="", help="e.g. Qwen/Qwen3-Reranker-8B (empty: dense orders only)")
    ap.add_argument("--instruction", default="Given a query, retrieve relevant passages that answer the query")
    ap.add_argument("--rerank-top", type=int, default=100)
    ap.add_argument("--rerank-max-len", type=int, default=2048)
    ap.add_argument("--rerank-batch", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds = Dataset(a.data)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["qid"] for r in read_jsonl(out)} if out.exists() else set()
    work = []
    for d in [d for d in a.docs.split(",") if d] or ds.doc_ids():
        sdir = Path(a.stores) / d
        if not (sdir / "meta.json").exists():
            continue
        qs = [q for q in ds.questions(d, a.subset or None) if q["qid"] not in done]
        qs = qs[: a.limit_q] if a.limit_q else qs
        lay = Store(sdir).layout
        if qs and not (a.max_doc_tokens and lay.L > a.max_doc_tokens):
            work.append((d, lay, qs))
    print(f"{sum(len(w[2]) for w in work)} questions over {len(work)} documents", flush=True)
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(a.embed_model, device=a.device,
                              model_kwargs={"torch_dtype": torch.bfloat16} if a.device.startswith("cuda") else {})
    qp = a.query_prompt or (getattr(enc, "prompts", None) or {}).get("query")
    rows, r = [], None
    for d, lay, qs in work:                                   # pass 1: dense retrieval with the large encoder
        t0 = time.perf_counter()
        r = PageRetriever("embed", a.embed_model, enc, query_prompt=qp)
        r.prepare(lay, ds.doc_text(d))
        prep = time.perf_counter() - t0
        for q in qs:
            order, dt = r.rank_pages(q.get("query") or q["question"])
            rows.append(dict(qid=q["qid"], doc_id=d, embed_order=order, embed_s=round(dt, 4), embed_prep_s=round(prep, 2)))
        print(f"[{d}] {len(qs)} q, {len(r.pages)} pages embedded in {prep:.1f}s", flush=True)
    del enc, r                                                # the retriever holds the encoder too: free both
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    rr = Reranker(a.reranker, a.device, a.rerank_max_len, a.rerank_batch) if a.reranker else None
    lays, texts = {d: lay for d, lay, _ in work}, {}
    byq = {q["qid"]: q for _, _, qs in work for q in qs}
    for row in rows:                                          # pass 2: rerank the top pages, then write
        if rr is not None:
            d = row["doc_id"]
            text = texts.setdefault(d, ds.doc_text(d))
            q = byq[row["qid"]]
            query = q.get("query") or q["question"]
            top = row["embed_order"][: a.rerank_top]
            t0 = time.perf_counter()
            sc = rr.scores(a.instruction, query, [text[slice(*lays[d].page_char_range(g))] for g in top])
            ranked = [g for _, g in sorted(zip(sc, top), key=lambda x: -x[0])]
            row.update(rerank_order=ranked + row["embed_order"][len(top):], rerank_s=round(time.perf_counter() - t0, 3))
        append_jsonl(out, row)
    print(len(rows), "orders ->", out, flush=True)


if __name__ == "__main__":
    main()

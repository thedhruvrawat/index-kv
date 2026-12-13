"""E3: KV sufficiency of page selections, measured against the full cache (model-side).

For each question: run the full cache once (greedy answer, first-token logits, per-page attention mass of
the question's last token). Then for each arm x budget: greedy answer, first-token KL vs full, exact
agreement with the full-cache answer, teacher-forced log-prob of the full-cache answer and of the gold
answers, token-F1 vs gold, evidence coverage. Arms: index_lexical, index_embedding (prov modes),
bm25_pages, embed_pages, random, attn_oracle (top pages by the full cache's own attention), and
positions ablations (compact / mismatch) for the index arm.

IKV_YARN=4 python experiments/e3_fidelity.py --data data/lca --stores runs/lca7b/kv --run runs/lca7b/inproject \
    --model Qwen/Qwen2.5-Coder-7B-Instruct --dtype bfloat16 --device cuda --subset inproject --line-metric \
    --prov-modes precise --positions true --max-new 48 --no-probe --no-tf --budgets 0.1 --arms bm25_pages,random
"""
import argparse
import bisect
import difflib
import re
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ikv import influence, keysum, probe, quest, snapkv  # noqa: E402
from ikv.data import Dataset, append_jsonl, read_jsonl  # noqa: E402
from ikv.decode import greedy, kl_from_logits, teacher_forced_logprob  # noqa: E402
from ikv.kvstore import Store, check_rope, gather_cache, load_model, rerotate_keys, truncate_cache  # noqa: E402
from ikv.pages import fixed_pages, question_ids, stop_ids  # noqa: E402
from ikv.routers import EmbeddingRouter, Index, LexicalRouter, PageRetriever  # noqa: E402
from ikv.score import best_f1, code_similarity  # noqa: E402
from ikv.coderefs import RefRouter  # noqa: E402
from ikv.select import Provenance, coverage, fill, fuse_orders, order_index, order_random, order_spans, variable_budget  # noqa: E402


def row_key(r):
    return "|".join(str(r[k]) for k in ("qid", "arm", "budget", "positions"))


def mc_letter(ans):
    """The option letter (A-D) a multiple-choice answer picks, or None."""
    m = (re.match(r"\s*[\(\[\*]*([A-D])\b", ans) or re.search(r"answer(?: is)?\s*:?\s*[\(\[\*]*([A-D])\b", ans, re.I)
         or re.search(r"\b([A-D])\)", ans))
    return m.group(1) if m else None


MSG_RE = re.compile(r"(?m)^\[(SYSTEM|USER|ASSISTANT|TOOL)\]\n")


def obsmask_order(lay, text, fixed):
    """Pages of an agent transcript in observation-masking order: [SYSTEM] and the first [USER] (the issue), then
    [ASSISTANT] turns from the newest, then [TOOL] outputs from the newest."""
    starts = [(m.start(), m.group(1)) for m in MSG_RE.finditer(text)]
    pos = [st for st, _ in starts]
    first_user = next((i for i, (_, r) in enumerate(starts) if r == "USER"), -1)

    def key(g):
        c0, _ = lay.page_char_range(g)
        i = max(0, bisect.bisect_right(pos, c0) - 1)
        role = starts[i][1] if starts else "SYSTEM"
        if role == "SYSTEM" or i == first_user:
            return (0, i, g)
        return (1 if role == "ASSISTANT" else 2, -i, g)

    pages = [g for g in range(lay.n_prefix_pages, lay.n_pages) if g not in fixed and lay.page_char_range(g) is not None]
    return sorted(pages, key=key)


def first_code_line(ans):
    """The first line of code in an answer, without markdown fences."""
    for line in ans.splitlines():
        if line.strip() and not line.strip().startswith("```"):
            return line
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--stores", required=True, help="dir with <doc_id>/pages.npy stores")
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--subset", default="")
    ap.add_argument("--docs", default="")
    ap.add_argument("--limit-q", type=int, default=0)
    ap.add_argument("--arms", default="index_lexical,index_embedding,bm25_pages,embed_pages,random,attn_oracle")
    ap.add_argument("--prov-modes", default="precise+refined")
    ap.add_argument("--prov-method", default="lexical")
    ap.add_argument("--budgets", default="0.02,0.05,0.1,0.2")
    ap.add_argument("--positions", default="true", help="comma list of true,compact,mismatch (index_lexical arm only)")
    ap.add_argument("--tail", type=int, default=512)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--raw-stores", action="store_true", help="stores were built on raw text (docs/<doc_id>.raw): map clean offsets via rawmap")
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--embed-model2", default="Qwen/Qwen3-Embedding-0.6B", help="stronger encoder for the embed2_pages / index_embedding2 arms")
    ap.add_argument("--embed2-query-prompt", default="", help="instruction prepended to queries for the second encoder (default: its own 'query' prompt)")
    ap.add_argument("--beam", type=int, default=3)
    ap.add_argument("--max-doc-tokens", type=int, default=0, help="skip documents whose padded context exceeds this (GPU memory)")
    ap.add_argument("--draft-scores", default="", help="draft_scores.jsonl from a smaller model (arms draft_attn, draft_attnq, draft_infl)")
    ap.add_argument("--draft-prefix", default="draft", help="arm name prefix for the draft arms (e.g. draft1b)")
    ap.add_argument("--given", action="append", default=[],
                    help="NAME=PATH[:FIELD]: page orders computed by another process (jsonl with qid and FIELD, default 'order'); arm NAME")
    ap.add_argument("--snap-window", type=int, default=64, help="SnapKV observation window (last prompt tokens)")
    ap.add_argument("--no-probe", action="store_true", help="answer from the full cache without the attention probe (much faster on long contexts; no attention-mass stats)")
    ap.add_argument("--no-tf", action="store_true", help="skip the teacher-forced log-prob diagnostics (lp_full_answer, lp_gold_max)")
    ap.add_argument("--code-metric", action="store_true", help="also record RepoQA-style code similarity to the gold function (pass >= 0.8)")
    ap.add_argument("--mc-metric", action="store_true", help="multiple-choice questions: record mc = 1 if the answer picks the gold option letter")
    ap.add_argument("--line-metric", action="store_true", help="next-line completion: record em (exact match of the first code line, stripped) and es (edit similarity)")
    a = ap.parse_args()

    def answer_metrics(ans, q):
        out = {}
        if a.code_metric and q["answers"]:
            out["code_sim"] = round(max(code_similarity(ans, g) for g in q["answers"]), 4)
        if a.mc_metric and q["answers"]:
            out["mc"] = float(mc_letter(ans) == q["answers"][0].strip())
        if a.line_metric and q["answers"]:
            pred, gold = first_code_line(ans).strip(), q["answers"][0].strip()
            out["em"] = float(pred == gold)
            out["es"] = round(difflib.SequenceMatcher(None, pred, gold).ratio(), 4)
        return out

    model, tok = load_model(a.model, a.dtype, a.threads, a.device)
    probe.register()
    quest.register()
    snapkv.register()
    keysum.register()
    influence.register()
    ds, run = Dataset(a.data), Path(a.run)
    out = run / "fidelity.jsonl"
    done = {row_key(r) for r in read_jsonl(out)}
    evid = ds.evidence()
    arms = a.arms.split(",")
    budgets = [float(b) for b in a.budgets.split(",")]
    pos_modes = a.positions.split(",")
    stop = stop_ids(tok)
    draft = {r["qid"]: r for r in read_jsonl(a.draft_scores)} if a.draft_scores else {}
    given = {}
    for g in a.given:
        name, spec = g.split("=", 1)
        path, _, field = spec.partition(":")
        given[name] = {r["qid"]: r[field or "order"] for r in read_jsonl(path)}
    encoder = None
    if any(x.startswith("index_embedding") or x == "embed_pages" for x in arms):
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(a.embed_model, device=a.device if a.device.startswith("cuda") else "cpu")
    encoder2, qp2 = None, None
    if any("embed2" in x or "embedding2" in x for x in arms):
        from sentence_transformers import SentenceTransformer
        encoder2 = SentenceTransformer(a.embed_model2, device=a.device if a.device.startswith("cuda") else "cpu",
                                       model_kwargs={"torch_dtype": torch.bfloat16} if a.device.startswith("cuda") else {})
        qp2 = a.embed2_query_prompt or (getattr(encoder2, "prompts", None) or {}).get("query")
    cfg = dict(model=a.model, dtype=a.dtype, tail=a.tail, max_new=a.max_new)
    run_id = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]
    docs = [d for d in a.docs.split(",") if d] or ds.doc_ids()
    for doc_id in docs:
        sdir = Path(a.stores) / doc_id
        if not (sdir / "meta.json").exists():
            continue
        qs = ds.questions(doc_id, a.subset or None)
        qs = qs[: a.limit_q] if a.limit_q else qs
        if not qs:
            continue
        st = Store(sdir)
        check_rope(model, st.meta)
        lay = st.layout
        if a.max_doc_tokens and lay.L > a.max_doc_tokens:
            print(f"[{doc_id}] L={lay.L} > --max-doc-tokens {a.max_doc_tokens}: skipped")
            continue
        rawmap = ds.rawmap(doc_id) if a.raw_stores else None
        text_for_pages = (ds.root / "docs" / f"{doc_id}.raw").read_text(encoding="utf-8") \
            if a.raw_stores else ds.doc_text(doc_id)
        fixed = fixed_pages(lay, a.tail)
        has_index = ds.has_index(doc_id)
        index = Index(ds.index(doc_id)) if has_index else None
        prov = Provenance(index.entries, read_jsonl(run / "prov" / f"{doc_id}.jsonl"), method=a.prov_method) if has_index else None
        routers, retrievers = {}, {}
        need = set(arms) | ({"index_lexical", "bm25_pages"} if "hybrid" in arms else set())
        need |= {x[: -len("_flat")] for x in arms if x.endswith("_flat")}     # flat search reuses the base router
        for s in sorted(need):
            if s == "index_lexical" and has_index:
                routers[s] = LexicalRouter(); routers[s].prepare(index)
            elif s == "index_embedding" and has_index:
                routers[s] = EmbeddingRouter(a.embed_model, encoder); routers[s].prepare(index)
            elif s in ("refs", "refs_oracle") and has_index:   # code completion: definitions the prefix imports and uses
                routers[s] = RefRouter(); routers[s].prepare(index)
            elif s == "bm25_pages":
                retrievers[s] = PageRetriever("bm25"); retrievers[s].prepare(lay, text_for_pages)
            elif s == "embed_pages":
                retrievers[s] = PageRetriever("embed", a.embed_model, encoder); retrievers[s].prepare(lay, text_for_pages)
            elif s == "index_embedding2" and has_index:
                routers[s] = EmbeddingRouter(a.embed_model2, encoder2, query_prompt=qp2); routers[s].prepare(index)
            elif s == "embed2_pages":
                retrievers[s] = PageRetriever("embed", a.embed_model2, encoder2, query_prompt=qp2); retrievers[s].prepare(lay, text_for_pages)
        print(f"[{doc_id}] {len(qs)} q, L={lay.L}, {lay.n_doc_pages} doc pages, {len(fixed)} fixed; loading full cache", flush=True)
        t0 = time.time()
        full, _ = st.cache_for_pages(range(lay.n_pages), model.dtype, a.device)
        print(f"  full cache in {time.time() - t0:.0f}s", flush=True)
        ks = keysum.summaries(full, lay.page_size, lay.n_pages) if any(x.startswith("keysum") for x in arms) else None
        bpt = 2 * st.meta["n_layers"] * st.meta["kv_heads"] * st.meta["head_dim"] * (4 if model.dtype == torch.float32 else 2)
        for q in qs:
            q_ids = question_ids(tok, lay, q["question"])
            spans = evid.get(q["qid"], {}).get("spans")
            # ---- full cache: answer, first logits, attention mass
            probe.STATE.reset(lay.n_pages, lay.page_size)
            if not a.no_probe:
                model.set_attn_implementation("probe")
            else:
                probe.STATE.active = False
            try:
                gen_full, timing, lps, first_full = greedy(model, full, q_ids, lay.L, a.max_new, stop, want_first_logits=True)
            except torch.OutOfMemoryError:
                print(f"  {q['qid']}: full-cache pass out of memory, question skipped", flush=True)
                probe.STATE.active = False
                model.set_attn_implementation("sdpa")
                truncate_cache(full, lay.L)
                torch.cuda.empty_cache()
                continue
            finally:
                probe.STATE.active = False
                model.set_attn_implementation("sdpa")
            if a.no_probe:
                mass = torch.zeros(lay.n_pages); mass_gen = torch.zeros(lay.n_pages)
            else:
                mass = probe.page_scores(probe.STATE.mass, skip_layers=0)          # [n_pages] question's last token
                mass_gen = probe.page_scores(probe.STATE.mass_gen, skip_layers=0)  # [n_pages] summed over generation
                mass_gen = mass_gen / max(float(mass_gen.sum()), 1e-9)
            truncate_cache(full, lay.L)
            full_answer = tok.decode(gen_full, skip_special_tokens=True).strip()
            lp_gold = [] if a.no_tf else [teacher_forced_logprob(model, full, q_ids, tok.encode(g, add_special_tokens=False), lay.L)[0]
                                          for g in q["answers"]]
            truncate_cache(full, lay.L)
            infl = None
            if "influence_oracle" in arms and gen_full:
                try:
                    infl, _ = influence.page_influence(model, full, q_ids, gen_full[:12], lay.L, lay.n_pages, lay.page_size)
                except torch.OutOfMemoryError:
                    print(f"  {q['qid']}: influence pass out of memory, arm skipped", flush=True)
                    influence.STATE.active = False
                    model.set_attn_implementation("sdpa")
                    truncate_cache(full, lay.L)
                    for layer in full.layers:
                        layer.keys, layer.values = layer.keys.detach(), layer.values.detach()
                if a.device == "cuda":
                    torch.cuda.empty_cache()
            frow = dict(run=run_id, qid=q["qid"], doc_id=doc_id, arm="full", budget=1.0, positions="true",
                        n_pages=lay.n_pages, kv_frac=1.0, kv_tokens=lay.L, doc_kv_bytes_per_token=lay.L * bpt,
                        answer=full_answer, agree_full=1.0, kl_first=0.0, lp_full_answer=0.0,
                        lp_gold_max=(round(max(lp_gold), 4) if lp_gold else None), f1_gold=round(best_f1(full_answer, q["answers"]), 4),
                        **answer_metrics(full_answer, q),
                        route_s=0.0, **timing)
            if row_key(frow) not in done and a.no_probe:
                append_jsonl(out, frow); done.add(row_key(frow))
            if row_key(frow) not in done:
                # attention concentration stats on document pages
                doc_mass = mass[lay.n_prefix_pages:].clone()
                srt = torch.sort(doc_mass, descending=True).values
                cum = torch.cumsum(srt, 0) / max(float(doc_mass.sum()), 1e-9)
                frow["attn_pages_for_50"] = int((cum < 0.5).sum()) + 1
                frow["attn_pages_for_90"] = int((cum < 0.9).sum()) + 1
                frow["attn_fixed_share"] = round(float(mass[sorted(fixed)].sum() / max(float(mass.sum()), 1e-9)), 4)
                dg = mass_gen[lay.n_prefix_pages:].clone()
                srt = torch.sort(dg, descending=True).values
                cum = torch.cumsum(srt, 0) / max(float(dg.sum()), 1e-9)
                frow["attn_gen_pages_for_50"] = int((cum < 0.5).sum()) + 1
                frow["attn_gen_pages_for_90"] = int((cum < 0.9).sum()) + 1
                frow["attn_gen_fixed_share"] = round(float(mass_gen[sorted(fixed)].sum()), 4)
                frow["probe_steps"] = int(probe.STATE.steps)
                append_jsonl(out, frow); done.add(row_key(frow))
            # ---- orders for every arm
            orders = {}
            qtext = q.get("query") or q["question"]      # what the routers search with (code completion: imports + last lines)
            for s in arms:
                if s.endswith("_flat") and s[: -len("_flat")] in routers:    # flat search over all leaf entries
                    ranked, rt = routers[s[: -len("_flat")]].rank(qtext, hierarchical=False)
                    for mode in a.prov_modes.split(","):
                        orders[f"{s}/{mode}"] = (order_index(lay, ranked, prov, mode, rawmap), rt)
                elif s in ("refs", "refs_oracle") and s in routers:   # reads the whole prefix, not just the query;
                    # refs_oracle also gets the names of the true next line (an upper bound, not a selector)
                    ranked, rt = routers[s].rank(q["question"], oracle_names=re.findall(r"[A-Za-z_]\w*", q["answers"][0])
                                                 if s == "refs_oracle" else ())
                    for mode in a.prov_modes.split(","):
                        orders[f"{s}/{mode}"] = (order_index(lay, ranked, prov, mode, rawmap), rt)
                elif s in routers:
                    ranked, rt = routers[s].rank(qtext, beam=a.beam)
                    for mode in a.prov_modes.split(","):
                        orders[f"{s}/{mode}"] = (order_index(lay, ranked, prov, mode, rawmap), rt)
                elif s in retrievers:
                    orders[s] = retrievers[s].rank_pages(qtext)
                elif s in given and q["qid"] in given[s]:   # e.g. encoders too large to share the GPU with the reader
                    orders[s] = (list(given[s][q["qid"]]), 0.0)
                elif s == "random":
                    orders[s] = (order_random(lay, fixed, q["qid"]), 0.0)
                elif s == "obsmask":         # agent context management (observation masking): system prompt and issue,
                    #                          then the agent's own turns newest first, then tool outputs newest first
                    orders[s] = (obsmask_order(lay, text_for_pages, fixed), 0.0)
                elif s == "tail":            # truncation baseline: the most recent pages (nearest files sit last)
                    orders[s] = ([g for g in range(lay.n_pages - 1, lay.n_prefix_pages - 1, -1) if g not in fixed], 0.0)
                elif s == "attn_oracle":     # pages the full-cache run attended most while generating its answer
                    sc = mass_gen.clone(); sc[sorted(fixed)] = -1
                    orders[s] = ([int(g) for g in torch.argsort(sc, descending=True) if sc[g] >= 0], 0.0)
                elif s == "attn_q":          # last question token only
                    sc = mass.clone(); sc[sorted(fixed)] = -1
                    orders[s] = ([int(g) for g in torch.argsort(sc, descending=True) if sc[g] >= 0], 0.0)
                elif s == "influence_oracle" and infl is not None:   # pages whose upweighting most raises the answer's log-prob
                    sc = infl.clone(); sc[sorted(fixed)] = -float("inf")
                    orders[s] = ([int(g) for g in torch.argsort(sc, descending=True) if torch.isfinite(sc[g])], 0.0)
                elif s == f"{a.draft_prefix}_attn" and q["qid"] in draft:
                    orders[s] = (list(draft[q["qid"]]["attn_order"]), 0.0)
                elif s == f"{a.draft_prefix}_attnq" and q["qid"] in draft and draft[q["qid"]].get("attnq_order"):
                    orders[s] = (list(draft[q["qid"]]["attnq_order"]), 0.0)
                elif s == f"{a.draft_prefix}_infl" and q["qid"] in draft and draft[q["qid"]].get("infl_order"):
                    orders[s] = (list(draft[q["qid"]]["infl_order"]), 0.0)
                elif s == "hybrid" and "index_lexical" in routers and "bm25_pages" in retrievers:
                    ranked, rt = routers["index_lexical"].rank(qtext, beam=a.beam)
                    o1 = order_index(lay, ranked, prov, "precise+refined", rawmap)
                    o2, rt2 = retrievers["bm25_pages"].rank_pages(qtext)
                    orders[s] = (fuse_orders([o1, o2]), rt + rt2)
                elif s == "gold" and spans:
                    orders[s] = (order_spans(lay, spans, rawmap), 0.0)
                elif s == "quest":
                    orders[s] = (None, 0.0)
                elif s == "snapkv":
                    orders[s] = (None, 0.0)
                elif s == "snapkv_pages":    # SnapKV's window scores from the target model itself, summed over heads,
                    #                          layers and each page's tokens: whole pages, chosen with the full cache resident
                    snapkv.STATE.reset(lay.L, a.snap_window)
                    model.set_attn_implementation("snapcap")
                    try:
                        t0 = time.perf_counter()
                        snapkv.dense_prefill(model, full, q_ids, lay.L)
                        rt = time.perf_counter() - t0
                    finally:
                        snapkv.STATE.active = False
                        model.set_attn_implementation("sdpa")
                    truncate_cache(full, lay.L)
                    tok_sc = sum(v.float().sum(0).cpu() for v in snapkv.STATE.scores.values())      # [L]
                    n = lay.n_pages * lay.page_size
                    tok_sc = torch.nn.functional.pad(tok_sc[:n], (0, max(0, n - tok_sc.numel())))
                    sc = tok_sc.view(lay.n_pages, lay.page_size).sum(1)
                    sc[sorted(fixed)] = -1
                    orders[s] = ([int(g) for g in torch.argsort(sc, descending=True) if sc[g] >= 0], rt)
                elif s.startswith("keysum") and ks is not None:   # the target's own choice from per-page key summaries,
                    # made before any page is loaded (only the fixed region is resident). Variants: _fullq takes the
                    # queries from a prefill over the full cache, _mean / _exact change the page representation,
                    # _2r re-scores with queries from a prefill over the fixed region plus round one's top 5% pages.
                    kind = "exact" if s.endswith("_exact") else "mean" if s.endswith("_mean") else "bound"
                    keysum.STATE.kmin, keysum.STATE.kmax, keysum.STATE.kmean = ks
                    keysum.STATE.page_size = lay.page_size
                    keysum.STATE.keys = {li: layer.keys[0, :, : lay.n_pages * lay.page_size] for li, layer in enumerate(full.layers)} \
                        if kind == "exact" else {}
                    fcache = full if "_fullq" in s else gather_cache(full, st.token_positions(sorted(fixed)))
                    keysum.STATE.reset(a.snap_window, kind)
                    model.set_attn_implementation("keysum")
                    try:
                        t0 = time.perf_counter()
                        snapkv.dense_prefill(model, fcache, q_ids, lay.L)
                        rt = time.perf_counter() - t0
                    finally:
                        keysum.STATE.active = False
                        model.set_attn_implementation("sdpa")
                    keysum.STATE.keys = {}
                    if fcache is full:
                        truncate_cache(full, lay.L)
                    del fcache
                    if "_2r" in s:   # second round: queries from a prefill over the fixed region + round one's top 5%
                        sc1 = keysum.STATE.score.cpu().clone(); sc1[sorted(fixed)] = -1
                        first = [int(g) for g in torch.argsort(sc1, descending=True) if sc1[g] >= 0][: variable_budget(lay, 0.05)]
                        fcache = gather_cache(full, st.token_positions(sorted(set(fixed) | set(first))))
                        keysum.STATE.reset(a.snap_window, kind)
                        model.set_attn_implementation("keysum")
                        try:
                            t0 = time.perf_counter()
                            snapkv.dense_prefill(model, fcache, q_ids, lay.L)
                            rt += time.perf_counter() - t0
                        finally:
                            keysum.STATE.active = False
                            model.set_attn_implementation("sdpa")
                        del fcache
                    sc = keysum.STATE.score.cpu().clone()
                    sc[sorted(fixed)] = -1
                    orders[s] = ([int(g) for g in torch.argsort(sc, descending=True) if sc[g] >= 0], rt)
            snap_logits = None
            for name, (ordered, rt) in orders.items():
                for b in budgets:
                    nb = variable_budget(lay, b)
                    if name == "snapkv":   # prompt-time compression after a dense question prefill (per KV head)
                        row = dict(run=run_id, qid=q["qid"], doc_id=doc_id, arm=name, budget=b, positions="true")
                        if row_key(row) in done:
                            continue
                        if snap_logits is None:
                            snapkv.STATE.reset(lay.L, a.snap_window)
                            model.set_attn_implementation("snapcap")
                            try:
                                t0 = time.perf_counter()
                                snap_logits = snapkv.dense_prefill(model, full, q_ids, lay.L)
                                snap_t = time.perf_counter() - t0
                            finally:
                                snapkv.STATE.active = False
                                model.set_attn_implementation("sdpa")
                            snap_scores = dict(snapkv.STATE.scores)
                        fixed_tok = st.token_positions(sorted(fixed))
                        k_var = max(0, min(nb * lay.page_size, lay.L - len(fixed_tok)))
                        comp = snapkv.compress(full, snap_scores, fixed_tok, k_var, lay.L, len(q_ids))
                        first_tok = int(snap_logits.argmax())
                        if first_tok in set(stop):
                            gen, timing = [], dict(question_prefill_s=round(snap_t, 4), decode_s=0.0, n_new=0, decode_s_per_token=0.0)
                        else:
                            rest, timing, _, _ = greedy(model, comp, [first_tok], lay.L + len(q_ids), a.max_new - 1, stop)
                            gen = [first_tok] + rest
                            timing["question_prefill_s"] = round(snap_t, 4)
                        del comp
                        ans = tok.decode(gen, skip_special_tokens=True).strip()
                        keep = len(fixed_tok) + k_var
                        row.update(n_pages=None, n_var=nb, kv_frac=round(keep / lay.L, 4), kv_tokens=keep,
                                   doc_kv_bytes_per_token=keep * bpt, answer=ans,
                                   agree_full=float(ans.lower() == full_answer.lower()),
                                   agree_first=float(bool(gen) and bool(gen_full) and gen[0] == gen_full[0]),
                                   f1_vs_full=round(best_f1(ans, [full_answer]), 4), kl_first=0.0,
                                   f1_gold=round(best_f1(ans, q["answers"]), 4), route_s=0.0,
                                   **answer_metrics(ans, q), **timing)
                        append_jsonl(out, row); done.add(row_key(row))
                        continue
                    if name == "quest":   # dynamic per-head selection over the resident full cache
                        row = dict(run=run_id, qid=q["qid"], doc_id=doc_id, arm=name, budget=b, positions="true")
                        if row_key(row) in done:
                            continue
                        quest.STATE.reset(lay.n_pages, nb, fixed, lay.page_size)
                        model.set_attn_implementation("quest")
                        try:
                            gen, timing, lps, first = greedy(model, full, q_ids, lay.L, a.max_new, stop, want_first_logits=True)
                        finally:
                            quest.STATE.active = False
                            model.set_attn_implementation("sdpa")
                        truncate_cache(full, lay.L)
                        steps = max(1, quest.STATE.steps)
                        elem = 4 if model.dtype == torch.float32 else 2
                        kvb = quest.STATE.kv_units * 2 * st.meta["head_dim"] * elem / steps
                        metab = quest.STATE.meta_units * 2 * st.meta["head_dim"] * elem / steps
                        ans = tok.decode(gen, skip_special_tokens=True).strip()
                        row.update(n_pages=lay.n_pages, n_var=nb, kv_frac=1.0, kv_tokens=lay.L,
                                   doc_kv_bytes_per_token=round(kvb + metab), quest_meta_bytes_per_token=round(metab),
                                   answer=ans, agree_full=float(ans.lower() == full_answer.lower()),
                                   agree_first=float(bool(gen) and bool(gen_full) and gen[0] == gen_full[0]),
                                   f1_vs_full=round(best_f1(ans, [full_answer]), 4),
                                   kl_first=round(kl_from_logits(first_full, first), 4),
                                   f1_gold=round(best_f1(ans, q["answers"]), 4), route_s=0.0,
                                   **answer_metrics(ans, q), **timing)
                        append_jsonl(out, row); done.add(row_key(row))
                        continue
                    pages, var = fill(fixed, ordered, nb)
                    for pm in (pos_modes if name.startswith("index_lexical") else ["true"]):
                        row = dict(run=run_id, qid=q["qid"], doc_id=doc_id, arm=name, budget=b, positions=pm)
                        if row_key(row) in done:
                            continue
                        idx = st.token_positions(pages)
                        cache = gather_cache(full, idx)
                        S = len(idx)
                        start = lay.L
                        if pm == "compact":
                            rerotate_keys(model, cache, idx, torch.arange(S)); start = S
                        elif pm == "mismatch":
                            start = S
                        gen, timing, lps, first = greedy(model, cache, q_ids, start, a.max_new, stop, want_first_logits=True)
                        truncate_cache(cache, S)
                        ans = tok.decode(gen, skip_special_tokens=True).strip()
                        if a.no_tf:
                            lp_fa, lpg = None, []
                        else:
                            lp_fa = teacher_forced_logprob(model, cache, q_ids, gen_full, start)[0] if gen_full else 0.0
                            truncate_cache(cache, S)
                            lpg = [teacher_forced_logprob(model, cache, q_ids, tok.encode(g, add_special_tokens=False), start)[0]
                                   for g in q["answers"]]
                        del cache
                        npre = 0
                        for x, y in zip(gen, gen_full):
                            if x != y:
                                break
                            npre += 1
                        row.update(n_pages=len(pages), n_var=len(var), kv_frac=round(S / lay.L, 4), kv_tokens=S,
                                   doc_kv_bytes_per_token=S * bpt, answer=ans,
                                   agree_full=float(ans.lower() == full_answer.lower()),
                                   agree_first=float(bool(gen) and bool(gen_full) and gen[0] == gen_full[0]),
                                   prefix_agree=npre,
                                   attn_gen_captured=round(float(mass_gen[pages].sum()), 4),
                                   f1_vs_full=round(best_f1(ans, [full_answer]), 4),
                                   kl_first=round(kl_from_logits(first_full, first), 4),
                                   lp_full_answer=(round(lp_fa, 4) if lp_fa is not None else None), lp_gold_max=(round(max(lpg), 4) if lpg else None),
                                   f1_gold=round(best_f1(ans, q["answers"]), 4),
                                   **answer_metrics(ans, q),
                                   attn_mass_captured=round(float(mass[pages].sum() / max(float(mass.sum()), 1e-9)), 4),
                                   route_s=round(rt, 4), **timing)
                        if spans:
                            row["evidence_cov"] = round(coverage(lay, pages, spans, rawmap), 4)
                        append_jsonl(out, row); done.add(row_key(row))
                if name == "snapkv" and snap_logits is not None:
                    truncate_cache(full, lay.L)      # drop the question's KV before the next arm uses the full cache
            if snap_logits is not None:
                truncate_cache(full, lay.L)
            print(f"  {q['qid']}: full='{full_answer[:40]}' ({timing['question_prefill_s']:.1f}s) arms={len(orders)}", flush=True)
        del full
        if a.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

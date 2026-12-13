"""E7a: per-question page scores from a (small) model's full cache: accumulated attention mass and the influence
gradient. Saves page orders so a larger model can be evaluated with pages chosen by the small one ("draft selector").
IKV_YARN=4 python experiments/e7_scores.py --data data/lca --stores runs/lca15b/kv --run runs/lca15b_g8 --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
    --dtype bfloat16 --subset inproject --max-new 8 --no-infl
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ikv import influence, probe  # noqa: E402
from ikv.data import Dataset, append_jsonl, read_jsonl  # noqa: E402
from ikv.decode import greedy  # noqa: E402
from ikv.kvstore import Store, check_rope, load_model, truncate_cache  # noqa: E402
from ikv.pages import fixed_pages, question_ids, stop_ids  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--stores", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--subset", default="")
    ap.add_argument("--docs", default="")
    ap.add_argument("--max-new", type=int, default=12)
    ap.add_argument("--top", type=int, default=300)
    ap.add_argument("--no-infl", action="store_true", help="skip the influence-gradient order (only the attention orders are needed)")
    ap.add_argument("--question-field", default="question", help="question field the draft reads (e.g. question_draft: an instruction that makes the draft quote its evidence)")
    a = ap.parse_args()
    model, tok = load_model(a.model, a.dtype, None, a.device)
    probe.register(); influence.register()
    ds, run = Dataset(a.data), Path(a.run)
    out = run / "draft_scores.jsonl"
    done = {r["qid"] for r in read_jsonl(out)}
    stop = stop_ids(tok)
    docs = [d for d in a.docs.split(",") if d] or ds.doc_ids()
    for doc_id in docs:
        sdir = Path(a.stores) / doc_id
        if not (sdir / "meta.json").exists():
            continue
        qs = [q for q in ds.questions(doc_id, a.subset or None) if q["qid"] not in done]
        if not qs:
            continue
        st = Store(sdir)
        check_rope(model, st.meta)
        lay = st.layout
        fixed = sorted(fixed_pages(lay, 512))
        full, _ = st.cache_for_pages(range(lay.n_pages), model.dtype, a.device)
        for q in qs:
            q_ids = question_ids(tok, lay, q.get(a.question_field) or q["question"])
            probe.STATE.reset(lay.n_pages, lay.page_size)
            model.set_attn_implementation("probe")
            try:
                gen, _, _, _ = greedy(model, full, q_ids, lay.L, a.max_new, stop)
            finally:
                probe.STATE.active = False
                model.set_attn_implementation("sdpa")
            truncate_cache(full, lay.L)
            m = probe.page_scores(probe.STATE.mass_gen); m[fixed] = -1
            attn_order = [int(g) for g in torch.argsort(m, descending=True) if m[g] >= 0][: a.top]
            mq = probe.page_scores(probe.STATE.mass); mq[fixed] = -1          # question's last token only (no generation needed)
            attnq_order = [int(g) for g in torch.argsort(mq, descending=True) if mq[g] >= 0][: a.top]
            infl_order = None
            if gen and not a.no_infl:
                try:
                    g_, _ = influence.page_influence(model, full, q_ids, gen[:12], lay.L, lay.n_pages, lay.page_size)
                    g_[fixed] = -float("inf")
                    infl_order = [int(x) for x in torch.argsort(g_, descending=True) if torch.isfinite(g_[x])][: a.top]
                except torch.OutOfMemoryError:
                    influence.STATE.active = False; model.set_attn_implementation("sdpa"); truncate_cache(full, lay.L)
                    for layer in full.layers:
                        layer.keys, layer.values = layer.keys.detach(), layer.values.detach()
                torch.cuda.empty_cache()
            append_jsonl(out, dict(qid=q["qid"], doc_id=doc_id, model=a.model, attn_order=attn_order, attnq_order=attnq_order, infl_order=infl_order,
                                   draft_answer=tok.decode(gen, skip_special_tokens=True).strip()))
            print(f"  {q['qid']} infl={'ok' if infl_order else 'none'}", flush=True)
        del full
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

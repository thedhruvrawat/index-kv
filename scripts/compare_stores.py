"""Compare two page-store directories built for the same contexts, e.g. stores written by vLLM (e0v) and by HF
transformers (e0). Per context: layouts must match (same L and context hash); for every --layer-step-th layer, the
minimum over pages of the cosine similarity between the two stores' keys and values, and the largest absolute error
relative to the largest value.

python scripts/compare_stores.py --a R/v_lca7b/kv --b R/lca7b/kv --docs d1,d2,d3      (default: every context in both)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="first stores dir (<doc_id>/pages.npy + meta.json)")
    ap.add_argument("--b", required=True, help="second stores dir")
    ap.add_argument("--docs", default="", help="comma list of contexts (default: every complete store in both)")
    ap.add_argument("--layer-step", type=int, default=4)
    a = ap.parse_args()
    A, B = Path(a.a), Path(a.b)
    docs = [d for d in a.docs.split(",") if d] or sorted(p.parent.name for p in A.glob("*/meta.json") if (B / p.parent.name / "meta.json").exists())
    if not docs:
        sys.exit("no context has a complete store in both directories")
    K, V = [], []
    for d in docs:
        ma, mb = json.loads((A / d / "meta.json").read_text()), json.loads((B / d / "meta.json").read_text())
        assert ma["L"] == mb["L"] and ma["context_sha"] == mb["context_sha"], (d, ma["L"], mb["L"])
        pa, pb = np.load(A / d / "pages.npy", mmap_mode="r"), np.load(B / d / "pages.npy", mmap_mode="r")
        dt = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[ma["dtype"]]
        cos_k, cos_v, rel = [], [], []
        for li in range(0, pa.shape[1], a.layer_step):
            for kv, acc in ((0, cos_k), (1, cos_v)):
                x = torch.from_numpy(np.ascontiguousarray(pa[:, li, kv])).view(dt).float().flatten(1)
                y = torch.from_numpy(np.ascontiguousarray(pb[:, li, kv])).view(dt).float().flatten(1)
                acc.append(torch.nn.functional.cosine_similarity(x, y, dim=1).min().item())
                rel.append(((x - y).abs().max() / y.abs().max()).item())
        K.append(min(cos_k)); V.append(min(cos_v))
        print(f"{d[:60]:60s} L={ma['L']} min page cosine K {min(cos_k):.5f} V {min(cos_v):.5f}, max rel err {max(rel):.4f}")
    print(f"{len(docs)} contexts: min page cosine K {min(K):.3f}-{max(K):.3f}, V {min(V):.3f}-{max(V):.3f}")


if __name__ == "__main__":
    main()

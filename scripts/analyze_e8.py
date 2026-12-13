"""E8 / E9 (vLLM / SGLang serving) summary per mode: TTFT and decode with an idle engine (latency pass), throughput and TTFT under a
burst (queueing included), exact match, prompt tokens, and how many requests the KV pool holds at once.

    .venv/bin/python scripts/analyze_e8.py --run runs/e8      -> <run>/e8_report.txt (same for an e9 run directory)
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np


def pct(xs, q):
    return float(np.percentile(xs, q)) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    run = Path(a.run).expanduser()
    rows = [json.loads(l) for l in open(run / "serving.jsonl")]
    short = lambda m: m.split("/")[-1].replace("Qwen2.5-Coder-", "").replace("-Instruct", "")
    bf = run / "burst_summary.jsonl"                 # absent when only the latency pass ran
    bursts = {(b["mode"], b.get("order", "rr"), short(b["model"])): b for b in (json.loads(l) for l in open(bf))} if bf.exists() else {}
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["mode"], r.get("order", "rr"), short(r["model"]), r["pass_"])].append(r)
    lines = ["mode       order    model | idle: TTFT p50 / p90 (s)  decode ms/tok | burst: req/s  TTFT p50 / p90 (s) | EM   "
             "prompt tok  KV pool  req at once"]
    for (mode, order, mdl) in sorted({k[:3] for k in by}, key=lambda k: (["sparse", "text", "fullload", "offload", "hicache", "lmcache", "apc", "recompute", "draft"].index(k[0]), k[2])):
        lat, bur = by.get((mode, order, mdl, "latency"), []), by.get((mode, order, mdl, "burst"), [])
        t_idle = [r["ttft_s"] for r in lat if "ttft_s" in r]
        dec = [1000 * r["decode_s_per_token"] for r in lat if r.get("n_gen", 0) > 1 and "decode_s_per_token" in r]
        t_burst = [r["ttft_s"] for r in bur if "ttft_s" in r]
        em = [r["em"] for r in lat] or [r["em"] for r in bur]
        prompt = [r["prompt_tokens"] for r in lat or bur]
        pool = (lat or bur)[0].get("kv_pool_tokens") or 0
        need = np.median(prompt) + 48
        b = bursts.get((mode, order, mdl), {})
        lines.append(f"{mode:10s} {order:8s} {mdl:5s} | {pct(t_idle, 50):6.3f} / {pct(t_idle, 90):6.3f}       {np.median(dec) if dec else float('nan'):6.1f}"
                     f"     | {b.get('req_per_s', float('nan')):6.3f}  {pct(t_burst, 50):7.2f} / {pct(t_burst, 90):7.2f}    "
                     f"| {100 * np.mean(em):4.1f}  {int(np.median(prompt)):9d}  {pool:7d}  {pool / need:6.1f}")
    hits = [r for k, rs in by.items() if k[0] == "apc" and k[3] == "latency" for r in rs if (r.get("num_cached_tokens") or 0) > 0]
    if hits:
        lines.append(f"prefix-cache hits in apc latency passes: {len(hits)}, TTFT p50 {pct([r['ttft_s'] for r in hits if 'ttft_s' in r], 50):.3f} s")
    lines.append("\nreq at once = KV pool tokens / (median prompt + 48 generated tokens); burst TTFT includes queueing.")
    (run / "e8_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

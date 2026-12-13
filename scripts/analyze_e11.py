"""Report for E11 (composed draft -> target serving) against references measured on the same machine.

RUN/e8 (modes offload, sparse = target with precomputed HF draft orders), RUN/e8_draft (draft alone), RUN/e8_offeq
(offload with the composed system's device memory), RUN/e11_44 and RUN/e11_a30 (composed), RUN/peak_*.txt (MiB).
Prints idle TTFT (latency pass), burst throughput (mean and range over repeats), quality on the same requests, page-set
agreement with the precomputed orders, and the "summed" estimate earlier reports used (draft TTFT + 7 draft decode
steps + target sparse TTFT; throughput 1 / (1/draft + 1/sparse)) next to the measured composed numbers.
python scripts/analyze_e11.py --run R/e11_a100 --ref R/e8_off_eq/serving.jsonl
"""
import argparse
import json
from pathlib import Path

import numpy as np


def first_code_line(ans):
    for line in ans.splitlines():
        if line.strip() and not line.strip().startswith("```"):
            return line.strip()
    return ""


COMPOSED = ("e11_44", "e11_mindraft", "e11_drafthv", "e11_a30")   # composed runs: pools 4.1/4.1, minimum draft pool, A30 budget


def rows(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def pct(xs, q):
    return float(np.percentile(xs, q)) if len(xs) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", default="", help="serving.jsonl of the A30 run whose requests these must match")
    a = ap.parse_args()
    R = Path(a.run)
    systems = {}                      # name -> (latency rows by qid, burst rows, burst summaries)
    for name, d, mode in (("offload", "e8", "offload"), ("sparse", "e8", "sparse"), ("draft", "e8_draft", "draft"),
                          ("draft9_piecewise", "e8_draft9pw", "draft"), ("offload_eqmem", "e8_offeq", "offload")):
        rs = [x for x in rows(R / d / "serving.jsonl") if x["mode"] == mode]
        bs = [x for x in rows(R / d / "burst_summary.jsonl") if x["mode"] == mode]
        if rs:
            systems[name] = ({x["qid"]: x for x in rs if x["pass_"] == "latency"}, [x for x in rs if x["pass_"] == "burst"], bs)
    for name in COMPOSED:
        rs = rows(R / name / "composed.jsonl")
        va = rows(R / name / "validate.jsonl")
        if va:
            ov = [x["overlap_q_budget"] for x in va]
            print(f"VALIDATION {name}: draft prefill only, {len(va)} requests batched; question-only page set shared with "
                  f"e7's attnq_order: mean {np.mean(ov):.3f}, min {np.min(ov):.3f}; top-10 shared mean "
                  f"{np.mean([x['overlap_q_top10'] for x in va]):.2f}")
        if rs:
            systems[name] = ({x["qid"]: x for x in rs if x["pass_"] == "latency"}, [x for x in rs if x["pass_"] == "burst"],
                             rows(R / name / "burst_summary.jsonl"))
    peaks = {p.stem[5:]: float(p.read_text()) / 1024 for p in R.glob("peak_*.txt") if p.read_text().strip()}
    if (R / "pools.txt").exists():
        print((R / "pools.txt").read_text().strip())
    sets = {n: set(s[0]) for n, s in systems.items()}
    common = set.intersection(*sets.values())
    print("requests: " + ", ".join(f"{n} {len(s)}" for n, s in sets.items()) + f"; common to all {len(common)}")
    if any(s != common for s in sets.values()):
        print("WARNING: the systems ran different request sets; the tables use the common requests only")
    if a.ref:
        ref = {x["qid"] for x in rows(a.ref)}
        print(f"same requests as the A30 reference ({a.ref}): {common == ref} ({len(common & ref)} of {len(ref)} shared)")
    Q = sorted(common)

    def col(n, key):
        return [systems[n][0][q][key] for q in Q if key in systems[n][0][q]]

    print("\nDEVICE MEMORY, peak during each step (GiB, nvidia-smi): " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(peaks.items())))
    if "e11_a30" in peaks:
        print(f"  e11_a30 peak {peaks['e11_a30']:.2f} GiB vs an A30's 24 GiB (vLLM's usual 0.9 share 21.6): "
              + ("FITS" if peaks["e11_a30"] <= 21.6 else "EXCEEDS 21.6") + " (measured on the A100; activation memory not capped)")
    print("\nIDLE (one request at a time), seconds, p50 / p90")
    lines = [("offload", "ttft_s", "whole-context native offload, target TTFT"),
             ("offload_eqmem", "ttft_s", "native offload, composed's device memory"),
             ("sparse", "ttft_s", "target sparse, precomputed HF orders (target only)"),
             ("draft", "ttft_s", "draft alone, whole context, TTFT"),
             ("draft9_piecewise", "ttft_s", "draft alone, PIECEWISE graphs, TTFT")]
    for n in COMPOSED:
        lines += [(n, "draft_s", f"{n}: draft stage (load, 9 tokens, scoring)"), (n, "draft_ttft_s", f"{n}: draft TTFT"),
                  (n, "select_s", f"{n}: page selection (CPU)"),
                  (n, "target_ttft_s", f"{n}: target stage TTFT"), (n, "ttft_s", f"{n}: END-TO-END TTFT (measured)")]
    for n, key, label in lines:
        if n in systems:
            xs = col(n, key)
            print(f"  {label:52s} {pct(xs, 50):7.3f} / {pct(xs, 90):7.3f}")
    if "draft" in systems and "sparse" in systems:
        d_ttft, d_dec = pct(col("draft", "ttft_s"), 50), pct(col("draft", "decode_s_per_token"), 50)
        s_ttft = pct(col("sparse", "ttft_s"), 50)
        est7 = d_ttft + 7 * d_dec + s_ttft
        est = d_ttft + 8 * d_dec + s_ttft
        print(f"  summed estimate as reported before (draft 8 tokens = TTFT + 7 steps): {est7:.3f}; with the 9th forward the "
              f"scores need (TTFT {d_ttft:.3f} + 8 x {d_dec * 1000:.1f} ms + sparse TTFT {s_ttft:.3f}): {est:.3f} (sums of p50s)")
        if "draft9_piecewise" in systems:
            pw = pct(col("draft9_piecewise", "ttft_s"), 50) + 8 * pct(col("draft9_piecewise", "decode_s_per_token"), 50)
            print(f"  draft stage without the hook, PIECEWISE graphs, 9 tokens: {pw:.3f}; FULL graphs: {d_ttft + 8 * d_dec:.3f}")
            for n in COMPOSED:
                if n in systems:
                    hk = pct(col(n, "draft_ttft_s"), 50) + 8 * pct(col(n, "draft_decode_s_per_token"), 50)
                    print(f"  {n} draft stage with the hook (engine timestamps) {hk:.3f}: hook cost ~{hk - pw:+.3f} s")
        for n in COMPOSED:
            if n in systems:
                m = pct(col(n, "ttft_s"), 50)
                print(f"  {n} measured {m:.3f} = {m / est:.2f}x the estimate, {m / pct(col('offload', 'ttft_s'), 50):.2f}x offload")
    for n in systems:
        if n != "draft":
            print(f"  decode ms/token p50 {n:14s} {1000 * pct(col(n, 'decode_s_per_token'), 50):6.1f}")

    print("\nBURST (all requests at once), req/s mean [min, max] over repeats; TTFT p50 over all repeats")
    rps = {}
    for n, (_, br, bs) in systems.items():
        if bs:
            v = [x["req_per_s"] for x in bs]
            rps[n] = float(np.mean(v))
            print(f"  {n:14s} {np.mean(v):6.3f} [{min(v):.3f}, {max(v):.3f}] ({len(v)} reps), "
                  f"TTFT p50 {pct([x['ttft_s'] for x in br if 'ttft_s' in x], 50):.3f} s")
    if "draft" in rps and "sparse" in rps:
        h = 1 / (1 / rps["draft"] + 1 / rps["sparse"])
        print(f"  summed estimate 1 / (1/draft + 1/sparse) = {h:.3f} req/s")
        for n in COMPOSED:
            if n in rps:
                print(f"  {n} measured / estimate {rps[n] / h:.2f}; / offload {rps[n] / rps['offload']:.2f}"
                      + (f"; / equal-memory offload {rps[n] / rps['offload_eqmem']:.2f}" if "offload_eqmem" in rps else ""))

    print("\nQUALITY on the common requests (exact match of the first code line, %; latency pass)")
    for n in systems:
        if not n.startswith("draft"):        # the draft's own 8-9 tokens are not a completion
            print(f"  {n:14s} {100 * np.mean(col(n, 'em')):5.1f}")
    print("  (n = 24: one question = 4.2 points; differences below ~10 points are not detectable)")
    for n in COMPOSED:
        if n in systems and "sparse" in systems:
            same = [first_code_line(systems[n][0][q]["answer"]) == first_code_line(systems["sparse"][0][q]["answer"]) for q in Q]
            diff = np.array(col(n, "em")) - np.array(col("sparse", "em"))
            ov = col(n, "overlap_hf")
            print(f"  {n} vs precomputed orders: same first code line {sum(same)}/{len(same)}, EM {100 * diff.mean():+.1f} "
                  f"({int((diff > 0).sum())} up, {int((diff < 0).sum())} down); chosen pages shared with the HF draft's: "
                  f"mean {np.mean(ov):.3f}, min {np.min(ov):.3f}")
            bq = {}
            for x in systems[n][1]:
                bq.setdefault(x["qid"], []).append(x["em"])
            print(f"  {n} burst-pass EM {100 * np.mean([np.mean(v) for v in bq.values()]):5.1f}")
            pre = [x for x in systems[n][1] + list(systems[n][0].values()) if x.get("target_preemptions")]
            if pre and n != "e11_44" and "e11_44" in systems:
                ref = systems["e11_44"][0]
                same = sum(first_code_line(x["answer"]) == first_code_line(ref[x["qid"]]["answer"]) for x in pre if x["qid"] in ref)
                print(f"  {n}: {len(pre)} target requests preempted and reloaded; first code line equal to e11_44's "
                      f"(no preemption) on {same}/{len(pre)}")


if __name__ == "__main__":
    main()

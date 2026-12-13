"""Raw host-to-GPU copy bandwidth (pinned and pageable) at the sizes the serving modes move per request: the bound for an
ideal loader. .venv/bin/python scripts/pcie_bw.py --out R/analysis/pcie_bw.json"""
import argparse
import json
import time

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sizes = (("sparse 10% (about 4.8K tokens x 56 KiB)", 0.27), ("full context (about 36K tokens x 56 KiB)", 2.05))
    out = {}
    for label, gb in sizes:
        n = int(gb * 2**30) // 2
        for pinned in (True, False):
            h = torch.empty(n, dtype=torch.bfloat16, pin_memory=pinned)
            d = torch.empty(n, dtype=torch.bfloat16, device="cuda")
            d.copy_(h, non_blocking=pinned)
            torch.cuda.synchronize()
            ts = []
            for _ in range(5):
                t0 = time.perf_counter()
                d.copy_(h, non_blocking=pinned)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            t = sorted(ts)[2]
            key = f"{label}, {'pinned' if pinned else 'pageable'}"
            out[key] = dict(gb=gb, ms=round(1000 * t, 1), gb_per_s=round(gb / t, 1))
            print(f"{key:58s} {1000 * t:7.1f} ms  {gb / t:5.1f} GB/s", flush=True)
            del h, d
            torch.cuda.empty_cache()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

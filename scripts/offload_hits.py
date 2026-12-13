"""Share of offload rows whose whole context came from vLLM's CPU offload buffer (num_cached_tokens >= the context's
full 64-token blocks). Usage: offload_hits.py <serving.jsonl> <stores dir>"""
import json, sys
from pathlib import Path
rows = [json.loads(l) for l in open(sys.argv[1])]
L = {}
miss = []
for r in rows:
    d = r["doc_id"]
    if d not in L:
        L[d] = json.load(open(Path(sys.argv[2]) / d / "meta.json"))["L"]
    if r["num_cached_tokens"] < (L[d] // 64) * 64:
        miss.append((r.get("pass_"), r.get("rep"), r["qid"][-30:], r["num_cached_tokens"], L[d]))
print(f"offload rows {len(rows)}, whole context from the buffer {len(rows) - len(miss)}, misses {len(miss)}")
for m in miss[:10]:
    print("  miss", m)
sys.exit(1 if miss else 0)

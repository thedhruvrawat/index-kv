"""Normalized dataset layout.

data/<set>/docs/<doc_id>.txt            canonical text (offsets below refer to this exact string)
data/<set>/docs/<doc_id>.rawmap.npy     optional: clean->raw offset map for legacy KV stores
data/<set>/docs/<doc_id>.chunks.json    chunk bounds used by the index builder
data/<set>/index/<doc_id>.jsonl         index entries (root -> category -> subject, with source spans)
data/<set>/questions.jsonl              {qid, doc_id, question, answers[], subset, has_answer?, clause_type?}
data/<set>/evidence.jsonl               {qid, doc_id, spans[[s,e],...], kind}
"""
import json
from pathlib import Path

import numpy as np


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def dump_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False))


class Dataset:
    def __init__(self, root):
        self.root = Path(root)

    def doc_ids(self):
        return sorted(p.stem for p in (self.root / "docs").glob("*.txt"))

    def doc_text(self, doc_id):
        return (self.root / "docs" / f"{doc_id}.txt").read_text(encoding="utf-8")

    def rawmap(self, doc_id):
        p = self.root / "docs" / f"{doc_id}.rawmap.npy"
        return np.load(p) if p.exists() else None

    def chunks(self, doc_id):
        p = self.root / "docs" / f"{doc_id}.chunks.json"
        return json.loads(p.read_text()) if p.exists() else None

    def index(self, doc_id):
        return read_jsonl(self.root / "index" / f"{doc_id}.jsonl")

    def has_index(self, doc_id):
        return (self.root / "index" / f"{doc_id}.jsonl").exists()

    def questions(self, doc_id=None, subset=None):
        qs = read_jsonl(self.root / "questions.jsonl")
        if doc_id is not None:
            qs = [q for q in qs if q["doc_id"] == doc_id]
        if subset is not None:
            qs = [q for q in qs if subset in q.get("subsets", [])]
        return qs

    def evidence(self):
        return {e["qid"]: e for e in read_jsonl(self.root / "evidence.jsonl")}

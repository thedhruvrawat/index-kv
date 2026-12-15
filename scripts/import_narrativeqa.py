"""NarrativeQA prose set of the report (7 screenplays of at most 46K Llama-3.1 tokens, 209 questions) -> normalized
layout, rebuilt from the public dataset on the Hugging Face hub (deepmind/narrativeqa, Apache-2.0).

The committed id list scripts/narrativeqa_ids.json holds only public ids: the NarrativeQA document id of each screenplay
and a hash (sha1[:16] of the whitespace-normalized text) of each question, with the question id the experiments use.
The importer downloads the parquet files of the splits it needs, keeps the rows whose document id and question hash
are on the list, and writes:
    <out>/docs/<slug>.txt        the story text after ikv.clean.clean_document (HTML stripped, whitespace normalized)
    <out>/questions.jsonl        {qid, doc_id, question, answers[2], subsets: ["prose209"]}
    <out>/import_report.json     per document: NarrativeQA id, characters, sha256 of the text, questions found
No index or evidence files: the prose experiments of the report use page selectors that need neither.

The public story text is the IMSDb page as NarrativeQA stores it. Our runs used the same screenplays cleaned from a
different copy of those pages, so the cleaned text here is about 1,100 characters (about 350 Llama tokens) longer per
screenplay (page header and footer). All 7 screenplays still fit the 46K-token cap; numbers can shift slightly.

python scripts/import_narrativeqa.py --out data/narrativeqa [--cache ~/.cache/ikv-narrativeqa]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ikv.clean import clean_document  # noqa: E402
from ikv.data import dump_json, write_jsonl  # noqa: E402

REPO_ID = "deepmind/narrativeqa"
IDS = Path(__file__).resolve().parent / "narrativeqa_ids.json"


def qhash(text):
    return hashlib.sha1(" ".join(text.split()).encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/narrativeqa")
    ap.add_argument("--ids", default=str(IDS), help="id list (public NarrativeQA document ids + question hashes)")
    ap.add_argument("--cache", default="", help="download directory for the parquet files (default: the HF cache)")
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    ids = json.loads(Path(a.ids).read_text())
    slug = {d["document_id"]: d["slug"] for d in ids["docs"]}
    want = {(q["doc"], q["q_sha1"]): q["qid"] for q in ids["questions"]}
    splits = sorted({d["split"] for d in ids["docs"]})
    root = Path(snapshot_download(REPO_ID, repo_type="dataset", allow_patterns=[f"data/{s}-*.parquet" for s in splits],
                                  **({"local_dir": a.cache} if a.cache else {})))
    texts, qs = {}, {}
    for f in sorted(p for s in splits for p in root.glob(f"data/{s}-*.parquet")):
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            doc_ids = [x if isinstance(x, str) else x["id"] for x in pf.read_row_group(rg, columns=["document.id"]).column(0).to_pylist()]
            if not slug.keys() & set(doc_ids):
                continue
            for r in pf.read_row_group(rg, columns=["document.id", "question.text", "answers"]).to_pylist():
                d = slug.get(r["document"]["id"])
                if d is None:
                    continue
                qid = want.get((d, qhash(r["question"]["text"])))
                if qid and qid not in qs:
                    qs[qid] = dict(qid=qid, doc_id=d, question=r["question"]["text"].strip(),
                                   answers=[x["text"].strip() for x in r["answers"]], subsets=["prose209"])
            for i in {i for i in doc_ids if i in slug and slug[i] not in texts}:
                row = pf.read_row_group(rg, columns=["document.id", "document.text"]).to_pylist()
                texts[slug[i]] = next(x["document"]["text"] for x in row if x["document"]["id"] == i)
    missing_docs = sorted(set(slug.values()) - set(texts))
    missing_q = sorted(set(want.values()) - set(qs))
    if missing_docs or missing_q:
        sys.exit(f"not found in {REPO_ID}: documents {missing_docs}, questions {missing_q[:10]} ({len(missing_q)} in all)")
    out = Path(a.out)
    (out / "docs").mkdir(parents=True, exist_ok=True)
    report = {}
    for d, raw in sorted(texts.items()):
        text = clean_document(raw)
        (out / "docs" / f"{d}.txt").write_text(text, encoding="utf-8")
        report[d] = dict(document_id=next(k for k, v in slug.items() if v == d), chars=len(text),
                         sha256=hashlib.sha256(text.encode()).hexdigest(), questions=sum(q["doc_id"] == d for q in qs.values()))
    write_jsonl(out / "questions.jsonl", [qs[k] for k in sorted(qs)])
    dump_json(out / "import_report.json", report)
    print(f"{len(qs)} questions, {len(texts)} documents -> {out}")


if __name__ == "__main__":
    main()

"""Long Code Arena project-level code completion (JetBrains-Research/lca-project-level-code-completion, Apache-2.0)
-> normalized layout. One context per datapoint = the repository snapshot's Python files (the file being completed is
left out), ordered so that the files nearest to it in the directory tree come last, next to the question. Questions
are single-line completions: the prefix of the completion file up to a line, answer = that line. "inproject" lines
use a function or class defined elsewhere in the repository, so the context is needed by construction; "infile"
lines only use the completion file itself and serve as a control. The routers search with `query` (the prefix's
imports and last lines) instead of the whole prefix. Index = functions and methods, one header leaf per class
(signature, docstring, __init__) and one module-header leaf per file.

python scripts/import_lca.py --out data/lca --config medium_context --inproject 3 --infile 1 [--check 3]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ikv.code_index import build_context  # noqa: E402
from ikv.data import dump_json, write_jsonl  # noqa: E402

REPO_ID = "JetBrains-Research/lca-project-level-code-completion"
ASK = "Complete the next line of the Python file {path}. Reply with only that line of code, nothing else.\n```python\n{prefix}```"


def path_distance(a, b):
    pa, pb = a.split("/")[:-1], b.split("/")[:-1]
    common = 0
    for x, y in zip(pa, pb):
        if x != y:
            break
        common += 1
    return (len(pa) - common) + (len(pb) - common)


def spread(xs, k):
    """k items spread evenly over the sorted list xs (all of them if there are at most k)."""
    xs = sorted(xs)
    if len(xs) <= k:
        return xs
    return [xs[round(i * (len(xs) - 1) / (k - 1))] for i in range(k)] if k > 1 else [xs[len(xs) // 2]]


def query_text(prefix_lines, last=30):
    imports = [l for l in prefix_lines if l.lstrip().startswith(("import ", "from "))]
    return "\n".join(imports[:40] + prefix_lines[-last:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/lca")
    ap.add_argument("--config", default="medium_context")
    ap.add_argument("--inproject", type=int, default=3, help="inproject lines per datapoint")
    ap.add_argument("--infile", type=int, default=1, help="infile (control) lines per datapoint")
    ap.add_argument("--check", type=int, default=0, help="print this many examples and stop")
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f.path for f in HfApi().list_repo_tree(REPO_ID, repo_type="dataset", token=False, recursive=True)
                   if f.path.startswith(f"data/{a.config}/") and f.path.endswith(".parquet"))
    out = Path(a.out)
    (out / "docs").mkdir(parents=True, exist_ok=True)
    (out / "index").mkdir(parents=True, exist_ok=True)
    questions, report, shown = [], {}, 0
    for fp in files:
        table = pq.read_table(hf_hub_download(REPO_ID, fp, repo_type="dataset", token=False))
        for row in table.to_pylist():
            cf = row["completion_file"]
            path, lines = cf["filename"], cf["content"].split("\n")
            snap = [(p, c) for p, c in zip(row["repo_snapshot"]["filename"], row["repo_snapshot"]["content"])
                    if p.endswith(".py") and p != path and c.strip()]
            snap.sort(key=lambda pc: (-path_distance(pc[0], path), pc[0]))
            slug = f"lca_{a.config.split('_')[0]}__{row['repo']}__{row['commit_hash'][:8]}"
            picks = [(n, "inproject") for n in spread(row["completion_lines"].get("inproject") or [], a.inproject)]
            picks += [(n, "infile") for n in spread(row["completion_lines"].get("infile") or [], a.infile)]
            picks = [(n, cat) for n, cat in picks if 0 < n < len(lines) and lines[n].strip()]
            if not snap or not picks:
                continue
            if a.check:
                n, cat = picks[0]
                print(f"== {slug} {cat} line {n} of {path} ({len(snap)} context files)")
                print("   ...", "\n   ".join(lines[max(0, n - 4):n]))
                print("   >>>", lines[n])
                shown += 1
                if shown >= a.check:
                    return
                continue
            ctx, spans, symbols = build_context(snap, "python")
            entries = [dict(id="root", level="root", parent=None, category=None, title=row["repo"],
                            text=f"Repository {row['repo']}; files: " + ", ".join(p for p, _ in snap)[:3000],
                            fields=[], spans=[], links=[], chunks=[])]
            names = {}
            for sym in symbols:
                names.setdefault(sym.path, []).append(sym.name)
            for p, s, e in spans:
                entries.append(dict(id=p, level="category", parent="root", category=p, title=p,
                                    text=f"File {p}: " + ", ".join(dict.fromkeys(names.get(p, [])))[:3000],
                                    fields=[], spans=[[s, e, "chunk", None]], links=[], chunks=[]))
                hs, he = s, min(e, s + 1500)       # module header: docstring, imports, constants
                entries.append(dict(id=f"{p}::<module>@{hs}", level="subject", parent=p, category=p, title=f"{p} (module)",
                                    text=ctx[hs:he], fields=[dict(name="code", value=ctx[hs:he], spans=[[hs, he, "verbatim", None]])],
                                    spans=[[hs, he, "verbatim", None]], links=[], chunks=[]))
            for sym in symbols:
                if sym.kind.startswith("class"):    # class header (signature, docstring, __init__); methods are own leaves
                    cs, ce = sym.start, min(sym.end, sym.start + 1500)
                    entries.append(dict(id=f"{sym.path}::{sym.name}@{sym.start}", level="subject", parent=sym.path, category=sym.path,
                                        title=sym.name, text=ctx[cs:ce], kind="class",
                                        fields=[dict(name="code", value=ctx[cs:ce], spans=[[cs, ce, "verbatim", None]])],
                                        spans=[[cs, ce, "verbatim", None]], links=[], chunks=[]))
                    continue
                entries.append(dict(id=f"{sym.path}::{sym.name}@{sym.start}", level="subject", parent=sym.path, category=sym.path,
                                    title=sym.name, text=sym.text[:3000],
                                    fields=[dict(name="code", value=sym.text[:3000], spans=[[sym.start, sym.end, "verbatim", None]])],
                                    spans=[[sym.start, sym.end, "verbatim", None]], links=[], chunks=[]))
            (out / "docs" / f"{slug}.txt").write_text(ctx, encoding="utf-8")
            write_jsonl(out / "index" / f"{slug}.jsonl", entries)
            for n, cat in picks:
                prefix = "\n".join(lines[:n]) + "\n"
                questions.append(dict(qid=f"{slug}__L{n}", doc_id=slug, question=ASK.format(path=path, prefix=prefix),
                                      query=query_text(lines[:n]), answers=[lines[n]], subsets=["lca", cat], line=n, path=path))
            report[slug] = dict(repo=row["repo"], files=len(snap), chars=len(ctx), symbols=len(symbols),
                                questions=len(picks), completion_file=path)
    write_jsonl(out / "questions.jsonl", questions)
    write_jsonl(out / "evidence.jsonl", [])
    dump_json(out / "import_report.json", report)
    print(len(questions), "questions,", len(report), "contexts,",
          sum("inproject" in q["subsets"] for q in questions), "inproject")


if __name__ == "__main__":
    main()

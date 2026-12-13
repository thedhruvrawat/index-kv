"""RepoQA -> normalized layout: one context per repository (the files that contain its 10 needle functions, in the
benchmark's global order), the needle descriptions as questions, the needle spans as gold evidence, and a
tree-sitter symbol index as the "index" (root -> file -> symbol), so every existing experiment runs unchanged.

python scripts/import_repoqa.py --out data/repoqa --max-file-chars 60000 --langs python,typescript,java,rust,cpp
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ikv.code_index import build_context  # noqa: E402
from ikv.data import dump_json, write_jsonl  # noqa: E402

LANG_MAP = {"python": "python", "cpp": "cpp", "java": "java", "typescript": "typescript", "rust": "rust"}


def window_file(text, needles, max_chars):
    """Keep a file whole if it fits; otherwise keep windows of max_chars/len(needles) around each needle."""
    if len(text) <= max_chars:
        return text, [(0, 0)]   # (offset_in_new, offset_in_old) pairs: identity
    per = max_chars // max(1, len(needles))
    pieces, maps = [], []
    pos = 0
    for n in sorted(needles, key=lambda n: n["start_byte"]):
        s = max(0, n["start_byte"] - per // 3)
        e = min(len(text), max(n["end_byte"], s + per))
        # snap to line starts
        s = text.rfind("\n", 0, s) + 1
        e = text.find("\n", e)
        e = len(text) if e < 0 else e
        piece = text[s:e] + "\n"
        pieces.append(f"# ... [{s} chars elided] ...\n" if s > 0 and not pieces else "")
        maps.append((pos + len(pieces[-1]), s))
        pieces.append(piece)
        pos += len(pieces[-2]) + len(piece)
    return "".join(pieces), maps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/repoqa")
    ap.add_argument("--langs", default="python,typescript,java,rust,cpp")
    ap.add_argument("--max-file-chars", type=int, default=60000)
    a = ap.parse_args()
    from repoqa.data import get_repoqa_data
    data = get_repoqa_data()
    out = Path(a.out)
    (out / "docs").mkdir(parents=True, exist_ok=True)
    (out / "index").mkdir(parents=True, exist_ok=True)
    questions, evidence, report = [], [], {}
    for lang in a.langs.split(","):
        for repo in data[lang]:
            slug = f"{lang}__{repo['repo'].replace('/', '__')}"
            by_path = {}
            for n in repo["needles"]:
                by_path.setdefault(n["path"], []).append(n)
            order = [p for p in repo["content"] if p in by_path]     # benchmark order
            files, needle_pos = [], {}
            for p in order:
                text, maps = window_file(repo["content"][p], by_path[p], a.max_file_chars)
                files.append((p, text))
                for n in by_path[p]:
                    # map old byte offsets into the (possibly windowed) file text; byte==char for ascii-heavy code
                    off = 0
                    for new_off, old_off in maps:
                        if n["start_byte"] >= old_off:
                            off = new_off - old_off
                    needle_pos[n["name"]] = (p, n["start_byte"] + off, n["end_byte"] + off)
            ctx, spans, symbols = build_context(files, LANG_MAP[lang])
            file_base = {p: s for p, s, e in spans}
            # verify needles and build questions
            ok = 0
            for n in repo["needles"]:
                p, s, e = needle_pos[n["name"]]
                gs, ge = file_base[p] + s, file_base[p] + e
                found = ctx[gs:ge]
                if n["name"] not in found[:200]:
                    # fallback: locate by exact text of the function
                    src = repo["content"][p][n["start_byte"]:n["end_byte"]]
                    i = ctx.find(src)
                    if i >= 0:
                        gs, ge = i, i + len(src)
                        found = src
                if n["name"] not in found[:200]:
                    continue          # mislocated after windowing: drop the question rather than keep a wrong gold span
                ok += 1
                qid = f"{slug}__{n['name']}"
                questions.append(dict(qid=qid, doc_id=slug, question="Find the function described below and return its code verbatim.\n" + n["description"].strip(),
                                      answers=[found], subsets=["repoqa", lang], needle=n["name"], needle_path=p))
                evidence.append(dict(qid=qid, doc_id=slug, spans=[[gs, ge]], kind="gold"))
            (out / "docs" / f"{slug}.txt").write_text(ctx, encoding="utf-8")
            # symbol index in the hierarchical index entry format: root -> file (category) -> symbol (subject)
            entries = [dict(id="root", level="root", parent=None, category=None, title=repo["repo"], text=f"Repository {repo['repo']} ({lang}); files: " + ", ".join(p for p, _ in files), fields=[], spans=[], links=[], chunks=[])]
            names_by_file = {}
            for sym in symbols:
                names_by_file.setdefault(sym.path, []).append(sym.name)
            for p, s, e in spans:
                # the file node's text lists its symbols so that a hierarchical descent has something to score
                entries.append(dict(id=p, level="category", parent="root", category=p, title=p,
                                    text=f"File {p}: " + ", ".join(dict.fromkeys(names_by_file.get(p, [])))[:3000],
                                    fields=[], spans=[[s, e, "chunk", None]], links=[], chunks=[]))
            for sym in symbols:
                if sym.kind.startswith("class") or sym.kind in ("impl_item", "struct_item", "enum_item", "trait_item", "type_declaration", "interface_declaration"):
                    continue   # containers: their methods are indexed separately
                entries.append(dict(id=f"{sym.path}::{sym.name}@{sym.start}", level="subject", parent=sym.path, category=sym.path, title=sym.name,
                                    text=sym.text[:3000], fields=[dict(name="code", value=sym.text[:3000], spans=[[sym.start, sym.end, "verbatim", None]])],
                                    spans=[[sym.start, sym.end, "verbatim", None]], links=[], chunks=[]))
            write_jsonl(out / "index" / f"{slug}.jsonl", entries)
            report[slug] = dict(lang=lang, files=len(files), chars=len(ctx), symbols=len(symbols), needles_located=ok)
            print(f"{slug:48s} files {len(files):2d} chars {len(ctx):8,d} symbols {len(symbols):5d} needles located {ok}/10")
    write_jsonl(out / "questions.jsonl", questions)
    write_jsonl(out / "evidence.jsonl", evidence)
    dump_json(out / "import_report.json", report)
    print(len(questions), "questions,", len(report), "repos")


if __name__ == "__main__":
    main()

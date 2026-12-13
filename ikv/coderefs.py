"""Reference router for code completion: the definitions that the code at the cursor refers to, first.

An IDE resolves the names a file imports and uses to their definitions; this router does the same over the structural
index before any page is loaded, with no model in the loop. Every function, method and class-header leaf is scored by
how its name occurs in the completion file's prefix: imported by name (3), used in the last lines before the cursor
(2), used anywhere in the prefix (1), divided by log2(1 + number of leaves sharing the name) so that generic names
(`__init__`, `get`) count less. The header leaf of every imported project module scores 2. Leaves with equal scores,
and every leaf the prefix never names, keep the order of flat BM25 over the query (imports + last lines), so the
ranking still covers the whole index.
"""
import builtins
import keyword
import math
import re
import time
from collections import defaultdict

from .routers import LexicalRouter

IMPORT_FROM = re.compile(r"^\s*from\s+([\w\.]+)\s+import\s+\(?([^)\n]*)", re.M)
IMPORT = re.compile(r"^\s*import\s+([\w\., ]+)", re.M)
IDENT = re.compile(r"[A-Za-z_]\w*")
COMMON = set(keyword.kwlist) | set(dir(builtins)) | {"self", "cls"}


def prefix_of(question):
    """The code of the completion prompt: between the ```python fence and the closing fence."""
    i = question.find("```python\n")
    body = question[i + len("```python\n"):] if i >= 0 else question
    j = body.rfind("```")
    return body[:j] if j >= 0 else body


def module_of(path):
    mod = path[:-3] if path.endswith(".py") else path
    mod = mod.replace("/", ".")
    return mod[: -len(".__init__")] if mod.endswith(".__init__") else mod


class RefRouter(LexicalRouter):
    name = "refs"

    def prepare(self, index):
        super().prepare(index)
        self.by_name, self.by_module = defaultdict(list), defaultdict(list)
        for s in index.subjects:
            if "::<module>@" in s["id"]:
                self.by_module[module_of(s["id"].split("::")[0])].append(s["id"])
            else:
                self.by_name[s["title"]].append(s["id"])

    def rank(self, question, beam=3, hierarchical=False, last=30, oracle_names=()):
        """oracle_names (diagnostic only): names from the true next line, weight 5, an upper bound for name lookup."""
        t0 = time.perf_counter()
        oracle = set(oracle_names) - COMMON
        code = prefix_of(question)
        lines = code.split("\n")
        imported, mods = set(), set()
        for m in IMPORT_FROM.finditer(code):
            mods.add(m.group(1).lstrip("."))
            for part in m.group(2).split(","):
                name = part.strip().split(" as ")[0].strip()
                if name and name != "*":
                    imported.add(name)
        for m in IMPORT.finditer(code):
            for part in m.group(1).split(","):
                mods.add(part.strip().split(" as ")[0].strip())
        near, anywhere = set(IDENT.findall("\n".join(lines[-last:]))), set(IDENT.findall(code))
        score = defaultdict(float)
        for name, sids in self.by_name.items():
            if name in COMMON:
                continue
            w = 3.0 * (name in imported) + 2.0 * (name in near) + 1.0 * (name in anywhere) + 5.0 * (name in oracle)
            if w:
                for sid in sids:
                    score[sid] += w / math.log2(1 + len(sids))
        for mod in filter(None, mods):
            for m, sids in self.by_module.items():
                if m == mod or m.endswith("." + mod) or mod.endswith("." + m):
                    for sid in sids:
                        score[sid] += 2.0
        query = "\n".join([l for l in lines if l.lstrip().startswith(("import ", "from "))][:40] + lines[-last:])
        base, _ = super().rank(query, hierarchical=False)
        pos = {sid: i for i, sid in enumerate(base)}
        ordered = sorted(base, key=lambda sid: (-score.get(sid, 0.0), pos[sid]))
        return ordered, time.perf_counter() - t0

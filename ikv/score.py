"""Local answer metrics (SQuAD-style token F1 / EM), abstention, and judge-prompt export."""
import re
import string
from collections import Counter

ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(s):
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = ARTICLES.sub(" ", s)
    return " ".join(s.split())


def f1(pred, ref):
    p, r = normalize(pred).split(), normalize(ref).split()
    if not p or not r:
        return float(p == r)
    same = sum((Counter(p) & Counter(r)).values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(r)
    return 2 * prec * rec / (prec + rec)


def best_f1(pred, refs):
    return max((f1(pred, r) for r in refs), default=0.0)


def exact(pred, ref):
    return float(normalize(pred) == normalize(ref))


def best_exact(pred, refs):
    return max((exact(pred, r) for r in refs), default=0.0)


def is_abstain(pred):
    return "not found" in (pred or "").lower() or normalize(pred) in {"", "none", "n a"}


def code_similarity(pred, gold):
    """RepoQA-style check: similarity of the predicted function text to the gold function (difflib ratio on
    whitespace-normalised code); the benchmark passes at >= 0.8."""
    import difflib
    def norm(s):
        s = (s or "").strip()
        if s.startswith("```"):
            s = s.split("\n", 1)[1] if "\n" in s else ""
            s = s.rsplit("```", 1)[0]
        return " ".join(s.split())
    p, g = norm(pred), norm(gold)
    if not p or not g:
        return 0.0
    return difflib.SequenceMatcher(None, p, g, autojunk=False).ratio()

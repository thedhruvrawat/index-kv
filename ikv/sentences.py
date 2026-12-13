"""Sentence-ish units of a document (same split rule as the index builder, applied globally)."""
import re

_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")
_TOK = re.compile(r"[a-z0-9']+")
STOP = set(("a an the of to in on at for and or but is are was were be been being it its this that these those what "
            "which who whom whose why how when where does do did with from by as about into than then so if not no he "
            "she they his her their him them there here after before has have had will would can could should may "
            "might just also very s t").split())


_SUFFIXES = ("ingly", "edly", "ing", "ies", "ied", "ers", "ed", "es", "ly", "s")


def stem(w):
    """Tiny suffix stripper (no NLTK): inspects/inspection/inspecting -> inspect-ish stems."""
    if len(w) <= 4:
        return w
    for suf, rep in (("ations", "at"), ("ation", "at"), ("tions", "t"), ("tion", "t"), ("ness", ""), ("ment", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + rep
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    return w


def tokens(text):
    return [stem(w) for w in _TOK.findall(text.lower()) if w not in STOP]


def sentence_units(text, min_len=20, max_len=600):
    """List of (start, end) char spans covering the text's sentence-ish pieces, each >= min_len chars
    (short pieces are merged into the following piece) and <= max_len (long pieces are split on newlines)."""
    units, pos = [], 0
    for piece in _SPLIT.split(text):
        if not piece:
            continue
        i = text.find(piece, pos)
        if i < 0:
            continue
        pos = i + len(piece)
        units.append([i, pos])
    # merge short units forward
    merged = []
    for u in units:
        if merged and (merged[-1][1] - merged[-1][0]) < min_len:
            merged[-1][1] = u[1]
        else:
            merged.append(u)
    # split very long units on single newlines
    out = []
    for s, e in merged:
        if e - s <= max_len:
            out.append((s, e))
            continue
        cur = s
        for m in re.finditer(r"\n", text[s:e]):
            cut = s + m.start()
            if cut - cur >= min_len and cut - cur <= max_len:
                out.append((cur, cut))
                cur = cut + 1
            elif cut - cur > max_len:
                out.append((cur, cut))
                cur = cut + 1
        if e > cur:
            out.append((cur, e))
    return [(s, e) for s, e in out if e > s]

"""Document cleaning (HTML strip + whitespace normalisation) and clean->raw offset maps.

A text index may record character offsets into `clean_document(raw)`; that cleaned text is then the canonical
document. Stores prefilled on the raw text use `offset_map`, a monotone map from cleaned offsets to raw offsets.
"""
import difflib
import re
from html.parser import HTMLParser

import numpy as np


class _Strip(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._t, self._skip = [], 0

    def handle_starttag(self, t, a):
        if t in ("script", "style"):
            self._skip += 1

    def handle_endtag(self, t):
        if t in ("script", "style") and self._skip > 0:
            self._skip -= 1

    def handle_data(self, d):
        if self._skip == 0:
            self._t.append(d)

    def text(self):
        t = "".join(self._t)
        t = re.sub(r"[ \t]+\n", "\n", t)
        t = re.sub(r"\n{3,}", "\n\n", t)
        return t.strip()


def clean_document(raw_text):
    """Strip wget headers + HTML tags + Gutenberg boilerplate -> clean text."""
    idx = -1
    for marker in ["<html", "<HTML", "<!DOCTYPE", "<!doctype", "<pre>"]:
        pos = raw_text.find(marker)
        if pos >= 0 and (idx < 0 or pos < idx):
            idx = pos
    if idx > 0:
        raw_text = raw_text[idx:]
    p = _Strip()
    p.feed(raw_text)
    text = p.text()
    for pat in [r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG .+?\*\*\*",
                r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG .+?\*\*\*"]:
        m = re.search(pat, text)
        if m:
            text = text[m.end():]
            break
    end_m = re.search(r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG", text)
    if end_m:
        text = text[:end_m.start()]
    return text.strip()


def offset_map(clean, raw):
    """int32 array m of length len(clean)+1 with raw[m[i]] corresponding to clean[i] (monotone).

    Line-level diff first (fast), char-level diff inside changed blocks only.
    """
    cl = clean.splitlines(keepends=True)
    rl = raw.splitlines(keepends=True)
    cstart = np.cumsum([0] + [len(x) for x in cl])
    rstart = np.cumsum([0] + [len(x) for x in rl])
    m = np.full(len(clean) + 1, -1, dtype=np.int64)
    sm = difflib.SequenceMatcher(None, cl, rl, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                a, b = cstart[i1 + k], cstart[i1 + k + 1]
                m[a:b] = np.arange(rstart[j1 + k], rstart[j1 + k] + (b - a))
        elif tag in ("replace", "delete"):
            ca, cb = cstart[i1], cstart[i2]
            ra, rb = (rstart[j1], rstart[j2]) if tag == "replace" else (rstart[j1], rstart[j1])
            cs, rs = clean[ca:cb], raw[ra:rb]
            if rs:
                sm2 = difflib.SequenceMatcher(None, cs, rs, autojunk=False)
                for t2, a1, a2, b1, b2 in sm2.get_opcodes():
                    if t2 == "equal":
                        m[ca + a1:ca + a2] = np.arange(ra + b1, ra + b2)
                    elif t2 in ("replace", "delete"):
                        # map every unmatched clean char to the start of the raw replacement
                        m[ca + a1:ca + a2] = ra + b1
            else:
                m[ca:cb] = ra
        # insert: raw-only text, nothing to map
    m[len(clean)] = len(raw)
    # fill any -1 by carrying forward the previous mapped value (monotone)
    last = 0
    for i in range(len(m)):
        if m[i] < 0:
            m[i] = last
        else:
            last = m[i]
    return m.astype(np.int32)


def map_span(m, s, e):
    """Map a half-open clean span to a half-open raw span."""
    return int(m[s]), int(m[e]) if e < len(m) else int(m[-1])

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ikv.clean import clean_document, offset_map  # noqa: E402
from ikv.pages import Layout, fixed_pages  # noqa: E402
from ikv.provenance import split_items  # noqa: E402
from ikv.select import coverage, fill, pages_for_intervals, variable_budget  # noqa: E402
from ikv.sentences import sentence_units, stem, tokens  # noqa: E402


def test_offset_map_identity_and_entities():
    raw = "Hello &amp; welcome.\n\n\n\nSecond   line  \nThird"
    clean = clean_document(raw)
    m = offset_map(clean, raw)
    assert len(m) == len(clean) + 1
    for i, ch in enumerate(clean):
        if ch not in "&":
            assert raw[m[i]] == ch, (i, ch, raw[m[i]])
    assert all(m[i] <= m[i + 1] for i in range(len(m) - 1))


def _layout():
    # 10 doc tokens of 3 chars each, page size 4 -> 3 doc pages (12 tokens with padding), 1 prefix page
    offs = [(3 * i, 3 * i + 3) for i in range(10)]
    return Layout(4, [1, 1, 1, 1], list(range(10)) + [0, 0], 10, offs, "", "")


def test_char_to_pages():
    lay = _layout()
    assert lay.n_prefix_pages == 1 and lay.n_doc_pages == 3 and lay.n_pages == 4
    assert lay.char_span_to_doc_tokens(0, 3) == (0, 1)
    assert lay.char_span_to_doc_tokens(2, 7) == (0, 3)
    assert lay.char_span_to_pages(0, 3) == [1]
    assert lay.char_span_to_pages(11, 25) == [1, 2, 3]
    assert lay.page_char_range(1) == (0, 12) and lay.page_char_range(3) == (24, 30)


def test_fixed_and_fill():
    lay = _layout()
    fixed = fixed_pages(lay, tail_tokens=2)
    assert 0 in fixed and 1 in fixed and 3 in fixed      # prefix, first doc page, tail (+padding) page
    pages, var = fill(fixed, [2, 3, 1], variable_budget(lay, 0.34))
    assert pages == [0, 1, 2, 3] and var == [2]
    assert coverage(lay, [0, 1], [(0, 12)]) == 1.0 and coverage(lay, [0, 1], [(0, 24)]) == 0.5


def test_sentences_and_stems():
    u = sentence_units("A short one. This is a longer sentence that should stand alone! Another one here?\n\nPara two is here.")
    assert all(e > s for s, e in u) and len(u) >= 2
    assert stem("inspects") == stem("inspection") == stem("inspecting")
    assert "machinery" in tokens("He inspects the machinery") or "machiner" in tokens("He inspects the machinery")


def test_split_items():
    assert split_items("Surveils a young man at Miami Airport; Orders a cab to follow a limousine; Takes notes") == \
        ["Surveils a young man at Miami Airport", "Orders a cab to follow a limousine", "Takes notes"]
    assert split_items("Private investigator; protagonist") == ["Private investigator; protagonist"]

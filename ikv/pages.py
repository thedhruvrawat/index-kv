"""Page-aligned prompt layout and char -> token -> page mapping.

Sequence = [prefix | document | question-suffix | answer]
  prefix   chat header + system prompt + 'Document:\n', padded to a whole number of pages
  document canonical text tokens, padded at the end to a whole number of pages
  suffix   '\n\nQuestion: ...' + assistant header (never cached)
Every page is full and equals one vLLM block (block_size = page_size).
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field

import numpy as np

import os

SYSTEM = os.environ.get("IKV_SYSTEM") or ("You answer questions about a document. Answer in a few words. "
                                           "If the document does not contain the answer, reply exactly: not found.")
SYSTEM_CODE = ("You answer questions about a code repository. When asked for a function, return that function's "
               "code verbatim in a code block and nothing else. If it is not in the repository, reply exactly: not found.")
DOC_SENTINEL = "DOC"
Q_SENTINEL = "Q"


DATE_STRING = "01 Jan 2026"   # pinned: Llama 3 templates otherwise insert today's date into the prefix


def template_parts(tokenizer, header="Document:\n", date_string=DATE_STRING):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"{header}{DOC_SENTINEL}\n\nQuestion: {Q_SENTINEL}"}]
    # IKV_NO_THINK=1: Qwen3 templates then end with an empty think block (non-thinking mode); others ignore the flag
    think = {"enable_thinking": False} if os.environ.get("IKV_NO_THINK") else {}
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         date_string=date_string, **think)
    pre, rest = text.split(DOC_SENTINEL)
    mid, post = rest.rsplit(Q_SENTINEL, 1)
    return pre, mid, post


def filler_id(tokenizer):
    return tokenizer.encode("\n", add_special_tokens=False)[-1]


@dataclass
class Layout:
    page_size: int
    prefix_ids: list
    doc_ids: list                 # padded
    n_doc_real: int
    doc_offsets: list = field(repr=False, default_factory=list)  # (char_start, char_end) per real doc token
    mid_text: str = ""
    post_text: str = ""

    @property
    def P(self):
        return len(self.prefix_ids)

    @property
    def D(self):
        return len(self.doc_ids)

    @property
    def L(self):
        return self.P + self.D

    @property
    def n_prefix_pages(self):
        return self.P // self.page_size

    @property
    def n_doc_pages(self):
        return self.D // self.page_size

    @property
    def n_pages(self):
        return self.L // self.page_size

    @property
    def n_real_doc_pages(self):
        return (self.n_doc_real + self.page_size - 1) // self.page_size

    def context_ids(self):
        return self.prefix_ids + self.doc_ids

    def __post_init__(self):
        self._starts = np.asarray([s for s, _ in self.doc_offsets], dtype=np.int64)
        self._ends = np.asarray([e for _, e in self.doc_offsets], dtype=np.int64)

    def char_span_to_doc_tokens(self, c0, c1):
        """Half-open char span -> half-open doc-token span."""
        t0 = int(np.searchsorted(self._ends, c0, side="right"))
        t1 = int(np.searchsorted(self._starts, c1, side="left"))
        return max(0, t0), min(self.n_doc_real, max(t0, t1))

    def doc_tokens_to_pages(self, t0, t1):
        if t1 <= t0:
            return []
        ps = self.page_size
        return [self.n_prefix_pages + p for p in range(t0 // ps, (t1 - 1) // ps + 1)]

    def char_span_to_pages(self, c0, c1):
        return self.doc_tokens_to_pages(*self.char_span_to_doc_tokens(c0, c1))

    def page_char_range(self, g):
        """Char range covered by global page g (document pages only)."""
        p = g - self.n_prefix_pages
        t0, t1 = p * self.page_size, min(self.n_doc_real, (p + 1) * self.page_size)
        if t0 >= self.n_doc_real:
            return None
        return int(self._starts[t0]), int(self._ends[t1 - 1])

    def to_json(self):
        return dict(page_size=self.page_size, prefix_ids=self.prefix_ids, doc_ids=self.doc_ids,
                    n_doc_real=self.n_doc_real, doc_offsets=[list(x) for x in self.doc_offsets],
                    mid_text=self.mid_text, post_text=self.post_text)

    @classmethod
    def from_json(cls, d):
        d = dict(d)
        d["doc_offsets"] = [tuple(x) for x in d["doc_offsets"]]
        return cls(**d)


def build_layout(tokenizer, doc_text, page_size=64, date_string=DATE_STRING):
    pre, mid, post = template_parts(tokenizer, date_string=date_string)
    fill = filler_id(tokenizer)
    prefix = tokenizer.encode(pre, add_special_tokens=False)
    prefix += [fill] * ((-len(prefix)) % page_size)
    enc = tokenizer(doc_text, add_special_tokens=False, return_offsets_mapping=True)
    doc = list(enc["input_ids"])
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    n_real = len(doc)
    doc += [fill] * ((-len(doc)) % page_size)
    return Layout(page_size, prefix, doc, n_real, offsets, mid, post)


def question_ids(tokenizer, layout, question):
    return tokenizer.encode(layout.mid_text + question + layout.post_text, add_special_tokens=False)


def text_prompt_ids(tokenizer, context_text, question, header="Document excerpts:\n", date_string=DATE_STRING):
    pre, mid, post = template_parts(tokenizer, header=header, date_string=date_string)
    return tokenizer.encode(pre + context_text + mid + question + post, add_special_tokens=False)


def stop_ids(tokenizer):
    ids = {tokenizer.eos_token_id}
    for t in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>"):
        tid = tokenizer.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
            ids.add(tid)
    return {i for i in ids if i is not None}


def fixed_pages(layout, tail_tokens=512, first_doc_pages=1):
    """Always-kept pages: prefix, first doc page(s), pages holding the last `tail_tokens` real doc
    tokens, and padding-only pages (they hold filler so every page is full)."""
    pp, ps = layout.n_prefix_pages, layout.page_size
    fixed = set(range(pp))
    fixed |= {pp + i for i in range(min(first_doc_pages, layout.n_doc_pages))}
    if tail_tokens > 0 and layout.n_doc_real > 0:
        last = (layout.n_doc_real - 1) // ps
        first_tail = max(0, (layout.n_doc_real - tail_tokens) // ps)
        fixed |= {pp + p for p in range(first_tail, last + 1)}
    fixed |= {pp + p for p in range((layout.n_doc_real - 1) // ps + 1, layout.n_doc_pages)}
    return fixed

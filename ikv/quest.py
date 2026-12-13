"""Quest-style dynamic page selection (Tang et al., ICML 2024) as a transformers attention function.

At every decode step and in every layer after the first `dense_layers`, each query head scores each context
page by an upper bound on q.k using per-channel key min/max, keeps the top pages (plus the fixed region) and
attends only to those. Question prefill stays dense, as in Quest. The whole cache stays resident (Quest's model).
Byte accounting counts, per kv head, the union of pages its query heads selected, plus the min/max metadata.
"""
from dataclasses import dataclass, field

import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward


@dataclass
class QuestState:
    active: bool = False
    page_size: int = 64
    n_ctx_pages: int = 0
    budget: int = 0
    fixed: list = field(default_factory=list)
    dense_layers: int = 2
    minmax: dict = field(default_factory=dict)
    steps: int = 0
    kv_units: int = 0
    meta_units: int = 0

    def reset(self, n_ctx_pages, budget, fixed, page_size, dense_layers=2):
        self.__init__(True, page_size, n_ctx_pages, budget, sorted(fixed), dense_layers)


STATE = QuestState()


def quest_attention(module, query, key, value, attention_mask, **kwargs):
    st = STATE
    q_len = query.shape[2]
    if not st.active or q_len != 1:
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
    b, h, _, d = query.shape
    g = key.shape[1]
    ps, P = st.page_size, st.n_ctx_pages
    Lctx = P * ps
    layer = module.layer_idx
    if layer == 0:
        st.steps += 1
    if layer < st.dense_layers:
        st.kv_units += g * Lctx
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
    if layer not in st.minmax:
        kc = key[:, :, :Lctx].reshape(b, g, P, ps, d)
        st.minmax[layer] = (kc.amin(3), kc.amax(3))
    kmin, kmax = st.minmax[layer]
    rep = h // g
    qg = query.reshape(b, g, rep, 1, d)
    ub = torch.maximum(qg * kmax[:, :, None], qg * kmin[:, :, None]).sum(-1)   # [b,g,rep,P]
    fixed = torch.as_tensor(st.fixed, dtype=torch.long, device=ub.device)
    ub[..., fixed] = float("inf")
    k = min(P, st.budget + len(st.fixed))
    top = ub.topk(k, dim=-1).indices
    page_mask = torch.zeros(b, g, rep, P, dtype=torch.bool, device=ub.device)
    page_mask.scatter_(-1, top, True)
    tok_mask = page_mask.repeat_interleave(ps, dim=-1)
    L = key.shape[2]
    full = torch.ones(b, g, rep, L, dtype=torch.bool, device=ub.device)
    full[..., :Lctx] = tok_mask
    mask = torch.zeros(b, h, 1, L, dtype=query.dtype, device=ub.device)
    mask.masked_fill_(~full.reshape(b, h, 1, L), float("-inf"))
    st.kv_units += int(page_mask.any(dim=2).sum()) * ps
    st.meta_units += g * P
    return sdpa_attention_forward(module, query, key, value, mask, **kwargs)


def register():
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
    AttentionInterface.register("quest", quest_attention)
    AttentionMaskInterface.register("quest", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])

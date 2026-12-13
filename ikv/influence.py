"""Influence oracle: first-order effect of each context page on the full-cache answer's log-probability.

A per-token additive bias b (one scalar per context page, shared by all heads and layers) is added to the
attention logits of every query token over the context. With b = 0 the forward pass is the ordinary one; the
gradient dL/db of the teacher-forced answer log-probability L w.r.t. b says, to first order, how much upweighting
each page would help (positive) or hurt (negative) the model's own answer. One forward + one backward pass over
[question + answer] with the full cache. Pages are then ranked by this score; it is the model-internal reference
that attention mass is not (sinks have mass but no influence).
"""
from dataclasses import dataclass

import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward


@dataclass
class InfluenceState:
    active: bool = False
    bias: torch.Tensor = None      # [Lctx] float, requires_grad
    Lctx: int = 0


STATE = InfluenceState()


def influence_attention(module, query, key, value, attention_mask, **kwargs):
    st = STATE
    if not st.active:
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
    b, h, q_len, d = query.shape
    L = key.shape[2]
    dev = query.device
    # additive float mask [1,1,q_len,L]: causal over the whole sequence + page bias on the context part
    causal = torch.full((q_len, L), float("-inf"), device=dev, dtype=query.dtype)
    offs = L - q_len
    causal = torch.triu(causal, diagonal=offs + 1)                      # allow key j <= offs + i
    bias_row = torch.zeros(L, device=dev, dtype=query.dtype)
    bias_row = torch.cat([st.bias.to(query.dtype), bias_row[st.Lctx:]]) if st.Lctx < L else st.bias.to(query.dtype)
    mask = (causal + bias_row[None, :])[None, None]
    kwargs = dict(kwargs)
    kwargs.pop("is_causal", None)
    return sdpa_attention_forward(module, query, key, value, mask, is_causal=False, **kwargs)


def register():
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
    AttentionInterface.register("influence", influence_attention)
    AttentionMaskInterface.register("influence", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])


def page_influence(model, cache, q_ids, answer_ids, start_pos, n_ctx_pages, page_size):
    """Return (grad_per_page [n_ctx_pages], logprob) for the answer under the full cache. Cache is restored."""
    from .kvstore import truncate_cache
    dev = next(model.parameters()).device
    Lctx = n_ctx_pages * page_size
    st = STATE
    st.bias = torch.zeros(Lctx, device=dev, dtype=torch.float32, requires_grad=True)
    st.Lctx, st.active = Lctx, True
    model.set_attn_implementation("influence")
    ids = list(q_ids) + list(answer_ids)
    x = torch.tensor([ids], device=dev)
    pos = torch.arange(start_pos, start_pos + len(ids), device=dev)[None]
    try:
        with torch.enable_grad():
            out = model(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True,
                        logits_to_keep=len(answer_ids) + 1)
            lp = torch.log_softmax(out.logits[0, :-1].float(), -1)
            tgt = torch.tensor(answer_ids, device=dev)
            L = lp[torch.arange(len(answer_ids), device=dev), tgt].sum()
            L.backward()
            g = st.bias.grad.detach().reshape(n_ctx_pages, page_size).sum(-1).cpu()
    finally:
        st.active = False
        model.set_attn_implementation("sdpa")
        truncate_cache(cache, Lctx)
        for layer in cache.layers:
            layer.keys = layer.keys.detach()
            layer.values = layer.values.detach()
    return g, float(L.detach())

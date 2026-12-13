"""SnapKV baseline (Li et al., NeurIPS 2024), adapted to the page budget of the other arms.

After a dense prefill of the question over the full cache, every KV head keeps the context tokens that received the
most attention from an observation window (the last `window` prompt tokens), smoothed with an average pool over
neighbouring tokens; the fixed region and the question's own KV are always kept. Decoding then runs on the compressed,
per-head cache. KV size equals the page arms: |fixed tokens| + budget pages x page size, per head.

Usage: snapkv.register(); snapkv.STATE.reset(L, window); model.set_attn_implementation("snapcap");
dense_prefill(model, full, q_ids, L) -> logits (full now holds the question's KV);
compress(full, STATE.scores, fixed_token_idx, k_var, L, len(q_ids)) -> DynamicCache; decode from position L + len(q_ids).
"""
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from transformers import AttentionInterface
from ikv.kvstore import cache_from_tensors
from transformers.integrations.sdpa_attention import sdpa_attention_forward


@dataclass
class SnapState:
    active: bool = False
    L: int = 0                  # context length (tokens before the question)
    window: int = 64
    kernel: int = 7
    scores: dict = field(default_factory=dict)      # layer -> [kv_heads, L]

    def reset(self, L, window=64, kernel=7):
        self.__init__(True, L, window, kernel, {})


STATE = SnapState()


def snap_attention(module, query, key, value, attention_mask, **kwargs):
    st = STATE
    if st.active and query.shape[2] > 1:                 # the question's dense prefill
        b, h, q_len, d = query.shape
        g = key.shape[1]
        rep = h // g
        S = key.shape[2]                                  # L + q_len (the cache already holds the question's keys)
        w = min(st.window, q_len)
        q = query[:, :, -w:, :].reshape(b, g, rep, w, d)
        sc = (q @ key.unsqueeze(2).transpose(-1, -2)).float() * kwargs.get("scaling", d ** -0.5)   # [b,g,rep,w,S]
        qpos = torch.arange(S - w, S, device=query.device)
        kpos = torch.arange(S, device=query.device)
        sc = sc.masked_fill(kpos[None, :] > qpos[:, None], float("-inf"))
        s = torch.softmax(sc, dim=-1)[..., : st.L].sum(dim=(2, 3))[0]       # [g, L]: window mass per context token
        del sc
        st.scores[module.layer_idx] = F.avg_pool1d(s[:, None, :], st.kernel, stride=1, padding=st.kernel // 2)[:, 0, :]
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


def register():
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
    AttentionInterface.register("snapcap", snap_attention)
    AttentionMaskInterface.register("snapcap", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])


@torch.inference_mode()
def dense_prefill(model, cache, q_ids, start):
    dev = next(model.parameters()).device
    x = torch.tensor([q_ids], device=dev)
    pos = torch.arange(start, start + len(q_ids), device=dev)[None]
    out = model(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return out.logits[0, -1].float()


@torch.inference_mode()
def compress(full, scores, fixed_tok, k_var, L, n_q):
    """Per layer and KV head: the fixed tokens + the top-k_var context tokens by score, then the question's KV."""
    dev = full.layers[0].keys.device
    fixed = torch.as_tensor(sorted(fixed_tok), dtype=torch.long, device=dev)
    qtok = torch.arange(L, L + n_q, device=dev)
    layers = []
    for li, layer in enumerate(full.layers):
        K, V = layer.keys, layer.values                  # [1, g, L + n_q, d]
        g = K.shape[1]
        s = scores[li].to(dev).clone()
        s[:, fixed] = float("-inf")
        top = s.topk(min(k_var, L - len(fixed)), dim=-1).indices          # [g, k_var]
        idx = torch.cat([fixed[None].expand(g, -1), top], dim=1).sort(dim=1).values
        idx = torch.cat([idx, qtok[None].expand(g, -1)], dim=1)
        gi = idx[None, :, :, None].expand(1, g, idx.shape[1], K.shape[-1])
        layers.append((K.gather(2, gi).clone(), V.gather(2, gi).clone()))
    return cache_from_tensors(layers)

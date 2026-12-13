"""Attention-mass probe: per-page attention mass of the question's last token over the context,
computed inside a custom attention function (no full attention matrices kept).

Usage: probe.register(); probe.STATE.reset(n_ctx_pages, page_size); model.set_attn_implementation("probe")
After a forward pass with q_len >= 1, STATE.mass[layer] is a [n_heads, n_ctx_pages] tensor of the last
query's softmax mass per page (over the context tokens only, renormalised to the context).
"""
from dataclasses import dataclass, field

import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward


@dataclass
class ProbeState:
    active: bool = False
    page_size: int = 64
    n_ctx_pages: int = 0
    mass: dict = field(default_factory=dict)        # layer -> [h, P] mass of the question's last token
    accumulate: bool = True
    mass_gen: dict = field(default_factory=dict)    # layer -> [h, P] mass summed over all probed steps
    steps: int = 0

    def reset(self, n_ctx_pages, page_size=64, accumulate=True):
        self.__init__(True, page_size, n_ctx_pages, {}, accumulate, {}, 0)


STATE = ProbeState()


def probe_attention(module, query, key, value, attention_mask, **kwargs):
    st = STATE
    # The question's last token (q_len > 1, recorded once per layer into `mass`) and, when `accumulate` is set,
    # every decode step as well (summed into `mass_gen`, with `steps` counting them). Keys are not copied.
    if st.active and (query.shape[2] > 1 or st.accumulate):
        b, h, q_len, d = query.shape
        g = key.shape[1]
        rep = h // g
        Lctx = st.n_ctx_pages * st.page_size
        q = query[:, :, -1:, :].reshape(b, g, rep, 1, d)
        k = key[:, :, :Lctx, :].unsqueeze(2)                              # [b,g,1,Lctx,d]
        scores = (q @ k.transpose(-1, -2)).float() * (d ** -0.5)        # [b,g,rep,1,Lctx]
        # softmax over the context only (generated tokens are excluded; they are not loadable pages)
        probs = torch.softmax(scores, dim=-1)[0, :, :, 0, :].reshape(h, Lctx)
        page_mass = probs.reshape(h, st.n_ctx_pages, st.page_size).sum(-1).cpu()
        li = module.layer_idx
        if q_len > 1:
            if li not in st.mass:
                st.mass[li] = page_mass
        if st.accumulate:
            st.mass_gen[li] = st.mass_gen.get(li, 0) + page_mass
            if li == 0:
                st.steps += 1
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


def register():
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
    AttentionInterface.register("probe", probe_attention)
    AttentionMaskInterface.register("probe", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])


def page_scores(mass, skip_layers=0):
    """Aggregate per-layer [h, P] masses into one [P] score: mean over heads and layers (after skip)."""
    layers = sorted(mass)
    m = torch.stack([mass[l] for l in layers[skip_layers:]])             # [L, h, P]
    return m.mean(dim=(0, 1))

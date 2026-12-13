"""Key-summary page selector: the target model chooses pages before they are loaded.

Every page keeps the elementwise min and max of its post-RoPE keys per layer and KV head (two vectors per 64 tokens,
1.6% of the KV), small enough to stay on the GPU for many documents. At request time the question is prefilled
against the fixed region only (the pages that are always resident). At each layer its last `window` queries score
every page by Quest's upper bound on q.k (Tang et al., ICML 2024), the bounds are softmaxed over pages and the
probabilities are summed over heads, window tokens and layers. The top pages are then loaded and the question is
prefilled again over the fixed and chosen pages at their true positions, as for every other page arm.

Unlike Quest, the choice is made once per request and before any page moves; unlike SnapKV, it does not need the full
cache resident. The queries are approximate above layer 0 because the question only attended to the fixed region.

Diagnostic variants (e3 arm names keysum[_fullq][_mean|_exact]): `fullq` takes the queries from a prefill over the
full cache instead of the fixed region; `mean` scores a page by its mean key; `exact` uses every key of every page.

Usage: keysum.register(); STATE.kmin, STATE.kmax, STATE.kmean = summaries(full, page_size, n_pages); STATE.reset(window);
model.set_attn_implementation("keysum"); snapkv.dense_prefill(model, fixed_cache, q_ids, L); STATE.score -> [n_pages]
"""
from dataclasses import dataclass, field

import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward


@dataclass
class KeySumState:
    active: bool = False
    window: int = 64
    kind: str = "bound"                           # page representation: bound (min/max), mean (centroid), exact keys
    page_size: int = 64
    kmin: dict = field(default_factory=dict)      # layer -> [kv_heads, n_pages, head_dim]
    kmax: dict = field(default_factory=dict)
    kmean: dict = field(default_factory=dict)
    keys: dict = field(default_factory=dict)      # layer -> [kv_heads, n_pages * page_size, head_dim] (kind == exact)
    score: torch.Tensor = None                    # [n_pages], summed over layers

    def reset(self, window=64, kind="bound"):
        self.active, self.window, self.kind, self.score = True, window, kind, None


STATE = KeySumState()


@torch.inference_mode()
def summaries(cache, page_size, n_pages):
    """Per layer, the min and max key of every page ([kv_heads, n_pages, head_dim] each). A server computes them at
    prefill time and keeps them resident; here they come from the stored full cache, which holds the same keys."""
    kmin, kmax, kmean = {}, {}, {}
    for li, layer in enumerate(cache.layers):
        K = layer.keys[0, :, : n_pages * page_size]
        g, _, d = K.shape
        Kp = K.reshape(g, n_pages, page_size, d)
        kmin[li], kmax[li], kmean[li] = Kp.amin(2), Kp.amax(2), Kp.float().mean(2).to(K.dtype)
    return kmin, kmax, kmean


def keysum_attention(module, query, key, value, attention_mask, **kwargs):
    st = STATE
    if st.active and query.shape[2] > 1:                  # the question's prefill over the fixed region
        _, h, q_len, d = query.shape
        li = module.layer_idx
        kmin, kmax = st.kmin[li], st.kmax[li]
        g, P = kmin.shape[0], kmin.shape[1]
        w = min(st.window, q_len)
        q = query[0, :, -w:, :].reshape(g, (h // g) * w, d).to(kmin.dtype)          # query heads grouped by KV head
        sc = kwargs.get("scaling", d ** -0.5)
        if st.kind == "bound":      # Quest's upper bound on q.k over the page, softmaxed over pages
            u = q.clamp(min=0) @ kmax.transpose(1, 2) + q.clamp(max=0) @ kmin.transpose(1, 2)   # [g, rep*w, n_pages]
            p = torch.softmax(u.float() * sc, dim=-1).sum(dim=(0, 1))
        elif st.kind == "mean":     # the page as one token at its mean key (Jensen estimate of the page's attention mass)
            p = torch.softmax((q @ st.kmean[li].transpose(1, 2)).float() * sc, dim=-1).sum(dim=(0, 1))
        else:                       # exact keys of every page (diagnostic: needs all keys resident), mass per page
            a = torch.softmax((q @ st.keys[li].transpose(1, 2)).float() * sc, dim=-1).sum(dim=(0, 1))   # [P * page_size]
            p = a.view(P, st.page_size).sum(1)
        st.score = p if st.score is None else st.score + p
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


def register():
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
    AttentionInterface.register("keysum", keysum_attention)
    AttentionMaskInterface.register("keysum", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])

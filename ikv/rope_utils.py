"""RoPE helpers for moving stored keys between positions (engines that run a selected-page sequence at compact positions)."""
import torch


def yarn_inv_freq(model_id, yarn):
    """inv_freq of the model's RoPE as transformers computes it (YaRN when yarn > 1)."""
    from transformers import AutoConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    cfg = AutoConfig.from_pretrained(model_id)
    rp = dict(getattr(cfg, "rope_parameters", None) or {})
    if yarn > 1:
        rp.update(rope_type="yarn", factor=yarn, original_max_position_embeddings=cfg.max_position_embeddings)
        cfg.rope_parameters = rp
        cfg.max_position_embeddings = int(cfg.max_position_embeddings * yarn)
    kind = rp.get("rope_type", "default")
    if kind == "default":
        d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        return 1.0 / (rp.get("rope_theta", 10000.0) ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
    inv, _ = ROPE_INIT_FUNCTIONS[kind](cfg, "cpu")
    return inv.double()


def rotate_keys(k, delta, inv_freq):
    """k: [..., tokens, head_dim] post-RoPE keys (NeoX rotate-half layout); rotate every token by `delta` positions."""
    ang = delta * inv_freq                                   # [head_dim / 2]
    cos = torch.cat([ang.cos(), ang.cos()]).to(k.dtype)
    sin = torch.cat([ang.sin(), ang.sin()]).to(k.dtype)
    h = k.shape[-1] // 2
    rot = torch.cat([-k[..., h:], k[..., :h]], dim=-1)
    return k * cos + rot * sin

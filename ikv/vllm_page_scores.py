"""Per-page attention mass of a request, computed inside vLLM: the draft selector without HF.

Reproduces ikv.probe's `mass_gen` (what e7_scores.py ranks pages by) for requests whose kv_transfer_params carry
{"ikv_score": True, "ikv_tag": tag, "n_ctx_pages": P}. At every forward step that samples a token for such a request
(the step that finishes its prompt, then every decode step), the step's last query of the request is softmaxed, at
every layer and head, over the request's first P * block_size cached keys (the context; question and generated
tokens are left out, as in the probe), summed per page and over heads, and accumulated on the GPU.

take(tag, n_steps) returns the [P] sum over layers, heads and the first n_steps steps (the probe's page_scores is the
mean, which orders the pages the same), the number of steps scored, and the number of layer calls. With async
scheduling (vLLM's default) the engine may run one forward past a sampled stop token before the request finishes; that
step is scored but left out of the sum (n_steps = tokens sampled), as e7 never feeds a stop token. Callers check calls == steps * layers:
decode steps replayed as FULL CUDA graphs bypass the hook, so the draft engine runs with cudagraph_mode PIECEWISE
(attention then runs eagerly) or enforce_eager. FlashAttention backend only. The context must occupy the request's
first P blocks (true when the connector loads the whole context, as for the draft).

e7_scores.py feeds every generated token back, so its G-token scores come from G + 1 forward steps: request G + 1
tokens here to score the same queries.
"""
import numpy as np
import torch

_STEP = []      # (batch index, tag, n_ctx_pages, index of the request's last token in this step's query tensor)
_SCORES = {}    # tag -> {step: [P] float32 on the GPU}
_STEPS = {}     # tag -> forward steps scored
_CALLS = {}     # tag -> layer calls scored


def install():
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    prep = GPUModelRunner._prepare_inputs
    if not getattr(prep, "_ikv_scores", False):
        def patched_prep(self, scheduler_output, num_scheduled_tokens, *args, **kwargs):
            out = prep(self, scheduler_output, num_scheduled_tokens, *args, **kwargs)
            _STEP.clear()
            n = self.input_batch.num_reqs
            ends = np.cumsum(num_scheduled_tokens[:n])
            for i, rid in enumerate(self.input_batch.req_ids[:n]):
                sp = self.requests[rid].sampling_params
                p = ((getattr(sp, "extra_args", None) or {}).get("kv_transfer_params") or {}) if sp else {}
                if not p.get("ikv_score"):
                    continue
                done = int(self.input_batch.num_computed_tokens_cpu[i]) + int(num_scheduled_tokens[i])
                if done >= self.requests[rid].num_prompt_tokens:        # this step samples a token for the request
                    tag = p["ikv_tag"]
                    k = _STEPS.get(tag, 0)
                    _STEP.append((i, tag, int(p["n_ctx_pages"]), int(ends[i]) - 1, k))
                    _STEPS[tag] = k + 1
            return out

        patched_prep._ikv_scores = True
        GPUModelRunner._prepare_inputs = patched_prep

    fwd = FlashAttentionImpl.forward
    if not getattr(fwd, "_ikv_scores", False):
        def patched_fwd(self, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs):
            out = fwd(self, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs)
            if _STEP and attn_metadata is not None:
                _score(self, query, kv_cache, attn_metadata)
            return out

        patched_fwd._ikv_scores = True
        FlashAttentionImpl.forward = patched_fwd


def _score(impl, query, kv_cache, md):
    g, d = impl.num_kv_heads, impl.head_size
    rep = impl.num_heads // g
    key_cache = kv_cache.transpose(1, 2)[..., :d]                       # [blocks, block_size, kv_heads, d]
    for i, tag, P, t, step in _STEP:
        q = query[t].view(g, rep, d)
        k = key_cache[md.block_table[i, :P].long()]                     # [P, block_size, kv_heads, d]
        s = torch.einsum("grd,pbgd->grpb", q, k).float() * impl.scale    # bf16 product, fp32 softmax (as the probe)
        m = torch.softmax(s.reshape(g, rep, -1), dim=-1).reshape(g * rep, P, -1).sum(-1).sum(0)
        per_step = _SCORES.setdefault(tag, {})
        acc = per_step.get(step)
        per_step[step] = m if acc is None else acc + m
        _CALLS[tag] = _CALLS.get(tag, 0) + 1


def take_steps(tag):
    """{step: [P] scores on the CPU} for every scored step (sum over layers and heads), steps scored, layer calls."""
    per_step = _SCORES.pop(tag, {})
    return {k: v.cpu() for k, v in per_step.items()}, _STEPS.pop(tag, 0), _CALLS.pop(tag, 0)


def take(tag, n_steps):
    """(scores [P] over the first n_steps steps, on the CPU, or None; steps scored; layer calls scored); forgets the tag."""
    per_step = _SCORES.pop(tag, {})
    kept = [per_step[k] for k in sorted(per_step) if k < n_steps]
    s = torch.stack(kept).sum(0).cpu() if kept else None
    return s, _STEPS.pop(tag, 0), _CALLS.pop(tag, 0)

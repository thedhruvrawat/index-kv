"""Per-request RoPE offset for vLLM's V1 model runner (GPU and CPU).

The runner's `positions` feeds both RoPE and the slot mapping; both are filled in _prepare_inputs. We add the
offset AFTER _prepare_inputs returns: slot mapping already used logical positions (0..n_loaded-1, ...), and
the forward then sees true positions (L_full - n_loaded + i). Install in every worker process: either run with
VLLM_ENABLE_V1_MULTIPROCESSING=0, or register `ikv.vllm_rope_offset:install` as a `vllm.general_plugins`
entry point. On GPU keep the V1 runner (VLLM_USE_V2_MODEL_RUNNER=0) until ported.
"""
import numpy as np
import torch


def install():
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    orig = GPUModelRunner._prepare_inputs
    if getattr(orig, "_ikv", False):
        return

    def patched(self, scheduler_output, num_scheduled_tokens, *args, **kwargs):
        out = orig(self, scheduler_output, num_scheduled_tokens, *args, **kwargs)
        n_reqs = self.input_batch.num_reqs
        offs = np.zeros(n_reqs, dtype=np.int64)
        for i, rid in enumerate(self.input_batch.req_ids[:n_reqs]):
            sp = self.requests[rid].sampling_params
            p = ((getattr(sp, "extra_args", None) or {}).get("kv_transfer_params") or {}) if sp else {}
            offs[i] = int(p.get("rope_offset", 0))
        if offs.any():
            per_tok = np.repeat(offs, np.asarray(num_scheduled_tokens[:n_reqs]))
            pos = self.positions.gpu if hasattr(self.positions, "gpu") else self.positions
            pos[: per_tok.shape[0]] += torch.from_numpy(per_tok).to(pos.device)
        return out

    patched._ikv = True
    GPUModelRunner._prepare_inputs = patched

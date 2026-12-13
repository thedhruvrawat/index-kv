"""One-pass prefill, page-major on-disk KV store, and sparse-cache assembly (legacy-compatible format).

Store layout (per document): <dir>/
  pages.npy    [n_pages, n_layers, 2(K,V), n_kv_heads, page_size, head_dim]  memmap (float32 or bf16-as-int16)
  kminmax.npy  [n_pages, n_layers, 2(min,max), n_kv_heads, head_dim]          Quest metadata (keys)
  layout.json  Layout.to_json()
  meta.json    model, dtype, shapes, timings, context sha
Keys are stored after RoPE, exactly as the model cached them at their original positions.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from .pages import Layout

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def sha(obj):
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()[:16]


def load_model(model_id, dtype="float32", threads=None, device="cpu", attn="sdpa"):
    """IKV_YARN=<factor> (environment) enables YaRN RoPE scaling over the model's native window, as Qwen2.5 prescribes
    for inputs beyond 32K tokens. Stores record the RoPE settings they were built with (see rope_signature)."""
    import os
    from transformers import AutoConfig
    if threads:
        torch.set_num_threads(int(threads))
    tok = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id)
    yarn = float(os.environ.get("IKV_YARN", "0") or 0)
    if yarn > 1:
        native = cfg.max_position_embeddings
        rp = dict(getattr(cfg, "rope_parameters", None) or {})
        rp.update(rope_type="yarn", factor=yarn, original_max_position_embeddings=native)
        cfg.rope_parameters = rp
        cfg.max_position_embeddings = int(native * yarn)
        tok.model_max_length = cfg.max_position_embeddings
    model = AutoModelForCausalLM.from_pretrained(model_id, config=cfg, dtype=DTYPES[dtype], attn_implementation=attn)
    model.to(device).eval()
    return model, tok


def vllm_overrides(model_id):
    """hf_overrides that give vLLM the same RoPE as load_model under IKV_YARN (None without YaRN)."""
    import os
    from transformers import AutoConfig
    y = float(os.environ.get("IKV_YARN", "0") or 0)
    if y <= 1:
        return None
    cfg = AutoConfig.from_pretrained(model_id)
    rp = dict(getattr(cfg, "rope_parameters", None) or {})
    orig = int(os.environ.get("IKV_YARN_ORIG", "0") or 0) or cfg.max_position_embeddings   # Qwen3's recipe: 32768
    rp.update(rope_type="yarn", factor=y, original_max_position_embeddings=orig)
    return {"rope_parameters": rp, "max_position_embeddings": int(orig * y)}


def rope_signature(model):
    rp = dict(getattr(model.config, "rope_parameters", None) or {})
    return dict(rope_type=rp.get("rope_type", "default"), factor=rp.get("factor"), theta=rp.get("rope_theta"))


def check_rope(model, meta):
    """Refuse to read a store with a model whose RoPE settings differ from the ones the store was built with."""
    want = meta.get("rope")
    if want and want != rope_signature(model):
        raise SystemExit(f"store built with RoPE {want}, model loaded with {rope_signature(model)}: set IKV_YARN to match")


def kv_geometry(model):
    c = model.config
    n_layers = c.num_hidden_layers
    kv_heads = getattr(c, "num_key_value_heads", c.num_attention_heads)
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return n_layers, kv_heads, head_dim


def bytes_per_token(model, dtype="float32"):
    n_layers, kv_heads, head_dim = kv_geometry(model)
    return 2 * n_layers * kv_heads * head_dim * (4 if dtype == "float32" else 2)


@torch.inference_mode()
def prefill(model, ids, chunk=512, start_pos=0, cache=None, log_every=0, device=None):
    """Causal prefill in chunks; mathematically one pass over `ids`."""
    device = device or next(model.parameters()).device
    cache = cache if cache is not None else DynamicCache(config=model.config)
    n, t0 = len(ids), time.time()
    for s in range(0, n, chunk):
        x = torch.tensor([ids[s:s + chunk]], device=device)
        pos = torch.arange(start_pos + s, start_pos + s + x.shape[1], device=device)[None]
        model(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
        if log_every and (s // chunk) % log_every == 0:
            done = min(n, s + chunk)
            el = time.time() - t0
            print(f"  prefill {done}/{n} tokens  {el:.0f}s  eta {el / done * (n - done):.0f}s", flush=True)
    return cache


def cache_from_tensors(data):
    """A DynamicCache that adopts the given (key, value) tensors without copying them. transformers 5.22 fills
    `DynamicCache(ddp_cache_data=...)` by concatenating onto an empty tensor, which copies every layer and doubles the
    cache in GPU memory (OOM for Llama-3.1-8B at 38K tokens on a 24 GB A30)."""
    data = list(data)
    cache = DynamicCache(ddp_cache_data=[(None, None)] * len(data))
    for layer, (k, v) in zip(cache.layers, data):
        layer.lazy_initialization(k, v)
        layer.keys, layer.values = k, v
    return cache


@torch.inference_mode()
def prefill_blocks(model, layout, block_starts, chunk=512, log=False):
    """Block prefill: every block of document tokens attends only to the prompt prefix and to itself (no attention
    across blocks), at its true global positions. block_starts are doc-token offsets (0 is added). The result has the
    same length and layout as prefill() over the whole context, so stores and readers are unchanged. This is the KV a
    store holds when files are encoded independently (per-file caching, as an agent's re-read files would be)."""
    ids, P = layout.context_ids(), layout.P
    pc = prefill(model, ids[:P], chunk=chunk)
    pk = [(l.keys, l.values) for l in pc.layers]
    # finished blocks go to host memory at once: assembling on the GPU doubles the cache next to the model (OOM on a
    # 24 GB A30 at 60K tokens); the store is written from host memory anyway
    pieces = [[(k.to("cpu"), v.to("cpu"))] for k, v in pk]
    bounds = sorted(set([0] + [int(b) for b in block_starts if 0 < int(b) < layout.D])) + [layout.D]
    t0 = time.time()
    for i, (b0, b1) in enumerate(zip(bounds[:-1], bounds[1:])):
        c = cache_from_tensors([(k.clone(), v.clone()) for k, v in pk])
        prefill(model, ids[P + b0: P + b1], chunk=chunk, start_pos=P + b0, cache=c)
        for li, layer in enumerate(c.layers):
            pieces[li].append((layer.keys[:, :, P:].to("cpu"), layer.values[:, :, P:].to("cpu")))
        del c
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if log:
            print(f"  block {i + 1}/{len(bounds) - 1}: doc tokens {b0}-{b1}  {time.time() - t0:.0f}s", flush=True)
    return cache_from_tensors([(torch.cat([k for k, _ in pl], 2), torch.cat([v for _, v in pl], 2)) for pl in pieces])


def _to_numpy(t, dtype):
    if dtype in ("bfloat16", "float16"):
        return t.to(DTYPES[dtype]).contiguous().view(torch.int16).cpu().numpy()
    return t.to(torch.float32).contiguous().cpu().numpy()


def _from_numpy(a, dtype):
    t = torch.from_numpy(np.ascontiguousarray(a))
    return t.view(DTYPES[dtype]) if dtype in ("bfloat16", "float16") else t


def save_store(cache, layout: Layout, out_dir, model_id, dtype="float32", extra_meta=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    layers = cache.layers
    n_layers = len(layers)
    _, g, L, d = layers[0].keys.shape
    ps = layout.page_size
    assert L == layout.L and L % ps == 0, (L, layout.L, ps)
    n_pages = L // ps
    np_dtype = np.int16 if dtype != "float32" else np.float32
    pages = np.lib.format.open_memmap(out / "pages.npy", mode="w+", dtype=np_dtype,
                                      shape=(n_pages, n_layers, 2, g, ps, d))
    kmm = np.zeros((n_pages, n_layers, 2, g, d), dtype=np.float32)
    for i, layer in enumerate(layers):
        k = layer.keys[0].reshape(g, n_pages, ps, d).permute(1, 0, 2, 3)
        v = layer.values[0].reshape(g, n_pages, ps, d).permute(1, 0, 2, 3)
        pages[:, i, 0] = _to_numpy(k, dtype)
        pages[:, i, 1] = _to_numpy(v, dtype)
        kmm[:, i, 0] = k.amin(2).float().cpu().numpy()
        kmm[:, i, 1] = k.amax(2).float().cpu().numpy()
    pages.flush()
    np.save(out / "kminmax.npy", kmm)
    (out / "layout.json").write_text(json.dumps(layout.to_json()))
    meta = dict(model=model_id, dtype=dtype, page_size=ps, n_pages=n_pages, L=L, P=layout.P, D=layout.D,
                n_doc_real=layout.n_doc_real, n_layers=n_layers, kv_heads=g, head_dim=d,
                bytes_per_page=int(pages[0].nbytes), context_sha=sha(layout.context_ids()))
    meta.update(extra_meta or {})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.layout = Layout.from_json(json.loads((self.path / "layout.json").read_text()))
        self.dtype = self.meta["dtype"]
        self.pages = np.load(self.path / "pages.npy", mmap_mode="r")
        self._kminmax = None

    @property
    def kminmax(self):
        if self._kminmax is None:
            self._kminmax = np.load(self.path / "kminmax.npy")
        return self._kminmax

    def token_positions(self, pages):
        ps = self.meta["page_size"]
        return torch.cat([torch.arange(g * ps, (g + 1) * ps) for g in pages])

    def read_pages(self, pages):
        """[n_sel, n_layers, 2, g, ps, d] tensor for the given (sorted) pages."""
        return _from_numpy(self.pages[np.asarray(pages, dtype=np.int64)], self.dtype)

    def cache_for_pages(self, pages, compute_dtype=torch.float32, device="cpu"):
        """DynamicCache holding only `pages` (sorted), keys keeping their original RoPE."""
        pages = sorted(set(int(p) for p in pages))
        t = self.read_pages(pages).to(compute_dtype)
        n_sel, n_layers, _, g, ps, d = t.shape
        data = []
        for i in range(n_layers):
            k = t[:, i, 0].permute(1, 0, 2, 3).reshape(1, g, n_sel * ps, d).contiguous().to(device)
            v = t[:, i, 1].permute(1, 0, 2, 3).reshape(1, g, n_sel * ps, d).contiguous().to(device)
            data.append((k, v))
        return cache_from_tensors(data), pages


def truncate_cache(cache, length):
    """Drop everything after the first `length` cached tokens (lets one cache serve many questions)."""
    for layer in cache.layers:
        layer.keys = layer.keys[..., :length, :]
        layer.values = layer.values[..., :length, :]
    return cache


def gather_cache(full_cache, token_idx):
    idx = torch.as_tensor(token_idx, dtype=torch.long, device=full_cache.layers[0].keys.device)
    return cache_from_tensors([(layer.keys.index_select(2, idx).clone(),
                                         layer.values.index_select(2, idx).clone())
                                        for layer in full_cache.layers])


@torch.inference_mode()
def rerotate_keys(model, cache, orig_pos, new_pos):
    """Rotate cached keys from their original positions to new ones (RoPE composes additively)."""
    from transformers.models.llama.modeling_llama import rotate_half
    rot = model.model.rotary_emb
    dev = cache.layers[0].keys.device
    delta = (torch.as_tensor(new_pos) - torch.as_tensor(orig_pos)).long()[None].to(dev)
    dummy = torch.zeros(1, dtype=cache.layers[0].keys.dtype, device=dev)
    cos, sin = rot(dummy, delta)
    scale = float(getattr(rot, "attention_scaling", 1.0) or 1.0)
    cos, sin = (cos / scale)[:, None], (sin / scale)[:, None]
    for layer in cache.layers:
        k = layer.keys
        layer.keys = (k * cos.to(k.dtype)) + (rotate_half(k) * sin.to(k.dtype))
    return cache

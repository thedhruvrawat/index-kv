"""IndexKVConnector: load selected pages of a stored whole-document KV cache into vLLM's paged cache.

Loaded via KVTransferConfig(kv_connector="IndexKVConnector", kv_connector_module_path="ikv.vllm_connector",
                            kv_role="kv_both").
A request opts in through SamplingParams.extra_args["kv_transfer_params"]:
    {"ikv": True, "store": <page store dir>, "pages": [global page ids], "n_loaded": len(pages)*page_size,
     "rope_offset": L_full - n_loaded}
and its prompt is [token ids of the selected pages, in order] + [question tokens].
Scheduler side: claims the first n_loaded prompt tokens as externally computed (block aligned because
page_size == block_size). Worker side: writes those pages into the blocks vLLM allocated through the attention
backend's own cache-update op (`layer.impl.do_kv_cache_update`), so the connector is layout-agnostic
(FlashAttention / Triton / FlashInfer / CPU). Keys keep the RoPE of their original positions; the RoPE-offset
plugin shifts the positions of the tokens vLLM computes (question + answer).
"""
import os
import re
from dataclasses import dataclass, field
from typing import Any

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (KVConnectorBase_V1, KVConnectorMetadata,
                                                                KVConnectorRole)

LAYER_RE = re.compile(r"layers\.(\d+)\.")
CHUNK = int(os.environ.get("IKV_LOAD_CHUNK", "16"))   # pages per host -> GPU copy (16 x 64 tokens x 56 KiB = 56 MiB, 7B)
THREADS = int(os.environ.get("IKV_LOAD_THREADS", "8"))  # CPU threads of the page gather (one thread reads ~2 GiB/s)
GCHUNK = int(os.environ.get("IKV_PIN_CHUNK", "64"))     # pinned path: pages per GPU staging buffer (two buffers)
# Async loads (opt-in, pinned stores only): the request waits in WAITING_FOR_REMOTE_KVS while its pages are copied and
# written into its blocks on a side stream; the engine keeps computing other requests and schedules this one once
# get_finished reports the copy done (vLLM's own offloading connector works this way).
ASYNC = os.environ.get("IKV_ASYNC_LOAD") == "1"

# Pinned stores (opt-in): pin_store(path) copies a store's pages into page-locked host memory once (as an engine's host
# KV tier holds its contexts). Loads from a pinned store need no CPU gather: every contiguous run of selected pages is
# one DMA into a GPU staging buffer on a side stream, overlapped with the per-layer scatter of the previous chunk.
_PINNED: dict = {}


def pin_store(path, fp8=False):
    """Copy a store's pages.npy into page-locked host memory (cudaHostRegister on a numpy buffer, no power-of-two
    rounding). Returns the bytes pinned (0 if already pinned).
    fp8: keep an fp8 (e4m3) copy for transfer instead, with one scale per (layer, K/V, head, channel) (keys have outlier
    channels), computed on the GPU over the whole store; loads convert back to the cache dtype on the GPU. Halves the
    bytes moved; vLLM's cache keeps its dtype. Meant for the draft, whose KV only ranks pages."""
    import numpy as np
    path = str(path)
    if path in _PINNED:
        return 0
    mm = np.load(f"{path}/pages.npy", mmap_mode="r")
    raw = np.int16 if mm.dtype.itemsize == 2 else np.float32
    scale = None
    if fp8:
        assert raw == np.int16, "fp8 transfer copies are made from bf16 stores"
        src = torch.from_numpy(np.asarray(mm).view(np.int16))
        step = 64
        amax = None
        for c in range(0, src.shape[0], step):                 # pass 1: per-channel absmax over pages and positions
            x = src[c:c + step].cuda().view(torch.bfloat16).float().abs().amax(dim=(0, 4))     # [L, 2, g, d]
            amax = x if amax is None else torch.maximum(amax, x)
        scale = (amax / 448.0).clamp_min(1e-12)                 # e4m3 max is 448
        arr = np.empty(mm.shape, dtype=np.uint8)
        dst = torch.from_numpy(arr)
        for c in range(0, src.shape[0], step):                 # pass 2: quantize
            x = src[c:c + step].cuda().view(torch.bfloat16).float() / scale[None, :, :, :, None, :]
            dst[c:c + step].copy_(x.to(torch.float8_e4m3fn).view(torch.uint8).cpu())
    else:
        arr = np.empty(mm.shape, dtype=raw)
        torch.from_numpy(arr).copy_(torch.from_numpy(np.asarray(mm).view(raw)))       # multi-threaded copy
    err = torch.cuda.cudart().cudaHostRegister(arr.ctypes.data, arr.nbytes, 0)
    if int(err) != 0:
        raise RuntimeError(f"cudaHostRegister failed ({err}) for {path}")
    t = torch.from_numpy(arr)
    assert t.is_pinned(), "registered memory is not seen as pinned"
    _PINNED[path] = (arr, t, scale)
    return arr.nbytes


def _layer_src(chunk, li, view_dtype, scale, kv_dtype):
    """One layer of a staged chunk in FlashAttention's block layout [n, kv_heads, 64, 2, d], in the cache dtype."""
    if scale is None:
        x = chunk.view(view_dtype) if chunk.dtype == torch.int16 else chunk
        return x[:, li].permute(0, 2, 3, 1, 4).to(kv_dtype)
    x = chunk[:, li].view(torch.float8_e4m3fn).float() * scale[li][None, :, :, None, :]       # [n, 2, g, 64, d]
    return x.to(kv_dtype).permute(0, 2, 3, 1, 4)


def _runs(idx):
    """Contiguous runs of a page list: (first page, length, offset in the list)."""
    out, j = [], 0
    while j < len(idx):
        k = j
        while k + 1 < len(idx) and idx[k + 1] == idx[k] + 1:
            k += 1
        out.append((idx[j], k - j + 1, j))
        j = k + 1
    return out


@dataclass
class _Load:
    req_id: str
    block_ids: list
    store: str
    pages: list
    async_: bool = False


@dataclass
class _Save:
    req_id: str
    block_ids: list
    store: str
    t0: int
    t1: int


@dataclass
class IndexKVMetadata(KVConnectorMetadata):
    loads: list = field(default_factory=list)
    saves: list = field(default_factory=list)


class IndexKVConnector(KVConnectorBase_V1):
    def __init__(self, vllm_config, role: KVConnectorRole, kv_cache_config=None):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        self._block_size = vllm_config.cache_config.block_size
        self._pending: dict[str, dict] = {}
        self._stores: dict[str, Any] = {}
        self.loaded_tokens = 0
        self.load_seconds = 0.0
        self._buf = {}
        self._src = {}
        self._events = [None, None]
        self._gbuf = {}                         # pinned path: two GPU staging buffers per page geometry
        self._copy_stream = None
        self._scatter_done = [None, None]
        self._async_pending: dict[str, tuple] = {}   # scheduler side: req_id -> (params, block ids) for async loads
        self._inflight: dict[str, tuple] = {}        # worker side: req_id -> (engine key, completion event)
        self._async_streams: dict = {}               # worker side: engine key -> side stream for its async loads
        self._verify: dict[str, tuple] = {}          # IKV_ASYNC_VERIFY: req_id -> what was loaded
        self._watch: dict[str, tuple] = {}           # IKV_ASYNC_VERIFY: loaded requests re-checked every step until done
        self._saving: dict[str, dict] = {}      # save mode (scheduler side): req_id -> store, n_save, block ids so far
        self._save_targets = {}                 # save mode (worker side): store path -> pages memmap (r+)

    # ---------------- scheduler side ----------------
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        p = request.kv_transfer_params or {}
        if not p.get("ikv"):
            return 0, False
        n = int(p["n_loaded"])
        if n % self._block_size:
            raise ValueError(f"n_loaded={n} must be a multiple of block_size={self._block_size}")
        need = max(0, n - num_computed_tokens)
        return need, bool(need and ASYNC and str(p["store"]) in _PINNED)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens > 0:
            p = request.kv_transfer_params
            if ASYNC and str(p["store"]) in _PINNED:      # blocks for the loaded tokens are allocated now; load now
                self._async_pending[request.request_id] = (p, list(blocks.get_block_ids()[0]))
            else:
                self._pending[request.request_id] = p
        p = request.kv_transfer_params or {}
        if p.get("ikv_save") and request.request_id not in self._saving:
            self._saving[request.request_id] = dict(store=p["store"], n_save=int(p["n_save"]), blocks=[])

    def build_connector_meta(self, scheduler_output):
        meta = IndexKVMetadata()
        for rid, (p, blocks) in self._async_pending.items():
            meta.loads.append(_Load(rid, blocks, p["store"], list(p["pages"]), async_=True))
        self._async_pending.clear()
        for new_req in scheduler_output.scheduled_new_reqs:
            p = self._pending.pop(new_req.req_id, None)
            if p is not None:
                meta.loads.append(_Load(new_req.req_id, list(new_req.block_ids[0]), p["store"], list(p["pages"])))
        # save mode: the tokens each step computes, per request, until the first n_save tokens are written
        for new_req in scheduler_output.scheduled_new_reqs:
            sv = self._saving.get(new_req.req_id)
            if sv is not None:
                sv["blocks"] = list(new_req.block_ids[0])
                self._add_save(meta, new_req.req_id, sv, new_req.num_computed_tokens, scheduler_output)
        cached = scheduler_output.scheduled_cached_reqs
        # a preempted request lost its blocks; on resume the scheduler claims its pages as external again (pending) and
        # gives it a whole new block list, so its pages are loaded again, as for a new request
        resumed = getattr(cached, "resumed_req_ids", ()) or ()
        for i, req_id in enumerate(cached.req_ids):
            if req_id in resumed and req_id in self._pending:
                p = self._pending.pop(req_id)
                nb = cached.new_block_ids[i]
                if nb is None:
                    raise RuntimeError(f"IndexKVConnector: resumed request {req_id} came with no block list")
                meta.loads.append(_Load(req_id, list(nb[0]), p["store"], list(p["pages"])))
                self.reloads = getattr(self, "reloads", 0) + 1
        for req_id in list(self._pending):
            if req_id in cached.req_ids and req_id not in resumed:   # should not happen: a running request re-claimed pages
                raise RuntimeError(f"IndexKVConnector: running request {req_id} has pages pending")
        for i, req_id in enumerate(cached.req_ids):
            sv = self._saving.get(req_id)
            if sv is None:
                continue
            nb = cached.new_block_ids[i]
            if nb is not None:
                sv["blocks"] = (list(nb[0]) if req_id in cached.resumed_req_ids else sv["blocks"] + list(nb[0]))
            self._add_save(meta, req_id, sv, cached.num_computed_tokens[i], scheduler_output)
        return meta

    @staticmethod
    def _add_save(meta, req_id, sv, num_computed, scheduler_output):
        t0 = int(num_computed)
        t1 = min(t0 + int(scheduler_output.num_scheduled_tokens.get(req_id, 0)), sv["n_save"])
        if t1 > t0:
            meta.saves.append(_Save(req_id, list(sv["blocks"]), sv["store"], t0, t1))

    def request_finished(self, request, block_ids):
        self._saving.pop(request.request_id, None)
        return False, None

    # ---------------- worker side ----------------
    def _store(self, path):
        if path not in self._stores:
            from ikv.kvstore import Store
            self._stores[path] = Store(path)
        return self._stores[path]

    def _staging(self, st):
        """Two reused pinned host buffers of CHUNK pages for this store geometry (raw bits: bf16 is stored as 16-bit
        ints), so the gather of one chunk overlaps the copy of the previous one."""
        shape = tuple(st.pages.shape[1:])
        key = (shape, st.pages.dtype.str)
        if key not in self._buf:
            tdt = torch.int16 if st.pages.dtype.itemsize == 2 else torch.float32
            self._buf[key] = [torch.empty((CHUNK,) + shape, dtype=tdt, pin_memory=torch.cuda.is_available()) for _ in range(2)]
        return self._buf[key]

    def _source(self, path, st, raw_dtype):
        """The store's pages as a CPU tensor over the memmap (no copy), for a multi-threaded index_select."""
        if path not in self._src:
            import warnings
            import numpy as np
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")      # the memmap is read-only; nothing writes through this view
                self._src[path] = torch.from_numpy(np.asarray(st.pages).view(np.int16 if raw_dtype == torch.int16 else np.float32))
        return self._src[path]

    def start_load_kv(self, forward_context, **kwargs):
        """Pages go store -> pinned buffer (a multi-threaded gather per chunk of CHUNK pages, two buffers so the gather of
        one chunk overlaps the copy of the previous one) -> GPU (one copy per chunk), and are scattered into vLLM's
        blocks per layer on the GPU through the backend's own cache-update op."""
        meta = self._get_connector_metadata()
        if not isinstance(meta, IndexKVMetadata) or not meta.loads:
            return
        import time
        t0 = time.perf_counter()
        layers = []
        for name, layer in forward_context.no_compile_layers.items():
            kv = getattr(layer, "kv_cache", None)
            m = LAYER_RE.search(name)
            if isinstance(kv, torch.Tensor) and kv.numel() and m:
                layers.append((int(m.group(1)), layer, kv))
        if THREADS:
            torch.set_num_threads(THREADS)
        n_sync = 0
        for ld in meta.loads:
            st = self._store(ld.store)
            assert st.meta["page_size"] == self._block_size, "page size must equal vLLM block size"
            if ld.async_:
                if not self._fa_layout(layers, st):
                    raise RuntimeError("async loads need the FlashAttention cache layout")
                self._load_pinned(ld, st, layers, engine=id(forward_context.no_compile_layers))
                continue
            n_sync += 1
            if ld.store in _PINNED and self._fa_layout(layers, st):
                self._load_pinned(ld, st, layers)
                continue
            bufs = self._staging(st)
            raw_dtype = bufs[0].dtype
            src = self._source(ld.store, st, raw_dtype)
            view_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(st.dtype, torch.float32)
            _, n_layers, _, g, ps, d = (0,) + tuple(st.pages.shape[1:])
            bs = self._block_size
            blocks = torch.as_tensor(ld.block_ids, dtype=torch.int64)
            for k, c0 in enumerate(range(0, len(ld.pages), CHUNK)):
                idx = torch.as_tensor(ld.pages[c0:c0 + CHUNK], dtype=torch.int64)
                n = len(idx)
                b = k % 2
                if self._events[b] is not None:
                    self._events[b].synchronize()             # the copy out of this pinned buffer has finished
                host = bufs[b][:n]
                torch.index_select(src, 0, idx, out=host)     # page gather, multi-threaded
                dev = host.to(layers[0][2].device, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record()
                self._events[b] = ev
                dev = dev.view(view_dtype) if raw_dtype == torch.int16 else dev
                tok = torch.arange(c0 * ps, (c0 + n) * ps, dtype=torch.int64)
                slots = (blocks[tok // bs] * bs + tok % bs).to(dev.device, non_blocking=True)
                for li, layer, kv in layers:
                    keys = dev[:, li, 0].permute(0, 2, 1, 3).reshape(n * ps, g, d).to(kv.dtype)
                    values = dev[:, li, 1].permute(0, 2, 1, 3).reshape(n * ps, g, d).to(kv.dtype)
                    layer.impl.do_kv_cache_update(layer, keys.contiguous(), values.contiguous(), kv, slots)
                    if os.environ.get("IKV_CONNECTOR_DEBUG") and li == 0 and c0 == 0:   # read the keys back
                        kc, _ = kv.transpose(1, 2).split(layer.impl.head_size, dim=-1)
                        back = kc[slots // bs, slots % bs]
                        print(f"[ikv-connector] layer 0 readback max|diff| {float((back.float() - keys.float()).abs().max()):.3e}", flush=True)
            if os.environ.get("IKV_CONNECTOR_DEBUG"):
                print(f"[ikv-connector] req {ld.req_id}: {len(ld.pages)} pages, {len(layers)} layers", flush=True)
            self.loaded_tokens += len(ld.pages) * self._block_size
        if n_sync:
            torch.cuda.current_stream().synchronize()         # sync loads complete before the forward (and for timing)
        self.load_seconds += time.perf_counter() - t0
        if os.environ.get("IKV_CONNECTOR_TIMING"):
            print(f"[ikv-connector] loaded {sum(len(ld.pages) for ld in meta.loads)} pages in {1000 * (time.perf_counter() - t0):.1f} ms", flush=True)

    def _load_async(self, ld, st, layers, engine):
        _, src, scale = _PINNED[ld.store]
        dev = layers[0][2].device
        raw_dtype = src.dtype
        view_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(st.dtype, torch.float32)
        shape = tuple(src.shape[1:])
        _, g, ps, d = shape[1:]
        key = ("async", engine, shape, raw_dtype)
        if key not in self._gbuf:
            self._gbuf[key] = torch.empty((GCHUNK,) + shape, dtype=raw_dtype, device=dev)
        buf = self._gbuf[key]
        # one side stream per engine: a large draft load must not hold a small target load behind it (both engines of
        # a process share this object); the per-geometry staging buffer is per engine too (different page shapes)
        cs = self._async_streams.get(engine)
        if cs is None:
            cs = self._async_streams[engine] = torch.cuda.Stream(device=dev)
        blocks = torch.as_tensor(ld.block_ids, dtype=torch.int64)
        main = torch.cuda.current_stream(dev)
        with torch.cuda.stream(cs):
            cs.wait_stream(main)        # work already queued on the compute stream (e.g. on these blocks' last owner) first
            for c0 in range(0, len(ld.pages), GCHUNK):
                idx = ld.pages[c0:c0 + GCHUNK]
                n = len(idx)
                for first, length, off in _runs(idx):
                    buf[off:off + length].copy_(src[first:first + length], non_blocking=True)
                blk = blocks[c0:c0 + n].to(dev, non_blocking=True)
                for li, layer, kv in layers:
                    kv.view(kv.shape[0], g, ps, 2, d).index_copy_(0, blk, _layer_src(buf[:n], li, view_dtype, scale, kv.dtype))
            ev = torch.cuda.Event()
            ev.record(cs)
        self._inflight[ld.req_id] = (engine, ev)
        if os.environ.get("IKV_ASYNC_VERIFY"):        # debug: remember what to compare once the copy reports done
            self._verify[ld.req_id] = (ld, layers, g, ps, d, view_dtype)
        self.loaded_tokens += len(ld.pages) * self._block_size

    def get_finished(self, finished_req_ids):
        """Async loads of the engine that is stepping (both engines of a process share this worker-side object) whose
        copies have completed."""
        if not self._inflight and not self._watch:
            return None, None
        from vllm.forward_context import get_forward_context
        try:
            engine = id(get_forward_context().no_compile_layers)
        except Exception:
            return None, None
        for rid in finished_req_ids or ():
            self._watch.pop(rid, None)                # finished: its blocks may be reused from now on
        for rid, (e, info) in list(self._watch.items()):
            if e == engine:                           # still alive: its loaded blocks must be unchanged
                self._check_loaded(rid, *info)
        done = {rid for rid, (e, ev) in self._inflight.items() if e == engine and ev.query()}
        for rid in done:
            del self._inflight[rid]
            if rid in self._verify:
                info = self._verify.pop(rid)
                self._check_loaded(rid, *info)
                self._watch[rid] = (engine, info)
        return None, (done or None)

    def _check_loaded(self, rid, ld, layers, g, ps, d, view_dtype):
        """Debug (IKV_ASYNC_VERIFY=1): every loaded block equals the store's page, bit for bit, in every layer."""
        _, src, scale = _PINNED[ld.store]
        if scale is not None:
            return                                      # fp8 transfer copies are lossy by design
        dev = layers[0][2].device
        bad = 0
        blk = torch.as_tensor(ld.block_ids[:len(ld.pages)], dtype=torch.int64, device=dev)
        ref_all = src[torch.as_tensor(ld.pages)].to(dev)
        ref_all = ref_all.view(view_dtype) if ref_all.dtype == torch.int16 else ref_all
        for li, layer, kv in layers:
            got = kv.view(kv.shape[0], g, ps, 2, d).index_select(0, blk)
            ref = ref_all[:, li].permute(0, 2, 3, 1, 4).to(kv.dtype)
            bad += int((got != ref).any(dim=(1, 2, 3, 4)).sum())
        self.verify_checked = getattr(self, "verify_checked", 0) + 1
        if bad:
            self.verify_bad = getattr(self, "verify_bad", 0) + 1
            print(f"[ikv-connector] VERIFY FAILED {rid}: {bad} (page, layer) pairs differ", flush=True)

    @staticmethod
    def _fa_layout(layers, st):
        """True when every layer's cache is FlashAttention's [blocks, kv_heads, block_size, 2 * head_dim] for this store."""
        _, _, _, g, ps, d = st.pages.shape
        return all(type(layer.impl).__name__ == "FlashAttentionImpl" and kv.dim() == 4 and tuple(kv.shape[1:]) == (g, ps, 2 * d)
                   for _, layer, kv in layers)

    def _load_pinned(self, ld, st, layers, engine=None):
        """Pinned store -> GPU staging buffer (one DMA per contiguous run, side stream) -> per-layer scatter into vLLM's
        blocks on the compute stream; two staging buffers, so the DMA of chunk k + 1 overlaps the scatter of chunk k.
        engine set: an async load; DMA and scatter both run on the side stream (in order, so the buffers are reused
        safely) and a completion event is kept for get_finished."""
        if engine is not None:
            return self._load_async(ld, st, layers, engine)
        _, src, scale = _PINNED[ld.store]
        dev = layers[0][2].device
        raw_dtype = src.dtype
        view_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(st.dtype, torch.float32)
        shape = tuple(src.shape[1:])
        _, g, ps, d = shape[1:]
        key = (shape, raw_dtype)
        if key not in self._gbuf:
            self._gbuf[key] = [torch.empty((GCHUNK,) + shape, dtype=raw_dtype, device=dev) for _ in range(2)]
        bufs = self._gbuf[key]
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(device=dev)
        cs, main = self._copy_stream, torch.cuda.current_stream(dev)
        bs = self._block_size
        blocks = torch.as_tensor(ld.block_ids, dtype=torch.int64)
        for k, c0 in enumerate(range(0, len(ld.pages), GCHUNK)):
            idx = ld.pages[c0:c0 + GCHUNK]
            n, b = len(idx), k % 2
            with torch.cuda.stream(cs):
                if self._scatter_done[b] is not None:
                    cs.wait_event(self._scatter_done[b])        # the scatter that last read this buffer is done
                for first, length, off in _runs(idx):
                    bufs[b][off:off + length].copy_(src[first:first + length], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(cs)
            main.wait_event(ev)
            # page j of the load fills block j of the request; one copy kernel per layer: FlashAttention's cache is
            # [blocks, kv_heads, block_size, 2 * head_dim] (K then V in the last dim), our page is [2, kv_heads, 64, d]
            blk = blocks[c0:c0 + n].to(dev, non_blocking=True)
            for li, layer, kv in layers:
                kv.view(kv.shape[0], g, ps, 2, d).index_copy_(0, blk, _layer_src(bufs[b][:n], li, view_dtype, scale, kv.dtype))
            se = torch.cuda.Event()
            se.record(main)
            self._scatter_done[b] = se
        self.loaded_tokens += len(ld.pages) * bs

    def wait_for_layer_load(self, layer_name):
        return

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        """Save mode: copy the KV this step computed for a saving request's first n_save tokens out of vLLM's paged
        buffer into the request's page store (pages.npy, created by the driver, opened r+), for this layer."""
        meta = self._get_connector_metadata()
        if not isinstance(meta, IndexKVMetadata) or not meta.saves:
            return
        m = LAYER_RE.search(layer_name)
        if not m:
            return
        import numpy as np
        li, bs = int(m.group(1)), self._block_size
        hs = kv_layer.shape[-1] // 2
        kc, vc = kv_layer.transpose(1, 2).split(hs, dim=-1)     # as the FlashAttention backend views its cache
        for sv in meta.saves:
            pages = self._save_targets.get(sv.store)
            if pages is None:
                pages = self._save_targets[sv.store] = np.load(f"{sv.store}/pages.npy", mmap_mode="r+")
            ps = pages.shape[4]
            t = torch.arange(sv.t0, sv.t1)
            blk = torch.as_tensor(sv.block_ids, dtype=torch.int64)[t // bs].to(kv_layer.device)
            off = (t % bs).to(kv_layer.device)
            k = kc[blk, off].contiguous()                          # [n, kv_heads, head_dim]
            v = vc[blk, off].contiguous()
            raw = (lambda x: x.view(torch.int16)) if k.element_size() == 2 else (lambda x: x.float())
            pg, po = (t // ps).numpy(), (t % ps).numpy()
            pages[pg, li, 0, :, po, :] = raw(k).cpu().numpy()
            pages[pg, li, 1, :, po, :] = raw(v).cpu().numpy()

    def wait_for_save(self):
        return

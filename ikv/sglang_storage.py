"""IndexKVStorage: serve selected pages of an ikv page store to SGLang through its HiCache storage interface.

SGLang (0.5.23) hashes every page of a prompt into a chained key and, before computing a prefix, asks the storage
backend which keys exist, then copies those pages into its host KV pool and on to the GPU. A client registers, per
request, the keys of the compacted page sequence it will send (the selected pages' tokens, in order) and the store page
behind each key. On a fetch the backend reads the page and re-rotates its keys from their original position p to their
position c in the compacted sequence (stored keys hold RoPE(p) k and RoPE(c - p) RoPE(p) = RoPE(c)), so SGLang runs the
question at compact positions with no change to the engine. YaRN's attention factor is already inside the stored keys
and is not applied again (the rotation by c - p uses plain cos and sin).

Launch (server args): enable_hierarchical_cache, hicache_storage_backend="dynamic", hicache_mem_layout="layer_first",
hicache_storage_prefetch_policy="wait_complete", page_size=64, hicache_storage_backend_extra_config=json.dumps(
{"backend_name": "ikv", "module_path": "ikv.sglang_storage", "class_name": "IndexKVStorage", "interface_v1": 1,
 "registry": <jsonl path>, "model": <hf model id>, "yarn": <factor or 0>}).
Register (client): append {"key", "store", "page", "slot"} lines to the registry; keys come from
sglang.srt.mem_cache.utils.get_storage_hash_str(token_ids, None, page_size=page_size), one per page.
"""
import json
import threading

import torch
from sglang.srt.mem_cache.hicache_storage import HiCacheStorage

from ikv.rope_utils import rotate_keys, yarn_inv_freq


class IndexKVStorage(HiCacheStorage):
    def __init__(self, storage_config, kwargs=None):
        extra = storage_config.extra_config or {}
        self.registry = extra["registry"]
        self.inv_freq = yarn_inv_freq(extra["model"], float(extra.get("yarn", 0) or 0))
        self.map, self.stores, self._off = {}, {}, 0
        self._lock = threading.Lock()
        self.fetched_pages = 0
        self.threads = int(extra.get("threads", 8))
        self._src = {}
        self._bufs = {}
        self._fetch_lock = threading.Lock()
        self.gpu_rotate = bool(int(extra.get("gpu_rotate", 1))) and torch.cuda.is_available()
        self.gpu_chunk = int(extra.get("gpu_chunk", 16))
        if self.gpu_rotate:
            self.device = torch.device("cuda", torch.cuda.current_device())
            self.stream = torch.cuda.Stream(device=self.device)

    def register_mem_pool_host(self, mem_pool_host):
        super().register_mem_pool_host(mem_pool_host)
        self.page_size = mem_pool_host.page_size

    def _refresh(self):
        try:
            with open(self.registry) as f:
                f.seek(self._off)
                lines = f.readlines()
                self._off = f.tell()
        except FileNotFoundError:
            return
        for line in lines:
            if line.strip():
                r = json.loads(line)
                self.map[r["key"]] = (r["store"], int(r["page"]), int(r["slot"]))

    def _store(self, path):
        if path not in self.stores:
            from ikv.kvstore import Store
            self.stores[path] = Store(path)
        return self.stores[path]

    def _source(self, path, st):
        """The store's pages as a CPU tensor over the memmap (no copy), for a multi-threaded index_select."""
        if path not in self._src:
            import warnings
            import numpy as np
            a = np.asarray(st.pages)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")      # the memmap is read-only; nothing writes through this view
                self._src[path] = torch.from_numpy(a.view(np.int16) if a.dtype == np.uint16 else a)
        return self._src[path]

    def batch_exists(self, keys, extra_info=None):
        with self._lock:
            if any(k not in self.map for k in keys):
                self._refresh()
            n = 0
            for k in keys:
                if k not in self.map:
                    break
                n += 1
            return n

    def exists(self, key):
        return self.batch_exists([key]) == 1

    def batch_get_v1(self, keys, host_indices, extra_info=None):
        """One gather per store (multi-threaded index_select), keys re-rotated only for pages that move, values copied as
        stored, written into the host pool (layout layer_first: [2, layers, size, heads, dim]). With gpu_rotate (the
        default) the gathered pages go to the GPU in chunks of GPU_CHUNK pages on a side stream, the keys are rotated
        and the pages laid out there, and come back through a pinned buffer: the CPU float math was ~75% of the fetch."""
        import os
        import time
        import numpy as np
        t0 = time.perf_counter()
        tg = tr = 0.0
        ps, pool = self.page_size, self.mem_pool_host
        if self.threads:
            torch.set_num_threads(self.threads)
        entries = [self.map.get(k) for k in keys]
        out = [e is not None for e in entries]
        by_store = {}
        for i, e in enumerate(entries):
            if e is not None:
                by_store.setdefault(e[0], []).append(i)
        with self._fetch_lock:
            for path, items in by_store.items():
                st = self._store(path)
                src = self._source(path, st)
                bf = torch.bfloat16 if st.dtype == "bfloat16" else torch.float16
                step = self.gpu_chunk if self.gpu_rotate else len(items)
                for c0 in range(0, len(items), step):
                    part = items[c0:c0 + step]
                    ts = time.perf_counter()
                    gs = torch.as_tensor([entries[i][1] for i in part], dtype=torch.int64)
                    if self.gpu_rotate:
                        stage = self._pinned("in", (len(part),) + tuple(src.shape[1:]), src.dtype)
                        torch.index_select(src, 0, gs, out=stage)
                    else:
                        stage = torch.index_select(src, 0, gs)
                    tg += time.perf_counter() - ts
                    ts = time.perf_counter()
                    delta = torch.as_tensor([(entries[i][2] - entries[i][1]) * ps for i in part], dtype=torch.float64)
                    moved = (delta != 0).nonzero().flatten()
                    ang = delta[moved][:, None] * self.inv_freq.double()[None, :]           # [m, dim / 2], float64
                    cos = torch.cat([ang.cos(), ang.cos()], -1).float()[:, None, None, None, :]
                    sin = torch.cat([ang.sin(), ang.sin()], -1).float()[:, None, None, None, :]
                    slots = torch.cat([host_indices[i * ps:(i + 1) * ps] for i in part]).long()
                    if self.gpu_rotate:
                        with torch.cuda.stream(self.stream):
                            raw = stage.to(self.device, non_blocking=True)
                            kv = self._layout(raw.view(bf) if raw.dtype == torch.int16 else raw, moved.to(self.device),
                                              cos.to(self.device), sin.to(self.device))
                            host = self._pinned("out", tuple(kv.shape), kv.dtype)
                            host.copy_(kv, non_blocking=True)
                        self.stream.synchronize()
                    else:
                        host = self._layout(stage.view(bf) if stage.dtype == torch.int16 else stage, moved, cos, sin)
                    pool.kv_buffer.index_copy_(2, slots, host.to(pool.dtype))
                    tr += time.perf_counter() - ts
                self.fetched_pages += len(items)
        if os.environ.get("IKV_SGL_TIMING"):
            print(f"[ikv-sglang] batch_get_v1 {sum(out)} pages in {1000 * (time.perf_counter() - t0):.1f} ms "
                  f"(gather {1000 * tg:.1f}, rotate + layout + write {1000 * tr:.1f}, gpu {int(self.gpu_rotate)})", flush=True)
        return out

    @staticmethod
    def _layout(raw, moved, cos, sin):
        """[n, layers, 2, heads, ps, dim] pages -> [2, layers, n * ps, heads, dim], keys of the moved pages rotated by
        their position change (plain cos / sin: YaRN's attention factor is already inside the stored keys)."""
        k, v = raw[:, :, 0], raw[:, :, 1]                                       # [n, layers, heads, ps, dim]
        if len(moved):
            km = k[moved].float()
            h = km.shape[-1] // 2
            km = km * cos + torch.cat([-km[..., h:], km[..., :h]], -1) * sin
            k = k.clone()
            k[moved] = km.to(k.dtype)
        kv = torch.stack([k, v], 0)                                              # [2, n, layers, heads, ps, dim]
        return kv.permute(0, 2, 1, 4, 3, 5).reshape(2, kv.shape[2], kv.shape[1] * kv.shape[4], kv.shape[3], kv.shape[5])

    def _pinned(self, name, shape, dtype):
        """A reused pinned host buffer (grown when a larger one is needed), viewed at this shape."""
        n = 1
        for x in shape:
            n *= int(x)
        buf = self._bufs.get((name, dtype))
        if buf is None or buf.numel() < n:
            buf = torch.empty(n, dtype=dtype, pin_memory=True)
            self._bufs[(name, dtype)] = buf
        return buf[:n].view(shape)

    def batch_set_v1(self, keys, host_indices, extra_info=None):
        return [True] * len(keys)      # read-only store: SGLang's write-backs are accepted and dropped

    def get(self, key, target_location=None, target_sizes=None):
        return None

    def batch_get(self, keys, target_locations=None, target_sizes=None):
        return [None] * len(keys)

    def set(self, key, value=None, target_location=None, target_sizes=None):
        return True

    def batch_set(self, keys, values=None, target_locations=None, target_sizes=None):
        return True

    def clear(self):
        return None

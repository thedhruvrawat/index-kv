// Measured results used by the blog charts and the simulator's "measured points" panel.
// Every value is copied from the project's claim table. Ranges stay ranges ([low, high]).
// Nothing here is computed or rounded.
window.IKV_DATA = {
  kvKiBPerToken: { "0.5B": 12, "1.5B": 28, "3B": 36, "7B": 56, "14B": 192, "32B": 256 },
  context36K: { "7B": "1.9 GiB", "14B": "6.6 GiB", "32B": "8.8 GiB" },

  admission: {
    hw: "NVIDIA A30 24 GB, vLLM 0.30, Qwen2.5-Coder-7B, 24 requests over 24 contexts up to 48K tokens, 4.1 GiB KV pool in every mode",
    poolGiB: 4.1,
    whole: 2.1,
    pages: 15.5
  },

  positions: {
    hw: "RepoQA, 57 questions, 10% of pages, Qwen2.5-Coder-7B on an A30",
    rows: [
      { label: "True positions (RoPE offset)", v: 71.9 },
      { label: "Compact positions, keys re-rotated", v: 71.9 },
      { label: "Packed without re-rotation", v: 10.5 }
    ],
    full: 75.4
  },

  lca: {
    hw: "Long Code Arena project-level completion, 414 questions over 127 contexts, Qwen2.5-Coder-7B target on an A30, exact match of the first line",
    budgets: [5, 10, 20],
    full: 48.8,
    fixedOnly: 25.6,
    series: [
      { name: "1.5B draft, 8 tokens", cls: 1, v: [46.1, 47.6, 49.8] },
      { name: "Qwen3 embed + rerank 8B", cls: 2, v: [43.5, 44.9, 47.1] },
      { name: "BM25 pages", cls: 3, v: [40.1, 43.7, 47.1] },
      { name: "Random pages", cls: 4, v: [26.8, 28.3, 31.6] },
      { name: "LLMLingua-2", cls: 5, v: [24.4, 26.1, 27.3] }
    ]
  },

  agents: {
    hw: "160 cut points from 80 OpenHands trajectories (SWE-Hero dataset), 67 repositories, histories of 16-44K tokens, Qwen2.5-Coder-7B",
    budgets: [10, 20, 30, 50],
    series: [
      { name: "1.5B draft, 8 tokens", cls: 1, v: [37.5, 52.5, 56.9, 61.3] },
      { name: "Qwen3 embedding 8B", cls: 2, v: [10.6, 24.4, 29.4, 39.4] },
      { name: "BM25", cls: 3, v: [8.8, 17.5, 26.2, 39.4] },
      { name: "Observation masking", cls: 4, v: [0.0, 10.0, 26.2, 48.1] },
      { name: "Recency", cls: 5, v: [3.1, 8.8, 15.6, 30.0] }
    ]
  },

  a30: {
    hw: "NVIDIA A30 24 GB, vLLM 0.30, Qwen2.5-Coder-7B, 24 requests over 24 contexts up to 48K tokens, 4.1 GiB KV pool in every mode, page lists computed beforehand",
    rows: [
      { mode: "Selected pages (ours)", ttft: 0.137, burst: 4.00 },
      { mode: "vLLM native CPU offload, whole contexts", ttft: 0.259, burst: 1.68, note: "burst reused cached question blocks, which favours this baseline" },
      { mode: "Our whole-context load", ttft: 0.398, burst: null },
      { mode: "Same pages re-prefilled as text", ttft: 0.663, burst: 1.33 },
      { mode: "Recompute", ttft: 7.38, burst: 0.134 }
    ]
  },

  composed: {
    hw: "One NVIDIA A100-PCIE 40 GB. Qwen2.5-Coder-1.5B draft and the target in one process. Baseline is vLLM native CPU offload of whole contexts with the same device memory. Bursts of 22-24 requests, 3 repetitions",
    rows: [
      { target: "7B", pages: 10, ttftS: "0.386-0.404", ttftOffS: "0.283", burstS: "2.65-2.78", burstOffS: "2.09-2.10", ttft: [0.386, 0.404], ttftOff: [0.283, 0.283], ttftRatio: "0.70-0.73x (slower)", burst: [2.65, 2.78], burstOff: [2.09, 2.10], burstRatio: "1.27-1.33x" },
      { target: "14B AWQ", pages: 10, ttftS: "0.660", ttftOffS: "0.902", burstS: "1.36-1.37", burstOffS: "0.79", ttft: [0.660, 0.660], ttftOff: [0.902, 0.902], ttftRatio: "1.37x", burst: [1.36, 1.37], burstOff: [0.79, 0.79], burstRatio: "1.72x" },
      { target: "14B AWQ", pages: 20, ttftS: "0.747", ttftOffS: "0.902", burstS: "1.12-1.15", burstOffS: "0.79", ttft: [0.747, 0.747], ttftOff: [0.902, 0.902], ttftRatio: "1.21x", burst: [1.12, 1.15], burstOff: [0.79, 0.79], burstRatio: "1.43x" },
      { target: "32B AWQ", pages: 10, ttftS: "1.111", ttftOffS: "1.517", burstS: "0.753-0.756", burstOffS: "0.494-0.495", ttft: [1.111, 1.111], ttftOff: [1.517, 1.517], ttftRatio: "1.37x", burst: [0.753, 0.756], burstOff: [0.494, 0.495], burstRatio: "1.53x" },
      { target: "32B AWQ", pages: 20, ttftS: "1.203", ttftOffS: "1.517", burstS: "0.658-0.660", burstOffS: "0.494-0.495", ttft: [1.203, 1.203], ttftOff: [1.517, 1.517], ttftRatio: "1.26x", burst: [0.658, 0.660], burstOff: [0.494, 0.495], burstRatio: "1.33x" },
      { target: "Qwen3-32B AWQ", pages: 10, ttftS: "1.150", ttftOffS: "1.703", burstS: "0.698-0.708", burstOffS: "0.421", ttft: [1.150, 1.150], ttftOff: [1.703, 1.703], ttftRatio: "1.48x", burst: [0.698, 0.708], burstOff: [0.421, 0.421], burstRatio: "1.67x" },
      { target: "Qwen3-32B AWQ", pages: 20, ttftS: "1.269", ttftOffS: "1.703", burstS: "0.588-0.593", burstOffS: "0.421", ttft: [1.269, 1.269], ttftOff: [1.703, 1.703], ttftRatio: "1.34x", burst: [0.588, 0.593], burstOff: [0.421, 0.421], burstRatio: "1.40x" }
    ]
  },

  // Measured points shown next to the simulator.
  measured: [
    { hw: "A30, vLLM 0.30, 7B, 4.1 GiB pool, 24 requests", text: "Requests resident in the pool: selected pages 15.5 vs whole contexts 2.1." },
    { hw: "A30", text: "Pinned host-to-device copy 19.5-20.3 GB/s (pageable 18.5)." },
    { hw: "A30, vLLM 0.30, 7B, 24 requests", text: "Idle time to first token: selected pages 0.137 s, vLLM native offload 0.259 s, our whole-context load 0.398 s, recompute 7.38 s. Page lists computed in advance, so the selector's time is excluded." },
    { hw: "A30, vLLM 0.30, 7B, waves of 16 requests", text: "Selected pages 3.53 req/s vs offload 1.70 (2.1x; the offload burst reused cached question blocks, which favours it). At 2 concurrent requests offload's TTFT is lower (0.20 vs 0.25 s)." },
    { hw: "A30, 32B AWQ on 24 GB", text: "Whole contexts force half the weights to host memory: 399.7 ms/token, 3.20 s TTFT. Selected pages keep all weights on the GPU: 40.7 ms/token, 0.55 s." },
    { hw: "A30, 7B, 81 contexts up to 120K tokens, 4.8 GiB pool", text: "Pages serve all 232 requests. Whole-context modes admit 88 of 232. On those 88 (111 GiB of KV vs 56 GiB host buffers) pages take 0.43 s to first token, vLLM offload 18.4 s and SGLang host cache 30.0 s, because both recompute." },
    { hw: "A100 40 GB, composed draft + target", text: "At 7B and idle the composed system is slower than vLLM offload (0.386-0.404 vs 0.283 s). From 14B up it is faster at idle (1.21x to 1.48x) and in bursts (1.33x to 1.72x). Device memory matched within -474 to +782 MiB, no confidence interval on the ratios." }
  ]
};

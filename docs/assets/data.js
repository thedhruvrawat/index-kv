// Measured results used by the blog charts and the simulator's "measured points" panel.
// Every value is copied from the final report, "Everything Everywhere, Not All at Once:
// Index-Guided Selection over a Persistent KV Cache". Ranges stay ranges ([low, high]).
// Nothing here is computed or rounded.
window.IKV_DATA = {
  kvKiBPerToken: { "1.5B": 28, "3B": 36, "7B": 56, "14B": 192, "32B": 256 },
  context36K: { "7B": "1.9 GiB", "14B": "6.6 GiB", "32B": "8.8 GiB" },

  // Report Figure 1 and Table 1: ratios over vLLM CPU offloading, A100, selection included.
  speedup: [
    { label: "14B, 20%", em: "-2.4", ttft: "1.21", burst: "1.43" },
    { label: "32B, 20%", em: "-1.7", ttft: "1.26", burst: "1.33" },
    { label: "Qwen3-32B, 20%", em: "+2.1", ttft: "1.34", burst: "1.40" },
    { label: "14B, 10%", em: "-4.8*", ttft: "1.37", burst: "1.72" },
    { label: "32B, 10%", em: "-4.5*", ttft: "1.37", burst: "1.53" },
    { label: "Qwen3-32B, 10%", em: "+2.1", ttft: "1.48", burst: "1.67" }
  ],

  // Report Table 1.
  composed: {
    hw: "One 40 GB A100 PCIe, vLLM 0.30. Qwen2.5-Coder-1.5B draft and the target as two vLLM engines in one process, KV pools of 4.1 and 6.0 GiB. Baseline is vLLM CPU offloading with a GPU pool sized to Index-KV's measured peak device memory",
    rows: [
      { target: "14B", pages: 20, ttftS: "0.747", ttftOffS: "0.902", burstS: "1.12-1.15", burstOffS: "0.79", ttft: [0.747, 0.747], ttftOff: [0.902, 0.902], ttftRatio: "1.21x", burst: [1.12, 1.15], burstOff: [0.79, 0.79], burstRatio: "1.43x", em: "-2.4 [-5.6, +1.2]" },
      { target: "32B", pages: 20, ttftS: "1.203", ttftOffS: "1.517", burstS: "0.658-0.660", burstOffS: "0.494-0.495", ttft: [1.203, 1.203], ttftOff: [1.517, 1.517], ttftRatio: "1.26x", burst: [0.658, 0.660], burstOff: [0.494, 0.495], burstRatio: "1.33x", em: "-1.7 [-4.7, +1.7]" },
      { target: "Qwen3-32B", pages: 20, ttftS: "1.269", ttftOffS: "1.703", burstS: "0.588-0.593", burstOffS: "0.421", ttft: [1.269, 1.269], ttftOff: [1.703, 1.703], ttftRatio: "1.34x", burst: [0.588, 0.593], burstOff: [0.421, 0.421], burstRatio: "1.40x", em: "+2.1 [-2.2, +6.4]" },
      { target: "14B", pages: 10, ttftS: "0.660", ttftOffS: "0.902", burstS: "1.36-1.37", burstOffS: "0.79", ttft: [0.660, 0.660], ttftOff: [0.902, 0.902], ttftRatio: "1.37x", burst: [1.36, 1.37], burstOff: [0.79, 0.79], burstRatio: "1.72x", em: "-4.8 [-8.1, -1.1]" },
      { target: "32B", pages: 10, ttftS: "1.111", ttftOffS: "1.517", burstS: "0.753-0.756", burstOffS: "0.494-0.495", ttft: [1.111, 1.111], ttftOff: [1.517, 1.517], ttftRatio: "1.37x", burst: [0.753, 0.756], burstOff: [0.494, 0.495], burstRatio: "1.53x", em: "-4.5 [-8.1, -0.7]" },
      { target: "Qwen3-32B", pages: 10, ttftS: "1.150", ttftOffS: "1.703", burstS: "0.698-0.708", burstOffS: "0.421", ttft: [1.150, 1.150], ttftOff: [1.703, 1.703], ttftRatio: "1.48x", burst: [0.698, 0.708], burstOff: [0.421, 0.421], burstRatio: "1.67x", em: "+2.1 [-1.3, +5.4]" }
    ]
  },

  // Report Figure 2a.
  admission: {
    hw: "NVIDIA A30 24 GB, vLLM 0.30, Qwen2.5-Coder-7B, 24 Long Code Arena requests, 4.1 GiB KV pool",
    poolGiB: 4.1,
    whole: 2.1,
    pages: 15.5
  },

  // Report Figure 3b and Appendix B.
  reuse: {
    hw: "1,500 OpenHands trajectories from SWE-Hero, 468 repositories, 76.3M prefilled tokens",
    rows: [
      { label: "Within a run", v: 9.5 },
      { label: "Same repository, by position", v: 24.6 },
      { label: "Same repository, by content", v: 41.1 },
      { label: "Same issue (n=46)", v: 75.0 }
    ]
  },

  // Report Figure 4.
  diagnostic: {
    hw: "NarrativeQA, 209 questions, Llama-3.1-8B, A30, 10% budget",
    rows: [
      { label: "Fixed-region queries, min/max", v: 18.7, cls: 2 },
      { label: "Fixed-region queries, exact", v: 23.0, cls: 2 },
      { label: "Whole-context queries, min/max", v: 26.3, cls: 3 },
      { label: "Whole-context queries, exact", v: 31.6, cls: 3 },
      { label: "3B draft (pre-load)", v: 29.7, cls: 1 }
    ],
    full: 34.4
  },

  // Report Figure 7.
  positions: {
    hw: "RepoQA, 57 functions, 10% budget, Qwen2.5-Coder-7B on an A30",
    rows: [
      { label: "Original positions (vLLM)", v: 71.9 },
      { label: "Compact, re-rotated (SGLang)", v: 71.9 },
      { label: "Packed, not re-rotated", v: 10.5 }
    ],
    full: 75.4
  },

  // Report Figure 9 and Table 2.
  lca: {
    hw: "Long Code Arena, 414 questions over 127 repository contexts, Qwen2.5-Coder-7B on an A30, next-line exact match",
    budgets: [5, 10, 20],
    full: 48.8,
    series: [
      { name: "1.5B draft, 8 tokens", cls: 1, v: [46.1, 47.6, 49.8] },
      { name: "SnapKV pages (resident)", cls: 5, v: [47.8, 49.5, 49.3] },
      { name: "Embedding + reranker", cls: 2, v: [43.5, 44.9, 47.1] },
      { name: "BM25 pages", cls: 3, v: [40.1, 43.7, 47.1] },
      { name: "Random pages", cls: 4, v: [26.8, 28.3, 31.6] }
    ]
  },

  // Report Figure 10a and Table 4 (the draft generates eight tokens at 7B).
  agents: {
    hw: "160 steps from 80 OpenHands trajectories, 67 repositories, histories of 16K-44K tokens, Qwen2.5-Coder-7B on an A30",
    budgets: [10, 20, 30, 50],
    series: [
      { name: "1.5B draft", cls: 1, v: [37.5, 52.5, 56.9, 61.3] },
      { name: "SnapKV pages (resident)", cls: 5, v: [33.8, 50.0, 59.4, 65.6] },
      { name: "Qwen3 embedding", cls: 2, v: [10.6, 24.4, 29.4, 39.4] },
      { name: "BM25 pages", cls: 3, v: [8.8, 17.5, 26.2, 39.4] },
      { name: "Recency", cls: 4, v: [3.1, 8.8, 15.6, 30.0] }
    ]
  },

  // Report Table 8, vLLM 7B rows.
  a30: {
    hw: "NVIDIA A30 24 GB, vLLM 0.30, Qwen2.5-Coder-7B, 24 Long Code Arena requests, 4.1 GiB KV pool in every mode, page lists precomputed",
    rows: [
      { mode: "Index-KV pages, 10%", ttft: "0.137", burst: "4.00", resident: "15.5" },
      { mode: "vLLM CPU offload", ttft: "0.259", burst: "1.68", resident: "2.1" },
      { mode: "Our whole-context load", ttft: "0.398", burst: "1.07", resident: "2.1" },
      { mode: "Pages as text", ttft: "0.663", burst: "1.33", resident: "15.5" },
      { mode: "Recompute", ttft: "7.383", burst: "0.13", resident: "2.1" }
    ]
  },

  // Report Figure 16 and Table 10.
  beyond: {
    hw: "88 Long Code Arena requests in round-robin order, Qwen2.5-Coder-7B, A30, 4.8 GiB pool, selection excluded",
    rows: [
      { label: "vLLM, Index-KV pages", v: 0.43, vs: "0.43 s", cls: 1 },
      { label: "SGLang, Index-KV pages", v: 0.56, vs: "0.56 s", cls: 1 },
      { label: "vLLM, pages as text", v: 1.27, vs: "1.27 s", cls: 3 },
      { label: "vLLM, our whole-context load", v: 1.81, vs: "1.81 s", cls: 3 },
      { label: "vLLM CPU offload", v: 18.4, vs: "18.4 s", cls: 2 },
      { label: "SGLang host tier", v: 30.0, vs: "30.0 s", cls: 2 }
    ]
  },

  // Measured points shown next to the simulator.
  measured: [
    { hw: "A100 40 GB, vLLM 0.30, Qwen2.5-Coder-14B, Qwen2.5-Coder-32B and Qwen3-32B targets, 1.5B draft, selection included", text: "At a 20% budget, median idle TTFT falls by 17-25% and burst throughput rises by 33-43% over vLLM CPU offloading at comparable GPU memory. Exact match changes by -2.4 to +2.1 points on 291 questions, none significant." },
    { hw: "A100 40 GB, same setup", text: "The draft takes 0.28-0.32 s. Page selection takes 5-6 ms. The target then takes 0.37-0.45 s at 14B and 0.84-0.99 s at 32B." },
    { hw: "A30, vLLM 0.30, 7B, 4.1 GiB pool, 24 requests", text: "Requests resident in the pool: 15.5 selected views vs 2.1 full contexts." },
    { hw: "A30", text: "Host-to-device copies reach 19.5-20.3 GB/s from pinned memory and 18.5 GB/s from pageable memory." },
    { hw: "A30, vLLM 0.30, 7B, page lists precomputed", text: "Median idle TTFT 0.137 s vs 0.259 s for vLLM CPU offloading. Burst throughput 4.00 vs 1.68 requests/s." },
    { hw: "A30, vLLM 0.30, 7B, waves of c requests", text: "Offloading levels off near 1.7 requests/s once two full contexts fill the pool. At c=16 selected pages sustain 3.53 requests/s (2.1x), with median TTFT 1.46 s vs 3.17 s." },
    { hw: "A30, Qwen2.5-Coder-32B-AWQ on 24 GB", text: "Full contexts need half the weights offloaded: 399.7 ms per token. Selected pages with resident weights: 40.7 ms per token (9.8x)." },
    { hw: "A30, 7B, 88 requests, 111 GiB of KV vs 56 GiB host buffers", text: "Median idle TTFT falls from 18.4 to 0.43 s in vLLM and from 30.0 to 0.56 s in SGLang (43x and 54x). Selection excluded." }
  ]
};

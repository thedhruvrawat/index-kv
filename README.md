# Index-KV: index-guided selection over a persistent KV cache

Code for *Everything Everywhere, Not All at Once: Index-Guided Selection over a Persistent KV Cache*,
by Dhruv Rawat, Donna Pham, Toby Buckfire and Hongkwon Kim (University of Michigan).

Project site: https://thedhruvrawat.github.io/index-kv/

## What this is

Coding agents and code assistants send many requests over the same long context: a repository, or an agent's own
history. Serving engines either keep that context's whole KV cache on the GPU, recompute it, or reload all of it from
host memory for every request. We prefill each context **once** into a page store on host memory or NVMe. Per request,
a selector picks the pages that matter **before the model runs**. The engine loads only those pages, with their
original positions, and computes only the question.

```
 offline, once per context                           online, per request
 ─────────────────────────                           ─────────────────────────────────────────────────────────
 context (repo / agent history)                      question ──► selector ──► page list
        │                                                          │  1.5B draft: reads its own stored cache,
        ▼                                                          │  generates 8 tokens, ranks pages by attention
 prefill (HF e0 or vLLM e0v)                                       │  (or BM25 / embeddings / symbol index)
        │                                                          ▼
        ▼                                            loader (vLLM KV connector or SGLang HiCache backend)
 page store: 64-token pages = vLLM blocks,                copies fixed region + selected pages into the
 keys keep RoPE of their original positions  ──────────►  engine's paged KV cache, question at its true position
 (pages.npy + layout.json + meta.json)                                     │
                                                                           ▼
                                                         target model computes only the question and the answer
```

The **fixed region** is the prompt prefix, the first context page and the last 512 context tokens (about 2% of a
36K-token context). A **budget** b is the share of the remaining context pages that is loaded (5%, 10%, 20%, ...).

Headline result (Long Code Arena, one 40 GB A100, section 7 below): at a 20% budget, with a 1.5B draft that generates
eight tokens, median idle time to first token is 17-25% lower and burst throughput 33-43% higher than vLLM CPU offloading
of whole contexts at comparable GPU memory, for Qwen2.5-Coder-14B, Qwen2.5-Coder-32B and Qwen3-32B targets. These
timings include selection. On 291 questions, exact match changes by -2.4 to +2.1 points, none significantly.

## Repository layout

```
ikv/                  library
  pages.py            page-aligned prompt layout (prefix | context | question), char -> token -> page maps
  kvstore.py          page store I/O, prefill, sparse-cache assembly, YaRN (IKV_YARN), RoPE re-rotation
  decode.py probe.py  greedy decoding at explicit positions; attention probes (per-page attention mass)
  select.py           budgets, fixed region, page orders, coverage
  routers.py          BM25 / embedding retrieval over pages and over index entries
  code_index.py       tree-sitter symbol index (functions, methods, classes with exact spans)
  snapkv.py quest.py  resident baselines (SnapKV, Quest) reimplemented for HF transformers
  keysum.py coderefs.py influence.py   further experimental selectors and diagnostics used by e3 and e7
  vllm_connector.py   IndexKVConnector: loads selected pages into vLLM 0.30's paged cache (also the e0v store writer)
  vllm_rope_offset.py puts the question at its true position after the loaded pages
  vllm_page_scores.py the draft's per-page attention mass computed inside vLLM (for the composed system)
  sglang_storage.py   HiCache storage backend for SGLang 0.5.23 (no engine change)
  clean.py provenance.py sentences.py score.py data.py   text utilities, metrics, dataset layout
experiments/          one script per experiment
  e0_prefill.py       build page stores with HF transformers        e0v_vllm_prefill.py  build them with vLLM (AWQ models)
  e7_scores.py        draft page orders                             e3_fidelity.py       quality per selector and budget
  e4_text_vs_kv.py    same pages as text vs as KV; LLMLingua-2      e5_serving.py        HF-level load/decode microbenchmarks
  e8_vllm_serving.py  vLLM serving modes                            e9_sglang_serving.py SGLang serving modes
  e11_composed.py     draft + target in one process, end to end     vllm_check.py        HF vs vLLM token-for-token check
  e2_coverage.py      selector coverage of gold spans, no model     report.py            clustered bootstrap CIs
  judge_local.py      local answer-equivalence judge for NarrativeQA answers (optional calibration against your verdicts)
scripts/              importers (import_lca, import_repoqa, import_agent, import_narrativeqa), analyses (analyze_*,
                      paired_runs, compare_stores, agent_reread), helpers (embed_orders, longlingua_compress, ...)
scripts/repro/        numbered reproduction scripts (this README walks through them)
tests/                unit and mechanics tests (tiny random-weight model)
```

## Requirements

- Linux with Python 3.12 and [uv](https://docs.astral.sh/uv/). Nothing is compiled from this repository: it is Python
  plus the PyTorch, vLLM and SGLang wheels.
- For the GPU results, one NVIDIA GPU. We measured quality and the target-path serving runs on one **A30 24 GB**
  (2x EPYC 7302, 128 GB RAM, 1.6 TB NVMe) and the composed draft+target runs on one **A100-PCIE 40 GB**.
  Software as measured on the A30, per environment: `.venv` torch 2.14.1 (CUDA 13.2 wheels) with transformers 5.22.1;
  `.venv-vllm` vLLM 0.30.0 with torch 2.13.0 (CUDA 13.2); `.venv-sglang` SGLang 0.5.23 with torch 2.14.1+cu132. For the
  A100 runs only vllm==0.30.0 is recorded.
- Models: every repro script passes `--model` explicitly, and every model it uses is public. (Some experiment
  scripts default to a gated Llama checkpoint when `--model` is omitted; the repro scripts never rely on that.)
- Disk: KV stores are large. 56 KiB per token for the 7B in bf16, so a 36K-token context is 1.9 GiB. Each step's
  header gives its disk, host RAM, `/dev/shm` and GPU needs. Put the run directory on a big NVMe: `export R=/nvme/ikv-runs`.
- Every model and dataset is public: Qwen2.5-Coder 0.5B / 1.5B / 3B / 7B / 14B-AWQ / 32B-AWQ, Qwen3-32B-AWQ,
  Qwen3-Embedding / Reranker, LLMLingua-2; for prose Llama-3.1-8B-Instruct and Llama-3.2-3B-Instruct (the public
  `unsloth/` copies), Qwen2.5-7B-Instruct (judge) and Qwen2.5-1.5B-Instruct (LongLLMLingua's compressor); Long Code Arena
  (Apache-2.0), RepoQA, SWE-Hero OpenHands trajectories (CC BY 4.0), NarrativeQA (`deepmind/narrativeqa`, Apache-2.0).

### Per-step needs

From the script headers. Hours are GPU-hours on the measured GPU; disk is what the step adds (stores can be deleted
after their step).

| step | GPU (as measured) | host RAM | disk | /dev/shm | hours |
|---|---|---|---|---|---|
| 01 data | none | 8 GB | 10 GB | not used | ~1 (CPU) |
| 02 stores | >= 24 GB (A30) | 64 GB | ~640 GB | not used | ~4 |
| 03 draft orders | >= 24 GB (A30) | 32 GB | MB (`EXTRA=1`: +70 GB) | not used | 1-2 (+2) |
| 04 LCA quality | >= 24 GB (A30) | 64 GB | ~1 GB | not used | 20-25 |
| 05 agent replay | >= 24 GB (A30) | 64 GB | ~195 GB | not used | 6-8 |
| 06 RepoQA | >= 24 GB (A30) | 64 GB | ~155 GB | not used | 20-25 |
| 07 vLLM serving | >= 24 GB (A30) | 96 GB | MB | >= 56 GiB | ~4 |
| 08 SGLang serving | >= 24 GB (A30) | 96 GB | MB | not checked | ~3 |
| 09 beyond memory | >= 24 GB (A30) | 128 GB | ~580 GB | >= 56 GiB | ~10 |
| 10 larger targets | 24 GB (A30) | 96 GB | ~220 + 205 + 390 GB, one set at a time | >= 56 GiB | ~8 |
| 11 composed | A100 40 GB (composed peaks 27-38 GiB do not fit 24 GB) | pinned stores + offload buffer | ~250 GB | >= 100 GiB (32B) | ~10 |
| 12 quality at scale | A100 40 GB (as measured) | 64 GB | ~150 GB at a time | not used | ~12 |
| 13 prose (NarrativeQA) | >= 24 GB (A30) | 64 GB | ~85 GB | not used | 10-12 |
| 14 agent re-read | none | ~7 GB | < 1 GB | not used | 1-2 (CPU) |
| 15 larger-target quality | 24 GB (A30) | 96 GB | ~220 + 205 GB, shared with 10 | >= 48 GiB | ~10 |
| 16 split process, prefix caching | A100 40 GB | pinned stores | uses 11's stores | not used | ~2 |
| 17 store-writer check | >= 24 GB (A30) | 32 GB | ~10 GB | not used | < 1 |

## Install

```bash
bash scripts/repro/00_install.sh          # .venv (HF), .venv-vllm (vLLM 0.30.0), .venv-sglang (SGLang 0.5.23)
CPU=1 bash scripts/repro/00_install.sh    # CPU only: .venv with CPU torch, enough for the tests and the smoke test
```

Three environments are needed because vLLM and SGLang pin their own torch. `scripts/repro/env.sh` sets what every run
needs: `IKV_YARN=4` (YaRN x4 over Qwen2.5's 32K window), and for vLLM `VLLM_ENABLE_V1_MULTIPROCESSING=0`,
`VLLM_USE_V2_MODEL_RUNNER=0` (the connector and the RoPE-offset plugin run in-process) and
`VLLM_USE_FLASHINFER_SAMPLER=0` (FlashInfer would JIT-compile its sampler with nvcc).

## Quick check on a CPU (about 30 minutes, no GPU)

```bash
.venv/bin/python scripts/make_tiny_model.py           # random-weight tiny Llama for the mechanics tests
.venv/bin/python -m pytest -q tests                   # 11 tests
bash scripts/repro/smoke_cpu.sh                       # import -> prefill -> draft orders -> sparse arms -> report
```

The smoke test runs Qwen2.5-Coder-0.5B as target and as its own draft on the two smallest Long Code Arena contexts
(about 15K tokens each), one question each. It writes `runs/smoke/analysis/smoke_em_report.txt`. Its numbers mean
nothing; it shows that every stage runs.

## Reproducing the results

Run the steps in order (`R` defaults to `./runs`). Each script lists its inputs, outputs and resource needs in its
header. "Measured" below is the value in the paper, from the hardware named. Exact match (EM) is the share of
questions whose first generated code line equals the reference line. Intervals are 95% bootstrap intervals clustered
by repository; "ns" means the interval includes zero.

### 1. Data and stores

```bash
bash scripts/repro/01_data.sh             # data/lca, data/lca_large, data/repoqa, data/agent  (CPU, ~1 h)
bash scripts/repro/02_stores.sh           # 7B, 1.5B and 3B page stores for LCA (A30, ~4 h, ~640 GB)
bash scripts/repro/03_draft_orders.sh     # 1.5B draft 8-token orders, 3B draft 48-token orders (EXTRA=1: ablations)
```

`01` should print `598 questions, 168 contexts, 415 inproject` for `data/lca`. Contexts longer than 90K tokens are
skipped by the stores, which leaves 414 inproject questions over 127 contexts from 63 repositories. The prose data
(`data/narrativeqa`) is imported by step 13 and the agent re-read analysis (14) streams its own data.

### 2. Quality on code completion (Long Code Arena, 7B, A30)

```bash
bash scripts/repro/04_lca_quality.sh      # -> runs/analysis/lca_em_report.txt
```

Measured on 414 questions, EM at 5 / 10 / 20% of the pages:

| selector | 5% | 10% | 20% |
|---|---|---|---|
| whole context (full cache) | 48.8 | 48.8 | 48.8 |
| 1.5B draft, 8 generated tokens | 46.1 | 47.6 | 49.8 |
| 1.5B draft, 16 generated tokens (`EXTRA=1`) | 44.4 | 46.6 | 48.1 |
| 1.5B draft, 48 generated tokens (`EXTRA=1`) | 43.5 | 47.3 | 49.0 |
| 3B draft, 48 generated tokens | 46.1 | 47.1 | 49.0 |
| Qwen3-Embedding-8B + Qwen3-Reranker-8B | 43.5 | 44.9 | 47.1 |
| Qwen3-Embedding-8B pages | 42.3 | 44.9 | 47.1 |
| Qwen3-Embedding-0.6B pages | 41.9 | 43.6 | 46.0 |
| bge-small pages | 35.5 | 39.9 | 44.2 |
| symbol index, Qwen3-Embedding-0.6B | 43.8 | 45.0 | 46.7 |
| symbol index, bge-small | 39.6 | 41.5 | 45.4 |
| symbol index, BM25 | 40.6 | 45.4 | 45.4 |
| BM25 over pages | 40.1 | 43.7 | 47.1 |
| LLMLingua-2 at the same token budget | 24.4 | 26.1 | 27.3 |
| random pages | 26.8 | 28.3 | 31.6 |
| resident reference: SnapKV scores summed per page | 47.8 | 49.5 | 49.3 |
| resident reference: SnapKV tokens | 48.6 | 49.5 | 49.5 |
| resident reference: Quest | 44.4 | 47.1 | 48.6 |

The fixed region alone scores 25.6. At 10% the 8-token draft is 1.2 points below the full cache (-1.2 [-3.8, +1.6], ns).
Paired differences (Table 3 of the report) are in `lca_em_report.txt`: for example the 3B draft minus SnapKV pages at
10% is -2.4 [-4.5, -0.2], and the embedding + reranker minus full at 10% is -3.9 [-6.5, -1.2].
The draft orders here were computed in HF transformers. SnapKV pages and Quest need the whole target cache on the
GPU, so they are not pre-load selectors. They tie or beat the draft, and mark the bound a pre-load selector aims for.
Eight generated tokens are enough (03 and 04 with `EXTRA=1`): 8 versus 48 tokens differ by +0.2 at 10% (ns); at 10%, 48 tokens give 47.3 with the 1.5B draft and
47.1 with the 3B draft, and 8 tokens from the 1.5B give 47.6 (Figure 13).

**Choosing a budget.** On a second set of 291 questions (contexts <= 40K, 53 repositories), with the draft scored
inside vLLM (`12_quality_scale.sh`, A100), a 20% budget changes EM from 52.6 to 50.2 at 14B and from 45.7 to 44.0 at
32B, and Qwen3-32B gains 2.1 points. None of the three differences is significant. A 10% budget costs the two
Qwen2.5-Coder targets 4.5-4.8 points (significant), so the serving headline uses 20%.

### 3. Agent replay (SWE-Hero OpenHands histories, 7B, A30)

```bash
bash scripts/repro/05_agent.sh            # -> runs/analysis/agent_report.txt
```

There are 160 cut points from 80 trajectories (67 repositories, histories of 16K-44K tokens). The metric asks
whether the 7B's next tool call (tool + command + path) from the selected pages equals its call from the whole
history. Measured, at 10 / 20 / 30 / 50% of the history:

| selector | 10% | 20% | 30% | 50% |
|---|---|---|---|---|
| 1.5B draft, 8 tokens | 37.5 | 52.5 | 56.9 | 61.3 |
| 1.5B draft, 96 tokens | 38.8 | 47.5 | 58.1 | 65.0 |
| Qwen3-Embedding-8B pages | 10.6 | 24.4 | 29.4 | 39.4 |
| + Qwen3-Reranker-8B | 6.2 | 21.9 | 30.0 | 39.4 |
| Qwen3-Embedding-0.6B pages | 6.2 | 20.0 | 26.2 | 39.4 |
| BM25 (last two messages) | 8.8 | 17.5 | 26.2 | 39.4 |
| recency (newest pages) | 3.1 | 8.8 | 15.6 | 30.0 |
| observation masking | 0.0 | 10.0 | 26.2 | 48.1 |
| random pages | 1.9 | 13.1 | 22.5 | 31.2 |
| resident reference: SnapKV pages | 33.8 | 50.0 | 59.4 | 65.6 |

First-token KL at 20% is in the report's last column: 0.015 for the 8-token draft, 0.027 at 96 tokens, 0.010 for
SnapKV pages, 0.133 for BM25 and 0.166 for recency.

With a 14B target (`10_larger_targets.sh`, 103 cut points <= 38K, 96-token draft), the draft scores 39.8 / 57.3 / 64.1
at 10 / 20 / 30%, against 10.7 / 27.2 / 30.1 for BM25, 4.9 / 13.6 / 25.2 for recency and 0.0 / 6.8 / 27.2 for
observation masking. Caveats: this is fidelity to the model's own whole-history
decision for one step, not task success. At 30% the action still changes in more than 40% of cases at 7B (36% at
14B). SnapKV pages need the whole target cache resident.

### 4. RepoQA (needle functions, 7B, A30)

```bash
bash scripts/repro/06_repoqa.sh           # -> runs/analysis/code_report.txt
```

The task is to reproduce a described function verbatim (pass at similarity >= 0.8), with 444 questions over 46
repositories. Measured (Table 6; "-" was not run):

| selector | 2% | 5% | 10% | 20% |
|---|---|---|---|---|
| whole context | 61.3 | 61.3 | 61.3 | 61.3 |
| symbol index, Qwen3-Embedding-0.6B | - | 65.8 | 66.2 | - |
| symbol index, bge-small | 52.3 | 60.1 | 61.3 | 63.3 |
| Qwen3-Embedding-0.6B pages | - | 60.8 | 61.7 | - |
| bge-small pages | - | - | 54.7 | 58.3 |
| 3B draft attention | 50.0 | 59.7 | 60.8 | 61.5 |
| SnapKV pages (223 q, shards 0-3) | - | 58.3 | 56.1 | - |
| SnapKV tokens | 43.0 | 50.2 | 56.1 | 60.8 |
| Quest | - | - | 49.5 | 60.4 |
| BM25 over pages | 35.8 | 46.8 | 52.9 | 57.0 |
| gold pages only | - | - | 52.0 | 52.0 |
| random pages | - | - | 9.7 | 16.0 |

- At 10%, the tree-sitter symbol index searched with Qwen3-Embedding-0.6B scores 66.2, against 61.3 for the full cache
  (+5.0 [+0.2, +9.4], significant).
- Whole pages beat per-head tokens (RepoQA, 7B, 5% budget, 223 questions). SnapKV scores summed per page beat per-head
  SnapKV by +11.2 [+4.4, +18.6] (shards 0-3).
- Positions (57 questions, 10%). True positions score 71.9 and compact positions with re-rotated keys 71.9: no difference
  detected on 57 questions (equivalence is not shown).
  Packing without re-rotation scores 10.5. The full cache scores 75.4.

### 5. Serving the target path in vLLM and SGLang (7B, A30)

```bash
bash scripts/repro/07_vllm_serving.sh     # -> runs/e8_off_eq/e8_report.txt, runs/e8_sweep2/, runs/e8_kvtext_b10/
bash scripts/repro/08_sglang_serving.sh   # -> runs/e9_hc/e8_report.txt
```

These runs use page lists computed in advance (the selector's time is not included). There are 24 requests over 24
contexts <= 48K tokens, and every engine gets the same 4.1 GiB GPU KV pool. Measured:

| mode | idle TTFT p50 | burst (24 at once) | decode |
|---|---|---|---|
| our pages (10%) | 0.137 s | 4.00 req/s | 19.2 ms/token |
| vLLM native CPU offload, whole contexts | 0.259 s | 1.68 req/s | 21.3 ms/token |
| our full load | 0.398 s | 1.07 req/s | 21.1 ms/token |
| same pages re-prefilled as text | 0.663 s | 1.33 req/s | 19.0 ms/token |
| recompute | 7.38 s | 0.13 req/s | 21.2 ms/token |

The pool holds 15.5 of our requests at once, against 2.1 whole contexts. In concurrency waves at c = 16, our pages
serve 3.53 req/s against 1.70 for offload (TTFT p50 1.46 vs 3.17 s). At c = 2, offload's TTFT is lower (0.20 vs 0.25 s).
Every wave is in `R/e8_sweep2/sweep_summary.jsonl` (Table 9). `R/analysis/pcie_bw.json` holds the host-to-device bandwidth
(measured on the A30 machine: 19.5-20.3 GB/s pinned, 18.5 GB/s pageable).
For quality, KV pages and the same pages as text tie (3B-draft pages, vLLM; LCA, 351 questions, 10%: KV 48.4,
text 47.0, +1.4 ns).

In SGLang 0.5.23 with no engine change, against SGLang's own host-memory tier, idle TTFT is 0.203 vs 0.276 s, burst
throughput is 2.92 vs 0.90 req/s, and decode is 20.4 vs 30.9 ms/token. Our whole-context load through the same interface
gives 0.958 s and 0.14 req/s, and recompute 11.05 s and 0.09 req/s.

### 6. Larger targets and contexts beyond memory (A30)

```bash
bash scripts/repro/09_beyond_memory.sh    # -> runs/analysis/lcalarge_em_report.txt, runs/e8_large2/, runs/e9_large2/
bash scripts/repro/10_larger_targets.sh   # -> runs/e8_14b_off/, runs/e8_32b_off/, runs/analysis/agent14b_report.txt
bash scripts/repro/15_larger_quality.sh   # -> runs/e8_14b/paired_em.txt, runs/analysis/lca14b_selectors.txt, runs/e8_32b/, runs/e8_32b_off8/
bash scripts/repro/17_store_check.sh      # -> runs/store_check/compare.txt (vLLM-written vs HF-written stores)
```

Measured:
- **14B AWQ** (9.0 GiB pool, 10 contexts). Idle TTFT is 0.193 s for our pages vs 0.413 s for vLLM offload, and burst
  throughput is 3.73 vs 1.22 req/s (offload burst caveat above). Our whole-context load gives 0.523 s and 0.88 req/s,
  recompute 11.36 s and 0.08 req/s.
- **Larger-target quality** (`15`, 10%, offline orders). 14B on 152 questions (contexts <= 32K): whole context 53.9,
  1.5B draft 52.0 (-2.0 [-6.1, +2.0]), Qwen3-Embedding-8B + reranker 50.7 (-3.3 [-8.1, +2.1]), BM25 pages 43.4
  (-10.5 [-15.7, -5.2]), pages as text -3.3 [-6.9, +0.0]; our full load gives the same answers as recompute (+0.0).
  32B on 109 questions (contexts <= 28K): whole context 44.0, our pages 40.4 (-3.7 [-9.1, +1.8]), pages as text -1.8
  [-7.5, +3.3].
- **Store writers** (`17`). On every 4th layer of three 7B contexts, the minimum page cosine between vLLM-written and
  HF-written stores is 0.988-0.995 for keys and 0.908-0.937 for values.
- **32B AWQ on 24 GB.** This comparison pairs different weight placements, on purpose: whole contexts only fit when
  half the weights move to host memory, while selected pages leave room for every weight on the GPU. Whole contexts: 399.7 ms/token, 3.20 s TTFT,
  0.083 req/s. Selected pages keep every weight on the GPU: 40.7 ms/token, 0.55 s, 1.05 req/s (9.8x faster decode).
  vLLM's own KV offload with half the weights offloaded (8 contexts, `15`): 2.07 s, 399.2 ms/token, 0.11 req/s.
- **Beyond host memory** (large split, contexts <= 120K, 4.8 GiB pool). Our pages serve all 232 requests at
  0.48 s TTFT and 2.19 req/s. Whole-context modes admit only the 88 requests whose context fits the GPU. On those 88
  the whole-context KV is 111 GiB against 56 GiB host buffers, in round-robin order. Idle TTFT is 0.43 s for our pages,
  18.4 s for vLLM offload and 30.0 s for the SGLang host cache (both fall back to recompute), and 1.81 s for our
  whole-context load from the same NVMe store (4.2x). Our pages in SGLang take 0.56 s, so the speedups over each
  engine's host tier are 43x (vLLM) and 54x (SGLang). Pages as text take 1.27 s. EM on those 88: our pages 58.0, text
  54.5, full load 56.8, vLLM offload 56.8, SGLang pages 56.8, SGLang host tier 55.7. The script prints these
  88-request numbers at the end.
- Quality on the large split (237 questions, 80 contexts): full 45.6, 1.5B draft 45.6 at 10%. Keeping the newest 10%
  (recency) loses 13.8 points on contexts over 97K tokens (`R/analysis/lcalarge_by_length.txt`).

### 7. The composed system, end to end (A100 40 GB)

```bash
bash scripts/repro/11_composed.sh         # -> runs/e11_summary.txt and runs/e11_<target>/
bash scripts/repro/12_quality_scale.sh    # -> runs/draftlen/report.txt, runs/q14/, runs/q32/, runs/qq3/ (the budget choice in section 2)
bash scripts/repro/16_split_apc.sh        # -> runs/e11_32b/split_b{10,20}/, runs/e11_32b/apc_grouped/
```

`11` needs `runs/e8_off_eq/serving.jsonl` from step 07 (it defines the 7B request set) and the HF draft orders from 03.
The draft (Qwen2.5-Coder-1.5B) and the target run in one process on one GPU. The draft scores pages by its own
attention inside vLLM while it generates 8 tokens; nothing is precomputed. The baseline is vLLM native CPU offload
of whole contexts with the same device memory (its pool is sized from the composed run's measured peak). Its bursts
run in fresh engines, so its questions are new. Each burst is repeated 3 times. Measured:

| target | pages | idle TTFT p50, composed / offload | burst req/s, composed / offload |
|---|---|---|---|
| 14B AWQ | 10% | 0.660 / 0.902 s (1.37x) | 1.36-1.37 / 0.79 (1.72x) |
| 14B AWQ | 20% | 0.747 / 0.902 s (1.21x) | 1.12-1.15 / 0.79 (1.43x) |
| 32B AWQ | 10% | 1.111 / 1.517 s (1.37x) | 0.753-0.756 / 0.494-0.495 (1.53x) |
| 32B AWQ | 20% | 1.203 / 1.517 s (1.26x) | 0.658-0.660 / 0.494-0.495 (1.33x) |
| Qwen3-32B AWQ | 10% | 1.150 / 1.703 s (1.48x) | 0.698-0.708 / 0.421 (1.67x) |
| Qwen3-32B AWQ | 20% | 1.269 / 1.703 s (1.34x) | 0.588-0.593 / 0.421 (1.40x) |

Exact match against the whole context on 291 questions over 53 repositories (`12`, the in-engine draft): 14B 52.6 ->
47.8 at 10% (-4.8 [-8.1, -1.1]) and 50.2 at 20% (-2.4 [-5.6, +1.2]); 32B 45.7 -> 41.2 (-4.5 [-8.1, -0.7]) and 44.0
(-1.7 [-4.7, +1.7]); Qwen3-32B 30.9 -> 33.0 at both budgets (+2.1 [-1.3, +5.4] and +2.1 [-2.2, +6.4]).

`e11_summary.txt` also gives the stage times of Figure 8: the draft takes 0.28-0.32 s (reading its cache and generating
eight tokens), selection 5-6 ms, and the target 0.37-0.45 s at 14B and 0.84-0.99 s at 32B. The pages the in-engine draft
selects overlap the offline HF orders by 94-97% on average.

`16` measures two alternatives at 32B. With the draft in its own process (`e11 --split`), throughput changes little:
0.742-0.748 vs 0.753-0.756 req/s at 10%. With GPU prefix caching alone at the same memory, the pool holds one whole
context: a hit takes 0.746 s, a miss 19.7 s, and a burst gives 0.098 req/s.

Disclosures:
- This is one GPU type and one workload, with bursts of 22-24 requests (not an arrival-rate sweep).
- The ratios have no confidence interval: 3 repetitions of the same requests, spread under 5%.
- 10% costs the Qwen2.5-Coder targets 4.5-4.8 EM points (see section 2), so the headline uses 20%.
- The 14B and 32B sets have 12 and 11 repositories x 2 questions.

### 8. Prose: NarrativeQA (Llama-3.1-8B, A30)

```bash
.venv/bin/python scripts/import_narrativeqa.py --out data/narrativeqa   # 7 screenplays, 209 questions (13 runs it if missing)
bash scripts/repro/13_prose.sh            # -> runs/analysis/prose_report.txt, runs/nqa8b/merged/judged.jsonl
```

The importer rebuilds the report's 7 screenplays (at most 46K Llama tokens each) and 209 questions from the public
`deepmind/narrativeqa` dataset (it downloads about 3 GB of parquet files). `scripts/narrativeqa_ids.json` lists only
public ids: NarrativeQA document ids and hashes of the question text. Every question and both of its gold answers match
the ones we used (up to whitespace). The public story text is a slightly different copy of the same IMSDb pages: after cleaning it is about
1,100 characters (about 350 tokens) longer per screenplay, mostly page header and footer. Every screenplay still fits the
46K-token cap, but numbers can shift slightly. To use your own copy instead, point `NQA_DATA` at a directory in the
layout of `ikv/data.py` (`docs/<id>.txt` and `questions.jsonl` with `qid`, `doc_id`, `question`, `answers`); no index or
evidence file is needed.

The reader is Llama-3.1-8B-Instruct and the draft is Llama-3.2-3B-Instruct (12 generated tokens), both with native
Llama RoPE (no YaRN) and the default system prompt. A local Qwen2.5-7B-Instruct judges each answer against the two gold
answers. Measured judge accuracy on 209 questions (Table 7):

| selector | 2% | 5% | 10% | 20% |
|---|---|---|---|---|
| whole context | 34.4 | 34.4 | 34.4 | 34.4 |
| resident reference: SnapKV tokens | 33.0 | 33.5 | 33.0 | 33.0 |
| resident reference: SnapKV pages | 28.7 | 30.6 | 31.6 | 31.6 |
| resident reference: Quest | 32.5 | 33.0 | 34.4 | 33.0 |
| 3B draft attention | - | 26.3 | 29.7 | 29.2 |
| Qwen3-Embedding-8B + Qwen3-Reranker-8B | 23.9 | 28.7 | 28.7 | 30.6 |
| Qwen3-Embedding-8B pages | 22.0 | 24.9 | 26.8 | 28.2 |
| BM25 over pages | 17.7 | 20.6 | 24.9 | 26.3 |
| key summaries, fixed-region queries | 11.0 | 16.3 | 18.7 | 21.5 |
| LongLLMLingua text, same tokens | - | 12.4 | 14.8 | 16.3 |
| LLMLingua-2 text, same tokens | - | 9.6 | 11.5 | 19.6 |
| random pages | 8.1 | 9.1 | 11.0 | 15.8 |

At 10% the 3B draft and the reranked retrieval are close: +1.0 [-1.9, +3.4] (ns). Figure 4 is the key-summary
diagnostic at 10%: queries from the fixed region score 18.7 with per-page min/max keys (`keysum`) and 23.0 with exact
keys (`keysum_exact`); queries from the whole context score 26.3 (`keysum_fullq`) and 31.6 (exact keys = SnapKV pages).

Judge calibration is optional. The report compared the local judge with GPT-5 verdicts on 2,065 answers of three other
systems (agreement 79.3%, 81.8% and 86.6%). Those verdicts are not public. To calibrate against your own reference
verdicts, run `CALIB=verdicts.jsonl bash scripts/repro/13_prose.sh` (the row format is in `experiments/judge_local.py`).

### 9. Repository reuse in agent trajectories (CPU)

```bash
bash scripts/repro/14_agent_reread.sh     # -> runs/agent_reread/summary.json (and a printed summary)
```

This streams 1,500 SWE-Hero OpenHands trajectories in a seeded shuffle and counts Qwen2.5-Coder tokens. Measured: 468
repositories and 76.3M prefilled tokens. Assistant turns are 34.7% of the tokens, other tool output 34.2%, file views
21.0%, directory listings 4.3% and prompts 5.8%. The median trajectory has 60 turns, 48K tokens and five viewed files.
Re-reads within a trajectory are 9.5% of file-view tokens. Across attempts at the same issue, 75.0% of viewed lines were
seen before (n=46). Across tasks on one repository, 24.6% by position and 41.1% by content (n=1,160). By content, the
share of viewed lines covered by a repository's earlier tasks rises from 16.5% after one task to 44.2% after 100 or more
(Figure 3c).

## Report map

Each figure and table of the report, the script that reproduces it and the file it writes (under `R`, default `runs/`).

| report item | script | output |
|---|---|---|
| Figure 1, Table 1 (end to end on the A100) | `11_composed.sh`, `12_quality_scale.sh` | `e11_summary.txt`, `q14/`, `q32/`, `qq3/` `report.txt` |
| Figure 2a (requests resident in the pool) | `07_vllm_serving.sh` | `e8_off_eq/e8_report.txt` |
| Figure 2b, Equation 1, Section 4 ratios | arithmetic from KV per token (28 / 192 / 256 KiB) and b + f | none |
| Figure 3, Appendix B (agent re-reads) | `14_agent_reread.sh` | `agent_reread/summary.json` |
| Figure 4 (key-summary diagnostic) | `13_prose.sh` | `analysis/prose_report.txt` |
| Figures 5, 6 (design diagrams) | none | none |
| Figure 7 (positions on RepoQA) | `06_repoqa.sh` | `analysis/code_report.txt` (`ablate`) |
| Section 3 store-writer check | `17_store_check.sh`; 14B part in `15_larger_quality.sh` | `store_check/compare.txt`, `e8_14b/paired_em.txt` |
| Section 3.1 page overlap, Figure 8 (stage times) | `11_composed.sh` | `e11_summary.txt` |
| Section 5.1 split process and prefix caching | `16_split_apc.sh` | `e11_32b/split_b10/`, `e11_32b/apc_grouped/` |
| Figure 9, Tables 2, 3 (LCA selectors, 7B) | `03_draft_orders.sh`, `04_lca_quality.sh` (`EXTRA=1` for the 16- and 48-token rows) | `analysis/lca_em_report.txt` |
| Figure 10a, Table 4 (agent replay, 7B) | `05_agent.sh` | `analysis/agent_report.txt` |
| Figure 10b, Table 5 (agent replay, 14B) | `10_larger_targets.sh` | `analysis/agent14b_report.txt` |
| Figure 11a, Table 7 (NarrativeQA) | `13_prose.sh` | `analysis/prose_report.txt` |
| Figure 11b, Table 6 (RepoQA) | `06_repoqa.sh` | `analysis/code_report.txt` |
| Figure 12, Table 12 (14B and 32B quality) | `15_larger_quality.sh` | `e8_14b/paired_em.txt`, `analysis/lca14b_selectors.txt`, `e8_32b/paired_em.txt` |
| Figure 13 (draft size and length) | `03` and `04` with `EXTRA=1` | `analysis/lca_em_report.txt` |
| Section 5.2 page granularity (+11.2) | `06_repoqa.sh` | `analysis/code_report.txt` |
| Figure 14, Table 8 (A30 serving) | `07`, `08`, `10`; 32B offload row in `15` | `e8_off_eq/`, `e9_hc/`, `e8_14b_off/`, `e8_32b_off/`, `e8_32b_off8/` `e8_report.txt` |
| Figure 15, Table 9 (concurrency waves) | `07_vllm_serving.sh` | `e8_sweep2/sweep_summary.jsonl` |
| Table 11 (KV vs text) | `07_vllm_serving.sh` | `e8_kvtext_b05/`, `e8_kvtext_b10/` |
| Figure 16, Table 10 (beyond host memory), 237-question split | `09_beyond_memory.sh` | `e8_large2/`, `e9_large2/`, `analysis/lcalarge_em_report.txt`, `analysis/lcalarge_by_length.txt` |
| Section 2 and Appendix A PCIe bandwidth | `07_vllm_serving.sh` | `analysis/pcie_bw.json` |
| Appendix A judge calibration | `13_prose.sh` with `CALIB=` (your own verdicts) | `analysis/judge_calibration.jsonl` |

The plotting scripts that drew the report's figures are not published. Every plotted number is in the outputs above.

## Troubleshooting

- **vLLM offload fails to start or crashes with EFAULT.** vLLM's CPU offload buffer lives in `/dev/shm`. Check
  `df -h /dev/shm` against the `--offload-gb` a step uses (56 GiB at 7B, 90 at 14B, 100 at 32B). On one machine,
  populating more than about 100 GiB failed even though `/dev/shm` was 126 GiB.
- **vLLM errors about FlashInfer or nvcc.** Set `VLLM_USE_FLASHINFER_SAMPLER=0` (`env.sh` does). Do not set
  `PYTORCH_CUDA_ALLOC_CONF` for vLLM runs (`vllm_env` unsets it).
- **The connector asserts about multiprocessing.** Set `VLLM_ENABLE_V1_MULTIPROCESSING=0` and
  `VLLM_USE_V2_MODEL_RUNNER=0`.
- **SGLang JIT build fails.** You may see "cannot find -lcudart", "ptxas Unsupported .version" or a missing
  `openssl/*.h`. Rerun `00_install.sh`, which creates the `lib64` and `libcudart.so` links in the pip CUDA toolkit.
  Install `libssl-dev`, and keep nvcc at the version SGLang's wheels bring (do not downgrade it to torch's).
- **"Bus error" while writing a store.** The disk is full (the store is a memory-mapped `pages.npy`). Check `df -h $R`
  before building stores and delete store sets whose steps are done. Results live in the run directories, and stores
  rebuild in minutes on a GPU.
- **A step skips a context with "store exists" and then fails on a missing `pages.npy`.** A store is complete only
  when `meta.json` exists, because it is written last. If you copy run directories between machines without the
  `.npy` files, delete the copied store folders (or never copy `kv/`).
- **A reader refuses a store with a RoPE mismatch.** Stores record their RoPE settings. Build and read them with the
  same `IKV_YARN` (and, for Qwen3, `IKV_YARN_ORIG=32768`).
- **Out of GPU memory in HF runs at long contexts.** Lower `--max-doc-tokens`. The `--no-probe --no-tf` flags of e3 skip the attention probe and the teacher-forced diagnostics, which
  are the memory-heavy parts.
- **`e3 --positions compact,mismatch` writes nothing for an arm.** The positions ablation applies to the
  `index_lexical*` arms only. Other arms ignore it.
- **Hugging Face rate limits.** Anonymous downloads work for every model and dataset here; `hf auth login` raises the limits.
- **V100 GPUs.** Current torch wheels dropped sm_70. Our early HF runs on V100 used a CUDA 12.6 torch
  (`PINS="torch==2.7.1" TORCH_BACKEND=cu126`); the pinned versions above and vLLM/SGLang were not tried on Volta.

## What was verified for this release

Verified on a CPU-only machine (no GPU here), from a fresh copy of exactly the published files, in a fresh venv made by
`CPU=1 bash scripts/repro/00_install.sh`: `pytest` (11 passed) and `scripts/repro/smoke_cpu.sh` end to end. The vLLM
and SGLang installs (00 without `CPU=1`) and every GPU script (02-17) were **not** run from a clean clone. Their
commands are distilled from the invocations that produced the measured numbers. Every `--flag` the repro scripts pass
was checked against the target script's argument parser (and `--help` runs for the HF scripts). The summary code in 09
and 11 was checked on the measured rows: it reproduces 0.426 / 18.444 / 30.003 / 1.805 s and the 14B composed and
offload numbers above. The 14B / 32B request-set builder in 11 reproduces the measured request sets exactly.

For the steps added later (13-17 and the new arms in 03-06), checked on the same CPU machine: `bash -n` and every
`--flag` against the parsers; `--help` for the new Python scripts. `scripts/import_narrativeqa.py` was run: it builds the
7 screenplays and 209 questions, and every question and its answers equal ours up to whitespace. e0 and e3 ran
end to end on CPU (tiny random model) on a truncated public screenplay with no index file. On the measured rows, `analyze_prose.py`
reproduces Table 7 and the paired differences, `paired_runs.py` reproduces the 14B selector comparison, the length split
in 09 reproduces the >97K-token numbers, and the summary in 11 reproduces the Figure 8 stage times, and the 14B and 32B
TTFT and burst numbers. The judge's calibration path was checked with a stub judge. `compare_stores.py` was run on a
small store. `e4_text_vs_kv.py` now runs its text-compressor arms (lingua, longlingua) on data without an index,
with document pages in order; only their count sets the budget, and on the measured prose rows that count equals the one
the index order gave (627 of 627). With an index nothing changes. The GPU parts of 13-17 were not run from a clean clone.

Differences from the measured runs, which are not expected to change the results:
- The LCA grid and the large split run unsharded.
- The 7B LCA stores are built for contexts with inproject questions only (`--subset inproject`); the measured run also
  built stores for contexts with only infile questions.
- KV-vs-text runs one directory per budget, so the paired analysis does not mix budgets.
- The composed step derives every equal-memory pool from its own measured peaks (the paper's pools were 12.436 /
  13.766 / 15.299 GiB for 7B / 14B / 32B).
- The composed step reads layouts from each target's own stores.

## Citation

```bibtex
@misc{rawat2026indexkv,
  title  = {Everything Everywhere, Not All at Once: Index-Guided Selection over a Persistent KV Cache},
  author = {Dhruv Rawat and Donna Pham and Toby Buckfire and Hongkwon Kim},
  year   = {2026},
  url    = {https://thedhruvrawat.github.io/index-kv/}
}
```

## License

MIT (see `LICENSE`). Datasets and models keep their own licenses.

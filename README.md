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
scripts/              importers (import_lca, import_repoqa, import_agent), analyses (analyze_*), helpers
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
  Qwen3-Embedding / Reranker, LLMLingua-2; Long Code Arena (Apache-2.0), RepoQA, SWE-Hero OpenHands trajectories (CC BY 4.0).

### Per-step needs

From the script headers. Hours are GPU-hours on the measured GPU; disk is what the step adds (stores can be deleted
after their step).

| step | GPU (as measured) | host RAM | disk | /dev/shm | hours |
|---|---|---|---|---|---|
| 01 data | none | 8 GB | 10 GB | not used | ~1 (CPU) |
| 02 stores | >= 24 GB (A30) | 64 GB | ~640 GB | not used | ~4 |
| 03 draft orders | >= 24 GB (A30) | 32 GB | MB (`EXTRA=1`: +70 GB) | not used | 1-2 (+2) |
| 04 LCA quality | >= 24 GB (A30) | 64 GB | ~1 GB | not used | 15-20 |
| 05 agent replay | >= 24 GB (A30) | 64 GB | ~195 GB | not used | 6-8 |
| 06 RepoQA | >= 24 GB (A30) | 64 GB | ~100 GB | not used | 12-15 |
| 07 vLLM serving | >= 24 GB (A30) | 96 GB | MB | >= 56 GiB | ~4 |
| 08 SGLang serving | >= 24 GB (A30) | 96 GB | MB | not checked | ~3 |
| 09 beyond memory | >= 24 GB (A30) | 128 GB | ~580 GB | >= 56 GiB | ~10 |
| 10 larger targets | 24 GB (A30) | 96 GB | ~220 + 205 + 390 GB, one set at a time | >= 56 GiB | ~8 |
| 11 composed | A100 40 GB (composed peaks 27-38 GiB do not fit 24 GB) | pinned stores + offload buffer | ~250 GB | >= 100 GiB (32B) | ~10 |
| 12 quality at scale | A100 40 GB (as measured) | 64 GB | ~150 GB at a time | not used | ~12 |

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
skipped by the stores, which leaves 414 inproject questions over 127 contexts.

### 2. Quality on code completion (Long Code Arena, 7B, A30)

```bash
bash scripts/repro/04_lca_quality.sh      # -> runs/analysis/lca_em_report.txt
```

Measured on 414 questions, EM at 5 / 10 / 20% of the pages:

| selector | 5% | 10% | 20% |
|---|---|---|---|
| whole context (full cache) | 48.8 | 48.8 | 48.8 |
| 1.5B draft, 8 generated tokens | 46.1 | 47.6 | 49.8 |
| 3B draft, 48 generated tokens | 46.1 | 47.1 | 49.0 |
| Qwen3-Embedding-8B + Qwen3-Reranker-8B | 43.5 | 44.9 | 47.1 |
| BM25 over pages | 40.1 | 43.7 | 47.1 |
| LLMLingua-2 at the same token budget | 24.4 | 26.1 | 27.3 |
| random pages | 26.8 | 28.3 | 31.6 |
| resident reference: SnapKV scores summed per page | 47.8 | 49.5 | 49.3 |
| resident reference: Quest | 44.4 | 47.1 | 48.6 |

The fixed region alone scores 25.6. At 10% the 8-token draft is 1.2 points below the full cache (-1.2 [-3.8, +1.6], ns).
The draft orders here were computed in HF transformers. SnapKV pages and Quest need the whole target cache on the
GPU, so they are not pre-load selectors. They tie or beat the draft, and mark the bound a pre-load selector aims for.
The draft must be big enough: a 0.5B draft scores 39.4 at 10%, below BM25 (03 and 04 with `EXTRA=1`). Eight generated
tokens are enough: 8 versus 48 tokens differ by +0.2 at 10% (ns).

**Caveat: 10% costs about 4-5 EM points with the orders the serving system really computes.** On a second set of 291
questions (contexts <= 40K, 53 repositories), with the draft scored inside vLLM (`12_quality_scale.sh`, A100), 10%
costs 4.1 points at 7B (46.7 vs 50.9, [-7.7, -0.7]). HF-scored orders on the same set reach 48.1 (-2.7, ns). At 14B,
10% gives 47.8 vs 52.6 (-4.8 [-8.1, -1.1]) and 20% gives 50.2 (-2.4 [-5.6, +1.2], ns). At 32B, 10% gives 41.2 vs
45.7 (-4.5, significant) and 20% gives 44.0 (-1.7, ns). So 20% is not significantly different from the whole
context, but equivalence is not shown. Qwen3-32B is the exception: +2.1 (ns) at both budgets, against a weak
whole-context reference of 30.9 EM. The 4-5 point rule holds for Qwen2.5-Coder only.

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
| Qwen3-Embedding-8B pages | 10.6 | 24.4 | 29.4 | 39.4 |
| + Qwen3-Reranker-8B | 6.2 | 21.9 | 30.0 | 39.4 |
| BM25 (last two messages) | 8.8 | 17.5 | 26.2 | 39.4 |
| recency (newest pages) | 3.1 | 8.8 | 15.6 | 30.0 |
| observation masking | 0.0 | 10.0 | 26.2 | 48.1 |
| resident reference: SnapKV pages | 33.8 | 50.0 | 59.4 | 65.6 |

With a 14B target (`10_larger_targets.sh`, 103 cut points <= 38K, 96-token draft), the draft scores 39.8 / 57.3 / 64.1
at 10 / 20 / 30%, against 10.7 / 27.2 / 30.1 for BM25. Caveats: this is fidelity to the model's own whole-history
decision for one step, not task success. At 30% the action still changes in more than 40% of cases at 7B (36% at
14B). SnapKV pages need the whole cache resident and beat the draft at 20-50%.

### 4. RepoQA (needle functions, 7B, A30)

```bash
bash scripts/repro/06_repoqa.sh           # -> runs/analysis/code_report.txt
```

The task is to reproduce a described function verbatim (pass at similarity >= 0.8), with 444 questions over 46
repositories. Measured:
- At 10%, the tree-sitter symbol index searched with Qwen3-Embedding-0.6B scores 66.2, against 61.3 for the full cache
  (significant).
- Whole pages beat per-head tokens (RepoQA, 7B, 5% budget, 223 questions). SnapKV scores summed per page beat per-head
  SnapKV by +11.2 [+4.4, +18.6] (shards 0-3).
- Positions (57 questions, 10%). True positions score 71.9 and compact positions with re-rotated keys 71.9: no difference
  detected on 57 questions (equivalence is not shown).
  Packing without re-rotation scores 10.5. The full cache scores 75.4.
- Stored KV vs text. Here the task copies a whole function, and re-prefilled text beats KV by 5-7 points. Re-encoding
  only the top-ranked unit as text on top of the KV pages recovers 62.8, against 63.1 for all text at 10%.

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
| our full load | 0.398 s | | |
| same pages re-prefilled as text | 0.663 s | 1.33 req/s | |
| recompute | 7.38 s | 0.134 req/s | |

The pool holds 15.5 of our requests at once, against 2.1 whole contexts. In concurrency waves at c = 16, our pages
serve 3.53 req/s against 1.70 for offload (TTFT p50 1.46 vs 3.17 s). At c = 2, offload's TTFT is lower (0.20 vs 0.25 s).
For quality, KV pages and the same pages as text tie (3B-draft pages, vLLM; LCA, 351 questions, 10%: KV 48.4,
text 47.0, +1.4 ns).

In SGLang 0.5.23 with no engine change, against SGLang's own host-memory tier, idle TTFT is 0.203 vs 0.276 s, burst
throughput is 2.92 vs 0.90 req/s, and decode is 20.4 vs 30.9 ms/token.

**Caveat for every A30 offload burst** (1.68 here, 1.22 at 14B, 1.70 in the sweep). The offload engine ran its burst
after its latency pass in the same engine and reused cached question blocks, which favours the baseline. The composed
runs in section 7 use fresh offload engines instead.

### 6. Larger targets and contexts beyond memory (A30)

```bash
bash scripts/repro/09_beyond_memory.sh    # -> runs/analysis/lcalarge_em_report.txt, runs/e8_large2/, runs/e9_large2/
bash scripts/repro/10_larger_targets.sh   # -> runs/e8_14b_off/, runs/e8_32b_off/, runs/analysis/agent14b_report.txt
```

Measured:
- **14B AWQ** (9.0 GiB pool, 10 contexts). Idle TTFT is 0.193 s for our pages vs 0.413 s for vLLM offload, and burst
  throughput is 3.73 vs 1.22 req/s (offload burst caveat above).
- **32B AWQ on 24 GB.** This comparison pairs different weight placements, on purpose: whole contexts only fit when
  half the weights move to host memory, while selected pages leave room for every weight on the GPU. Whole contexts: 399.7 ms/token, 3.20 s TTFT,
  0.083 req/s. Selected pages keep every weight on the GPU: 40.7 ms/token, 0.55 s, 1.05 req/s (9.8x faster decode).
- **Beyond host memory** (large split, 81 contexts <= 120K, 4.8 GiB pool). Our pages serve all 232 requests at
  0.48 s TTFT and 2.19 req/s. Whole-context modes admit only the 88 requests whose context fits the GPU. On those 88
  the whole-context KV is 111 GiB against 56 GiB host buffers, in round-robin order. Idle TTFT is 0.43 s for our pages,
  18.4 s for vLLM offload and 30.0 s for the SGLang host cache (both fall back to recompute), and 1.81 s for our
  whole-context load from the same NVMe store. The script prints these 88-request numbers at the end.
- Quality on the large split (237 questions, 80 contexts): full 45.6, 1.5B draft 45.6 at 10%. Keeping the newest 10%
  (recency) loses 13.8 points on contexts over 97K tokens, where the draft is -1.1 [-7.1, +4.8] (ns, 87 questions).
  Caveat: these orders come from 48 generated tokens scored in HF transformers. Orders scored inside vLLM, as the
  serving system computes them, lose 4-5 EM points at 10% (section 2 caveat).

### 7. The composed system, end to end (A100 40 GB)

```bash
bash scripts/repro/11_composed.sh         # -> runs/e11_summary.txt and runs/e11_<target>/
bash scripts/repro/12_quality_scale.sh    # -> runs/draftlen/report.txt, runs/q14/, runs/q32/, runs/qq3/ (the caveat in section 2)
```

`11` needs `runs/e8_off_eq/serving.jsonl` from step 07 (it defines the 7B request set) and the HF draft orders from 03.
The draft (Qwen2.5-Coder-1.5B) and the target run in one process on one GPU. The draft scores pages by its own
attention inside vLLM while it generates 8 tokens; nothing is precomputed. The baseline is vLLM native CPU offload
of whole contexts with the same device memory (its pool is sized from the composed run's measured peak). Its bursts
run in fresh engines, so its questions are new. Each burst is repeated 3 times. Measured:

| target | pages | idle TTFT p50, composed / offload | burst req/s, composed / offload |
|---|---|---|---|
| 7B | 10% | 0.386-0.404 / 0.283 s (0.70-0.73x, slower) | 2.65-2.78 / 2.09-2.10 (1.27-1.33x) |
| 14B AWQ | 10% | 0.660 / 0.902 s (1.37x) | 1.36-1.37 / 0.79 (1.72x) |
| 14B AWQ | 20% | 0.747 / 0.902 s (1.21x) | 1.12-1.15 / 0.79 (1.43x) |
| 32B AWQ | 10% | 1.111 / 1.517 s (1.37x) | 0.753-0.756 / 0.494-0.495 (1.53x) |
| 32B AWQ | 20% | 1.203 / 1.517 s (1.26x) | 0.658-0.660 / 0.494-0.495 (1.33x) |
| Qwen3-32B AWQ | 10% | 1.150 / 1.703 s (1.48x) | 0.698-0.708 / 0.421 (1.67x) |
| Qwen3-32B AWQ | 20% | 1.269 / 1.703 s (1.34x) | 0.588-0.593 / 0.421 (1.40x) |

Disclosures:
- This is one GPU type and one workload, with bursts of 22-24 requests (not an arrival-rate sweep).
- The ratios have no confidence interval: 3 repetitions of the same requests, spread under 5%.
- 10% costs 4-5 EM points (see the caveat in section 2).
- The 7B set has 24 contexts x 1 question. The 14B and 32B sets have 11-12 contexts x 2 questions, and offload reuses
  a context's question prefix across its 2 questions.
- "Equal memory" holds within -474 to +782 MiB.
- The composed system also holds the draft's stores in host memory (+11-50%).
- At 7B the composed system is slower at idle than offload.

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
and SGLang installs (00 without `CPU=1`) and every GPU script (02-12) were **not** run from a clean clone. Their
commands are distilled from the invocations that produced the measured numbers. Every `--flag` the repro scripts pass
was checked against the target script's argument parser (and `--help` runs for the HF scripts). The summary code in 09
and 11 was checked on the measured rows: it reproduces 0.426 / 18.444 / 30.003 / 1.805 s and the 14B composed and
offload numbers above. The 14B / 32B request-set builder in 11 reproduces the measured request sets exactly.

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

// Draws the blog figures from window.IKV_DATA.
(function () {
  "use strict";
  var D = window.IKV_DATA, C = window.IKVCharts;
  function $(id) { return document.getElementById(id); }

  var sp = [];
  D.speedup.forEach(function (r) {
    sp.push({ label: r.label + ", idle TTFT", v: Number(r.ttft), vs: r.ttft + "x", cls: 1 });
    sp.push({ label: r.label + ", burst", v: Number(r.burst), vs: r.burst + "x", cls: 2 });
  });
  C.hbar($("fig-speedup"), {
    aria: "Bar chart of ratios over vLLM CPU offloading on one A100, including selection. At a 20% budget: 14B 1.21x idle TTFT and 1.43x burst throughput, 32B 1.26x and 1.33x, Qwen3-32B 1.34x and 1.40x. At 10%: 14B 1.37x and 1.72x, 32B 1.37x and 1.53x, Qwen3-32B 1.48x and 1.67x.",
    xMax: 2,
    unit: "",
    ref: { v: 1, label: "vLLM offload" },
    rows: sp
  });

  C.hbar($("fig-admission"), {
    aria: "Bar chart. Requests resident in a 4.1 GiB pool: full contexts 2.1, selected views 15.5.",
    xMax: 16,
    unit: "requests resident",
    rows: [
      { label: "Full contexts", v: D.admission.whole, vs: "2.1", cls: 2 },
      { label: "Selected views (10%)", v: D.admission.pages, vs: "15.5", cls: 1 }
    ]
  });

  C.hbar($("fig-reuse"), {
    aria: "Bar chart of file lines seen before: within a run 9.5%, same repository by position 24.6%, same repository by content 41.1%, same issue 75.0%.",
    xMax: 80,
    unit: "% of file lines seen before",
    rows: D.reuse.rows.map(function (r, i) {
      return { label: r.label, v: r.v, vs: r.v.toFixed(1), cls: i === 0 ? 2 : 1 };
    })
  });

  C.hbar($("fig-diagnostic"), {
    aria: "Bar chart of judge accuracy on NarrativeQA at a 10% budget. Queries from the fixed region: 18.7 with min/max summaries, 23.0 with exact keys. Queries from the whole context: 26.3 and 31.6. 3B draft 29.7. Whole context 34.4.",
    xMax: 40,
    unit: "judge accuracy, %",
    ref: { v: D.diagnostic.full, label: "whole context" },
    rows: D.diagnostic.rows.map(function (r) {
      return { label: r.label, v: r.v, vs: r.v.toFixed(1), cls: r.cls };
    })
  });

  C.hbar($("fig-positions"), {
    aria: "Bar chart. RepoQA functions reproduced at a 10% budget: original positions 71.9, compact positions with re-rotated keys 71.9, packed without re-rotation 10.5. Whole context 75.4.",
    xMax: 80,
    unit: "% of functions reproduced",
    ref: { v: D.positions.full, label: "whole context" },
    rows: D.positions.rows.map(function (r, i) {
      return { label: r.label, v: r.v, vs: r.v.toFixed(1), cls: i < 2 ? 1 : 2 };
    })
  });

  C.lineChart($("fig-lca"), {
    aria: "Line chart of next-line exact match against budget on Long Code Arena. The 1.5B draft and resident SnapKV pages stay near the whole-context line at 48.8. Embedding with reranker and BM25 are lower. Random pages are far lower.",
    budgets: D.lca.budgets,
    yMin: 20, yMax: 55, yStep: 5,
    xLabel: "budget (% of context pages)",
    yLabel: "exact match, %",
    ref: { v: D.lca.full, label: "whole context" },
    series: D.lca.series
  });

  C.lineChart($("fig-agents"), {
    aria: "Line chart of agreement with the full history on the next tool call against budget. The 1.5B draft and resident SnapKV pages are far above embedding retrieval, BM25 and recency at every budget.",
    budgets: D.agents.budgets,
    yMin: 0, yMax: 70, yStep: 10,
    xLabel: "budget (% of history)",
    yLabel: "same next tool call, %",
    series: D.agents.series
  });

  var rows = D.composed.rows.map(function (r) {
    return {
      label: r.target + ", " + r.pages + "%",
      a: r.ttft, aS: r.ttftS, b: r.ttftOff, bS: r.ttftOffS, ratio: r.ttftRatio
    };
  });
  C.dotRange($("fig-ttft"), {
    aria: "Dot chart of median idle time to first token. Index-KV, including the draft, is faster than vLLM CPU offloading in every 14B and 32B configuration.",
    xMax: 1.8, xStep: 0.3, unit: "s",
    xLabel: "idle time to first token, median, seconds (lower is better)",
    keys: [{ key: "a", name: "Index-KV with draft", cls: 1 }, { key: "b", name: "vLLM CPU offload", cls: 2 }],
    rows: rows
  });

  var rows2 = D.composed.rows.map(function (r) {
    return {
      label: r.target + ", " + r.pages + "%",
      a: r.burst, aS: r.burstS, b: r.burstOff, bS: r.burstOffS, ratio: r.burstRatio
    };
  });
  C.dotRange($("fig-burst"), {
    aria: "Dot chart of burst throughput. Index-KV, including the draft, serves more requests per second than vLLM CPU offloading in every configuration.",
    xMax: 1.5, xStep: 0.3, unit: "req/s",
    xLabel: "burst throughput, requests per second (higher is better)",
    keys: [{ key: "a", name: "Index-KV with draft", cls: 1 }, { key: "b", name: "vLLM CPU offload", cls: 2 }],
    rows: rows2
  });

  C.hbar($("fig-beyond"), {
    aria: "Bar chart of median idle time to first token on 88 requests whose full KV exceeds the host buffer: vLLM pages 0.43 s, SGLang pages 0.56 s, pages as text 1.27 s, our whole-context load 1.81 s, vLLM CPU offload 18.4 s, SGLang host tier 30.0 s.",
    xMax: 32,
    unit: "",
    rows: D.beyond.rows.map(function (r) {
      return { label: r.label, v: r.v, vs: r.vs, cls: r.cls };
    })
  });
})();

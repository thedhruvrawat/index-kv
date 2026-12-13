// Draws the blog figures from window.IKV_DATA.
(function () {
  "use strict";
  var D = window.IKV_DATA, C = window.IKVCharts;
  function $(id) { return document.getElementById(id); }

  C.hbar($("fig-admission"), {
    aria: "Bar chart. Requests resident in a 4.1 GiB pool: whole contexts 2.1, selected-page views 15.5.",
    xMax: 16,
    unit: "requests resident",
    rows: [
      { label: "Whole contexts", v: D.admission.whole, vs: "2.1", cls: 2 },
      { label: "Selected-page views", v: D.admission.pages, vs: "15.5", cls: 1 }
    ]
  });

  C.hbar($("fig-positions"), {
    aria: "Bar chart. RepoQA pass rate at 10% of pages: true positions 71.9, compact positions with re-rotated keys 71.9, packed without re-rotation 10.5. Whole context 75.4.",
    xMax: 80,
    unit: "% of functions reproduced",
    ref: { v: D.positions.full, label: "whole context" },
    rows: D.positions.rows.map(function (r, i) {
      return { label: r.label, v: r.v, vs: r.v.toFixed(1), cls: i < 2 ? 1 : 2 };
    })
  });

  C.lineChart($("fig-lca"), {
    aria: "Line chart of exact match against share of pages loaded on Long Code Arena. The 1.5B draft is highest and close to the whole-context line at 48.8. Text retrieval is a few points lower. Random pages and LLMLingua-2 are far lower.",
    budgets: D.lca.budgets,
    yMin: 20, yMax: 55, yStep: 5,
    xLabel: "share of context pages loaded",
    yLabel: "exact match, %",
    ref: { v: D.lca.full, label: "whole context" },
    series: D.lca.series
  });

  C.lineChart($("fig-agents"), {
    aria: "Line chart of next-action agreement with the full history against share of history loaded. The 1.5B draft is far above embedding retrieval, BM25, observation masking and recency at every budget.",
    budgets: D.agents.budgets,
    yMin: 0, yMax: 70, yStep: 10,
    xLabel: "share of the history loaded",
    yLabel: "same next action, %",
    series: D.agents.series
  });

  var rows = D.composed.rows.map(function (r) {
    return {
      label: r.target + ", " + r.pages + "%",
      a: r.ttft, aS: r.ttftS, b: r.ttftOff, bS: r.ttftOffS, ratio: r.ttftRatio
    };
  });
  C.dotRange($("fig-ttft"), {
    aria: "Dot chart of idle time to first token. At 7B the composed system is slower than vLLM offload. For every 14B and 32B configuration it is faster.",
    xMax: 1.8, xStep: 0.3, unit: "s",
    xLabel: "idle time to first token, median, seconds (lower is better)",
    keys: [{ key: "a", name: "Composed draft + target", cls: 1 }, { key: "b", name: "vLLM native CPU offload", cls: 2 }],
    rows: rows
  });

  var rows2 = D.composed.rows.map(function (r) {
    return {
      label: r.target + ", " + r.pages + "%",
      a: r.burst, aS: r.burstS, b: r.burstOff, bS: r.burstOffS, ratio: r.burstRatio
    };
  });
  C.dotRange($("fig-burst"), {
    aria: "Dot chart of burst throughput. The composed system serves more requests per second than vLLM offload in every configuration, including 7B.",
    xMax: 3, xStep: 0.5, unit: "req/s",
    xLabel: "burst throughput, requests per second (higher is better)",
    keys: [{ key: "a", name: "Composed draft + target", cls: 1 }, { key: "b", name: "vLLM native CPU offload", cls: 2 }],
    rows: rows2
  });
})();

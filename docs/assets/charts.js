// Small vanilla SVG charts for the Index-KV blog. No dependencies.
// Colors come from CSS classes (.f1/.k1 ...) so light and dark modes swap in style.css.
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";

  function el(name, attrs, parent) {
    var n = document.createElementNS(NS, name);
    for (var k in attrs) if (attrs[k] !== undefined && attrs[k] !== null) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function text(parent, x, y, str, attrs) {
    var t = el("text", Object.assign({ x: x, y: y, "font-size": 13 }, attrs || {}), parent);
    t.textContent = str;
    return t;
  }

  // One shared tooltip.
  var tip = null;
  function showTip(evt, html) {
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "tip";
      tip.setAttribute("role", "status");
      document.body.appendChild(tip);
    }
    tip.innerHTML = html;
    tip.hidden = false;
    var x = evt.clientX + 12, y = evt.clientY + 12;
    var w = tip.offsetWidth, h = tip.offsetHeight;
    if (x + w > window.innerWidth - 8) x = evt.clientX - w - 12;
    if (y + h > window.innerHeight - 8) y = evt.clientY - h - 12;
    tip.style.left = Math.max(4, x) + "px";
    tip.style.top = Math.max(4, y) + "px";
  }
  function hideTip() { if (tip) tip.hidden = true; }
  function hover(node, html) {
    node.addEventListener("mousemove", function (e) { showTip(e, html); });
    node.addEventListener("mouseleave", hideTip);
    node.setAttribute("tabindex", "0");
    node.addEventListener("focus", function () {
      var r = node.getBoundingClientRect();
      showTip({ clientX: r.right, clientY: r.top }, html);
    });
    node.addEventListener("blur", hideTip);
    var t = el("title", {}, node);
    t.textContent = html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
  }

  function legend(container, series) {
    var d = document.createElement("div");
    d.className = "legend";
    series.forEach(function (s) {
      var span = document.createElement("span");
      var sw = document.createElement("span");
      sw.className = "sw f" + s.cls;
      sw.style.background = "var(--s" + s.cls + ")";
      span.appendChild(sw);
      span.appendChild(document.createTextNode(s.name));
      d.appendChild(span);
    });
    container.appendChild(d);
  }

  function table(container, head, rows, summary) {
    var det = document.createElement("details");
    det.className = "data";
    var s = document.createElement("summary");
    s.textContent = summary || "Show the data as a table";
    det.appendChild(s);
    var wrap = document.createElement("div");
    wrap.className = "table-wrap";
    var t = document.createElement("table");
    var tr = document.createElement("tr");
    head.forEach(function (h, i) {
      var th = document.createElement("th");
      th.textContent = h;
      if (i > 0) th.className = "num";
      tr.appendChild(th);
    });
    var thead = document.createElement("thead");
    thead.appendChild(tr);
    t.appendChild(thead);
    var tb = document.createElement("tbody");
    rows.forEach(function (r) {
      var tr2 = document.createElement("tr");
      r.forEach(function (c, i) {
        var td = document.createElement("td");
        td.textContent = c;
        if (i > 0) td.className = "num";
        tr2.appendChild(td);
      });
      tb.appendChild(tr2);
    });
    t.appendChild(tb);
    wrap.appendChild(t);
    det.appendChild(wrap);
    container.appendChild(det);
  }

  // Line chart over discrete budgets. One y axis.
  function lineChart(container, cfg) {
    var W = 700, H = 340, m = { l: 44, r: 185, t: 16, b: 40 };
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, class: "chart", role: "img", "aria-label": cfg.aria });
    var xs = cfg.budgets, pw = W - m.l - m.r, ph = H - m.t - m.b;
    function X(i) { return m.l + (xs.length === 1 ? pw / 2 : (i * pw) / (xs.length - 1)); }
    function Y(v) { return m.t + ph - ((v - cfg.yMin) / (cfg.yMax - cfg.yMin)) * ph; }
    for (var g = cfg.yMin; g <= cfg.yMax; g += cfg.yStep) {
      el("line", { x1: m.l, x2: m.l + pw, y1: Y(g), y2: Y(g), class: "grid" }, svg);
      text(svg, m.l - 6, Y(g) + 4, String(g), { "text-anchor": "end", class: "t2", "font-size": 12 });
    }
    xs.forEach(function (b, i) { text(svg, X(i), H - m.b + 18, b + "%", { "text-anchor": "middle", class: "t2" }); });
    text(svg, m.l + pw / 2, H - 6, cfg.xLabel, { "text-anchor": "middle", class: "t2", "font-size": 12 });
    text(svg, 4, m.t - 4, cfg.yLabel, { class: "t2", "font-size": 12 });
    // End labels (series and the reference line): sweep to keep 13 px apart.
    var ends = cfg.series.map(function (s) { return { name: s.name, y: Y(s.v[s.v.length - 1]), cls: "" }; });
    if (cfg.ref) ends.push({ name: cfg.ref.label, y: Y(cfg.ref.v), cls: "t2" });
    ends.sort(function (a, b) { return a.y - b.y; });
    for (var i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13;
    var over = ends.length ? ends[ends.length - 1].y - (m.t + ph) : 0;
    if (over > 0) ends.forEach(function (e) { e.y -= over; });
    if (cfg.ref) el("line", { x1: m.l, x2: m.l + pw, y1: Y(cfg.ref.v), y2: Y(cfg.ref.v), class: "axis", "stroke-dasharray": "5 4", "stroke-width": 1.5 }, svg);
    cfg.series.forEach(function (s) {
      var d = s.v.map(function (v, i) { return (i ? "L" : "M") + X(i) + " " + Y(v); }).join(" ");
      el("path", { d: d, class: "k" + s.cls, fill: "none", "stroke-width": 2 }, svg);
      s.v.forEach(function (v, i) {
        var c = el("circle", { cx: X(i), cy: Y(v), r: 4.5, class: "f" + s.cls, stroke: "var(--bg)", "stroke-width": 2 }, svg);
        hover(c, "<b>" + s.name + "</b><br>" + xs[i] + "% of pages: " + v.toFixed(1));
        var hit = el("circle", { cx: X(i), cy: Y(v), r: 11, fill: "transparent" }, svg);
        hover(hit, "<b>" + s.name + "</b><br>" + xs[i] + "% of pages: " + v.toFixed(1));
        hit.removeAttribute("tabindex");
      });
    });
    ends.forEach(function (e) { text(svg, m.l + pw + 8, e.y + 4, e.name, { "font-size": 12, class: e.cls }); });
    container.appendChild(svg);
    legend(container, cfg.series);
    var head = ["Selector"].concat(xs.map(function (b) { return b + "%"; }));
    var rows = cfg.series.map(function (s) { return [s.name].concat(s.v.map(function (v) { return v.toFixed(1); })); });
    if (cfg.ref) rows.push([cfg.ref.label].concat(xs.map(function () { return cfg.ref.v.toFixed(1); })));
    table(container, head, rows);
  }

  // Horizontal dot-range chart: per row two systems, each a dot or a low-high range.
  function dotRange(container, cfg) {
    var rowH = 34, W = 680, m = { l: 150, r: 24, t: 10, b: 40 };
    var H = m.t + m.b + rowH * cfg.rows.length;
    var pw = W - m.l - m.r;
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, class: "chart", role: "img", "aria-label": cfg.aria });
    function X(v) { return m.l + (v / cfg.xMax) * pw; }
    for (var g = 0; g <= cfg.xMax + 1e-9; g += cfg.xStep) {
      el("line", { x1: X(g), x2: X(g), y1: m.t, y2: H - m.b, class: "grid" }, svg);
      text(svg, X(g), H - m.b + 16, (Math.round(g * 100) / 100).toString(), { "text-anchor": "middle", class: "t2", "font-size": 12 });
    }
    text(svg, m.l + pw / 2, H - 6, cfg.xLabel, { "text-anchor": "middle", class: "t2", "font-size": 12 });
    cfg.rows.forEach(function (r, i) {
      var y = m.t + rowH * i + rowH / 2;
      text(svg, m.l - 8, y + 4, r.label, { "text-anchor": "end", "font-size": 12 });
      cfg.keys.forEach(function (k, j) {
        var lo = r[k.key][0], hi = r[k.key][1], yy = y + (j === 0 ? -5 : 5);
        var grp = el("g", {}, svg);
        if (hi > lo) el("line", { x1: X(lo), x2: X(hi), y1: yy, y2: yy, class: "k" + k.cls, "stroke-width": 8, "stroke-linecap": "round" }, grp);
        el("circle", { cx: X(lo), cy: yy, r: 5, class: "f" + k.cls, stroke: "var(--bg)", "stroke-width": 2 }, grp);
        if (hi > lo) el("circle", { cx: X(hi), cy: yy, r: 5, class: "f" + k.cls, stroke: "var(--bg)", "stroke-width": 2 }, grp);
        el("rect", { x: X(lo) - 10, y: yy - 8, width: Math.max(20, X(hi) - X(lo) + 20), height: 16, fill: "transparent" }, grp);
        hover(grp, "<b>" + r.label + "</b><br>" + k.name + ": " + r[k.key + "S"] + " " + cfg.unit + (r.ratio ? "<br>ratio " + r.ratio : ""));
      });
    });
    container.appendChild(svg);
    legend(container, cfg.keys);
    var head = ["Configuration"].concat(cfg.keys.map(function (k) { return k.name + " (" + cfg.unit + ")"; })).concat(["Ratio"]);
    var rows = cfg.rows.map(function (r) { return [r.label].concat(cfg.keys.map(function (k) { return r[k.key + "S"]; })).concat([r.ratio]); });
    table(container, head, rows);
  }

  // Horizontal bars with value labels.
  function hbar(container, cfg) {
    var rowH = 30, W = 680, m = { l: 230, r: 60, t: 8, b: 30 };
    var H = m.t + m.b + rowH * cfg.rows.length;
    var pw = W - m.l - m.r;
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, class: "chart", role: "img", "aria-label": cfg.aria });
    function X(v) { return m.l + (v / cfg.xMax) * pw; }
    if (cfg.ref) {
      el("line", { x1: X(cfg.ref.v), x2: X(cfg.ref.v), y1: m.t, y2: H - m.b, class: "axis", "stroke-dasharray": "5 4", "stroke-width": 1.5 }, svg);
      text(svg, X(cfg.ref.v), H - m.b + 16, cfg.ref.label, { "text-anchor": "middle", class: "t2", "font-size": 12 });
    }
    cfg.rows.forEach(function (r, i) {
      var y = m.t + rowH * i;
      text(svg, m.l - 8, y + rowH / 2 + 4, r.label, { "text-anchor": "end", "font-size": 12 });
      var w = Math.max(2, X(r.v) - m.l);
      var b = el("rect", { x: m.l, y: y + 5, width: w, height: rowH - 10, rx: 3, class: "f" + (r.cls || 1) }, svg);
      hover(b, "<b>" + r.label + "</b><br>" + r.vs + (cfg.unit ? " " + cfg.unit : ""));
      text(svg, m.l + w + 6, y + rowH / 2 + 4, r.vs, { "font-size": 12 });
    });
    container.appendChild(svg);
    table(container, ["Row", cfg.unit || "Value"], cfg.rows.map(function (r) { return [r.label, r.vs]; }));
  }

  window.IKVCharts = { lineChart: lineChart, dotRange: dotRange, hbar: hbar };
})();

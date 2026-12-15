// UI wiring for the simulator. The model itself is in model.js.
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  var M = window.IKVModel, D = window.IKV_DATA;
  function $(id) { return document.getElementById(id); }
  function el(name, attrs, parent) {
    var n = document.createElementNS(NS, name);
    for (var k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function gib(x) { return x >= 10 ? x.toFixed(1) + " GiB" : x >= 1 ? x.toFixed(2) + " GiB" : (x * 1024).toFixed(0) + " MiB"; }
  function secs(x) { return x >= 1 ? x.toFixed(2) + " s" : (x * 1000).toFixed(x < 0.01 ? 2 : 1) + " ms"; }
  function pct(x) { return (x * 100).toFixed(1) + "%"; }

  function read() {
    var t = $("target").value;
    $("kt-custom-wrap").hidden = t !== "custom";
    var kT = t === "custom" ? Math.max(1, Number($("kt-custom").value) || 1) : Number(t);
    return {
      kTarget: kT,
      kDraft: Number($("draft").value),
      contextTokens: Number($("len").value) * 1000,
      budget: Number($("budget").value) / 100,
      prefixTokens: Number($("prefix").value),
      poolGiB: Number($("pool").value),
      bandwidthGBs: Number($("bw").value),
      hostGiB: Number($("host").value),
      contexts: Number($("ctx").value),
      requestsPerContext: Number($("rpc").value),
      storedContexts: Number($("stored").value)
    };
  }

  function stat(k, v, d) {
    return '<div class="stat"><div class="k">' + k + '</div><div class="v">' + v + '</div><div class="d">' + d + "</div></div>";
  }

  function drawStrip(p, r) {
    var svg = $("strip");
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    var cols = 64, cell = 10, gap = 1;
    var rows = Math.ceil(r.nPages / cols);
    var W = cols * cell, H = rows * cell;
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    var state = M.illustrativeSelection(r.nPages, r.fixedCtxPages, r.selPages, p.contextTokens + 7);
    for (var i = 0; i < r.nPages; i++) {
      var cls = state[i] === 2 ? "f2" : state[i] === 1 ? "f1" : "fs";
      el("rect", { x: (i % cols) * cell, y: Math.floor(i / cols) * cell, width: cell - gap, height: cell - gap, rx: 1.5, class: cls }, svg);
    }
    svg.setAttribute("aria-label", "Illustration of " + r.nPages + " context pages: " + r.fixedCtxPages + " in the fixed region and " + r.selPages + " selected; the rest stay in storage.");
  }

  function drawPool(p, r) {
    var svg = $("poolbar");
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    var W = 640, barH = 26, lab = 18, H = 2 * (barH + lab) + 34;
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    var scale = W / p.poolGiB;
    function bar(y, unitGiB, count, cls, title) {
      var t = el("text", { x: 0, y: y + 13, "font-size": 12 }, svg);
      t.textContent = title;
      var y0 = y + lab;
      el("rect", { x: 0, y: y0, width: W, height: barH, rx: 4, class: "fs" }, svg);
      var fit = Math.min(count, Math.floor(p.poolGiB / unitGiB + 1e-9));
      var w = unitGiB * scale;
      var drawn = Math.min(fit, 400);
      for (var i = 0; i < drawn; i++) {
        el("rect", { x: i * w + 1, y: y0 + 1, width: Math.max(0.5, w - 2), height: barH - 2, rx: w > 6 ? 3 : 0.5, class: cls }, svg);
      }
      return fit;
    }
    var fitShared = bar(0, r.wholeGiB, p.contexts, "f2", "Whole contexts, each shared by its " + p.requestsPerContext + " request(s)");
    var fitPriv = bar(barH + lab + 8, r.viewGiB, r.nReq, "f1", "Private selected views, one per request");
    var t = el("text", { x: 0, y: H - 4, "font-size": 11, class: "t2" }, svg);
    t.textContent = "Bar width = the " + p.poolGiB.toFixed(1) + " GiB pool. Each block is one context or one view that fits whole.";
    svg.setAttribute("aria-label", "GPU pool of " + p.poolGiB.toFixed(1) + " GiB. Whole contexts: " + fitShared + " of " + p.contexts + " fit. Selected views: " + fitPriv + " of " + r.nReq + " fit.");
    var reqShared = Math.min(p.contexts, fitShared) * p.requestsPerContext;
    $("pool-note").textContent = "Whole contexts: " + fitShared + " of " + p.contexts + " contexts fit, so up to " + reqShared + " of " + r.nReq +
      " requests can run. Selected views: " + fitPriv + " of " + r.nReq + " requests fit. Shared prefixes need " + gib(r.sharedDemandGiB) +
      " in total, private views " + gib(r.privateDemandGiB) + ".";
  }

  function update() {
    var p = read();
    var r = M.compute(p);
    $("o-kt").textContent = p.kTarget + " KiB/token";
    $("o-len").textContent = (p.contextTokens / 1000) + "K tokens";
    $("o-budget").textContent = Math.round(p.budget * 100) + "%";
    $("o-prefix").textContent = p.prefixTokens;
    $("o-pool").textContent = p.poolGiB.toFixed(1) + " GiB";
    $("o-bw").textContent = p.bandwidthGBs + " GB/s";
    $("o-host").textContent = p.hostGiB + " GiB";
    $("o-ctx").textContent = p.contexts;
    $("o-rpc").textContent = p.requestsPerContext;
    $("o-stored").textContent = p.storedContexts;
    $("o-fixed").textContent = "Now " + r.fixedTokens + " tokens, f = " + pct(r.f) + " of the context.";

    var html = "";
    html += stat("Bytes per request, whole context", gib(r.wholeGiB), secs(r.tWhole) + " at " + p.bandwidthGBs + " GB/s");
    html += stat("Bytes per request, selected pages", gib(r.viewGiB), secs(r.tView) + " (" + r.selPages + " pages + fixed region)");
    html += stat("Selected pages + draft cache", p.kDraft ? gib(r.pagesPlusDraftGiB) : "no draft", p.kDraft ? secs(r.tViewDraft) + ", draft cache " + gib(r.draftGiB) : "selector reads no KV");
    html += stat("rho = b + f + kD/kT", r.rho.toFixed(3), "view " + r.rhoView.toFixed(3) + (p.kDraft ? " + draft " + r.draftRatio.toFixed(3) : ""));
    html += stat("Whole contexts that fit", r.fitWhole.toFixed(1), "pool / whole context, each shared by its " + p.requestsPerContext + " request(s)");
    html += stat("Selected views that fit", r.fitView.toFixed(1), "pool / view, one view per request (no question tokens)");
    html += stat("Private views, in units of one shared prefix", r.crossover.toFixed(2), r.crossover < 1 ? "below 1, private views use less memory" : "1 or more, one shared prefix uses less memory");
    $("outputs").innerHTML = html;

    var fh = $("flag-host");
    if (r.hostOverflow) {
      fh.hidden = false;
      fh.innerHTML = "<strong>Stored contexts exceed the host buffer.</strong> " + p.storedContexts + " whole contexts need " + gib(r.hostWholeGiB) +
        " of host memory against " + p.hostGiB + " GiB. A whole-context host tier must evict, and a request whose context was evicted falls back to recompute. The page store stays in storage and still serves selected pages." +
        (p.kDraft ? " The draft's stores add " + gib(r.hostDraftGiB) + "." : "");
    } else {
      fh.hidden = true;
    }
    var fc = $("flag-cross");
    fc.hidden = false;
    fc.innerHTML = r.crossover < 1
      ? "With " + p.requestsPerContext + " request(s) per context, private views hold " + pct(r.crossover) + " of one shared whole prefix, so they use less pool memory."
      : "With " + p.requestsPerContext + " requests per context, the private views add up to " + r.crossover.toFixed(2) + " whole prefixes. One shared whole prefix uses less pool memory here.";

    drawStrip(p, r);
    drawPool(p, r);
  }

  function fillMeasured() {
    var tb = document.querySelector("#measured tbody");
    D.measured.forEach(function (m) {
      var tr = document.createElement("tr");
      var a = document.createElement("td"); a.textContent = m.hw;
      var b = document.createElement("td"); b.textContent = m.text;
      tr.appendChild(a); tr.appendChild(b); tb.appendChild(tr);
    });
  }

  ["target", "kt-custom", "draft", "len", "budget", "prefix", "pool", "bw", "host", "ctx", "rpc", "stored"].forEach(function (id) {
    $(id).addEventListener("input", update);
    $(id).addEventListener("change", update);
  });
  fillMeasured();
  update();
})();

// Back-of-the-envelope model of Index-KV memory and transfer. Not a measurement.
// Pure functions, no DOM, so it can be tested outside a browser.
// Units: KV sizes in KiB per token, memory in GiB (2^30 bytes), bandwidth in GB/s (1e9 bytes/s).
(function (root) {
  "use strict";
  var PAGE = 64, TAIL = 512, KIB = 1024, GIB = 1073741824;

  function compute(p) {
    var L = p.contextTokens;
    var nPages = Math.ceil(L / PAGE);
    // Fixed region: prompt prefix + first context page + last 512 context tokens.
    var tailPages = Math.min(Math.ceil(TAIL / PAGE), Math.max(0, nPages - 1));
    var fixedCtxPages = Math.min(nPages, 1 + tailPages);
    var freePages = Math.max(0, nPages - fixedCtxPages);
    var selPages = Math.round(p.budget * freePages);
    var viewTokens = p.prefixTokens + PAGE * (fixedCtxPages + selPages);
    var fixedTokens = p.prefixTokens + PAGE * fixedCtxPages;
    var f = fixedTokens / L;
    var rhoView = viewTokens / L;
    var draftRatio = p.kDraft > 0 ? p.kDraft / p.kTarget : 0;
    var rho = rhoView + draftRatio;

    var wholeBytes = L * p.kTarget * KIB;
    var viewBytes = viewTokens * p.kTarget * KIB;
    var draftBytes = L * p.kDraft * KIB;
    var bw = p.bandwidthGBs * 1e9;
    var poolBytes = p.poolGiB * GIB;

    var nReq = p.contexts * p.requestsPerContext;
    var sharedDemand = p.contexts * wholeBytes;      // one whole prefix per context, shared by its requests
    var privateDemand = nReq * viewBytes;            // one private selected view per request
    var hostWhole = p.storedContexts * L * p.kTarget * KIB;
    var hostDraft = p.storedContexts * L * p.kDraft * KIB;

    return {
      nPages: nPages, fixedCtxPages: fixedCtxPages, freePages: freePages, selPages: selPages,
      fixedTokens: fixedTokens, viewTokens: viewTokens, f: f, rhoView: rhoView, draftRatio: draftRatio, rho: rho,
      wholeGiB: wholeBytes / GIB, viewGiB: viewBytes / GIB, draftGiB: draftBytes / GIB,
      pagesPlusDraftGiB: (viewBytes + draftBytes) / GIB,
      tWhole: wholeBytes / bw, tView: viewBytes / bw, tViewDraft: (viewBytes + draftBytes) / bw,
      fitWhole: poolBytes / wholeBytes, fitView: poolBytes / viewBytes,
      nReq: nReq,
      sharedDemandGiB: sharedDemand / GIB, privateDemandGiB: privateDemand / GIB,
      crossover: p.requestsPerContext * rhoView, // private views use less memory than one shared prefix while < 1
      hostWholeGiB: hostWhole / GIB, hostDraftGiB: hostDraft / GIB,
      hostOverflow: hostWhole > p.hostGiB * GIB
    };
  }

  // Deterministic pseudo-random choice of pages, in short runs, for the illustration only.
  function illustrativeSelection(nPages, fixedCtxPages, selPages, seed) {
    var s = seed >>> 0 || 1;
    function rnd() { s = (s + 0x6D2B79F5) >>> 0; var t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }
    var state = new Array(nPages);
    for (var i = 0; i < nPages; i++) state[i] = 0;
    state[0] = 2;
    for (var j = 1; j < fixedCtxPages; j++) state[nPages - j] = 2;
    var left = selPages, guard = 0;
    while (left > 0 && guard < 100000) {
      guard++;
      var start = Math.floor(rnd() * nPages), run = 1 + Math.floor(rnd() * 4);
      for (var k = 0; k < run && left > 0; k++) {
        var q = start + k;
        if (q < nPages && state[q] === 0) { state[q] = 1; left--; }
      }
    }
    return state; // 0 not loaded, 1 selected, 2 fixed region
  }

  root.IKVModel = { compute: compute, illustrativeSelection: illustrativeSelection, PAGE: PAGE, TAIL: TAIL };
})(typeof window !== "undefined" ? window : this);

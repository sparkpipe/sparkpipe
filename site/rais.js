(function () {
  var ko = document.documentElement.lang === "ko";
  var COMPARE_COLORS = [
    "#f97316", "#38bdf8", "#4ade80", "#c084fc", "#fbbf24", "#fb7185",
    "#2dd4bf", "#a78bfa", "#facc15", "#60a5fa", "#34d399", "#f472b6"
  ];
  var T = ko ? {
    loading: "RAIS 데이터를 불러오는 중…",
    err: "rais-data.json을 불러오지 못했습니다.",
    hwSummary: function (h) {
      var sysPart = (h.nvme_bw_gb_s_per_rank != null && h.ram_gib_per_rank != null)
        ? (" · NVMe " + h.nvme_bw_gb_s_per_rank + " GB/s · RAM " + h.ram_gib_per_rank + " GiB (OS " + h.os_reserve_gib_per_rank + " GiB)")
        : "";
      return h.ranks + "랭크 · 랭크당 메모리 " + h.mem_bw_gb_s_per_rank + " GB/s (합계 " + Math.round(h.ranks * h.mem_bw_gb_s_per_rank).toLocaleString("en-US") + " GB/s) · BF16/FP8/FP4 " + h.bf16_tflops_per_rank + "/" + h.fp8_tflops_per_rank + "/" + h.fp4_tflops_per_rank + " TFLOPS · 네트워크 " + h.net_bw_gb_s_per_rank + " GB/s (" + h.net_hop_us + " µs)" + sysPart;
    },
    statusLabels: {
      VALID: "인증 완료",
      PARTIAL: "부분 바스켓 (진행 중)",
      INVALID: "무효 (게이트 실패)",
      UNVERIFIED: "부분 실측",
      PENDING: "스윕 대기 (0점)",
      STAGING: "추론 구동 대기 (0점)"
    },
    trackLabels: {
      core: "핵심",
      qualified: "검증",
      verifying: "검증 중",
      staging: "드라이버 준비"
    },
    sweepBadge: function (m) {
      if (m.status === "VALID") return "VALID (" + (m.measured_count || 15) + "/15)";
      if (m.status === "INVALID") return "INVALID (" + ((m.failed_gates && m.failed_gates.length) ? m.failed_gates.join(", ") : "게이트 실패") + ")";
      if (m.status === "STAGING") return m.status_note_ko || m.status_note || "드라이버 준비";
      if (m.track === "verifying") return "검증 중 · 스윕 대기";
      return "스윕 대기";
    },
    kpiHw: "선택한 하드웨어",
    kpiCoverage: "가중치 보유 · 인증 모델",
    kpiRais: "엄격 플릿 RAIS (미구동=0)",
    kpiRaisPending: "부분 RAIS (미인증)",
    kpiRoi: "최우선 최적화 여지",
    pendingShort: "스윕 대기",
    pendingCell: "–",
    noMeasured: "조건에 맞는 모델이 없습니다.",
    selectModel: "어느 모델 행이든 클릭하면 모델별 RAIS 추이 차트, 실제 측정 결과, 5개 축, 15개 세부 지표, 4개 정확성 게이트가 바로 펼쳐집니다.",
    pillars: [
      ["P1", "단일 스트림 디코드 (22.5%)"],
      ["P2", "추측 디코딩 (22.5%)"],
      ["P3", "배치·동시성 확장 (22.5%)"],
      ["P4", "프리필·멀티턴 에이전트 (22.5%)"],
      ["P5", "운영·시스템 물리 (10%)"]
    ],
    b1Floor: "B1 루프라인 하한",
    pf8kFloor: "8K 프리필 하한",
    overlapMax: "최대 중첩 이득",
    measuredB1: "실측 디코드 B1",
    measuredSpec: "추측 디코딩 (B1 / B8)",
    measuredBatch: "배치 확장 (B4 → B64)",
    measured8k: "프리필 & 웜 TTFT",
    measuredSys: "운영·시스템 물리",
    subPending: "스윕 대기",
    modelHistTitle: "모델별 RAIS 힐클라이밍 추이",
    gatesLabel: "이진 정확성 게이트",
    stagingInfo: "순수 C11 + skl2 TP16 서빙 드라이버와 순수 C 패커가 main에 반영되어 16× GB10 플릿 RAIS 검증을 기다리고 있습니다.",
    bottlenecks: {
      bringup: "0→1 첫 추론 구동",
      memory: "메모리 대역폭", network: "네트워크 집합통신", compute: "연산",
      speculation: "추측 디코딩", jitter: "지터", capacity_cap: "동시성 상한",
      storage: "NVMe 부팅", memory_footprint: "KV 메모리 점유", determinism: "배치 비트 일치", unknown: "–"
    },
    submetricLabels: {
      p1a_short_b1: "1a 짧은 컨텍스트 B1 (C=256)", p1b_long_b1: "1b 긴 컨텍스트 B1 (64K–128K)", p1c_tail_jitter: "1c 꼬리 지터 (p50/p99 ITL)",
      p2a_spec_acceptance: "2a 추측 수락률 (α vs 4.0)", p2b_verify_b1: "2b-i B1 검증·드래프트 효율 (1/V)", p2b_verify_b8: "2b-ii B8 배치 검증 효율 (1/V)",
      p3a_interactive_batch: "3a 대화형 배치 (B=4,8,16 + SLA)", p3b_high_concurrency: "3b 고동시성 포화 (B=32,64)", p3c_long_ctx_batch: "3c 긴 컨텍스트 배치 (B=8 @ 32K–64K)",
      p4a_cold_prefill_8k: "4a 콜드 프리필 (8K)", p4b_long_cold_prefill: "4b 긴 콜드 프리필 (32K/128K+)", p4c_multiturn_prefix_ttft: "4c 멀티턴 프리픽스·상태 재사용 TTFT",
      p5a_cold_boot: "5a 콜드 부트·스왑 효율 (NVMe 하한)", p5b_memory_efficiency: "5b 가용 KV 메모리 효율", p5c_batch_invariance: "5c 배치 크기 비트 불변성"
    },
    noRoi: "이 하드웨어 프로필에 등록된 실측 결과가 아직 없어 ROI 순위가 비어 있습니다.",
    modelsShown: function (n, total) { return total + "개 모델 중 " + n + "개 표시"; },
    trackPillNames: { all: "전체 모델", scored: "채점 완료", basket: "지수 바스켓", core: "핵심", qualified: "검증", verifying: "검증 중", staging: "드라이버 준비" }
  } : {
    loading: "Loading RAIS scorecard data…",
    err: "Failed to load rais-data.json.",
    hwSummary: function (h) {
      var sysPart = (h.nvme_bw_gb_s_per_rank != null && h.ram_gib_per_rank != null)
        ? (" · NVMe " + h.nvme_bw_gb_s_per_rank + " GB/s · RAM " + h.ram_gib_per_rank + " GiB (OS " + h.os_reserve_gib_per_rank + " GiB)")
        : "";
      return h.ranks + " rank" + (h.ranks === 1 ? "" : "s") + " · " + h.mem_bw_gb_s_per_rank + " GB/s/rank (" + Math.round(h.ranks * h.mem_bw_gb_s_per_rank).toLocaleString("en-US") + " GB/s agg) · BF16/FP8/FP4 " + h.bf16_tflops_per_rank + "/" + h.fp8_tflops_per_rank + "/" + h.fp4_tflops_per_rank + " TFLOPS · Net " + h.net_bw_gb_s_per_rank + " GB/s (" + h.net_hop_us + " µs hop)" + sysPart;
    },
    statusLabels: {
      VALID: "Certified VALID",
      PARTIAL: "Partial basket (in progress)",
      INVALID: "INVALID (gate failed)",
      UNVERIFIED: "Partial receipts",
      PENDING: "Pending sweep (0 pts)",
      STAGING: "Awaiting bring-up (0 pts)"
    },
    trackLabels: {
      core: "Core",
      qualified: "Qualified",
      verifying: "Verifying",
      staging: "Staged"
    },
    sweepBadge: function (m) {
      if (m.status === "VALID") return "VALID (" + (m.measured_count || 15) + "/15)";
      if (m.status === "INVALID") return "INVALID (" + ((m.failed_gates && m.failed_gates.length) ? m.failed_gates.join(", ") : "gate failed") + ")";
      if (m.status === "STAGING") return m.status_note || "Driver + Packer Ready";
      if (m.track === "verifying") return "Verifying · Pending sweep";
      return "Pending sweep";
    },
    kpiHw: "Selected hardware",
    kpiCoverage: "Weight-backed & certified",
    kpiRais: "Strict Fleet RAIS (unrun = 0)",
    kpiRaisPending: "Partial RAIS (unverified)",
    kpiRoi: "Top ROI headroom",
    pendingShort: "Pending sweep",
    pendingCell: "–",
    noMeasured: "No models match the active filters.",
    selectModel: "Click any model row to expand its per-model hill-climb chart, actual measured results, 5 pillars, 15 sub-metrics, and 4 correctness gates inline.",
    pillars: [
      ["P1", "Single-Stream Decode (22.5%)"],
      ["P2", "Speculation (22.5%)"],
      ["P3", "Batch & Concurrency (22.5%)"],
      ["P4", "Prefill & Multi-Turn (22.5%)"],
      ["P5", "Operational & Systems (10%)"]
    ],
    b1Floor: "B1 roofline floor",
    pf8kFloor: "8K prefill floor",
    overlapMax: "Max overlap gain",
    measuredB1: "Measured Decode B1",
    measuredSpec: "Speculation (B1 / B8)",
    measuredBatch: "Batch Scaling (B4 → B64)",
    measured8k: "Prefill & Warm TTFT",
    measuredSys: "Operational & Systems",
    subPending: "Pending",
    modelHistTitle: "Per-Model RAIS Hill-Climb History",
    gatesLabel: "Binary correctness gates",
    stagingInfo: "Pure C11 + skl2 TP16 serving driver and pure-C packer are landed on main and staged for 16× GB10 fleet RAIS qualification.",
    bottlenecks: {
      bringup: "0->1 bring-up",
      memory: "memory", network: "network", compute: "compute",
      speculation: "speculation", jitter: "jitter", capacity_cap: "capacity_cap",
      storage: "storage", memory_footprint: "memory_footprint", determinism: "determinism", unknown: "–"
    },
    submetricLabels: {
      p1a_short_b1: "1a Short-ctx B1 (C=256)", p1b_long_b1: "1b Long-ctx B1 (64K–128K)", p1c_tail_jitter: "1c Tail Jitter (p50/p99 ITL)",
      p2a_spec_acceptance: "2a Spec Acceptance (α vs 4.0)", p2b_verify_b1: "2b-i B1 Verify & Draft Eff (1/V)", p2b_verify_b8: "2b-ii B8 Batched Verify Eff (1/V)",
      p3a_interactive_batch: "3a Interactive Batch (B=4,8,16 + SLA)", p3b_high_concurrency: "3b High-Concurrency (B=32,64)", p3c_long_ctx_batch: "3c Long-Ctx Batch (B=8 @ 32K–64K)",
      p4a_cold_prefill_8k: "4a Cold Prefill (8K)", p4b_long_cold_prefill: "4b Long Cold Prefill (32K/128K+)", p4c_multiturn_prefix_ttft: "4c Multi-Turn Prefix Reuse TTFT",
      p5a_cold_boot: "5a Cold Boot / Model Swap Eff", p5b_memory_efficiency: "5b Usable KV Memory Eff", p5c_batch_invariance: "5c Batch-Size Bit-Invariance"
    },
    noRoi: "No measured runs on this profile yet.",
    modelsShown: function (n, total) { return "Showing " + n + " of " + total + " models"; },
    trackPillNames: { all: "All Supported", scored: "Scored", basket: "Index Basket", core: "Core", qualified: "Qualified", verifying: "Verifying", staging: "Staged Drivers" }
  };

  var svgNS = "http://www.w3.org/2000/svg";
  function el(id) { return document.getElementById(id); }
  function mk(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }
  function sEl(tag, attrs) {
    var n = document.createElementNS(svgNS, tag);
    Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, String(attrs[k])); });
    return n;
  }
  function fmtScore(v) { return (v == null || isNaN(v)) ? T.pendingCell : Number(v).toFixed(1); }
  function fmtTok(v) {
    if (v == null || isNaN(v)) return T.pendingCell;
    return v >= 100 ? Math.round(v).toLocaleString("en-US") : Number(v).toFixed(1);
  }
  function bnLabel(code) { return T.bottlenecks[code] || code || "–"; }
  function fmtDelta(a, b) {
    if (a == null || b == null) return { text: "–", cls: "flat" };
    var d = a - b;
    if (Math.abs(d) < 0.05) return { text: "0.0", cls: "flat" };
    return { text: (d > 0 ? "+" : "") + d.toFixed(1), cls: d > 0 ? "up" : "down" };
  }

  var DATA = null;
  var state = {
    hw: "16x-gb10-1x100g",
    track: "all",
    search: "",
    sort: "rais",
    expanded: null,
    histView: "fleet",
    histModel: "kimi-k3.1-pro",
    compareModels: ["kimi-k3.1-pro", "kimi-k3", "glm-5.3", "glm-5.3-flash", "deepseek-v4.1-flash", "k-exaone-2.0"],
    histIdx: -1
  };

  function currentProfile() {
    if (!DATA) return null;
    if (state.hw === DATA.hardware.name) {
      return { hardware: DATA.hardware, fleet: DATA.fleet, models: DATA.models, roi_top: DATA.roi_top };
    }
    return (DATA.profiles && DATA.profiles[state.hw]) || null;
  }

  function catalogForProfile(prof) {
    var baseCat = (DATA && DATA.catalog) || [];
    if (state.hw === DATA.hardware.name && baseCat.length) return baseCat;
    var metaById = {};
    baseCat.forEach(function (c) { metaById[c.id] = c; });
    return (prof.models || []).map(function (m) {
      var meta = metaById[m.model] || {};
      var failed = m.failed_gates || [];
      return {
        id: m.model,
        name: meta.name || m.model,
        publisher: meta.publisher || "",
        publisher_ko: meta.publisher_ko || meta.publisher || "",
        license: meta.license || "",
        license_url: meta.license_url || null,
        checkpoint: meta.checkpoint || null,
        checkpoint_date: meta.checkpoint_date || null,
        supported_checkpoints: meta.supported_checkpoints || [],
        checkpoint_note: meta.checkpoint_note || null,
        checkpoint_note_ko: meta.checkpoint_note_ko || null,
        aliases: meta.aliases || [],
        context: meta.context || (m.context_tokens >= 1048576 ? Math.round(m.context_tokens / 1048576) + "M" : Math.round((m.context_tokens || 0) / 1024) + "K"),
        track: meta.track || "qualified",
        listing: meta.listing || "listed",
        in_basket: true,
        precision: meta.precision || m.dtype || "",
        drafter: meta.drafter || "",
        status: m.status,
        rais: m.rais != null ? m.rais : m.raw_rais,
        raw_rais: m.raw_rais,
        base_r: m.base_r,
        delta_vs_base: null,
        pillars: m.pillars,
        submetric_scores: m.submetric_scores,
        submetric_bottlenecks: m.submetric_bottlenecks,
        measured_submetrics: m.measured_submetrics || [],
        measured_count: m.measured_count || 0,
        rooflines: m.rooflines,
        raw_metrics: m.raw_metrics || {},
        gates: m.status === "VALID" || m.status === "INVALID" ? {
          prose_exact: failed.indexOf("prose_exact") < 0,
          code_exact: failed.indexOf("code_exact") < 0,
          prefix_exact: failed.indexOf("prefix_exact") < 0,
          errors: failed.indexOf("errors") < 0 ? 0 : 1
        } : null,
        failed_gates: failed,
        tier: m.tier,
        fleet_weight_pct: m.fleet_weight_pct,
        dtype: m.dtype,
        stack_badge: m.stack_badge || (prof.fleet && prof.fleet.stack_badge),
        receipt: m.receipt,
        history: []
      };
    });
  }

  function modelDecode(m) {
    var raw = m.raw_metrics || {};
    if (raw.b1_short_tok_s != null) return raw.b1_short_tok_s;
    return m.perf_decode != null ? m.perf_decode : null;
  }

  function modelPrefill(m) {
    var raw = m.raw_metrics || {};
    if (raw.prefill_8k_tok_s != null) return raw.prefill_8k_tok_s;
    if (raw.prefill_32k_tok_s != null) return raw.prefill_32k_tok_s;
    return m.perf_prefill != null ? m.perf_prefill : null;
  }

  function updateTrackPills(all) {
    var counts = {
      all: all.length,
      scored: all.filter(function (m) { return m.rais != null; }).length,
      basket: all.filter(function (m) { return m.in_basket; }).length,
      core: all.filter(function (m) { return m.track === "core"; }).length,
      qualified: all.filter(function (m) { return m.track === "qualified"; }).length,
      verifying: all.filter(function (m) { return m.track === "verifying"; }).length,
      staging: all.filter(function (m) { return m.track === "staging"; }).length
    };
    var btns = document.querySelectorAll("[data-rais-track]");
    Array.prototype.forEach.call(btns, function (btn) {
      var k = btn.getAttribute("data-rais-track");
      var lbl = T.trackPillNames[k] || k;
      btn.textContent = lbl + " (" + (counts[k] || 0) + ")";
    });
  }

  function filterAndSort(all) {
    var q = (state.search || "").trim().toLowerCase();
    var trackOrder = { core: 0, qualified: 1, verifying: 2, staging: 3 };
    var filtered = all.filter(function (m) {
      if (state.track === "scored" && m.rais == null) return false;
      if (state.track === "basket" && !m.in_basket) return false;
      if (state.track === "core" && m.track !== "core") return false;
      if (state.track === "qualified" && m.track !== "qualified") return false;
      if (state.track === "verifying" && m.track !== "verifying") return false;
      if (state.track === "staging" && m.track !== "staging") return false;
      if (q) {
        var hay = [
          m.id, m.name, m.publisher, m.publisher_ko, m.precision, m.drafter, m.license, m.track,
          m.checkpoint, m.checkpoint_date, (m.supported_checkpoints || []).join(" "),
          m.checkpoint_note, m.checkpoint_note_ko, (m.aliases || []).join(" ")
        ].join(" ").toLowerCase();
        var qNorm = q.replace(/dsv4\.?1/g, "deepseek-v4.1");
        if (hay.indexOf(q) < 0 && hay.indexOf(qNorm) < 0) return false;
      }
      return true;
    });
    if (state.sort === "catalog") return filtered;
    return filtered.slice().sort(function (a, b) {
      if (state.sort === "name") return a.name.localeCompare(b.name);
      if (state.sort === "rais") {
        var ar = a.rais != null ? a.rais : -1;
        var br = b.rais != null ? b.rais : -1;
        if (br !== ar) return br - ar;
        return (trackOrder[a.track] || 9) - (trackOrder[b.track] || 9);
      }
      if (state.sort === "delta") {
        var ad = a.delta_vs_base != null ? a.delta_vs_base : -999;
        var bd = b.delta_vs_base != null ? b.delta_vs_base : -999;
        if (bd !== ad) return bd - ad;
        return (b.rais || -1) - (a.rais || -1);
      }
      if (state.sort === "decode") {
        var ax = modelDecode(a) != null ? modelDecode(a) : -1;
        var bx = modelDecode(b) != null ? modelDecode(b) : -1;
        return bx - ax;
      }
      if (state.sort === "prefill") {
        var ap = modelPrefill(a) != null ? modelPrefill(a) : -1;
        var bp = modelPrefill(b) != null ? modelPrefill(b) : -1;
        return bp - ap;
      }
      return 0;
    });
  }

  function buildSparkline(m) {
    var pts = (m.history || []).filter(function (p) { return p.rais != null; });
    if (pts.length < 2) {
      return mk("span", "muted mono", pts.length === 1 ? pts[0].label : "–");
    }
    var W = 86, H = 24, pad = 3;
    var vals = pts.map(function (p) { return p.rais; });
    var minV = Math.min.apply(null, vals);
    var maxV = Math.max.apply(null, vals);
    if (maxV - minV < 4) { minV -= 2; maxV += 2; }
    var coords = pts.map(function (p, i) {
      var x = pad + (i / (pts.length - 1)) * (W - pad * 2);
      var y = pad + (1 - (p.rais - minV) / (maxV - minV)) * (H - pad * 2);
      return [x, y];
    });
    var svg = sEl("svg", { viewBox: "0 0 " + W + " " + H, class: "rais-spark", role: "img", "aria-label": m.id + " RAIS trend" });
    var title = sEl("title");
    title.textContent = pts[0].label + " " + pts[0].rais.toFixed(1) + " → " + pts[pts.length - 1].label + " " + pts[pts.length - 1].rais.toFixed(1);
    svg.appendChild(title);
    svg.appendChild(sEl("polyline", {
      fill: "none",
      stroke: "#f97316",
      "stroke-width": 1.8,
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
      points: coords.map(function (c) { return c[0].toFixed(1) + "," + c[1].toFixed(1); }).join(" ")
    }));
    var first = coords[0], last = coords[coords.length - 1];
    svg.appendChild(sEl("circle", { cx: first[0].toFixed(1), cy: first[1].toFixed(1), r: 2, fill: "#94a3b8" }));
    svg.appendChild(sEl("circle", { cx: last[0].toFixed(1), cy: last[1].toFixed(1), r: 2.6, fill: "#4ade80" }));
    return svg;
  }

  function buildModelHistorySvg(m) {
    var pts = (m.history || []).filter(function (p) { return p.rais != null; });
    if (pts.length < 2) return null;
    var W = 780, H = 200, padL = 40, padR = 24, padT = 16, padB = 38;
    var plotW = W - padL - padR, plotH = H - padT - padB;
    var series = [
      { label: "RAIS", color: "#f97316", width: 2.8, get: function (p) { return p.rais; } },
      { label: "Base R", color: "#e2e8f0", width: 1.8, dash: "4 3", get: function (p) { return p.base_r; } },
      { label: "P1", color: "#38bdf8", width: 1.5, get: function (p) { return p.pillars && p.pillars[0]; } },
      { label: "P2", color: "#c084fc", width: 1.5, get: function (p) { return p.pillars && p.pillars[1]; } },
      { label: "P3", color: "#fbbf24", width: 1.5, get: function (p) { return p.pillars && p.pillars[2]; } },
      { label: "P4", color: "#fb7185", width: 1.5, get: function (p) { return p.pillars && p.pillars[3]; } },
      { label: "P5", color: "#2dd4bf", width: 1.5, get: function (p) { return p.pillars && p.pillars[4]; } }
    ];
    var vals = [];
    series.forEach(function (sr) {
      pts.forEach(function (p) { var v = sr.get(p); if (v != null && !isNaN(v)) vals.push(v); });
    });
    var minV = vals.length ? Math.floor(Math.max(0, Math.min.apply(null, vals) - 5) / 5) * 5 : 0;
    var maxV = vals.length ? Math.ceil(Math.min(100, Math.max.apply(null, vals) + 5) / 5) * 5 : 100;
    if (maxV - minV < 15) { minV = Math.max(0, minV - 5); maxV = Math.min(100, maxV + 5); }
    function xPos(i) { return padL + (i / (pts.length - 1)) * plotW; }
    function yPos(v) { return padT + (1 - (v - minV) / (maxV - minV)) * plotH; }

    var wrap = mk("div", "rais-hist-box");
    var head = mk("div", "rais-meta-row");
    head.appendChild(mk("span", "label", T.modelHistTitle + " · " + m.id));
    var leg = mk("div", "rais-hist-legend");
    series.forEach(function (sr) {
      var lv = sr.get(pts[pts.length - 1]);
      if (lv == null) return;
      var sp = mk("span");
      var dot = mk("i", "rais-hist-dot");
      dot.style.background = sr.color;
      sp.appendChild(dot);
      sp.appendChild(document.createTextNode(sr.label + ": " + lv.toFixed(1)));
      leg.appendChild(sp);
    });
    head.appendChild(leg);
    wrap.appendChild(head);

    var svgWrap = mk("div", "rais-hist-svg-wrap");
    var svg = sEl("svg", { viewBox: "0 0 " + W + " " + H, class: "rais-hist-svg", role: "img", "aria-label": m.id + " RAIS hill-climb chart" });
    for (var t = 0; t <= 4; t++) {
      var tv = minV + (t / 4) * (maxV - minV);
      var ty = yPos(tv);
      svg.appendChild(sEl("line", { x1: padL, y1: ty, x2: W - padR, y2: ty, stroke: "rgba(148,163,184,0.18)", "stroke-width": 1 }));
      var tl = sEl("text", { x: padL - 7, y: ty + 4, "text-anchor": "end", fill: "#94a3b8", "font-size": 10.5, "font-family": "var(--mono)" });
      tl.textContent = tv.toFixed(0);
      svg.appendChild(tl);
    }
    series.forEach(function (sr) {
      var pStr = [];
      pts.forEach(function (p, i) {
        var v = sr.get(p);
        if (v != null && !isNaN(v)) pStr.push(xPos(i).toFixed(1) + "," + yPos(v).toFixed(1));
      });
      if (pStr.length > 1) {
        var attrs = { fill: "none", stroke: sr.color, "stroke-width": sr.width, "stroke-linejoin": "round", "stroke-linecap": "round", points: pStr.join(" ") };
        if (sr.dash) attrs["stroke-dasharray"] = sr.dash;
        svg.appendChild(sEl("polyline", attrs));
      }
      if (sr.label === "RAIS") {
        pts.forEach(function (p, i) {
          var v = sr.get(p);
          if (v == null) return;
          var cx = xPos(i), cy = yPos(v);
          svg.appendChild(sEl("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: i === pts.length - 1 ? 4.5 : 3.2, fill: p.status === "VALID" ? sr.color : "#0f172a", stroke: sr.color, "stroke-width": 1.8 }));
          var vl = sEl("text", { x: cx.toFixed(1), y: (cy - 8).toFixed(1), "text-anchor": "middle", fill: "#f8fafc", "font-size": 9.5, "font-family": "var(--mono)" });
          vl.textContent = v.toFixed(1);
          svg.appendChild(vl);
        });
      }
    });
    pts.forEach(function (p, i) {
      var x = xPos(i);
      var lbl = sEl("text", { x: x.toFixed(1), y: H - padB + 16, "text-anchor": "middle", fill: i === pts.length - 1 ? "#f8fafc" : "#94a3b8", "font-size": 10, "font-family": "var(--mono)" });
      lbl.textContent = p.label;
      svg.appendChild(lbl);
      var dt = sEl("text", { x: x.toFixed(1), y: H - padB + 29, "text-anchor": "middle", fill: "#64748b", "font-size": 9, "font-family": "var(--mono)" });
      dt.textContent = (p.utc || "").slice(5, 10);
      svg.appendChild(dt);
    });
    svgWrap.appendChild(svg);
    wrap.appendChild(svgWrap);
    return wrap;
  }

  function buildExpandPanel(m, prof) {
    var panel = mk("div", "rais-expand-panel");

    // 1. Header
    var head = mk("div", "rais-detail-head");
    var left = mk("div");
    var h3 = mk("h3", "mono", m.name + " (" + m.id + ") · " + prof.hardware.name);
    left.appendChild(h3);
    var sub = mk("p", "rais-detail-sub");
    var metaBits = [];
    if (m.checkpoint) {
      var ckTxt = m.checkpoint;
      var other = (m.supported_checkpoints || []).filter(function (c) { return c !== m.checkpoint_date; });
      if (other.length) ckTxt += (ko ? " (" + other.join(", ") + " 호환)" : " (also supports " + other.join(", ") + ")");
      metaBits.push(ckTxt);
    }
    if (m.publisher) metaBits.push(ko ? (m.publisher_ko || m.publisher) : m.publisher);
    if (m.context) metaBits.push(m.context + " ctx");
    if (m.precision) metaBits.push(m.precision);
    if (m.drafter) metaBits.push("Drafter: " + m.drafter);
    if (m.tier) metaBits.push("Tier " + m.tier + " (" + m.fleet_weight_pct + "%)");
    if (m.receipt) metaBits.push("Receipt: " + m.receipt);
    sub.textContent = metaBits.join(" · ");
    if (m.license_url) {
      sub.appendChild(document.createTextNode(" · "));
      var la = mk("a", "", m.license);
      la.href = m.license_url;
      sub.appendChild(la);
    }
    left.appendChild(sub);
    head.appendChild(left);

    var right = mk("div", "rais-badge-group");
    if (m.stack_badge) right.appendChild(mk("span", "rais-stack-badge", m.stack_badge));
    var badgeCls = m.status === "VALID" ? "rais-badge valid" : (m.status === "INVALID" ? "rais-badge partial" : "rais-badge pending");
    right.appendChild(mk("span", badgeCls, T.sweepBadge(m)));
    head.appendChild(right);
    panel.appendChild(head);

    // 2. Binary correctness gates (if measured)
    if (m.gates) {
      var gRow = mk("div", "rais-gates-row");
      gRow.appendChild(mk("span", "label", T.gatesLabel + ":"));
      [
        ["prose_exact", !!m.gates.prose_exact],
        ["code_exact", !!m.gates.code_exact],
        ["prefix_exact", !!m.gates.prefix_exact],
        ["errors==" + (m.gates.errors || 0), (m.gates.errors || 0) === 0]
      ].forEach(function (g) {
        gRow.appendChild(mk("span", "gate-pill " + (g[1] ? "pass" : "fail"), g[0] + (g[1] ? " ✓" : " ✗")));
      });
      panel.appendChild(gRow);
    }

    // 3. Per-model hill-climb SVG chart
    var histSvg = buildModelHistorySvg(m);
    if (histSvg) panel.appendChild(histSvg);

    // 4. Actual measured results cards
    var raw = m.raw_metrics || {};
    var rf = m.rooflines;
    if (m.rais != null || Object.keys(raw).length) {
      var cards = [];
      var decShort = modelDecode(m);
      var decSub = [];
      if (raw.b1_long_tok_s != null) decSub.push("Long: " + fmtTok(raw.b1_long_tok_s) + " tok/s");
      if (raw.itl_p50_ms != null && raw.itl_p99_ms != null) decSub.push("ITL p50/p99: " + raw.itl_p50_ms.toFixed(1) + "/" + raw.itl_p99_ms.toFixed(1) + " ms");
      cards.push([T.measuredB1, decShort != null ? (fmtTok(decShort) + " tok/s") : "–", decSub.join(" · ") || T.pendingShort]);

      var specVal = raw.b1_spec_tok_s != null ? (fmtTok(raw.b1_spec_tok_s) + " tok/s") : "–";
      var specSub = [];
      if (raw.alpha != null) specSub.push("α=" + Number(raw.alpha).toFixed(2));
      if (raw.verify_v_b1 != null) specSub.push("V_B1=" + Number(raw.verify_v_b1).toFixed(2));
      if (raw.b8_spec_tok_s != null) specSub.push("B8 spec: " + fmtTok(raw.b8_spec_tok_s));
      cards.push([T.measuredSpec, specVal, specSub.join(" · ") || T.pendingShort]);

      var batchTop = raw.b64_tok_s != null ? ("B64: " + fmtTok(raw.b64_tok_s) + " tok/s") : (raw.b8_tok_s != null ? ("B8: " + fmtTok(raw.b8_tok_s) + " tok/s") : "–");
      var bBits = [];
      if (raw.b4_tok_s != null) bBits.push("B4 " + fmtTok(raw.b4_tok_s));
      if (raw.b8_tok_s != null) bBits.push("B8 " + fmtTok(raw.b8_tok_s));
      if (raw.b16_tok_s != null) bBits.push("B16 " + fmtTok(raw.b16_tok_s));
      if (raw.b32_tok_s != null) bBits.push("B32 " + fmtTok(raw.b32_tok_s));
      if (raw.b8_long_tok_s != null) bBits.push("B8@long " + fmtTok(raw.b8_long_tok_s));
      cards.push([T.measuredBatch, batchTop, bBits.join(" · ") || T.pendingShort]);

      var pfVal = modelPrefill(m);
      var pfBits = [];
      if (raw.prefill_32k_tok_s != null) pfBits.push("32K: " + fmtTok(raw.prefill_32k_tok_s) + " tok/s");
      if (raw.warm_ttft_ms != null) pfBits.push("Warm TTFT: " + Math.round(raw.warm_ttft_ms) + " ms");
      cards.push([T.measured8k, pfVal != null ? (fmtTok(pfVal) + " tok/s") : "–", pfBits.join(" · ") || T.pendingShort]);

      if (raw.cold_boot_s != null || raw.usable_kv_gib_per_rank != null || raw.batch_invariant_exact != null) {
        var sysVal = raw.cold_boot_s != null ? ("Boot " + Number(raw.cold_boot_s).toFixed(1) + " s") : "–";
        var sysBits = [];
        if (raw.usable_kv_gib_per_rank != null) sysBits.push("KV: " + Number(raw.usable_kv_gib_per_rank).toFixed(1) + " GiB/rank");
        if (raw.batch_invariant_exact != null) sysBits.push("Batch bit-exact: " + (raw.batch_invariant_exact ? "YES" : "NO"));
        cards.push([T.measuredSys, sysVal, sysBits.join(" · ")]);
      }
      if (rf) {
        cards.push([T.b1Floor, fmtTok(rf.b1_floor_tok_s) + " tok/s", bnLabel(rf.b1_bottleneck) + " · Tc=" + rf.b1_t_c_ms + " Tm=" + rf.b1_t_m_ms + " Tn=" + rf.b1_t_n_ms + " ms"]);
        cards.push([T.pf8kFloor, fmtTok(rf.pf8k_floor_tok_s) + " tok/s", bnLabel(rf.pf8k_bottleneck) + " · " + T.overlapMax + " " + rf.pf8k_overlap_max + "×"]);
      }

      var rawGrid = mk("div", "rais-raw-grid");
      cards.forEach(function (c) {
        var d = mk("div", "rais-rf-card");
        d.appendChild(mk("span", "label", c[0]));
        d.appendChild(mk("strong", "num", c[1]));
        d.appendChild(mk("small", "mono", c[2]));
        rawGrid.appendChild(d);
      });
      panel.appendChild(rawGrid);
    } else {
      if (rf) {
        var rfOnly = mk("div", "rais-raw-grid");
        [
          [T.b1Floor, fmtTok(rf.b1_floor_tok_s) + " tok/s", bnLabel(rf.b1_bottleneck) + " · Tc=" + rf.b1_t_c_ms + " Tm=" + rf.b1_t_m_ms + " Tn=" + rf.b1_t_n_ms + " ms"],
          [T.pf8kFloor, fmtTok(rf.pf8k_floor_tok_s) + " tok/s", bnLabel(rf.pf8k_bottleneck) + " · " + T.overlapMax + " " + rf.pf8k_overlap_max + "×"]
        ].forEach(function (c) {
          var d = mk("div", "rais-rf-card");
          d.appendChild(mk("span", "label", c[0]));
          d.appendChild(mk("strong", "num", c[1]));
          d.appendChild(mk("small", "mono", c[2]));
          rfOnly.appendChild(d);
        });
        panel.appendChild(rfOnly);
      }
      panel.appendChild(mk("p", "rais-detail-sub", T.stagingInfo));
    }

    // 5. Five pillars (when available)
    if (m.pillars && m.pillars.length) {
      var pBars = mk("div", "rais-pillars-grid");
      T.pillars.forEach(function (p, idx) {
        var val = m.pillars[idx];
        var card = mk("div", "rais-pillar-card");
        var top = mk("div", "rais-pillar-top");
        top.appendChild(mk("span", "label", p[0] + " · " + p[1]));
        top.appendChild(mk("strong", "num", val != null ? val.toFixed(1) : "–"));
        card.appendChild(top);
        var track = mk("div", "rais-bar-track");
        var fill = mk("i", "rais-bar-fill" + (val != null && val > 0 ? " on" : ""));
        fill.style.width = (val != null ? Math.max(0, Math.min(100, val)) : 0) + "%";
        track.appendChild(fill);
        card.appendChild(track);
        pBars.appendChild(card);
      });
      panel.appendChild(pBars);
    }

    // 6. All 15 orthogonal sub-metrics (when available)
    if (m.submetric_scores && DATA.submetrics_meta) {
      var subList = mk("div", "rais-sub-grid");
      var measuredSet = {};
      (m.measured_submetrics || []).forEach(function (k) { measuredSet[k] = true; });
      DATA.submetrics_meta.forEach(function (meta) {
        var k = meta.key;
        var hasMeas = !!measuredSet[k];
        var score = m.submetric_scores[k];
        var bn = (m.submetric_bottlenecks && m.submetric_bottlenecks[k]) || "";
        var row = mk("div", "rais-sub-row" + (hasMeas ? " measured" : " unmeasured"));
        row.appendChild(mk("span", "rais-sub-name", T.submetricLabels[k] || meta.label));
        row.appendChild(mk("span", "mono rais-sub-wt", meta.weight_pct + "%"));
        row.appendChild(mk("span", "mono rais-sub-bn", bn ? bnLabel(bn) : T.subPending));
        row.appendChild(mk("strong", "num rais-sub-val", hasMeas && score != null ? score.toFixed(1) : T.subPending));
        subList.appendChild(row);
      });
      panel.appendChild(subList);
    }

    return panel;
  }

  function renderSummary(prof, allCat) {
    var hwEl = el("rais-hw-desc");
    if (hwEl) hwEl.textContent = T.hwSummary(prof.hardware);
    var kpi = el("rais-kpi");
    if (!kpi) return;
    kpi.textContent = "";
    var validCat = allCat.filter(function (m) { return m.status === "VALID"; });
    var basketCat = allCat.filter(function (m) { return m.in_basket; });
    var totModels = prof.fleet.total_models || basketCat.length || allCat.length;
    var valModels = prof.fleet.valid_models != null ? prof.fleet.valid_models : validCat.length;
    var unrunCount = Math.max(0, totModels - valModels);
    Array.prototype.forEach.call(document.querySelectorAll("[data-rais-basket-count]"), function (node) {
      node.textContent = ko ? (totModels + "개 모델") : (totModels + " models");
    });
    var topRoi = prof.roi_top && prof.roi_top.length ? prof.roi_top[0] : null;
    var primaryScore = prof.fleet.rais_strict != null ? prof.fleet.rais_strict : prof.fleet.rais_covered;
    var hasValid = primaryScore != null;
    var covVal = valModels + " VALID / " + totModels;
    var covSub = ko
      ? valModels + "/" + totModels + " 바스켓 인증 (" + (prof.fleet.coverage_pct != null ? prof.fleet.coverage_pct.toFixed(1) : "0.0") + "% 가중치) · 미구동 " + unrunCount + "종"
      : valModels + "/" + totModels + " basket VALID (" + (prof.fleet.coverage_pct != null ? prof.fleet.coverage_pct.toFixed(1) : "0.0") + "% wt) · " + unrunCount + " awaiting bring-up";
    var raisLbl = hasValid ? T.kpiRais : T.kpiRaisPending;
    var raisNum = hasValid ? (primaryScore.toFixed(2) + " / 100") : T.pendingCell;
    var raisSub = hasValid
      ? ((ko ? "구동 평균 " : "Covered mean ") + (prof.fleet.rais_covered != null ? prof.fleet.rais_covered.toFixed(2) : "–") + " · " + (prof.fleet.receipt || ""))
      : T.pendingShort;
    var stackBadge = prof.fleet && prof.fleet.stack_badge;
    [
      [T.kpiHw, prof.hardware.name, prof.hardware.description, stackBadge],
      [T.kpiCoverage, covVal, covSub, null],
      [raisLbl, raisNum, raisSub, null],
      [T.kpiRoi, topRoi ? ("+" + topRoi.fleet_headroom_pts.toFixed(2) + " pts") : T.pendingCell,
        topRoi ? (topRoi.model + " · " + (T.submetricLabels[topRoi.submetric] || topRoi.label)) : T.pendingShort, null]
    ].forEach(function (it) {
      var box = mk("div");
      box.appendChild(mk("p", "label", it[0]));
      box.appendChild(mk("strong", "num", it[1]));
      if (it[3]) box.appendChild(mk("span", "rais-stack-badge", it[3]));
      box.appendChild(mk("span", "", it[2]));
      kpi.appendChild(box);
    });
  }

  function renderTable(prof, allCat) {
    var tbody = el("rais-rows");
    var countEl = el("rais-count");
    if (!tbody) return;
    tbody.textContent = "";
    updateTrackPills(allCat);
    var list = filterAndSort(allCat);
    if (countEl) countEl.textContent = T.modelsShown(list.length, allCat.length);

    if (!list.length) {
      var trEmpty = mk("tr");
      var tdEmpty = mk("td", "muted", T.noMeasured);
      tdEmpty.colSpan = 8;
      trEmpty.appendChild(tdEmpty);
      tbody.appendChild(trEmpty);
      return;
    }

    list.forEach(function (m) {
      var isExp = state.expanded === m.id;
      var tr = mk("tr", "rais-row" + (isExp ? " active expanded" : ""));
      tr.tabIndex = 0;
      tr.id = "row-" + m.id;
      tr.setAttribute("role", "button");
      tr.setAttribute("aria-expanded", isExp ? "true" : "false");

      // Col 1: Model + chevron + badges + meta
      var tdModel = mk("td");
      var nameWrap = mk("div", "rais-model-cell");
      nameWrap.appendChild(mk("span", "rais-chevron", "▸"));
      nameWrap.appendChild(mk("b", "", m.name));
      if (m.checkpoint_date) {
        nameWrap.appendChild(mk("span", "ckpt-badge", m.checkpoint_date));
      }
      nameWrap.appendChild(mk("span", "mono muted", m.id));
      var tCls = m.track === "core" ? "rais-tier-pill tcore" : (m.track === "staging" ? "rais-tier-pill tstage" : "rais-tier-pill");
      nameWrap.appendChild(mk("span", tCls, (T.trackLabels[m.track] || m.track) + (m.tier ? (" · T" + m.tier) : "")));
      if (m.stack_badge && m.rais != null) {
        nameWrap.appendChild(mk("span", "rais-stack-badge compact", m.stack_badge));
      }
      tdModel.appendChild(nameWrap);
      var ckMeta = m.checkpoint ? (m.checkpoint.indexOf("/") >= 0 ? m.checkpoint.split("/")[1] : m.checkpoint) : "";
      var ckOther = (m.supported_checkpoints || []).filter(function (c) { return c !== m.checkpoint_date; });
      if (ckMeta && ckOther.length) ckMeta += (ko ? " (" + ckOther.join(", ") + " 호환)" : " (also " + ckOther.join(", ") + ")");
      var metaLine = [ckMeta, ko ? (m.publisher_ko || m.publisher) : m.publisher, m.context, m.precision].filter(Boolean).join(" · ");
      tdModel.appendChild(mk("div", "rais-model-meta mono", metaLine));
      tr.appendChild(tdModel);

      // Col 2: Status
      var tdStatus = mk("td");
      var badgeCls = m.status === "VALID" ? "rais-badge valid" : (m.status === "INVALID" ? "rais-badge partial" : "rais-badge pending");
      tdStatus.appendChild(mk("span", badgeCls, T.sweepBadge(m)));
      tr.appendChild(tdStatus);

      // Col 3: RAIS v1.1 + delta vs base
      var tdScore = mk("td", "num rais-score-cell");
      tdScore.textContent = m.rais != null ? (m.status === "INVALID" ? (fmtScore(m.rais) + "*") : m.rais.toFixed(1)) : "–";
      if (m.delta_vs_base != null) {
        var dl = fmtDelta(m.delta_vs_base, 0);
        tdScore.appendChild(mk("span", "rais-delta " + dl.cls, dl.text));
      }
      tr.appendChild(tdScore);

      // Col 4: Sparkline
      var tdSpark = mk("td");
      tdSpark.appendChild(buildSparkline(m));
      tr.appendChild(tdSpark);

      // Col 5: Decode B1
      var dec = modelDecode(m);
      tr.appendChild(mk("td", "num", dec != null ? (fmtTok(dec) + " tok/s") : "–"));

      // Col 6: Prefill 8K
      var pf = modelPrefill(m);
      tr.appendChild(mk("td", "num", pf != null ? (fmtTok(pf) + " tok/s") : "–"));

      // Col 7: Base R
      tr.appendChild(mk("td", "num", m.base_r != null ? fmtScore(m.base_r) : "–"));

      // Col 8: P1 / P2 / P3 / P4 / P5
      var pText = (m.pillars && m.pillars.length)
        ? m.pillars.map(function (v) { return v != null ? Math.round(v) : "–"; }).join(" / ")
        : "–";
      tr.appendChild(mk("td", "num rais-pmini", pText));

      function toggle() {
        state.expanded = (state.expanded === m.id) ? null : m.id;
        if (state.expanded && m.history && m.history.length > 1) {
          state.histModel = m.id;
          var sel = el("rais-hist-model");
          if (sel) sel.value = m.id;
        }
        renderTable(prof, allCat);
      }
      tr.addEventListener("click", toggle);
      tr.addEventListener("keydown", function (e) {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); }
      });
      tbody.appendChild(tr);

      if (isExp) {
        var expTr = mk("tr", "rais-expand-row");
        var expTd = mk("td");
        expTd.colSpan = 8;
        expTd.appendChild(buildExpandPanel(m, prof));
        expTr.appendChild(expTd);
        tbody.appendChild(expTr);
      }
    });
  }

  function renderRoi(prof) {
    var tbody = el("rais-roi-rows");
    if (!tbody) return;
    tbody.textContent = "";
    var list = (prof.roi_top || []).slice(0, 10);
    if (!list.length) {
      var tr0 = mk("tr");
      var td0 = mk("td", "muted", T.noRoi);
      td0.colSpan = 6;
      tr0.appendChild(td0);
      tbody.appendChild(tr0);
      return;
    }
    list.forEach(function (item, idx) {
      var tr = mk("tr");
      tr.appendChild(mk("td", "num mono", String(idx + 1)));
      tr.appendChild(mk("td", "mono", item.model));
      tr.appendChild(mk("td", "", T.submetricLabels[item.submetric] || item.label));
      tr.appendChild(mk("td", "num", item.current_score.toFixed(1)));
      tr.appendChild(mk("td", "num signal", "+" + item.fleet_headroom_pts.toFixed(2)));
      tr.appendChild(mk("td", "mono", bnLabel(item.bottleneck)));
      tbody.appendChild(tr);
    });
  }

  function historySeries(snaps) {
    var view = state.histView;
    if (view === "fleet") {
      return [
        { key: "rais", label: ko ? "플릿 RAIS (19종)" : "Fleet RAIS (19-model)", color: "#f97316", width: 3.0, get: function (s) { return s.fleet.rais_unpenalized; } },
        { key: "valid", label: ko ? "인증 가중 RAIS" : "Valid-Weighted RAIS", color: "#4ade80", width: 2.2, dash: "5 4", get: function (s) { return s.fleet.rais_valid_weighted; } },
        { key: "base_r", label: ko ? "기본 루프라인 R" : "Base Roofline R", color: "#e2e8f0", width: 2.0, get: function (s) { return s.fleet.base_r; } },
        { key: "P1", label: "P1 Decode", color: "#38bdf8", width: 1.8, get: function (s) { return s.fleet.pillars.P1; } },
        { key: "P2", label: "P2 Spec", color: "#c084fc", width: 1.8, get: function (s) { return s.fleet.pillars.P2; } },
        { key: "P3", label: "P3 Batch", color: "#fbbf24", width: 1.8, get: function (s) { return s.fleet.pillars.P3; } },
        { key: "P4", label: "P4 Prefill", color: "#fb7185", width: 1.8, get: function (s) { return s.fleet.pillars.P4; } },
        { key: "P5", label: "P5 Systems", color: "#2dd4bf", width: 1.8, get: function (s) { return s.fleet.pillars.P5 != null ? s.fleet.pillars.P5 : 0; } }
      ];
    }
    if (view === "compare") {
      return state.compareModels.map(function (mn, idx) {
        return {
          key: mn,
          label: mn,
          color: COMPARE_COLORS[idx % COMPARE_COLORS.length],
          width: 2.4,
          get: function (s) { var m = s.models[mn]; return m ? (m.raw_rais != null ? m.raw_rais : m.rais) : null; }
        };
      });
    }
    if (view === "model") {
      var mn = state.histModel;
      return [
        { key: "rais", label: mn + " RAIS", color: "#f97316", width: 3.0, get: function (s) { var m = s.models[mn]; return m ? m.raw_rais : null; } },
        { key: "base_r", label: "Base R", color: "#e2e8f0", width: 2.0, get: function (s) { var m = s.models[mn]; return m ? m.base_r : null; } },
        { key: "P1", label: "P1 Decode", color: "#38bdf8", width: 1.8, get: function (s) { var m = s.models[mn]; return m ? m.pillars.P1 : null; } },
        { key: "P2", label: "P2 Spec", color: "#c084fc", width: 1.8, get: function (s) { var m = s.models[mn]; return m ? m.pillars.P2 : null; } },
        { key: "P3", label: "P3 Batch", color: "#fbbf24", width: 1.8, get: function (s) { var m = s.models[mn]; return m ? m.pillars.P3 : null; } },
        { key: "P4", label: "P4 Prefill", color: "#fb7185", width: 1.8, get: function (s) { var m = s.models[mn]; return m ? m.pillars.P4 : null; } },
        { key: "P5", label: "P5 Systems", color: "#2dd4bf", width: 1.8, get: function (s) { var m = s.models[mn]; return m && m.pillars.P5 != null ? m.pillars.P5 : null; } }
      ];
    }
    var groupMap = {
      p1: [["p1a_short_b1", "#38bdf8"], ["p1b_long_b1", "#0ea5e9"], ["p1c_tail_jitter", "#a7f3d0"]],
      p2: [["p2a_spec_acceptance", "#c084fc"], ["p2b_verify_b1", "#f97316"], ["p2b_verify_b8", "#fbbf24"]],
      p3: [["p3a_interactive_batch", "#fbbf24"], ["p3b_high_concurrency", "#f97316"], ["p3c_long_ctx_batch", "#38bdf8"]],
      p4: [["p4a_cold_prefill_8k", "#fb7185"], ["p4b_long_cold_prefill", "#f97316"], ["p4c_multiturn_prefix_ttft", "#4ade80"]],
      p5: [["p5a_cold_boot", "#2dd4bf"], ["p5b_memory_efficiency", "#38bdf8"], ["p5c_batch_invariance", "#a7f3d0"]]
    };
    return (groupMap[view] || []).map(function (pair) {
      return {
        key: pair[0],
        label: T.submetricLabels[pair[0]] || pair[0],
        color: pair[1],
        width: 2.4,
        get: function (s) { return s.fleet.submetrics ? s.fleet.submetrics[pair[0]] : null; }
      };
    });
  }

  function renderCompareChips() {
    var wrap = el("rais-hist-compare-wrap");
    if (!wrap || !DATA || !DATA.models) return;
    wrap.style.display = state.histView === "compare" ? "flex" : "none";
    if (state.histView !== "compare") return;
    wrap.textContent = "";
    DATA.models.forEach(function (m) {
      var idx = state.compareModels.indexOf(m.model);
      var on = idx >= 0;
      var btn = mk("button", "rais-chip");
      btn.type = "button";
      btn.setAttribute("aria-pressed", on ? "true" : "false");
      if (on) {
        var dot = mk("i", "rais-hist-dot");
        dot.style.background = COMPARE_COLORS[idx % COMPARE_COLORS.length];
        btn.appendChild(dot);
      }
      btn.appendChild(document.createTextNode(m.model));
      btn.addEventListener("click", function () {
        var pos = state.compareModels.indexOf(m.model);
        if (pos >= 0 && state.compareModels.length > 1) {
          state.compareModels.splice(pos, 1);
        } else if (pos < 0) {
          state.compareModels.push(m.model);
        }
        renderHistory();
      });
      wrap.appendChild(btn);
    });
  }

  function renderHistory() {
    var chartWrap = el("rais-hist-chart");
    var legWrap = el("rais-hist-legend");
    var snapEl = el("rais-hist-snapshot");
    var subGrid = el("rais-hist-subgrid");
    var rowsEl = el("rais-hist-rows");
    var modelWrap = el("rais-hist-model-wrap");
    var modelSel = el("rais-hist-model");
    if (!chartWrap || !DATA || !DATA.history || !DATA.history.length) return;

    var snaps = DATA.history;
    if (state.histIdx < 0 || state.histIdx >= snaps.length) state.histIdx = snaps.length - 1;

    if (modelWrap) modelWrap.style.display = state.histView === "model" ? "" : "none";
    if (modelSel && !modelSel.options.length && DATA.models) {
      DATA.models.forEach(function (m) {
        var opt = document.createElement("option");
        opt.value = m.model;
        opt.textContent = m.model + " (" + m.fleet_weight_pct + "%)";
        if (m.model === state.histModel) opt.selected = true;
        modelSel.appendChild(opt);
      });
    }
    renderCompareChips();

    var series = historySeries(snaps);
    if (legWrap) {
      legWrap.textContent = "";
      series.forEach(function (sr) {
        var sp = mk("span");
        var dot = mk("i", "rais-hist-dot");
        dot.style.background = sr.color;
        sp.appendChild(dot);
        var lastVal = sr.get(snaps[state.histIdx]);
        sp.appendChild(document.createTextNode(sr.label + (lastVal != null ? (": " + lastVal.toFixed(1)) : "")));
        legWrap.appendChild(sp);
      });
    }

    var W = 820, H = 260, padL = 44, padR = 26, padT = 18, padB = 42;
    var plotW = W - padL - padR, plotH = H - padT - padB;
    var vals = [];
    series.forEach(function (sr) {
      snaps.forEach(function (s) {
        var v = sr.get(s);
        if (v != null && !isNaN(v)) vals.push(v);
      });
    });
    var minV = vals.length ? Math.floor(Math.max(0, Math.min.apply(null, vals) - 5) / 5) * 5 : 0;
    var maxV = vals.length ? Math.ceil(Math.min(100, Math.max.apply(null, vals) + 5) / 5) * 5 : 100;
    if (maxV - minV < 15) { minV = Math.max(0, minV - 5); maxV = Math.min(100, maxV + 5); }

    function xPos(i) { return snaps.length === 1 ? padL + plotW / 2 : padL + (i / (snaps.length - 1)) * plotW; }
    function yPos(v) { return padT + (1 - (v - minV) / (maxV - minV)) * plotH; }

    var svg = sEl("svg", { viewBox: "0 0 " + W + " " + H, class: "rais-hist-svg", role: "img", "aria-label": "RAIS Progress Over Time" });
    for (var t = 0; t <= 5; t++) {
      var tv = minV + (t / 5) * (maxV - minV);
      var ty = yPos(tv);
      svg.appendChild(sEl("line", { x1: padL, y1: ty, x2: W - padR, y2: ty, stroke: "rgba(148,163,184,0.18)", "stroke-width": 1 }));
      var tl = sEl("text", { x: padL - 8, y: ty + 4, "text-anchor": "end", fill: "#94a3b8", "font-size": 11, "font-family": "var(--mono)" });
      tl.textContent = tv.toFixed(0);
      svg.appendChild(tl);
    }

    var activeX = xPos(state.histIdx);
    svg.appendChild(sEl("line", { x1: activeX, y1: padT, x2: activeX, y2: H - padB, stroke: "rgba(249,115,22,0.45)", "stroke-width": 1.5, "stroke-dasharray": "4 3" }));

    series.forEach(function (sr) {
      var pts = [];
      snaps.forEach(function (s, idx) {
        var v = sr.get(s);
        if (v != null && !isNaN(v)) pts.push(xPos(idx).toFixed(1) + "," + yPos(v).toFixed(1));
      });
      if (pts.length > 1) {
        var pathAttrs = { fill: "none", stroke: sr.color, "stroke-width": sr.width, "stroke-linejoin": "round", "stroke-linecap": "round", points: pts.join(" ") };
        if (sr.dash) pathAttrs["stroke-dasharray"] = sr.dash;
        svg.appendChild(sEl("polyline", pathAttrs));
      }
      snaps.forEach(function (s, idx) {
        var v = sr.get(s);
        if (v == null || isNaN(v)) return;
        var isCert = s.fleet.status === "VALID";
        var isSel = idx === state.histIdx;
        var c = sEl("circle", {
          cx: xPos(idx).toFixed(1),
          cy: yPos(v).toFixed(1),
          r: isSel ? 5.5 : (isCert ? 4.2 : 3.2),
          fill: isCert ? sr.color : "#0f172a",
          stroke: sr.color,
          "stroke-width": isSel ? 2.5 : 1.8,
          style: "cursor:pointer"
        });
        c.addEventListener("click", function () { state.histIdx = idx; renderHistory(); });
        svg.appendChild(c);
      });
    });

    snaps.forEach(function (s, idx) {
      var x = xPos(idx);
      var lbl1 = sEl("text", { x: x, y: H - padB + 16, "text-anchor": "middle", fill: idx === state.histIdx ? "#f8fafc" : "#94a3b8", "font-size": 10.5, "font-weight": idx === state.histIdx ? "700" : "500", "font-family": "var(--mono)", style: "cursor:pointer" });
      lbl1.textContent = s.label + (s.fleet.status === "VALID" ? " ✓" : "");
      lbl1.addEventListener("click", function () { state.histIdx = idx; renderHistory(); });
      svg.appendChild(lbl1);
      var tStr = (s.utc || "").slice(5, 16).replace("T", " ") + "Z";
      var lbl2 = sEl("text", { x: x, y: H - padB + 30, "text-anchor": "middle", fill: "#64748b", "font-size": 9.5, "font-family": "var(--mono)", style: "cursor:pointer" });
      lbl2.textContent = tStr;
      lbl2.addEventListener("click", function () { state.histIdx = idx; renderHistory(); });
      svg.appendChild(lbl2);
    });

    chartWrap.textContent = "";
    chartWrap.appendChild(svg);

    var cur = snaps[state.histIdx];
    var base = snaps[0];
    if (snapEl) {
      var tag = cur.label + " (" + cur.release + ") · " + cur.utc + " · " + cur.fleet.valid_models + "/" + cur.fleet.total_models + " VALID";
      snapEl.textContent = cur.note ? (tag + " — " + cur.note) : tag;
    }

    if (subGrid) {
      subGrid.textContent = "";
      var curSubs = state.histView === "model" && cur.models[state.histModel] ? cur.models[state.histModel].submetrics : cur.fleet.submetrics;
      var baseSubs = state.histView === "model" && base.models[state.histModel] ? base.models[state.histModel].submetrics : base.fleet.submetrics;
      (DATA.submetrics_meta || []).forEach(function (meta) {
        var k = meta.key;
        var v = curSubs ? curSubs[k] : null;
        var bv = baseSubs ? baseSubs[k] : null;
        var dl = fmtDelta(v, bv);
        var card = mk("div", "rais-hist-subcard");
        card.appendChild(mk("span", "k", (T.submetricLabels[k] || meta.label).split(" (")[0]));
        var vrow = mk("div", "v");
        vrow.appendChild(mk("span", "", v != null ? v.toFixed(1) : "–"));
        vrow.appendChild(mk("span", "d " + dl.cls, dl.text));
        card.appendChild(vrow);
        subGrid.appendChild(card);
      });
    }

    if (rowsEl) {
      rowsEl.textContent = "";
      snaps.forEach(function (s, idx) {
        var tr = mk("tr", "rais-row" + (idx === state.histIdx ? " active" : ""));
        tr.tabIndex = 0;
        var dl = fmtDelta(s.fleet.rais_unpenalized, base.fleet.rais_unpenalized);
        var tdRel = mk("td");
        tdRel.appendChild(mk("b", "mono", s.label + " (" + s.release + ")"));
        tdRel.appendChild(mk("div", "rais-model-meta mono", (s.utc || "") + (s.note ? (" · " + s.note) : "")));
        tr.appendChild(tdRel);
        var tdVal = mk("td");
        var bCls = s.fleet.status === "VALID" ? "rais-badge valid" : "rais-badge partial";
        tdVal.appendChild(mk("span", bCls, s.fleet.valid_models + "/" + s.fleet.total_models + (s.fleet.status === "VALID" ? " VALID" : "")));
        tr.appendChild(tdVal);
        tr.appendChild(mk("td", "num rais-score-cell", s.fleet.rais_unpenalized.toFixed(2)));
        tr.appendChild(mk("td", "num " + (dl.cls === "up" ? "signal" : ""), idx === 0 ? "base" : dl.text));
        tr.appendChild(mk("td", "num", s.fleet.base_r.toFixed(2)));
        tr.appendChild(mk("td", "num", s.fleet.pillars.P1.toFixed(1)));
        tr.appendChild(mk("td", "num", s.fleet.pillars.P2.toFixed(1)));
        tr.appendChild(mk("td", "num", s.fleet.pillars.P3.toFixed(1)));
        tr.appendChild(mk("td", "num", s.fleet.pillars.P4.toFixed(1)));
        tr.appendChild(mk("td", "num", (s.fleet.pillars.P5 != null ? s.fleet.pillars.P5 : 0).toFixed(1)));
        tr.addEventListener("click", function () { state.histIdx = idx; renderHistory(); });
        rowsEl.appendChild(tr);
      });
    }
  }

  function renderHwGraphic() {
    var wrap = el("rais-hw-graphic");
    var updatedEl = el("rais-updated-utc");
    if (updatedEl && DATA && DATA.updated_utc) {
      updatedEl.textContent = (ko ? "최근 갱신: " : "Last updated: ") + DATA.updated_utc;
    }
    if (!wrap || !DATA || !DATA.hw_scoreboard || !DATA.hw_scoreboard.length) return;
    var items = DATA.hw_scoreboard;
    var W = 820, rowH = 66, padL = 248, padR = 136, padT = 26, padB = 26;
    var plotW = W - padL - padR;
    var H = padT + items.length * rowH + padB;
    var svg = sEl("svg", { viewBox: "0 0 " + W + " " + H, class: "rais-hist-svg", role: "img", "aria-label": ko ? "하드웨어 프로필별 인증 RAIS v1.1 진척 그래픽" : "Certified RAIS v1.1 Progress Across Hardware Profiles" });

    for (var g = 0; g <= 100; g += 20) {
      var gx = padL + (g / 100) * plotW;
      svg.appendChild(sEl("line", { x1: gx, y1: padT - 6, x2: gx, y2: H - padB + 4, stroke: "rgba(148,163,184,0.16)", "stroke-width": 1 }));
      var gl = sEl("text", { x: gx, y: H - 8, "text-anchor": "middle", fill: "#94a3b8", "font-size": 10.5, "font-family": "var(--mono)" });
      gl.textContent = String(g);
      svg.appendChild(gl);
    }

    var hdr = sEl("text", { x: padL, y: 14, fill: "#94a3b8", "font-size": 10.5, "font-family": "var(--mono)" });
    hdr.textContent = ko ? "기준선(회색) → 최신 VALID 인증 RAIS v1.1(주황) · 비교선(점선)" : "Baseline (slate) -> Latest Certified VALID RAIS v1.1 (orange) · Ref marker (dashed)";
    svg.appendChild(hdr);

    items.forEach(function (it, idx) {
      var y = padT + idx * rowH;
      var barY = y + 18, barH = 18;
      var baseW = Math.max(2, (Math.min(100, it.baseline) / 100) * plotW);
      var curW = Math.max(2, (Math.min(100, it.current) / 100) * plotW);
      var delta = it.current - it.baseline;

      var t1 = sEl("text", { x: 8, y: y + 20, fill: "#f8fafc", "font-size": 12, "font-weight": "700", "font-family": "var(--mono)" });
      t1.textContent = ko ? (it.title_ko || it.title) : it.title;
      svg.appendChild(t1);

      var t2 = sEl("text", { x: 8, y: y + 36, fill: "#5eead4", "font-size": 10.5, "font-family": "var(--mono)" });
      t2.textContent = it.stack + " · Base R " + it.base_r.toFixed(1) + " · P5 " + it.p5.toFixed(1);
      svg.appendChild(t2);

      var t3 = sEl("text", { x: padL, y: y + 51, fill: "#94a3b8", "font-size": 10, "font-family": "var(--mono)" });
      t3.textContent = ko ? (it.note_ko || it.note) : it.note;
      svg.appendChild(t3);

      svg.appendChild(sEl("rect", { x: padL, y: barY, width: plotW, height: barH, rx: 3, fill: "rgba(15,23,42,0.75)", stroke: "rgba(148,163,184,0.22)", "stroke-width": 1 }));
      svg.appendChild(sEl("rect", { x: padL, y: barY, width: curW.toFixed(1), height: barH, rx: 3, fill: "#f97316", opacity: "0.9" }));
      svg.appendChild(sEl("rect", { x: padL, y: barY, width: baseW.toFixed(1), height: barH, rx: 3, fill: "#64748b", opacity: "0.75" }));

      if (it.ref_score != null) {
        var rx = padL + (Math.min(100, it.ref_score) / 100) * plotW;
        svg.appendChild(sEl("line", { x1: rx.toFixed(1), y1: barY - 3, x2: rx.toFixed(1), y2: barY + barH + 3, stroke: "#38bdf8", "stroke-width": 2, "stroke-dasharray": "3 2" }));
        var rl = sEl("text", { x: rx.toFixed(1), y: barY - 6, "text-anchor": "middle", fill: "#38bdf8", "font-size": 9.5, "font-family": "var(--mono)" });
        rl.textContent = it.ref_label + " " + it.ref_score.toFixed(1);
        svg.appendChild(rl);
      }

      var sv = sEl("text", { x: W - padR + 10, y: barY + 13, fill: "#f8fafc", "font-size": 13, "font-weight": "700", "font-family": "var(--mono)" });
      sv.textContent = it.current.toFixed(2);
      svg.appendChild(sv);

      var dv = sEl("text", { x: W - padR + 68, y: barY + 13, fill: "#86efac", "font-size": 11.5, "font-weight": "700", "font-family": "var(--mono)" });
      dv.textContent = (delta >= 0 ? "+" : "") + delta.toFixed(2);
      svg.appendChild(dv);
    });

    wrap.textContent = "";
    wrap.appendChild(svg);
  }

  function renderAll() {
    var prof = currentProfile();
    if (!prof) return;
    var allCat = catalogForProfile(prof);
    renderHwGraphic();
    renderHistory();
    renderSummary(prof, allCat);
    renderTable(prof, allCat);
    renderRoi(prof);
  }

  function wireControls() {
    var histBtns = document.querySelectorAll("[data-hist-view]");
    Array.prototype.forEach.call(histBtns, function (btn) {
      btn.addEventListener("click", function () {
        state.histView = btn.getAttribute("data-hist-view");
        Array.prototype.forEach.call(histBtns, function (b) { b.setAttribute("aria-pressed", b === btn ? "true" : "false"); });
        renderHistory();
      });
    });
    var histModelSel = el("rais-hist-model");
    if (histModelSel) {
      histModelSel.addEventListener("change", function () {
        state.histModel = histModelSel.value;
        renderHistory();
      });
    }
    var hwSel = el("rais-hw");
    if (hwSel) {
      hwSel.addEventListener("change", function () {
        state.hw = hwSel.value;
        state.expanded = null;
        renderAll();
      });
    }
    var trackBtns = document.querySelectorAll("[data-rais-track]");
    Array.prototype.forEach.call(trackBtns, function (btn) {
      btn.addEventListener("click", function () {
        state.track = btn.getAttribute("data-rais-track");
        Array.prototype.forEach.call(trackBtns, function (b) { b.setAttribute("aria-pressed", b === btn ? "true" : "false"); });
        renderAll();
      });
    });
    var searchInput = el("rais-search");
    if (searchInput) {
      searchInput.addEventListener("input", function () {
        state.search = searchInput.value;
        var prof = currentProfile();
        if (prof) renderTable(prof, catalogForProfile(prof));
      });
    }
    var sortSel = el("rais-sort");
    if (sortSel) {
      sortSel.addEventListener("change", function () {
        state.sort = sortSel.value;
        var prof = currentProfile();
        if (prof) renderTable(prof, catalogForProfile(prof));
      });
    }
  }

  function applyQuerySelection() {
    try {
      var params = new URLSearchParams(window.location.search);
      var qModel = params.get("model");
      if (qModel && DATA && DATA.catalog && DATA.catalog.some(function (m) { return m.id === qModel; })) {
        state.expanded = qModel;
        state.histModel = qModel;
      }
    } catch (e) {}
  }

  var statusEl = el("rais-status");
  if (statusEl) statusEl.textContent = T.loading;
  wireControls();
  fetch("rais-data.json?v=15")
    .then(function (r) {
      if (!r.ok) throw new Error(String(r.status));
      return r.json();
    })
    .then(function (json) {
      DATA = json;
      applyQuerySelection();
      if (statusEl) statusEl.textContent = T.selectModel;
      renderAll();
      if (state.expanded) {
        var rowEl = el("row-" + state.expanded);
        if (rowEl && rowEl.scrollIntoView) rowEl.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    })
    .catch(function () {
      if (statusEl) statusEl.textContent = T.err;
    });
})();

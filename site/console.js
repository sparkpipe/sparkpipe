(() => {
  'use strict';
  const KO = document.documentElement.lang === 'ko';
  const LIVE_URL = '/dc-status-live.json';
  const FALLBACK_URL = '/dc-status.json';
  const SVG_NS = 'http://www.w3.org/2000/svg';

  const T = KO ? {
    live: '실시간',
    stale: '지연',
    snapshot: '스냅샷',
    sim: '512+26 확장 미리보기',
    updated: (ts, sec) => `${ts} · ${sec}초 후 갱신`,
    updatedSim: '시뮬레이션 미리보기 · 512 Sparks (32 플릿) + 26 M5 Ultra + 워크스테이션',
    refresh: '새로고침',
    simBtn: '512+26 미리보기',
    liveBtn: '실시간(64+1) 복귀',
    kpis: {
      dmetric: 'dmetric 효용 점수',
      dmetricSub: (pot) => `긴급 조치 시 ${pot.toFixed(1)} · 클릭하여 세부 보기`,
      compute: '가동 GPU / 노드',
      computeSub: (s) => `운영 ${s.gpus_active}/${s.gpus_total} · Dev ${s.sparks_dev} · M5UE ${s.m5ue_active}/${s.m5ue_target}`,
      fabric: '100G RoCEv2 패브릭',
      fabricSub: (s) => `듀얼 레일 ${s.roce_100g_healthy}/${s.roce_100g_total} 정상 (${s.roce_100g_healthy * 2}/${s.roce_100g_total * 2} 포트)`,
      thermal: '열 · 전력',
      thermalSub: (s, b) => `평균 ${s.temp_avg_c.toFixed(1)}°C · 스로틀 ${s.throttled_gpus} · ${s.power_kw.toFixed(1)}/${b} kW`,
      mcp: 'MCP 서빙 모델',
      mcpSub: (n) => `상시 ${n}개 모델 · 플릿별 + 통합 라우터`,
      ceph: 'Ceph 웜 스토리지',
      cephSub: (s) => `OSD ${s.ceph_osds_up}/${s.ceph_osds_total} UP · 20G USB ${s.ceph_usb20g_ok}/${s.ceph_osds_total}`,
    },
    sev: { urgent: '긴급', hill_climb: '고도화', infra: '인프라', watchlist: '관찰 중' },
    status: { healthy: '정상', degraded: '저하', down: '중단', planned: '도입 예정' },
    actionsFilter: { all: '전체', urgent: '긴급', hill_climb: '고도화', infra: '인프라', watchlist: '관찰' },
    nextStep: '다음 조치:',
    noActions: '해당 필터에 표시할 조치 항목이 없습니다.',
    pools: { all: '전체 풀', 'sparks-prod': '운영 Spark', m5ue: 'M5 Ultra', workstations: '워크스테이션/헬퍼', 'sparks-dev': 'Fleet 0 (개발)' },
    views: { cards: '플릿 카드', aisle: '복도 배치', heatmap: '고밀도 히트맵' },
    metrics: { health: '상태별 색상', temp: '온도 (°C)', fabric: '100G 링크', clock: 'GPU 클럭' },
    statusFilter: { all: '전체 상태', issues: '이슈만 보기', healthy: '정상만 보기' },
    searchPh: '노드, 모델, 플릿 검색…',
    noMatch: '필터 조건에 맞는 플릿이나 노드가 없습니다.',
    expandNodes: (n) => `${n}개 노드 보기 ▸`,
    collapseNodes: '접기 ▾',
    expandAll: '모두 펼치기',
    collapseAll: '모두 접기',
    cols: { slot: '슬롯/랭크', id: '노드', status: '상태', role: '역할 / 모델', temp_c: '온도', power_w: '전력', clock_mhz: '클럭', link_100g: '패브릭', ceph_osd: 'Ceph OSD', note: '비고' },
    corridor: (p) => `통로 페어 ${p}`,
    plannedBody: (f) => `목표 ${f.gpus_total}대 배치 예정 (${f.switch_leaf}). 상단 "512+26 미리보기"에서 확장 배치를 미리 확인할 수 있습니다.`,
    legend: {
      health: [['var(--ok)', '정상'], ['var(--warn)', '저하'], ['var(--crit)', '중단'], ['var(--plan)', '예정']],
      temp: [['var(--info)', '< 36°C'], ['var(--ok)', '36–44°C'], ['var(--warn)', '45–59°C'], ['var(--crit)', '≥ 60°C']],
      fabric: [['var(--ok)', '100G 듀얼 UP'], ['var(--info)', '10G / 관리'], ['var(--warn)', '저하'], ['var(--crit)', '링크 다운']],
      clock: [['var(--ok)', '≥ 2.0 GHz'], ['var(--warn)', '감속/스로틀'], ['var(--crit)', '오프라인']],
    },
    drawer: {
      node: '노드 상세', fleet: '플릿 상세', status: '상태', location: '물리 위치',
      role: '워크로드 / 역할', temp: 'GPU 온도', power: '소비 전력', clock: 'GPU 클럭',
      link: '패브릭 링크', ceph: 'Ceph OSD', gpus: '가동 GPU', fabric: '100G 패브릭',
      mcp: 'MCP 엔드포인트', switchLeaf: '리프 스위치', actions: '연결된 조치 항목',
      nodes: '소속 노드 (클릭하여 상세 보기)', throttled: '스로틀링 발생', none: '없음',
    },
    served: (n) => `${n.toLocaleString()} req`,
    failLoad: '텔레메트리 데이터를 불러오지 못했습니다.',
  } : {
    live: 'LIVE',
    stale: 'STALE',
    snapshot: 'SNAPSHOT',
    sim: '512+26 SCALE PREVIEW',
    updated: (ts, sec) => `${ts} · next refresh in ${sec}s`,
    updatedSim: 'Simulated scale preview · 512 Sparks (32 fleets) + 26 M5 Ultra + Workstations',
    refresh: 'Refresh',
    simBtn: 'Preview 512+26 scale',
    liveBtn: 'Back to Live (64+1)',
    kpis: {
      dmetric: 'dmetric utility score',
      dmetricSub: (pot) => `${pot.toFixed(1)} after urgent fix · click for D1–D5`,
      compute: 'Active Compute',
      computeSub: (s) => `Prod ${s.gpus_active}/${s.gpus_total} · Dev ${s.sparks_dev} · M5UE ${s.m5ue_active}/${s.m5ue_target}`,
      fabric: '100G RoCEv2 Fabric',
      fabricSub: (s) => `Dual-rail ${s.roce_100g_healthy}/${s.roce_100g_total} (${s.roce_100g_healthy * 2}/${s.roce_100g_total * 2} ports)`,
      thermal: 'Thermal & Power',
      thermalSub: (s, b) => `Avg ${s.temp_avg_c.toFixed(1)}°C · ${s.throttled_gpus} throttled · ${s.power_kw.toFixed(1)}/${b} kW`,
      mcp: 'MCP Served Models',
      mcpSub: (n) => `${n} resident models · pinned fleets + unified all`,
      ceph: 'Ceph Warm Storage',
      cephSub: (s) => `${s.ceph_osds_up}/${s.ceph_osds_total} OSDs UP · ${s.ceph_usb20g_ok}/${s.ceph_osds_total} at 20 Gbps`,
    },
    sev: { urgent: 'URGENT', hill_climb: 'HILL-CLIMB', infra: 'INFRA', watchlist: 'WATCHLIST' },
    status: { healthy: 'HEALTHY', degraded: 'DEGRADED', down: 'DOWN', planned: 'PLANNED' },
    actionsFilter: { all: 'All', urgent: 'Urgent', hill_climb: 'Hill-Climb', infra: 'Infra', watchlist: 'Watchlist' },
    nextStep: 'Next:',
    noActions: 'No action items match this filter.',
    pools: { all: 'All Pools', 'sparks-prod': 'Production Sparks', m5ue: 'M5 Ultra', workstations: 'Workstations & Helpers', 'sparks-dev': 'Fleet 0 (Dev)' },
    views: { cards: 'Fleet Cards', aisle: 'Aisle Topology', heatmap: 'Dense Heatmap' },
    metrics: { health: 'Color: Health', temp: 'Color: Temp °C', fabric: 'Color: 100G Link', clock: 'Color: GPU Clock' },
    statusFilter: { all: 'All statuses', issues: 'Issues only', healthy: 'Healthy only' },
    searchPh: 'Search node, model, fleet…',
    noMatch: 'No fleets or nodes match your filters.',
    expandNodes: (n) => `All ${n} nodes ▸`,
    collapseNodes: 'Hide ▾',
    expandAll: 'Expand all',
    collapseAll: 'Collapse all',
    cols: { slot: 'Slot / Rank', id: 'Node', status: 'Status', role: 'Role / Model', temp_c: 'Temp', power_w: 'Power', clock_mhz: 'Clock', link_100g: 'Fabric', ceph_osd: 'Ceph OSD', note: 'Notes' },
    corridor: (p) => `Aisle Pair ${p}`,
    plannedBody: (f) => `Target capacity: ${f.gpus_total} units (${f.switch_leaf}). Use "Preview 512+26 scale" above to inspect the full populated pool.`,
    legend: {
      health: [['var(--ok)', 'Healthy'], ['var(--warn)', 'Degraded'], ['var(--crit)', 'Down'], ['var(--plan)', 'Planned']],
      temp: [['var(--info)', '< 36°C'], ['var(--ok)', '36–44°C'], ['var(--warn)', '45–59°C'], ['var(--crit)', '≥ 60°C']],
      fabric: [['var(--ok)', '100G Dual UP'], ['var(--info)', '10G / Mgmt'], ['var(--warn)', 'Degraded'], ['var(--crit)', 'Link Down']],
      clock: [['var(--ok)', '≥ 2.0 GHz'], ['var(--warn)', 'Throttled'], ['var(--crit)', 'Offline']],
    },
    drawer: {
      node: 'Node Inspector', fleet: 'Fleet Inspector', status: 'Status', location: 'Physical Location',
      role: 'Workload / Role', temp: 'GPU Temp', power: 'Power Draw', clock: 'GPU Clock',
      link: 'Fabric Link', ceph: 'Ceph OSD', gpus: 'Active GPUs', fabric: '100G Fabric',
      mcp: 'MCP Endpoint', switchLeaf: 'Leaf Switch', actions: 'Linked Action Items',
      nodes: 'Nodes (click any tile to inspect)', throttled: 'Throttled', none: 'None',
    },
    served: (n) => `${n.toLocaleString()} req`,
    failLoad: 'Could not load datacenter telemetry.',
  };

  const state = {
    liveData: null,
    sourceKind: 'snapshot',
    simMode: false,
    showDims: false,
    actionFilter: 'all',
    pool: 'all',
    view: 'cards',
    metric: 'health',
    statusFilter: 'all',
    search: '',
    countdown: 60,
    expandedFleets: new Set(),
    focusNode: null,
    sortBy: 'slot',
    sortDir: 1,
  };

  const $ = (id) => document.getElementById(id);
  const el = (tag, text, cls) => {
    const n = document.createElement(tag);
    if (text !== undefined && text !== null) n.textContent = String(text);
    if (cls) n.className = cls;
    return n;
  };

  const fmtKst = (iso) => {
    if (!iso) return '-';
    const ms = Date.parse(iso);
    if (Number.isNaN(ms)) return iso;
    return new Date(ms + 9 * 3600000).toISOString().slice(0, 19).replace('T', ' ') + ' KST';
  };

  const shortNode = (id) => {
    if (id.startsWith('spark')) return id.slice(5);
    if (id.startsWith('m5u')) return 'm' + id.slice(3);
    return id.slice(0, 4);
  };

  const nodeColorClass = (node, metric) => {
    if (node.status === 'planned') return 'planned';
    if (metric === 'temp') {
      const t = node.temp_c || 0;
      if (t >= 60) return 't-hot';
      if (t >= 45) return 't-warm';
      if (t < 36) return 't-cool';
      return 't-norm';
    }
    if (metric === 'fabric') {
      if (node.link_100g === 'down') return 'down';
      if (node.link_100g === 'degraded') return 'degraded';
      if (node.link_100g === '10g' || node.link_100g === 'na') return 't-cool';
      return '';
    }
    if (metric === 'clock') {
      if (node.status === 'down') return 'down';
      if (node.throttled || (node.clock_mhz && node.clock_mhz < 2000)) return 'degraded';
      return '';
    }
    if (node.status === 'down') return 'down';
    if (node.status === 'degraded') return 'degraded';
    return '';
  };

  /* Deterministic 512-Spark + 26 M5UE + 12 Workstations scale preview generator */
  const buildScalePreview = (base) => {
    const clone = JSON.parse(JSON.stringify(base));
    const models = [
      ['kimi-k3.1-pro', 'TP16', '1M'],
      ['glm-5.3', 'TP16', '1M'],
      ['qwen3.8-max', 'TP16', '262K'],
      ['deepseek-v4.1-flash', '4×TP4', '262K'],
      ['qwen4-35b-a3b', '16×TP1', '128K'],
      ['glm-5.3-flash', '16×TP1', '128K'],
    ];
    const prodFleets = clone.fleets.filter((f) => f.pool === 'sparks-prod');
    for (let idx = 5; idx <= 32; idx++) {
      const pair = Math.ceil(idx / 2);
      const side = idx % 2 === 1 ? 'odd' : 'even';
      const [mName, topo, ctx] = models[(idx - 1) % models.length];
      const nodes = [];
      for (let s = 1; s <= 16; s++) {
        const nid = `spark${(idx * 16 + s).toString(16)}`;
        const temp = 34 + ((idx * 7 + s * 3) % 13);
        const isWarn = idx === 19 && s === 11;
        nodes.push({
          id: nid, slot: s, rank: s - 1,
          status: isWarn ? 'degraded' : 'healthy',
          role: `${mName} r${s - 1}`,
          temp_c: isWarn ? 54 : temp,
          power_w: 80 + ((idx + s) % 12),
          clock_mhz: isWarn ? 1950 : 2200,
          throttled: isWarn,
          link_100g: 'up',
          ceph_osd: null,
          note: isWarn ? 'Simulated thermal watch item' : '',
        });
      }
      prodFleets.push({
        id: `fleet${idx}`,
        name: `Fleet ${idx}`,
        pool: 'sparks-prod',
        aisle_slot: `${side === 'odd' ? 'Odd' : 'Even'}-${idx}`,
        aisle_side: side,
        aisle_pair: pair,
        switch_leaf: `Leaf ${String.fromCharCode(65 + ((pair - 1) % 16))} (${side})`,
        mcp_endpoint: `fleet${idx}`,
        hw_class: 'dgx-spark',
        status: idx === 19 ? 'degraded' : 'healthy',
        gpus_active: 16, gpus_total: 16,
        roce_healthy: 16, roce_total: 16,
        temp_min_c: 34, temp_max_c: idx === 19 ? 54 : 46,
        power_kw: 1.36,
        ceph_osds_up: 0, ceph_osds_total: 0,
        workloads: [{ model: mName, topology: topo, context: ctx, replicas: 1, status: idx === 19 ? 'degraded' : 'healthy' }],
        nodes,
      });
    }
    const m5Nodes = [];
    for (let i = 0; i < 26; i++) {
      m5Nodes.push({
        id: `m5u${i}`, slot: i + 1, rank: i,
        status: 'healthy',
        role: i < 16 ? 'Metal 512GB unified inference' : 'Metal compile & draft pool',
        temp_c: 38 + (i % 9),
        power_w: 145 + (i % 20),
        clock_mhz: 1620,
        throttled: false,
        link_100g: '10g',
        ceph_osd: null,
        note: 'Apple Silicon M5 Ultra 512 GB',
      });
    }
    const m5Fleet = {
      id: 'm5ue-pool', name: 'M5 Ultra Pool', pool: 'm5ue',
      aisle_slot: 'M5UE Rack', aisle_side: 'pool', aisle_pair: 0,
      switch_leaf: 'TB5 / 100G', mcp_endpoint: 'metal',
      hw_class: 'm5-ultra', status: 'healthy',
      gpus_active: 26, gpus_total: 26, roce_healthy: 0, roce_total: 0,
      temp_min_c: 38, temp_max_c: 46, power_kw: 4.0,
      ceph_osds_up: 0, ceph_osds_total: 0,
      workloads: [{ model: 'Metal Unified Pool', topology: '26× M5 Ultra', context: '512 GB/node', replicas: 26, status: 'healthy' }],
      nodes: m5Nodes,
    };
    const other = clone.fleets.filter((f) => f.pool !== 'sparks-prod' && f.pool !== 'm5ue');
    clone.fleets = [...prodFleets, m5Fleet, ...other];
    clone.summary = {
      ...clone.summary,
      dmetric: 94.8, dmetric_potential: 98.5,
      gpus_active: 496, gpus_total: 512,
      sparks_prod: 512, m5ue_active: 26, m5ue_target: 26,
      roce_100g_healthy: 511, roce_100g_total: 512,
      temp_avg_c: 39.4, temp_max_c: 54.0, throttled_gpus: 1,
      power_kw: 48.2, resident_models_count: 14,
    };
    clone.pools = [
      { id: 'sparks-prod', name: T.pools['sparks-prod'], hw_class: 'dgx-spark', active: 496, total: 512, target: 512 },
      { id: 'm5ue', name: T.pools.m5ue, hw_class: 'm5-ultra', active: 26, total: 26, target: 26 },
      { id: 'workstations', name: T.pools.workstations, hw_class: 'workstation', active: 4, total: 4, target: 12 },
      { id: 'sparks-dev', name: T.pools['sparks-dev'], hw_class: 'dgx-spark-dev', active: 16, total: 16, target: 16 },
    ];
    return clone;
  };

  const activeData = () => (state.simMode && state.liveData ? buildScalePreview(state.liveData) : state.liveData);

  const buildRing = (score) => {
    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('viewBox', '0 0 64 64');
    svg.setAttribute('class', 'dc-ring');
    svg.setAttribute('aria-hidden', 'true');
    const r = 25;
    const c = 2 * Math.PI * r;
    const bg = document.createElementNS(SVG_NS, 'circle');
    bg.setAttribute('cx', '32'); bg.setAttribute('cy', '32'); bg.setAttribute('r', String(r));
    bg.setAttribute('class', 'dc-ring-bg');
    const fg = document.createElementNS(SVG_NS, 'circle');
    fg.setAttribute('cx', '32'); fg.setAttribute('cy', '32'); fg.setAttribute('r', String(r));
    fg.setAttribute('class', 'dc-ring-fg');
    fg.setAttribute('stroke-dasharray', c.toFixed(2));
    fg.setAttribute('stroke-dashoffset', (c * (1 - Math.max(0, Math.min(100, score)) / 100)).toFixed(2));
    const txt = document.createElementNS(SVG_NS, 'text');
    txt.setAttribute('x', '32'); txt.setAttribute('y', '32');
    txt.setAttribute('class', 'dc-ring-txt');
    txt.textContent = score.toFixed(0);
    svg.append(bg, fg, txt);
    return svg;
  };

  const renderCommandBar = (data) => {
    const pill = $('dc-live-pill');
    const meta = $('dc-meta');
    pill.className = 'dc-live-pill';
    let label = T.live;
    if (state.simMode) {
      pill.classList.add('sim');
      label = T.sim;
      meta.textContent = T.updatedSim;
    } else {
      const ageSec = data.generated_at ? Math.max(0, Math.round((Date.now() - Date.parse(data.generated_at)) / 1000)) : 0;
      if (state.sourceKind === 'snapshot') {
        pill.classList.add('snapshot');
        label = T.snapshot;
      } else if (ageSec > 300) {
        pill.classList.add('stale');
        label = `${T.stale} (${Math.floor(ageSec / 60)}m)`;
      }
      meta.textContent = T.updated(fmtKst(data.generated_at), state.countdown);
    }
    pill.replaceChildren(el('span', '', 'dc-dot'), el('span', label));
    const simBtn = $('dc-sim-btn');
    simBtn.textContent = state.simMode ? T.liveBtn : T.simBtn;
    simBtn.classList.toggle('active', state.simMode);
  };

  const renderKpis = (data) => {
    const s = data.summary;
    const budget = (data.site && data.site.facility_power_kw_budget) || 150;
    const wrap = $('dc-kpis');
    wrap.replaceChildren();

    // 1. dmetric radial card
    const dm = el('button', undefined, 'dc-kpi dc-kpi-dmetric');
    dm.type = 'button';
    dm.style.textAlign = 'left';
    dm.addEventListener('click', () => {
      state.showDims = !state.showDims;
      $('dc-dmetric-panel').hidden = !state.showDims;
    });
    const dmInfo = el('div');
    dmInfo.append(
      el('div', T.kpis.dmetric, 'dc-kpi-label'),
      el('div', `${s.dmetric.toFixed(2)}`, 'dc-kpi-val'),
      el('div', T.kpis.dmetricSub(s.dmetric_potential || s.dmetric), 'dc-kpi-sub')
    );
    dm.append(buildRing(s.dmetric), dmInfo);
    wrap.append(dm);

    const makeKpi = (label, val, sub, pct, barCls) => {
      const card = el('div', undefined, 'dc-kpi');
      card.append(
        el('div', label, 'dc-kpi-label'),
        el('div', val, 'dc-kpi-val'),
        el('div', sub, 'dc-kpi-sub')
      );
      if (pct !== null) {
        const bar = el('div', undefined, 'dc-kpi-bar');
        const fill = el('i', '', barCls || '');
        fill.style.width = `${Math.max(2, Math.min(100, pct))}%`;
        bar.append(fill);
        card.append(bar);
      }
      return card;
    };

    const gpuPct = s.gpus_total ? (100 * s.gpus_active) / s.gpus_total : 0;
    const fabricPct = s.roce_100g_total ? (100 * s.roce_100g_healthy) / s.roce_100g_total : 100;
    const cephPct = s.ceph_osds_total ? (100 * s.ceph_osds_up) / s.ceph_osds_total : 100;

    wrap.append(
      makeKpi(T.kpis.compute, `${s.gpus_active}/${s.gpus_total}`, T.kpis.computeSub(s), gpuPct, gpuPct < 90 ? 'warn' : ''),
      makeKpi(T.kpis.fabric, `${s.roce_100g_healthy}/${s.roce_100g_total}`, T.kpis.fabricSub(s), fabricPct, fabricPct < 100 ? 'warn' : ''),
      makeKpi(T.kpis.thermal, `${s.temp_max_c.toFixed(0)}°C max`, T.kpis.thermalSub(s, budget), (100 * s.power_kw) / budget, s.throttled_gpus > 0 ? 'warn' : 'info'),
      makeKpi(T.kpis.mcp, `${s.resident_models_count} models`, T.kpis.mcpSub(s.resident_models_count), 100, 'info'),
      makeKpi(T.kpis.ceph, `${s.ceph_osds_up}/${s.ceph_osds_total}`, T.kpis.cephSub(s), cephPct, cephPct < 100 ? 'crit' : '')
    );

    const panel = $('dc-dmetric-panel');
    panel.hidden = !state.showDims;
    panel.replaceChildren();
    (data.dmetric_dimensions || []).forEach((d) => {
      const box = el('div', undefined, 'dc-dim');
      const head = el('div', undefined, 'dc-dim-head');
      head.append(el('span', `${d.id} · ${d.name}`), el('b', `${d.score.toFixed(2)}/${d.max.toFixed(0)}`));
      const bar = el('div', undefined, 'dc-kpi-bar');
      const fill = el('i', '', d.score / d.max < 0.75 ? 'warn' : '');
      fill.style.width = `${Math.min(100, (100 * d.score) / d.max)}%`;
      bar.append(fill);
      box.append(head, bar, el('div', d.detail, 'dc-dim-desc'));
      panel.append(box);
    });
  };

  const renderActions = (data) => {
    const actions = data.actions || [];
    const urgentCount = actions.filter((a) => a.severity === 'urgent').length;
    const cnt = $('dc-actions-count');
    cnt.textContent = urgentCount > 0 ? `${urgentCount} ${T.sev.urgent} · ${actions.length}` : String(actions.length);
    cnt.className = urgentCount > 0 ? 'dc-count urgent' : 'dc-count';

    const filters = $('dc-action-filters');
    filters.replaceChildren();
    ['all', 'urgent', 'hill_climb', 'infra', 'watchlist'].forEach((key) => {
      const b = el('button', T.actionsFilter[key], 'dc-tab' + (state.actionFilter === key ? ' active' : ''));
      b.type = 'button';
      b.addEventListener('click', () => { state.actionFilter = key; renderActions(activeData()); });
      filters.append(b);
    });

    const list = state.actionFilter === 'all' ? actions : actions.filter((a) => a.severity === state.actionFilter);
    const grid = $('dc-actions-grid');
    grid.replaceChildren();
    if (!list.length) {
      grid.append(el('div', T.noActions, 'dc-empty'));
      return;
    }
    list.forEach((a) => {
      const card = el('article', undefined, `dc-action ${a.severity}`);
      const top = el('div', undefined, 'dc-action-top');
      top.append(el('span', T.sev[a.severity] || a.severity, `dc-badge ${a.severity}`));
      const right = el('div');
      right.style.display = 'flex'; right.style.gap = '6px'; right.style.alignItems = 'center';
      if (a.impact) right.append(el('span', a.impact, 'dc-chip'));
      if (a.dmetric_delta) right.append(el('span', `${a.dmetric_delta} dmetric`, 'dc-delta'));
      top.append(right);
      card.append(
        top,
        el('div', a.title, 'dc-action-title'),
        el('div', a.location || '', 'dc-action-loc'),
        el('p', a.summary, 'dc-action-desc'),
        el('div', `${T.nextStep} ${a.next_step}`, 'dc-action-next')
      );
      card.addEventListener('click', () => {
        if (a.fleet_id) jumpToFleet(a.fleet_id, a.node_id || null);
      });
      grid.append(card);
    });
  };

  const renderMcp = (data) => {
    const wrap = $('dc-mcp-strip');
    wrap.replaceChildren();
    (data.mcp_endpoints || []).forEach((ep) => {
      const card = el('article', undefined, 'dc-mcp-card' + (ep.status === 'degraded' ? ' degraded' : ''));
      const head = el('div', undefined, 'dc-mcp-head');
      head.append(
        el('span', ep.label, 'dc-mcp-id'),
        el('span', T.status[ep.status] || ep.status, `dc-badge ${ep.status}`)
      );
      const list = el('div', undefined, 'dc-mcp-models');
      (ep.models || []).forEach((m) => {
        const row = el('div', undefined, 'dc-mcp-model');
        row.append(
          el('span', m.name, 'name'),
          el('span', `${m.topology} · ${m.served_count ? T.served(m.served_count) : m.context}`, 'meta')
        );
        list.append(row);
      });
      card.append(head, list);
      card.addEventListener('click', () => {
        const fl = (data.fleets || []).find((f) => f.id === ep.fleet_id || f.mcp_endpoint === ep.id);
        if (fl) jumpToFleet(fl.id, null);
      });
      wrap.append(card);
    });
  };

  const filterFleets = (data) => {
    const q = state.search.trim().toLowerCase();
    const baseFleets = [...(data.fleets || [])];
    (data.pools || []).forEach((p) => {
      if (!baseFleets.some((f) => f.pool === p.id)) {
        baseFleets.push({
          id: `${p.id}-pool`, name: T.pools[p.id] || p.name, pool: p.id,
          aisle_slot: p.hw_class === 'm5-ultra' ? 'M5UE Rack' : 'Infra',
          aisle_side: 'pool', aisle_pair: 0,
          switch_leaf: p.hw_class === 'm5-ultra' ? 'TB5 / 100G' : '10G Mgmt',
          mcp_endpoint: null, hw_class: p.hw_class,
          status: p.active > 0 ? 'healthy' : 'planned',
          gpus_active: p.active, gpus_total: p.total || p.target,
          roce_healthy: 0, roce_total: 0, temp_min_c: null, temp_max_c: null,
          power_kw: 0, ceph_osds_up: 0, ceph_osds_total: 0,
          workloads: [{ model: p.name, topology: `${p.active}/${p.target}`, context: p.active > 0 ? 'Active' : 'Planned', replicas: p.active, status: p.active > 0 ? 'healthy' : 'planned' }],
          nodes: [],
        });
      }
    });
    return baseFleets.filter((f) => {
      if (state.pool !== 'all' && f.pool !== state.pool) return false;
      if (state.statusFilter === 'issues' && f.status === 'healthy') return false;
      if (state.statusFilter === 'healthy' && f.status !== 'healthy') return false;
      if (!q) return true;
      if (f.name.toLowerCase().includes(q) || (f.aisle_slot || '').toLowerCase().includes(q)) return true;
      if ((f.mcp_endpoint || '').toLowerCase().includes(q)) return true;
      if ((f.workloads || []).some((w) => w.model.toLowerCase().includes(q))) return true;
      if ((f.nodes || []).some((n) => n.id.toLowerCase().includes(q) || (n.role || '').toLowerCase().includes(q))) return true;
      return false;
    });
  };

  const jumpToFleet = (fleetId, nodeId) => {
    state.pool = 'all';
    state.statusFilter = 'all';
    state.expandedFleets.add(fleetId);
    state.focusNode = nodeId;
    renderFleetsSection(activeData());
    const target = nodeId ? document.querySelector(`[data-node-row="${nodeId}"]`) : document.querySelector(`[data-fleet-id="${fleetId}"]`);
    if (target) target.scrollIntoView({ behavior: 'smooth', block: 'center' });
  };

  const toggleFleet = (fleetId, nodeId) => {
    if (nodeId) {
      state.expandedFleets.add(fleetId);
      state.focusNode = nodeId;
    } else if (state.expandedFleets.has(fleetId)) {
      state.expandedFleets.delete(fleetId);
      state.focusNode = null;
    } else {
      state.expandedFleets.add(fleetId);
      state.focusNode = null;
    }
    renderFleetsSection(activeData());
    if (nodeId) {
      const row = document.querySelector(`[data-node-row="${nodeId}"]`);
      if (row) row.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  };

  const statusOrder = { down: 0, degraded: 1, healthy: 2, planned: 3 };

  const buildFleetDetailPanel = (f, data) => {
    const panel = el('div', undefined, 'dc-fleet-detail');
    const linked = (data.actions || []).filter((a) => a.fleet_id === f.id);
    linked.forEach((a) => {
      panel.append(el('div', `[${T.sev[a.severity] || a.severity}] ${a.title} — ${a.next_step}`, 'dc-note-box' + (a.severity === 'urgent' ? ' urgent' : '')));
    });

    const nodes = [...(f.nodes || [])];
    if (!nodes.length) {
      panel.append(el('div', T.plannedBody(f), 'dc-note-box'));
      return panel;
    }

    const hasCeph = nodes.some((n) => n.ceph_osd);
    const colKeys = ['slot', 'id', 'status', 'role', 'temp_c', 'power_w', 'clock_mhz', 'link_100g'];
    if (hasCeph) colKeys.push('ceph_osd');
    colKeys.push('note');
    const numCols = new Set(['temp_c', 'power_w', 'clock_mhz']);

    nodes.sort((a, b) => {
      const k = state.sortBy;
      let va = a[k];
      let vb = b[k];
      if (k === 'status') { va = statusOrder[va] ?? 9; vb = statusOrder[vb] ?? 9; }
      if (va === null || va === undefined) va = '';
      if (vb === null || vb === undefined) vb = '';
      if (typeof va === 'number' && typeof vb === 'number') return (va - vb) * state.sortDir;
      return String(va).localeCompare(String(vb)) * state.sortDir;
    });

    const scroll = el('div', undefined, 'dc-table-scroll');
    const tbl = el('table', undefined, 'dc-node-table');
    const thead = el('thead');
    const hrow = el('tr');
    colKeys.forEach((k) => {
      const arrow = state.sortBy === k ? (state.sortDir === 1 ? ' ▲' : ' ▼') : '';
      const th = el('th', (T.cols[k] || k) + arrow, numCols.has(k) ? 'num' : '');
      th.addEventListener('click', () => {
        if (state.sortBy === k) state.sortDir *= -1;
        else { state.sortBy = k; state.sortDir = k === 'temp_c' || k === 'power_w' ? -1 : 1; }
        renderFleetsSection(activeData());
      });
      hrow.append(th);
    });
    thead.append(hrow);
    tbl.append(thead);

    const tbody = el('tbody');
    nodes.forEach((n) => {
      const cls = [];
      if (n.status === 'down') cls.push('row-down');
      else if (n.status === 'degraded') cls.push('row-degraded');
      if (state.focusNode === n.id) cls.push('row-focus');
      const tr = el('tr', undefined, cls.join(' '));
      tr.dataset.nodeRow = n.id;

      const slotTxt = `#${String(n.slot || 0).padStart(2, '0')}${n.rank !== null && n.rank !== undefined ? ' · r' + n.rank : ''}`;
      tr.append(el('td', slotTxt, 'dim'));
      tr.append(el('td', n.id));
      const stTd = el('td');
      stTd.append(el('span', T.status[n.status] || n.status, `dc-badge ${n.status}`));
      tr.append(stTd);
      tr.append(el('td', n.role || '—'));

      const tempCls = n.temp_c >= 60 ? 'num hot' : (n.temp_c >= 45 ? 'num warm' : 'num');
      tr.append(el('td', n.temp_c !== null && n.temp_c !== undefined ? `${n.temp_c}°C` : '—', tempCls));
      tr.append(el('td', n.power_w ? `${n.power_w} W` : '—', 'num'));
      const clkTxt = n.clock_mhz ? `${n.clock_mhz} MHz${n.throttled ? ' !' : ''}` : '—';
      tr.append(el('td', clkTxt, n.throttled ? 'num warm' : 'num'));

      const linkTxt = n.link_100g === 'up' ? '100G UP' : (n.link_100g || '—').toUpperCase();
      const linkCls = n.link_100g === 'up' ? 'ok' : (n.link_100g === 'down' ? 'crit' : 'dim');
      tr.append(el('td', linkTxt, linkCls));

      if (hasCeph) tr.append(el('td', n.ceph_osd || '—', n.ceph_osd ? '' : 'dim'));
      tr.append(el('td', n.note || '', 'note'));
      tbody.append(tr);
    });
    tbl.append(tbody);
    scroll.append(tbl);
    panel.append(scroll);
    return panel;
  };

  const makeFleetCard = (f, data, inlineExpand = true) => {
    const isExp = state.expandedFleets.has(f.id);
    const card = el('article', undefined, `dc-fleet ${f.status}` + (inlineExpand && isExp ? ' expanded' : ''));
    card.dataset.fleetId = f.id;
    const head = el('div', undefined, 'dc-fleet-head');
    const title = el('div', undefined, 'dc-fleet-title');
    const h3 = el('h3', f.name);
    if (f.mcp_endpoint) h3.append(el('span', f.mcp_endpoint, 'dc-chip'));
    title.append(h3, el('div', `${f.aisle_slot} · ${f.switch_leaf || f.hw_class}`, 'dc-fleet-sub'));

    const right = el('div', undefined, 'dc-fleet-head-right');
    const badgeCls = f.hw_class === 'm5-ultra' && f.status === 'healthy' ? 'm5' : f.status;
    right.append(el('span', `${T.status[f.status] || f.status} ${f.gpus_active}/${f.gpus_total}`, `dc-badge ${badgeCls}`));
    if (f.nodes && f.nodes.length) {
      const expBtn = el('button', isExp ? T.collapseNodes : T.expandNodes(f.nodes.length), 'dc-expand-btn');
      expBtn.type = 'button';
      expBtn.setAttribute('aria-expanded', String(isExp));
      right.append(expBtn);
    }
    head.append(title, right);
    head.addEventListener('click', () => toggleFleet(f.id, null));
    card.append(head);

    const wWrap = el('div', undefined, 'dc-fleet-workloads');
    (f.workloads || []).forEach((w) => {
      wWrap.append(el('span', `${w.model} · ${w.topology}`, 'dc-chip' + (w.status === 'degraded' ? ' degraded' : '')));
    });
    card.append(wWrap);

    if (f.nodes && f.nodes.length) {
      const grid = el('div', undefined, 'dc-node-grid');
      f.nodes.forEach((n) => {
        const cell = el('button', shortNode(n.id), 'dc-node-cell ' + nodeColorClass(n, state.metric));
        cell.type = 'button';
        cell.title = `${n.id} · ${n.role} · ${n.temp_c}°C · ${n.link_100g}`;
        cell.addEventListener('click', () => toggleFleet(f.id, n.id));
        grid.append(cell);
      });
      card.append(grid);
    } else {
      card.append(el('div', T.plannedBody(f), 'dc-note-box'));
    }

    const foot = el('div', undefined, 'dc-fleet-foot');
    const tempTxt = f.temp_min_c !== null && f.temp_min_c !== undefined ? `${f.temp_min_c}–${f.temp_max_c}°C` : '—';
    const items = [
      `Temp ${tempTxt}`,
      f.roce_total ? `100G ${f.roce_healthy}/${f.roce_total}` : f.switch_leaf || 'Mgmt',
      `${f.power_kw.toFixed(2)} kW`,
    ];
    if (f.ceph_osds_total) items.push(`Ceph ${f.ceph_osds_up}/${f.ceph_osds_total}`);
    items.forEach((txt) => foot.append(el('span', txt)));
    card.append(foot);

    if (inlineExpand && isExp && f.nodes && f.nodes.length) {
      card.append(buildFleetDetailPanel(f, data));
    }
    return card;
  };

  const renderFleetsSection = (data) => {
    const poolsWrap = $('dc-pool-tabs');
    poolsWrap.replaceChildren();
    const totalActive = (data.pools || []).reduce((a, p) => a + p.active, 0);
    const totalTarget = (data.pools || []).reduce((a, p) => a + p.total, 0);
    const allBtn = el('button', undefined, 'dc-tab' + (state.pool === 'all' ? ' active' : ''));
    allBtn.type = 'button';
    allBtn.append(el('span', T.pools.all), el('span', `${totalActive}/${totalTarget}`, 'n'));
    allBtn.addEventListener('click', () => { state.pool = 'all'; renderFleetsSection(activeData()); });
    poolsWrap.append(allBtn);

    (data.pools || []).forEach((p) => {
      const b = el('button', undefined, 'dc-tab' + (state.pool === p.id ? ' active' : ''));
      b.type = 'button';
      const lbl = T.pools[p.id] || p.name;
      const cnt = p.total > 0 ? `${p.active}/${p.total}` : `0/${p.target}`;
      b.append(el('span', lbl), el('span', cnt, 'n'));
      b.addEventListener('click', () => { state.pool = p.id; renderFleetsSection(activeData()); });
      poolsWrap.append(b);
    });

    const viewWrap = $('dc-view-seg');
    viewWrap.replaceChildren();
    ['cards', 'aisle', 'heatmap'].forEach((v) => {
      const b = el('button', T.views[v], 'dc-btn' + (state.view === v ? ' active' : ''));
      b.type = 'button';
      b.addEventListener('click', () => { state.view = v; renderFleetsSection(activeData()); });
      viewWrap.append(b);
    });

    const legWrap = $('dc-legend');
    legWrap.replaceChildren();
    (T.legend[state.metric] || T.legend.health).forEach(([col, txt]) => {
      const s = el('span');
      const sw = el('i', '', 'dc-sw');
      sw.style.background = col;
      s.append(sw, document.createTextNode(txt));
      legWrap.append(s);
    });

    const fleets = filterFleets(data);
    const expandable = fleets.filter((f) => f.nodes && f.nodes.length);
    const allOpen = expandable.length > 0 && expandable.every((f) => state.expandedFleets.has(f.id));
    const expAllBtn = $('dc-expand-all-btn');
    if (expAllBtn) {
      expAllBtn.textContent = allOpen ? T.collapseAll : T.expandAll;
      expAllBtn.classList.toggle('active', allOpen);
    }
    const host = $('dc-fleets-host');
    host.replaceChildren();
    if (!fleets.length) {
      host.append(el('div', T.noMatch, 'dc-empty'));
      return;
    }

    if (state.view === 'cards') {
      const grid = el('div', undefined, 'dc-fleets-grid');
      fleets.forEach((f) => grid.append(makeFleetCard(f, data, true)));
      host.append(grid);
      return;
    }

    if (state.view === 'aisle') {
      const wrap = el('div', undefined, 'dc-aisle-wrap');
      const paired = fleets.filter((f) => f.aisle_pair > 0);
      const other = fleets.filter((f) => !f.aisle_pair);
      const pairNums = [...new Set(paired.map((f) => f.aisle_pair))].sort((a, b) => a - b);
      pairNums.forEach((pn) => {
        const odd = paired.find((f) => f.aisle_pair === pn && f.aisle_side === 'odd');
        const even = paired.find((f) => f.aisle_pair === pn && f.aisle_side === 'even');
        const row = el('div', undefined, 'dc-aisle-pair');
        row.append(
          odd ? makeFleetCard(odd, data, false) : el('div', '—', 'dc-empty'),
          el('div', T.corridor(pn), 'dc-aisle-corridor'),
          even ? makeFleetCard(even, data, false) : el('div', '—', 'dc-empty')
        );
        wrap.append(row);
        [odd, even].forEach((sideFleet) => {
          if (sideFleet && state.expandedFleets.has(sideFleet.id) && sideFleet.nodes && sideFleet.nodes.length) {
            const box = el('div', undefined, 'dc-fleet expanded');
            const h = el('div', undefined, 'dc-fleet-head');
            h.append(el('h3', `${sideFleet.name} · ${sideFleet.aisle_slot}`), el('button', T.collapseNodes, 'dc-expand-btn'));
            h.addEventListener('click', () => toggleFleet(sideFleet.id, null));
            box.append(h, buildFleetDetailPanel(sideFleet, data));
            wrap.append(box);
          }
        });
      });
      if (other.length) {
        const rest = el('div', undefined, 'dc-fleets-grid');
        other.forEach((f) => rest.append(makeFleetCard(f, data, true)));
        wrap.append(rest);
      }
      host.append(wrap);
      return;
    }

    // Ultra-dense heatmap matrix view (scales cleanly to 512+ nodes on one screen, 1 click per fleet expands all nodes)
    const hm = el('div', undefined, 'dc-heatmap-wrap');
    fleets.forEach((f) => {
      const isExp = state.expandedFleets.has(f.id);
      const grp = el('div', undefined, 'dc-heatmap-group');
      grp.dataset.fleetId = f.id;
      const head = el('div', undefined, 'dc-heatmap-head');
      const left = el('span', `${f.name} · ${f.aisle_slot}${f.workloads && f.workloads[0] ? ' · ' + f.workloads[0].model : ''}`);
      left.style.cursor = 'pointer';
      left.addEventListener('click', () => toggleFleet(f.id, null));
      const right = el('div', undefined, 'dc-fleet-head-right');
      right.append(el('span', `${f.gpus_active}/${f.gpus_total}`, `dc-badge ${f.status}`));
      if (f.nodes && f.nodes.length) {
        const b = el('button', isExp ? T.collapseNodes : T.expandNodes(f.nodes.length), 'dc-expand-btn');
        b.type = 'button';
        b.addEventListener('click', () => toggleFleet(f.id, null));
        right.append(b);
      }
      head.append(left, right);
      const tiles = el('div', undefined, 'dc-heatmap-tiles');
      if (f.nodes && f.nodes.length) {
        f.nodes.forEach((n) => {
          const t = el('button', '', 'dc-hm-tile ' + nodeColorClass(n, state.metric));
          t.type = 'button';
          t.title = `${n.id} (${f.name}) · ${n.status} · ${n.temp_c}°C · ${n.role}`;
          t.setAttribute('aria-label', t.title);
          t.addEventListener('click', () => toggleFleet(f.id, n.id));
          tiles.append(t);
        });
      } else {
        for (let i = 0; i < f.gpus_total; i++) {
          const t = el('span', '', 'dc-hm-tile planned');
          t.title = `${f.name} #${i + 1} (${T.status.planned})`;
          tiles.append(t);
        }
      }
      grp.append(head, tiles);
      if (isExp && f.nodes && f.nodes.length) {
        grp.append(buildFleetDetailPanel(f, data));
      }
      hm.append(grp);
    });
    host.append(hm);
  };

  const closeDrawer = () => {
    $('dc-backdrop').hidden = true;
    $('dc-drawer').hidden = true;
  };

  const openDrawer = (title, sub, bodyNodes) => {
    const dr = $('dc-drawer');
    dr.replaceChildren();
    const head = el('div', undefined, 'dc-drawer-head');
    const left = el('div');
    left.append(el('h3', title), el('div', sub, 'dc-fleet-sub'));
    const cls = el('button', '×', 'dc-close');
    cls.type = 'button';
    cls.setAttribute('aria-label', 'Close');
    cls.addEventListener('click', closeDrawer);
    head.append(left, cls);
    dr.append(head, ...bodyNodes);
    $('dc-backdrop').hidden = false;
    dr.hidden = false;
  };

  const kvGrid = (pairs) => {
    const g = el('div', undefined, 'dc-kv-grid');
    pairs.forEach(([k, v]) => {
      const box = el('div', undefined, 'dc-kv');
      box.append(el('span', k, 'k'), el('span', v, 'v'));
      g.append(box);
    });
    return g;
  };

  const openNodeDrawer = (fleet, node, data) => {
    const body = [];
    body.push(kvGrid([
      [T.drawer.status, T.status[node.status] || node.status],
      [T.drawer.location, `${fleet.aisle_slot} · Slot #${node.slot}${node.rank !== null && node.rank !== undefined ? ' (r' + node.rank + ')' : ''}`],
      [T.drawer.temp, node.temp_c !== null && node.temp_c !== undefined ? `${node.temp_c}°C` : '—'],
      [T.drawer.power, node.power_w ? `${node.power_w} W` : '—'],
      [T.drawer.clock, node.clock_mhz ? `${node.clock_mhz} MHz${node.throttled ? ' (' + T.drawer.throttled + ')' : ''}` : '—'],
      [T.drawer.link, (node.link_100g || '—').toUpperCase()],
      [T.drawer.role, node.role || '—'],
      [T.drawer.ceph, node.ceph_osd || T.drawer.none],
    ]));
    if (node.note) {
      body.push(el('div', node.note, 'dc-note-box' + (node.status === 'down' ? ' urgent' : '')));
    }
    const linked = (data.actions || []).filter((a) => a.node_id === node.id || a.fleet_id === fleet.id);
    if (linked.length) {
      body.push(el('div', T.drawer.actions, 'dc-kpi-label'));
      linked.forEach((a) => {
        const box = el('div', `${a.title} — ${a.next_step}`, 'dc-note-box' + (a.severity === 'urgent' ? ' urgent' : ''));
        body.push(box);
      });
    }
    openDrawer(node.id, `${T.drawer.node} · ${fleet.name}`, body);
  };

  const openFleetDrawer = (fleet, data) => {
    const body = [];
    body.push(kvGrid([
      [T.drawer.status, T.status[fleet.status] || fleet.status],
      [T.drawer.gpus, `${fleet.gpus_active} / ${fleet.gpus_total}`],
      [T.drawer.location, fleet.aisle_slot],
      [T.drawer.switchLeaf, fleet.switch_leaf || '—'],
      [T.drawer.fabric, fleet.roce_total ? `${fleet.roce_healthy}/${fleet.roce_total} 100G` : '10G / Mgmt'],
      [T.drawer.mcp, fleet.mcp_endpoint || T.drawer.none],
    ]));
    if (fleet.nodes && fleet.nodes.length) {
      body.push(el('div', T.drawer.nodes, 'dc-kpi-label'));
      const grid = el('div', undefined, 'dc-node-grid');
      fleet.nodes.forEach((n) => {
        const cell = el('button', shortNode(n.id), 'dc-node-cell ' + nodeColorClass(n, state.metric));
        cell.type = 'button';
        cell.addEventListener('click', () => openNodeDrawer(fleet, n, data));
        grid.append(cell);
      });
      body.push(grid);
    }
    const linked = (data.actions || []).filter((a) => a.fleet_id === fleet.id);
    if (linked.length) {
      body.push(el('div', T.drawer.actions, 'dc-kpi-label'));
      linked.forEach((a) => {
        body.push(el('div', `${a.title} — ${a.next_step}`, 'dc-note-box' + (a.severity === 'urgent' ? ' urgent' : '')));
      });
    }
    openDrawer(fleet.name, `${T.drawer.fleet} · ${fleet.hw_class}`, body);
  };

  const renderAll = () => {
    const data = activeData();
    if (!data) return;
    renderCommandBar(data);
    renderKpis(data);
    renderActions(data);
    renderMcp(data);
    renderFleetsSection(data);
  };

  const load = async () => {
    try {
      let res = await fetch(LIVE_URL, { credentials: 'omit', cache: 'no-store' });
      if (res.ok) {
        state.liveData = await res.json();
        state.sourceKind = 'live';
      } else {
        res = await fetch(FALLBACK_URL, { credentials: 'omit', cache: 'no-store' });
        if (!res.ok) throw new Error(String(res.status));
        state.liveData = await res.json();
        state.sourceKind = 'snapshot';
      }
      state.countdown = (state.liveData && state.liveData.refresh_seconds) || 60;
      renderAll();
    } catch (err) {
      $('dc-meta').textContent = T.failLoad;
    }
  };

  const init = () => {
    $('dc-refresh-btn').addEventListener('click', load);
    $('dc-sim-btn').addEventListener('click', () => {
      state.simMode = !state.simMode;
      renderAll();
    });
    const metricSel = $('dc-metric-select');
    Object.entries(T.metrics).forEach(([k, v]) => {
      const o = el('option', v); o.value = k; metricSel.append(o);
    });
    metricSel.addEventListener('change', (e) => { state.metric = e.target.value; renderFleetsSection(activeData()); });

    const statusSel = $('dc-status-select');
    Object.entries(T.statusFilter).forEach(([k, v]) => {
      const o = el('option', v); o.value = k; statusSel.append(o);
    });
    statusSel.addEventListener('change', (e) => { state.statusFilter = e.target.value; renderFleetsSection(activeData()); });

    const searchIn = $('dc-search');
    searchIn.placeholder = T.searchPh;
    searchIn.addEventListener('input', (e) => { state.search = e.target.value; renderFleetsSection(activeData()); });

    const expAllBtn = $('dc-expand-all-btn');
    if (expAllBtn) {
      expAllBtn.addEventListener('click', () => {
        const data = activeData();
        const visible = filterFleets(data).filter((f) => f.nodes && f.nodes.length);
        const allOpen = visible.length > 0 && visible.every((f) => state.expandedFleets.has(f.id));
        if (allOpen) visible.forEach((f) => state.expandedFleets.delete(f.id));
        else visible.forEach((f) => state.expandedFleets.add(f.id));
        state.focusNode = null;
        renderFleetsSection(data);
      });
    }

    $('dc-backdrop').addEventListener('click', closeDrawer);
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDrawer(); });

    load();
    setInterval(() => {
      if (state.simMode) return;
      state.countdown -= 1;
      if (state.countdown <= 0) {
        load();
      } else if (state.liveData) {
        renderCommandBar(state.liveData);
      }
    }, 1000);
  };

  init();
})();

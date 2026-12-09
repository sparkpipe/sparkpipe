(() => {
  'use strict';
  const KO = document.documentElement.lang === 'ko';
  const LIVE_URL = '/dc-status-live.json';
  const FALLBACK_URL = '/dc-status.json';
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const HEX = '0123456789abcdef';

  const T = KO ? {
    live: '실시간',
    stale: '지연',
    snapshot: '스냅샷',
    sim: '512+26 확장 미리보기',
    updated: (ts, sec) => `${ts} · ${sec}초 후 갱신`,
    updatedSim: '시뮬레이션 미리보기 · Aisle 0 & 1 (512 Sparks) + 26 M5 Ultra + 워크스테이션',
    simBtn: '512+26 미리보기',
    liveBtn: '실시간(64+1) 복귀',
    kpis: {
      dmetric: 'dmetric 효용 점수',
      dmetricSub: (pot) => `긴급 조치 시 ${pot.toFixed(1)} · 클릭하여 세부 보기`,
      compute: '가동 GPU / 노드',
      computeSub: (s) => `운영 ${s.gpus_active}/${s.gpus_total} · Dev ${s.sparks_dev} · M5UE ${s.m5ue_active}/${s.m5ue_target}`,
      fabric: '100G RoCEv2 패브릭',
      fabricSub: (s) => `듀얼 레일 ${s.roce_100g_healthy}/${s.roce_100g_total} (${s.roce_100g_healthy * 2}/${s.roce_100g_total * 2} 포트)`,
      thermal: '열 · 전력',
      thermalSub: (s, b) => `평균 ${s.temp_avg_c.toFixed(1)}°C · 스로틀 ${s.throttled_gpus} · ${s.power_kw.toFixed(1)}/${b} kW`,
      mcp: 'MCP 서빙 모델',
      mcpSub: (n) => `상시 ${n}개 모델 · 플릿별 + 통합 라우터`,
      ceph: 'Ceph 웜 스토리지',
      cephSub: (s, c) => c ? `${c.used_tb.toFixed(1)}/${c.total_tb.toFixed(1)} TB (${c.used_pct.toFixed(0)}%) · OSD ${s.ceph_osds_up}/${s.ceph_osds_total}` : `OSD ${s.ceph_osds_up}/${s.ceph_osds_total} UP · 20G USB ${s.ceph_usb20g_ok}/${s.ceph_osds_total}`,
    },
    sev: { urgent: '긴급', hill_climb: '고도화', infra: '인프라', watchlist: '관찰 중' },
    status: { healthy: '정상', degraded: '저하', down: '중단', planned: '예정', empty: '비어 있음', connected: '연결됨', unconnected: '미연결' },
    actionsFilter: { all: '전체', urgent: '긴급', hill_climb: '고도화', infra: '인프라', watchlist: '관찰' },
    nextStep: '다음 조치:',
    noActions: '표시할 조치 항목이 없습니다.',
    floorplan: '배치도',
    aisle: (a) => `Aisle ${a}`,
    aisleAxis: (a) => `${a}.1–${a}.f 상단 홀수 / ${a}.0–${a}.e 하단 짝수 · 점 클릭=노드 상세 · 플릿 클릭=전체 노드 · 헤더 클릭=4개 플릿`,
    tableCue: '4개 플릿 ▸',
    fleetHint: '클릭하여 전체 16개 노드 상세 보기 →',
    emptySlot: '미배치',
    helperTag: (id) => `+1 ${id}`,
    swSpine: '스파인 / 코어 스위치',
    swPanelTitle: '스위치 토폴로지 (9232C 리프 · 93108TC-EX 관리 트리)',
    swDetail: '스위치 상세',
    nodeSpotlight: '선택된 노드 상세',
    metrics: { health: 'LED: 상태', temp: 'LED: 온도 °C', disk: 'LED: 디스크 여유', cpu: 'LED: CPU %', fabric: 'LED: 100G 링크' },
    searchPh: '노드, 플릿, 좌표(0.3), 모델 검색…',
    legend: {
      health: [['var(--ok)', '정상'], ['var(--warn)', '저하'], ['var(--crit)', '중단'], ['var(--plan)', '미배치']],
      temp: [['var(--info)', '< 36°C'], ['var(--ok)', '36–44°C'], ['var(--warn)', '45–59°C'], ['var(--crit)', '≥ 60°C']],
      disk: [['var(--ok)', '여유 ≥ 30%'], ['var(--warn)', '여유 15–29%'], ['var(--crit)', '여유 < 15%']],
      cpu: [['var(--info)', '< 20%'], ['var(--ok)', '20–69%'], ['var(--warn)', '70–89%'], ['var(--crit)', '≥ 90%']],
      fabric: [['var(--ok)', '100G UP'], ['var(--info)', '10G'], ['var(--warn)', '저하'], ['var(--crit)', '다운']],
    },
    stats: { temp: '온도', power: '전력', clock: '클럭', cpu: 'CPU', avgCpu: '평균 CPU', disk: '디스크 여유', minDisk: '최소 디스크 여유', bw: '대역폭 (RX/TX)', totalBw: '총 대역폭', fabric: '패브릭', ceph: 'Ceph OSD', role: '역할 / 모델' },
    cephTitle: 'Ceph ds4warm 스토리지',
    cephAvail: (c) => `여유 ${c.avail_tb.toFixed(2)} TB / 전체 ${c.total_tb.toFixed(2)} TB (${c.used_pct.toFixed(1)}% 사용 · ${c.osds_up}/${c.osds_total} OSD · 20G ${c.usb20g_ok}/${c.osds_total})`,
    cols: {
      slot: '슬롯/랭크', id: '노드', status: '상태', role: '역할 / 모델',
      temp_c: '온도', power_w: '전력', clock_mhz: '클럭', cpu_pct: 'CPU',
      disk_free_gb: '디스크 여유', bw_total: '대역폭 (RX/TX)', link_100g: '패브릭', ceph_osd: 'Ceph OSD', note: '비고',
    },
    sidePools: { m5ue: 'M5 Ultra 풀', workstations: '워크스테이션 & 헬퍼', 'sparks-dev': 'Fleet 0 (개발/검증)' },
    served: (n) => `${n.toLocaleString()} req`,
    failLoad: '텔레메트리 데이터를 불러오지 못했습니다.',
  } : {
    live: 'LIVE',
    stale: 'STALE',
    snapshot: 'SNAPSHOT',
    sim: '512+26 SCALE PREVIEW',
    updated: (ts, sec) => `${ts} · next refresh in ${sec}s`,
    updatedSim: 'Simulated scale preview · Aisles 0 & 1 (512 Sparks) + 26 M5 Ultra + Workstations',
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
      cephSub: (s, c) => c ? `${c.used_tb.toFixed(1)}/${c.total_tb.toFixed(1)} TB (${c.used_pct.toFixed(0)}%) · ${s.ceph_osds_up}/${s.ceph_osds_total} OSDs` : `${s.ceph_osds_up}/${s.ceph_osds_total} OSDs UP · ${s.ceph_usb20g_ok}/${s.ceph_osds_total} @ 20G`,
    },
    sev: { urgent: 'URGENT', hill_climb: 'HILL-CLIMB', infra: 'INFRA', watchlist: 'WATCHLIST' },
    status: { healthy: 'HEALTHY', degraded: 'DEGRADED', down: 'DOWN', planned: 'PLANNED', empty: 'EMPTY', connected: 'CONNECTED', unconnected: 'UNCONNECTED' },
    actionsFilter: { all: 'All', urgent: 'Urgent', hill_climb: 'Hill-Climb', infra: 'Infra', watchlist: 'Watchlist' },
    nextStep: 'Next:',
    noActions: 'No action items match this filter.',
    floorplan: 'Floorplan',
    aisle: (a) => `Aisle ${a}`,
    aisleAxis: (a) => `Top Odd (${a}.1–${a}.f) / Bottom Even (${a}.0–${a}.e) · Click dot = node · Click fleet = all 16 nodes · Click header = 4-fleet view`,
    tableCue: '4 fleets ▸',
    fleetHint: 'Click fleet for all 16 nodes →',
    emptySlot: 'Unpopulated',
    helperTag: (id) => `+1 ${id}`,
    swSpine: 'Spine & Core Switches',
    swPanelTitle: 'Switches (9232C 100G Leaves under Odd · 93108TC-EX 10G Tree)',
    swDetail: 'Switch Inspector',
    nodeSpotlight: 'Selected Node Details',
    metrics: { health: 'LED: Health', temp: 'LED: Temp °C', disk: 'LED: Disk Free', cpu: 'LED: CPU %', fabric: 'LED: 100G Link' },
    searchPh: 'Jump to node, fleet, coord (0.3), model…',
    legend: {
      health: [['var(--ok)', 'Healthy'], ['var(--warn)', 'Degraded'], ['var(--crit)', 'Down'], ['var(--plan)', 'Empty']],
      temp: [['var(--info)', '< 36°C'], ['var(--ok)', '36–44°C'], ['var(--warn)', '45–59°C'], ['var(--crit)', '≥ 60°C']],
      disk: [['var(--ok)', '≥ 30% free'], ['var(--warn)', '15–29% free'], ['var(--crit)', '< 15% free']],
      cpu: [['var(--info)', '< 20%'], ['var(--ok)', '20–69%'], ['var(--warn)', '70–89%'], ['var(--crit)', '≥ 90%']],
      fabric: [['var(--ok)', '100G UP'], ['var(--info)', '10G'], ['var(--warn)', 'Degraded'], ['var(--crit)', 'Down']],
    },
    stats: { temp: 'Temp', power: 'Power', clock: 'Clock', cpu: 'CPU', avgCpu: 'Avg CPU', disk: 'Disk Free', minDisk: 'Min Disk Free', bw: 'Bandwidth (RX/TX)', totalBw: 'Bandwidth', fabric: 'Fabric', ceph: 'Ceph OSD', role: 'Role / Model' },
    cephTitle: 'Ceph ds4warm Storage',
    cephAvail: (c) => `${c.avail_tb.toFixed(2)} TB free / ${c.total_tb.toFixed(2)} TB total (${c.used_pct.toFixed(1)}% used · ${c.osds_up}/${c.osds_total} OSDs · ${c.usb20g_ok}/${c.osds_total} @ 20G)`,
    cols: {
      slot: 'Slot / Rank', id: 'Node', status: 'Status', role: 'Role / Model',
      temp_c: 'Temp', power_w: 'Power', clock_mhz: 'Clock', cpu_pct: 'CPU',
      disk_free_gb: 'Disk Free', bw_total: 'Bandwidth (RX/TX)', link_100g: 'Fabric', ceph_osd: 'Ceph OSD', note: 'Notes',
    },
    sidePools: { m5ue: 'M5 Ultra Pool', workstations: 'Workstations & Helpers', 'sparks-dev': 'Fleet 0 (Dev / Qual)' },
    served: (n) => `${n.toLocaleString()} req`,
    failLoad: 'Could not load datacenter telemetry.',
  };

  const state = {
    liveData: null,
    sourceKind: 'snapshot',
    simMode: false,
    showDims: false,
    actionFilter: 'all',
    metric: 'health',
    level: 'floor', // 'floor' | 'table' | 'fleet'
    aisle: 0,
    table: 1,
    fleetId: null,
    focusNode: null,
    selectedSwitchId: null,
    sortBy: 'slot',
    sortDir: 1,
    countdown: 60,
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
    return Number.isNaN(ms) ? iso : new Date(ms + 9 * 3600000).toISOString().slice(0, 19).replace('T', ' ') + ' KST';
  };

  const fmtDisk = (gb) => {
    if (gb === null || gb === undefined) return '—';
    return gb >= 1000 ? `${(gb / 1024).toFixed(2)} TB` : `${gb.toFixed(0)} GB`;
  };

  const fmtBw = (rx, tx) => {
    if ((rx === null || rx === undefined) && (tx === null || tx === undefined)) return '—';
    const f = (v) => ((v || 0) >= 1000 ? `${((v || 0) / 1000).toFixed(2)}G` : `${(v || 0).toFixed(0)}M`);
    return `${f(rx)} / ${f(tx)}`;
  };

  const shortNode = (id) => {
    if (id.startsWith('spark')) return id.slice(5);
    if (id.startsWith('m5u')) return 'm' + id.slice(3);
    return id.slice(0, 4);
  };

  const fleetCoord = (f) => {
    if (f.coord) return String(f.coord).toLowerCase();
    const fallback = { fleet2: '0.0', fleet1: '0.1', fleet4: '0.2', fleet3: '0.3' };
    return fallback[f.id] || null;
  };

  /* Human-friendly default fleet name from physical coordinate (0.1->Fleet 1, 0.0->Fleet 2, 0.3->Fleet 3, 0.2->Fleet 4, ...) */
  const defaultFleetName = (aisle, h) => {
    const pairIdx = Math.floor(h / 2);
    const num = aisle * 16 + pairIdx * 2 + (h % 2 === 1 ? 1 : 2);
    return `Fleet ${num}`;
  };

  const groupLabel = (aisle, tbl, byCoord) => {
    const base = (tbl - 1) * 4;
    const nums = [base + 1, base, base + 3, base + 2].map((h) => {
      const fl = byCoord.get(`${aisle}.${HEX[h]}`);
      return fl ? fl.name : defaultFleetName(aisle, h);
    });
    const first = aisle * 16 + base + 1;
    const last = first + 3;
    const hasPop = [base, base + 1, base + 2, base + 3].some((h) => byCoord.has(`${aisle}.${HEX[h]}`));
    return hasPop ? `Fleet ${first}–${last}` : `Fleet ${first}–${last} (${aisle}.${HEX[base]}–${aisle}.${HEX[base + 3]})`;
  };

  /* Merge live switches with exact physical 9232C + 93108TC-EX room blueprint so unconnected/staged switches are visible */
  const mergedSwitches = (data) => {
    const live = (data.switches || []).map((s) => ({ ...s }));
    const out = [...live];
    const hasMatch = (uc, modelKey) => out.some((s) => (s.under_coord || '').toLowerCase() === uc && (s.model || '').includes(modelKey));

    // 9232C under every Odd fleet (Top row sockets -> Odd fleet, Bottom row sockets -> Even fleet)
    for (let aisle = 0; aisle <= 1; aisle++) {
      for (let h = 1; h < 16; h += 2) {
        const oddC = `${aisle}.${HEX[h]}`;
        const evenC = `${aisle}.${HEX[h - 1]}`;
        const tbl = Math.floor(h / 4) + 1;
        if (!hasMatch(oddC, '9232')) {
          out.push({
            id: `9232-${oddC}`, model: 'Nexus 9232C', role: '100G RoCEv2 Leaf',
            aisle, table: tbl, under_coord: oddC, serves_coords: [oddC, evenC],
            status: 'unconnected', ports_up: 0, ports_total: 32,
            uplink: '100G → Nexus 9236C Spine',
            note: `Top sockets → ${defaultFleetName(aisle, h)} (${oddC}), Bottom sockets → ${defaultFleetName(aisle, h - 1)} (${evenC})`,
          });
        }
      }
    }

    // 93108TC-EX 10G management tree (3m cable reach):
    // Root under 1.d + stacked Aisle-1 4th-row on top of it; across the aisle under 0.d are the two Aisle-0 4th-row 93108s;
    // under 0.4 sits the 93108 for Fleets 1 & 2.
    const mgmtBlueprint = [
      { id: '93108-root', aisle: 1, table: 4, under_coord: '1.d', serves_coords: ['1.d', '1.f', '0.d'], status: 'unconnected', ports_up: 0, ports_total: 48, uplink: 'Root 10G Mgmt Switch', note: 'Root 93108 under 1.d; uplinks stacked Aisle-1 93108 and both Aisle-0 4th-row 93108s under 0.d (3m reach).' },
      { id: '93108-1d-top', aisle: 1, table: 4, under_coord: '1.d', serves_coords: ['1.c', '1.e'], status: 'unconnected', ports_up: 0, ports_total: 48, uplink: 'Direct → 93108-root (@1.d)', note: 'Stacked directly on top of Root 93108 under 1.d for Aisle 1 even column.' },
      { id: '93108-0d-odd', aisle: 0, table: 4, under_coord: '0.d', serves_coords: ['0.9', '0.b', '0.d', '0.f'], status: 'unconnected', ports_up: 0, ports_total: 48, uplink: 'Across aisle → 93108-root (@1.d)', note: 'Aisle 0 4th-row Odd 93108 under 0.d; feeds 2 downstream Odd 93108s.' },
      { id: '93108-0d-even', aisle: 0, table: 4, under_coord: '0.d', serves_coords: ['0.8', '0.a', '0.c', '0.e'], status: 'unconnected', ports_up: 0, ports_total: 48, uplink: 'Across aisle → 93108-root (@1.d)', note: 'Aisle 0 4th-row Even 93108 under 0.d; feeds 2 downstream Even 93108s.' },
      { id: '93108-0.4', aisle: 0, table: 2, under_coord: '0.4', serves_coords: ['0.1', '0.0'], status: 'unconnected', ports_up: 0, ports_total: 48, uplink: 'Direct → 93108 @0.d', note: 'Downstream 93108 under 0.4 serving Fleet 1 (0.1) & Fleet 2 (0.0).' },
    ];
    mgmtBlueprint.forEach((bp) => {
      const alreadyHas = out.some((s) => (s.under_coord || '').toLowerCase() === bp.under_coord && (s.model || '').includes('93108'));
      if (!alreadyHas) {
        out.push({ model: 'Nexus 93108TC-EX', role: '10G Mgmt Tree', ...bp });
      }
    });
    return out;
  };

  const nodeLedClass = (node, metric) => {
    if (!node || node.status === 'planned' || node.status === 'empty') return 'empty';
    if (metric === 'temp') {
      const t = node.temp_c || 0;
      if (t >= 60) return 't-hot';
      if (t >= 45) return 't-warm';
      if (t < 36) return 't-cool';
      return 't-norm';
    }
    if (metric === 'disk') {
      if (node.disk_used_pct === null || node.disk_used_pct === undefined) return node.status === 'down' ? 'down' : '';
      const freePct = 100 - node.disk_used_pct;
      if (freePct < 15) return 't-hot';
      if (freePct < 30) return 't-warm';
      return 't-norm';
    }
    if (metric === 'cpu') {
      if (node.cpu_pct === null || node.cpu_pct === undefined) return node.status === 'down' ? 'down' : '';
      if (node.cpu_pct >= 90) return 't-hot';
      if (node.cpu_pct >= 70) return 't-warm';
      if (node.cpu_pct < 20) return 't-cool';
      return 't-norm';
    }
    if (metric === 'fabric') {
      if (node.link_100g === 'down') return 'down';
      if (node.link_100g === 'degraded') return 'degraded';
      if (node.link_100g === '10g' || node.link_100g === 'na') return 't-cool';
      return '';
    }
    if (node.status === 'down') return 'down';
    if (node.status === 'degraded') return 'degraded';
    return '';
  };

  const fleetStats = (f) => {
    const nodes = f.nodes || [];
    const cpus = nodes.map((n) => n.cpu_pct).filter((v) => v !== null && v !== undefined);
    const disks = nodes.map((n) => n.disk_free_gb).filter((v) => v !== null && v !== undefined);
    const bw = nodes.reduce((acc, n) => acc + (n.bw_rx_mbps || 0) + (n.bw_tx_mbps || 0), 0);
    const hasBw = nodes.some((n) => n.bw_rx_mbps !== null && n.bw_rx_mbps !== undefined);
    return {
      avgCpu: cpus.length ? `${(cpus.reduce((a, b) => a + b, 0) / cpus.length).toFixed(1)}%` : '—',
      minDisk: disks.length ? fmtDisk(Math.min(...disks)) : '—',
      totalBw: hasBw ? (bw >= 1000 ? `${(bw / 1000).toFixed(2)} Gbps` : `${bw.toFixed(0)} Mbps`) : '—',
    };
  };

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
    const existingCoords = new Set(clone.fleets.map(fleetCoord).filter(Boolean));
    for (let aisle = 0; aisle <= 1; aisle++) {
      for (let h = 0; h < 16; h++) {
        const coord = `${aisle}.${HEX[h]}`;
        if (existingCoords.has(coord)) continue;
        const tbl = Math.floor(h / 4) + 1;
        const [mName, topo, ctx] = models[(aisle * 16 + h) % models.length];
        const fName = defaultFleetName(aisle, h);
        const nodes = [];
        for (let s = 1; s <= 16; s++) {
          const nid = `spark${aisle}${HEX[h]}${HEX[s - 1]}`;
          const isWarn = aisle === 1 && h === 5 && s === 11;
          nodes.push({
            id: nid, slot: s, rank: s - 1, status: isWarn ? 'degraded' : 'healthy',
            role: `${mName} r${s - 1}`, temp_c: isWarn ? 54 : 34 + ((h * 5 + s * 3) % 12),
            power_w: 80 + ((h + s) % 12), clock_mhz: isWarn ? 1950 : 2200, throttled: isWarn,
            link_100g: 'up', cpu_pct: 12 + ((h * 7 + s * 5) % 45),
            disk_free_gb: 1450 + ((h * 110 + s * 45) % 1800), disk_total_gb: 3650,
            disk_used_pct: 32 + ((h * 3 + s) % 38),
            bw_rx_mbps: 180 + ((h * 90 + s * 35) % 900), bw_tx_mbps: 160 + ((h * 85 + s * 30) % 850),
            ceph_osd: null, note: isWarn ? 'Simulated thermal watch' : '',
          });
        }
        const helpers = (h % 4 === 3) ? [{
          id: `helper${aisle}t${tbl}`, slot: 33, rank: null, status: 'healthy',
          role: 'Cold-RAID / Staging Helper (+1)', temp_c: 35, power_w: 44, clock_mhz: 2200,
          throttled: false, link_100g: '10g', cpu_pct: 8.5, disk_free_gb: 2800, disk_total_gb: 3650,
          disk_used_pct: 23.3, bw_rx_mbps: 120, bw_tx_mbps: 95, ceph_osd: null, note: 'Helper node (+1)',
        }] : [];
        clone.fleets.push({
          id: `f-${aisle}-${HEX[h]}`, name: fName, pool: 'sparks-prod',
          aisle, table: tbl, coord,
          aisle_slot: `${h % 2 === 1 ? 'Odd' : 'Even'}-${Math.floor(h / 2) + 1}`,
          aisle_side: h % 2 === 1 ? 'odd' : 'even',
          switch_leaf: `9232 @ ${aisle}.${HEX[h % 2 === 1 ? h : h + 1]}`,
          mcp_endpoint: `f${aisle}${HEX[h]}`, hw_class: 'dgx-spark',
          status: (aisle === 1 && h === 5) ? 'degraded' : 'healthy',
          gpus_active: 16, gpus_total: 16, roce_healthy: 16, roce_total: 16,
          temp_min_c: 34, temp_max_c: (aisle === 1 && h === 5) ? 54 : 45,
          power_kw: 1.35, ceph_osds_up: 0, ceph_osds_total: 0,
          helper_nodes: helpers,
          workloads: [{ model: mName, topology: topo, context: ctx, replicas: 1, status: (aisle === 1 && h === 5) ? 'degraded' : 'healthy' }],
          nodes,
        });
      }
    }
    const m5Nodes = [];
    for (let i = 0; i < 26; i++) {
      m5Nodes.push({
        id: `m5u${i}`, slot: i + 1, rank: i, status: 'healthy',
        role: i < 16 ? 'Metal 512GB unified inference' : 'Metal compile & draft pool',
        temp_c: 38 + (i % 9), power_w: 145 + (i % 18), clock_mhz: 1620, throttled: false,
        link_100g: '10g', cpu_pct: 22 + (i % 35), disk_free_gb: 2200 + (i * 40) % 1400,
        disk_total_gb: 4000, disk_used_pct: 35, bw_rx_mbps: 420, bw_tx_mbps: 380,
        ceph_osd: null, note: 'M5 Ultra 512 GB',
      });
    }
    clone.fleets.push({
      id: 'm5ue-pool', name: 'M5 Ultra Pool', pool: 'm5ue', hw_class: 'm5-ultra',
      status: 'healthy', gpus_active: 26, gpus_total: 26, roce_healthy: 0, roce_total: 0,
      temp_min_c: 38, temp_max_c: 46, power_kw: 4.0, ceph_osds_up: 0, ceph_osds_total: 0,
      workloads: [{ model: 'Metal Unified Pool', topology: '26× M5 Ultra', context: '512 GB/node', replicas: 26, status: 'healthy' }],
      nodes: m5Nodes,
    });
    clone.switches = mergedSwitches(clone).map((s) => ({
      ...s, status: s.status === 'degraded' ? 'degraded' : 'connected',
      ports_up: s.ports_up || (s.model && s.model.includes('9232') ? 32 : 36),
    }));
    clone.summary = {
      ...clone.summary,
      dmetric: 94.8, dmetric_potential: 98.5,
      gpus_active: 496, gpus_total: 512, sparks_prod: 512,
      m5ue_active: 26, m5ue_target: 26,
      roce_100g_healthy: 511, roce_100g_total: 512,
      temp_avg_c: 39.2, temp_max_c: 54.0, throttled_gpus: 1,
      power_kw: 48.2, resident_models_count: 14,
    };
    return clone;
  };

  const activeData = () => (state.simMode && state.liveData ? buildScalePreview(state.liveData) : state.liveData);

  const buildRing = (score) => {
    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('viewBox', '0 0 64 64'); svg.setAttribute('class', 'dc-ring'); svg.setAttribute('aria-hidden', 'true');
    const r = 25; const c = 2 * Math.PI * r;
    const bg = document.createElementNS(SVG_NS, 'circle');
    bg.setAttribute('cx', '32'); bg.setAttribute('cy', '32'); bg.setAttribute('r', String(r)); bg.setAttribute('class', 'dc-ring-bg');
    const fg = document.createElementNS(SVG_NS, 'circle');
    fg.setAttribute('cx', '32'); fg.setAttribute('cy', '32'); fg.setAttribute('r', String(r)); fg.setAttribute('class', 'dc-ring-fg');
    fg.setAttribute('stroke-dasharray', c.toFixed(2));
    fg.setAttribute('stroke-dashoffset', (c * (1 - Math.max(0, Math.min(100, score)) / 100)).toFixed(2));
    const txt = document.createElementNS(SVG_NS, 'text');
    txt.setAttribute('x', '32'); txt.setAttribute('y', '32'); txt.setAttribute('class', 'dc-ring-txt');
    txt.textContent = score.toFixed(0);
    svg.append(bg, fg, txt);
    return svg;
  };

  const renderCommandBar = (data) => {
    const pill = $('dc-live-pill'); const meta = $('dc-meta');
    pill.className = 'dc-live-pill';
    let label = T.live;
    if (state.simMode) { pill.classList.add('sim'); label = T.sim; meta.textContent = T.updatedSim; }
    else {
      const ageSec = data.generated_at ? Math.max(0, Math.round((Date.now() - Date.parse(data.generated_at)) / 1000)) : 0;
      if (state.sourceKind === 'snapshot') { pill.classList.add('snapshot'); label = T.snapshot; }
      else if (ageSec > 300) { pill.classList.add('stale'); label = `${T.stale} (${Math.floor(ageSec / 60)}m)`; }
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
    const cephFleet = (data.fleets || []).find((f) => f.ceph);
    const ceph = cephFleet ? cephFleet.ceph : null;
    const wrap = $('dc-kpis');
    wrap.replaceChildren();

    const dm = el('button', undefined, 'dc-kpi dc-kpi-dmetric'); dm.type = 'button';
    dm.addEventListener('click', () => { state.showDims = !state.showDims; $('dc-dmetric-panel').hidden = !state.showDims; });
    const dmInfo = el('div');
    dmInfo.append(el('div', T.kpis.dmetric, 'dc-kpi-label'), el('div', s.dmetric.toFixed(2), 'dc-kpi-val'), el('div', T.kpis.dmetricSub(s.dmetric_potential || s.dmetric), 'dc-kpi-sub'));
    dm.append(buildRing(s.dmetric), dmInfo);
    wrap.append(dm);

    const makeKpi = (label, val, sub, pct, barCls) => {
      const card = el('div', undefined, 'dc-kpi');
      card.append(el('div', label, 'dc-kpi-label'), el('div', val, 'dc-kpi-val'), el('div', sub, 'dc-kpi-sub'));
      if (pct !== null) {
        const bar = el('div', undefined, 'dc-kpi-bar');
        const fill = el('i', '', barCls || '');
        fill.style.width = `${Math.max(2, Math.min(100, pct))}%`;
        bar.append(fill); card.append(bar);
      }
      return card;
    };

    const gpuPct = s.gpus_total ? (100 * s.gpus_active) / s.gpus_total : 0;
    const fabricPct = s.roce_100g_total ? (100 * s.roce_100g_healthy) / s.roce_100g_total : 100;
    const cephPct = ceph ? ceph.used_pct : (s.ceph_osds_total ? (100 * s.ceph_osds_up) / s.ceph_osds_total : 100);
    const cephBarCls = ceph ? (ceph.used_pct >= 85 ? 'crit' : ceph.used_pct >= 75 ? 'warn' : 'info') : '';

    wrap.append(
      makeKpi(T.kpis.compute, `${s.gpus_active}/${s.gpus_total}`, T.kpis.computeSub(s), gpuPct, gpuPct < 90 ? 'warn' : ''),
      makeKpi(T.kpis.fabric, `${s.roce_100g_healthy}/${s.roce_100g_total}`, T.kpis.fabricSub(s), fabricPct, fabricPct < 100 ? 'warn' : ''),
      makeKpi(T.kpis.thermal, `${s.temp_max_c.toFixed(0)}°C max`, T.kpis.thermalSub(s, budget), (100 * s.power_kw) / budget, s.throttled_gpus > 0 ? 'warn' : 'info'),
      makeKpi(T.kpis.mcp, `${s.resident_models_count} models`, T.kpis.mcpSub(s.resident_models_count), 100, 'info'),
      makeKpi(T.kpis.ceph, ceph ? `${ceph.avail_tb.toFixed(1)} TB free` : `${s.ceph_osds_up}/${s.ceph_osds_total}`, T.kpis.cephSub(s, ceph), cephPct, cephBarCls)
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

  /* Context-aware navigation helpers */
  const openFloor = () => { state.level = 'floor'; state.fleetId = null; state.focusNode = null; state.selectedSwitchId = null; renderStage(activeData()); };
  const openTable = (aisle, table) => { state.level = 'table'; state.aisle = aisle; state.table = table; state.fleetId = null; state.focusNode = null; state.selectedSwitchId = null; renderStage(activeData()); };
  const openFleet = (fleetId, nodeId = null) => {
    const data = activeData();
    const fl = (data.fleets || []).find((f) => f.id === fleetId);
    if (!fl) return;
    const coord = fleetCoord(fl);
    if (coord) {
      state.aisle = Number(coord.split('.')[0]);
      state.table = Math.floor(parseInt(coord.split('.')[1], 16) / 4) + 1;
    }
    state.level = 'fleet';
    state.fleetId = fleetId;
    state.focusNode = nodeId;
    state.selectedSwitchId = null;
    renderStage(data);
    const target = nodeId ? (document.querySelector('.dc-spotlight') || document.querySelector(`[data-node-row="${nodeId}"]`)) : $('floorplan');
    if (target) target.scrollIntoView({ behavior: 'smooth', block: 'center' });
  };
  const openSwitch = (swId) => {
    state.selectedSwitchId = state.selectedSwitchId === swId ? null : swId;
    renderStage(activeData());
    const sp = document.querySelector('.dc-spotlight');
    if (sp) sp.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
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
    if (!list.length) { grid.append(el('div', T.noActions, 'dc-empty')); return; }

    list.forEach((a) => {
      const card = el('article', undefined, `dc-action ${a.severity}`);
      const top = el('div', undefined, 'dc-action-top');
      top.append(el('span', T.sev[a.severity] || a.severity, `dc-badge ${a.severity}`));
      const right = el('div'); right.style.display = 'flex'; right.style.gap = '6px'; right.style.alignItems = 'center';
      if (a.impact) right.append(el('span', a.impact, 'dc-chip'));
      if (a.dmetric_delta) right.append(el('span', `${a.dmetric_delta} dmetric`, 'dc-delta'));
      top.append(right);
      card.append(top, el('div', a.title, 'dc-action-title'), el('div', a.location || '', 'dc-action-loc'), el('p', a.summary, 'dc-action-desc'), el('div', `${T.nextStep} ${a.next_step}`, 'dc-action-next'));
      card.addEventListener('click', () => { if (a.fleet_id) openFleet(a.fleet_id, a.node_id || null); });
      grid.append(card);
    });
  };

  const renderMcp = (data) => {
    const wrap = $('dc-mcp-strip');
    wrap.replaceChildren();
    (data.mcp_endpoints || []).forEach((ep) => {
      const card = el('article', undefined, 'dc-mcp-card' + (ep.status === 'degraded' ? ' degraded' : ''));
      const head = el('div', undefined, 'dc-mcp-head');
      const fl = (data.fleets || []).find((f) => f.id === ep.fleet_id || f.mcp_endpoint === ep.id);
      const coord = fl ? fleetCoord(fl) : null;
      head.append(el('span', fl ? `${fl.name}${coord ? ' · ' + coord : ''}` : ep.label, 'dc-mcp-id'), el('span', T.status[ep.status] || ep.status, `dc-badge ${ep.status}`));
      const list = el('div', undefined, 'dc-mcp-models');
      (ep.models || []).forEach((m) => {
        const row = el('div', undefined, 'dc-mcp-model');
        row.append(el('span', m.name, 'name'), el('span', `${m.topology} · ${m.served_count ? T.served(m.served_count) : m.context}`, 'meta'));
        list.append(row);
      });
      card.append(head, list);
      if (fl) card.addEventListener('click', () => openFleet(fl.id, null));
      wrap.append(card);
    });
  };

  const makeCephBox = (ceph) => {
    const box = el('div', undefined, 'dc-ceph-box');
    const top = el('div', undefined, 'dc-ceph-top');
    const hCls = ceph.health === 'HEALTH_OK' ? 'healthy' : 'degraded';
    top.append(el('span', T.cephTitle), el('span', ceph.health || 'CEPH', `dc-badge ${hCls}`));
    const bar = el('div', undefined, 'dc-ceph-bar');
    const fill = el('i', '', ceph.used_pct >= 85 ? 'crit' : ceph.used_pct >= 75 ? 'warn' : '');
    fill.style.width = `${Math.min(100, ceph.used_pct)}%`;
    bar.append(fill);
    box.append(top, bar, el('div', T.cephAvail(ceph), 'dc-l2-sub'));
    return box;
  };

  const makeSwitchInspector = (sw, data) => {
    const byCoord = new Map();
    (data.fleets || []).forEach((f) => { const c = fleetCoord(f); if (c) byCoord.set(c, f); });
    const box = el('div', undefined, 'dc-spotlight' + (sw.status === 'degraded' ? ' down' : ''));
    const head = el('div', undefined, 'dc-spotlight-head');
    const h3 = el('h3');
    h3.append(
      el('span', `${sw.id}`),
      el('span', sw.model, 'dc-chip'),
      el('span', T.status[sw.status] || sw.status, `dc-badge ${sw.status === 'connected' ? 'healthy' : sw.status === 'unconnected' ? 'empty' : 'degraded'}`)
    );
    const cls = el('button', '×', 'dc-close-sm'); cls.type = 'button'; cls.setAttribute('aria-label', 'Close');
    cls.addEventListener('click', () => { state.selectedSwitchId = null; renderStage(activeData()); });
    head.append(h3, cls);
    box.append(head);

    const kpis = el('div', undefined, 'dc-l3-kpis');
    [
      ['Role', sw.role || '—'],
      ['Physical Slot', sw.under_coord ? `under ${sw.under_coord}` : 'Core / Spine'],
      ['Ports UP', sw.ports_total ? `${sw.ports_up} / ${sw.ports_total}` : '—'],
      ['Uplink', sw.uplink || '—'],
    ].forEach(([k, v]) => {
      const s = el('div', undefined, 'dc-stat');
      s.append(el('span', k, 'k'), el('span', v, 'v'));
      kpis.append(s);
    });
    box.append(kpis);
    if (sw.note) box.append(el('div', sw.note, 'dc-note-box'));

    if (sw.serves_coords && sw.serves_coords.length) {
      const row = el('div', undefined, 'dc-tabs');
      sw.serves_coords.forEach((sc) => {
        const fl = byCoord.get(sc);
        const btn = el('button', fl ? `${fl.name} (${sc}) →` : sc, 'dc-tab');
        btn.type = 'button';
        if (fl) btn.addEventListener('click', () => openFleet(fl.id, null));
        row.append(btn);
      });
      box.append(row);
    }
    return box;
  };

  const makeNodeSpotlight = (fl, node) => {
    const box = el('div', undefined, 'dc-spotlight' + (node.status === 'down' ? ' down' : ''));
    const head = el('div', undefined, 'dc-spotlight-head');
    const h3 = el('h3');
    h3.append(
      el('span', node.id),
      el('span', T.status[node.status] || node.status, `dc-badge ${node.status}`),
      el('span', `${fl.name}${fleetCoord(fl) ? ' · ' + fleetCoord(fl) : ''} · Slot #${node.slot || '+1'}${node.rank !== null && node.rank !== undefined ? ' (r' + node.rank + ')' : ''}`, 'dc-chip')
    );
    const cls = el('button', '×', 'dc-close-sm'); cls.type = 'button'; cls.setAttribute('aria-label', 'Close');
    cls.addEventListener('click', () => { state.focusNode = null; renderStage(activeData()); });
    head.append(h3, cls);
    box.append(head);

    const kpis = el('div', undefined, 'dc-l3-kpis');
    [
      [T.stats.role, node.role || '—'],
      [T.stats.temp, node.temp_c !== null && node.temp_c !== undefined ? `${node.temp_c}°C` : '—'],
      [T.stats.power, node.power_w ? `${node.power_w} W` : '—'],
      [T.stats.clock, node.clock_mhz ? `${node.clock_mhz} MHz${node.throttled ? ' !' : ''}` : '—'],
      [T.stats.cpu, node.cpu_pct !== null && node.cpu_pct !== undefined ? `${node.cpu_pct.toFixed(1)}%` : '—'],
      [T.stats.disk, node.disk_free_gb !== null && node.disk_free_gb !== undefined ? `${fmtDisk(node.disk_free_gb)} (${(100 - (node.disk_used_pct || 0)).toFixed(0)}% free)` : '—'],
      [T.stats.bw, fmtBw(node.bw_rx_mbps, node.bw_tx_mbps)],
      [T.stats.fabric, node.link_100g === 'up' ? '100G Dual UP' : (node.link_100g || '—').toUpperCase()],
      [T.stats.ceph, node.ceph_osd || '—'],
    ].forEach(([k, v]) => {
      const s = el('div', undefined, 'dc-stat');
      s.append(el('span', k, 'k'), el('span', v, 'v'));
      kpis.append(s);
    });
    box.append(kpis);
    if (node.note) box.append(el('div', node.note, 'dc-note-box' + (node.status === 'down' ? ' urgent' : '')));
    return box;
  };

  const renderCrumbsAndLegend = (data) => {
    const byCoord = new Map();
    (data.fleets || []).forEach((f) => { const c = fleetCoord(f); if (c) byCoord.set(c, f); });

    const leg = $('dc-legend');
    leg.replaceChildren();
    (T.legend[state.metric] || T.legend.health).forEach(([col, txt]) => {
      const s = el('span'); const sw = el('i', '', 'dc-sw'); sw.style.background = col;
      s.append(sw, document.createTextNode(txt)); leg.append(s);
    });

    const crumbs = $('dc-crumbs');
    crumbs.replaceChildren();
    const b1 = el('button', T.floorplan, 'dc-crumb' + (state.level === 'floor' ? ' current' : ''));
    b1.type = 'button'; b1.addEventListener('click', openFloor);
    crumbs.append(b1);

    if (state.level === 'table' || state.level === 'fleet') {
      const fl = state.fleetId ? (data.fleets || []).find((f) => f.id === state.fleetId) : null;
      const hasCoord = fl ? Boolean(fleetCoord(fl)) : true;
      if (hasCoord) {
        const gLabel = `${T.aisle(state.aisle)} · ${groupLabel(state.aisle, state.table, byCoord)}`;
        crumbs.append(el('span', '›', 'dc-crumb-sep'));
        const b2 = el('button', gLabel, 'dc-crumb' + (state.level === 'table' ? ' current' : ''));
        b2.type = 'button'; b2.addEventListener('click', () => openTable(state.aisle, state.table));
        crumbs.append(b2);
      }
      if (state.level === 'fleet' && fl) {
        const c = fleetCoord(fl);
        crumbs.append(el('span', '›', 'dc-crumb-sep'));
        const b3 = el('button', c ? `${fl.name} (${c})` : fl.name, 'dc-crumb current');
        b3.type = 'button';
        crumbs.append(b3);
      }
    }
  };

  /* LEVEL 1: HORIZONTAL PHYSICAL FLOORPLAN (Aisle 0 TOP / Wall, Aisle 1 BOTTOM; Odd TOP, Even BOTTOM) */
  const renderFloorplan = (data, switches) => {
    const byCoord = new Map();
    (data.fleets || []).forEach((f) => { const c = fleetCoord(f); if (c) byCoord.set(c, f); });

    const floor = el('div', undefined, 'dc-floor');
    [0, 1].forEach((aisle) => {
      const block = el('div', undefined, 'dc-aisle-block');
      const head = el('div', undefined, 'dc-aisle-head');
      let aisleActive = 0; let aisleTotal = 0;
      for (let h = 0; h < 16; h++) {
        const fl = byCoord.get(`${aisle}.${HEX[h]}`);
        if (fl) { aisleActive += fl.gpus_active; aisleTotal += fl.gpus_total; }
      }
      const title = el('div', undefined, 'dc-aisle-title');
      title.append(el('span', T.aisle(aisle)), el('span', aisleTotal ? `${aisleActive}/${aisleTotal} GPUs` : T.emptySlot, `dc-badge ${aisleTotal ? (aisleActive < aisleTotal ? 'degraded' : 'healthy') : 'empty'}`));
      head.append(title, el('span', T.aisleAxis(aisle), 'dc-aisle-axis'));
      block.append(head);

      const row = el('div', undefined, 'dc-tables-row');
      for (let tbl = 1; tbl <= 4; tbl++) {
        const base = (tbl - 1) * 4;
        // ODD ON TOP (base+1, base+3), EVEN ON BOTTOM (base, base+2)
        const order = [base + 1, base + 3, base, base + 2];
        const tblFleets = order.map((h) => byCoord.get(`${aisle}.${HEX[h]}`) || null);
        const pop = tblFleets.filter(Boolean);
        const helpers = pop.flatMap((f) => (f.helper_nodes || []).map((hn) => ({ fleet: f, node: hn })));
        const hasIssue = pop.some((f) => f.status === 'degraded' || f.status === 'down');
        const gActive = pop.reduce((a, f) => a + f.gpus_active, 0);
        const gTotal = pop.reduce((a, f) => a + f.gpus_total, 0);

        const card = el('article', undefined, 'dc-table-card' + (hasIssue ? ' has-issue' : '') + (!pop.length ? ' empty-table' : ''));
        card.addEventListener('click', () => openTable(aisle, tbl));

        const th = el('div', undefined, 'dc-table-head');
        th.append(el('span', groupLabel(aisle, tbl, byCoord), 'dc-table-id'));
        const tm = el('span', undefined, 'dc-table-meta');
        tm.append(el('span', pop.length ? `${gActive}/${gTotal}` : '0/64'), el('span', T.tableCue, 'dc-table-cue'));
        th.append(tm);
        card.append(th);

        const quad = el('div', undefined, 'dc-table-quad');
        order.forEach((h) => {
          const coord = `${aisle}.${HEX[h]}`;
          const fl = byCoord.get(coord);
          const fName = fl ? fl.name : defaultFleetName(aisle, h);
          const box = el('div', undefined, 'dc-fleet-led-box' + (!fl ? ' empty' : fl.status === 'degraded' || fl.status === 'down' ? ' degraded' : ''));
          if (fl) {
            box.title = `${fName} (${coord}) — click for all 16 nodes`;
            box.addEventListener('click', (e) => { e.stopPropagation(); openFleet(fl.id, null); });
          }
          const top = el('div', undefined, 'dc-fleet-led-top');
          top.append(el('span', fName, 'dc-fleet-name-sm'), el('span', coord, 'dc-coord'));
          const mLabel = fl && fl.workloads && fl.workloads[0] ? fl.workloads[0].model : T.emptySlot;
          box.append(top, el('div', mLabel, 'dc-fleet-led-model'));

          const leds = el('div', undefined, 'dc-leds');
          for (let i = 0; i < 16; i++) {
            const nd = fl && fl.nodes ? fl.nodes[i] : null;
            const led = el('button', '', 'dc-led ' + nodeLedClass(nd, state.metric));
            led.type = 'button';
            if (nd) {
              led.title = `${nd.id} (${fName} · ${coord}) · ${nd.status} · ${nd.temp_c}°C · Disk ${fmtDisk(nd.disk_free_gb)} — click for node details`;
              led.setAttribute('aria-label', led.title);
              led.addEventListener('click', (e) => { e.stopPropagation(); openFleet(fl.id, nd.id); });
            } else {
              led.tabIndex = -1;
            }
            leds.append(led);
          }
          box.append(leds);

          if (fl && fl.ceph) {
            const cb = el('div', undefined, 'dc-kpi-bar');
            const cf = el('i', '', fl.ceph.used_pct >= 85 ? 'crit' : fl.ceph.used_pct >= 75 ? 'warn' : 'info');
            cf.style.width = `${Math.min(100, fl.ceph.used_pct)}%`;
            cb.append(cf);
            cb.title = T.cephAvail(fl.ceph);
            box.append(cb);
          }
          quad.append(box);
        });
        card.append(quad);

        if (helpers.length) {
          const hRow = el('div', undefined, 'dc-led-helper-row');
          hRow.append(el('span', '33rd / Helper'));
          helpers.forEach(({ fleet, node }) => {
            const pill = el('button', undefined, 'dc-helper-pill');
            pill.type = 'button';
            pill.style.cursor = 'pointer';
            pill.append(el('i', '', 'dc-helper-dot' + (node.status === 'down' ? ' down' : '')), el('span', T.helperTag(node.id)));
            pill.title = `${node.id} · ${fmtDisk(node.disk_free_gb)} free — click for details`;
            pill.addEventListener('click', (e) => { e.stopPropagation(); openFleet(fleet.id, node.id); });
            hRow.append(pill);
          });
          card.append(hRow);
        }

        const tblSwitches = switches.filter((sw) => sw.aisle === aisle && sw.table === tbl);
        if (tblSwitches.length) {
          const swRow = el('div', undefined, 'dc-sw-strip');
          tblSwitches.forEach((sw) => {
            const p = el('button', undefined, `dc-sw-pill ${sw.status || 'connected'}`);
            p.type = 'button';
            const portTxt = sw.status !== 'unconnected' && sw.ports_total ? ` ${sw.ports_up}/${sw.ports_total}` : '';
            p.append(el('i', '', 'dc-sw-dot'), el('span', `${sw.id}${sw.under_coord ? ' @' + sw.under_coord : ''}${portTxt}`));
            p.title = `${sw.id} (${sw.model}) · ${sw.role} · ${sw.status} — click for switch details`;
            p.addEventListener('click', (e) => { e.stopPropagation(); openSwitch(sw.id); });
            swRow.append(p);
          });
          card.append(swRow);
        }
        row.append(card);
      }
      block.append(row);
      floor.append(block);
    });

    const coreSwitches = switches.filter((sw) => sw.aisle === null || sw.aisle === undefined || !sw.table);
    if (coreSwitches.length) {
      const sb = el('div', undefined, 'dc-spine-bar');
      sb.append(el('span', T.swSpine, 'dc-spine-title'));
      const sl = el('div', undefined, 'dc-spine-list');
      coreSwitches.forEach((sw) => {
        const p = el('button', undefined, `dc-sw-pill ${sw.status || 'connected'}`);
        p.type = 'button';
        const portTxt = sw.ports_total ? ` · ${sw.ports_up}/${sw.ports_total}` : '';
        p.append(el('i', '', 'dc-sw-dot'), el('span', `${sw.id} (${sw.model} · ${sw.role}${portTxt})`));
        p.title = sw.note || sw.uplink || sw.role;
        p.addEventListener('click', (e) => { e.stopPropagation(); openSwitch(sw.id); });
        sl.append(p);
      });
      sb.append(sl);
      floor.append(sb);
    }

    // Non-aisle pools (M5 Ultra, Workstations, Fleet 0 Dev)
    const side = el('div', undefined, 'dc-side-pools');
    const devFleet = (data.fleets || []).find((f) => f.pool === 'sparks-dev');
    const m5Fleet = (data.fleets || []).find((f) => f.pool === 'm5ue');
    const wsPool = (data.pools || []).find((p) => p.id === 'workstations');
    const m5Pool = (data.pools || []).find((p) => p.id === 'm5ue');

    const makeSideCard = (title, badgeTxt, badgeCls, nodes, sub, onFleetClick, onNodeClick) => {
      const c = el('article', undefined, 'dc-side-pool');
      const h = el('div', undefined, 'dc-side-pool-head');
      h.append(el('h3', title), el('span', badgeTxt, `dc-badge ${badgeCls}`));
      c.append(h);
      if (nodes && nodes.length) {
        const leds = el('div', undefined, 'dc-leds');
        leds.style.gridTemplateColumns = `repeat(${Math.min(16, nodes.length)}, minmax(0, 1fr))`;
        nodes.forEach((n) => {
          const l = el('button', '', 'dc-led ' + nodeLedClass(n, state.metric));
          l.type = 'button';
          l.title = `${n.id} · ${n.status} — click for details`;
          if (onNodeClick) l.addEventListener('click', (e) => { e.stopPropagation(); onNodeClick(n); });
          leds.append(l);
        });
        c.append(leds);
      }
      c.append(el('div', sub, 'dc-l2-sub'));
      if (onFleetClick) c.addEventListener('click', onFleetClick);
      return c;
    };

    const allHelpers = (data.fleets || []).flatMap((f) => (f.helper_nodes || []).map((n) => ({ fleet: f, node: n })));
    side.append(
      makeSideCard(
        T.sidePools.m5ue,
        m5Fleet ? `${m5Fleet.gpus_active}/${m5Fleet.gpus_total}` : `0/${(m5Pool && m5Pool.target) || 26}`,
        m5Fleet ? 'm5' : 'planned',
        m5Fleet ? m5Fleet.nodes : [],
        m5Fleet ? 'Metal 512 GB unified pool · Click dot or card' : 'Target 26× M5 Ultra · Preview in 512+26 mode',
        m5Fleet ? () => openFleet(m5Fleet.id, null) : null,
        m5Fleet ? (n) => openFleet(m5Fleet.id, n.id) : null
      ),
      makeSideCard(
        T.sidePools.workstations,
        `${(wsPool && wsPool.active) || allHelpers.length}/${(wsPool && wsPool.target) || 12}`,
        'healthy',
        allHelpers.map((x) => x.node),
        'Control plane, dev workstations & cold-RAID helpers',
        () => openTable(0, 1),
        (n) => { const found = allHelpers.find((x) => x.node.id === n.id); if (found) openFleet(found.fleet.id, n.id); }
      ),
      makeSideCard(
        T.sidePools['sparks-dev'],
        devFleet ? `${devFleet.gpus_active}/${devFleet.gpus_total}` : '16/16',
        'healthy',
        devFleet ? devFleet.nodes : [],
        'Reserved for sparkpipe dev qualification · Click dot or card',
        devFleet ? () => openFleet(devFleet.id, null) : null,
        devFleet ? (n) => openFleet(devFleet.id, n.id) : null
      )
    );
    floor.append(side);
    return floor;
  };

  /* LEVEL 2: TABLE VIEW (4 Fleets: ODD ON TOP, EVEN ON BOTTOM) */
  const renderTableView = (data, switches) => {
    const byCoord = new Map();
    (data.fleets || []).forEach((f) => { const c = fleetCoord(f); if (c) byCoord.set(c, f); });

    const base = (state.table - 1) * 4;
    // ODD ON TOP (base+1, base+3), EVEN ON BOTTOM (base, base+2)
    const order = [base + 1, base + 3, base, base + 2];
    const view = el('div', undefined, 'dc-table-view');
    const grid = el('div', undefined, 'dc-table-grid');

    order.forEach((h) => {
      const coord = `${state.aisle}.${HEX[h]}`;
      const fl = byCoord.get(coord);
      const fName = fl ? fl.name : defaultFleetName(state.aisle, h);
      if (!fl) {
        const empty = el('article', undefined, 'dc-l2-card empty');
        empty.append(el('div', `${fName} (${coord} · ${h % 2 === 1 ? 'Odd' : 'Even'})`, 'dc-fleet-name-sm'), el('div', T.emptySlot, 'dc-empty'));
        grid.append(empty);
        return;
      }

      const card = el('article', undefined, `dc-l2-card ${fl.status}`);
      card.addEventListener('click', () => openFleet(fl.id, null));

      const head = el('div', undefined, 'dc-l2-head');
      const title = el('div', undefined, 'dc-l2-title');
      const h3 = el('h3');
      h3.append(el('span', fl.name), el('span', coord, 'dc-coord'));
      if (fl.mcp_endpoint) h3.append(el('span', fl.mcp_endpoint, 'dc-chip'));
      if (fl.ceph) h3.append(el('span', 'CEPH', 'dc-chip ceph'));
      title.append(h3, el('div', `${h % 2 === 1 ? 'Odd (Top)' : 'Even (Bottom)'} · ${fl.switch_leaf || fl.hw_class}`, 'dc-l2-sub'));
      head.append(title, el('span', `${T.status[fl.status] || fl.status} ${fl.gpus_active}/${fl.gpus_total}`, `dc-badge ${fl.status}`));
      card.append(head);

      const wWrap = el('div', undefined, 'dc-tabs');
      (fl.workloads || []).forEach((w) => {
        wWrap.append(el('span', `${w.model} · ${w.topology}`, 'dc-chip' + (w.status === 'degraded' ? ' degraded' : '')));
      });
      card.append(wWrap);

      const ng = el('div', undefined, 'dc-node-grid');
      (fl.nodes || []).forEach((n) => {
        const cell = el('button', shortNode(n.id), 'dc-node-cell ' + nodeLedClass(n, state.metric));
        cell.type = 'button';
        cell.title = `${n.id} · ${n.role} · ${n.temp_c}°C · CPU ${n.cpu_pct ?? '—'}% · Disk ${fmtDisk(n.disk_free_gb)} — click for node details`;
        cell.addEventListener('click', (e) => { e.stopPropagation(); openFleet(fl.id, n.id); });
        ng.append(cell);
      });
      card.append(ng);

      const st = fleetStats(fl);
      const statsGrid = el('div', undefined, 'dc-l2-stats');
      [
        [T.stats.temp, fl.temp_min_c !== null ? `${fl.temp_min_c}–${fl.temp_max_c}°C` : '—'],
        [T.stats.power, `${fl.power_kw.toFixed(2)} kW`],
        [T.stats.fabric, fl.roce_total ? `${fl.roce_healthy}/${fl.roce_total} 100G` : '10G'],
        [T.stats.avgCpu, st.avgCpu],
        [T.stats.minDisk, st.minDisk],
        [T.stats.totalBw, st.totalBw],
      ].forEach(([k, v]) => {
        const box = el('div', undefined, 'dc-stat');
        box.append(el('span', k, 'k'), el('span', v, 'v'));
        statsGrid.append(box);
      });
      card.append(statsGrid);

      if (fl.ceph) card.append(makeCephBox(fl.ceph));
      if (fl.helper_nodes && fl.helper_nodes.length) {
        const hBox = el('div', undefined, 'dc-led-helper-row');
        hBox.append(el('span', '33rd / Helper Node'));
        fl.helper_nodes.forEach((hn) => {
          const p = el('button', undefined, 'dc-helper-pill');
          p.type = 'button'; p.style.cursor = 'pointer';
          p.append(el('i', '', 'dc-helper-dot' + (hn.status === 'down' ? ' down' : '')), el('span', `${hn.id} · ${fmtDisk(hn.disk_free_gb)} free`));
          p.addEventListener('click', (e) => { e.stopPropagation(); openFleet(fl.id, hn.id); });
          hBox.append(p);
        });
        card.append(hBox);
      }

      card.append(el('div', T.fleetHint, 'dc-action-loc'));
      grid.append(card);
    });

    view.append(grid);

    const tblSwitches = switches.filter((sw) => sw.aisle === state.aisle && sw.table === state.table);
    if (tblSwitches.length) {
      view.append(el('div', T.swPanelTitle, 'dc-spine-title'));
      const swGrid = el('div', undefined, 'dc-sw-grid');
      tblSwitches.forEach((sw) => {
        const sc = el('div', undefined, `dc-sw-card ${sw.status || 'connected'}`);
        sc.style.cursor = 'pointer';
        sc.addEventListener('click', () => openSwitch(sw.id));
        const sh = el('div', undefined, 'dc-sw-card-head');
        sh.append(
          el('span', `${sw.id}${sw.under_coord ? ' @ ' + sw.under_coord : ''}`),
          el('span', T.status[sw.status] || sw.status, `dc-badge ${sw.status === 'connected' ? 'healthy' : sw.status === 'unconnected' ? 'empty' : 'degraded'}`)
        );
        sc.append(
          sh,
          el('div', `${sw.model} · ${sw.role}${sw.ports_total ? ' · ' + sw.ports_up + '/' + sw.ports_total + ' ports UP' : ''}`, 'dc-l2-sub'),
          el('div', `${sw.serves_coords && sw.serves_coords.length ? 'Serves: ' + sw.serves_coords.join(', ') + ' · ' : ''}${sw.uplink || ''}`, 'dc-l2-sub')
        );
        if (sw.note) sc.append(el('div', sw.note, 'dc-action-desc'));
        swGrid.append(sc);
      });
      view.append(swGrid);
    }
    return view;
  };

  /* LEVEL 3: FLEET FULL DETAIL VIEW (Selected Node Spotlight + ALL 16+1 Nodes Table) */
  const statusOrder = { down: 0, degraded: 1, healthy: 2, planned: 3 };

  const renderFleetView = (data, switches) => {
    const fl = (data.fleets || []).find((f) => f.id === state.fleetId);
    if (!fl) return el('div', T.emptySlot, 'dc-empty');

    const view = el('div', undefined, 'dc-l3-view');
    const allNodes = [...(fl.nodes || []), ...(fl.helper_nodes || [])];

    // If user clicked a specific node dot, show its full spotlight card right at the top!
    if (state.focusNode) {
      const targetNode = allNodes.find((n) => n.id === state.focusNode);
      if (targetNode) view.append(makeNodeSpotlight(fl, targetNode));
    }

    const hdr = el('div', undefined, 'dc-l3-header');
    const top = el('div', undefined, 'dc-l3-top');
    const coord = fleetCoord(fl);

    const left = el('div');
    const h2 = el('h2');
    h2.append(el('span', fl.name));
    if (coord) h2.append(el('span', coord, 'dc-coord'));
    h2.append(el('span', `${T.status[fl.status] || fl.status} ${fl.gpus_active}/${fl.gpus_total}`, `dc-badge ${fl.status}`));
    const fSwitches = coord ? switches.filter((sw) => (sw.serves_coords || []).includes(coord) || sw.under_coord === coord) : [];
    fSwitches.forEach((sw) => {
      const sp = el('button', undefined, `dc-sw-pill ${sw.status || 'connected'}`);
      sp.type = 'button';
      sp.append(el('i', '', 'dc-sw-dot'), el('span', `${sw.id}${sw.status !== 'unconnected' ? ' ' + sw.ports_up + '/' + sw.ports_total : ''}`));
      sp.addEventListener('click', () => openSwitch(sw.id));
      h2.append(sp);
    });
    left.append(h2, el('div', `${fl.aisle_slot || ''} · ${fl.switch_leaf || fl.hw_class}${fl.mcp_endpoint ? ' · MCP: ' + fl.mcp_endpoint : ''}`, 'dc-l2-sub'));

    const sibWrap = el('div', undefined, 'dc-tabs');
    if (coord) {
      const base = (state.table - 1) * 4;
      [base + 1, base, base + 3, base + 2].forEach((h) => {
        const sc = `${state.aisle}.${HEX[h]}`;
        const sf = (data.fleets || []).find((x) => fleetCoord(x) === sc);
        if (!sf) return;
        const b = el('button', `${sf.name} (${sc})`, 'dc-tab' + (sf.id === fl.id ? ' active' : ''));
        b.type = 'button';
        b.addEventListener('click', () => openFleet(sf.id, null));
        sibWrap.append(b);
      });
    }
    top.append(left, sibWrap);
    hdr.append(top);

    const st = fleetStats(fl);
    const kpis = el('div', undefined, 'dc-l3-kpis');
    [
      [T.stats.temp, fl.temp_min_c !== null ? `${fl.temp_min_c}–${fl.temp_max_c}°C` : '—'],
      [T.stats.power, `${fl.power_kw.toFixed(2)} kW`],
      [T.stats.fabric, fl.roce_total ? `${fl.roce_healthy}/${fl.roce_total} 100G` : '10G'],
      [T.stats.avgCpu, st.avgCpu],
      [T.stats.minDisk, st.minDisk],
      [T.stats.totalBw, st.totalBw],
    ].forEach(([k, v]) => {
      const box = el('div', undefined, 'dc-stat');
      box.append(el('span', k, 'k'), el('span', v, 'v'));
      kpis.append(box);
    });
    hdr.append(kpis);
    if (fl.ceph) hdr.append(makeCephBox(fl.ceph));

    const linked = (data.actions || []).filter((a) => a.fleet_id === fl.id);
    linked.forEach((a) => {
      hdr.append(el('div', `[${T.sev[a.severity] || a.severity}] ${a.title} — ${a.next_step}`, 'dc-note-box' + (a.severity === 'urgent' ? ' urgent' : '')));
    });
    view.append(hdr);

    const hasCeph = allNodes.some((n) => n.ceph_osd);
    const colKeys = ['slot', 'id', 'status', 'role', 'temp_c', 'power_w', 'clock_mhz', 'cpu_pct', 'disk_free_gb', 'bw_total', 'link_100g'];
    if (hasCeph) colKeys.push('ceph_osd');
    colKeys.push('note');
    const numCols = new Set(['temp_c', 'power_w', 'clock_mhz', 'cpu_pct', 'disk_free_gb', 'bw_total']);

    allNodes.sort((a, b) => {
      const k = state.sortBy;
      let va = k === 'bw_total' ? ((a.bw_rx_mbps || 0) + (a.bw_tx_mbps || 0)) : a[k];
      let vb = k === 'bw_total' ? ((b.bw_rx_mbps || 0) + (b.bw_tx_mbps || 0)) : b[k];
      if (k === 'status') { va = statusOrder[va] ?? 9; vb = statusOrder[vb] ?? 9; }
      if (va === null || va === undefined) va = -1;
      if (vb === null || vb === undefined) vb = -1;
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
        else { state.sortBy = k; state.sortDir = (k === 'temp_c' || k === 'power_w' || k === 'cpu_pct' || k === 'bw_total') ? -1 : 1; }
        renderStage(activeData());
      });
      hrow.append(th);
    });
    thead.append(hrow);
    tbl.append(thead);

    const tbody = el('tbody');
    allNodes.forEach((n) => {
      const cls = ['dc-row-clickable'];
      if (n.status === 'down') cls.push('row-down');
      else if (n.status === 'degraded') cls.push('row-degraded');
      if (state.focusNode === n.id) cls.push('row-focus');
      const tr = el('tr', undefined, cls.join(' '));
      tr.dataset.nodeRow = n.id;
      tr.addEventListener('click', () => { state.focusNode = state.focusNode === n.id ? null : n.id; renderStage(activeData()); });

      const slotTxt = n.slot ? `#${String(n.slot).padStart(2, '0')}${n.rank !== null && n.rank !== undefined ? ' · r' + n.rank : ''}` : '+1';
      tr.append(el('td', slotTxt, 'dim'));
      tr.append(el('td', n.id));
      const stTd = el('td'); stTd.append(el('span', T.status[n.status] || n.status, `dc-badge ${n.status}`)); tr.append(stTd);
      tr.append(el('td', n.role || '—'));

      const tempCls = n.temp_c >= 60 ? 'num hot' : n.temp_c >= 45 ? 'num warm' : 'num';
      tr.append(el('td', n.temp_c !== null && n.temp_c !== undefined ? `${n.temp_c}°C` : '—', tempCls));
      tr.append(el('td', n.power_w ? `${n.power_w} W` : '—', 'num'));
      tr.append(el('td', n.clock_mhz ? `${n.clock_mhz} MHz${n.throttled ? ' !' : ''}` : '—', n.throttled ? 'num warm' : 'num'));

      const cpuCls = n.cpu_pct >= 90 ? 'num hot' : n.cpu_pct >= 70 ? 'num warm' : 'num';
      tr.append(el('td', n.cpu_pct !== null && n.cpu_pct !== undefined ? `${n.cpu_pct.toFixed(1)}%` : '—', cpuCls));

      const diskTd = el('td', undefined, 'num');
      if (n.disk_free_gb !== null && n.disk_free_gb !== undefined) {
        diskTd.append(document.createTextNode(fmtDisk(n.disk_free_gb)));
        if (n.disk_used_pct !== null && n.disk_used_pct !== undefined) {
          const mb = el('span', undefined, 'dc-mini-bar');
          const fi = el('i', '', n.disk_used_pct >= 85 ? 'crit' : n.disk_used_pct >= 70 ? 'warn' : '');
          fi.style.width = `${Math.min(100, n.disk_used_pct)}%`;
          mb.append(fi); mb.title = `${n.disk_used_pct.toFixed(1)}% used`;
          diskTd.append(mb);
        }
      } else { diskTd.textContent = '—'; diskTd.className = 'num dim'; }
      tr.append(diskTd);

      tr.append(el('td', fmtBw(n.bw_rx_mbps, n.bw_tx_mbps), 'num'));
      const linkTxt = n.link_100g === 'up' ? '100G UP' : (n.link_100g || '—').toUpperCase();
      const linkCls = n.link_100g === 'up' ? 'ok' : n.link_100g === 'down' ? 'crit' : 'dim';
      tr.append(el('td', linkTxt, linkCls));
      if (hasCeph) tr.append(el('td', n.ceph_osd || '—', n.ceph_osd ? '' : 'dim'));
      tr.append(el('td', n.note || '', 'note'));
      tbody.append(tr);
    });
    tbl.append(tbody);
    scroll.append(tbl);
    view.append(scroll);
    return view;
  };

  const renderStage = (data) => {
    renderCrumbsAndLegend(data);
    const switches = mergedSwitches(data);
    const stage = $('dc-stage');
    stage.replaceChildren();
    if (state.selectedSwitchId) {
      const sw = switches.find((s) => s.id === state.selectedSwitchId);
      if (sw) stage.append(makeSwitchInspector(sw, data));
    }
    if (state.level === 'table') stage.append(renderTableView(data, switches));
    else if (state.level === 'fleet') stage.append(renderFleetView(data, switches));
    else stage.append(renderFloorplan(data, switches));
  };

  const renderAll = () => {
    const data = activeData();
    if (!data) return;
    renderCommandBar(data);
    renderKpis(data);
    renderActions(data);
    renderMcp(data);
    renderStage(data);
  };

  const handleSearch = (query) => {
    const q = query.trim().toLowerCase();
    if (!q) return;
    const data = activeData();
    if (!data) return;
    const sw = mergedSwitches(data).find((s) => s.id.toLowerCase() === q || s.id.toLowerCase().includes(q));
    if (sw) { openSwitch(sw.id); return; }
    for (const f of data.fleets || []) {
      const c = fleetCoord(f);
      if (c === q || f.id.toLowerCase() === q || f.name.toLowerCase().includes(q)) { openFleet(f.id, null); return; }
      const allN = [...(f.nodes || []), ...(f.helper_nodes || [])];
      const nd = allN.find((n) => n.id.toLowerCase() === q || n.id.toLowerCase().includes(q));
      if (nd) { openFleet(f.id, nd.id); return; }
      if ((f.workloads || []).some((w) => w.model.toLowerCase().includes(q))) { openFleet(f.id, null); return; }
    }
  };

  const load = async () => {
    try {
      let res = await fetch(LIVE_URL, { credentials: 'omit', cache: 'no-store' });
      if (res.ok) { state.liveData = await res.json(); state.sourceKind = 'live'; }
      else {
        res = await fetch(FALLBACK_URL, { credentials: 'omit', cache: 'no-store' });
        if (!res.ok) throw new Error(String(res.status));
        state.liveData = await res.json(); state.sourceKind = 'snapshot';
      }
      state.countdown = (state.liveData && state.liveData.refresh_seconds) || 60;
      renderAll();
    } catch (err) {
      $('dc-meta').textContent = T.failLoad;
    }
  };

  const init = () => {
    $('dc-refresh-btn').addEventListener('click', load);
    $('dc-sim-btn').addEventListener('click', () => { state.simMode = !state.simMode; renderAll(); });

    const metricSel = $('dc-metric-select');
    Object.entries(T.metrics).forEach(([k, v]) => { const o = el('option', v); o.value = k; metricSel.append(o); });
    metricSel.addEventListener('change', (e) => { state.metric = e.target.value; renderStage(activeData()); });

    const searchIn = $('dc-search');
    searchIn.placeholder = T.searchPh;
    searchIn.addEventListener('keydown', (e) => { if (e.key === 'Enter') handleSearch(e.target.value); });

    load();
    setInterval(() => {
      if (state.simMode) return;
      state.countdown -= 1;
      if (state.countdown <= 0) load();
      else if (state.liveData) renderCommandBar(state.liveData);
    }, 1000);
  };

  init();
})();

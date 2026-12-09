(() => {
  'use strict';
  const KO = document.documentElement.lang === 'ko';
  const LIVE_URL = '/dc-status-live.json';
  const HIST_URL = '/dc-history-live.json';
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
      ceph: '스토리지 & SSD SMART',
      cephSub: (s, c) => {
        const err = (s.ssd_errors_total || 0) + (s.ext_ssd_errors_total || 0);
        const tbw = ((s.ssd_tbw_total || 0) + (s.ext_ssd_tbw_total || 0)).toFixed(0);
        return c
          ? `${c.used_tb.toFixed(1)}/${c.total_tb.toFixed(1)} TB (${c.used_pct.toFixed(0)}%) · 20G ${s.ceph_usb20g_ok}/${s.ceph_osds_total} · SSD 오류 ${err} · ${tbw} TBW`
          : `OSD ${s.ceph_osds_up}/${s.ceph_osds_total} · 20G ${s.ceph_usb20g_ok}/${s.ceph_osds_total} · SSD 오류 ${err}`;
      },
    },
    sev: { urgent: '긴급', hill_climb: '고도화', infra: '인프라', watchlist: '관찰 중' },
    status: { healthy: '정상', degraded: '저하', down: '중단', broken: '고장', planned: '예정', empty: '비어 있음', connected: '연결됨', unconnected: '미연결', up: 'UP', unused: '미사용' },
    actionsFilter: { all: '전체', urgent: '긴급', hill_climb: '고도화', infra: '인프라', watchlist: '관찰' },
    nextStep: '다음 조치:',
    noActions: '표시할 조치 항목이 없습니다.',
    floorplan: '배치도',
    swFloorplan: '스위치 배선도',
    swMapTitle: '스위치 전용 물리 배치도 & 스위치 간 케이블',
    swMapSub: '스위치 클릭 = 커넥터 페이스플레이트 · 케이블 클릭 = 양단 포트 및 대역폭 상세',
    showPlanned: '예정 케이블 표시',
    cableFilters: { all: '전체 케이블', '100g': '100G 트렁크', mgmt: '1G 관리 / WAN', planned: '예정 / 미연결' },
    cableCols: { a: '출발 스위치 · 포트', b: '도착 대상 · 포트', route: '물리 경로', speed: '속도', kind: '종류', status: '상태', bw: '대역폭 (RX/TX)', note: '비고' },
    aisle: (a) => `Aisle ${a}`,
    aisleAxis: (a) => `상단 홀수 (${a}.1–${a}.f) / 하단 짝수 (${a}.0–${a}.e) · 11× π-트라이어드 (0 상단 / 1 좌 / 2 우) · Spark=단일 노드 차트 · 플릿=16노드 · 스위치=커넥터`,
    zoomPod: '확대 ▸',
    oddSide: '홀수 측 (상단 · 11× π-트라이어드)',
    evenSide: '짝수 측 (하단 · 11× π-트라이어드)',
    swBayTitle: '이 테이블의 물리 스위치 (클릭하여 커넥터 및 대역폭 상세 보기)',
    emptySlot: '미배치',
    swSpine: '스파인 / 코어 스위치',
    swDetail: '스위치',
    portFilters: { all: '전체 포트', up: '연결됨 (UP)', down: '장애 / 고장', unused: '미사용' },
    portCols: { idx: '포트', row: '열', status: '상태', speed: '속도', bw: '대역폭 (RX/TX)', peer: '연결 대상', fleet: '플릿', vlan: 'VLAN', errors: '오류', note: '비고' },
    openPeer: (p) => `노드 ${p} 차트 보기 →`,
    openFleetBtn: (name) => `${name} 전체 노드 →`,
    charts: { temp: 'GPU 온도 (°C)', gpuPower: 'GPU 사용률 (%) / 전력 (W)', cpu: 'CPU 사용률 (%)', bw: '네트워크 대역폭 (RX / TX)', swBw: '스위치 대역폭 (RX / TX)', swTemp: '스위치 ASIC / 최고 온도 (°C)' },
    sensorsTitle: '실시간 NX-OS 온도 센서 (show environment temperature)',
    sensorsSub: '흡기 허용 범위 0–40°C · Minor 알람 / Major 셧다운 임계치',
    swSsdTitle: '스위치 내부 Bootflash SSD SMART 상태',
    swSsdSub: '5년+(43,800h) 노후 드라이브 또는 마모 ≥ 25% 시 주의 표시 · 시리얼 비공개',
    metrics: { health: '색상: 상태', temp: '색상: 온도 °C', disk: '색상: 디스크 여유', ssd: '색상: SSD SMART', cpu: '색상: CPU %', fabric: '색상: 100G 링크' },
    searchPh: '노드, 스위치, 플릿, 좌표 검색…',
    legend: {
      health: [['var(--ok)', '정상'], ['var(--warn)', '저하'], ['var(--crit)', '중단'], ['var(--info)', '33번째 헬퍼'], ['var(--plan)', '비어 있음']],
      temp: [['var(--info)', '< 36°C'], ['var(--ok)', '36–44°C'], ['var(--warn)', '45–59°C'], ['var(--crit)', '≥ 60°C']],
      disk: [['var(--ok)', '여유 ≥ 30%'], ['var(--warn)', '여유 15–29%'], ['var(--crit)', '여유 < 15%']],
      ssd: [['var(--ok)', '오류 0 · 정상'], ['var(--warn)', '수명 ≥ 20% / USB 480M / 오류로그'], ['var(--crit)', '미디어 오류 / 경고 / 예비 < 20%']],
      cpu: [['var(--info)', '< 20%'], ['var(--ok)', '20–69%'], ['var(--warn)', '70–89%'], ['var(--crit)', '≥ 90%']],
      fabric: [['var(--ok)', '100G UP'], ['var(--info)', '10G'], ['var(--warn)', '저하'], ['var(--crit)', '다운']],
    },
    stats: { temp: '온도', power: '전력', clock: '클럭', gpu: 'GPU 사용률', cpu: 'CPU', avgCpu: '평균 CPU', disk: '디스크 여유', minDisk: '최소 디스크 여유', ssd: 'SSD 수명 / TBW', bw: '대역폭 (RX/TX)', totalBw: '총 대역폭', fabric: '패브릭', ceph: 'Ceph OSD', role: '역할 / 모델' },
    ssdPanelTitle: '실시간 SSD SMART 수명 / 쓰기량 / 오류 통계',
    ssdPanelSub: '내장 NVMe 및 외장 Ceph USB-NVMe (5분 주기 SMART 수집 · 시리얼 비공개)',
    cephTitle: 'Ceph ds4warm 스토리지',
    cephAvail: (c) => `여유 ${c.avail_tb.toFixed(2)} TB / 전체 ${c.total_tb.toFixed(2)} TB (${c.used_pct.toFixed(1)}% 사용 · ${c.osds_up}/${c.osds_total} OSD · 20G ${c.usb20g_ok}/${c.osds_total})`,
    cols: {
      slot: '플릿.번호', id: '노드', status: '상태', role: '역할 / 모델',
      temp_c: '온도', gpu_util_pct: 'GPU', power_w: '전력', clock_mhz: '클럭', cpu_pct: 'CPU',
      disk_free_gb: '디스크 여유', ssd_tbw: 'SSD 수명/TBW', ssd_media_errors: 'SSD 오류', bw_total: '대역폭 (RX/TX)', link_100g: '패브릭', ceph_osd: 'Ceph OSD (USB / 수명)', note: '비고',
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
      ceph: 'Storage & SSD SMART',
      cephSub: (s, c) => {
        const err = (s.ssd_errors_total || 0) + (s.ext_ssd_errors_total || 0);
        const tbw = ((s.ssd_tbw_total || 0) + (s.ext_ssd_tbw_total || 0)).toFixed(0);
        return c
          ? `${c.used_tb.toFixed(1)}/${c.total_tb.toFixed(1)} TB (${c.used_pct.toFixed(0)}%) · 20G ${s.ceph_usb20g_ok}/${s.ceph_osds_total} · ${err} SSD err · ${tbw} TBW`
          : `${s.ceph_osds_up}/${s.ceph_osds_total} OSDs · 20G ${s.ceph_usb20g_ok}/${s.ceph_osds_total} · ${err} SSD err`;
      },
    },
    sev: { urgent: 'URGENT', hill_climb: 'HILL-CLIMB', infra: 'INFRA', watchlist: 'WATCHLIST' },
    status: { healthy: 'HEALTHY', degraded: 'DEGRADED', down: 'DOWN', broken: 'BROKEN', planned: 'PLANNED', empty: 'EMPTY', connected: 'CONNECTED', unconnected: 'UNCONNECTED', up: 'UP', unused: 'UNUSED' },
    actionsFilter: { all: 'All', urgent: 'Urgent', hill_climb: 'Hill-Climb', infra: 'Infra', watchlist: 'Watchlist' },
    nextStep: 'Next:',
    noActions: 'No action items match this filter.',
    floorplan: 'Floorplan',
    swFloorplan: 'Switch Fabric',
    swMapTitle: 'Switch-Only Physical Floorplan & Inter-Switch Cabling',
    swMapSub: 'Click any switch = connector faceplate · Click any cable = endpoint ports & bandwidth · Hover switch = trace its cables',
    showPlanned: 'Show planned cables',
    cableFilters: { all: 'All cables', '100g': '100G Trunks', mgmt: '1G Mgmt / WAN', planned: 'Planned' },
    cableCols: { a: 'Endpoint A (Switch · Port)', b: 'Endpoint B (Peer · Port)', route: 'Physical Route', speed: 'Speed', kind: 'Type', status: 'Status', bw: 'Bandwidth (RX/TX)', note: 'Notes' },
    aisle: (a) => `Aisle ${a}`,
    aisleAxis: (a) => `Top Odd (${a}.1–${a}.f) / Bottom Even (${a}.0–${a}.e) · 11× π-Triads (0 top / 1 left / 2 right) · Click Spark = single-node charts · Click switch = connectors`,
    zoomPod: 'Zoom pod ▸',
    oddSide: 'Odd Side (Top · 11× π-Triads)',
    evenSide: 'Even Side (Bottom · 11× π-Triads)',
    swBayTitle: 'Switches Physically Under This Table (click any switch or connector for details)',
    emptySlot: 'Unassigned',
    swSpine: 'Spine & Core Switches',
    swDetail: 'Switch',
    portFilters: { all: 'All ports', up: 'Connected (UP)', down: 'Down / Fault', unused: 'Unused' },
    portCols: { idx: 'Port', row: 'Row', status: 'Status', speed: 'Speed', bw: 'Bandwidth (RX/TX)', peer: 'Connected Peer', fleet: 'Fleet', vlan: 'VLAN', errors: 'Errors', note: 'Notes' },
    openPeer: (p) => `Inspect node ${p} charts →`,
    openFleetBtn: (name) => `All ${name} nodes →`,
    charts: { temp: 'GPU Temp (°C)', gpuPower: 'GPU Util (%) & Power (W)', cpu: 'CPU Usage (%)', bw: 'Network Bandwidth (RX / TX)', swBw: 'Switch Bandwidth (RX / TX)', swTemp: 'Switch ASIC / Max Temp (°C)' },
    sensorsTitle: 'Live NX-OS Thermal Sensors (show environment temperature)',
    sensorsSub: 'Intake spec 0–40°C · NX-OS Minor alarm / Major shutdown thresholds',
    swSsdTitle: 'Switch Internal Bootflash SSD (SMART)',
    swSsdSub: 'Watchlist highlights ≥ 5 yr (43,800h) power-on age or ≥ 25% wear · no serials',
    metrics: { health: 'Color: Health', temp: 'Color: Temp °C', disk: 'Color: Disk Free', ssd: 'Color: SSD SMART', cpu: 'Color: CPU %', fabric: 'Color: 100G Link' },
    searchPh: 'Jump to node, switch, fleet, coord…',
    legend: {
      health: [['var(--ok)', 'Healthy'], ['var(--warn)', 'Degraded'], ['var(--crit)', 'Down'], ['var(--info)', '33rd Helper'], ['var(--plan)', 'Empty']],
      temp: [['var(--info)', '< 36°C'], ['var(--ok)', '36–44°C'], ['var(--warn)', '45–59°C'], ['var(--crit)', '≥ 60°C']],
      disk: [['var(--ok)', '≥ 30% free'], ['var(--warn)', '15–29% free'], ['var(--crit)', '< 15% free']],
      ssd: [['var(--ok)', '0 err · Healthy'], ['var(--warn)', 'Wear ≥ 20% / USB 480M / Err Log'], ['var(--crit)', 'Media Err / Crit Warn / Spare Low']],
      cpu: [['var(--info)', '< 20%'], ['var(--ok)', '20–69%'], ['var(--warn)', '70–89%'], ['var(--crit)', '≥ 90%']],
      fabric: [['var(--ok)', '100G UP'], ['var(--info)', '10G'], ['var(--warn)', 'Degraded'], ['var(--crit)', 'Down']],
    },
    stats: { temp: 'Temp', power: 'Power', clock: 'Clock', gpu: 'GPU Util', cpu: 'CPU', avgCpu: 'Avg CPU', disk: 'Disk Free', minDisk: 'Min Disk Free', ssd: 'SSD Wear / TBW', bw: 'Bandwidth (RX/TX)', totalBw: 'Bandwidth', fabric: 'Fabric', ceph: 'Ceph OSD', role: 'Role / Model' },
    ssdPanelTitle: 'Live SSD SMART Health, Wear & Error Stats',
    ssdPanelSub: 'Internal NVMe + External Ceph USB-NVMe (5-min SMART cache · no serials)',
    cephTitle: 'Ceph ds4warm Storage',
    cephAvail: (c) => `${c.avail_tb.toFixed(2)} TB free / ${c.total_tb.toFixed(2)} TB total (${c.used_pct.toFixed(1)}% used · ${c.osds_up}/${c.osds_total} OSDs · ${c.usb20g_ok}/${c.osds_total} @ 20G)`,
    cols: {
      slot: 'Fleet.n', id: 'Node', status: 'Status', role: 'Role / Model',
      temp_c: 'Temp', gpu_util_pct: 'GPU', power_w: 'Power', clock_mhz: 'Clock', cpu_pct: 'CPU',
      disk_free_gb: 'Disk Free', ssd_tbw: 'SSD Wear/TBW', ssd_media_errors: 'SSD Err', bw_total: 'Bandwidth (RX/TX)', link_100g: 'Fabric', ceph_osd: 'Ceph OSD (USB / Wear)', note: 'Notes',
    },
    sidePools: { m5ue: 'M5 Ultra Pool', workstations: 'Workstations & Helpers', 'sparks-dev': 'Fleet 0 (Dev / Qual)' },
    served: (n) => `${n.toLocaleString()} req`,
    failLoad: 'Could not load datacenter telemetry.',
  };

  const state = {
    liveData: null,
    history: { timestamps: [], nodes: {}, switches: {} },
    sourceKind: 'snapshot',
    simMode: false,
    showDims: false,
    actionFilter: 'all',
    metric: 'health',
    level: 'floor', // 'floor' | 'switches' | 'table' | 'fleet' | 'node' | 'switch'
    aisle: 0,
    table: 1,
    fleetId: null,
    nodeId: null,
    switchId: null,
    focusPortIdx: null,
    selectedCableId: null,
    showPlannedCables: true,
    cableFilter: 'all',
    portFilter: 'all',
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
  const fmtDisk = (gb) => (gb === null || gb === undefined ? '—' : gb >= 1000 ? `${(gb / 1024).toFixed(2)} TB` : `${gb.toFixed(0)} GB`);
  const fmtBw = (rx, tx) => {
    if ((rx === null || rx === undefined) && (tx === null || tx === undefined)) return '—';
    const f = (v) => {
      const x = v || 0;
      if (x >= 1000) return `${(x / 1000).toFixed(2)}G`;
      if (x >= 10) return `${x.toFixed(0)}M`;
      return `${x.toFixed(1)}M`;
    };
    return `${f(rx)} / ${f(tx)}`;
  };
  const shortNode = (id) => (id.startsWith('spark') ? id.slice(5) : id.startsWith('m5u') ? 'm' + id.slice(3) : id.slice(0, 4));
  const fleetCoord = (f) => (f && f.coord ? String(f.coord).toLowerCase() : ({ fleet2: '0.0', fleet1: '0.1', fleet4: '0.2', fleet3: '0.3' }[f && f.id] || null));

  const nodeCoordLabel = (fl, node) => {
    const c = fleetCoord(fl);
    const idx = node.rank !== null && node.rank !== undefined ? node.rank : 'h';
    return c ? `${c}.${idx}` : `${fl.id}.${idx}`;
  };

  const parseCoord = (c) => {
    if (!c || !/^[01]\.[0-9a-f]$/i.test(c)) return null;
    const [a, h] = c.toLowerCase().split('.');
    const hi = parseInt(h, 16);
    return { aisle: Number(a), hexIdx: hi, table: Math.floor(hi / 4) + 1, isOdd: hi % 2 === 1, halfIdx: (hi % 4) >= 2 ? 1 : 0 };
  };

  /* Strictly use physical under_coord from live telemetry — ZERO guessed placements */
  const switchPhysicalLoc = (sw) => parseCoord(sw.under_coord);

  const realSwitches = (data) => (data.switches || []).map((s) => ({ ...s, ports: s.ports || [] }));

  const podHeaderTitle = (aisle, tbl, byCoord) => {
    const base = (tbl - 1) * 4;
    const coords = [base + 1, base + 3, base, base + 2].map((h) => `${aisle}.${HEX[h]}`);
    const deployed = coords.map((c) => byCoord.get(c)).filter(Boolean);
    return deployed.length ? deployed.map((f) => f.name).join(' · ') : `${aisle}.${HEX[base]} – ${aisle}.${HEX[base + 3]}`;
  };

  const nodeColorClass = (node, metric, isHelper = false) => {
    if (!node || node.status === 'planned' || node.status === 'empty') return 'empty';
    if (isHelper && metric === 'health' && node.status === 'healthy') return 'helper';
    if (metric === 'temp') {
      const t = node.temp_c || 0;
      return t >= 60 ? 't-hot' : t >= 45 ? 't-warm' : t < 36 ? 't-cool' : 't-norm';
    }
    if (metric === 'disk') {
      if (node.disk_used_pct === null || node.disk_used_pct === undefined) return node.status === 'down' ? 'down' : '';
      const freePct = 100 - node.disk_used_pct;
      return freePct < 15 ? 't-hot' : freePct < 30 ? 't-warm' : 't-norm';
    }
    if (metric === 'ssd') {
      const ext = node.ext_ssd;
      const crit = (node.ssd_media_errors || 0) > 0 || (node.ssd_crit_warn || 0) > 0
        || (node.ssd_spare_pct != null && node.ssd_spare_pct <= 20) || (node.ssd_wear_pct != null && node.ssd_wear_pct >= 80)
        || (ext && ((ext.media_errors || 0) > 0 || (ext.crit_warn || 0) > 0 || (ext.spare_pct != null && ext.spare_pct <= 20) || (ext.wear_pct != null && ext.wear_pct >= 80)));
      if (crit) return 't-hot';
      const warn = (node.ssd_err_log || 0) > 0 || (node.ssd_wear_pct != null && node.ssd_wear_pct >= 20) || (node.ssd_temp_c != null && node.ssd_temp_c >= 65)
        || (ext && ((ext.err_log || 0) > 0 || (ext.wear_pct != null && ext.wear_pct >= 20) || (ext.temp_c != null && ext.temp_c >= 65) || (ext.usb_speed_mbps != null && ext.usb_speed_mbps < 10000)));
      if (warn) return 't-warm';
      if (node.ssd_wear_pct == null && !ext) return node.status === 'down' ? 'down' : '';
      return 't-norm';
    }
    if (metric === 'cpu') {
      if (node.cpu_pct === null || node.cpu_pct === undefined) return node.status === 'down' ? 'down' : '';
      return node.cpu_pct >= 90 ? 't-hot' : node.cpu_pct >= 70 ? 't-warm' : node.cpu_pct < 20 ? 't-cool' : 't-norm';
    }
    if (metric === 'fabric') {
      if (node.link_100g === 'down') return 'down';
      if (node.link_100g === 'degraded') return 'degraded';
      if (node.link_100g === '10g' || node.link_100g === 'na') return 't-cool';
      return '';
    }
    return node.status === 'down' ? 'down' : node.status === 'degraded' ? 'degraded' : '';
  };

  /* Build the exact 33-bay physical map (11 Pi-Triads) for one side of a Dual-Table Pod */
  const buildSideBays = (leftFleet, rightFleet) => {
    const bays = new Array(34).fill(null); // 1..33
    if (leftFleet) {
      (leftFleet.nodes || []).forEach((n, idx) => {
        const bay = n.slot && n.slot >= 1 && n.slot <= 16 ? n.slot : (idx + 1);
        bays[bay] = { node: n, fleet: leftFleet, bay, isHelper: false };
      });
    }
    if (rightFleet) {
      (rightFleet.nodes || []).forEach((n, idx) => {
        const bay = n.slot && n.slot >= 17 && n.slot <= 32 ? n.slot : (16 + (n.slot || idx + 1));
        bays[bay] = { node: n, fleet: rightFleet, bay, isHelper: false };
      });
    }
    const helperOwner = (rightFleet && rightFleet.helper_nodes && rightFleet.helper_nodes.length) ? rightFleet
      : (leftFleet && leftFleet.helper_nodes && leftFleet.helper_nodes.length) ? leftFleet : null;
    if (helperOwner && helperOwner.helper_nodes[0]) {
      bays[33] = { node: helperOwner.helper_nodes[0], fleet: helperOwner, bay: 33, isHelper: true };
    }
    return bays;
  };

  /* Exact Pi-Triad layout:
       0   (Top)
     1   2 (Bottom-Left = 1, Bottom-Right = 2)
     On Triad #11 without the 33rd Spark: Top is left EMPTY; #31 -> Bottom-Left, #32 -> Bottom-Right! */
  const renderPiTriadRow = (bays, mode, focusFleetId = null) => {
    const row = el('div', undefined, `dc-triad-row ${mode}`);
    const has33rd = Boolean(bays[33]);
    const triadsToShow = [];

    for (let t = 1; t <= 11; t++) {
      let slots;
      if (t === 11 && !has33rd) {
        // Without 33rd Spark, TOP bay is left physically empty; #31 & #32 sit in Left (1) and Right (2) legs
        slots = [
          { pos: 'top', bay: 33, item: null },
          { pos: 'bl',  bay: 31, item: bays[31] },
          { pos: 'br',  bay: 32, item: bays[32] },
        ];
      } else {
        const p0 = (t - 1) * 3 + 1; // 0 = Top
        const p1 = (t - 1) * 3 + 2; // 1 = Bottom-Left
        const p2 = (t - 1) * 3 + 3; // 2 = Bottom-Right
        slots = [
          { pos: 'top', bay: p0, item: bays[p0] },
          { pos: 'bl',  bay: p1, item: bays[p1] },
          { pos: 'br',  bay: p2, item: bays[p2] },
        ];
      }
      if (mode === 'l3' && focusFleetId) {
        if (!slots.some((s) => s.item && s.item.fleet && s.item.fleet.id === focusFleetId)) continue;
      }
      triadsToShow.push({ t, slots });
    }

    triadsToShow.forEach(({ t, slots }) => {
      const tri = el('div', undefined, 'dc-triad');
      if (mode === 'l3') {
        const h = el('div', undefined, 'dc-triad-head');
        h.append(el('span', `Triad #${t}`), el('span', `#${(t - 1) * 3 + 1}–#${t * 3}`));
        tri.append(h);
      }
      slots.forEach(({ pos, bay, item }) => {
        const isOther = Boolean(mode === 'l3' && focusFleetId && item && item.fleet.id !== focusFleetId);
        const cls = ['dc-triad-slot', pos];
        if (!item) {
          cls.push('empty');
        } else {
          const c = nodeColorClass(item.node, state.metric, item.isHelper);
          if (c) cls.push(c);
          if (isOther) cls.push('other-fleet');
          if (state.nodeId && item.node.id === state.nodeId) cls.push('focused');
        }
        const btn = el('button', undefined, cls.join(' '));
        btn.type = 'button';
        if (item) {
          const n = item.node;
          const fn = nodeCoordLabel(item.fleet, n);
          btn.title = `${n.id} (${fn} · ${item.fleet.name}) · ${n.status} · ${n.temp_c ?? '—'}°C · Disk ${fmtDisk(n.disk_free_gb)} — click for single-node charts`;
          btn.setAttribute('aria-label', btn.title);
          btn.addEventListener('click', (e) => {
            e.stopPropagation();
            openNode(item.fleet.id, n.id);
          });
          if (mode === 'l2') {
            btn.append(el('span', shortNode(n.id)), el('span', n.temp_c !== null && n.temp_c !== undefined ? `${n.temp_c}°` : '', 'dc-triad-sub'));
          } else if (mode === 'l3') {
            // NO redundant "Top / Bot-Left / Bot-Right" text — show useful fleet.n + node vitals!
            btn.append(
              el('span', n.id, 'dc-t3-id'),
              el('span', fn, 'dc-t3-meta'),
              el('span', `${n.temp_c ?? '—'}°C · ${n.power_w ? n.power_w + 'W' : '—'}`, 'dc-t3-meta'),
              el('span', `Disk ${fmtDisk(n.disk_free_gb)}`, 'dc-t3-meta')
            );
          }
        } else {
          btn.tabIndex = -1;
          btn.title = `Triad #${t} Bay #${bay} (Empty)`;
        }
        tri.append(btn);
      });
      row.append(tri);
    });
    return row;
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
      totalBw: hasBw ? (bw >= 1000 ? `${(bw / 1000).toFixed(2)} Gbps` : `${bw.toFixed(1)} Mbps`) : '—',
    };
  };

  /* Clean zero-dependency SVG time-series chart builder (supports 1 or 2 series + axes + stats) */
  const buildTimeSeriesChart = (title, unit, seriesList, timestamps, yMinFixed = 0, yMaxHint = null) => {
    const card = el('div', undefined, 'dc-chart-card');
    const head = el('div', undefined, 'dc-chart-head');
    head.append(el('span', title, 'dc-chart-title'));

    const allVals = seriesList.flatMap((s) => (s.values || []).filter((v) => v !== null && v !== undefined && !Number.isNaN(v)));
    const curTxt = seriesList.map((s) => {
      const vals = (s.values || []).filter((v) => v !== null && v !== undefined);
      const last = vals.length ? vals[vals.length - 1] : null;
      return last !== null ? `${s.prefix || ''}${last.toFixed(s.dec ?? 1)}${s.unit !== undefined ? s.unit : unit}` : '—';
    }).join('  /  ');
    head.append(el('span', curTxt, 'dc-chart-cur'));
    card.append(head);

    const W = 440, H = 130, padL = 38, padR = 12, padT = 12, padB = 22;
    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('class', 'dc-chart-svg');

    let yMin = yMinFixed !== null ? yMinFixed : (allVals.length ? Math.min(...allVals) : 0);
    let yMax = allVals.length ? Math.max(...allVals) : (yMaxHint || 100);
    if (yMaxHint !== null && yMax < yMaxHint) yMax = yMaxHint;
    if (yMax <= yMin) yMax = yMin + 10;
    const ySpan = yMax - yMin;

    // Horizontal gridlines & Y-axis labels
    [0, 0.5, 1].forEach((f) => {
      const y = padT + (1 - f) * (H - padT - padB);
      const line = document.createElementNS(SVG_NS, 'line');
      line.setAttribute('x1', String(padL)); line.setAttribute('x2', String(W - padR));
      line.setAttribute('y1', y.toFixed(1)); line.setAttribute('y2', y.toFixed(1));
      line.setAttribute('stroke', '#1d2533'); line.setAttribute('stroke-width', '1');
      svg.append(line);
      const lbl = document.createElementNS(SVG_NS, 'text');
      lbl.setAttribute('x', String(padL - 5)); lbl.setAttribute('y', (y + 3).toFixed(1));
      lbl.setAttribute('text-anchor', 'end'); lbl.setAttribute('fill', '#64748b');
      lbl.setAttribute('font-size', '9'); lbl.setAttribute('font-family', 'JetBrains Mono, monospace');
      lbl.textContent = (yMin + f * ySpan).toFixed(yMax >= 100 ? 0 : 1);
      svg.append(lbl);
    });

    const nPts = Math.max(1, ...seriesList.map((s) => (s.values || []).length));
    const xFor = (i) => (nPts <= 1 ? (padL + W - padR) / 2 : padL + (i / (nPts - 1)) * (W - padL - padR));
    const yFor = (v) => padT + (1 - (Math.max(yMin, Math.min(yMax, v)) - yMin) / ySpan) * (H - padT - padB);

    seriesList.forEach((s) => {
      const vals = s.values || [];
      if (!vals.length) return;
      if (vals.length === 1) {
        const cx = xFor(0), cy = yFor(vals[0]);
        const guide = document.createElementNS(SVG_NS, 'line');
        guide.setAttribute('x1', String(padL)); guide.setAttribute('x2', String(W - padR));
        guide.setAttribute('y1', cy.toFixed(1)); guide.setAttribute('y2', cy.toFixed(1));
        guide.setAttribute('stroke', s.color); guide.setAttribute('stroke-width', '1.5');
        guide.setAttribute('stroke-dasharray', '4 3'); guide.setAttribute('opacity', '0.7');
        const dot = document.createElementNS(SVG_NS, 'circle');
        dot.setAttribute('cx', cx.toFixed(1)); dot.setAttribute('cy', cy.toFixed(1));
        dot.setAttribute('r', '4'); dot.setAttribute('fill', s.color);
        svg.append(guide, dot);
      } else {
        const pts = vals.map((v, i) => `${xFor(i).toFixed(1)},${yFor(v).toFixed(1)}`).join(' ');
        if (s.fill) {
          const area = document.createElementNS(SVG_NS, 'polygon');
          area.setAttribute('points', `${xFor(0).toFixed(1)},${(H - padB).toFixed(1)} ${pts} ${xFor(vals.length - 1).toFixed(1)},${(H - padB).toFixed(1)}`);
          area.setAttribute('fill', s.color); area.setAttribute('opacity', '0.12');
          svg.append(area);
        }
        const poly = document.createElementNS(SVG_NS, 'polyline');
        poly.setAttribute('points', pts); poly.setAttribute('fill', 'none');
        poly.setAttribute('stroke', s.color); poly.setAttribute('stroke-width', '2');
        poly.setAttribute('stroke-linejoin', 'round');
        svg.append(poly);
        const last = document.createElementNS(SVG_NS, 'circle');
        last.setAttribute('cx', xFor(vals.length - 1).toFixed(1)); last.setAttribute('cy', yFor(vals[vals.length - 1]).toFixed(1));
        last.setAttribute('r', '3.5'); last.setAttribute('fill', s.color);
        svg.append(last);
      }
    });

    // Time labels along bottom
    const tsList = timestamps || [];
    const fmtShort = (iso) => (iso ? new Date(Date.parse(iso) + 9 * 3600000).toISOString().slice(11, 16) : '');
    if (tsList.length) {
      const t0 = document.createElementNS(SVG_NS, 'text');
      t0.setAttribute('x', String(padL)); t0.setAttribute('y', String(H - 6));
      t0.setAttribute('fill', '#64748b'); t0.setAttribute('font-size', '9'); t0.setAttribute('font-family', 'JetBrains Mono, monospace');
      t0.textContent = fmtShort(tsList[0]);
      svg.append(t0);
      if (tsList.length > 1) {
        const t1 = document.createElementNS(SVG_NS, 'text');
        t1.setAttribute('x', String(W - padR)); t1.setAttribute('y', String(H - 6));
        t1.setAttribute('text-anchor', 'end'); t1.setAttribute('fill', '#64748b'); t1.setAttribute('font-size', '9'); t1.setAttribute('font-family', 'JetBrains Mono, monospace');
        t1.textContent = fmtShort(tsList[tsList.length - 1]) + ' KST';
        svg.append(t1);
      }
    }
    card.append(svg);

    const stats = el('div', undefined, 'dc-chart-stats');
    const mn = allVals.length ? Math.min(...allVals).toFixed(1) : '—';
    const mx = allVals.length ? Math.max(...allVals).toFixed(1) : '—';
    stats.append(el('span', `min ${mn}${unit}`), el('span', `max ${mx}${unit}`), el('span', `${nPts} sample${nPts === 1 ? '' : 's'} (60s cadence)`));
    card.append(stats);
    return card;
  };

  const buildScalePreview = (base) => {
    const clone = JSON.parse(JSON.stringify(base));
    const models = [
      ['kimi-k3.1-pro', 'TP16', '1M'], ['glm-5.3', 'TP16', '1M'], ['qwen3.8-max', 'TP16', '262K'],
      ['deepseek-v4.1-flash', '4×TP4', '262K'], ['qwen4-35b-a3b', '16×TP1', '128K'], ['glm-5.3-flash', '16×TP1', '128K'],
    ];
    const existingCoords = new Set(clone.fleets.map(fleetCoord).filter(Boolean));
    for (let aisle = 0; aisle <= 1; aisle++) {
      for (let h = 0; h < 16; h++) {
        const coord = `${aisle}.${HEX[h]}`;
        if (existingCoords.has(coord)) continue;
        const tbl = Math.floor(h / 4) + 1;
        const [mName, topo, ctx] = models[(aisle * 16 + h) % models.length];
        const nodes = Array.from({ length: 16 }, (_, s0) => {
          const s = s0 + 1;
          const isWarn = aisle === 1 && h === 5 && s === 11;
          return {
            id: `spark${aisle}${HEX[h]}${HEX[s0]}`, slot: (h % 4 >= 2 ? 16 + s : s), rank: s0,
            status: isWarn ? 'degraded' : 'healthy', role: `${mName} r${s0}`,
            temp_c: isWarn ? 54 : 34 + ((h * 5 + s * 3) % 12), gpu_util_pct: 42 + ((h * 7 + s * 3) % 48),
            power_w: 80 + ((h + s) % 12), clock_mhz: isWarn ? 1950 : 2200, throttled: isWarn,
            link_100g: 'up', cpu_pct: 12 + ((h * 7 + s * 5) % 45),
            disk_free_gb: 1450 + ((h * 110 + s * 45) % 1800), disk_total_gb: 3650, disk_used_pct: 32 + ((h * 3 + s) % 38),
            bw_rx_mbps: 180 + ((h * 90 + s * 35) % 900), bw_tx_mbps: 160 + ((h * 85 + s * 30) % 850),
            ceph_osd: null, note: isWarn ? 'Simulated thermal watch' : '',
          };
        });
        clone.fleets.push({
          id: `f-${aisle}-${HEX[h]}`, name: `Fleet ${coord}`, pool: 'sparks-prod',
          aisle, table: tbl, coord, aisle_slot: coord, aisle_side: h % 2 === 1 ? 'odd' : 'even',
          switch_leaf: `9232-${aisle}.${HEX[h % 2 === 1 ? h : h + 1]}`, mcp_endpoint: `f${aisle}${HEX[h]}`, hw_class: 'dgx-spark',
          status: (aisle === 1 && h === 5) ? 'degraded' : 'healthy',
          gpus_active: 16, gpus_total: 16, roce_healthy: 16, roce_total: 16,
          temp_min_c: 34, temp_max_c: (aisle === 1 && h === 5) ? 54 : 45, power_kw: 1.35,
          ceph_osds_up: 0, ceph_osds_total: 0, helper_nodes: [],
          workloads: [{ model: mName, topology: topo, context: ctx, replicas: 1, status: (aisle === 1 && h === 5) ? 'degraded' : 'healthy' }],
          nodes,
        });
      }
    }
    const m5Nodes = Array.from({ length: 26 }, (_, i) => ({
      id: `m5u${i}`, slot: i + 1, rank: i, status: 'healthy',
      role: i < 16 ? 'Metal 512GB unified inference' : 'Metal compile & draft pool',
      temp_c: 38 + (i % 9), gpu_util_pct: 35 + (i % 40), power_w: 145 + (i % 18), clock_mhz: 1620, throttled: false,
      link_100g: '10g', cpu_pct: 22 + (i % 35), disk_free_gb: 2200 + (i * 40) % 1400,
      disk_total_gb: 4000, disk_used_pct: 35, bw_rx_mbps: 420, bw_tx_mbps: 380, ceph_osd: null, note: 'M5 Ultra 512 GB',
    }));
    clone.fleets.push({
      id: 'm5ue-pool', name: 'M5 Ultra Pool', pool: 'm5ue', hw_class: 'm5-ultra', status: 'healthy',
      gpus_active: 26, gpus_total: 26, roce_healthy: 0, roce_total: 0, temp_min_c: 38, temp_max_c: 46,
      power_kw: 4.0, ceph_osds_up: 0, ceph_osds_total: 0,
      workloads: [{ model: 'Metal Unified Pool', topology: '26× M5 Ultra', context: '512 GB/node', replicas: 26, status: 'healthy' }],
      nodes: m5Nodes,
    });
    clone.summary = {
      ...clone.summary, dmetric: 94.8, dmetric_potential: 98.5, gpus_active: 496, gpus_total: 512,
      sparks_prod: 512, m5ue_active: 26, m5ue_target: 26, roce_100g_healthy: 511, roce_100g_total: 512,
      temp_avg_c: 39.2, temp_max_c: 54.0, throttled_gpus: 1, power_kw: 48.2, resident_models_count: 14,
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

  /* Context-aware navigation */
  const openFloor = () => { state.level = 'floor'; state.fleetId = null; state.nodeId = null; state.switchId = null; state.focusPortIdx = null; state.selectedCableId = null; renderStage(activeData()); };
  const openSwitchMap = () => { state.level = 'switches'; state.fleetId = null; state.nodeId = null; state.switchId = null; state.focusPortIdx = null; renderStage(activeData()); $('floorplan').scrollIntoView({ behavior: 'smooth', block: 'start' }); };
  const openTable = (aisle, table) => { state.level = 'table'; state.aisle = aisle; state.table = table; state.fleetId = null; state.nodeId = null; state.switchId = null; state.focusPortIdx = null; renderStage(activeData()); $('floorplan').scrollIntoView({ behavior: 'smooth', block: 'start' }); };
  const openFleet = (fleetId) => {
    const data = activeData();
    const fl = (data.fleets || []).find((f) => f.id === fleetId);
    if (!fl) return;
    const pc = parseCoord(fleetCoord(fl));
    if (pc) { state.aisle = pc.aisle; state.table = pc.table; }
    state.level = 'fleet'; state.fleetId = fleetId; state.nodeId = null; state.switchId = null; state.focusPortIdx = null;
    renderStage(data);
    $('floorplan').scrollIntoView({ behavior: 'smooth', block: 'start' });
  };
  const openNode = (fleetId, nodeId) => {
    const data = activeData();
    const fl = (data.fleets || []).find((f) => f.id === fleetId);
    if (!fl) return;
    const pc = parseCoord(fleetCoord(fl));
    if (pc) { state.aisle = pc.aisle; state.table = pc.table; }
    state.level = 'node'; state.fleetId = fleetId; state.nodeId = nodeId; state.switchId = null; state.focusPortIdx = null;
    renderStage(data);
    $('floorplan').scrollIntoView({ behavior: 'smooth', block: 'start' });
  };
  const openSwitch = (swId, portIdx = null) => {
    state.level = 'switch'; state.switchId = swId; state.focusPortIdx = portIdx; state.portFilter = 'all';
    renderStage(activeData());
    $('floorplan').scrollIntoView({ behavior: 'smooth', block: 'start' });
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
        const fill = el('i', '', barCls || ''); fill.style.width = `${Math.max(2, Math.min(100, pct))}%`;
        bar.append(fill); card.append(bar);
      }
      return card;
    };

    const gpuPct = s.gpus_total ? (100 * s.gpus_active) / s.gpus_total : 0;
    const fabricPct = s.roce_100g_total ? (100 * s.roce_100g_healthy) / s.roce_100g_total : 100;
    const cephPct = ceph ? ceph.used_pct : (s.ceph_osds_total ? (100 * s.ceph_osds_up) / s.ceph_osds_total : 100);
    const totalSsdErr = (s.ssd_errors_total || 0) + (s.ext_ssd_errors_total || 0);
    const usbDegraded = s.ceph_osds_total && s.ceph_usb20g_ok != null && s.ceph_usb20g_ok < s.ceph_osds_total;
    const cephBarCls = totalSsdErr > 0 || (ceph && ceph.used_pct >= 85) ? 'crit' : (usbDegraded || (ceph && ceph.used_pct >= 75) ? 'warn' : 'info');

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
      const fill = el('i', '', d.score / d.max < 0.75 ? 'warn' : ''); fill.style.width = `${Math.min(100, (100 * d.score) / d.max)}%`;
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
      b.type = 'button'; b.addEventListener('click', () => { state.actionFilter = key; renderActions(activeData()); });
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
      card.addEventListener('click', () => {
        if (a.fleet_id && a.node_id) openNode(a.fleet_id, a.node_id);
        else if (a.fleet_id) openFleet(a.fleet_id);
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
      if (fl) card.addEventListener('click', () => openFleet(fl.id));
      wrap.append(card);
    });
  };

  const makeCephBox = (ceph) => {
    const box = el('div', undefined, 'dc-ceph-box');
    const top = el('div', undefined, 'dc-ceph-top');
    top.append(el('span', T.cephTitle), el('span', ceph.health || 'CEPH', `dc-badge ${ceph.health === 'HEALTH_OK' ? 'healthy' : 'degraded'}`));
    const bar = el('div', undefined, 'dc-ceph-bar');
    const fill = el('i', '', ceph.used_pct >= 85 ? 'crit' : ceph.used_pct >= 75 ? 'warn' : '');
    fill.style.width = `${Math.min(100, ceph.used_pct)}%`;
    bar.append(fill);
    box.append(top, bar, el('div', T.cephAvail(ceph), 'dc-l2-sub'));
    return box;
  };

  /* Physically accurate Nexus connector faceplate (wide rectangular QSFP28 cages vs square RJ45 jacks + broken X) */
  const buildSwitchFaceplate = (sw, mini = false) => {
    const is9232 = (sw.model || '').includes('9232');
    const is93108 = (sw.model || '').includes('93108');
    const card = el('div', undefined, 'dc-faceplate-card' + (mini ? ' clickable' : ''));
    if (mini) card.addEventListener('click', () => openSwitch(sw.id, null));

    const head = el('div', undefined, 'dc-fp-head');
    const left = el('div', undefined, 'dc-fp-title');
    left.append(
      el('span', sw.id),
      el('span', sw.model, 'dc-chip'),
      el('span', sw.physical_pos || (sw.under_coord ? `Under ${sw.under_coord}` : 'Spine'), 'dc-coord')
    );
    const right = el('div', undefined, 'dc-tabs');
    const swTempTxt = (sw.temp_intake_c !== null && sw.temp_intake_c !== undefined && sw.temp_max_c !== null && sw.temp_max_c !== undefined)
      ? `${sw.temp_intake_c}°/${sw.temp_max_c}°C`
      : (sw.temp_c !== null && sw.temp_c !== undefined ? `${sw.temp_c}°C` : null);
    right.append(
      el('span', `${sw.ports_up}/${sw.ports_total} UP`, `dc-badge ${sw.status || 'unconnected'}`),
      el('span', `BW ${fmtBw(sw.bw_rx_mbps, sw.bw_tx_mbps)}`, 'dc-chip'),
      swTempTxt ? el('span', swTempTxt, 'dc-chip') : el('span', sw.psu_status || '', 'dc-chip')
    );
    if (sw.power_w !== null && sw.power_w !== undefined) right.append(el('span', `${Math.round(sw.power_w)}W`, 'dc-chip'));
    head.append(left, right);
    card.append(head);

    const chassis = el('div', undefined, 'dc-fp-chassis');
    const ports = sw.ports || [];

    const makePortBtn = (p, isQsfp, isUplink = false) => {
      const cls = ['dc-port', isQsfp ? 'qsfp' : 'rj45'];
      if (mini) cls.push('mini');
      if (isUplink) cls.push('uplink');
      if (p.status === 'broken' || p.status === 'fault') cls.push('broken');
      else if (p.status === 'down') cls.push('down');
      else if (p.status !== 'up') cls.push('unused');
      if (!mini && state.focusPortIdx === p.idx) cls.push('selected');
      const b = el('button', mini ? '' : String(p.idx), cls.join(' '));
      b.type = 'button';
      b.title = `${sw.id} ${p.port} (${isQsfp ? 'QSFP28' : 'RJ45'}) · ${p.status.toUpperCase()}${p.speed ? ' ' + p.speed : ''}${p.peer ? ' → ' + p.peer : ''} · BW ${fmtBw(p.bw_rx_mbps, p.bw_tx_mbps)}${p.note ? ' · ' + p.note : ''}`;
      b.setAttribute('aria-label', b.title);
      b.addEventListener('click', (e) => { e.stopPropagation(); openSwitch(sw.id, p.idx); });
      return b;
    };

    if (is93108) {
      const mainPorts = ports.filter((p) => p.idx <= 48);
      const uplinks = ports.filter((p) => p.idx > 48);
      const topMain = mainPorts.filter((p) => p.idx % 2 === 1);
      const botMain = mainPorts.filter((p) => p.idx % 2 === 0);
      const topUp = uplinks.filter((p) => p.idx % 2 === 1);
      const botUp = uplinks.filter((p) => p.idx % 2 === 0);

      if (!mini) chassis.append(el('div', '48× 10GBASE-T RJ45 (Eth1/1–48)   |   6× 100G QSFP28 Uplinks (Eth1/49–54)', 'dc-fp-row-label'));
      const bank = el('div', undefined, 'dc-fp-bank');
      const mainGrid = el('div', undefined, 'dc-fp-ports ' + (mini ? 'mini-24' : 'cols-24'));
      [...topMain, ...botMain].forEach((p) => mainGrid.append(makePortBtn(p, false, false)));
      const upGrid = el('div', undefined, 'dc-fp-ports ' + (mini ? 'mini-3' : 'cols-3'));
      [...topUp, ...botUp].forEach((p) => upGrid.append(makePortBtn(p, true, true)));
      bank.append(mainGrid, upGrid);
      chassis.append(bank);
    } else {
      const topRow = ports.filter((p) => p.idx % 2 === 1);
      const botRow = ports.filter((p) => p.idx % 2 === 0);
      const colCls = is9232 ? (mini ? 'mini-16' : 'cols-16') : (mini ? 'mini-18' : 'cols-18');
      if (!mini && is9232) chassis.append(el('div', `TOP ROW — Odd QSFP28 cages (Eth1/1..31) → Odd Fleet (${(sw.serves_coords && sw.serves_coords[0]) || ''})`, 'dc-fp-row-label'));
      const gTop = el('div', undefined, `dc-fp-ports ${colCls}`);
      topRow.forEach((p) => gTop.append(makePortBtn(p, true, !is9232)));
      chassis.append(gTop);
      const gBot = el('div', undefined, `dc-fp-ports ${colCls}`);
      botRow.forEach((p) => gBot.append(makePortBtn(p, true, !is9232)));
      chassis.append(gBot);
      if (!mini && is9232) chassis.append(el('div', `BOTTOM ROW — Even QSFP28 cages (Eth1/2..32) → Even Fleet (${(sw.serves_coords && sw.serves_coords[1]) || ''})`, 'dc-fp-row-label'));
    }
    card.append(chassis);
    if (mini && sw.note) card.append(el('div', sw.note, 'dc-l2-sub'));
    return card;
  };

  const renderCrumbsAndLegend = (data, switches) => {
    const byCoord = new Map();
    (data.fleets || []).forEach((f) => { const c = fleetCoord(f); if (c) byCoord.set(c, f); });

    const modeTabs = $('dc-mode-tabs');
    if (modeTabs) {
      modeTabs.replaceChildren();
      const bF = el('button', T.floorplan, 'dc-tab' + (state.level !== 'switches' && state.level !== 'switch' ? ' active' : ''));
      bF.type = 'button'; bF.addEventListener('click', openFloor);
      const bS = el('button', T.swFloorplan, 'dc-tab' + (state.level === 'switches' || state.level === 'switch' ? ' active' : ''));
      bS.type = 'button'; bS.addEventListener('click', openSwitchMap);
      modeTabs.append(bF, bS);
    }

    const leg = $('dc-legend');
    leg.replaceChildren();
    if (state.level === 'switches') {
      [['#38bdf8', '100G Inter-Switch'], ['#f59e0b', '1G Out-of-Band mgmt0'], ['#22c55e', '1G WAN / Control LAN'], ['#64748b', 'Planned Cable']].forEach(([col, txt]) => {
        const s = el('span'); const sw = el('i', '', 'dc-sw'); sw.style.background = col;
        s.append(sw, document.createTextNode(txt)); leg.append(s);
      });
    } else {
      (T.legend[state.metric] || T.legend.health).forEach(([col, txt]) => {
        const s = el('span'); const sw = el('i', '', 'dc-sw'); sw.style.background = col;
        s.append(sw, document.createTextNode(txt)); leg.append(s);
      });
    }

    const crumbs = $('dc-crumbs');
    crumbs.replaceChildren();
    const b1 = el('button', T.floorplan, 'dc-crumb' + (state.level === 'floor' ? ' current' : ''));
    b1.type = 'button'; b1.addEventListener('click', openFloor);
    crumbs.append(b1);

    if (state.level === 'switches') {
      crumbs.append(el('span', '›', 'dc-crumb-sep'));
      const bm = el('button', T.swFloorplan, 'dc-crumb current');
      bm.type = 'button'; crumbs.append(bm);
      return;
    }

    if (state.level === 'switch') {
      const sw = switches.find((s) => s.id === state.switchId);
      crumbs.append(el('span', '›', 'dc-crumb-sep'));
      const bMap = el('button', T.swFloorplan, 'dc-crumb');
      bMap.type = 'button'; bMap.addEventListener('click', openSwitchMap);
      crumbs.append(bMap);
      crumbs.append(el('span', '›', 'dc-crumb-sep'));
      const bs = el('button', `${T.swDetail}: ${sw ? sw.id : state.switchId}`, 'dc-crumb current');
      bs.type = 'button'; crumbs.append(bs);
      return;
    }

    if (state.level === 'table' || state.level === 'fleet' || state.level === 'node') {
      const fl = state.fleetId ? (data.fleets || []).find((f) => f.id === state.fleetId) : null;
      const hasCoord = fl ? Boolean(fleetCoord(fl)) : true;
      if (hasCoord) {
        crumbs.append(el('span', '›', 'dc-crumb-sep'));
        const b2 = el('button', `${T.aisle(state.aisle)} · ${podHeaderTitle(state.aisle, state.table, byCoord)}`, 'dc-crumb' + (state.level === 'table' ? ' current' : ''));
        b2.type = 'button'; b2.addEventListener('click', () => openTable(state.aisle, state.table));
        crumbs.append(b2);
      }
      if ((state.level === 'fleet' || state.level === 'node') && fl) {
        const c = fleetCoord(fl);
        crumbs.append(el('span', '›', 'dc-crumb-sep'));
        const b3 = el('button', c ? `${fl.name} (${c})` : fl.name, 'dc-crumb' + (state.level === 'fleet' ? ' current' : ''));
        b3.type = 'button'; b3.addEventListener('click', () => openFleet(fl.id));
        crumbs.append(b3);
      }
      if (state.level === 'node' && state.nodeId) {
        crumbs.append(el('span', '›', 'dc-crumb-sep'));
        const b4 = el('button', state.nodeId, 'dc-crumb current');
        b4.type = 'button'; crumbs.append(b4);
      }
    }
  };

  /* LEVEL 1: PHYSICAL FLOORPLAN (Primary View — Aisle 0 TOP, Aisle 1 BOTTOM; Real Switches Strictly at Physical Coords) */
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
        const cOdd1 = `${aisle}.${HEX[base + 1]}`, cOdd2 = `${aisle}.${HEX[base + 3]}`;
        const cEv1  = `${aisle}.${HEX[base]}`,     cEv2  = `${aisle}.${HEX[base + 2]}`;
        const fOdd1 = byCoord.get(cOdd1) || null, fOdd2 = byCoord.get(cOdd2) || null;
        const fEv1  = byCoord.get(cEv1)  || null, fEv2  = byCoord.get(cEv2)  || null;
        const pop = [fOdd1, fOdd2, fEv1, fEv2].filter(Boolean);
        const podSwitches = switches.filter((sw) => { const loc = switchPhysicalLoc(sw); return loc && loc.aisle === aisle && loc.table === tbl; });
        const hasIssue = pop.some((f) => f.status === 'degraded' || f.status === 'down');
        const gActive = pop.reduce((a, f) => a + f.gpus_active, 0);
        const gTotal = pop.reduce((a, f) => a + f.gpus_total, 0);

        const pod = el('article', undefined, 'dc-pod-card' + (hasIssue ? ' has-issue' : '') + (!pop.length && !podSwitches.length ? ' empty-pod' : ''));

        const ph = el('button', undefined, 'dc-pod-head');
        ph.type = 'button';
        ph.addEventListener('click', () => openTable(aisle, tbl));
        ph.append(
          el('span', podHeaderTitle(aisle, tbl, byCoord), 'dc-pod-title'),
          el('span', `${pop.length ? gActive + '/' + gTotal + ' · ' : ''}${T.zoomPod}`, 'dc-pod-cue')
        );
        pod.append(ph);

        const makeFleetPill = (fl, coord) => {
          const btn = el('button', undefined, 'dc-fleet-pill' + (!fl ? ' empty' : fl.status === 'degraded' || fl.status === 'down' ? ' degraded' : ''));
          btn.type = 'button';
          if (fl) {
            btn.addEventListener('click', () => openFleet(fl.id));
            const left = el('span', fl.name);
            const sub = el('span', fl.workloads && fl.workloads[0] ? fl.workloads[0].model : '', 'dc-fleet-pill-sub');
            btn.append(left, sub, el('span', coord, 'dc-coord'));
          } else {
            btn.disabled = true;
            btn.append(el('span', T.emptySlot), el('span', coord, 'dc-coord'));
          }
          return btn;
        };

        // TOP (Odd Side): Fleet labels + 11 Pi-Triads
        const oddLabels = el('div', undefined, 'dc-side-labels');
        oddLabels.append(makeFleetPill(fOdd1, cOdd1), makeFleetPill(fOdd2, cOdd2));
        pod.append(oddLabels, renderPiTriadRow(buildSideBays(fOdd1, fOdd2), 'l1'));

        // MIDDLE: ONLY real switches physically located at this table's coordinates!
        if (podSwitches.length) {
          const leftSw = podSwitches.filter((sw) => switchPhysicalLoc(sw).halfIdx === 0);
          const rightSw = podSwitches.filter((sw) => switchPhysicalLoc(sw).halfIdx === 1);
          const bay = el('div', undefined, 'dc-sw-bay');
          [leftSw, rightSw].forEach((grp) => {
            const slot = el('div', undefined, 'dc-sw-slot');
            grp.forEach((sw) => {
              const p = el('button', undefined, `dc-sw-pill ${sw.status || 'unconnected'}`);
              p.type = 'button';
              const pt = sw.status !== 'unconnected' ? ` ${sw.ports_up}/${sw.ports_total}` : '';
              p.append(el('i', '', 'dc-sw-dot'), el('span', `${sw.id} @${sw.under_coord}${pt}`));
              p.title = `${sw.id} (${sw.model}) · ${sw.physical_pos || sw.under_coord} · BW ${fmtBw(sw.bw_rx_mbps, sw.bw_tx_mbps)} — click for connector faceplate`;
              p.addEventListener('click', (e) => { e.stopPropagation(); openSwitch(sw.id, null); });
              slot.append(p);
            });
            bay.append(slot);
          });
          pod.append(bay);
        }

        // BOTTOM (Even Side): 11 Pi-Triads + Fleet labels
        const evenLabels = el('div', undefined, 'dc-side-labels');
        evenLabels.append(makeFleetPill(fEv1, cEv1), makeFleetPill(fEv2, cEv2));
        pod.append(renderPiTriadRow(buildSideBays(fEv1, fEv2), 'l1'), evenLabels);

        row.append(pod);
      }
      block.append(row);
      floor.append(block);
    });

    const coreSwitches = switches.filter((sw) => !switchPhysicalLoc(sw));
    if (coreSwitches.length) {
      const sb = el('div', undefined, 'dc-spine-bar');
      sb.append(el('span', T.swSpine, 'dc-spine-title'));
      const sl = el('div', undefined, 'dc-spine-list');
      coreSwitches.forEach((sw) => {
        const p = el('button', undefined, `dc-sw-pill ${sw.status || 'unconnected'}`);
        p.type = 'button';
        p.append(el('i', '', 'dc-sw-dot'), el('span', `${sw.id} (${sw.model} · ${sw.ports_up}/${sw.ports_total} UP · BW ${fmtBw(sw.bw_rx_mbps, sw.bw_tx_mbps)})`));
        p.addEventListener('click', () => openSwitch(sw.id, null));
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
    const allHelpers = (data.fleets || []).flatMap((f) => (f.helper_nodes || []).map((n) => ({ fleet: f, node: n })));

    const makeSideCard = (title, badgeTxt, badgeCls, nodes, sub, onFleetClick, onNodeClick) => {
      const c = el('article', undefined, 'dc-side-pool');
      const h = el('div', undefined, 'dc-side-pool-head');
      h.append(el('h3', title), el('span', badgeTxt, `dc-badge ${badgeCls}`));
      c.append(h);
      if (nodes && nodes.length) {
        const leds = el('div', undefined, 'dc-leds');
        leds.style.gridTemplateColumns = `repeat(${Math.min(16, nodes.length)}, minmax(0, 1fr))`;
        nodes.forEach((n) => {
          const l = el('button', '', 'dc-led');
          l.type = 'button'; l.title = `${n.id} · ${n.status} — click for charts`;
          if (onNodeClick) l.addEventListener('click', (e) => { e.stopPropagation(); onNodeClick(n); });
          leds.append(l);
        });
        c.append(leds);
      }
      c.append(el('div', sub, 'dc-l2-sub'));
      if (onFleetClick) c.addEventListener('click', onFleetClick);
      return c;
    };

    side.append(
      makeSideCard(T.sidePools.m5ue, m5Fleet ? `${m5Fleet.gpus_active}/${m5Fleet.gpus_total}` : `0/${(m5Pool && m5Pool.target) || 26}`, m5Fleet ? 'm5' : 'planned', m5Fleet ? m5Fleet.nodes : [], m5Fleet ? 'Metal 512 GB unified pool' : 'Target 26× M5 Ultra · Preview in 512+26 mode', m5Fleet ? () => openFleet(m5Fleet.id) : null, m5Fleet ? (n) => openNode(m5Fleet.id, n.id) : null),
      makeSideCard(T.sidePools.workstations, `${(wsPool && wsPool.active) || allHelpers.length}/${(wsPool && wsPool.target) || 12}`, 'healthy', allHelpers.map((x) => x.node), 'Control plane, dev workstations & cold-RAID helpers', () => openTable(0, 1), (n) => { const found = allHelpers.find((x) => x.node.id === n.id); if (found) openNode(found.fleet.id, n.id); }),
      makeSideCard(T.sidePools['sparks-dev'], devFleet ? `${devFleet.gpus_active}/${devFleet.gpus_total}` : '16/16', 'healthy', devFleet ? devFleet.nodes : [], 'Reserved for sparkpipe dev qualification · Click dot = charts', devFleet ? () => openFleet(devFleet.id) : null, devFleet ? (n) => openNode(devFleet.id, n.id) : null)
    );
    floor.append(side);
    return floor;
  };

  /* LEVEL 2: POD ZOOM (Odd 11-Triads Top + ONLY Switches Physically Located Under This Pod + Even 11-Triads Bottom) */
  const renderTableView = (data, switches) => {
    const byCoord = new Map();
    (data.fleets || []).forEach((f) => { const c = fleetCoord(f); if (c) byCoord.set(c, f); });

    const base = (state.table - 1) * 4;
    const cOdd1 = `${state.aisle}.${HEX[base + 1]}`, cOdd2 = `${state.aisle}.${HEX[base + 3]}`;
    const cEv1  = `${state.aisle}.${HEX[base]}`,     cEv2  = `${state.aisle}.${HEX[base + 2]}`;
    const fOdd1 = byCoord.get(cOdd1) || null, fOdd2 = byCoord.get(cOdd2) || null;
    const fEv1  = byCoord.get(cEv1)  || null, fEv2  = byCoord.get(cEv2)  || null;

    const makeFleetSummary = (fl, coord) => {
      if (!fl) {
        const emp = el('div', undefined, 'dc-l2-summary empty');
        emp.append(el('div', `${coord} · ${T.emptySlot}`, 'dc-l2-sub'));
        return emp;
      }
      const card = el('article', undefined, `dc-l2-summary ${fl.status}`);
      card.addEventListener('click', () => openFleet(fl.id));
      const h = el('div', undefined, 'dc-l2-summary-head');
      const h3 = el('h3');
      h3.append(el('span', fl.name), el('span', coord, 'dc-coord'));
      if (fl.mcp_endpoint) h3.append(el('span', fl.mcp_endpoint, 'dc-chip'));
      if (fl.ceph) h3.append(el('span', 'CEPH', 'dc-chip ceph'));
      h.append(h3, el('span', `${T.status[fl.status] || fl.status} ${fl.gpus_active}/${fl.gpus_total}`, `dc-badge ${fl.status}`));
      card.append(h);

      const ww = el('div', undefined, 'dc-tabs');
      (fl.workloads || []).forEach((w) => ww.append(el('span', `${w.model} · ${w.topology}`, 'dc-chip' + (w.status === 'degraded' ? ' degraded' : ''))));
      card.append(ww);

      const st = fleetStats(fl);
      const sg = el('div', undefined, 'dc-l2-stats');
      [
        [T.stats.temp, fl.temp_min_c !== null ? `${fl.temp_min_c}–${fl.temp_max_c}°C` : '—'],
        [T.stats.power, `${fl.power_kw.toFixed(2)} kW`],
        [T.stats.fabric, fl.roce_total ? `${fl.roce_healthy}/${fl.roce_total} 100G` : '10G'],
        [T.stats.avgCpu, st.avgCpu],
        [T.stats.minDisk, st.minDisk],
        [T.stats.totalBw, st.totalBw],
      ].forEach(([k, v]) => { const b = el('div', undefined, 'dc-stat'); b.append(el('span', k, 'k'), el('span', v, 'v')); sg.append(b); });
      card.append(sg);
      if (fl.ceph) card.append(makeCephBox(fl.ceph));
      return card;
    };

    const wrap = el('div', undefined, 'dc-l2-wrap');

    const oddBand = el('section', undefined, 'dc-l2-band');
    oddBand.append(el('div', T.oddSide, 'dc-spine-title'));
    const oddSum = el('div', undefined, 'dc-l2-fleets-pair');
    oddSum.append(makeFleetSummary(fOdd1, cOdd1), makeFleetSummary(fOdd2, cOdd2));
    oddBand.append(oddSum, renderPiTriadRow(buildSideBays(fOdd1, fOdd2), 'l2'));
    wrap.append(oddBand);

    // STRICTLY switches physically located under this table (no pulling in switches from other tables!)
    const hereSwitches = switches.filter((sw) => {
      const loc = switchPhysicalLoc(sw);
      return loc && loc.aisle === state.aisle && loc.table === state.table;
    });
    if (hereSwitches.length) {
      const swBand = el('section', undefined, 'dc-l2-band');
      swBand.append(el('div', T.swBayTitle, 'dc-spine-title'));
      const mg = el('div', undefined, 'dc-sw-mini-grid');
      hereSwitches.forEach((sw) => mg.append(buildSwitchFaceplate(sw, true)));
      swBand.append(mg);
      wrap.append(swBand);
    }

    const evenBand = el('section', undefined, 'dc-l2-band');
    evenBand.append(el('div', T.evenSide, 'dc-spine-title'));
    const evenSum = el('div', undefined, 'dc-l2-fleets-pair');
    evenSum.append(makeFleetSummary(fEv1, cEv1), makeFleetSummary(fEv2, cEv2));
    evenBand.append(renderPiTriadRow(buildSideBays(fEv1, fEv2), 'l2'), evenSum);
    wrap.append(evenBand);

    return wrap;
  };

  /* LEVEL 3A: DEDICATED SINGLE-NODE VIEW WITH LIVE TIME-SERIES CHARTS (NO LIST DUMP OF OTHER NODES!) */
  const renderSingleNodeView = (data, switches) => {
    const fl = (data.fleets || []).find((f) => f.id === state.fleetId);
    if (!fl) return el('div', T.emptySlot, 'dc-empty');
    const allNodes = [...(fl.nodes || []), ...(fl.helper_nodes || [])];
    const idx = allNodes.findIndex((n) => n.id === state.nodeId);
    const node = idx >= 0 ? allNodes[idx] : null;
    if (!node) return el('div', T.emptySlot, 'dc-empty');

    const view = el('div', undefined, 'dc-node-view');
    const coord = fleetCoord(fl);
    const fn = nodeCoordLabel(fl, node);

    // Find every live switch port connected to this exact node!
    const connectedPorts = [];
    switches.forEach((sw) => {
      (sw.ports || []).forEach((p) => {
        if (p.peer === node.id) connectedPorts.push({ sw, port: p });
      });
    });

    // Header
    const hdr = el('div', undefined, 'dc-l3-header');
    const top = el('div', undefined, 'dc-l3-top');
    const left = el('div');
    const h2 = el('h2');
    h2.append(
      el('span', node.id),
      el('span', fn, 'dc-coord'),
      el('span', T.status[node.status] || node.status, `dc-badge ${node.status}`)
    );
    left.append(h2, el('div', `${fl.name}${coord ? ' (' + coord + ')' : ''} · ${node.role || '—'}`, 'dc-l2-sub'));

    const navRight = el('div', undefined, 'dc-tabs');
    if (idx > 0) {
      const prev = el('button', `← ${allNodes[idx - 1].id}`, 'dc-btn');
      prev.type = 'button'; prev.addEventListener('click', () => openNode(fl.id, allNodes[idx - 1].id));
      navRight.append(prev);
    }
    if (idx < allNodes.length - 1) {
      const next = el('button', `${allNodes[idx + 1].id} →`, 'dc-btn');
      next.type = 'button'; next.addEventListener('click', () => openNode(fl.id, allNodes[idx + 1].id));
      navRight.append(next);
    }
    const allBtn = el('button', T.openFleetBtn(fl.name), 'dc-btn');
    allBtn.type = 'button'; allBtn.addEventListener('click', () => openFleet(fl.id));
    navRight.append(allBtn);
    top.append(left, navRight);
    hdr.append(top);

    // Switch connections strip (1 click jumps straight to that exact connector on the switch!)
    if (connectedPorts.length) {
      const swLinks = el('div', undefined, 'dc-tabs');
      connectedPorts.forEach(({ sw, port }) => {
        const b = el('button', undefined, `dc-sw-pill ${port.status === 'down' || port.status === 'broken' ? 'degraded' : 'connected'}`);
        b.type = 'button';
        b.append(el('i', '', 'dc-sw-dot'), el('span', `${sw.id} ${port.port} (${port.speed || port.status.toUpperCase()}) →`));
        b.addEventListener('click', () => openSwitch(sw.id, port.idx));
        swLinks.append(b);
      });
      hdr.append(swLinks);
    }

    // Core Single-Node Vitals
    const kpis = el('div', undefined, 'dc-l3-kpis');
    [
      [T.stats.temp, node.temp_c !== null && node.temp_c !== undefined ? `${node.temp_c}°C` : '—'],
      [T.stats.gpu, node.gpu_util_pct !== null && node.gpu_util_pct !== undefined ? `${node.gpu_util_pct.toFixed(0)}%` : '—'],
      [T.stats.power, node.power_w ? `${node.power_w} W` : '—'],
      [T.stats.clock, node.clock_mhz ? `${node.clock_mhz} / 2200 MHz${node.throttled ? ' !' : ''}` : '—'],
      [T.stats.cpu, node.cpu_pct !== null && node.cpu_pct !== undefined ? `${node.cpu_pct.toFixed(1)}%` : '—'],
      [T.stats.bw, fmtBw(node.bw_rx_mbps, node.bw_tx_mbps)],
      [T.stats.fabric, node.link_100g === 'up' ? '100G Dual UP' : (node.link_100g || '—').toUpperCase()],
      [T.stats.ceph, node.ceph_osd || '—'],
    ].forEach(([k, v]) => { const b = el('div', undefined, 'dc-stat'); b.append(el('span', k, 'k'), el('span', v, 'v')); kpis.append(b); });
    hdr.append(kpis);
    if (node.note) hdr.append(el('div', node.note, 'dc-note-box' + (node.status === 'down' || node.status === 'degraded' ? ' urgent' : '')));
    (data.actions || []).filter((a) => a.node_id === node.id).forEach((a) => {
      hdr.append(el('div', `[${T.sev[a.severity] || a.severity}] ${a.title} — ${a.next_step}`, 'dc-note-box' + (a.severity === 'urgent' ? ' urgent' : '')));
    });
    view.append(hdr);

    // 4 Live Time-Series Charts (from /dc-history-live.json + live appends)
    const nh = (state.history.nodes && state.history.nodes[node.id]) || {
      temp: node.temp_c !== null ? [node.temp_c] : [],
      gpu: [node.gpu_util_pct ?? 0],
      cpu: [node.cpu_pct ?? 0],
      power: [node.power_w ?? 0],
      rx: [node.bw_rx_mbps ?? 0],
      tx: [node.bw_tx_mbps ?? 0],
    };
    const ts = state.history.timestamps && state.history.timestamps.length ? state.history.timestamps : [data.generated_at];

    const charts = el('div', undefined, 'dc-charts-grid');
    charts.append(
      buildTimeSeriesChart(T.charts.temp, '°C', [{ values: nh.temp, color: '#f59e0b', fill: true }], ts, 20, 75),
      buildTimeSeriesChart(T.charts.gpuPower, '', [
        { values: nh.gpu, color: '#22c55e', fill: true, prefix: 'GPU ', unit: '%', dec: 0 },
        { values: nh.power, color: '#a78bfa', fill: false, prefix: 'Pwr ', unit: 'W', dec: 1 },
      ], ts, 0, 120),
      buildTimeSeriesChart(T.charts.cpu, '%', [{ values: nh.cpu, color: '#38bdf8', fill: true }], ts, 0, 100),
      buildTimeSeriesChart(T.charts.bw, ' Mbps', [
        { values: nh.rx, color: '#22c55e', fill: true, prefix: 'RX ', unit: 'M', dec: 1 },
        { values: nh.tx, color: '#38bdf8', fill: false, prefix: 'TX ', unit: 'M', dec: 1 },
      ], ts, 0, 10)
    );
    view.append(charts);

    // Storage Card (Local NVMe + SMART Health + External Ceph USB-NVMe if present)
    if (node.disk_free_gb !== null && node.disk_free_gb !== undefined) {
      const dc = el('div', undefined, 'dc-disk-card');
      const dh = el('div', undefined, 'dc-ceph-top');
      const usedPct = node.disk_used_pct ?? 0;
      dh.append(el('span', `Local Filesystem · ${fmtDisk(node.disk_free_gb)} free / ${fmtDisk(node.disk_total_gb)} total`), el('span', `${usedPct.toFixed(1)}% used`, `dc-badge ${usedPct >= 85 ? 'down' : usedPct >= 70 ? 'degraded' : 'healthy'}`));
      const bar = el('div', undefined, 'dc-ceph-bar');
      const fill = el('i', '', usedPct >= 85 ? 'crit' : usedPct >= 70 ? 'warn' : '');
      fill.style.width = `${Math.min(100, usedPct)}%`;
      bar.append(fill);
      dc.append(dh, bar);
      if (node.ceph_osd && fl.ceph) dc.append(makeCephBox(fl.ceph));
      view.append(dc);
    }

    const buildSsdCard = (title, model, d, extraBadge = null) => {
      const hasCrit = (d.media_errors || 0) > 0 || (d.crit_warn || 0) > 0 || (d.spare_pct != null && d.spare_pct <= 20) || (d.wear_pct != null && d.wear_pct >= 80);
      const hasWarn = (d.err_log || 0) > 0 || (d.wear_pct != null && d.wear_pct >= 20) || (d.temp_c != null && d.temp_c >= 65) || (d.usb_speed_mbps != null && d.usb_speed_mbps < 10000);
      const sev = hasCrit ? 'crit' : hasWarn ? 'warn' : '';
      const card = el('div', undefined, 'dc-ssd-card' + (sev ? ` ${sev}` : ''));
      const head = el('div', undefined, 'dc-ssd-head');
      const leftT = el('div', undefined, 'dc-ssd-title');
      leftT.append(el('span', title));
      if (model) leftT.append(el('span', model, 'dc-chip'));
      const badges = el('div', undefined, 'dc-tabs');
      if (extraBadge) badges.append(extraBadge);
      const errCnt = (d.media_errors || 0) + (d.crit_warn || 0);
      badges.append(el('span', errCnt === 0 ? '0 MEDIA ERR · OK' : `${errCnt} ERR / WARN`, `dc-badge ${hasCrit ? 'down' : hasWarn ? 'degraded' : 'healthy'}`));
      head.append(leftT, badges);

      const wear = d.wear_pct ?? 0;
      const wbar = el('div', undefined, 'dc-ceph-bar');
      const wfill = el('i', '', wear >= 80 ? 'crit' : wear >= 20 ? 'warn' : '');
      wfill.style.width = `${Math.max(2, Math.min(100, wear))}%`;
      wbar.append(wfill);

      const grid = el('div', undefined, 'dc-ssd-metrics');
      const items = [
        ['Wear Used', d.wear_pct != null ? `${d.wear_pct}%` : '—', wear >= 80 ? 'crit' : wear >= 20 ? 'warn' : 'ok'],
        ['TBW (Written)', d.tbw != null ? `${d.tbw.toFixed(2)} TB` : '—', ''],
        ['TBR (Read)', d.tbr != null ? `${d.tbr.toFixed(2)} TB` : '—', ''],
        ['SSD Temp', d.temp_c != null ? `${d.temp_c}°C` : '—', d.temp_c >= 70 ? 'crit' : d.temp_c >= 60 ? 'warn' : ''],
        ['Media Errors', d.media_errors != null ? String(d.media_errors) : '—', (d.media_errors || 0) > 0 ? 'crit' : 'ok'],
        ['Error Log', d.err_log != null ? String(d.err_log) : '—', (d.err_log || 0) > 0 ? 'warn' : 'ok'],
        ['Crit Warning', d.crit_warn != null ? `0x${d.crit_warn.toString(16)}` : '—', (d.crit_warn || 0) > 0 ? 'crit' : 'ok'],
        ['Avail Spare', d.spare_pct != null ? `${d.spare_pct}%` : '—', d.spare_pct != null && d.spare_pct <= 20 ? 'crit' : 'ok'],
        ['Unsafe Shdn', d.unsafe_shutdowns != null ? String(d.unsafe_shutdowns) : '—', ''],
        ['Power-On', d.power_on_hrs != null ? `${d.power_on_hrs} h` : '—', ''],
      ];
      items.forEach(([k, v, cls]) => {
        const kv = el('div', undefined, 'dc-ssd-kv');
        kv.append(el('span', k, 'k'), el('span', v, 'v' + (cls ? ` ${cls}` : '')));
        grid.append(kv);
      });
      card.append(head, wbar, grid);
      return card;
    };

    if (node.ssd_wear_pct != null || node.ssd_tbw != null || node.ext_ssd) {
      const ssdSec = el('section', undefined, 'dc-sensors-card');
      const ssdHead = el('div', undefined, 'dc-sensors-head');
      ssdHead.append(el('div', T.ssdPanelTitle, 'dc-spine-title'), el('div', T.ssdPanelSub, 'dc-l2-sub'));
      const ssdGrid = el('div', undefined, 'dc-ssd-grid');
      if (node.ssd_wear_pct != null || node.ssd_tbw != null) {
        ssdGrid.append(buildSsdCard('Internal NVMe (nvme0n1)', node.ssd_model, {
          wear_pct: node.ssd_wear_pct, tbw: node.ssd_tbw, tbr: node.ssd_tbr, temp_c: node.ssd_temp_c,
          spare_pct: node.ssd_spare_pct, media_errors: node.ssd_media_errors, err_log: node.ssd_err_log,
          crit_warn: node.ssd_crit_warn, unsafe_shutdowns: node.ssd_unsafe_shutdowns, power_on_hrs: node.ssd_power_on_hrs,
        }));
      }
      if (node.ext_ssd) {
        const usbSpd = node.ext_ssd.usb_speed_mbps;
        const usbBadge = usbSpd != null
          ? el('span', usbSpd >= 10000 ? `USB ${(usbSpd / 1000).toFixed(0)}G` : `USB ${usbSpd}M (SLOW)`, `dc-badge ${usbSpd >= 10000 ? 'healthy' : 'degraded'}`)
          : null;
        ssdGrid.append(buildSsdCard(`Ceph ${node.ceph_osd || 'OSD'} (USB-NVMe)`, node.ext_ssd.model, node.ext_ssd, usbBadge));
      }
      ssdSec.append(ssdHead, ssdGrid);
      view.append(ssdSec);
    }

    return view;
  };

  /* LEVEL 3B: FLEET VIEW (When user explicitly clicks a Fleet — Zoomed π-Triads + Fleet Table) */
  const statusOrder = { down: 0, degraded: 1, healthy: 2, planned: 3 };

  const renderFleetView = (data, switches) => {
    const fl = (data.fleets || []).find((f) => f.id === state.fleetId);
    if (!fl) return el('div', T.emptySlot, 'dc-empty');

    const byCoord = new Map();
    (data.fleets || []).forEach((f) => { const c = fleetCoord(f); if (c) byCoord.set(c, f); });
    const coord = fleetCoord(fl);
    const pc = parseCoord(coord);

    const view = el('div', undefined, 'dc-l3-view');
    const allNodes = [...(fl.nodes || []), ...(fl.helper_nodes || [])];

    const hdr = el('div', undefined, 'dc-l3-header');
    const top = el('div', undefined, 'dc-l3-top');
    const left = el('div');
    const h2 = el('h2');
    h2.append(el('span', fl.name));
    if (coord) h2.append(el('span', coord, 'dc-coord'));
    h2.append(el('span', `${T.status[fl.status] || fl.status} ${fl.gpus_active}/${fl.gpus_total}`, `dc-badge ${fl.status}`));

    // Strictly switches physically placed under this exact fleet coordinate
    const underSw = coord ? switches.filter((sw) => (sw.under_coord || '').toLowerCase() === coord) : [];
    underSw.forEach((sw) => {
      const sp = el('button', undefined, `dc-sw-pill ${sw.status || 'unconnected'}`);
      sp.type = 'button';
      sp.append(el('i', '', 'dc-sw-dot'), el('span', `${sw.id} (${sw.ports_up}/${sw.ports_total})`));
      sp.addEventListener('click', () => openSwitch(sw.id, null));
      h2.append(sp);
    });
    left.append(h2, el('div', `${fl.aisle_slot || ''} · ${fl.switch_leaf || fl.hw_class}${fl.mcp_endpoint ? ' · MCP: ' + fl.mcp_endpoint : ''}`, 'dc-l2-sub'));

    const sibWrap = el('div', undefined, 'dc-tabs');
    if (pc) {
      const base = (pc.table - 1) * 4;
      [base + 1, base + 3, base, base + 2].forEach((h) => {
        const sc = `${pc.aisle}.${HEX[h]}`;
        const sf = byCoord.get(sc);
        if (!sf) return;
        const b = el('button', `${sf.name} (${sc})`, 'dc-tab' + (sf.id === fl.id ? ' active' : ''));
        b.type = 'button'; b.addEventListener('click', () => openFleet(sf.id));
        sibWrap.append(b);
      });
    }
    top.append(left, sibWrap);
    hdr.append(top);

    const st = fleetStats(fl);
    const flTbw = allNodes.reduce((a, n) => a + (n.ssd_tbw || 0), 0);
    const flWearMax = allNodes.reduce((m, n) => (n.ssd_wear_pct != null && n.ssd_wear_pct > m ? n.ssd_wear_pct : m), -1);
    const flSsdErr = allNodes.reduce((a, n) => a + (n.ssd_media_errors || 0) + (n.ssd_crit_warn || 0) + ((n.ext_ssd && ((n.ext_ssd.media_errors || 0) + (n.ext_ssd.crit_warn || 0))) || 0), 0);
    const ssdStatTxt = flWearMax >= 0 ? `max ${flWearMax}% · ${flTbw.toFixed(1)} TBW · ${flSsdErr} err` : '—';
    const kpis = el('div', undefined, 'dc-l3-kpis');
    [
      [T.stats.temp, fl.temp_min_c !== null ? `${fl.temp_min_c}–${fl.temp_max_c}°C` : '—'],
      [T.stats.power, `${fl.power_kw.toFixed(2)} kW`],
      [T.stats.fabric, fl.roce_total ? `${fl.roce_healthy}/${fl.roce_total} 100G` : '10G'],
      [T.stats.avgCpu, st.avgCpu],
      [T.stats.minDisk, st.minDisk],
      [T.stats.ssd, ssdStatTxt],
      [T.stats.totalBw, st.totalBw],
    ].forEach(([k, v]) => { const box = el('div', undefined, 'dc-stat'); box.append(el('span', k, 'k'), el('span', v, 'v')); kpis.append(box); });
    hdr.append(kpis);
    if (fl.ceph) hdr.append(makeCephBox(fl.ceph));
    (data.actions || []).filter((a) => a.fleet_id === fl.id).forEach((a) => {
      hdr.append(el('div', `[${T.sev[a.severity] || a.severity}] ${a.title} — ${a.next_step}`, 'dc-note-box' + (a.severity === 'urgent' ? ' urgent' : '')));
    });
    view.append(hdr);

    // Zoomed physical Pi-Triads for this fleet (clicking any Spark opens Single-Node Charts!)
    if (pc) {
      const base = (pc.table - 1) * 4;
      const leftC  = `${pc.aisle}.${HEX[pc.isOdd ? base + 1 : base]}`;
      const rightC = `${pc.aisle}.${HEX[pc.isOdd ? base + 3 : base + 2]}`;
      const bays = buildSideBays(byCoord.get(leftC) || null, byCoord.get(rightC) || null);
      const triPanel = el('section', undefined, 'dc-l2-band');
      triPanel.append(el('div', `${fl.name} (${coord}) · Physical π-Triads (click any Spark for single-node charts)`, 'dc-spine-title'));
      triPanel.append(renderPiTriadRow(bays, 'l3', fl.id));
      view.append(triPanel);
    }

    // Switches physically under this exact fleet
    if (underSw.length) {
      const swBand = el('section', undefined, 'dc-l2-band');
      swBand.append(el('div', `Switches physically under ${fl.name} (${coord})`, 'dc-spine-title'));
      const mg = el('div', undefined, 'dc-sw-mini-grid');
      underSw.forEach((sw) => mg.append(buildSwitchFaceplate(sw, true)));
      swBand.append(mg);
      view.append(swBand);
    }

    const hasCeph = allNodes.some((n) => n.ceph_osd);
    const hasSsd = allNodes.some((n) => n.ssd_tbw != null || n.ssd_wear_pct != null);
    const colKeys = ['slot', 'id', 'status', 'role', 'temp_c', 'gpu_util_pct', 'power_w', 'clock_mhz', 'cpu_pct', 'disk_free_gb'];
    if (hasSsd) colKeys.push('ssd_tbw', 'ssd_media_errors');
    colKeys.push('bw_total', 'link_100g');
    if (hasCeph) colKeys.push('ceph_osd');
    colKeys.push('note');
    const numCols = new Set(['temp_c', 'gpu_util_pct', 'power_w', 'clock_mhz', 'cpu_pct', 'disk_free_gb', 'ssd_tbw', 'ssd_media_errors', 'bw_total']);

    allNodes.sort((a, b) => {
      const k = state.sortBy;
      let va = k === 'bw_total' ? ((a.bw_rx_mbps || 0) + (a.bw_tx_mbps || 0)) : a[k];
      let vb = k === 'bw_total' ? ((b.bw_rx_mbps || 0) + (b.bw_tx_mbps || 0)) : b[k];
      if (k === 'status') { va = statusOrder[va] ?? 9; vb = statusOrder[vb] ?? 9; }
      if (va === null || va === undefined) va = -1;
      if (vb === null || vb === undefined) vb = -1;
      return (typeof va === 'number' && typeof vb === 'number' ? va - vb : String(va).localeCompare(String(vb))) * state.sortDir;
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
        else { state.sortBy = k; state.sortDir = (k === 'temp_c' || k === 'gpu_util_pct' || k === 'power_w' || k === 'cpu_pct' || k === 'bw_total' || k === 'ssd_tbw' || k === 'ssd_media_errors') ? -1 : 1; }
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
      const tr = el('tr', undefined, cls.join(' '));
      tr.addEventListener('click', () => openNode(fl.id, n.id));

      tr.append(el('td', nodeCoordLabel(fl, n), 'dim'));
      tr.append(el('td', n.id));
      const stTd = el('td'); stTd.append(el('span', T.status[n.status] || n.status, `dc-badge ${n.status}`)); tr.append(stTd);
      tr.append(el('td', n.role || '—'));
      tr.append(el('td', n.temp_c !== null && n.temp_c !== undefined ? `${n.temp_c}°C` : '—', n.temp_c >= 60 ? 'num hot' : n.temp_c >= 45 ? 'num warm' : 'num'));
      tr.append(el('td', n.gpu_util_pct !== null && n.gpu_util_pct !== undefined ? `${n.gpu_util_pct.toFixed(0)}%` : '—', 'num'));
      tr.append(el('td', n.power_w ? `${n.power_w} W` : '—', 'num'));
      tr.append(el('td', n.clock_mhz ? `${n.clock_mhz} MHz${n.throttled ? ' !' : ''}` : '—', n.throttled ? 'num warm' : 'num'));
      tr.append(el('td', n.cpu_pct !== null && n.cpu_pct !== undefined ? `${n.cpu_pct.toFixed(1)}%` : '—', n.cpu_pct >= 90 ? 'num hot' : n.cpu_pct >= 70 ? 'num warm' : 'num'));

      const diskTd = el('td', undefined, 'num');
      if (n.disk_free_gb !== null && n.disk_free_gb !== undefined) {
        diskTd.append(document.createTextNode(fmtDisk(n.disk_free_gb)));
        if (n.disk_used_pct !== null && n.disk_used_pct !== undefined) {
          const mb = el('span', undefined, 'dc-mini-bar');
          const fi = el('i', '', n.disk_used_pct >= 85 ? 'crit' : n.disk_used_pct >= 70 ? 'warn' : '');
          fi.style.width = `${Math.min(100, n.disk_used_pct)}%`;
          mb.append(fi); diskTd.append(mb);
        }
      } else { diskTd.textContent = '—'; diskTd.className = 'num dim'; }
      tr.append(diskTd);

      if (hasSsd) {
        const wearTxt = n.ssd_wear_pct != null || n.ssd_tbw != null
          ? `${n.ssd_wear_pct ?? '—'}% · ${n.ssd_tbw != null ? n.ssd_tbw.toFixed(1) + 'T' : '—'}`
          : '—';
        tr.append(el('td', wearTxt, n.ssd_wear_pct >= 80 ? 'num hot' : n.ssd_wear_pct >= 20 ? 'num warm' : 'num'));
        const errs = (n.ssd_media_errors || 0) + (n.ssd_crit_warn || 0) + (n.ssd_err_log || 0);
        const errCls = (n.ssd_media_errors || 0) > 0 || (n.ssd_crit_warn || 0) > 0 ? 'num crit' : (n.ssd_err_log || 0) > 0 ? 'num warm' : 'num ok';
        tr.append(el('td', n.ssd_media_errors != null ? String(errs) : '—', n.ssd_media_errors != null ? errCls : 'num dim'));
      }
      tr.append(el('td', fmtBw(n.bw_rx_mbps, n.bw_tx_mbps), 'num'));
      const linkTxt = n.link_100g === 'up' ? '100G UP' : (n.link_100g || '—').toUpperCase();
      tr.append(el('td', linkTxt, n.link_100g === 'up' ? 'ok' : n.link_100g === 'down' ? 'crit' : 'dim'));
      if (hasCeph) {
        if (n.ceph_osd && n.ext_ssd) {
          const ex = n.ext_ssd;
          const spd = ex.usb_speed_mbps != null ? (ex.usb_speed_mbps >= 10000 ? `${(ex.usb_speed_mbps / 1000).toFixed(0)}G` : `${ex.usb_speed_mbps}M`) : '?';
          const exErr = (ex.media_errors || 0) + (ex.crit_warn || 0);
          const cls = exErr > 0 ? 'crit' : (ex.usb_speed_mbps != null && ex.usb_speed_mbps < 10000 ? 'warm' : 'ok');
          tr.append(el('td', `${n.ceph_osd} · ${spd} · ${ex.wear_pct ?? 0}% · ${ex.tbw != null ? ex.tbw.toFixed(1) + 'T' : '—'}${exErr ? ' · ERR ' + exErr : ''}`, cls));
        } else {
          tr.append(el('td', n.ceph_osd || '—', n.ceph_osd ? '' : 'dim'));
        }
      }
      tr.append(el('td', n.note || '', 'note'));
      tbody.append(tr);
    });
    tbl.append(tbody);
    scroll.append(tbl);
    view.append(scroll);
    return view;
  };

  /* LEVEL 3C: DEDICATED SWITCH HARDWARE, BANDWIDTH CHARTS & CONNECTOR FACEPLATE VIEW */
  const renderSwitchView = (data, switches) => {
    const sw = switches.find((s) => s.id === state.switchId);
    if (!sw) return el('div', T.emptySlot, 'dc-empty');

    const findNodeFleet = (peerName) => {
      if (!peerName) return null;
      for (const f of data.fleets || []) {
        const allN = [...(f.nodes || []), ...(f.helper_nodes || [])];
        if (allN.some((n) => n.id === peerName)) return f.id;
      }
      return null;
    };

    const view = el('div', undefined, 'dc-sw-view');

    const hdr = el('div', undefined, 'dc-l3-header');
    const top = el('div', undefined, 'dc-l3-top');
    const left = el('div');
    const h2 = el('h2');
    h2.append(el('span', sw.id), el('span', sw.model, 'dc-chip'), el('span', T.status[sw.status] || sw.status, `dc-badge ${sw.status || 'unconnected'}`));
    left.append(h2, el('div', `${sw.physical_pos || (sw.under_coord ? 'Under ' + sw.under_coord : 'Core Spine')} · ${sw.mgmt_role || sw.role}`, 'dc-l2-sub'));

    const swTabs = el('div', undefined, 'dc-tabs');
    switches.forEach((other) => {
      const b = el('button', other.id, 'dc-tab' + (other.id === sw.id ? ' active' : ''));
      b.type = 'button'; b.addEventListener('click', () => openSwitch(other.id, null));
      swTabs.append(b);
    });
    top.append(left, swTabs);
    hdr.append(top);

    const kpis = el('div', undefined, 'dc-l3-kpis');
    const tempKpiVal = (sw.temp_intake_c !== null && sw.temp_intake_c !== undefined && sw.temp_max_c !== null && sw.temp_max_c !== undefined)
      ? `${sw.temp_intake_c}°C in / ${sw.temp_max_c}°C max`
      : (sw.temp_c !== null && sw.temp_c !== undefined ? `${sw.temp_c}°C` : '—');
    const bf = sw.bootflash_ssd;
    const bfKpiVal = bf
      ? `${bf.wear_pct ?? '—'}% wear · ${bf.power_on_hrs != null ? (bf.power_on_hrs / 8760).toFixed(1) + ' yr' : '—'} · ${(bf.media_errors || 0) + (bf.reallocated_sectors || 0)} err`
      : '—';
    [
      ['Physical Location', sw.physical_pos || (sw.under_coord ? `Under ${sw.under_coord}` : 'Core Spine')],
      ['Role', sw.role || '—'],
      ['Ports UP', `${sw.ports_up} / ${sw.ports_total}`],
      ['Bandwidth (RX/TX)', fmtBw(sw.bw_rx_mbps, sw.bw_tx_mbps)],
      ['NX-OS', sw.nxos || '—'],
      ['Intake / Max Temp', tempKpiVal],
      ['Power Draw', sw.power_w !== null && sw.power_w !== undefined ? `${Math.round(sw.power_w)} W` : '—'],
      ['PSUs', sw.psu_status || '—'],
      ['Fans', sw.fan_status || '—'],
      ['Bootflash SSD', bfKpiVal],
      ['Uplink', sw.uplink || '—'],
    ].forEach(([k, v]) => { const b = el('div', undefined, 'dc-stat'); b.append(el('span', k, 'k'), el('span', v, 'v')); kpis.append(b); });
    hdr.append(kpis);
    if (sw.note) hdr.append(el('div', sw.note, 'dc-note-box'));
    view.append(hdr);

    // Switch Bandwidth & Temp Live History Charts
    const sh = (state.history.switches && state.history.switches[sw.id]) || { rx: [sw.bw_rx_mbps ?? 0], tx: [sw.bw_tx_mbps ?? 0], temp: sw.temp_c !== null && sw.temp_c !== undefined ? [sw.temp_c] : [] };
    const ts = state.history.timestamps && state.history.timestamps.length ? state.history.timestamps : [data.generated_at];
    const swTempMaxY = Math.max(70, ...(sh.temp || []).map((v) => (v || 0) + 10));
    const swCharts = el('div', undefined, 'dc-charts-grid');
    swCharts.append(
      buildTimeSeriesChart(T.charts.swBw, ' Mbps', [
        { values: sh.rx, color: '#22c55e', fill: true, prefix: 'RX ', unit: 'M', dec: 1 },
        { values: sh.tx, color: '#38bdf8', fill: false, prefix: 'TX ', unit: 'M', dec: 1 },
      ], ts, 0, 10),
      buildTimeSeriesChart(T.charts.swTemp, '°C', [{ values: sh.temp, color: '#f59e0b', fill: true }], ts, 15, swTempMaxY)
    );
    view.append(swCharts);

    // Live NX-OS Per-Sensor Thermal Breakdown (Intake / Exhaust / CPU / ASIC + Minor/Major thresholds)
    if (Array.isArray(sw.temp_sensors) && sw.temp_sensors.length) {
      const scard = el('section', undefined, 'dc-sensors-card');
      const shead = el('div', undefined, 'dc-sensors-head');
      shead.append(el('div', T.sensorsTitle, 'dc-spine-title'), el('div', T.sensorsSub, 'dc-l2-sub'));
      const sgrid = el('div', undefined, 'dc-sensors-grid');
      sw.temp_sensors.forEach((s) => {
        const up = (s.name || '').toUpperCase();
        const roleTag = (up === 'FRONT' || up === 'BACK') ? (s.minor_c <= 50 ? 'Intake' : 'Exhaust') : (up === 'CPU' ? 'Control Plane' : 'Switch ASIC');
        const margin = (s.minor_c != null && s.cur_c != null) ? (s.minor_c - s.cur_c) : null;
        const sev = (s.status && s.status.toLowerCase() === 'major') || (s.major_c && s.cur_c >= s.major_c)
          ? 'crit'
          : ((s.status && s.status.toLowerCase() === 'minor') || (s.minor_c && s.cur_c >= s.minor_c) || (margin !== null && margin <= 5) ? 'warn' : '');
        const item = el('div', undefined, 'dc-sensor' + (sev ? ` ${sev}` : ''));
        const topRow = el('div', undefined, 'dc-sensor-top');
        const nameSpan = el('span');
        nameSpan.append(el('span', s.name), el('span', roleTag, 'dc-sensor-role'));
        topRow.append(nameSpan, el('span', (s.status || 'Ok').toUpperCase(), `dc-badge ${sev === 'crit' ? 'down' : sev === 'warn' ? 'degraded' : 'healthy'}`));
        const valRow = el('div', undefined, 'dc-sensor-val');
        valRow.append(el('span', `${s.cur_c}°C`));
        if (margin !== null) {
          valRow.append(el('span', margin >= 0 ? `${margin}°C below Minor` : `+${Math.abs(margin)}°C over Minor`, 'dc-sensor-headroom' + (sev ? ` ${sev}` : '')));
        }
        const bar = el('div', undefined, 'dc-sensor-bar');
        const maxScale = s.major_c || 100;
        const fill = el('i', '', sev);
        fill.style.width = `${Math.max(4, Math.min(100, (s.cur_c / maxScale) * 100))}%`;
        bar.append(fill);
        if (s.minor_c && maxScale) {
          const mark = el('span', '', 'dc-sensor-mark');
          mark.style.left = `${Math.min(98, (s.minor_c / maxScale) * 100)}%`;
          mark.title = `Minor threshold: ${s.minor_c}°C`;
          bar.append(mark);
        }
        const meta = el('div', undefined, 'dc-sensor-meta');
        meta.append(el('span', `Minor ${s.minor_c ?? '—'}°C`), el('span', `Major ${s.major_c ?? '—'}°C`));
        item.append(topRow, valRow, bar, meta);
        sgrid.append(item);
      });
      scard.append(shead, sgrid);
      view.append(scard);
    }

    // Live Switch Bootflash SSD SMART Health Card
    if (bf) {
      const bfSec = el('section', undefined, 'dc-sensors-card');
      const bfHead = el('div', undefined, 'dc-sensors-head');
      bfHead.append(el('div', T.swSsdTitle, 'dc-spine-title'), el('div', T.swSsdSub, 'dc-l2-sub'));
      const errTot = (bf.media_errors || 0) + (bf.reallocated_sectors || 0);
      const isCrit = errTot > 0 || (bf.wear_pct != null && bf.wear_pct >= 80) || (bf.life_left_pct != null && bf.life_left_pct <= 20) || (bf.status && bf.status.toLowerCase() !== 'ok' && bf.status.toLowerCase() !== 'passed');
      const isOld = bf.power_on_hrs != null && bf.power_on_hrs >= 43800;
      const isHighWear = bf.wear_pct != null && bf.wear_pct >= 25;
      const isWarn = !isCrit && (isOld || isHighWear || (bf.used_pct != null && bf.used_pct >= 80));
      const sev = isCrit ? 'crit' : isWarn ? 'warn' : '';

      const card = el('div', undefined, 'dc-ssd-card' + (sev ? ` ${sev}` : ''));
      const ch = el('div', undefined, 'dc-ssd-head');
      const ct = el('div', undefined, 'dc-ssd-title');
      ct.append(el('span', `${sw.id} bootflash:`));
      if (bf.model) ct.append(el('span', bf.model, 'dc-chip'));
      const badges = el('div', undefined, 'dc-tabs');
      if (isOld) badges.append(el('span', `AGE ${(bf.power_on_hrs / 8760).toFixed(1)} YR · WATCH`, 'dc-badge degraded'));
      if (isHighWear) badges.append(el('span', `WEAR ${bf.wear_pct}% · WATCH`, 'dc-badge degraded'));
      badges.append(el('span', errTot === 0 ? `${(bf.status || 'OK').toUpperCase()} · 0 ERR` : `${errTot} ERR`, `dc-badge ${isCrit ? 'down' : isWarn ? 'degraded' : 'healthy'}`));
      ch.append(ct, badges);

      const wear = bf.wear_pct ?? 0;
      const wbar = el('div', undefined, 'dc-ceph-bar');
      const wfill = el('i', '', wear >= 80 ? 'crit' : wear >= 25 ? 'warn' : '');
      wfill.style.width = `${Math.max(2, Math.min(100, wear))}%`;
      wbar.append(wfill);

      const grid = el('div', undefined, 'dc-ssd-metrics');
      [
        ['Wear / Life Left', bf.wear_pct != null ? `${bf.wear_pct}% / ${bf.life_left_pct ?? (100 - bf.wear_pct)}%` : '—', wear >= 80 ? 'crit' : wear >= 25 ? 'warn' : 'ok'],
        ['TBW (Written)', bf.tbw != null ? `${bf.tbw.toFixed(2)} TB` : '—', bf.tbw >= 25 ? 'warn' : ''],
        ['Power-On Age', bf.power_on_hrs != null ? `${bf.power_on_hrs.toLocaleString()} h (${(bf.power_on_hrs / 8760).toFixed(1)}y)` : '—', isOld ? 'warn' : ''],
        ['SSD Temp', bf.temp_c != null ? `${bf.temp_c}°C` : '—', bf.temp_c >= 65 ? 'crit' : bf.temp_c >= 55 ? 'warn' : ''],
        ['Media Errors', bf.media_errors != null ? String(bf.media_errors) : '—', (bf.media_errors || 0) > 0 ? 'crit' : 'ok'],
        ['Realloc Sectors', bf.reallocated_sectors != null ? String(bf.reallocated_sectors) : '—', (bf.reallocated_sectors || 0) > 0 ? 'crit' : 'ok'],
        ['Bootflash Free', bf.free_gb != null ? `${bf.free_gb.toFixed(1)} / ${bf.total_gb?.toFixed(1) ?? '—'} GB` : '—', ''],
        ['Bootflash Used', bf.used_pct != null ? `${bf.used_pct.toFixed(1)}%` : '—', bf.used_pct >= 80 ? 'warn' : 'ok'],
      ].forEach(([k, v, cls]) => {
        const kv = el('div', undefined, 'dc-ssd-kv');
        kv.append(el('span', k, 'k'), el('span', v, 'v' + (cls ? ` ${cls}` : '')));
        grid.append(kv);
      });
      card.append(ch, wbar, grid);
      bfSec.append(bfHead, card);
      view.append(bfSec);
    }

    // Interactive Physical Connector Faceplate
    view.append(buildSwitchFaceplate(sw, false));

    const ports = sw.ports || [];
    if (state.focusPortIdx) {
      const p = ports.find((x) => x.idx === state.focusPortIdx);
      if (p) {
        const sp = el('div', undefined, 'dc-spotlight' + (p.status === 'down' || p.status === 'broken' ? ' down' : ''));
        const shd = el('div', undefined, 'dc-spotlight-head');
        const sh3 = el('h3');
        sh3.append(el('span', `${sw.id} · ${p.port}`), el('span', T.status[p.status] || p.status, `dc-badge ${p.status}`));
        const right = el('div', undefined, 'dc-tabs');
        const peerFleetId = findNodeFleet(p.peer);
        if (peerFleetId) {
          const go = el('button', T.openPeer(p.peer), 'dc-btn');
          go.type = 'button'; go.addEventListener('click', () => openNode(peerFleetId, p.peer));
          right.append(go);
        }
        const cls = el('button', '×', 'dc-close-sm'); cls.type = 'button';
        cls.addEventListener('click', () => { state.focusPortIdx = null; renderStage(activeData()); });
        right.append(cls);
        shd.append(sh3, right);
        sp.append(shd);
        const pk = el('div', undefined, 'dc-l3-kpis');
        [
          ['Connector', p.port], ['Row', (p.row || '—').toUpperCase()], ['Speed', p.speed || '—'],
          ['Bandwidth (RX/TX)', fmtBw(p.bw_rx_mbps, p.bw_tx_mbps)], ['Peer', p.peer || '—'],
          ['Fleet', p.fleet || '—'], ['VLAN', p.vlan !== null && p.vlan !== undefined ? String(p.vlan) : '—'],
          ['Errors', String(p.errors ?? 0)],
        ].forEach(([k, v]) => { const b = el('div', undefined, 'dc-stat'); b.append(el('span', k, 'k'), el('span', v, 'v')); pk.append(b); });
        sp.append(pk);
        if (p.note) sp.append(el('div', p.note, 'dc-note-box' + (p.status === 'down' || p.status === 'broken' ? ' urgent' : '')));
        view.append(sp);
      }
    }

    const fBar = el('div', undefined, 'dc-tabs');
    ['all', 'up', 'down', 'unused'].forEach((fk) => {
      const cnt = fk === 'all' ? ports.length : ports.filter((p) => (fk === 'down' ? (p.status === 'down' || p.status === 'broken' || p.errors > 0) : p.status === fk)).length;
      const b = el('button', `${T.portFilters[fk]} (${cnt})`, 'dc-tab' + (state.portFilter === fk ? ' active' : ''));
      b.type = 'button'; b.addEventListener('click', () => { state.portFilter = fk; renderStage(activeData()); });
      fBar.append(b);
    });
    view.append(fBar);

    const shownPorts = state.portFilter === 'all' ? ports
      : ports.filter((p) => (state.portFilter === 'down' ? (p.status === 'down' || p.status === 'broken' || p.errors > 0) : p.status === state.portFilter));

    const scroll = el('div', undefined, 'dc-table-scroll');
    const tbl = el('table', undefined, 'dc-node-table');
    const thead = el('thead');
    const hrow = el('tr');
    ['idx', 'row', 'status', 'speed', 'bw', 'peer', 'fleet', 'vlan', 'errors', 'note'].forEach((k) => {
      hrow.append(el('th', T.portCols[k] || k, k === 'errors' || k === 'vlan' || k === 'bw' ? 'num' : ''));
    });
    thead.append(hrow);
    tbl.append(thead);

    const tbody = el('tbody');
    shownPorts.forEach((p) => {
      const cls = ['dc-row-clickable'];
      if (p.status === 'down' || p.status === 'broken') cls.push('row-down');
      if (state.focusPortIdx === p.idx) cls.push('row-focus');
      const tr = el('tr', undefined, cls.join(' '));
      tr.addEventListener('click', () => { state.focusPortIdx = state.focusPortIdx === p.idx ? null : p.idx; renderStage(activeData()); });
      tr.append(el('td', p.port));
      tr.append(el('td', (p.row || '—').toUpperCase(), 'dim'));
      const stTd = el('td'); stTd.append(el('span', T.status[p.status] || p.status, `dc-badge ${p.status}`)); tr.append(stTd);
      tr.append(el('td', p.speed || '—', p.status === 'up' ? 'ok' : 'dim'));
      tr.append(el('td', fmtBw(p.bw_rx_mbps, p.bw_tx_mbps), 'num'));
      tr.append(el('td', p.peer || '—', p.peer ? '' : 'dim'));
      tr.append(el('td', p.fleet || '—', p.fleet ? '' : 'dim'));
      tr.append(el('td', p.vlan !== null && p.vlan !== undefined ? String(p.vlan) : '—', 'num dim'));
      tr.append(el('td', String(p.errors ?? 0), p.errors > 0 ? 'num crit' : 'num dim'));
      tr.append(el('td', p.note || '', 'note'));
      tbody.append(tr);
    });
    tbl.append(tbody);
    scroll.append(tbl);
    view.append(scroll);
    return view;
  };

  /* ============================================================================
     SWITCH-ONLY PHYSICAL FLOORPLAN WITH EVERY INTER-SWITCH CABLE DRAWN (SVG)
     ============================================================================ */
  const extractSwitchCables = (switches) => {
    const swMap = new Map(switches.map((s) => [s.id.toLowerCase(), s]));
    const cables = [];
    const seen = new Set();

    const parsePeer = (peerStr) => {
      if (!peerStr) return null;
      const raw = String(peerStr).trim();
      if (/^spark/i.test(raw)) return null;
      const firstTok = raw.split(/\s+/)[0].toLowerCase();
      if (swMap.has(firstTok)) {
        const rest = raw.slice(firstTok.length).trim().replace(/[()]/g, '');
        const mIdx = rest.match(/Eth1\/(\d+)/i);
        return { id: swMap.get(firstTok).id, port: rest || 'link', portIdx: mIdx ? Number(mIdx[1]) : null, isExt: false };
      }
      if (/router|wan/i.test(raw)) return { id: 'ext-wan', label: 'Router / WAN', port: 'WAN', portIdx: null, isExt: true };
      if (/control\s*lan/i.test(raw)) return { id: 'ext-lan', label: 'Control LAN', port: 'LAN', portIdx: null, isExt: true };
      return null;
    };

    switches.forEach((sw) => {
      (sw.ports || []).forEach((p) => {
        if (p.status === 'unused') return;
        const target = parsePeer(p.peer);
        if (!target) return;
        const pairKey = [
          `${sw.id}:${p.port}`,
          `${target.id}:${target.port}`,
        ].sort().join('--');
        if (seen.has(pairKey)) {
          const existing = cables.find((c) => c.key === pairKey);
          if (existing) {
            existing.bwRx = Math.max(existing.bwRx, p.bw_rx_mbps || 0);
            existing.bwTx = Math.max(existing.bwTx, p.bw_tx_mbps || 0);
          }
          return;
        }
        seen.add(pairKey);
        const speed = p.speed || '1G';
        const isMgmt = /mgmt0/i.test(target.port) || /mgmt0/i.test(p.note || '');
        const kind = target.isExt ? 'wan' : isMgmt ? 'mgmt' : speed === '100G' ? '100g' : '10g';
        cables.push({
          id: `cab-${cables.length + 1}`,
          key: pairKey,
          aId: sw.id, aPort: p.port, aPortIdx: p.idx, aCoord: sw.under_coord || 'spine',
          bId: target.id, bLabel: target.label || target.id, bPort: target.port, bPortIdx: target.portIdx,
          bCoord: target.isExt ? 'External' : ((swMap.get(target.id.toLowerCase()) || {}).under_coord || 'spine'),
          speed, kind, status: p.status, planned: false,
          bwRx: p.bw_rx_mbps || 0, bwTx: p.bw_tx_mbps || 0,
          note: p.note || `${sw.id} ${p.port} ↔ ${target.label || target.id} ${target.port}`,
        });
      });
    });

    // Planned / pending inter-switch cables (target L3 OSPF/ECMP + 2x100G LACP fabric plan)
    const addPlanned = (key, aId, aPort, bId, bPort, speed, note, force = false) => {
      if (!swMap.has(aId) || !swMap.has(bId)) return;
      if (!force) {
        const alreadyLive = cables.some((c) => (c.aId === aId && c.bId === bId) || (c.aId === bId && c.bId === aId));
        if (alreadyLive) return;
      }
      cables.push({
        id: `plan-${key}`, key: `plan-${key}`,
        aId, aPort, aPortIdx: null, aCoord: swMap.get(aId).under_coord || 'spine',
        bId, bLabel: bId, bPort, bPortIdx: null, bCoord: swMap.get(bId).under_coord || 'spine',
        speed, kind: 'planned', status: 'unconnected', planned: true,
        bwRx: 0, bwTx: 0, note,
      });
    };
    addPlanned('c15-c4-2', 'c15', 'Eth1/51', 'c4', 'Eth1/54', '100G', '2nd 100G LACP trunk → upgrades c15 ↔ c4 to 200 Gbps (leaves 2×100G open on c15 after c15↔d15)', true);
    addPlanned('d15-d4-2', 'd15', 'Eth1/50', 'd4', 'Eth1/50', '100G', '2nd 100G LACP trunk → upgrades d15 ↔ d4 to 200 Gbps (leaves 2×100G open on d15 after c15↔d15)', true);
    addPlanned('c15-d15', 'c15', 'Eth1/52–53', 'd15', 'Eth1/51–52', '200G', 'Planned 2×100G L3 OSPF/ECMP direct table-half link (covers 16×10G Ceph ceiling; requires L3 migration so STP does not block)', true);
    addPlanned('c4-d4', 'c4', 'Eth1/51', 'd4', 'Eth1/51', '100G', 'Planned 4th-row L3 ECMP peer link under 0.d (gives 200 Gbps c4↔d4 via direct + a4 ECMP)', true);
    addPlanned('b4-a4', 'b4', 'Eth1/53–54', 'a4', 'Eth1/51,54', '200G', 'Planned 2×100G stack trunk under 1.d (uses a4 6th QSFP28 port)', false);
    addPlanned('ciscoa-spine', 'ciscoa', 'Uplink', 'spine-9236c', 'Pending', '100G', 'Pending 5m QSFP28 spine cable (ciscoa @ 0.1 ↔ spine-9236c)', false);
    addPlanned('cisco8-spine', 'cisco8', 'Uplink', 'spine-9236c', 'Pending', '100G', 'Pending 5m QSFP28 spine cable (cisco8 @ 0.3 ↔ spine-9236c)', false);
    return cables;
  };

  const renderSwitchFloorplan = (data, switches) => {
    const byCoord = new Map();
    (data.fleets || []).forEach((f) => { const c = fleetCoord(f); if (c) byCoord.set(c, f); });
    const allCables = extractSwitchCables(switches);
    const visibleCables = state.showPlannedCables ? allCables : allCables.filter((c) => !c.planned);

    const wrap = el('div', undefined, 'dc-sw-map-wrap');

    // Toolbar
    const tb = el('div', undefined, 'dc-sw-map-toolbar');
    const tbL = el('div');
    tbL.append(el('div', T.swMapTitle, 'dc-spine-title'), el('div', T.swMapSub, 'dc-l2-sub'));
    const tbR = el('div', undefined, 'dc-tabs');
    const planBtn = el('button', T.showPlanned, 'dc-btn' + (state.showPlannedCables ? ' active' : ''));
    planBtn.type = 'button';
    planBtn.addEventListener('click', () => { state.showPlannedCables = !state.showPlannedCables; renderStage(activeData()); });
    tbR.append(planBtn);
    tb.append(tbL, tbR);
    wrap.append(tb);

    // Physical SVG room geometry (Aisle 0 TOP, Spine Corridor MIDDLE, Aisle 1 BOTTOM, External Uplinks RIGHT)
    const W = 1380, H = 640;
    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('class', 'dc-sw-svg');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', T.swMapTitle);

    const addSvg = (tag, attrs, parent = svg, text = null) => {
      const n = document.createElementNS(SVG_NS, tag);
      Object.entries(attrs || {}).forEach(([k, v]) => n.setAttribute(k, String(v)));
      if (text !== null) n.textContent = String(text);
      parent.append(n);
      return n;
    };

    const colX = [20, 326, 632, 938]; // 4 table columns, width 292 each
    const colW = 292;
    const aisleY = { 0: 26, 1: 380 };
    const aisleH = 236;

    // Draw Aisle backgrounds + ghosted physical coordinate slots (Odd Top, Even Bottom)
    [0, 1].forEach((aisle) => {
      const ay = aisleY[aisle];
      addSvg('rect', { x: 10, y: ay, width: 1230, height: aisleH, rx: 8, fill: '#0d121b', stroke: '#1f2937', 'stroke-width': 1 });
      addSvg('text', { x: 22, y: ay + 18, fill: '#94a3b8', 'font-size': 11, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, svg, `AISLE ${aisle}  (TOP ODD ${aisle}.1–${aisle}.f  /  BOTTOM EVEN ${aisle}.0–${aisle}.e)`);

      for (let t = 0; t < 4; t++) {
        const cx = colX[t];
        const base = t * 4;
        addSvg('rect', { x: cx, y: ay + 28, width: colW, height: aisleH - 38, rx: 6, fill: '#090d14', stroke: '#1b2433', 'stroke-width': 1, 'stroke-dasharray': '4 3' });

        // 4 ghosted coordinate sub-cells: Top Odd (base+1, base+3), Bottom Even (base, base+2)
        const cells = [
          { h: base + 1, x: cx + 8,   y: ay + 36,  w: 134, ht: 88 },
          { h: base + 3, x: cx + 150, y: ay + 36,  w: 134, ht: 88 },
          { h: base,     x: cx + 8,   y: ay + 132, w: 134, ht: 88 },
          { h: base + 2, x: cx + 150, y: ay + 132, w: 134, ht: 88 },
        ];
        cells.forEach((c) => {
          const coord = `${aisle}.${HEX[c.h]}`;
          const fl = byCoord.get(coord);
          addSvg('rect', { x: c.x, y: c.y, width: c.w, height: c.ht, rx: 4, fill: fl ? 'rgba(30,41,59,.35)' : 'transparent', stroke: fl ? '#293548' : '#161e2b', 'stroke-width': 1 });
          addSvg('text', { x: c.x + 6, y: c.y + 13, fill: fl ? '#64748b' : '#334155', 'font-size': 9.5, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, svg, fl ? `${fl.name} · ${coord}` : coord);
        });
      }
    });

    // Center Spine & Cable Routing Corridor
    addSvg('rect', { x: 10, y: 274, width: 1230, height: 94, rx: 6, fill: '#080b11', stroke: '#1e293b', 'stroke-width': 1, 'stroke-dasharray': '6 4' });
    addSvg('text', { x: 22, y: 292, fill: '#64748b', 'font-size': 10, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, svg, 'CENTER CORRIDOR & 100G SPINE ZONE');

    // External Uplinks panel on far right (beside Root a4)
    addSvg('rect', { x: 1252, y: 380, width: 118, height: 236, rx: 8, fill: '#0d121b', stroke: '#1f2937', 'stroke-width': 1 });
    addSvg('text', { x: 1262, y: 398, fill: '#94a3b8', 'font-size': 10, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, svg, 'EXTERNAL');

    // Compute exact bounding boxes for every switch at its physical coordinate!
    const pos = {};
    const bySlot = new Map();
    switches.forEach((sw) => {
      const k = (sw.under_coord || 'spine').toLowerCase();
      if (!bySlot.has(k)) bySlot.set(k, []);
      bySlot.get(k).push(sw);
    });

    switches.forEach((sw) => {
      const k = (sw.under_coord || 'spine').toLowerCase();
      const group = bySlot.get(k) || [sw];
      const gIdx = group.indexOf(sw);
      const pc = parseCoord(k);
      if (!pc) {
        // Spine
        pos[sw.id] = { x: 140, y: 300, w: 220, h: 56, sw };
        return;
      }
      const cx = colX[pc.table - 1];
      const cellX = pc.halfIdx === 0 ? cx + 8 : cx + 150;
      const cellY = aisleY[pc.aisle] + (pc.isOdd ? 36 : 132);
      if (group.length === 1) {
        pos[sw.id] = { x: cellX + 4, y: cellY + 18, w: 126, h: 64, sw };
      } else {
        // Two stacked switches in the same physical coordinate (e.g. c15+d15 @ 0.4, c4+d4 @ 0.d, a4+b4 @ 1.d)
        const sh = 32;
        pos[sw.id] = { x: cellX + 4, y: cellY + 17 + gIdx * (sh + 4), w: 126, h: sh, sw };
      }
    });

    // External node positions
    pos['ext-wan'] = { x: 1260, y: 418, w: 102, h: 36, ext: true, label: 'Router / WAN', sub: '1G Uplink' };
    pos['ext-lan'] = { x: 1260, y: 472, w: 102, h: 36, ext: true, label: 'Control LAN', sub: '1G Mgmt' };

    const cableLayer = addSvg('g', { id: 'dc-svg-cables' });
    const nodeLayer = addSvg('g', { id: 'dc-svg-nodes' });

    // Clean orthogonal/elbow cable router so every cable has a clear lane and readable label
    const cableColor = (c) => {
      if (c.planned) return '#64748b';
      if (c.status === 'down' || c.status === 'broken') return '#ef4444';
      if (c.kind === '100g') return '#38bdf8';
      if (c.kind === 'mgmt') return '#f59e0b';
      return '#22c55e';
    };

    const routeCable = (c, idx) => {
      const A = pos[c.aId], B = pos[c.bId];
      if (!A || !B) return null;
      const aCx = A.x + A.w / 2, aCy = A.y + A.h / 2;
      const bCx = B.x + B.w / 2, bCy = B.y + B.h / 2;

      // Specific clean lanes for each physical link class so parallel cables never overlap
      let d = '', lx = (aCx + bCx) / 2, ly = (aCy + bCy) / 2;
      if (c.bId === 'ext-wan' || c.bId === 'ext-lan') {
        const yOut = c.bId === 'ext-wan' ? A.y + 12 : A.y + 24;
        const midX = 1170 + (c.bId === 'ext-wan' ? 0 : 18);
        d = `M ${A.x + A.w} ${yOut} L ${midX} ${yOut} L ${midX} ${bCy} L ${B.x} ${bCy}`;
        lx = 1176; ly = bCy - 10;
      } else if (c.planned && (c.aId === 'ciscoa' || c.aId === 'cisco8') && c.bId === 'spine-9236c') {
        const bx = c.aId === 'ciscoa' ? B.x + 55 : B.x + 165;
        const midY = c.aId === 'ciscoa' ? 276 : 284;
        d = `M ${aCx} ${A.y + A.h} L ${aCx} ${midY} L ${bx} ${midY} L ${bx} ${B.y}`;
        lx = c.aId === 'ciscoa' ? 98 : 272; ly = 248;
      } else if (c.planned && ((c.aId === 'b4' && c.bId === 'a4') || (c.aId === 'c15' && c.bId === 'd15') || (c.aId === 'c4' && c.bId === 'd4'))) {
        const xLoop = A.x - 16;
        d = `M ${A.x} ${aCy} L ${xLoop} ${aCy} L ${xLoop} ${bCy} L ${B.x} ${bCy}`;
        lx = xLoop - 62; ly = (aCy + bCy) / 2;
      } else if (c.kind === 'mgmt') {
        // Out-of-band 1G mgmt0 from d4 (@0.d) to ciscoa (@0.1) & cisco8 (@0.3) along clean top corridor
        const laneY = c.bId === 'ciscoa' ? 34 : 46;
        const exitX = A.x + (c.bId === 'ciscoa' ? 28 : 54);
        d = `M ${exitX} ${A.y} L ${exitX} ${laneY} L ${bCx} ${laneY} L ${bCx} ${B.y}`;
        lx = c.bId === 'ciscoa' ? 520 : 660; ly = laneY - 5;
      } else if (Math.abs(aCx - bCx) < 20) {
        // Cross-aisle vertical 100G trunk (c4 -> a4, d4 -> a4)
        const isC4 = c.aId === 'c4' || c.bId === 'c4';
        const laneX = isC4 ? A.x + A.w + 30 : A.x + A.w + 78;
        const y1 = aCy, y2 = isC4 ? B.y + 11 : B.y + 24;
        d = `M ${A.x + A.w} ${y1} L ${laneX} ${y1} L ${laneX} ${y2} L ${B.x + B.w} ${y2}`;
        lx = laneX + (isC4 ? -2 : 4); ly = isC4 ? 304 : 334;
      } else {
        // Horizontal intra-aisle 100G trunk (c15 -> c4, d15 -> d4, plus planned 2nd LACP cable offset cleanly)
        const isTop = c.aId === 'c15' || c.bId === 'c15';
        const offY = c.planned ? (isTop ? -9 : 9) : 0;
        const midX = isTop ? (c.planned ? 804 : 820) : (c.planned ? 886 : 870);
        d = `M ${A.x + A.w} ${aCy + offY} L ${midX} ${aCy + offY} L ${midX} ${bCy + offY} L ${B.x} ${bCy + offY}`;
        lx = isTop ? (c.planned ? 610 : 720) : (c.planned ? 610 : 720);
        ly = isTop ? (c.planned ? aCy - 18 : aCy - 4) : (c.planned ? aCy + 26 : aCy + 12);
      }
      return { d, lx, ly };
    };

    const cableGroups = [];
    const swGroups = new Map();

    visibleCables.forEach((c, idx) => {
      const r = routeCable(c, idx);
      if (!r) return;
      const g = addSvg('g', { class: 'dc-svg-cable' + (state.selectedCableId === c.id ? ' selected' : ''), 'data-cable-id': c.id }, cableLayer);
      // Wide invisible hit path for effortless clicking
      addSvg('path', { d: r.d, fill: 'none', stroke: 'transparent', 'stroke-width': 14 }, g);
      const col = cableColor(c);
      addSvg('path', {
        d: r.d, fill: 'none', stroke: col, 'stroke-width': c.kind === '100g' ? 3 : 2,
        'stroke-dasharray': c.planned ? '6 5' : 'none', 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
        class: 'cable-vis',
      }, g);

      const fmtP = (p) => {
        if (!p || /^(uplink|pending|wan|lan|link)$/i.test(p)) return '';
        if (/^Eth1\//i.test(p)) return ':' + p.slice(5);
        return ':' + p;
      };
      const bShort = c.bId === 'spine-9236c' ? 'spine' : c.bId === 'ext-wan' ? 'WAN' : c.bId === 'ext-lan' ? 'LAN' : c.bLabel.split(' ')[0];
      const lblTxt = `${c.speed} ${c.aId}${fmtP(c.aPort)}↔${bShort}${fmtP(c.bPort)}`;
      const pillW = Math.max(76, lblTxt.length * 5.6 + 12);
      addSvg('rect', { x: r.lx - pillW / 2, y: r.ly - 8, width: pillW, height: 15, rx: 3, fill: '#0b0f17', stroke: col, 'stroke-width': 0.9, opacity: 0.95 }, g);
      addSvg('text', { x: r.lx, y: r.ly + 2.5, 'text-anchor': 'middle', fill: col, 'font-size': 8.5, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, g, lblTxt);

      g.addEventListener('click', () => {
        state.selectedCableId = state.selectedCableId === c.id ? null : c.id;
        renderStage(activeData());
      });
      cableGroups.push({ g, c });
    });

    const setHoverSwitch = (swId) => {
      cableGroups.forEach(({ g, c }) => {
        const hit = !swId || c.aId === swId || c.bId === swId;
        g.classList.toggle('dimmed', !hit);
      });
      swGroups.forEach((g, id) => {
        if (!swId) { g.classList.remove('dimmed'); return; }
        const connected = id === swId || visibleCables.some((c) => (c.aId === swId && c.bId === id) || (c.bId === swId && c.aId === id));
        g.classList.toggle('dimmed', !connected);
      });
    };

    // Render Switch Nodes & External Nodes
    Object.entries(pos).forEach(([id, box]) => {
      const g = addSvg('g', { class: 'dc-svg-sw', 'data-sw-id': id }, nodeLayer);
      if (box.ext) {
        addSvg('rect', { x: box.x, y: box.y, width: box.w, height: box.h, rx: 5, fill: '#0f172a', stroke: '#22c55e', 'stroke-width': 1.3, class: 'sw-box' }, g);
        addSvg('text', { x: box.x + 8, y: box.y + 15, fill: '#e2e8f0', 'font-size': 10, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, g, box.label);
        addSvg('text', { x: box.x + 8, y: box.y + 28, fill: '#86efac', 'font-size': 8.5, 'font-family': 'JetBrains Mono, monospace' }, g, box.sub);
      } else {
        const sw = box.sw;
        const stCol = sw.status === 'connected' ? '#22c55e' : sw.status === 'degraded' ? '#f59e0b' : '#475569';
        const fill = sw.status === 'connected' ? '#0f1b16' : sw.status === 'degraded' ? '#1c150c' : '#0f141e';
        addSvg('rect', {
          x: box.x, y: box.y, width: box.w, height: box.h, rx: 5,
          fill, stroke: stCol, 'stroke-width': sw.status === 'unconnected' ? 1.1 : 1.6,
          'stroke-dasharray': sw.status === 'unconnected' ? '4 3' : 'none', class: 'sw-box',
        }, g);
        addSvg('circle', { cx: box.x + 11, cy: box.y + 13, r: 3.5, fill: stCol }, g);
        addSvg('text', { x: box.x + 20, y: box.y + 16, fill: '#f8fafc', 'font-size': 11, 'font-weight': 800, 'font-family': 'JetBrains Mono, monospace' }, g, sw.id);
        const modShort = (sw.model || '').replace('Nexus ', '');
        addSvg('text', { x: box.x + box.w - 6, y: box.y + 15, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': 8.5, 'font-family': 'JetBrains Mono, monospace' }, g, modShort);
        if (box.h >= 50) {
          const swT = (sw.temp_intake_c != null && sw.temp_max_c != null) ? `${sw.temp_intake_c}°/${sw.temp_max_c}°C` : (sw.temp_c != null ? `${sw.temp_c}°C` : sw.status);
          addSvg('text', { x: box.x + 10, y: box.y + 33, fill: '#cbd5e1', 'font-size': 9.2, 'font-family': 'JetBrains Mono, monospace' }, g, `${sw.ports_up}/${sw.ports_total} UP · ${swT}`);
          addSvg('text', { x: box.x + 10, y: box.y + 48, fill: '#7dd3fc', 'font-size': 9, 'font-family': 'JetBrains Mono, monospace' }, g, `BW ${fmtBw(sw.bw_rx_mbps, sw.bw_tx_mbps)}`);
        } else {
          const swT = (sw.temp_intake_c != null && sw.temp_max_c != null) ? ` · ${sw.temp_intake_c}°/${sw.temp_max_c}°C` : '';
          addSvg('text', { x: box.x + 10, y: box.y + 27, fill: '#cbd5e1', 'font-size': 8.5, 'font-family': 'JetBrains Mono, monospace' }, g, `${sw.ports_up}/${sw.ports_total} UP${swT}`);
        }
        g.addEventListener('mouseenter', () => setHoverSwitch(sw.id));
        g.addEventListener('mouseleave', () => setHoverSwitch(null));
        g.addEventListener('click', () => openSwitch(sw.id, null));
      }
      swGroups.set(id, g);
    });

    const svgCard = el('div', undefined, 'dc-sw-svg-card');
    svgCard.append(svg);
    wrap.append(svgCard);

    // Selected Cable Spotlight (when a cable line or table row is clicked)
    if (state.selectedCableId) {
      const c = allCables.find((x) => x.id === state.selectedCableId);
      if (c) {
        const sp = el('div', undefined, 'dc-spotlight');
        const sh = el('div', undefined, 'dc-spotlight-head');
        const h3 = el('h3');
        h3.append(
          el('span', `${c.aId} ${c.aPort}  ↔  ${c.bLabel} ${c.bPort}`),
          el('span', c.speed, 'dc-chip'),
          el('span', T.status[c.status] || c.status, `dc-badge ${c.status}`)
        );
        const right = el('div', undefined, 'dc-tabs');
        const btnA = el('button', `Open ${c.aId} ${c.aPort} →`, 'dc-btn');
        btnA.type = 'button'; btnA.addEventListener('click', () => openSwitch(c.aId, c.aPortIdx));
        right.append(btnA);
        if (!c.bId.startsWith('ext-')) {
          const btnB = el('button', `Open ${c.bId} ${c.bPort} →`, 'dc-btn');
          btnB.type = 'button'; btnB.addEventListener('click', () => openSwitch(c.bId, c.bPortIdx));
          right.append(btnB);
        }
        const cls = el('button', '×', 'dc-close-sm'); cls.type = 'button';
        cls.addEventListener('click', () => { state.selectedCableId = null; renderStage(activeData()); });
        right.append(cls);
        sh.append(h3, right);
        sp.append(sh);
        const pk = el('div', undefined, 'dc-l3-kpis');
        [
          ['Physical Route', `${c.aCoord} ↔ ${c.bCoord}`],
          ['Speed', c.speed],
          ['Bandwidth (RX/TX)', fmtBw(c.bwRx, c.bwTx)],
          ['Status', T.status[c.status] || c.status],
        ].forEach(([k, v]) => { const b = el('div', undefined, 'dc-stat'); b.append(el('span', k, 'k'), el('span', v, 'v')); pk.append(b); });
        sp.append(pk);
        if (c.note) sp.append(el('div', c.note, 'dc-note-box'));
        wrap.append(sp);
      }
    }

    // Filterable Inter-Switch Cable Table
    const fBar = el('div', undefined, 'dc-tabs');
    ['all', '100g', 'mgmt', 'planned'].forEach((fk) => {
      const cnt = fk === 'all' ? allCables.length
        : allCables.filter((c) => (fk === 'mgmt' ? (c.kind === 'mgmt' || c.kind === 'wan') : c.kind === fk)).length;
      const b = el('button', `${T.cableFilters[fk]} (${cnt})`, 'dc-tab' + (state.cableFilter === fk ? ' active' : ''));
      b.type = 'button'; b.addEventListener('click', () => { state.cableFilter = fk; renderStage(activeData()); });
      fBar.append(b);
    });
    wrap.append(fBar);

    const shown = state.cableFilter === 'all' ? allCables
      : allCables.filter((c) => (state.cableFilter === 'mgmt' ? (c.kind === 'mgmt' || c.kind === 'wan') : c.kind === state.cableFilter));

    const scroll = el('div', undefined, 'dc-table-scroll');
    const tbl = el('table', undefined, 'dc-node-table');
    const thead = el('thead');
    const hrow = el('tr');
    ['a', 'b', 'route', 'speed', 'kind', 'status', 'bw', 'note'].forEach((k) => {
      hrow.append(el('th', T.cableCols[k] || k, k === 'bw' ? 'num' : ''));
    });
    thead.append(hrow);
    tbl.append(thead);

    const tbody = el('tbody');
    shown.forEach((c) => {
      const tr = el('tr', undefined, 'dc-row-clickable' + (state.selectedCableId === c.id ? ' row-focus' : ''));
      tr.addEventListener('click', () => { state.selectedCableId = state.selectedCableId === c.id ? null : c.id; renderStage(activeData()); });
      tr.append(el('td', `${c.aId} · ${c.aPort}`));
      tr.append(el('td', `${c.bLabel} · ${c.bPort}`));
      tr.append(el('td', `${c.aCoord} ↔ ${c.bCoord}`, 'dim'));
      tr.append(el('td', c.speed, c.speed === '100G' ? 'ok' : ''));
      tr.append(el('td', c.kind.toUpperCase(), 'dim'));
      const stTd = el('td'); stTd.append(el('span', T.status[c.status] || c.status, `dc-badge ${c.status}`)); tr.append(stTd);
      tr.append(el('td', fmtBw(c.bwRx, c.bwTx), 'num'));
      tr.append(el('td', c.note || '', 'note'));
      tbody.append(tr);
    });
    tbl.append(tbody);
    scroll.append(tbl);
    wrap.append(scroll);
    return wrap;
  };

  const renderStage = (data) => {
    const switches = realSwitches(data);
    renderCrumbsAndLegend(data, switches);
    const stage = $('dc-stage');
    stage.replaceChildren();
    if (state.level === 'switches') stage.append(renderSwitchFloorplan(data, switches));
    else if (state.level === 'table') stage.append(renderTableView(data, switches));
    else if (state.level === 'fleet') stage.append(renderFleetView(data, switches));
    else if (state.level === 'node') stage.append(renderSingleNodeView(data, switches));
    else if (state.level === 'switch') stage.append(renderSwitchView(data, switches));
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
    const sw = realSwitches(data).find((s) => s.id.toLowerCase() === q || s.id.toLowerCase().includes(q));
    if (sw) { openSwitch(sw.id, null); return; }
    for (const f of data.fleets || []) {
      const c = fleetCoord(f);
      if (c === q || f.id.toLowerCase() === q || f.name.toLowerCase().includes(q)) { openFleet(f.id); return; }
      const allN = [...(f.nodes || []), ...(f.helper_nodes || [])];
      const nd = allN.find((n) => n.id.toLowerCase() === q || n.id.toLowerCase().includes(q));
      if (nd) { openNode(f.id, nd.id); return; }
      if ((f.workloads || []).some((w) => w.model.toLowerCase().includes(q))) { openFleet(f.id); return; }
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
      try {
        const hRes = await fetch(HIST_URL, { credentials: 'omit', cache: 'no-store' });
        if (hRes.ok) state.history = await hRes.json();
      } catch (_) {}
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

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
    liveBtn: '실시간 복귀',
    kpis: {
      dmetric: 'dmetric 효용 점수',
      dmetricSub: (pot) => `긴급 조치 시 ${pot.toFixed(1)} · 클릭하여 세부 보기`,
      compute: '가동 GPU / 노드',
      computeSub: (s) => `운영 ${s.gpus_active}/${s.gpus_total}${s.sparks_adhoc != null ? ` · Ad-Hoc ${s.sparks_adhoc}/${s.sparks_adhoc_total || s.sparks_adhoc}` : ''} · Dev ${s.sparks_dev}${s.m5u_dev ? '+m5u0' : ''} · M5U ${s.m5ue_active}/${s.m5ue_target}`,
      fabric: '100G RoCEv2 패브릭',
      fabricSub: (s) => `듀얼 레일 ${s.roce_100g_healthy}/${s.roce_100g_total} (${s.roce_100g_healthy * 2}/${s.roce_100g_total * 2} 포트)`,
      thermal: '열 · 전력',
      thermalSub: (s, b) => {
        const pb = s.power_breakdown;
        if (pb && pb.power_measured_kw != null) {
          return `평균 ${s.temp_avg_c.toFixed(1)}°C · 스로틀 ${s.throttled_gpus} · ~${s.power_kw.toFixed(1)}/${b} kW 추정 (계측 ${pb.power_measured_kw.toFixed(1)} kW: 스위치 ${pb.measured_switches_kw.toFixed(1)} + GPU ${pb.measured_sparks_gpu_kw.toFixed(1)})`;
        }
        return `평균 ${s.temp_avg_c.toFixed(1)}°C · 스로틀 ${s.throttled_gpus} · ${s.power_kw.toFixed(1)}/${b} kW`;
      },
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
    sidePools: { m5ue: 'M5 Ultra 클러스터 (m5u1–m5u7)', workstations: '워크스테이션 & 헬퍼', 'sparks-dev': 'Fleet 0 (개발/검증 + m5u0)' },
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
    liveBtn: 'Back to Live',
    kpis: {
      dmetric: 'dmetric utility score',
      dmetricSub: (pot) => `${pot.toFixed(1)} after urgent fix · click for D1–D5`,
      compute: 'Active Compute',
      computeSub: (s) => `Prod ${s.gpus_active}/${s.gpus_total}${s.sparks_adhoc != null ? ` · Ad-Hoc ${s.sparks_adhoc}/${s.sparks_adhoc_total || s.sparks_adhoc}` : ''} · Dev ${s.sparks_dev}${s.m5u_dev ? '+m5u0' : ''} · M5U ${s.m5ue_active}/${s.m5ue_target}`,
      fabric: '100G RoCEv2 Fabric',
      fabricSub: (s) => `Dual-rail ${s.roce_100g_healthy}/${s.roce_100g_total} (${s.roce_100g_healthy * 2}/${s.roce_100g_total * 2} ports)`,
      thermal: 'Thermal & Power',
      thermalSub: (s, b) => {
        const pb = s.power_breakdown;
        if (pb && pb.power_measured_kw != null) {
          return `Avg ${s.temp_avg_c.toFixed(1)}°C · ${s.throttled_gpus} throttled · ~${s.power_kw.toFixed(1)}/${b} kW est. wall (${pb.power_measured_kw.toFixed(1)} kW metered: ${pb.measured_switches_kw.toFixed(1)} sw + ${pb.measured_sparks_gpu_kw.toFixed(1)} GPU)`;
        }
        return `Avg ${s.temp_avg_c.toFixed(1)}°C · ${s.throttled_gpus} throttled · ${s.power_kw.toFixed(1)}/${b} kW`;
      },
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
    sidePools: { m5ue: 'M5 Ultra Cluster (m5u1–m5u7)', workstations: 'Workstations & Helpers', 'sparks-dev': 'Fleet 0 (Dev / Qual + m5u0)' },
    served: (n) => `${n.toLocaleString()} req`,
    failLoad: 'Could not load datacenter telemetry.',
  };

  const state = {
    liveData: null,
    history: { timestamps: [], nodes: {}, switches: {} },
    sourceKind: 'snapshot',
    simMode: false,
    showDims: false,
    histRange: '6h',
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
    showPlannedCables: false,
    showCableLabels: false,
    showCables: true,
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
  const swSsdBad = (sw) => {
    const bf = sw && sw.bootflash_ssd;
    if (!bf) return false;
    return String(bf.status || '').toUpperCase().includes('FAIL')
      || (bf.wear_pct != null && bf.wear_pct >= 90)
      || (bf.media_errors || 0) > 0
      || (bf.reallocated_sectors || 0) > 0;
  };

  const buildTimeSeriesChart = (title, unit, seriesList, timestamps, yMinFixed = 0, yMaxHint = null) => {
    const card = el('div', undefined, 'dc-chart-card');
    const head = el('div', undefined, 'dc-chart-head');
    head.append(el('span', title, 'dc-chart-title'));

    const cleanOf = (s) => (s.values || []).filter((v) => v !== null && v !== undefined && !Number.isNaN(v));
    const allVals = seriesList.flatMap(cleanOf);
    const curTxt = seriesList.map((s) => {
      const vals = cleanOf(s);
      const last = vals.length ? vals[vals.length - 1] : null;
      return last !== null ? `${s.prefix || ''}${last.toFixed(s.dec ?? 1)}${s.unit !== undefined ? s.unit : unit}` : '—';
    }).join('  /  ');
    head.append(el('span', curTxt, 'dc-chart-cur'));
    card.append(head);

    const s0Vals = seriesList[0] ? cleanOf(seriesList[0]) : [];
    const s1Vals = seriesList[1] ? cleanOf(seriesList[1]) : [];
    const u0 = seriesList[0] ? (seriesList[0].unit !== undefined ? seriesList[0].unit : unit) : unit;
    const u1 = seriesList[1] ? (seriesList[1].unit !== undefined ? seriesList[1].unit : unit) : unit;
    const m0 = s0Vals.length ? Math.max(...s0Vals) : 0;
    const m1 = s1Vals.length ? Math.max(...s1Vals) : 0;
    const dualAxis = seriesList.length === 2 && (u0 !== u1 || (m0 > 0 && m1 > 0 && Math.max(m0 / m1, m1 / m0) >= 5));

    const W = 440, H = 130, padL = 38, padR = dualAxis ? 38 : 12, padT = 12, padB = 22;
    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('class', 'dc-chart-svg');

    const boundsFor = (vals, minFix, maxHint) => {
      const lo = minFix !== null ? minFix : (vals.length ? Math.min(...vals) : 0);
      let hi = vals.length ? Math.max(...vals) : (maxHint || 100);
      if (maxHint !== null && hi < maxHint) hi = maxHint;
      if (hi <= lo) hi = lo + (lo === 0 ? 1 : Math.abs(lo) * 0.2 + 1);
      return { lo, hi, span: hi - lo };
    };
    const b0 = boundsFor(dualAxis ? s0Vals : allVals, yMinFixed, yMaxHint);
    const b1 = dualAxis ? boundsFor(s1Vals, 0, s1Vals.length ? Math.max(...s1Vals) * 1.15 : 10) : b0;

    // Horizontal gridlines & left (and optional right) Y-axis labels
    [0, 0.5, 1].forEach((f) => {
      const y = padT + (1 - f) * (H - padT - padB);
      const line = document.createElementNS(SVG_NS, 'line');
      line.setAttribute('x1', String(padL)); line.setAttribute('x2', String(W - padR));
      line.setAttribute('y1', y.toFixed(1)); line.setAttribute('y2', y.toFixed(1));
      line.setAttribute('stroke', '#1d2533'); line.setAttribute('stroke-width', '1');
      svg.append(line);
      const lbl = document.createElementNS(SVG_NS, 'text');
      lbl.setAttribute('x', String(padL - 5)); lbl.setAttribute('y', (y + 3).toFixed(1));
      lbl.setAttribute('text-anchor', 'end'); lbl.setAttribute('fill', dualAxis ? seriesList[0].color : '#64748b');
      lbl.setAttribute('font-size', '9'); lbl.setAttribute('font-family', 'JetBrains Mono, monospace');
      const v0 = b0.lo + f * b0.span;
      lbl.textContent = v0.toFixed(b0.hi >= 100 ? 0 : b0.hi < 10 ? 2 : 1);
      svg.append(lbl);
      if (dualAxis) {
        const rlbl = document.createElementNS(SVG_NS, 'text');
        rlbl.setAttribute('x', String(W - padR + 5)); rlbl.setAttribute('y', (y + 3).toFixed(1));
        rlbl.setAttribute('text-anchor', 'start'); rlbl.setAttribute('fill', seriesList[1].color);
        rlbl.setAttribute('font-size', '9'); rlbl.setAttribute('font-family', 'JetBrains Mono, monospace');
        const v1 = b1.lo + f * b1.span;
        rlbl.textContent = v1.toFixed(b1.hi >= 100 ? 0 : b1.hi < 10 ? 2 : 1);
        svg.append(rlbl);
      }
    });

    const nPts = Math.max(1, ...seriesList.map((s) => (s.values || []).length));
    const xFor = (i) => (nPts <= 1 ? (padL + W - padR) / 2 : padL + (i / (nPts - 1)) * (W - padL - padR));
    const yForB = (v, b) => padT + (1 - (Math.max(b.lo, Math.min(b.hi, v)) - b.lo) / b.span) * (H - padT - padB);

    seriesList.forEach((s, idx) => {
      const b = dualAxis && idx === 1 ? b1 : b0;
      const ptsArr = (s.values || []).map((v, i) => (v !== null && v !== undefined && !Number.isNaN(v) ? { i, v } : null)).filter(Boolean);
      if (!ptsArr.length) return;
      if (ptsArr.length === 1) {
        const cx = xFor(ptsArr[0].i), cy = yForB(ptsArr[0].v, b);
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
        const pts = ptsArr.map((p) => `${xFor(p.i).toFixed(1)},${yForB(p.v, b).toFixed(1)}`).join(' ');
        if (s.fill) {
          const area = document.createElementNS(SVG_NS, 'polygon');
          area.setAttribute('points', `${xFor(ptsArr[0].i).toFixed(1)},${(H - padB).toFixed(1)} ${pts} ${xFor(ptsArr[ptsArr.length - 1].i).toFixed(1)},${(H - padB).toFixed(1)}`);
          area.setAttribute('fill', s.color); area.setAttribute('opacity', '0.12');
          svg.append(area);
        }
        const poly = document.createElementNS(SVG_NS, 'polyline');
        poly.setAttribute('points', pts); poly.setAttribute('fill', 'none');
        poly.setAttribute('stroke', s.color); poly.setAttribute('stroke-width', '2');
        poly.setAttribute('stroke-linejoin', 'round');
        svg.append(poly);
        const tail = ptsArr[ptsArr.length - 1];
        const last = document.createElementNS(SVG_NS, 'circle');
        last.setAttribute('cx', xFor(tail.i).toFixed(1)); last.setAttribute('cy', yForB(tail.v, b).toFixed(1));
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
    if (dualAxis) {
      seriesList.forEach((s) => {
        const vs = cleanOf(s);
        const su = s.unit !== undefined ? s.unit : unit;
        const d = s.dec ?? 1;
        stats.append(el('span', vs.length ? `${s.prefix || ''}${Math.min(...vs).toFixed(d)}–${Math.max(...vs).toFixed(d)}${su}` : `${s.prefix || ''}—`));
      });
      stats.append(el('span', `${nPts}× (60s)`));
    } else {
      const mn = allVals.length ? Math.min(...allVals).toFixed(1) : '—';
      const mx = allVals.length ? Math.max(...allVals).toFixed(1) : '—';
      stats.append(el('span', `min ${mn}${unit}`), el('span', `max ${mx}${unit}`), el('span', `${nPts} sample${nPts === 1 ? '' : 's'} (60s cadence)`));
    }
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
  const openModels = () => {
    state.level = 'models'; state.modelId = null; state.fleetId = null; state.nodeId = null; state.switchId = null;
    renderStage(activeData());
    $('floorplan').scrollIntoView({ behavior: 'smooth', block: 'start' });
  };
  const openModel = (modelId) => {
    state.level = 'model'; state.modelId = modelId; state.fleetId = null; state.nodeId = null; state.switchId = null;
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

    const mcpKpi = makeKpi(T.kpis.mcp, `${s.resident_models_count} models`, T.kpis.mcpSub(s.resident_models_count), 100, 'info');
    mcpKpi.style.cursor = 'pointer';
    mcpKpi.title = KO ? '클릭하여 모델별 추론 통계 및 차트 보기' : 'Click for per-model inference stats & charts';
    mcpKpi.addEventListener('click', openModels);

    wrap.append(
      makeKpi(T.kpis.compute, `${s.gpus_active}/${s.gpus_total}`, T.kpis.computeSub(s), gpuPct, gpuPct < 90 ? 'warn' : ''),
      makeKpi(T.kpis.fabric, `${s.roce_100g_healthy}/${s.roce_100g_total}`, T.kpis.fabricSub(s), fabricPct, fabricPct < 100 ? 'warn' : ''),
      makeKpi(T.kpis.thermal, `${s.temp_max_c.toFixed(0)}°C max`, T.kpis.thermalSub(s, budget), (100 * s.power_kw) / budget, s.throttled_gpus > 0 ? 'warn' : 'info'),
      mcpKpi,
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

    renderFleetTelemetry(data);
  };

  const renderFleetTelemetry = (data) => {
    const fu = data.fleet_utilization;
    const inf = data.inference;
    if (!fu && !inf) return;
    let sec = $('dc-fleet-telemetry');
    if (!sec) {
      sec = document.createElement('section');
      sec.id = 'dc-fleet-telemetry';
      sec.style.cssText = 'margin:14px 0 18px;padding:14px 16px;border-radius:12px;border:1px solid var(--border,rgba(255,255,255,.1));background:var(--card,rgba(255,255,255,.03));';
      const anchor = $('dc-dmetric-panel') || $('dc-kpis');
      if (anchor && anchor.parentNode) anchor.parentNode.insertBefore(sec, anchor.nextSibling);
      else return;
    }
    sec.replaceChildren();
    const hdr = el('div');
    hdr.style.cssText = 'display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:10px;';
    const leftHdr = el('div');
    leftHdr.style.cssText = 'display:flex;flex-wrap:wrap;align-items:center;gap:8px;';
    const title = el('div', KO ? '실시간 클러스터 이용률 · 처리량 · 이력 차트' : 'Live Cluster Utilization · Throughput · Historical Trends');
    title.style.cssText = 'font-weight:700;font-size:13px;letter-spacing:.02em;';
    leftHdr.append(title);
    const activeWls = (inf && Array.isArray(inf.active_workloads)) ? inf.active_workloads : [];
    activeWls.forEach((wl) => {
      leftHdr.append(el('span', wl, 'dc-wl-pill'));
    });
    const rightHdr = el('div');
    rightHdr.style.cssText = 'display:flex;flex-wrap:wrap;align-items:center;gap:8px;';
    const rangeTabs = el('div', undefined, 'dc-tabs dc-range-tabs');
    [['1h', 60], ['6h', 360], ['24h', 1440]].forEach(([rk]) => {
      const b = el('button', rk, 'dc-tab' + (state.histRange === rk ? ' active' : ''));
      b.type = 'button';
      b.addEventListener('click', () => { state.histRange = rk; renderFleetTelemetry(activeData()); });
      rangeTabs.append(b);
    });
    const govLink = document.createElement('a');
    govLink.href = 'https://github.com/sparkpipe/datacenter/blob/main/operations/MODEL_GOVERNANCE.md';
    govLink.target = '_blank';
    govLink.rel = 'noopener';
    govLink.textContent = KO ? '거버넌스 ↗' : 'Governance ↗';
    govLink.style.cssText = 'font-size:11px;color:var(--info,#60a5fa);text-decoration:none;';
    rightHdr.append(rangeTabs, govLink);
    hdr.append(leftHdr, rightHdr);
    sec.append(hdr);

    // Prominent 2-chart top strip: (1) GPU Util % & Power kW, (2) Throughput Tok/sec (Decode + Prefill)
    const hist = state.history || {};
    const allTs = Array.isArray(hist.timestamps) ? hist.timestamps : [];
    const maxPts = state.histRange === '1h' ? 60 : state.histRange === '24h' ? 1440 : 360;
    const sliceStart = Math.max(0, allTs.length - maxPts);
    const tsSlice = allTs.slice(sliceStart);
    const cl = hist.cluster || {};
    const fa = hist.fleet_agg || {};
    const sliceSeries = (arr) => (Array.isArray(arr) ? arr.slice(Math.max(0, arr.length - tsSlice.length)) : []);
    const gpuSeries = sliceSeries(cl.gpu_util_pct && cl.gpu_util_pct.length ? cl.gpu_util_pct : fa.gpu_avg);
    const pwrSeries = sliceSeries(cl.power_kw && cl.power_kw.length ? cl.power_kw : fa.power_kw);
    const decSeries = sliceSeries(cl.decode_tok_s && cl.decode_tok_s.length ? cl.decode_tok_s : fa.decode_tok_s);
    const preSeries = sliceSeries(cl.prefill_tok_s && cl.prefill_tok_s.length ? cl.prefill_tok_s : fa.prefill_tok_s);

    const chartStrip = el('div', undefined, 'dc-overview-charts');
    if (tsSlice.length) {
      const c1 = buildTimeSeriesChart(
        KO ? `클러스터 GPU 사용률 (%) & 전력 (kW) · ${tsSlice.length}pt` : `Cluster GPU Util (%) & Power (kW) · ${tsSlice.length}pt`,
        '%',
        [
          { label: 'GPU%', values: gpuSeries.length ? gpuSeries : [fu && fu.gpu_util_avg_pct != null ? fu.gpu_util_avg_pct : 0], color: '#38bdf8', fill: true, unit: '%', dec: 1 },
          { label: 'kW', values: pwrSeries.length ? pwrSeries : [fu && fu.power_dc_wall_kw != null ? fu.power_dc_wall_kw : (fu && fu.power_kw != null ? fu.power_kw : 0)], color: '#f59e0b', fill: false, unit: ' kW', dec: 1, yMinFixed: 0 },
        ],
        tsSlice,
        0,
        100
      );
      const c2 = buildTimeSeriesChart(
        KO ? `클러스터 추론 처리량 (Tok/sec) · ${tsSlice.length}pt` : `Cluster Throughput (Tok/sec) · ${tsSlice.length}pt`,
        ' tok/s',
        [
          { label: 'Decode', values: decSeries.length ? decSeries : [inf && inf.decode_tok_s != null ? inf.decode_tok_s : 0], color: '#22c55e', fill: true, unit: ' dec', dec: 1 },
          { label: 'Prefill', values: preSeries.length ? preSeries : [inf && inf.prefill_tok_s != null ? inf.prefill_tok_s : 0], color: '#a78bfa', fill: false, unit: ' pre', dec: 0, yMinFixed: 0 },
        ],
        tsSlice,
        0,
        20
      );
      chartStrip.append(c1, c2);
      sec.append(chartStrip);
    }

    const grid = el('div');
    grid.style.cssText = 'display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px;margin-bottom:12px;';
    const addTile = (lbl, val, sub) => {
      const c = el('div');
      c.style.cssText = 'padding:9px 11px;border-radius:8px;background:rgba(255,255,255,.035);border:1px solid rgba(255,255,255,.07);';
      const l = el('div', lbl); l.style.cssText = 'font-size:10px;opacity:.7;text-transform:uppercase;letter-spacing:.04em;';
      const v = el('div', val); v.style.cssText = 'font-size:17px;font-weight:700;margin:2px 0;';
      const sb = el('div', sub); sb.style.cssText = 'font-size:11px;opacity:.75;';
      c.append(l, v, sb);
      grid.append(c);
    };
    const swb = (fu && fu.switch_bw) || {};
    if (fu) {
      const pwrSub = fu.power_est_wall_kw != null
        ? `~${fu.power_est_wall_kw.toFixed(1)} kW est. wall (${fu.power_kw != null ? fu.power_kw.toFixed(1) : '—'} GPU-rail)`
        : `${fu.power_kw != null ? fu.power_kw.toFixed(2) + ' kW GPU-rail' : '—'}`;
      addTile(
        KO ? '80-Spark 평균 온도 / 전력' : '80-Spark Temp & Power',
        fu.temp_avg_c != null ? `${fu.temp_avg_c.toFixed(1)}°C avg` : '—',
        `${fu.temp_min_c ?? '—'}–${fu.temp_max_c ?? '—'}°C · ${pwrSub} (${fu.sparks_reachable}/${fu.sparks_total})`
      );
      addTile(
        KO ? '80-Spark GPU / CPU 사용률' : '80-Spark GPU / CPU Util',
        `${fu.gpu_util_avg_pct != null ? fu.gpu_util_avg_pct.toFixed(1) + '%' : '—'} GPU`,
        `max ${fu.gpu_util_max_pct != null ? fu.gpu_util_max_pct.toFixed(0) + '%' : '—'} · CPU ${fu.cpu_util_avg_pct != null ? fu.cpu_util_avg_pct.toFixed(1) + '%' : '—'} avg (max ${fu.cpu_util_max_pct != null ? fu.cpu_util_max_pct.toFixed(0) + '%' : '—'})`
      );
      addTile(
        KO ? '스위치 100G RoCE 대역폭' : 'Switch 100G RoCE BW',
        `${(swb.roce_100g_total_gbps || 0).toFixed(1)} Gbps`,
        `RX ${(swb.roce_100g_rx_gbps || 0).toFixed(1)}G / TX ${(swb.roce_100g_tx_gbps || 0).toFixed(1)}G (${swb.switches_reporting || 0} switches)`
      );
      addTile(
        KO ? '10G LAN 패브릭 대역폭' : '10G LAN Fabric BW',
        `${(swb.mgmt_10g_total_gbps || 0).toFixed(2)} Gbps`,
        `RX ${(swb.mgmt_10g_rx_gbps || 0).toFixed(2)}G / TX ${(swb.mgmt_10g_tx_gbps || 0).toFixed(2)}G · Host NIC ${((fu.host_nic_rx_gbps || 0) + (fu.host_nic_tx_gbps || 0)).toFixed(1)}G`
      );
    }
    if (inf) {
      addTile(
        KO ? 'Prefill 속도' : 'Prefill Throughput',
        `${(inf.prefill_tok_s || 0).toFixed(0)} tok/s`,
        `${(inf.prefill_tokens_recent || 0).toLocaleString()} prefill toks · TTFT ${inf.avg_ttft_ms != null ? (inf.avg_ttft_ms / 1000).toFixed(2) + 's' : '—'}`
      );
      addTile(
        KO ? '실시간 총 처리량 (Tok/sec)' : 'Live Throughput (Tok/sec)',
        `${((inf.tok_per_sec_total != null ? inf.tok_per_sec_total : ((inf.decode_tok_s || 0) + (inf.prefill_tok_s || 0)))).toFixed(1)} tok/s`,
        `dec ${(inf.decode_tok_s || 0).toFixed(1)} · pre ${(inf.prefill_tok_s || 0).toFixed(0)} · ${inf.served_total || 0} req (${inf.live_requests_total || 0} live)`
      );
      addTile(
        KO ? 'KV 캐시 적중률' : 'KV Cache Hit / Miss',
        inf.kv_hit_rate_pct != null ? `${inf.kv_hit_rate_pct.toFixed(1)}% hit` : '—',
        `${(inf.kv_hits || 0).toLocaleString()} hit / ${(inf.kv_misses || 0).toLocaleString()} miss · fill ${(inf.kv_fill_pct || 0).toFixed(1)}%`
      );
      addTile(
        KO ? '추측 디코딩 (draftd)' : 'Speculative Decode (draftd)',
        inf.spec_accept_rate_pct != null ? `${inf.spec_accept_rate_pct.toFixed(1)}% accept` : '—',
        `${(inf.spec_accepted_tokens || 0).toLocaleString()}/${(inf.spec_draft_tokens || 0).toLocaleString()} drafts · ${inf.draftd_active || 0} active`
      );
    }
    sec.append(grid);

    if (fu && Array.isArray(fu.per_fleet) && fu.per_fleet.length) {
      const tblWrap = el('div');
      tblWrap.style.cssText = 'overflow-x:auto;';
      const tbl = document.createElement('table');
      tbl.style.cssText = 'width:100%;border-collapse:collapse;font-size:11.5px;';
      const thead = document.createElement('thead');
      const hr = document.createElement('tr');
      (KO
        ? ['플릿', '모델 / 워크로드', '노드', 'GPU% (평균/최고)', 'Tok/s', 'RAIS v1.2', '활성 요청', '온도 / 전력', '100G']
        : ['Fleet', 'Model / Workload', 'Nodes', 'GPU% (avg/max)', 'Tok/s', 'RAIS v1.2', 'Live Req', 'Temp / Power', '100G']
      ).forEach((h) => {
        const th = el('th', h);
        th.style.cssText = 'text-align:left;padding:5px 8px;border-bottom:1px solid rgba(255,255,255,.12);opacity:.75;font-weight:600;';
        hr.append(th);
      });
      thead.append(hr);
      tbl.append(thead);
      const tbody = document.createElement('tbody');
      fu.per_fleet.forEach((pf) => {
        const tr = document.createElement('tr');
        tr.style.cursor = 'pointer';
        tr.addEventListener('mouseenter', () => { tr.style.background = 'rgba(56,189,248,.08)'; });
        tr.addEventListener('mouseleave', () => { tr.style.background = ''; });
        tr.addEventListener('click', () => openFleet(pf.id));
        [
          pf.name,
          pf.model,
          `${pf.reachable}/${pf.nodes}`,
          pf.avg_gpu_pct != null ? `${pf.avg_gpu_pct.toFixed(1)}% / ${pf.max_gpu_pct.toFixed(0)}%` : '—',
          pf.tok_s > 0 ? `${pf.tok_s.toFixed(1)}` : '0.0',
          pf.rais_v12 != null ? `${pf.rais_v12.toFixed(2)}` : '—',
          pf.live_requests ? String(pf.live_requests) : '0',
          `${pf.avg_temp_c != null ? pf.avg_temp_c.toFixed(1) + '°C' : '—'} / ${pf.power_kw != null ? pf.power_kw.toFixed(2) + ' kW' : '—'}`,
          `${pf.roce_up}/${pf.nodes}`,
        ].forEach((val) => {
          const td = el('td', val);
          td.style.cssText = 'padding:5px 8px;border-bottom:1px solid rgba(255,255,255,.06);';
          tr.append(td);
        });
        tbody.append(tr);
      });
      tbl.append(tbody);
      tblWrap.append(tbl);
      sec.append(tblWrap);
    }
  };

  const renderActions = (data) => {
    const actions = (data.actions || []).filter((a) => a.severity !== 'planned');
    const sec = $('actions');
    if (sec) sec.hidden = actions.length === 0;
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

    // Defensive client-side grouping: ALWAYS merge individual switch-psu-* cards into ONE compact watchlist card
    const psuSingles = [];
    const groupedActions = [];
    actions.forEach((a) => {
      if (a.id && a.id.startsWith('switch-psu-') && a.id !== 'switch-psu-non-redundant') {
        const swId = a.switch_id || a.id.replace('switch-psu-', '');
        psuSingles.push({ id: swId, psu_status: a.title.match(/\(([^)]+)\)/)?.[1] || '1/2 OK' });
      } else {
        groupedActions.push(a);
      }
    });
    if (psuSingles.length && !groupedActions.some((a) => a.id === 'switch-psu-non-redundant')) {
      groupedActions.push({
        id: 'switch-psu-non-redundant',
        severity: 'watchlist',
        title: KO ? `비이중화 스위치 전원 (${psuSingles.length}대 · 1/2 PSU)` : `Non-redundant switch power (${psuSingles.length} switch${psuSingles.length !== 1 ? 'es' : ''} on 1/2 PSU)`,
        impact: `${psuSingles.length} switch${psuSingles.length !== 1 ? 'es' : ''}`,
        dmetric_delta: '+0.0',
        switch_id: psuSingles[0].id,
        switches: psuSingles,
        location: `Dual-PSU switches · ${psuSingles.map((x) => x.id).join(', ')}`,
        summary: KO ? `단일 PSU로 동작 중 (AC 이중화 없음): ${psuSingles.map((x) => `${x.id} (${x.psu_status})`).join(', ')}` : `Single active PSU (no AC redundancy) on: ${psuSingles.map((x) => `${x.id} (${x.psu_status})`).join(', ')}.`,
        next_step: KO ? '다음 방문 시 표시된 스위치의 PSU 2 전원 케이블과 PDU 콘센트를 점검하세요.' : 'Check PSU 2 power cord seating and rack PDU outlets on listed switches during next DC visit.',
      });
    }
    const list = state.actionFilter === 'all' ? groupedActions : groupedActions.filter((a) => a.severity === state.actionFilter);
    cnt.textContent = urgentCount > 0 ? `${urgentCount} ${T.sev.urgent} · ${groupedActions.length}` : String(groupedActions.length);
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
      card.append(top, el('div', a.title, 'dc-action-title'), el('div', a.location || '', 'dc-action-loc'));
      if (Array.isArray(a.switches) && a.switches.length) {
        const chipRow = el('div', undefined, 'dc-sw-chips');
        a.switches.forEach((sw) => {
          const sb = el('button', `${sw.id} · ${sw.psu_status || '1/2'}`, 'dc-sw-chip');
          sb.type = 'button';
          sb.addEventListener('click', (ev) => { ev.stopPropagation(); openSwitch(sw.id, null); });
          chipRow.append(sb);
        });
        card.append(chipRow);
      }
      card.append(el('p', a.summary, 'dc-action-desc'), el('div', `${T.nextStep} ${a.next_step}`, 'dc-action-next'));
      card.addEventListener('click', () => {
        if (a.switch_id) openSwitch(a.switch_id, null);
        else if (a.fleet_id && a.node_id) openNode(a.fleet_id, a.node_id);
        else if (a.fleet_id) openFleet(a.fleet_id);
      });
      grid.append(card);
    });
  };

  const renderSchedulerPanel = (data) => {
    const sched = data.scheduler;
    const mcpSec = $('mcp');
    if (!mcpSec) return;
    let panel = $('dc-scheduler-panel');
    if (!sched) {
      if (panel) panel.remove();
      return;
    }
    if (!panel) {
      panel = document.createElement('div');
      panel.id = 'dc-scheduler-panel';
      panel.style.cssText = 'margin:0 0 14px;padding:12px 14px;border-radius:10px;border:1px solid var(--border,rgba(255,255,255,.1));background:var(--card,rgba(255,255,255,.03));';
      const strip = $('dc-mcp-strip');
      mcpSec.insertBefore(panel, strip);
    }
    panel.replaceChildren();
    const dynSlices = (sched.slices || []).filter((s) => !s.static_pinned);
    const queues = sched.queues || {};
    const qKeys = Object.keys(queues);
    const totQueued = qKeys.reduce((acc, k) => acc + (queues[k].interactive || 0) + (queues[k].batch || 0), 0);

    const head = el('div');
    head.style.cssText = 'display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;';
    const title = el('div', KO ? '동적 플릿 스케줄러 (큐 · 슬라이스 · 컴퓨트 리스)' : 'Dynamic Fleet Scheduler (Queues · Slices · Compute Leases)');
    title.style.cssText = 'font-weight:700;font-size:12.5px;';
    const chips = el('div');
    chips.style.cssText = 'display:flex;flex-wrap:wrap;gap:6px;align-items:center;';
    chips.append(
      el('span', `${(sched.resident || []).length} resident`, 'dc-badge healthy'),
      el('span', `${totQueued} queued`, `dc-chip${totQueued > 0 ? ' degraded' : ''}`),
      el('span', `${sched.total_swaps || 0} swaps (${(sched.total_swap_seconds || 0).toFixed(0)}s)`, 'dc-chip'),
      el('span', `${(sched.total_requests_served || 0).toLocaleString()} served`, 'dc-chip')
    );
    head.append(title, chips);
    panel.append(head);

    if (dynSlices.length) {
      const sRow = el('div');
      sRow.style.cssText = 'display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px;';
      dynSlices.forEach((sl) => {
        const box = el('div');
        const stCls = sl.state === 'ACTIVE' ? 'healthy' : sl.state === 'LEASED' ? 'm5' : sl.state === 'LOADING' || sl.state === 'DRAINING' ? 'degraded' : 'empty';
        box.style.cssText = 'padding:8px 10px;border-radius:8px;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);display:flex;flex-direction:column;gap:4px;';
        const top = el('div');
        top.style.cssText = 'display:flex;justify-content:space-between;align-items:center;gap:6px;';
        top.append(el('span', `${sl.slice_id} (TP${sl.tp})`, 'dc-coord'), el('span', sl.state, `dc-badge ${stCls}`));
        const desc = sl.state === 'LEASED'
          ? `Lease: ${sl.lease_owner || 'kllm'} (${sl.lease_id || 'active'})`
          : sl.model_id
            ? `${sl.model_id} · ${sl.live_requests || 0} live · dwell ${Math.round(sl.dwell_remaining_s || 0)}s`
            : (KO ? '대기 중 (온디맨드 스왑 준비)' : 'IDLE · Ready for on-demand swap');
        const sub = el('div', desc);
        sub.style.cssText = 'font-size:11px;opacity:.82;';
        box.append(top, sub);
        sRow.append(box);
      });
      panel.append(sRow);
    }

    if (qKeys.length) {
      const qBar = el('div');
      qBar.style.cssText = 'margin-top:8px;display:flex;flex-wrap:wrap;gap:6px;';
      qKeys.forEach((mid) => {
        const q = queues[mid];
        qBar.append(el('span', `${mid}: ${q.interactive || 0} int / ${q.batch || 0} batch (wait ${q.oldest_wait_s || 0}s)`, 'dc-chip degraded'));
      });
      panel.append(qBar);
    }
  };

  const renderMcp = (data) => {
    renderSchedulerPanel(data);
    const wrap = $('dc-mcp-strip');
    wrap.replaceChildren();
    (data.mcp_endpoints || []).forEach((ep) => {
      const card = el('article', undefined, 'dc-mcp-card' + (ep.status === 'degraded' ? ' degraded' : ''));
      const head = el('div', undefined, 'dc-mcp-head');
      const fl = ep.id === 'all' ? null : (data.fleets || []).find((f) => f.id === ep.fleet_id || f.mcp_endpoint === ep.id);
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
      const inSw = state.level === 'switches' || state.level === 'switch';
      const inMod = state.level === 'models' || state.level === 'model';
      const bF = el('button', T.floorplan, 'dc-tab' + (!inSw && !inMod ? ' active' : ''));
      bF.type = 'button'; bF.addEventListener('click', openFloor);
      const bS = el('button', T.swFloorplan, 'dc-tab' + (inSw ? ' active' : ''));
      bS.type = 'button'; bS.addEventListener('click', openSwitchMap);
      const bM = el('button', KO ? '모델 · 추론 통계' : 'Models & Inference', 'dc-tab' + (inMod ? ' active' : ''));
      bM.type = 'button'; bM.addEventListener('click', openModels);
      modeTabs.append(bF, bS, bM);
    }

    const leg = $('dc-legend');
    leg.replaceChildren();

    if (state.level === 'switches') {
      [['#38bdf8', '100G Inter-Switch'], ['#f59e0b', '1G Out-of-Band mgmt0'], ['#22c55e', '1G WAN / Control LAN']].forEach(([col, txt]) => {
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

    if (state.level === 'models') {
      crumbs.append(el('span', '›', 'dc-crumb-sep'));
      const bm = el('button', KO ? '모델 · 추론 통계' : 'Models & Inference', 'dc-crumb current');
      bm.type = 'button'; crumbs.append(bm);
      return;
    }

    if (state.level === 'model') {
      crumbs.append(el('span', '›', 'dc-crumb-sep'));
      const bAll = el('button', KO ? '모델 · 추론 통계' : 'Models & Inference', 'dc-crumb');
      bAll.type = 'button'; bAll.addEventListener('click', openModels);
      crumbs.append(bAll, el('span', '›', 'dc-crumb-sep'));
      const bm = el('button', state.modelId || 'Model', 'dc-crumb current');
      bm.type = 'button'; crumbs.append(bm);
      return;
    }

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
        const podSwitches = switches.filter((sw) => {
          if (sw.aisle === 'corridor') return false;
          if ((sw.aisle === 0 || sw.aisle === 1) && typeof sw.table === 'number') {
            return sw.aisle === aisle && sw.table === tbl;
          }
          const loc = switchPhysicalLoc(sw);
          return loc && loc.aisle === aisle && loc.table === tbl;
        });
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

        // MIDDLE: ONLY real switches physically located under this table,
        // laid out in the exact 6 physical subsections: Col 4 (Odd/Top) & Col 3 (Even/Bottom) × Left / Center / Right!
        if (podSwitches.length) {
          const zoneOf = (sw) => {
            if (typeof sw.zone === 'number' && sw.zone >= 0 && sw.zone <= 2) return sw.zone;
            if (typeof sw.pos_along_table === 'number') {
              return sw.pos_along_table < 0.34 ? 0 : sw.pos_along_table > 0.66 ? 2 : 1;
            }
            return switchPhysicalLoc(sw).halfIdx === 0 ? 0 : 2;
          };
          const rowOf = (sw) => {
            if (sw.depth_side === 'odd') return 0;
            if (sw.depth_side === 'even') return 1;
            return switchPhysicalLoc(sw).isOdd ? 0 : 1;
          };
          const grid = [[[], [], []], [[], [], []]]; // [0=Odd/Col4, 1=Even/Col3][0=L, 1=C, 2=R]
          podSwitches.forEach((sw) => grid[rowOf(sw)][zoneOf(sw)].push(sw));
          grid.forEach((r) => r.forEach((grp) => grp.sort((a, b) => (a.stack_order ?? 9) - (b.stack_order ?? 9))));

          const bay = el('div', undefined, 'dc-sw-bay');
          bay.style.gridTemplateColumns = '1fr 1fr 1fr';
          bay.style.gridTemplateRows = 'auto auto';
          bay.style.gap = '4px';
          const rowTag = aisle === 0 ? ['Col 4', 'Col 3'] : ['Col 1', 'Col 2'];
          const zTag = ['L', 'C', 'R'];
          for (let r = 0; r < 2; r++) {
            for (let z = 0; z < 3; z++) {
              const slot = el('div', undefined, 'dc-sw-slot');
              slot.style.flexDirection = 'column';
              slot.style.alignItems = z === 0 ? 'flex-start' : z === 2 ? 'flex-end' : 'center';
              slot.style.justifyContent = 'center';
              slot.style.minHeight = '24px';
              slot.style.padding = '2px 3px';
              slot.style.border = '1px dashed rgba(148,163,184,0.14)';
              slot.style.borderRadius = '3px';
              const grp = grid[r][z];
              if (grp.length) {
                grp.forEach((sw) => {
                  const ssdWarn = swSsdBad(sw);
                  const p = el('button', undefined, `dc-sw-pill ${ssdWarn ? 'degraded' : (sw.status || 'unconnected')}`);
                  p.type = 'button';
                  const pt = sw.status !== 'unconnected' ? ` ${sw.ports_up}/${sw.ports_total}` : '';
                  p.append(el('i', '', 'dc-sw-dot'), el('span', `${sw.id}${pt}${ssdWarn ? ' !SSD' : ''}`));
                  p.title = `${sw.id} (${sw.model}) · ${sw.physical_pos || sw.under_coord} · BW ${fmtBw(sw.bw_rx_mbps, sw.bw_tx_mbps)}${ssdWarn ? ` · BOOTFLASH SSD ${sw.bootflash_ssd.status || 'WARN'} (${sw.bootflash_ssd.wear_pct}% wear)` : ''} — click for connector faceplate`;
                  p.addEventListener('click', (e) => { e.stopPropagation(); openSwitch(sw.id, null); });
                  slot.append(p);
                });
              } else {
                const emptyLbl = el('span', `${rowTag[r]} ${zTag[z]}`);
                emptyLbl.style.font = '600 8px/1 var(--mono)';
                emptyLbl.style.color = 'rgba(100,116,139,0.45)';
                slot.append(emptyLbl);
              }
              bay.append(slot);
            }
          }
          pod.append(bay);
        }

        // BOTTOM (Even Side): 11 Pi-Triads + Fleet labels
        const evenLabels = el('div', undefined, 'dc-side-labels');
        evenLabels.append(makeFleetPill(fEv1, cEv1), makeFleetPill(fEv2, cEv2));
        pod.append(renderPiTriadRow(buildSideBays(fEv1, fEv2), 'l1'), evenLabels);

        row.append(pod);
      }
      block.append(row);

      // Physically render Left-Side Overflow 9232C Ad-Hoc Pool (cisco1b · 29 live Sparks + 1 open port) inside Aisle 1
      if (aisle === 1) {
        const ovFleet = (data.fleets || []).find((f) => f.id === 'adhoc-overflow' || f.pool === 'sparks-adhoc-overflow');
        const ovSw = switches.find((s) => s.id === 'cisco1b');
        if (ovFleet && (ovFleet.nodes || []).length) {
          const ovCard = el('section', undefined, 'dc-pod-card' + (ovFleet.status === 'degraded' ? ' has-issue' : ''));
          ovCard.style.marginTop = '10px';
          ovCard.style.padding = '10px 12px';

          const ovHead = el('div');
          ovHead.style.cssText = 'display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;';
          const ovLeft = el('div');
          ovLeft.style.cssText = 'display:flex;flex-wrap:wrap;align-items:center;gap:8px;';
          const ovTitle = el('span', KO ? 'Aisle 1 (좌측) · Overflow 9232C Ad-Hoc 풀' : 'Aisle 1 (Left Side) · Overflow 9232C Ad-Hoc Pool');
          ovTitle.style.cssText = 'font-weight:700;font-size:12.5px;';
          ovLeft.append(ovTitle);
          if (ovSw) {
            const swPill = el('button', undefined, `dc-sw-pill ${ovSw.status || 'connected'}`);
            swPill.type = 'button';
            swPill.append(el('i', '', 'dc-sw-dot'), el('span', `cisco1b ${ovSw.ports_up}/${ovSw.ports_total} UP`));
            swPill.title = `${ovSw.id} (${ovSw.model}) · ${ovSw.physical_pos || 'Left-Side Overflow 9232C'} — click for faceplate`;
            swPill.addEventListener('click', (e) => { e.stopPropagation(); openSwitch('cisco1b', null); });
            ovLeft.append(swPill);
          }
          ovLeft.append(
            el('span', `${ovFleet.gpus_active}/${ovFleet.gpus_total} ${T.status[ovFleet.status] || ovFleet.status}`, `dc-badge ${ovFleet.status}`),
            el('span', `100G ${ovFleet.roce_healthy}/${ovFleet.roce_total}`, 'dc-chip'),
            ovFleet.temp_min_c != null ? el('span', `${ovFleet.temp_min_c}–${ovFleet.temp_max_c}°C`, 'dc-chip') : el('span', '', 'dc-chip'),
            ovFleet.power_kw != null ? el('span', `${ovFleet.power_kw.toFixed(2)} kW`, 'dc-chip') : el('span', '', 'dc-chip')
          );
          const ovBtn = el('button', KO ? '전체 29대 상세 →' : `All ${ovFleet.gpus_total} nodes ▸`, 'dc-btn');
          ovBtn.type = 'button';
          ovBtn.addEventListener('click', () => openFleet(ovFleet.id));
          ovHead.append(ovLeft, ovBtn);
          ovCard.append(ovHead);

          const ovGrid = el('div');
          ovGrid.style.cssText = 'display:grid;grid-template-columns:repeat(auto-fill,minmax(72px,1fr));gap:5px;';
          (ovFleet.nodes || []).forEach((n) => {
            const c = nodeColorClass(n, state.metric, false);
            const cls = ['dc-triad-slot'];
            if (c) cls.push(c);
            const btn = el('button', undefined, cls.join(' '));
            btn.type = 'button';
            btn.style.cssText = 'width:100%;height:auto;min-height:36px;padding:4px 5px;border-radius:6px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:1px;';
            const idSpan = el('span', shortNode(n.id));
            idSpan.style.cssText = 'font:700 10.5px/1.1 var(--mono);';
            const tSpan = el('span', n.temp_c != null ? `${n.temp_c}°` : '—', 'dc-triad-sub');
            tSpan.style.cssText = 'font:600 9px/1.1 var(--mono);opacity:.88;';
            const roleShort = (n.role || '').replace('deepseek-v4.1-flash', 'dsv41').replace('ling-3.0-flash-fin', 'ling-fin').replace('ling-3.0-flash', 'ling3').replace('ling-3.2-air', 'ling32').replace('qwen3.8-27b-fp8', 'q27-fp8').replace('qwen3.8-27b-bf16', 'q27-bf16').replace('daisyrose-27b-fp8', 'daisy27').replace('muse-glimmer-30b', 'glimmer').replace('gemma-4-26b-a4b', 'gemma4').replace('raon-1-nano + q27-fp8', 'raon+q27').replace('raon-1-mini', 'raon-m').replace('idle / spare (TP1 ready)', 'spare').split(' (')[0];
            const rSpan = el('span', roleShort.slice(0, 10));
            rSpan.style.cssText = 'font:500 8px/1 var(--mono);opacity:.78;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%;';
            btn.append(idSpan, tSpan, rSpan);
            btn.title = `${n.id} · ${n.role} · ${n.status} · ${n.temp_c ?? '—'}°C · ${n.power_w ? n.power_w + 'W' : '—'} · 100G ${n.link_100g} — click for single-node charts`;
            btn.addEventListener('click', (e) => { e.stopPropagation(); openNode(ovFleet.id, n.id); });
            ovGrid.append(btn);
          });
          // Show the 30th open overflow switch port so 29/30 physical capacity is visually clear
          const openBtn = el('div', undefined, 'dc-triad-slot empty');
          openBtn.style.cssText = 'width:100%;min-height:36px;padding:4px 5px;border-radius:6px;display:flex;flex-direction:column;align-items:center;justify-content:center;opacity:.5;border:1px dashed rgba(148,163,184,.35);';
          openBtn.title = 'cisco1b Eth1/32 · Open overflow Spark slot (#30)';
          const opId = el('span', '#30'); opId.style.cssText = 'font:600 9.5px/1.1 var(--mono);';
          const opSub = el('span', 'open'); opSub.style.cssText = 'font:500 8px/1 var(--mono);opacity:.75;';
          openBtn.append(opId, opSub);
          ovGrid.append(openBtn);

          ovCard.append(ovGrid);
          ovCard.append(el('div', KO ? 'cisco1b (좌측 9232C) ↔ 듀얼 100G 스파인 업링크 (cisco18 Eth1/1 · cisco15 Eth1/4) · 클릭하여 개별 Spark 시계열 차트 보기' : 'Connected via cisco1b (Left-Side 9232C) ↔ dual 100G spine uplinks (cisco18 Eth1/1 · cisco15 Eth1/4) · Click any Spark for 4 live charts', 'dc-l2-sub'));
          block.append(ovCard);
        }
      }

      floor.append(block);

      // Physically render the Center Corridor (Perpendicular Spine Pair + Spine-Attached Ad-Hoc Sparks + 48p OOB) BETWEEN Aisle 0 and Aisle 1
      if (aisle === 0) {
        const coreSwitches = switches
          .filter((sw) => !switchPhysicalLoc(sw) || sw.aisle === 'corridor')
          .sort((a, b) => (a.corridor_x ?? 1) - (b.corridor_x ?? 1) || (a.stack_order ?? 9) - (b.stack_order ?? 9));
        const spineFleet = (data.fleets || []).find((f) => f.id === 'adhoc-spine' || f.pool === 'sparks-adhoc-spine');
        if (coreSwitches.length || spineFleet) {
          const sb = el('div', undefined, 'dc-spine-bar');
          sb.append(el('span', `${T.swSpine} · Perpendicular 9232C Spine Pair + 2× Spine Ad-Hoc Sparks + 48p OOB @ Table 2–3 Midpoint`, 'dc-spine-title'));
          const sl = el('div', undefined, 'dc-spine-list');
          coreSwitches.forEach((sw) => {
            const p = el('button', undefined, `dc-sw-pill ${sw.status || 'unconnected'}`);
            p.type = 'button';
            const pt = sw.status !== 'unconnected' ? ` ${sw.ports_up}/${sw.ports_total} UP` : ' staged';
            p.append(el('i', '', 'dc-sw-dot'), el('span', `${sw.id} (${(sw.model || '').replace('Nexus ', '')} ·${pt})`));
            p.title = `${sw.id} · ${sw.physical_pos || 'Center Corridor'} · BW ${fmtBw(sw.bw_rx_mbps, sw.bw_tx_mbps)}`;
            p.addEventListener('click', () => openSwitch(sw.id, null));
            sl.append(p);
          });
          if (spineFleet && (spineFleet.nodes || []).length) {
            const spGroup = el('button', undefined, `dc-fleet-pill${spineFleet.status === 'degraded' ? ' degraded' : ''}`);
            spGroup.type = 'button';
            spGroup.style.cssText = 'padding:4px 9px;font-size:11px;display:inline-flex;align-items:center;gap:6px;';
            spGroup.append(el('span', KO ? '스파인 Ad-Hoc' : 'Spine Ad-Hoc'), el('span', `${spineFleet.gpus_active}/${spineFleet.gpus_total}`, 'dc-coord'));
            spGroup.title = 'Click for Spine-Attached Ad-Hoc Sparks fleet table';
            spGroup.addEventListener('click', () => openFleet(spineFleet.id));
            sl.append(spGroup);
            (spineFleet.nodes || []).forEach((n) => {
              const c = nodeColorClass(n, state.metric, false);
              const np = el('button', undefined, `dc-triad-slot${c ? ' ' + c : ''}`);
              np.type = 'button';
              np.style.cssText = 'width:auto;height:auto;padding:4px 9px;border-radius:6px;display:inline-flex;align-items:center;gap:6px;font:700 11px/1.1 var(--mono);';
              const modelTag = (n.role || '').split(' (')[0];
              np.append(
                el('span', n.id),
                el('span', `${n.temp_c != null ? n.temp_c + '°C' : '—'} · ${modelTag}`, 'dc-triad-sub')
              );
              np.title = `${n.id} · ${n.role} · ${n.status} · ${n.temp_c ?? '—'}°C · 100G ${n.link_100g} — click for single-node charts`;
              np.addEventListener('click', () => openNode(spineFleet.id, n.id));
              sl.append(np);
            });
          }
          sb.append(sl);
          floor.append(sb);
        }
      }
    });

    // Non-aisle pools (M5 Ultra, Workstations, Fleet 0 Dev)
    const side = el('div', undefined, 'dc-side-pools');
    const devFleet = (data.fleets || []).find((f) => f.pool === 'sparks-dev');
    const m5Fleet = (data.fleets || []).find((f) => f.pool === 'm5ue');
    const wsPool = (data.pools || []).find((p) => p.id === 'workstations');
    const m5Pool = (data.pools || []).find((p) => p.id === 'm5ue');
    const allHelpers = (data.fleets || []).flatMap((f) => (f.helper_nodes || []).map((n) => ({ fleet: f, node: n })));

    const makeSideCard = (title, badgeTxt, badgeCls, nodes, sub, onFleetClick, onNodeClick, labeledPills = false) => {
      const c = el('article', undefined, 'dc-side-pool');
      const h = el('div', undefined, 'dc-side-pool-head');
      h.append(el('h3', title), el('span', badgeTxt, `dc-badge ${badgeCls}`));
      c.append(h);
      if (nodes && nodes.length) {
        if (labeledPills) {
          const grid = el('div');
          grid.style.cssText = 'display:grid;grid-template-columns:repeat(auto-fill,minmax(62px,1fr));gap:5px;margin:6px 0;';
          nodes.forEach((n) => {
            const isM5 = (n.id || '').startsWith('m5u');
            const stCls = n.status === 'degraded' ? ' warn' : n.status === 'down' ? ' crit' : '';
            const btn = el('button', undefined, `dc-triad-slot${stCls}`);
            btn.type = 'button';
            btn.style.cssText = 'width:100%;height:auto;min-height:32px;padding:3px 5px;border-radius:6px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:1px;' + (isM5 ? 'border:1px solid rgba(168,85,247,.55);background:rgba(168,85,247,.14);' : '');
            const idSp = el('span', n.id);
            idSp.style.cssText = 'font:700 10px/1.1 var(--mono);';
            const subTxt = n.cpu_pct != null ? `${n.cpu_pct}%` : (n.fabric_label || (isM5 ? 'M5U' : 'dev'));
            const subSp = el('span', subTxt, 'dc-triad-sub');
            subSp.style.cssText = 'font:500 8px/1.1 var(--mono);opacity:.82;';
            btn.append(idSp, subSp);
            btn.title = `${n.id} · ${n.role || ''} · ${n.status}${n.note ? ' · ' + n.note : ''} — click for charts`;
            if (onNodeClick) btn.addEventListener('click', (e) => { e.stopPropagation(); onNodeClick(n); });
            grid.append(btn);
          });
          c.append(grid);
        } else {
          const leds = el('div', undefined, 'dc-leds');
          leds.style.gridTemplateColumns = `repeat(${Math.min(17, nodes.length)}, minmax(0, 1fr))`;
          nodes.forEach((n) => {
            const isM5 = (n.id || '').startsWith('m5u');
            const l = el('button', isM5 ? 'm0' : '', 'dc-led');
            l.type = 'button';
            if (isM5) l.style.cssText = 'background:rgba(168,85,247,.85);color:#fff;font:700 7.5px/1 var(--mono);width:auto;padding:0 4px;border-radius:4px;';
            l.title = `${n.id} · ${n.role || n.status}${n.note ? ' · ' + n.note : ''} — click for charts`;
            if (onNodeClick) l.addEventListener('click', (e) => { e.stopPropagation(); onNodeClick(n); });
            leds.append(l);
          });
          c.append(leds);
        }
      }
      c.append(el('div', sub, 'dc-l2-sub'));
      if (onFleetClick) c.addEventListener('click', onFleetClick);
      return c;
    };

    side.append(
      makeSideCard(
        T.sidePools.m5ue,
        m5Fleet ? `${m5Fleet.gpus_active}/${m5Fleet.gpus_total}` : `0/${(m5Pool && m5Pool.target) || 7}`,
        m5Fleet ? (m5Fleet.status === 'healthy' ? 'm5' : 'degraded') : 'empty',
        m5Fleet ? m5Fleet.nodes : [],
        m5Fleet ? '7× Apple M5 Ultra · 1,792 GB unified · 21/21 80G TB5 K7 RDMA · m5u7 100G Helios 5S' : 'M5 Ultra Cluster offline',
        m5Fleet ? () => openFleet(m5Fleet.id) : null,
        m5Fleet ? (n) => openNode(m5Fleet.id, n.id) : null,
        true
      ),
      makeSideCard(T.sidePools.workstations, `${(wsPool && wsPool.active) || allHelpers.length}/${(wsPool && wsPool.target) || 12}`, 'healthy', allHelpers.map((x) => x.node), `${allHelpers.length} helper Spark (spark3f RAID5) + ${Math.max(0, ((wsPool && wsPool.active) || 4) - allHelpers.length)} control workstations`, () => openTable(0, 1), (n) => { const found = allHelpers.find((x) => x.node.id === n.id); if (found) openNode(found.fleet.id, n.id); }),
      makeSideCard(
        T.sidePools['sparks-dev'],
        devFleet ? `${devFleet.gpus_active}/${devFleet.gpus_total}` : '16/17',
        'healthy',
        devFleet ? devFleet.nodes : [],
        '16× Dev Sparks (spark0–sparkf) + m5u0 (purple) · Click dot = details',
        devFleet ? () => openFleet(devFleet.id) : null,
        devFleet ? (n) => openNode(devFleet.id, n.id) : null
      )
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
      if (sw.aisle === 'corridor') return false;
      if ((sw.aisle === 0 || sw.aisle === 1) && typeof sw.table === 'number') {
        return sw.aisle === state.aisle && sw.table === state.table;
      }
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
      [T.stats.fabric, node.fabric_label || (fl.pool === 'm5ue' ? '21×80G TB5 RDMA' : node.link_100g === 'up' ? (fl.id === 'fleet5' ? '200G Dual-Rail UP' : (fl.id === 'adhoc-overflow' || fl.id === 'adhoc-spine' ? '100G RoCE UP' : '100G Dual UP')) : (node.link_100g || '—').toUpperCase())],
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
    const bfBad = swSsdBad(sw);
    h2.append(el('span', sw.id), el('span', sw.model, 'dc-chip'), el('span', T.status[sw.status] || sw.status, `dc-badge ${sw.status || 'unconnected'}`));
    if (bfBad) h2.append(el('span', `SSD ${sw.bootflash_ssd.status || `${sw.bootflash_ssd.wear_pct}% WEAR`}`, 'dc-badge down'));
    left.append(h2, el('div', `${sw.physical_pos || (sw.under_coord ? 'Under ' + sw.under_coord : 'Core Spine')} · ${sw.mgmt_role || sw.role}`, 'dc-l2-sub'));

    const swTabs = el('div', undefined, 'dc-tabs');
    switches.forEach((other) => {
      const b = el('button', other.id + (swSsdBad(other) ? ' !' : ''), 'dc-tab' + (other.id === sw.id ? ' active' : ''));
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
      ? `${bfBad ? `${bf.status || 'WARN'} · ` : ''}${bf.wear_pct ?? '—'}% wear · ${bf.power_on_hrs != null ? (bf.power_on_hrs / 8760).toFixed(1) + ' yr' : '—'} · ${(bf.media_errors || 0) + (bf.reallocated_sectors || 0)} err`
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
      ['Bootflash SSD', bfKpiVal, bfBad ? 'crit' : ''],
      ['Uplink', sw.uplink || '—'],
    ].forEach(([k, v, cls]) => { const b = el('div', undefined, 'dc-stat'); b.append(el('span', k, 'k'), el('span', v, 'v' + (cls ? ' ' + cls : ''))); kpis.append(b); });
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
      if (/oob\s*switch|48p/i.test(raw)) return { id: 'ext-oob', label: '48p 100M OOB', port: 'Gig0/1', portIdx: null, isExt: true };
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
            existing.bwRx = Math.max(existing.bwRx, p.rx_mbps ?? p.bw_rx_mbps ?? 0);
            existing.bwTx = Math.max(existing.bwTx, p.tx_mbps ?? p.bw_tx_mbps ?? 0);
          }
          return;
        }
        seen.add(pairKey);
        const speed = p.speed || '1G';
        const isMgmt = /mgmt0/i.test(target.port) || /mgmt0/i.test(p.note || '');
        const kind = target.isExt ? 'wan' : isMgmt ? 'mgmt' : speed === '100G' ? '100g' : '10g';
        const rawNote = p.note || `${sw.id} ${p.port} ↔ ${target.label || target.id} ${target.port}`;
        cables.push({
          id: `cab-${cables.length + 1}`,
          key: pairKey,
          aId: sw.id, aPort: p.port, aPortIdx: p.idx, aCoord: sw.under_coord || 'spine',
          bId: target.id, bLabel: target.label || target.id, bPort: target.port, bPortIdx: target.portIdx,
          bCoord: target.isExt ? 'External' : ((swMap.get(target.id.toLowerCase()) || {}).under_coord || 'spine'),
          speed, kind, status: p.status, planned: false,
          bwRx: p.rx_mbps ?? p.bw_rx_mbps ?? 0, bwTx: p.tx_mbps ?? p.bw_tx_mbps ?? 0,
          note: String(rawNote).replace(/&lt;->|<->/g, '↔'),
        });
      });
    });

    return cables;
  };

  const renderSwitchFloorplan = (data, switches) => {
    const byCoord = new Map();
    (data.fleets || []).forEach((f) => { const c = fleetCoord(f); if (c) byCoord.set(c, f); });
    const allCables = extractSwitchCables(switches);
    const filteredCables = allCables.filter((c) => !c.planned);
    // Bundle parallel physical cables between the same switch pair on the SVG so LACP pairs don't double clutter
    const bundleMap = new Map();
    filteredCables.forEach((c) => {
      const bk = [c.aId, c.bId].sort().join('--') + '|' + (c.planned ? 'p' : c.status === 'down' ? 'd' : 'u');
      if (!bundleMap.has(bk)) {
        bundleMap.set(bk, { ...c, count: 1, portsA: [c.aPort], portsB: [c.bPort] });
      } else {
        const b = bundleMap.get(bk);
        b.count += 1;
        b.portsA.push(c.aPort);
        b.portsB.push(c.bPort);
        b.bwRx = Math.max(b.bwRx, c.bwRx || 0);
        b.bwTx = Math.max(b.bwTx, c.bwTx || 0);
        if (b.speed === '100G') b.speed = `${b.count * 100}G`;
      }
    });
    const visibleCables = state.showCables ? Array.from(bundleMap.values()) : [];

    const wrap = el('div', undefined, 'dc-sw-map-wrap');

    // Toolbar with clean Cable / Label / Planned toggles
    const tb = el('div', undefined, 'dc-sw-map-toolbar');
    const tbL = el('div');
    tbL.append(el('div', T.swMapTitle, 'dc-spine-title'), el('div', T.swMapSub, 'dc-l2-sub'));
    const tbR = el('div', undefined, 'dc-tabs');
    const cabBtn = el('button', state.showCables ? 'Cables: On' : 'Cables: Off', 'dc-btn' + (state.showCables ? ' active' : ''));
    cabBtn.type = 'button';
    cabBtn.addEventListener('click', () => { state.showCables = !state.showCables; renderStage(activeData()); });
    const lblBtn = el('button', state.showCableLabels ? 'Labels: On' : 'Labels: Hover', 'dc-btn' + (state.showCableLabels ? ' active' : ''));
    lblBtn.type = 'button';
    lblBtn.addEventListener('click', () => { state.showCableLabels = !state.showCableLabels; renderStage(activeData()); });
    tbR.append(cabBtn, lblBtn);
    tb.append(tbL, tbR);
    wrap.append(tb);

    // Spacious physical SVG room geometry: Aisle 0 TOP, wide Spine/Corridor MIDDLE (182px!), Aisle 1 BOTTOM
    const W = 1380, H = 770;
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

    // Scoped SVG hover styling so cable labels stay hidden until hover/click unless toggled ON
    addSvg('style', {}, svg,
      `.dc-svg-cable path.cable-vis { opacity: 0.36; transition: opacity .15s, stroke-width .15s; }
       .dc-svg-cable .cable-lbl { opacity: ${state.showCableLabels ? 0.92 : 0}; pointer-events: none; transition: opacity .15s; }
       .dc-svg-cable:hover path.cable-vis, .dc-svg-cable.hl path.cable-vis, .dc-svg-cable.selected path.cable-vis { opacity: 0.96; }
       .dc-svg-cable:hover .cable-lbl, .dc-svg-cable.hl .cable-lbl, .dc-svg-cable.selected .cable-lbl { opacity: 1; }
       .dc-svg-cable.dimmed path.cable-vis { opacity: 0.08; }
       .dc-svg-cable.dimmed .cable-lbl { opacity: 0; }`
    );

    const colX = [20, 326, 632, 938]; // 4 clearly separated tables, width 292 each
    const colW = 292;
    const aisleY = { 0: 16, 1: 494 };
    const aisleH = 264;
    const tblNames = ['TABLE 1 · WINDOW', 'TABLE 2', 'TABLE 3', 'TABLE 4 · WALL'];

    // Draw Aisle backgrounds + high-contrast Tables + 6 under-table zones (Col 4/3 × L/C/R)
    [0, 1].forEach((aisle) => {
      const ay = aisleY[aisle];
      addSvg('rect', { x: 10, y: ay, width: 1230, height: aisleH, rx: 8, fill: '#0b1019', stroke: '#253247', 'stroke-width': 1.2 });
      const colNames = aisle === 0 ? 'TOP = COL 4 (Odd / Wall)   ·   BOTTOM = COL 3 (Even / Corridor)' : 'TOP = COL 1 (Odd)   ·   BOTTOM = COL 2 (Even)';
      addSvg('text', { x: 22, y: ay + 17, fill: '#cbd5e1', 'font-size': 11, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, svg, `AISLE ${aisle}   —   ${colNames}`);

      for (let t = 0; t < 4; t++) {
        const cx = colX[t];
        const base = t * 4;
        // Distinct, clearly visible table outline + header strip
        addSvg('rect', { x: cx, y: ay + 25, width: colW, height: aisleH - 33, rx: 7, fill: '#101929', stroke: '#3b5274', 'stroke-width': 1.7 });
        addSvg('rect', { x: cx + 1, y: ay + 26, width: colW - 2, height: 18, rx: 5, fill: '#17253b' });
        addSvg('text', { x: cx + 9, y: ay + 38.5, fill: '#e2e8f0', 'font-size': 9.8, 'font-weight': 800, 'font-family': 'JetBrains Mono, monospace' }, svg, tblNames[t]);
        addSvg('text', { x: cx + colW - 8, y: ay + 38.5, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': 8.5, 'font-weight': 600, 'font-family': 'JetBrains Mono, monospace' }, svg, `${aisle}.${HEX[base]}–${aisle}.${HEX[base + 3]}`);

        // Two depth bands inside each table: Top = Col 4 (Odd) [ay+48..146], Bottom = Col 3 (Even) [ay+152..250]
        const rowDefs = [
          { y: ay + 48, h: 98, hL: base + 1, hR: base + 3, colLbl: aisle === 0 ? 'COL 4' : 'COL 1' },
          { y: ay + 152, h: 98, hL: base,     hR: base + 2, colLbl: aisle === 0 ? 'COL 3' : 'COL 2' },
        ];
        rowDefs.forEach((rd) => {
          const flL = byCoord.get(`${aisle}.${HEX[rd.hL]}`);
          const flR = byCoord.get(`${aisle}.${HEX[rd.hR]}`);
          addSvg('rect', { x: cx + 6, y: rd.y, width: colW - 12, height: rd.h, rx: 4, fill: (flL || flR) ? 'rgba(30,41,59,.38)' : 'rgba(15,23,42,.35)', stroke: '#293a54', 'stroke-width': 1 });
          addSvg('text', { x: cx + 11, y: rd.y + 11, fill: flL ? '#93c5fd' : '#475569', 'font-size': 8.3, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, svg, flL ? `${flL.name} (${aisle}.${HEX[rd.hL]})` : `${rd.colLbl} · ${aisle}.${HEX[rd.hL]}`);
          addSvg('text', { x: cx + colW - 11, y: rd.y + 11, 'text-anchor': 'end', fill: flR ? '#93c5fd' : '#475569', 'font-size': 8.3, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, svg, flR ? `${flR.name} (${aisle}.${HEX[rd.hR]})` : `${aisle}.${HEX[rd.hR]}`);
          // Crisp 3-zone vertical dividers (Left | Center | Right)
          [cx + 99, cx + 193].forEach((zx) => {
            addSvg('line', { x1: zx, y1: rd.y + 15, x2: zx, y2: rd.y + rd.h - 4, stroke: '#26354d', 'stroke-width': 1, 'stroke-dasharray': '3 3' });
          });
        });
      }
    });

    // Wide Center Corridor with Perpendicular 9232C Spine Pair + 2× Spine Ad-Hoc Sparks centered at Table 2–3 midpoint (x = 625)!
    addSvg('rect', { x: 10, y: 296, width: 1230, height: 182, rx: 8, fill: '#090e17', stroke: '#334155', 'stroke-width': 1.4, 'stroke-dasharray': '6 4' });
    addSvg('text', { x: 22, y: 314, fill: '#94a3b8', 'font-size': 10.5, 'font-weight': 800, 'font-family': 'JetBrains Mono, monospace' }, svg, 'CENTER CORRIDOR   —   PERPENDICULAR 9232C SPINE PAIR + 2× SPINE AD-HOC SPARKS AT TABLE 2–3 MIDPOINT');
    // Subtle midpoint alignment line right between Table 2 (right=618) and Table 3 (left=632) -> x=625
    addSvg('line', { x1: 625, y1: 296, x2: 625, y2: 478, stroke: '#1e293b', 'stroke-width': 1, 'stroke-dasharray': '3 4' });
    // Midpoint Spine Bay centered around x=625 (x=370..940)
    addSvg('rect', { x: 370, y: 324, width: 570, height: 142, rx: 6, fill: 'rgba(15,23,42,.60)', stroke: '#38bdf8', 'stroke-opacity': 0.35, 'stroke-width': 1.2 });
    addSvg('text', { x: 382, y: 340, fill: '#7dd3fc', 'font-size': 9.5, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, svg, 'MIDPOINT SPINE STAND (2×9232C + 2× SPINE AD-HOC SPARKS + 48p OOB)');

    // External Uplinks panel on far right (aligned with Aisle 1 Root a4)
    addSvg('rect', { x: 1252, y: 494, width: 118, height: 260, rx: 8, fill: '#0d1422', stroke: '#2b3b55', 'stroke-width': 1.3 });
    addSvg('text', { x: 1264, y: 514, fill: '#cbd5e1', 'font-size': 10, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, svg, 'EXTERNAL');

    // Compute exact physical bounding boxes inside the spacious 6-zone grid & wide Center Corridor!
    const pos = {};
    const byStack = new Map();
    switches.forEach((sw) => {
      const sk = sw.stack_group
        ? `sg:${sw.stack_group}`
        : (sw.aisle === 'corridor' || !parseCoord(sw.under_coord))
          ? `cor:${sw.id}`
          : `uc:${(sw.under_coord || '').toLowerCase()}:${sw.zone ?? sw.pos_along_table ?? ''}`;
      if (!byStack.has(sk)) byStack.set(sk, []);
      byStack.get(sk).push(sw);
    });
    byStack.forEach((grp) => grp.sort((a, b) => (a.stack_order ?? 0) - (b.stack_order ?? 0)));

    switches.forEach((sw) => {
      const pc = parseCoord(sw.under_coord);
      const sk = sw.stack_group
        ? `sg:${sw.stack_group}`
        : (sw.aisle === 'corridor' || !pc)
          ? `cor:${sw.id}`
          : `uc:${(sw.under_coord || '').toLowerCase()}:${sw.zone ?? sw.pos_along_table ?? ''}`;
      const group = byStack.get(sk) || [sw];
      const gIdx = group.indexOf(sw);
      const nStack = group.length;

      if (sw.aisle === 'corridor' || !pc) {
        // Perpendicular 9232C spine pair centered cleanly inside the midpoint stand (x=384..574)
        const sh = nStack > 1 ? 48 : 64;
        pos[sw.id] = { x: 384, y: 354 + gIdx * (sh + 8), w: 190, h: sh, sw };
        return;
      }

      // Physically located in one of the 6 under-table zones: (Col 4 Odd Top | Col 3 Even Bottom) × (Left | Center | Right)
      const tbl = (typeof sw.table === 'number' && sw.table >= 1 && sw.table <= 4) ? sw.table : pc.table;
      const aisle = (sw.aisle === 0 || sw.aisle === 1) ? sw.aisle : pc.aisle;
      const cx = colX[tbl - 1];
      const zIdx = (typeof sw.zone === 'number' && sw.zone >= 0 && sw.zone <= 2)
        ? sw.zone
        : (typeof sw.pos_along_table === 'number' ? (sw.pos_along_table < 0.34 ? 0 : sw.pos_along_table > 0.66 ? 2 : 1) : (pc.halfIdx === 0 ? 0 : 2));
      const zoneX = [cx + 8, cx + 102, cx + 196];
      const swW = 88;
      const x = zoneX[zIdx];
      const depth = sw.depth_side || (pc.isOdd ? 'odd' : 'even');
      const ay = aisleY[aisle];
      // Usable interior below the fleet label: Odd = [ay+62..ay+144] (82px), Even = [ay+166..ay+248] (82px)
      const bandTop = depth === 'even' ? ay + 165 : ay + 61;

      if (nStack === 1) {
        const sh = 56;
        pos[sw.id] = { x, y: bandTop + 12, w: swW, h: sh, sw };
      } else if (nStack === 2) {
        const sh = 35;
        pos[sw.id] = { x, y: bandTop + 4 + gIdx * (sh + 4), w: swW, h: sh, sw };
      } else {
        // 3-high stack strictly inside its 82px zone (3×24 + 2×3 = 78px)
        const sh = 24;
        pos[sw.id] = { x, y: bandTop + 2 + gIdx * (sh + 3), w: swW, h: sh, sw };
      }
    });

    // External, OOB & Physically Attached Ad-Hoc Spark Nodes (2 Spine Sparks beside cisco18/cisco15 + 29 Overflow Sparks beside cisco1b)
    const spineFleet = (data.fleets || []).find((f) => f.id === 'adhoc-spine' || f.pool === 'sparks-adhoc-spine');
    const ovFleet = (data.fleets || []).find((f) => f.id === 'adhoc-overflow' || f.pool === 'sparks-adhoc-overflow');
    const sp54 = spineFleet && (spineFleet.nodes || []).find((n) => n.id === 'spark54');
    const sp64 = spineFleet && (spineFleet.nodes || []).find((n) => n.id === 'spark64');
    pos['adhoc-sp54'] = {
      x: 616, y: 354, w: 146, h: 48, adhocNode: true, fleetId: 'adhoc-spine', nodeId: 'spark54',
      label: 'spark54 (Spine #1)',
      sub: sp54 ? `${sp54.temp_c ?? '—'}°C · inkling-2-mini` : 'cisco18 Eth1/3 · TP1',
      ok: !sp54 || sp54.status === 'healthy',
    };
    pos['adhoc-sp64'] = {
      x: 616, y: 410, w: 146, h: 48, adhocNode: true, fleetId: 'adhoc-spine', nodeId: 'spark64',
      label: 'spark64 (Spine #2)',
      sub: sp64 ? `${sp64.temp_c ?? '—'}°C · qwen3.8-27b` : 'cisco15 Eth1/5 · TP1',
      ok: !sp64 || sp64.status === 'healthy',
    };
    pos['adhoc-ov'] = {
      x: colX[1] + 196, y: aisleY[1] + 177, w: 88, h: 56, adhocPool: true, fleetId: 'adhoc-overflow',
      label: ovFleet ? `${ovFleet.gpus_active}/${ovFleet.gpus_total} Ad-Hoc` : '29× Ad-Hoc',
      sub: ovFleet && ovFleet.temp_min_c != null ? `${ovFleet.temp_min_c}–${ovFleet.temp_max_c}°C` : 'cisco1b pool',
      sub2: '100G Overflow',
      ok: !ovFleet || ovFleet.status === 'healthy',
    };
    pos['ext-oob'] = { x: 786, y: 374, w: 140, h: 52, ext: true, label: '48p 100M OOB', sub: 'Atop Midpoint Spine' };
    pos['ext-wan'] = { x: 1260, y: 540, w: 102, h: 42, ext: true, label: 'Router / WAN', sub: '1G Uplink' };
    pos['ext-lan'] = { x: 1260, y: 600, w: 102, h: 42, ext: true, label: 'Control LAN', sub: '1G Mgmt' };

    const cableLayer = addSvg('g', { id: 'dc-svg-cables' });
    const nodeLayer = addSvg('g', { id: 'dc-svg-nodes' });

    // Direct physical 100G links from Spine/Overflow switches to their attached Ad-Hoc Sparks
    const drawAdhocLink = (fromId, toId, tagTxt) => {
      const A = pos[fromId], B = pos[toId];
      if (!A || !B) return;
      const x1 = A.x + A.w, y1 = A.y + A.h / 2;
      const x2 = B.x, y2 = B.y + B.h / 2;
      addSvg('line', { x1, y1, x2, y2, stroke: '#38bdf8', 'stroke-width': 2.0, opacity: 0.78 }, cableLayer);
      if (tagTxt) {
        addSvg('text', { x: (x1 + x2) / 2, y: (y1 + y2) / 2 - 4, 'text-anchor': 'middle', fill: '#7dd3fc', 'font-size': 7.5, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, cableLayer, tagTxt);
      }
    };
    drawAdhocLink('cisco18', 'adhoc-sp54', '100G');
    drawAdhocLink('cisco15', 'adhoc-sp64', '100G');
    drawAdhocLink('cisco1b', 'adhoc-ov', '29×');

    const cableColor = (c) => {
      if (c.planned) return '#64748b';
      if (c.status === 'down' || c.status === 'broken') return '#f59e0b';
      if (c.kind === '100g') return '#38bdf8';
      if (c.kind === 'mgmt') return '#a78bfa';
      return '#22c55e';
    };

    const routeCable = (c) => {
      const A = pos[c.aId], B = pos[c.bId];
      if (!A || !B) return null;
      const aCx = A.x + A.w / 2, aCy = A.y + A.h / 2;
      const bCx = B.x + B.w / 2, bCy = B.y + B.h / 2;

      let d = '', lx = (aCx + bCx) / 2, ly = (aCy + bCy) / 2;
      if (c.bId === 'ext-oob') {
        // Aisle 1 Root a4 -> 48p OOB on midpoint stand
        const midY = 486;
        d = `M ${aCx - 16} ${A.y} L ${aCx - 16} ${midY} L ${bCx} ${midY} L ${bCx} ${B.y + B.h}`;
        lx = (aCx + bCx) / 2; ly = midY - 6;
      } else if (c.bId === 'ext-wan' || c.bId === 'ext-lan') {
        const yOut = c.bId === 'ext-wan' ? A.y + 10 : A.y + 24;
        const midX = c.bId === 'ext-wan' ? 1236 : 1244;
        d = `M ${A.x + A.w} ${yOut} L ${midX} ${yOut} L ${midX} ${bCy} L ${B.x} ${bCy}`;
        lx = 1130; ly = yOut - 6;
      } else if (c.planned && (c.aId === 'ciscoa' || c.aId === 'cisco8') && c.bId === 'spine-9236c') {
        const bx = c.aId === 'ciscoa' ? B.x + 50 : B.x + B.w - 50;
        const midY = c.aId === 'ciscoa' ? 286 : 292;
        d = `M ${aCx} ${A.y + A.h} L ${aCx} ${midY} L ${bx} ${midY} L ${bx} ${B.y}`;
        lx = (aCx + bx) / 2; ly = midY - 5;
      } else if (Math.abs(aCx - bCx) < 25 && Math.abs(aCy - bCy) < 120) {
        // Vertically stacked pair in same table zone (c15↔d15, c4↔d4, ciscof↔cisco2, a4↔b4)
        const dir = (c.aId === 'c4' || c.bId === 'c4' || c.aId === 'a4' || c.bId === 'a4') ? 1 : -1;
        const xLoop = dir < 0 ? Math.min(A.x, B.x) - 12 : Math.max(A.x + A.w, B.x + B.w) + 12;
        const ax = dir < 0 ? A.x : A.x + A.w;
        const bx = dir < 0 ? B.x : B.x + B.w;
        d = `M ${ax} ${aCy} L ${xLoop} ${aCy} L ${xLoop} ${bCy} L ${bx} ${bCy}`;
        lx = xLoop + (dir < 0 ? -36 : 38); ly = (aCy + bCy) / 2;
      } else if (Math.abs(aCx - bCx) < 25) {
        // Direct cross-corridor vertical trunks (c4 ↔ a4, d4 ↔ a4 right across the corridor at Table 3 Right!)
        const topBox = A.y < B.y ? A : B;
        const botBox = A.y < B.y ? B : A;
        const isC4 = c.aId === 'c4' || c.bId === 'c4';
        const laneX = topBox.x + topBox.w + (isC4 ? 14 : 26);
        d = `M ${topBox.x + topBox.w} ${topBox.y + topBox.h / 2} L ${laneX} ${topBox.y + topBox.h / 2} L ${laneX} ${botBox.y + (isC4 ? 10 : 24)} L ${botBox.x + botBox.w} ${botBox.y + (isC4 ? 10 : 24)}`;
        lx = laneX + 26; ly = isC4 ? 360 : 410;
      } else {
        // Inter-table 100G/200G trunks routed neatly through the table gap corridor
        const leftBox = A.x < B.x ? A : B;
        const rightBox = A.x < B.x ? B : A;
        const yL = leftBox.y + leftBox.h / 2;
        const yR = rightBox.y + rightBox.h / 2;
        const midX = (leftBox.x + leftBox.w + rightBox.x) / 2;
        d = `M ${leftBox.x + leftBox.w} ${yL} L ${midX} ${yL} L ${midX} ${yR} L ${rightBox.x} ${yR}`;
        lx = midX; ly = (yL + yR) / 2 - 6;
      }
      return { d, lx, ly };
    };

    const cableGroups = [];
    const swGroups = new Map();

    visibleCables.forEach((c) => {
      const r = routeCable(c);
      if (!r) return;
      const g = addSvg('g', { class: 'dc-svg-cable' + (state.selectedCableId === c.id ? ' selected' : ''), 'data-cable-id': c.id }, cableLayer);
      // Wide invisible hit path for effortless clicking
      addSvg('path', { d: r.d, fill: 'none', stroke: 'transparent', 'stroke-width': 12 }, g);
      const col = cableColor(c);
      addSvg('path', {
        d: r.d, fill: 'none', stroke: col, 'stroke-width': c.count > 1 ? 2.4 : 1.7,
        'stroke-dasharray': c.planned ? '5 5' : c.status === 'down' ? '3 3' : 'none',
        'stroke-linecap': 'round', 'stroke-linejoin': 'round',
        class: 'cable-vis',
      }, g);

      const bShort = c.bId === 'spine-9236c' ? 'spine' : c.bId === 'ext-wan' ? 'WAN' : c.bId === 'ext-lan' ? 'LAN' : c.bId === 'ext-oob' ? 'OOB' : c.bLabel.split(' ')[0];
      const tag = c.count > 1 ? `${c.speed} (${c.count}×)` : c.speed;
      const lblTxt = `${tag} ${c.aId}↔${bShort}`;
      const pillW = Math.max(72, lblTxt.length * 5.4 + 10);
      const lg = addSvg('g', { class: 'cable-lbl' }, g);
      addSvg('rect', { x: r.lx - pillW / 2, y: r.ly - 8, width: pillW, height: 15, rx: 3, fill: '#0b0f17', stroke: col, 'stroke-width': 0.9 }, lg);
      addSvg('text', { x: r.lx, y: r.ly + 2.5, 'text-anchor': 'middle', fill: col, 'font-size': 8.2, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, lg, lblTxt);

      g.addEventListener('click', () => {
        state.selectedCableId = state.selectedCableId === c.id ? null : c.id;
        renderStage(activeData());
      });
      cableGroups.push({ g, c });
    });

    const setHoverSwitch = (swId) => {
      cableGroups.forEach(({ g, c }) => {
        const hit = !swId || c.aId === swId || c.bId === swId;
        g.classList.toggle('dimmed', !!swId && !hit);
        g.classList.toggle('hl', !!swId && hit);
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
      if (box.adhocNode || box.adhocPool) {
        const stCol = box.ok ? '#38bdf8' : '#f59e0b';
        addSvg('rect', { x: box.x, y: box.y, width: box.w, height: box.h, rx: 5, fill: '#0b1829', stroke: stCol, 'stroke-width': 1.5, class: 'sw-box' }, g);
        addSvg('circle', { cx: box.x + 9, cy: box.y + 13, r: 3, fill: box.ok ? '#22c55e' : '#f59e0b' }, g);
        addSvg('text', { x: box.x + 16, y: box.y + 16, fill: '#f8fafc', 'font-size': box.adhocPool ? 9.0 : 9.6, 'font-weight': 800, 'font-family': 'JetBrains Mono, monospace' }, g, box.label);
        addSvg('text', { x: box.x + 8, y: box.y + 31, fill: '#7dd3fc', 'font-size': 8.2, 'font-family': 'JetBrains Mono, monospace' }, g, box.sub);
        if (box.sub2) addSvg('text', { x: box.x + 8, y: box.y + 44, fill: '#94a3b8', 'font-size': 7.8, 'font-family': 'JetBrains Mono, monospace' }, g, box.sub2);
        g.style.cursor = 'pointer';
        g.addEventListener('click', () => {
          if (box.adhocNode) openNode(box.fleetId, box.nodeId);
          else openFleet(box.fleetId);
        });
      } else if (box.ext) {
        addSvg('rect', { x: box.x, y: box.y, width: box.w, height: box.h, rx: 5, fill: '#0f172a', stroke: '#22c55e', 'stroke-width': 1.3, class: 'sw-box' }, g);
        addSvg('text', { x: box.x + 8, y: box.y + 15, fill: '#e2e8f0', 'font-size': 10, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, g, box.label);
        addSvg('text', { x: box.x + 8, y: box.y + 28, fill: '#86efac', 'font-size': 8.5, 'font-family': 'JetBrains Mono, monospace' }, g, box.sub);
      } else {
        const sw = box.sw;
        const ssdWarn = swSsdBad(sw);
        const stCol = ssdWarn ? '#ef4444' : sw.status === 'connected' ? '#22c55e' : sw.status === 'degraded' ? '#f59e0b' : '#475569';
        const fill = ssdWarn ? '#241114' : sw.status === 'connected' ? '#0f1b16' : sw.status === 'degraded' ? '#1c150c' : '#0f141e';
        addSvg('rect', {
          x: box.x, y: box.y, width: box.w, height: box.h, rx: 5,
          fill, stroke: stCol, 'stroke-width': sw.status === 'unconnected' ? 1.1 : 1.6,
          'stroke-dasharray': sw.status === 'unconnected' ? '4 3' : 'none', class: 'sw-box',
        }, g);
        const narrow = box.w < 100;
        const modShort = (sw.model || '').replace('Nexus ', '').replace('TC-EX', '').replace('-FX2', '');
        const compactBw = (rx, tx) => {
          const v = Math.max(rx || 0, tx || 0);
          if (!v) return '0M';
          if (v >= 1000) return `${(v / 1000).toFixed(v >= 10000 ? 0 : 1)}G`;
          return `${v.toFixed(v >= 10 ? 0 : 1)}M`;
        };
        if (box.h < 28) {
          addSvg('circle', { cx: box.x + 6, cy: box.y + 9, r: 2.5, fill: stCol }, g);
          addSvg('text', { x: box.x + 12, y: box.y + 11.5, fill: '#f8fafc', 'font-size': 8.2, 'font-weight': 800, 'font-family': 'JetBrains Mono, monospace' }, g, sw.id);
          addSvg('text', { x: box.x + box.w - 4, y: box.y + 11, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': 6.4, 'font-family': 'JetBrains Mono, monospace' }, g, modShort);
          addSvg('text', { x: box.x + 6, y: box.y + 20.5, fill: ssdWarn ? '#fca5a5' : '#cbd5e1', 'font-size': 7.0, 'font-family': 'JetBrains Mono, monospace' }, g, `${sw.ports_up}/${sw.ports_total} UP${ssdWarn ? ' · SSD!' : ''}`);
        } else {
          addSvg('circle', { cx: box.x + 8, cy: box.y + 12, r: 3.0, fill: stCol }, g);
          addSvg('text', { x: box.x + 15, y: box.y + 14.5, fill: '#f8fafc', 'font-size': narrow ? 8.4 : 11, 'font-weight': 800, 'font-family': 'JetBrains Mono, monospace' }, g, sw.id);
          addSvg('text', { x: box.x + box.w - 4, y: box.y + 14, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': narrow ? 6.6 : 7.8, 'font-family': 'JetBrains Mono, monospace' }, g, modShort);
          if (box.h >= 50) {
            const swT = (sw.temp_intake_c != null && sw.temp_max_c != null) ? `${sw.temp_intake_c}/${sw.temp_max_c}°` : (sw.temp_c != null ? `${sw.temp_c}°C` : (sw.status === 'unconnected' ? 'OFF' : '—'));
            addSvg('text', { x: box.x + 6, y: box.y + 31, fill: '#cbd5e1', 'font-size': narrow ? 7.4 : 8.6, 'font-family': 'JetBrains Mono, monospace' }, g, `${sw.ports_up}/${sw.ports_total} UP · ${swT}`);
            const bwLine = ssdWarn ? 'SSD FAILED!' : (narrow ? `BW ${compactBw(sw.bw_rx_mbps, sw.bw_tx_mbps)}` : `BW ${fmtBw(sw.bw_rx_mbps, sw.bw_tx_mbps)}`);
            addSvg('text', { x: box.x + 6, y: box.y + 45, fill: ssdWarn ? '#fca5a5' : '#7dd3fc', 'font-size': narrow ? 7.4 : 8.4, 'font-weight': ssdWarn ? 700 : 500, 'font-family': 'JetBrains Mono, monospace' }, g, bwLine);
          } else {
            const swT = (sw.temp_intake_c != null && sw.temp_max_c != null) ? ` ${sw.temp_intake_c}/${sw.temp_max_c}°` : '';
            addSvg('text', { x: box.x + 6, y: box.y + 26, fill: ssdWarn ? '#fca5a5' : '#cbd5e1', 'font-size': narrow ? 7.2 : 8.0, 'font-family': 'JetBrains Mono, monospace' }, g, ssdWarn ? `${sw.ports_up}/${sw.ports_total} · SSD!` : `${sw.ports_up}/${sw.ports_total} UP${swT}`);
          }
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
    ['all', '100g', 'mgmt'].forEach((fk) => {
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

  const fmtIdle = (sec) => {
    if (sec === null || sec === undefined) return '—';
    if (sec < 60) return `${sec.toFixed(0)}s`;
    if (sec < 3600) return `${(sec / 60).toFixed(0)}m`;
    if (sec < 86400) return `${(sec / 3600).toFixed(1)}h`;
    return `${(sec / 86400).toFixed(1)}d`;
  };

  /* HIGH-LEVEL MODELS & INFERENCE OVERVIEW PAGE (with fleet-wide charts + clickable model table) */
  const renderModelsView = (data) => {
    const view = el('div', undefined, 'dc-node-view');
    const inf = data.inference || {};
    const fu = data.fleet_utilization || {};
    const swb = fu.switch_bw || {};
    const models = inf.per_model || [];
    const ts = state.history.timestamps && state.history.timestamps.length ? state.history.timestamps : [data.generated_at];
    const agg = state.history.fleet_agg || {};

    const hdr = el('div', undefined, 'dc-l3-header');
    const top = el('div', undefined, 'dc-l3-top');
    const left = el('div');
    const h2 = el('h2');
    h2.append(
      el('span', KO ? '모델별 추론 통계 & 전체 플릿 차트' : 'Models & Inference Overview'),
      el('span', `${models.length} ${KO ? '상시 모델' : 'resident models'}`, 'dc-badge healthy')
    );
    left.append(h2, el('div', KO ? '모델을 클릭하면 해당 모델의 시계열 차트, KV 캐시, 추측 디코딩, 레플리카 상세 페이지로 이동합니다.' : 'Click any model row to inspect per-model time-series charts, KV cache hit/miss, speculative decoding, and replica status.', 'dc-l2-sub'));
    const navRight = el('div', undefined, 'dc-tabs');
    const reqLink = document.createElement('a');
    reqLink.href = 'https://github.com/sparkpipe/datacenter/issues/new?template=model-request.yml';
    reqLink.target = '_blank'; reqLink.rel = 'noopener';
    reqLink.className = 'dc-btn'; reqLink.textContent = KO ? '+ 모델 요청 ↗' : '+ Request Model ↗';
    navRight.append(reqLink);
    top.append(left, navRight);
    hdr.append(top);

    const kpis = el('div', undefined, 'dc-l3-kpis');
    [
      [KO ? '총 처리 요청' : 'Total Served', `${(inf.served_total || 0).toLocaleString()} (${inf.live_requests_total || 0} live)`],
      [KO ? '통합 Prefill' : 'Agg Prefill', `${(inf.prefill_tok_s || 0).toFixed(0)} tok/s`],
      [KO ? '통합 Decode' : 'Agg Decode', `${(inf.decode_tok_s || 0).toFixed(1)} tok/s (${(inf.decode_tokens_recent || 0).toLocaleString()} toks)`],
      [KO ? 'KV 적중률 / 사용' : 'KV Hit / Fill', `${inf.kv_hit_rate_pct != null ? inf.kv_hit_rate_pct.toFixed(1) + '%' : '—'} · ${(inf.kv_fill_pct || 0).toFixed(1)}% fill`],
      [KO ? '추측 디코딩 (draftd)' : 'Spec Accept', inf.spec_accept_rate_pct != null ? `${inf.spec_accept_rate_pct.toFixed(1)}% (${inf.draftd_active || 0} active)` : '—'],
      [KO ? '80-Spark 온도 / GPU' : '80-Spark Temp / GPU', `${fu.temp_avg_c != null ? fu.temp_avg_c.toFixed(1) + '°C' : '—'} · ${fu.gpu_util_avg_pct != null ? fu.gpu_util_avg_pct.toFixed(1) + '%' : '—'} GPU`],
      [KO ? '스위치 100G RoCE' : 'Switch RoCE BW', `${(swb.roce_100g_total_gbps || 0).toFixed(1)} Gbps`],
      [KO ? '10G LAN 대역폭' : '10G LAN BW', `${(swb.mgmt_10g_total_gbps || 0).toFixed(2)} Gbps`],
    ].forEach(([k, v]) => { const b = el('div', undefined, 'dc-stat'); b.append(el('span', k, 'k'), el('span', v, 'v')); kpis.append(b); });
    hdr.append(kpis);
    view.append(hdr);

    // 4 Fleet-Wide Aggregated Time-Series Charts
    const charts = el('div', undefined, 'dc-charts-grid');
    charts.append(
      buildTimeSeriesChart(KO ? '80-Spark 평균 온도 (°C) & GPU 레일 전력 (kW)' : '80-Spark Avg Temp (°C) & GPU-Rail Power (kW)', '', [
        { values: agg.temp_avg || [fu.temp_avg_c ?? 0], color: '#f59e0b', fill: true, prefix: 'Temp ', unit: '°C', dec: 1 },
        { values: agg.power_kw || [fu.power_kw ?? 0], color: '#a78bfa', fill: false, prefix: 'GPU ', unit: 'kW', dec: 2 },
      ], ts, 0, 75),
      buildTimeSeriesChart(KO ? '80-Spark 평균 GPU (%) & CPU (%)' : '80-Spark Avg GPU (%) & CPU (%)', '%', [
        { values: agg.gpu_avg || [fu.gpu_util_avg_pct ?? 0], color: '#22c55e', fill: true, prefix: 'GPU ', unit: '%', dec: 1 },
        { values: agg.cpu_avg || [fu.cpu_util_avg_pct ?? 0], color: '#38bdf8', fill: false, prefix: 'CPU ', unit: '%', dec: 1 },
      ], ts, 0, 100),
      buildTimeSeriesChart(KO ? '통합 Prefill / Decode (tok/s)' : 'Aggregate Prefill & Decode (tok/s)', '', [
        { values: agg.prefill_tok_s || [inf.prefill_tok_s ?? 0], color: '#38bdf8', fill: true, prefix: 'Prefill ', unit: ' t/s', dec: 0 },
        { values: agg.decode_tok_s || [inf.decode_tok_s ?? 0], color: '#22c55e', fill: false, prefix: 'Decode ', unit: ' t/s', dec: 1 },
      ], ts, 0, 100),
      buildTimeSeriesChart(KO ? '스위치 대역폭 — 100G RoCE vs 10G LAN (Gbps)' : 'Switch Fabric BW — 100G RoCE vs 10G LAN (Gbps)', 'G', [
        { values: agg.sw_roce_gbps || [swb.roce_100g_total_gbps ?? 0], color: '#22c55e', fill: true, prefix: 'RoCE ', unit: 'G', dec: 1 },
        { values: agg.sw_mgmt_gbps || [swb.mgmt_10g_total_gbps ?? 0], color: '#f59e0b', fill: false, prefix: 'LAN ', unit: 'G', dec: 2 },
      ], ts, 0, 10)
    );
    view.append(charts);

    // Clickable High-Level Per-Model Numerical Summary Table
    const card = el('section', undefined, 'dc-disk-card');
    card.style.marginTop = '14px';
    card.append(el('div', KO ? '상시 서빙 모델 목록 (행 클릭 → 모델 상세 차트 & 통계)' : 'Resident Models Summary (click any model for full charts & breakdown)', 'dc-spine-title'));
    const tblWrap = el('div'); tblWrap.style.overflowX = 'auto';
    const tbl = document.createElement('table');
    tbl.style.cssText = 'width:100%;border-collapse:collapse;font-size:12px;';
    const thead = document.createElement('thead');
    const hr = document.createElement('tr');
    (KO
      ? ['모델', '스펙 (Quant · TP · Ctx)', '풀 / GPU', '상태', '처리 요청', '진행 중', '유휴', 'Prefill', 'Decode', 'KV 적중 / 사용', '추측 채택률', '평균 TTFT']
      : ['Model', 'Spec (Quant · TP · Ctx)', 'Pool / GPUs', 'Status', 'Served', 'Live', 'Idle', 'Prefill', 'Decode', 'KV Hit / Fill', 'Spec Accept', 'Avg TTFT']
    ).forEach((h) => {
      const th = el('th', h);
      th.style.cssText = 'text-align:left;padding:7px 8px;border-bottom:1px solid rgba(255,255,255,.14);opacity:.78;font-weight:600;white-space:nowrap;';
      hr.append(th);
    });
    thead.append(hr);
    tbl.append(thead);
    const tbody = document.createElement('tbody');
    models.forEach((m) => {
      const tr = document.createElement('tr');
      tr.style.cssText = 'cursor:pointer;transition:background .12s;';
      tr.addEventListener('mouseenter', () => { tr.style.background = 'rgba(56,189,248,.09)'; });
      tr.addEventListener('mouseleave', () => { tr.style.background = ''; });
      tr.addEventListener('click', () => openModel(m.model));

      const specTxt = `${m.quant || '—'} · ${m.topology || '—'} · ${m.context || '—'}${m.draftd ? ' · draftd' : ''}`;
      const poolTxt = `${(m.pools || []).join('+')} (${m.gpus}G × ${m.replicas}r)`;
      const kvTxt = m.kv_hit_rate_pct != null
        ? `${m.kv_hit_rate_pct.toFixed(1)}%` + (m.kv_fill_pct != null ? ` / ${m.kv_fill_pct.toFixed(0)}%` : '')
        : (m.kv_fill_pct != null ? `— / ${m.kv_fill_pct.toFixed(0)}%` : '—');
      const cells = [
        m.model,
        specTxt,
        poolTxt,
        `${m.healthy_replicas}/${m.replicas} ${(m.status || 'healthy').toUpperCase()}`,
        (m.served || 0).toLocaleString(),
        String(m.live_requests || 0),
        fmtIdle(m.idle_s),
        m.prefill_tok_s != null ? `${m.prefill_tok_s.toFixed(0)} t/s` : '—',
        m.decode_tok_s != null ? `${m.decode_tok_s.toFixed(1)} t/s` : '—',
        kvTxt,
        m.spec_accept_rate_pct != null ? `${m.spec_accept_rate_pct.toFixed(1)}%` : '—',
        m.avg_ttft_ms != null ? `${(m.avg_ttft_ms / 1000).toFixed(2)}s` : '—',
      ];
      cells.forEach((val, ci) => {
        const td = el('td', val);
        td.style.cssText = 'padding:7px 8px;border-bottom:1px solid rgba(255,255,255,.07);white-space:nowrap;' + (ci === 0 ? 'font-weight:700;color:var(--info,#38bdf8);' : '');
        tr.append(td);
      });
      tbody.append(tr);
    });
    tbl.append(tbody);
    tblWrap.append(tbl);
    card.append(tblWrap);
    view.append(card);
    return view;
  };

  /* DEDICATED SINGLE-MODEL DRILLDOWN VIEW WITH 4 LIVE TIME-SERIES CHARTS */
  const renderModelDetailView = (data) => {
    const inf = data.inference || {};
    const models = inf.per_model || [];
    const idx = models.findIndex((x) => x.model === state.modelId);
    const m = idx >= 0 ? models[idx] : models[0];
    if (!m) return el('div', T.emptySlot, 'dc-empty');

    const view = el('div', undefined, 'dc-node-view');
    const hdr = el('div', undefined, 'dc-l3-header');
    const top = el('div', undefined, 'dc-l3-top');
    const left = el('div');
    const h2 = el('h2');
    h2.append(
      el('span', m.model),
      el('span', `${m.quant || '—'} · ${m.topology || '—'} · ${m.context || '—'}`, 'dc-coord'),
      el('span', T.status[m.status] || m.status, `dc-badge ${m.status}`)
    );
    if (m.draftd) h2.append(el('span', 'draftd ON', 'dc-badge healthy'));
    left.append(h2, el('div', `${(m.pools || []).join(' + ')} · ${m.gpus} GPUs · ${m.healthy_replicas}/${m.replicas} replicas healthy`, 'dc-l2-sub'));

    const navRight = el('div', undefined, 'dc-tabs');
    if (idx > 0) {
      const prev = el('button', `← ${models[idx - 1].model}`, 'dc-btn');
      prev.type = 'button'; prev.addEventListener('click', () => openModel(models[idx - 1].model));
      navRight.append(prev);
    }
    if (idx < models.length - 1) {
      const next = el('button', `${models[idx + 1].model} →`, 'dc-btn');
      next.type = 'button'; next.addEventListener('click', () => openModel(models[idx + 1].model));
      navRight.append(next);
    }
    const backBtn = el('button', KO ? '전체 모델 목록 →' : 'All Models →', 'dc-btn');
    backBtn.type = 'button'; backBtn.addEventListener('click', openModels);
    navRight.append(backBtn);
    top.append(left, navRight);
    hdr.append(top);

    const kpis = el('div', undefined, 'dc-l3-kpis');
    [
      [KO ? '총 처리 요청' : 'Served Requests', `${(m.served || 0).toLocaleString()} (${m.live_requests || 0} live)`],
      [KO ? '마지막 요청 경과' : 'Idle Time', fmtIdle(m.idle_s)],
      [KO ? 'Prefill 속도' : 'Prefill Throughput', m.prefill_tok_s != null ? `${m.prefill_tok_s.toFixed(1)} tok/s (${(m.prefill_tokens_recent || 0).toLocaleString()} toks)` : '—'],
      [KO ? 'Decode 속도 & 토큰' : 'Decode Throughput', m.decode_tok_s != null ? `${m.decode_tok_s.toFixed(1)} tok/s (${(m.decode_tokens_recent || 0).toLocaleString()} toks)` : '—'],
      [KO ? 'KV 적중 / 미스' : 'KV Cache Hit / Miss', m.kv_hit_rate_pct != null ? `${m.kv_hit_rate_pct.toFixed(1)}% (${(m.kv_hits || 0).toLocaleString()} / ${(m.kv_misses || 0).toLocaleString()})` : '—'],
      [KO ? 'KV 캐시 용량' : 'KV Cache Fill', m.kv_max_tokens ? `${(m.kv_fill_pct || 0).toFixed(1)}% (${(m.kv_resident_tokens / 1000).toFixed(0)}K / ${(m.kv_max_tokens / 1000).toFixed(0)}K tok)` : '—'],
      [KO ? '추측 디코딩 채택률' : 'Speculative Accept', m.spec_accept_rate_pct != null ? `${m.spec_accept_rate_pct.toFixed(1)}% (${(m.spec_accepted_tokens || 0).toLocaleString()}/${(m.spec_draft_tokens || 0).toLocaleString()})` : (m.draftd ? 'Warming' : 'OFF')],
      [KO ? '평균 TTFT' : 'Avg TTFT', m.avg_ttft_ms != null ? `${(m.avg_ttft_ms / 1000).toFixed(2)} s` : '—'],
    ].forEach(([k, v]) => { const b = el('div', undefined, 'dc-stat'); b.append(el('span', k, 'k'), el('span', v, 'v')); kpis.append(b); });
    hdr.append(kpis);
    view.append(hdr);

    // 4 Per-Model 60-Sample Live Time-Series Charts
    const mh = (state.history.models && state.history.models[m.model]) || {
      prefill: m.prefill_tok_s != null ? [m.prefill_tok_s] : [],
      decode: m.decode_tok_s != null ? [m.decode_tok_s] : [],
      kv_hit: m.kv_hit_rate_pct != null ? [m.kv_hit_rate_pct] : [],
      kv_fill: m.kv_fill_pct != null ? [m.kv_fill_pct] : [],
      spec_acc: m.spec_accept_rate_pct != null ? [m.spec_accept_rate_pct] : [],
      rpm: [0],
      live: [m.live_requests || 0],
    };
    const ts = state.history.timestamps && state.history.timestamps.length ? state.history.timestamps : [data.generated_at];

    const charts = el('div', undefined, 'dc-charts-grid');
    charts.append(
      buildTimeSeriesChart(KO ? 'Prefill 속도 (tok/s)' : 'Prefill Throughput (tok/s)', ' t/s', [
        { values: mh.prefill, color: '#38bdf8', fill: true, prefix: 'Prefill ', unit: ' t/s', dec: 0 },
      ], ts, 0, 100),
      buildTimeSeriesChart(KO ? 'Decode 속도 (tok/s)' : 'Decode Throughput (tok/s)', ' t/s', [
        { values: mh.decode, color: '#22c55e', fill: true, prefix: 'Decode ', unit: ' t/s', dec: 1 },
      ], ts, 0, 20),
      buildTimeSeriesChart(KO ? 'KV 캐시 적중률 & 사용률 (%)' : 'KV Cache Hit Rate & Fill (%)', '%', [
        { values: mh.kv_hit, color: '#22c55e', fill: true, prefix: 'Hit ', unit: '%', dec: 1 },
        { values: mh.kv_fill, color: '#f59e0b', fill: false, prefix: 'Fill ', unit: '%', dec: 1 },
      ], ts, 0, 100),
      buildTimeSeriesChart(KO ? '추측 채택률 (%) & 분당 요청수 (req/m)' : 'Spec Accept (%) & Request Rate (req/m)', '', [
        { values: mh.spec_acc, color: '#a78bfa', fill: true, prefix: 'Spec ', unit: '%', dec: 1 },
        { values: mh.rpm, color: '#38bdf8', fill: false, prefix: 'RPM ', unit: '/m', dec: 0 },
      ], ts, 0, 100)
    );
    view.append(charts);

    // Backing Replicas Table (sanitized — no IPs/ports)
    if (Array.isArray(m.replica_list) && m.replica_list.length) {
      const rCard = el('section', undefined, 'dc-disk-card');
      rCard.style.marginTop = '14px';
      rCard.append(el('div', KO ? '백엔드 레플리카 상태' : 'Serving Replicas Status', 'dc-spine-title'));
      const tbl = document.createElement('table');
      tbl.style.cssText = 'width:100%;border-collapse:collapse;font-size:12px;';
      const thead = document.createElement('thead');
      const hr = document.createElement('tr');
      (KO ? ['레플리카', '풀', '상태', '처리 요청', '진행 중', '유휴', 'KV 상주 / 최대 토큰'] : ['Replica', 'Pool', 'Status', 'Served', 'Live', 'Idle', 'KV Resident / Max Tokens']).forEach((h) => {
        const th = el('th', h);
        th.style.cssText = 'text-align:left;padding:6px 8px;border-bottom:1px solid rgba(255,255,255,.12);opacity:.75;font-weight:600;';
        hr.append(th);
      });
      thead.append(hr); tbl.append(thead);
      const tbody = document.createElement('tbody');
      m.replica_list.forEach((rep) => {
        const tr = document.createElement('tr');
        [
          `#${rep.idx}`,
          rep.pool,
          (rep.status || 'healthy').toUpperCase(),
          (rep.served || 0).toLocaleString(),
          String(rep.live_requests || 0),
          fmtIdle(rep.idle_s),
          rep.kv_max_tokens ? `${(rep.kv_resident_tokens / 1000).toFixed(0)}K / ${(rep.kv_max_tokens / 1000).toFixed(0)}K` : '—',
        ].forEach((val) => {
          const td = el('td', val);
          td.style.cssText = 'padding:6px 8px;border-bottom:1px solid rgba(255,255,255,.06);';
          tr.append(td);
        });
        tbody.append(tr);
      });
      tbl.append(tbody); rCard.append(tbl);
      view.append(rCard);
    }

    return view;
  };

  const renderStage = (data) => {
    const switches = realSwitches(data);
    renderCrumbsAndLegend(data, switches);
    const stage = $('dc-stage');
    stage.replaceChildren();
    if (state.level === 'models') stage.append(renderModelsView(data));
    else if (state.level === 'model') stage.append(renderModelDetailView(data));
    else if (state.level === 'switches') stage.append(renderSwitchFloorplan(data, switches));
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
    const infModels = (data.inference && data.inference.per_model) || [];
    const md = infModels.find((m) => m.model.toLowerCase() === q || m.model.toLowerCase().includes(q));
    if (md) { openModel(md.model); return; }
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

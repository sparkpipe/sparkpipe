/-!
Six-Pillar Sysadmin & Infrastructure Formal Proofs
Citing invariants F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, E4, E31, E32, E33, E34, T6, M12.
Verified with Lean 4 on Plane-C m5u2 (complete mechanized proofs, zero unproved postulates).
-/

namespace SparkPipe.FleetSysadmin

structure NodeBaseline where
  memTotalKb : Nat
  cudaLibs : Nat
  raidMounts : Nat
  hugepages1g : Nat
  dirtyMib : Nat
  dirtyBgMib : Nat
  flagsArmed : Bool
  deriving DecidableEq, Repr

def verifyNodeBaseline (b : NodeBaseline) : Bool :=
  b.flagsArmed &&
  (b.cudaLibs == 0) &&
  (b.raidMounts == 0) &&
  (104 <= b.hugepages1g) &&
  (127000000 <= b.memTotalKb) &&
  (0 < b.dirtyMib) && (b.dirtyMib <= 4096) &&
  (0 < b.dirtyBgMib) && (b.dirtyBgMib <= 512)

/-- Invariant F1: accepted host baselines enforce Zero-CUDA, Zero-RAID, >=104x1G hugepages, and dirty-page bounds. -/
theorem f1_node_baseline_zero_cuda_zero_raid_sound (b : NodeBaseline)
    (h : verifyNodeBaseline b = true) :
    b.cudaLibs = 0 ∧ b.raidMounts = 0 ∧ 104 ≤ b.hugepages1g ∧
    127000000 ≤ b.memTotalKb ∧ b.dirtyMib ≤ 4096 ∧ b.dirtyBgMib ≤ 512 := by
  unfold verifyNodeBaseline at h
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  omega

structure SymlinkPathCheck where
  hops : Nat
  nlink : Nat
  isAbs : Bool
  hasDotDot : Bool
  hasSha256 : Bool
  isToolkitAlias : Bool
  inDataOrReleaseRoot : Bool
  deriving DecidableEq, Repr

def verifyNoSymlinks (p : SymlinkPathCheck) : Bool :=
  p.isAbs && (!p.hasDotDot) && (p.nlink == 1) &&
  (if p.hops == 0 then p.hasSha256
   else if p.hops == 1 then p.isToolkitAlias && (!p.inDataOrReleaseRoot)
   else false)

/-- Invariant F2: inside data or release roots, accepted paths never traverse symlinks or hardlinks. -/
theorem f2_data_root_forbids_all_symlinks_and_hardlinks (p : SymlinkPathCheck)
    (hRoot : p.inDataOrReleaseRoot = true)
    (hVer : verifyNoSymlinks p = true) :
    p.hops = 0 ∧ p.nlink = 1 ∧ p.hasSha256 = true ∧ p.hasDotDot = false := by
  unfold verifyNoSymlinks at hVer
  by_cases h0 : p.hops = 0
  · simp [h0] at hVer
    obtain ⟨⟨⟨_, hDot⟩, hNl⟩, hSha⟩ := hVer
    exact ⟨h0, hNl, hSha, hDot⟩
  · by_cases h1 : p.hops = 1
    · simp [h1, hRoot] at hVer
    · simp [h0, h1] at hVer

structure LedgerState where
  gen : Nat
  queueMib : Nat
  persistMib : Nat
  fenced : Bool
  deriving DecidableEq, Repr

def sparkReservableMib : Nat := 114688

def ledgerReserve (st : LedgerState) (mem ttl : Nat) (isPersist : Bool) : Option LedgerState :=
  if st.fenced || (mem == 0) then none
  else if (!isPersist) && ((ttl == 0) || (900 < ttl)) then none
  else if sparkReservableMib < st.queueMib + st.persistMib + mem then none
  else if isPersist then
    some { gen := st.gen + 1, queueMib := st.queueMib, persistMib := st.persistMib + mem, fenced := false }
  else
    some { gen := st.gen + 1, queueMib := st.queueMib + mem, persistMib := st.persistMib, fenced := false }

/-- Invariants F3, E31: unified reservation ledger preserves 114,688 MiB ceiling and <=900s queue TTL. -/
theorem f3_e31_ledger_reserve_preserves_ceiling (st st' : LedgerState) (mem ttl : Nat) (isP : Bool)
    (h : ledgerReserve st mem ttl isP = some st') :
    st'.queueMib + st'.persistMib ≤ sparkReservableMib ∧ st.fenced = false := by
  unfold ledgerReserve sparkReservableMib at *
  cases hf : st.fenced
  · by_cases hm : mem = 0
    · simp [hf, hm] at h
    · cases isP
      · by_cases hT0 : ttl = 0
        · subst hT0; simp [hf] at h
        · by_cases hT9 : 900 < ttl
          · simp [hf, hm, hT9] at h
          · by_cases hCap : 114688 < st.queueMib + st.persistMib + mem
            · simp [hf, hm, hT0, hT9, hCap] at h
            · simp [hf, hm, hT0, hT9, hCap] at h
              subst h; simp; omega
      · by_cases hCap : 114688 < st.queueMib + st.persistMib + mem
        · simp [hf, hm, hCap] at h
        · simp [hf, hm, hCap] at h
          subst h; simp; omega
  · simp [hf] at h

def ledgerRelease (st : LedgerState) (ownerGen relMib cgAlive devOps : Nat) (timedOut isPersist : Bool)
    : Bool × LedgerState :=
  if timedOut || (0 < cgAlive) || (0 < devOps) then
    (false, { st with fenced := true })
  else if (ownerGen != st.gen) || (relMib == 0) then
    (false, st)
  else if isPersist then
    if st.persistMib < relMib then (false, st)
    else (true, { st with gen := st.gen + 1, persistMib := st.persistMib - relMib })
  else
    if st.queueMib < relMib then (false, st)
    else (true, { st with gen := st.gen + 1, queueMib := st.queueMib - relMib })

/-- Invariants F3, E32: unverified device ops, live cgroup procs, or timeouts fence the node without freeing memory. -/
theorem f3_e32_release_fences_on_active_device_or_timeout
    (st : LedgerState) (og rm cg dv : Nat) (to ip : Bool)
    (hAct : to = true ∨ 0 < cg ∨ 0 < dv) :
    (ledgerRelease st og rm cg dv to ip).1 = false ∧
    (ledgerRelease st og rm cg dv to ip).2.fenced = true ∧
    (ledgerRelease st og rm cg dv to ip).2.queueMib = st.queueMib ∧
    (ledgerRelease st og rm cg dv to ip).2.persistMib = st.persistMib := by
  unfold ledgerRelease
  rcases hAct with hTo | hCg | hDv
  · simp [hTo]
  · have hCond : (to || decide (0 < cg) || decide (0 < dv)) = true := by
      cases to <;> simp [hCg]
    simp [hCond]
  · have hCond : (to || decide (0 < cg) || decide (0 < dv)) = true := by
      cases to <;> simp [hDv]
    simp [hCond]

def verifyReleaseManifest (dirty freeze hotpatch commitOk : Bool) (me mo pe po : Nat) : Bool :=
  (!dirty) && (!freeze) && (!hotpatch) && commitOk && (me == mo) && (pe == po)

/-- Invariants F4, E33: zero-drift release manifest requires clean non-frozen tree and exact digest equality. -/
theorem f4_e33_release_manifest_zero_drift (dirty freeze hotpatch commitOk : Bool) (me mo pe po : Nat) :
    verifyReleaseManifest dirty freeze hotpatch commitOk me mo pe po = true ↔
    (dirty = false ∧ freeze = false ∧ hotpatch = false ∧ commitOk = true ∧ me = mo ∧ pe = po) := by
  unfold verifyReleaseManifest
  cases dirty <;> cases freeze <;> cases hotpatch <;> cases commitOk <;> simp

def verifyIndependentGates (ciPass hwPass serialWaiver : Bool) : Bool :=
  (!serialWaiver) && ciPass && hwPass

/-- Invariant E34: CI and Spark hardware gates are independent and non-waivable. -/
theorem e34_independent_gates_conjunction (ci hw wv : Bool) :
    verifyIndependentGates ci hw wv = true ↔ (ci = true ∧ hw = true ∧ wv = false) := by
  unfold verifyIndependentGates
  cases ci <;> cases hw <;> cases wv <;> simp

def validateBudget (hp diskBp clk dcDkw facDkw cutoffDc clamp : Int) : Bool :=
  (clamp == 0) && (0 < hp) && (hp <= 104) && (diskBp <= 8500) &&
  (clk == 2000) && (dcDkw < 1200) && (facDkw < 1500) && (cutoffDc == 930)

/-- Invariants E4, F5: deployment budget pins 2,000 MHz GPU cap, 93.0 C cutoff (not 72.0 C), <=85.0% disk, <120.0 kW DC. -/
theorem e4_f5_budget_pins_2000mhz_and_93c (hp diskBp clk dcDkw facDkw cutoffDc clamp : Int)
    (h : validateBudget hp diskBp clk dcDkw facDkw cutoffDc clamp = true) :
    clk = 2000 ∧ cutoffDc = 930 ∧ cutoffDc ≠ 720 ∧ diskBp ≤ 8500 ∧ dcDkw < 1200 ∧ clamp = 0 := by
  unfold validateBudget at h
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  omega

def thermalRank : Nat → Nat
  | 0 => 0
  | 1 => 1
  | _ => 2

def thermalHardTrip (tempDc tlimDc nvmeDc wcDc dcDkw facDkw : Int) : Bool :=
  (930 <= tempDc) || (tlimDc <= 0) || (700 <= nvmeDc) ||
  (830 <= wcDc) || (1200 <= dcDkw) || (1500 <= facDkw)

def thermalStep (prev : Nat) (tempDc tlimDc nvmeDc wcDc dcDkw facDkw : Int) (reset : Bool) : Nat :=
  let latched := (prev == 2) && ((!reset) || (880 <= tempDc))
  if latched || thermalHardTrip tempDc tlimDc nvmeDc wcDc dcDkw facDkw then 2
  else if (910 <= tempDc) || ((prev == 1) && (880 <= tempDc)) then 1
  else 0

/-- Invariant F5: thermal governor enforces 93.0 C / 70.0 C NVMe / 120.0 kW hard cutoff and [88.0 C, 91.0 C) shed hysteresis. -/
theorem f5_thermal_monotonic_cutoff_and_hysteresis
    (prev : Nat) (tempDc tlimDc nvmeDc wcDc dcDkw facDkw : Int) (reset : Bool) :
    ((930 ≤ tempDc ∨ 700 ≤ nvmeDc ∨ 1200 ≤ dcDkw) →
      thermalStep prev tempDc tlimDc nvmeDc wcDc dcDkw facDkw reset = 2) ∧
    (prev = 1 → 880 ≤ tempDc →
      1 ≤ thermalStep prev tempDc tlimDc nvmeDc wcDc dcDkw facDkw reset) ∧
    (prev = 2 → reset = false →
      thermalStep prev tempDc tlimDc nvmeDc wcDc dcDkw facDkw reset = 2) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hTrip
    unfold thermalStep thermalHardTrip
    rcases hTrip with hT | hN | hB
    · have ht : decide (930 ≤ tempDc) = true := decide_eq_true hT
      simp [ht]
    · have hn : decide (700 ≤ nvmeDc) = true := decide_eq_true hN
      simp [hn]
    · have hb : decide (1200 ≤ dcDkw) = true := decide_eq_true hB
      simp [hb]
  · intro hPrev h88
    subst hPrev
    unfold thermalStep
    have hDec : decide (880 ≤ tempDc) = true := decide_eq_true h88
    by_cases hHt : thermalHardTrip tempDc tlimDc nvmeDc wcDc dcDkw facDkw = true <;> simp [hDec, hHt]
  · intro hPrev hRst
    subst hPrev hRst
    unfold thermalStep
    simp

def coldArchiveFlockSync (lastSeq cas writers reqSeq omenHot : Nat) (flockHeld digestOk appendOnly : Bool)
    : Option (Nat × Nat) :=
  if (omenHot != 0) || (!flockHeld) || (writers != 0) then none
  else if (!digestOk) || (!appendOnly) || (reqSeq <= lastSeq) then none
  else some (reqSeq, cas + 1)

/-- Invariants F6, M12: omen5090 cold-archive sync requires 0 hot listeners, exclusive flock, and monotonic seq. -/
theorem f6_m12_omen5090_cold_flock_exclusivity
    (ls cas wr rs oh seq' cas' : Nat) (fl dg ap : Bool)
    (h : coldArchiveFlockSync ls cas wr rs oh fl dg ap = some (seq', cas')) :
    oh = 0 ∧ fl = true ∧ wr = 0 ∧ dg = true ∧ ap = true ∧ ls < seq' ∧ cas' = cas + 1 := by
  unfold coldArchiveFlockSync at h
  by_cases hOh : oh = 0
  · subst hOh
    cases fl
    · simp at h
    · by_cases hWr : wr = 0
      · subst hWr
        cases dg
        · simp at h
        · cases ap
          · simp at h
          · by_cases hLe : rs ≤ ls
            · simp [hLe] at h
            · simp [hLe] at h
              obtain ⟨rfl, rfl⟩ := h
              exact ⟨rfl, rfl, rfl, rfl, rfl, by omega, rfl⟩
      · have hNe : (wr != 0) = true := bne_iff_ne.mpr hWr
        simp [hNe] at h
  · have hNe : (oh != 0) = true := bne_iff_ne.mpr hOh
    simp [hNe] at h

def checkProtectedLanes (fleet5 protLease prefillExcl disruptive highPrefill : Bool) : Bool :=
  (!((fleet5 || protLease) && disruptive)) && (!(prefillExcl && highPrefill))

/-- Invariant F7: Fleet 5 / protected leases block disruptive soak work, and lenovo9 blocks high-intensity prefill. -/
theorem f7_protected_lanes_fenced (f5 pr ex dis hp : Bool)
    (h : checkProtectedLanes f5 pr ex dis hp = true) :
    ((f5 = true ∨ pr = true) → dis = false) ∧ (ex = true → hp = false) := by
  unfold checkProtectedLanes at h
  cases f5 <;> cases pr <;> cases ex <;> cases dis <;> cases hp <;> simp at h ⊢

def m5uAccept (idx workKind : Nat) : Bool :=
  if 7 < idx then false
  else if idx <= 1 then workKind == 1
  else workKind == 2

/-- Invariant F8: M5-Ultra roles partition disjointly into m5u0..m5u1 (Metal=1) and m5u2..m5u7 (Plane-C=2). -/
theorem f8_m5u_partition_disjoint (idx : Nat) (hIdx : idx ≤ 7) :
    ¬(m5uAccept idx 1 = true ∧ m5uAccept idx 2 = true) ∧
    (idx ≤ 1 ↔ m5uAccept idx 1 = true) ∧
    (2 ≤ idx ↔ m5uAccept idx 2 = true) := by
  unfold m5uAccept
  have hNot7 : ¬(7 < idx) := by omega
  by_cases h01 : idx ≤ 1 <;> simp [hNot7, h01] <;> omega

structure McpState where
  lastSeq : Nat
  lastReq : Nat
  lastRcpt : Nat
  effects : Nat
  deriving DecidableEq, Repr

def mcpDispatch (st : McpState) (seq rh nowS expS : Nat) (leaseOk freeze sealed : Bool)
    : Option (McpState × Nat × Bool) :=
  if (!leaseOk) || (expS < nowS) || freeze || sealed || (seq == 0) then none
  else if seq == st.lastSeq then
    if rh == st.lastReq then some (st, st.lastRcpt, true) else none
  else if seq < st.lastSeq then none
  else
    let rcpt := st.lastRcpt + seq + rh + 1
    let st' : McpState := { lastSeq := seq, lastReq := rh, lastRcpt := rcpt, effects := st.effects + 1 }
    some (st', rcpt, false)

/-- Invariant F9: audited MCP dispatch rejects frozen/expired targets and is idempotent under replay. -/
theorem f9_mcp_dispatch_replay_idempotent
    (st st1 : McpState) (seq rh nowS expS rcpt1 : Nat) (leaseOk freeze sealed rep1 : Bool)
    (h : mcpDispatch st seq rh nowS expS leaseOk freeze sealed = some (st1, rcpt1, rep1)) :
    freeze = false ∧ sealed = false ∧ leaseOk = true ∧ nowS ≤ expS ∧
    mcpDispatch st1 seq rh nowS expS leaseOk freeze sealed = some (st1, rcpt1, true) := by
  unfold mcpDispatch at *
  cases leaseOk
  · simp at h
  · cases freeze
    · cases sealed
      · by_cases hExp : expS < nowS
        · simp [hExp] at h
        · by_cases hS0 : seq = 0
          · subst hS0; simp [hExp] at h
          · by_cases hEq : seq = st.lastSeq
            · subst hEq
              by_cases hRh : rh = st.lastReq
              · simp [hExp, hS0, hRh] at h
                obtain ⟨hSt, hRc, _⟩ := h
                subst hSt hRc
                exact ⟨rfl, rfl, rfl, by omega, by simp [hExp, hS0, hRh]⟩
              · simp [hExp, hS0, hRh] at h
            · by_cases hLt : seq < st.lastSeq
              · simp [hExp, hS0, hEq, hLt] at h
              · simp [hExp, hS0, hEq, hLt] at h
                obtain ⟨hSt, hRc, _⟩ := h
                subst hSt hRc
                exact ⟨rfl, rfl, rfl, by omega, by simp [hExp, hS0]⟩
      · simp at h
    · simp at h

def mcpEmitDigest (prevSeq rawLen : Nat) : Nat × Nat × Bool :=
  if 960 < rawLen then (prevSeq + 1, 960, true) else (prevSeq + 1, rawLen, false)

/-- Invariant F10: shadow-manager digest payload never exceeds 960 bytes and increments sequence monotonically. -/
theorem f10_mcp_digest_bounded_960 (prevSeq rawLen : Nat) :
    (mcpEmitDigest prevSeq rawLen).2.1 ≤ 960 ∧ (mcpEmitDigest prevSeq rawLen).1 = prevSeq + 1 := by
  unfold mcpEmitDigest
  split <;> simp <;> omega

structure DualSlotState where
  gen : Nat
  packHash : Nat
  activeSlot : Nat
  rollbacks : Nat
  deriving DecidableEq, Repr

def dualSlotValid (active ch tgt expS stgS ms : Nat) (csum qsc : Bool) : Bool :=
  (tgt == 1 - active) && (0 < expS) && (stgS == expS) &&
  csum && qsc && (0 < ch) && (ms <= 1800)

def dualSlotFlip (st : DualSlotState) (ch tgt expS stgS ms : Nat) (csum qsc : Bool) : Bool × DualSlotState :=
  if !(st.activeSlot <= 1) then (false, st)
  else if dualSlotValid st.activeSlot ch tgt expS stgS ms csum qsc then
    (true, { gen := st.gen + 1, packHash := ch, activeSlot := 1 - st.activeSlot, rollbacks := st.rollbacks })
  else
    (false, { st with rollbacks := st.rollbacks + 1 })

/-- Invariant T6: dual-slot weight flip commits atomically in <=1,800 ms or rolls back preserving active slot/hash/gen. -/
theorem t6_dual_slot_atomic_or_rollback
    (st : DualSlotState) (ch tgt expS stgS ms : Nat) (csum qsc : Bool)
    (hAct : st.activeSlot ≤ 1) :
    let res := dualSlotFlip st ch tgt expS stgS ms csum qsc
    (res.1 = true →
      res.2.activeSlot = 1 - st.activeSlot ∧ res.2.packHash = ch ∧
      res.2.gen = st.gen + 1 ∧ ms ≤ 1800 ∧ stgS = expS ∧ csum = true) ∧
    (res.1 = false →
      res.2.activeSlot = st.activeSlot ∧ res.2.packHash = st.packHash ∧
      res.2.gen = st.gen ∧ res.2.rollbacks = st.rollbacks + 1) := by
  dsimp only
  unfold dualSlotFlip
  have hDec : decide (st.activeSlot ≤ 1) = true := decide_eq_true hAct
  simp [hDec]
  by_cases hV : dualSlotValid st.activeSlot ch tgt expS stgS ms csum qsc = true
  · simp [hV]
    unfold dualSlotValid at hV
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hV
    simp_all
  · simp [hV]

end SparkPipe.FleetSysadmin

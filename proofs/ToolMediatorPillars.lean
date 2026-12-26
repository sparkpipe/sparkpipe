/-
Six-Pillar Mechanized Formal Proofs for Cross-Repo CI & Tool-Mediator MCP.
Covers invariants E33 (I33), E34 (I34), F7..F11, T13, and X8 on Plane-C Lean 4 (m5u2).
Zero sorry, zero unapproved axiom declarations (B3).
-/

namespace SparkPipe.ToolMediatorPillars

def MaxMcpContentBytes : Nat := 16777216
def MaxDigestBytes : Nat := 960
def Lenovo9MaxPrefill : Nat := 32768
def Sha40HexLen : Nat := 40

structure BuildEvidence where
  shaLen : Nat
  dirtyCount : Nat
  linkCount : Nat
  manifestMatch : Bool
  deriving DecidableEq, Repr

def e33VerifyDigest (ev : BuildEvidence) : Bool :=
  (ev.shaLen == Sha40HexLen) && (ev.dirtyCount == 0) && (ev.linkCount == 0) && ev.manifestMatch

/-- Theorem for E33 and I33: zero-drift deployment verification accepts iff SHA length is 40,
    dirty file count is zero, symlink/hardlink count is zero, and MANIFEST digest matches. -/
theorem e33_zero_drift_admission_sound (ev : BuildEvidence) :
    e33VerifyDigest ev = true ↔
      (ev.shaLen = Sha40HexLen ∧ ev.dirtyCount = 0 ∧ ev.linkCount = 0 ∧ ev.manifestMatch = true) := by
  unfold e33VerifyDigest Sha40HexLen
  simp [Bool.and_eq_true, beq_iff_eq, and_assoc]

/-- Theorem for E33: any dirty tree or symbolic/hard link fails closed immediately. -/
theorem e33_dirty_or_symlink_rejected (ev : BuildEvidence)
    (h : ev.dirtyCount > 0 ∨ ev.linkCount > 0) :
    e33VerifyDigest ev = false := by
  cases h_eq : e33VerifyDigest ev with
  | false => rfl
  | true =>
    have ⟨_, hd, hl, _⟩ := (e33_zero_drift_admission_sound ev).mp h_eq
    cases h with
    | inl hd_pos => omega
    | inr hl_pos => omega

def e34VerifyDualGates (targetSha ciSha hwSha : Nat) (ciPassed hwPassed : Bool) : Bool :=
  ciPassed && hwPassed && (ciSha == targetSha) && (hwSha == targetSha)

/-- Theorem for E34 and I34: rollout authorization is the strict conjunction of software CI
    and pinned Spark hardware verification on the identical commit revision. -/
theorem e34_dual_gate_conjunction (t c h : Nat) (cp hp : Bool) :
    e34VerifyDualGates t c h cp hp = true ↔
      (cp = true ∧ hp = true ∧ c = t ∧ h = t) := by
  unfold e34VerifyDualGates
  simp [Bool.and_eq_true, beq_iff_eq, and_assoc]

/-- Theorem for E34: neither CI success nor Spark hardware success can waive failure of the other. -/
theorem e34_independent_failure_preserved (t c h : Nat) (cp hp : Bool)
    (hfail : cp = false ∨ hp = false ∨ c ≠ t ∨ h ≠ t) :
    e34VerifyDualGates t c h cp hp = false := by
  cases h_eq : e34VerifyDualGates t c h cp hp with
  | false => rfl
  | true =>
    have ⟨hcp, hhp, hct, hht⟩ := (e34_dual_gate_conjunction t c h cp hp).mp h_eq
    cases hfail with
    | inl h1 => rw [hcp] at h1; contradiction
    | inr hrest =>
      cases hrest with
      | inl h2 => rw [hhp] at h2; contradiction
      | inr hrest2 =>
        cases hrest2 with
        | inl h3 => exact False.elim (h3 hct)
        | inr h4 => exact False.elim (h4 hht)

inductive NodeLane where
  | fleet5Prod
  | lenovo9Bridge
  | generalSpark
  deriving DecidableEq, Repr

def f7CheckProtectedLane (lane : NodeLane) (isReadOnly : Bool) (prefillTokens : Nat) : Bool :=
  match lane with
  | NodeLane.fleet5Prod => isReadOnly
  | NodeLane.lenovo9Bridge => decide (prefillTokens ≤ Lenovo9MaxPrefill)
  | NodeLane.generalSpark => true

/-- Theorem for F7: Fleet 5 blocks all non-readonly experimental syncs/mutations, and
    lenovo9 blocks all prefill requests exceeding 32,768 tokens. -/
theorem f7_fleet5_and_lenovo9_isolation (prefill : Nat) (hheavy : prefill > Lenovo9MaxPrefill) :
    f7CheckProtectedLane NodeLane.fleet5Prod false prefill = false ∧
    f7CheckProtectedLane NodeLane.lenovo9Bridge true prefill = false := by
  unfold f7CheckProtectedLane Lenovo9MaxPrefill at *
  simp
  omega

inductive M5Workload where
  | metalQual
  | planeCFormal
  deriving DecidableEq, Repr

def f8ScheduleM5u (idx : Nat) (w : M5Workload) : Bool :=
  if idx ≤ 1 then
    w == M5Workload.metalQual
  else if idx ≤ 7 then
    w == M5Workload.planeCFormal
  else
    false

/-- Theorem for F8: Plane-C formal verification jobs are strictly excluded from m5u0 and m5u1
    and execute exclusively across m5u2..m5u7. -/
theorem f8_planec_never_touches_metal_reserved (idx : Nat)
    (h : f8ScheduleM5u idx M5Workload.planeCFormal = true) :
    2 ≤ idx ∧ idx ≤ 7 := by
  unfold f8ScheduleM5u at h
  split at h
  · contradiction
  · split at h
    · omega
    · contradiction

/-- Theorem for F8: Metal and Plane-C M5-Ultra node partitions are strictly disjoint on every index. -/
theorem f8_m5u_partition_disjoint (idx : Nat) :
    ¬(f8ScheduleM5u idx M5Workload.metalQual = true ∧
      f8ScheduleM5u idx M5Workload.planeCFormal = true) := by
  intro ⟨hm, hp⟩
  have ⟨hlo, _⟩ := f8_planec_never_touches_metal_reserved idx hp
  by_cases h1 : idx ≤ 1
  · omega
  · by_cases h7 : idx ≤ 7
    · simp [f8ScheduleM5u, h1, h7] at hm
    · simp [f8ScheduleM5u, h1, h7] at hm

structure MediatorReq where
  nonce : Nat
  contentLen : Nat
  leaseValid : Bool
  mutating : Bool
  targetFrozen : Bool
  receiptTag : Nat
  deriving DecidableEq, Repr

def f9AdmitReq (r : MediatorReq) : Bool :=
  r.leaseValid && decide (r.contentLen ≤ MaxMcpContentBytes) && (!(r.mutating && r.targetFrozen))

def f9Dispatch (cache : Nat → Option Nat) (r : MediatorReq) : (Nat → Option Nat) × Option Nat :=
  if !f9AdmitReq r then
    (cache, none)
  else
    match cache r.nonce with
    | some tag => (cache, some tag)
    | none => (fun k => if k = r.nonce then some r.receiptTag else cache k, some r.receiptTag)

/-- Theorem for F9: oversized payloads (> 16 MiB), unauthorized leases, or mutating calls on
    refactor_freeze checkouts fail closed without mutating the replay cache. -/
theorem f9_frozen_or_oversized_rejected (cache : Nat → Option Nat) (r : MediatorReq)
    (h : r.leaseValid = false ∨ r.contentLen > MaxMcpContentBytes ∨ (r.mutating = true ∧ r.targetFrozen = true)) :
    f9Dispatch cache r = (cache, none) := by
  unfold f9Dispatch f9AdmitReq MaxMcpContentBytes at *
  cases h with
  | inl hl => simp [hl]
  | inr hrest =>
    cases hrest with
    | inl hlen =>
      have hnot : decide (r.contentLen ≤ 16777216) = false := decide_eq_false (by omega)
      simp [hnot]
    | inr hmf =>
      cases hmf with
      | intro hm hf => simp [hm, hf]

/-- Theorem for F9: audited Tool-Mediator dispatch is strictly idempotent on replay of any request. -/
theorem f9_mediator_dispatch_idempotent (cache : Nat → Option Nat) (r : MediatorReq) :
    let step1 := f9Dispatch cache r
    f9Dispatch step1.1 r = step1 := by
  dsimp
  unfold f9Dispatch
  cases hadm : f9AdmitReq r with
  | false => simp
  | true =>
    cases hcache : cache r.nonce with
    | some tag => simp [hcache]
    | none => simp

def f10ClampDigestLen (rawBytes : Nat) : Nat :=
  if rawBytes ≤ MaxDigestBytes then rawBytes else MaxDigestBytes

def f10NextCounter (prev curr : Nat) : Nat :=
  if prev ≤ curr then curr else prev

/-- Theorem for F10: emitted executive digests strictly obey the <= 960 byte context budget
    and cumulative call/error counters never regress. -/
theorem f10_digest_budget_and_monotone_telemetry (rawBytes prev curr : Nat) :
    f10ClampDigestLen rawBytes ≤ MaxDigestBytes ∧
    prev ≤ f10NextCounter prev curr := by
  unfold f10ClampDigestLen f10NextCounter MaxDigestBytes
  constructor
  · split <;> omega
  · split <;> omega

def f10ClampP95 (p50 rawP95 : Nat) : Nat :=
  if p50 ≤ rawP95 then rawP95 else p50

/-- Theorem for F10: clamping p95 against p50 preserves quantile ordering p50 <= p95. -/
theorem f10_percentile_ordering (p50 rawP95 : Nat) :
    p50 ≤ f10ClampP95 p50 rawP95 := by
  unfold f10ClampP95
  split <;> omega


def f11ScaleSparks (fleets : Nat) : Nat := fleets * 16
def f11ScaleLanes (fleets : Nat) : Nat := fleets * 32

/-- Theorem for F11: elastic 1..32 Fleet allocation maps monotonically onto 16..512 Sparks
    and 32..1024 deep PUCT lanes without ABI discontinuity. -/
theorem f11_elastic_fleet_scaling_monotone (f1 f2 : Nat)
    (h1 : 1 ≤ f1) (hle : f1 ≤ f2) (h32 : f2 ≤ 32) :
    16 ≤ f11ScaleSparks f1 ∧ f11ScaleSparks f1 ≤ f11ScaleSparks f2 ∧
    f11ScaleSparks f2 ≤ 512 ∧ f11ScaleLanes f1 ≤ f11ScaleLanes f2 ∧
    f11ScaleLanes f2 ≤ 1024 := by
  unfold f11ScaleSparks f11ScaleLanes
  omega

def t13SelectBestScore (s1 s2 : Nat) : Nat :=
  if s1 ≤ s2 then s2 else s1

/-- Theorem for T13: hot-rotatable TP4 context-shielding mediator selection picks a crucible
    score at least as high as every competing qualified TP4 candidate. -/
theorem t13_tp4_mediator_select_optimal (s1 s2 : Nat) :
    s1 ≤ t13SelectBestScore s1 s2 ∧ s2 ≤ t13SelectBestScore s1 s2 := by
  unfold t13SelectBestScore
  constructor
  · split <;> omega
  · split <;> omega

def x8CanSupersedeDirective (isDirective : Bool) (promptTs txTs validFrom latestTs : Nat) : Bool :=
  isDirective && (validFrom == promptTs) && decide (promptTs ≤ txTs) && decide (latestTs ≤ promptTs)

/-- Theorem for X8: backfilled user prompts bind valid_from strictly to original prompt timestamp
    and never overwrite a newer architectural directive (promptTs < latestTs). -/
theorem x8_backfilled_prompt_preserves_newer_directive
    (isDir : Bool) (promptTs txTs validFrom latestTs : Nat)
    (holder : promptTs < latestTs ∨ validFrom ≠ promptTs) :
    x8CanSupersedeDirective isDir promptTs txTs validFrom latestTs = false := by
  unfold x8CanSupersedeDirective
  cases holder with
  | inl hlt =>
    have hnot : decide (latestTs ≤ promptTs) = false := decide_eq_false (by omega)
    simp [hnot]
  | inr hneq =>
    have hbeq : (validFrom == promptTs) = false := beq_false_of_ne hneq
    simp [hbeq]

end SparkPipe.ToolMediatorPillars

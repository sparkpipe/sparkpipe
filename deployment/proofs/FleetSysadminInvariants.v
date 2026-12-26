(* Six-Pillar Sysadmin & Infrastructure Formal Proofs.
   Covers Family F (F1..F10) and Deployment Ledger (E4, E31..E34, T6, M12).
   Verified with Rocq 9 on Plane-C m5u3 (complete mechanized proofs, zero unproved postulates). *)

From Stdlib Require Import ZArith Lia Bool.
Local Open Scope Z_scope.
Local Open Scope bool_scope.


Record NodeBaseline := mkNodeBaseline {
  nb_mem_kb : Z;
  nb_cuda_libs : Z;
  nb_raid_mounts : Z;
  nb_hugepages_1g : Z;
  nb_dirty_mib : Z;
  nb_dirty_bg_mib : Z;
  nb_flags_armed : bool
}.

Definition verify_node_baseline_b (b : NodeBaseline) : bool :=
  nb_flags_armed b &&
  Z.eqb (nb_cuda_libs b) 0 &&
  Z.eqb (nb_raid_mounts b) 0 &&
  Z.leb 104 (nb_hugepages_1g b) &&
  Z.leb 127000000 (nb_mem_kb b) &&
  Z.ltb 0 (nb_dirty_mib b) && Z.leb (nb_dirty_mib b) 4096 &&
  Z.ltb 0 (nb_dirty_bg_mib b) && Z.leb (nb_dirty_bg_mib b) 512.

(* Invariant F1: Zero-CUDA, Zero-RAID, >=104x1G hugepages, and dirty-page caps hold on accepted host baselines. *)
Theorem f1_node_baseline_zero_cuda_zero_raid_sound :
  forall b : NodeBaseline,
    verify_node_baseline_b b = true ->
    nb_cuda_libs b = 0 /\ nb_raid_mounts b = 0 /\
    104 <= nb_hugepages_1g b /\ 127000000 <= nb_mem_kb b /\
    nb_dirty_mib b <= 4096 /\ nb_dirty_bg_mib b <= 512.
Proof.
  intros b H. unfold verify_node_baseline_b in H.
  repeat rewrite andb_true_iff in H.
  destruct H as [[[[[[[[_ Hc] Hr] Hhp] Hm] _] Hd] _] Hb].
  apply Z.eqb_eq in Hc. apply Z.eqb_eq in Hr.
  apply Z.leb_le in Hhp. apply Z.leb_le in Hm.
  apply Z.leb_le in Hd. apply Z.leb_le in Hb.
  repeat (refine (conj _ _)); assumption.
Qed.

Record SymlinkPath := mkSymlinkPath {
  sp_hops : Z;
  sp_nlink : Z;
  sp_abs : bool;
  sp_dotdot : bool;
  sp_sha256 : bool;
  sp_toolkit_alias : bool;
  sp_in_data_root : bool
}.

Definition verify_no_symlinks_b (p : SymlinkPath) : bool :=
  sp_abs p && negb (sp_dotdot p) && Z.eqb (sp_nlink p) 1 &&
  (if Z.eqb (sp_hops p) 0 then sp_sha256 p
   else if Z.eqb (sp_hops p) 1 then sp_toolkit_alias p && negb (sp_in_data_root p)
   else false).

(* Invariant F2: inside data or release roots, accepted paths never traverse symbolic links or hardlink aliases. *)
Theorem f2_data_root_forbids_all_symlinks_and_hardlinks :
  forall p : SymlinkPath,
    sp_in_data_root p = true ->
    verify_no_symlinks_b p = true ->
    sp_hops p = 0 /\ sp_nlink p = 1 /\ sp_sha256 p = true /\ sp_dotdot p = false.
Proof.
  intros p Hroot Hver. unfold verify_no_symlinks_b in Hver.
  repeat rewrite andb_true_iff in Hver.
  destruct Hver as [[[Habs Hdot] Hnl] Hbr].
  apply negb_true_iff in Hdot. apply Z.eqb_eq in Hnl.
  destruct (Z.eqb (sp_hops p) 0) eqn:Hh0.
  - apply Z.eqb_eq in Hh0. repeat (refine (conj _ _)); assumption.
  - destruct (Z.eqb (sp_hops p) 1) eqn:Hh1.
    + rewrite Hroot in Hbr. simpl in Hbr. rewrite andb_false_r in Hbr. discriminate.
    + discriminate.
Qed.

Record LedgerState := mkLedgerState {
  ls_gen : Z;
  ls_q_mib : Z;
  ls_p_mib : Z;
  ls_fenced : bool
}.

Definition spark_reservable_mib : Z := 114688.

Definition ledger_reserve (st : LedgerState) (mem ttl : Z) (is_p : bool) : option LedgerState :=
  if ls_fenced st || Z.leb mem 0 then None
  else if negb is_p && (Z.leb ttl 0 || Z.ltb 900 ttl) then None
  else if Z.ltb spark_reservable_mib (ls_q_mib st + ls_p_mib st + mem) then None
  else if is_p then Some (mkLedgerState (ls_gen st + 1) (ls_q_mib st) (ls_p_mib st + mem) false)
  else Some (mkLedgerState (ls_gen st + 1) (ls_q_mib st + mem) (ls_p_mib st) false).

(* Invariants F3, E31: unified reservation ledger bounds queue + persistent memory at 114,688 MiB and queue TTL <= 900s. *)
Theorem f3_e31_ledger_reserve_preserves_ceiling_and_ttl :
  forall st st' mem ttl is_p,
    0 <= ls_q_mib st -> 0 <= ls_p_mib st ->
    ledger_reserve st mem ttl is_p = Some st' ->
    ls_q_mib st' + ls_p_mib st' <= spark_reservable_mib /\
    ls_fenced st = false /\
    (is_p = false -> 1 <= ttl <= 900).
Proof.
  intros st st' mem ttl is_p Hq0 Hp0 H. unfold ledger_reserve, spark_reservable_mib in *.
  destruct (ls_fenced st) eqn:Hf; [simpl in H; discriminate |].
  destruct (Z.leb mem 0) eqn:Hm; [simpl in H; discriminate |].
  destruct is_p eqn:Hp; simpl in H.
  - destruct (Z.ltb 114688 (ls_q_mib st + ls_p_mib st + mem)) eqn:Hcap; [discriminate |].
    apply Z.ltb_ge in Hcap. inversion H; subst; clear H. simpl.
    refine (conj _ (conj _ _)); [lia | reflexivity | intros Hbad; discriminate].
  - destruct (Z.leb ttl 0) eqn:Ht0; [simpl in H; discriminate |].
    destruct (Z.ltb 900 ttl) eqn:Ht9; [simpl in H; discriminate |].
    destruct (Z.ltb 114688 (ls_q_mib st + ls_p_mib st + mem)) eqn:Hcap; [discriminate |].
    apply Z.leb_gt in Ht0. apply Z.ltb_ge in Ht9. apply Z.ltb_ge in Hcap.
    inversion H; subst; clear H. simpl.
    refine (conj _ (conj _ _)); [lia | reflexivity | intros _; split; lia].
Qed.

Definition ledger_release (st : LedgerState) (og rm cg dv : Z) (timed_out is_p : bool) : bool * LedgerState :=
  if timed_out || Z.ltb 0 cg || Z.ltb 0 dv then
    (false, mkLedgerState (ls_gen st) (ls_q_mib st) (ls_p_mib st) true)
  else if negb (Z.eqb og (ls_gen st)) || Z.leb rm 0 then (false, st)
  else if is_p then
    if Z.ltb (ls_p_mib st) rm then (false, st)
    else (true, mkLedgerState (ls_gen st + 1) (ls_q_mib st) (ls_p_mib st - rm) (ls_fenced st))
  else
    if Z.ltb (ls_q_mib st) rm then (false, st)
    else (true, mkLedgerState (ls_gen st + 1) (ls_q_mib st - rm) (ls_p_mib st) (ls_fenced st)).

(* Invariants F3, E32: active cgroup processes, active device ops, or timeouts fence the node without freeing memory. *)
Theorem f3_e32_release_requires_terminal_cgroup_and_device_lifetime :
  forall st og rm cg dv timed_out is_p,
    (timed_out = true \/ 0 < cg \/ 0 < dv) ->
    fst (ledger_release st og rm cg dv timed_out is_p) = false /\
    ls_fenced (snd (ledger_release st og rm cg dv timed_out is_p)) = true /\
    ls_q_mib (snd (ledger_release st og rm cg dv timed_out is_p)) = ls_q_mib st /\
    ls_p_mib (snd (ledger_release st og rm cg dv timed_out is_p)) = ls_p_mib st.
Proof.
  intros st og rm cg dv timed_out is_p Hact. unfold ledger_release.
  assert (Hcond : (timed_out || Z.ltb 0 cg || Z.ltb 0 dv) = true).
  { destruct Hact as [Ht | [Hcg | Hdv]].
    - subst. reflexivity.
    - apply Z.ltb_lt in Hcg. rewrite Hcg. destruct timed_out; reflexivity.
    - apply Z.ltb_lt in Hdv. rewrite Hdv. rewrite orb_true_r. reflexivity. }
  rewrite Hcond. simpl. repeat (refine (conj _ _)); reflexivity.
Qed.

Definition verify_release_manifest_b (dirty freeze hotpatch commit_ok : bool) (me mo pe po : Z) : bool :=
  negb dirty && negb freeze && negb hotpatch && commit_ok && Z.eqb me mo && Z.eqb pe po.

(* Invariants F4, E33: zero-drift release manifest requires clean non-frozen tree and exact digest match. *)
Theorem f4_e33_release_manifest_zero_drift_exact :
  forall dirty freeze hotpatch commit_ok me mo pe po,
    verify_release_manifest_b dirty freeze hotpatch commit_ok me mo pe po = true ->
    dirty = false /\ freeze = false /\ hotpatch = false /\ commit_ok = true /\ me = mo /\ pe = po.
Proof.
  intros dirty freeze hotpatch commit_ok me mo pe po H.
  unfold verify_release_manifest_b in H. repeat rewrite andb_true_iff in H.
  destruct H as [[[[[Hd Hf] Hh] Hc] Hm] Hp].
  apply negb_true_iff in Hd. apply negb_true_iff in Hf. apply negb_true_iff in Hh.
  apply Z.eqb_eq in Hm. apply Z.eqb_eq in Hp.
  repeat (refine (conj _ _)); assumption.
Qed.

Definition verify_independent_gates_b (ci hw waiver : bool) : bool :=
  negb waiver && ci && hw.

(* Invariant E34: CI and Spark hardware qualification gates are independent and non-waivable. *)
Theorem e34_independent_gates_no_cross_waiver :
  forall ci hw waiver,
    verify_independent_gates_b ci hw waiver = true <->
    (ci = true /\ hw = true /\ waiver = false).
Proof.
  intros ci hw waiver. unfold verify_independent_gates_b.
  destruct ci, hw, waiver; simpl; split; intros H;
    try reflexivity; try discriminate;
    try (exact (conj eq_refl (conj eq_refl eq_refl)));
    destruct H as [H1 [H2 H3]]; discriminate.
Qed.

Definition validate_budget_b (hp disk_bp clk dc_dkw fac_dkw cutoff_dc clamp : Z) : bool :=
  Z.eqb clamp 0 && Z.ltb 0 hp && Z.leb hp 104 && Z.leb disk_bp 8500 &&
  Z.eqb clk 2000 && Z.ltb dc_dkw 1200 && Z.ltb fac_dkw 1500 && Z.eqb cutoff_dc 930.

(* Invariants E4, F5: deployment budget pins 2,000 MHz GPU cap, 93.0 C cutoff (rejecting 72.0 C), <=85.0% disk, and <120.0 kW DC. *)
Theorem e4_f5_deployment_budget_pins_2000mhz_and_rejects_72c :
  forall hp disk_bp clk dc_dkw fac_dkw cutoff_dc clamp,
    validate_budget_b hp disk_bp clk dc_dkw fac_dkw cutoff_dc clamp = true ->
    clk = 2000 /\ cutoff_dc = 930 /\ cutoff_dc <> 720 /\
    disk_bp <= 8500 /\ dc_dkw < 1200 /\ fac_dkw < 1500 /\ clamp = 0.
Proof.
  intros hp disk_bp clk dc_dkw fac_dkw cutoff_dc clamp H.
  unfold validate_budget_b in H. repeat rewrite andb_true_iff in H.
  destruct H as [[[[[[[Hcl _] _] Hdisk] Hclk] Hdc] Hfac] Hcut].
  apply Z.eqb_eq in Hcl. apply Z.leb_le in Hdisk. apply Z.eqb_eq in Hclk.
  apply Z.ltb_lt in Hdc. apply Z.ltb_lt in Hfac. apply Z.eqb_eq in Hcut.
  repeat (refine (conj _ _)); lia.
Qed.

Definition thermal_hard_trip_b (temp_dc tlim_dc nvme_dc wc_dc dc_dkw fac_dkw : Z) : bool :=
  Z.leb 930 temp_dc || Z.leb tlim_dc 0 || Z.leb 700 nvme_dc ||
  Z.leb 830 wc_dc || Z.leb 1200 dc_dkw || Z.leb 1500 fac_dkw.

Definition thermal_step (prev temp_dc tlim_dc nvme_dc wc_dc dc_dkw fac_dkw : Z) (reset : bool) : Z :=
  let latched := Z.eqb prev 2 && (negb reset || Z.leb 880 temp_dc) in
  if latched || thermal_hard_trip_b temp_dc tlim_dc nvme_dc wc_dc dc_dkw fac_dkw then 2
  else if Z.leb 910 temp_dc || (Z.eqb prev 1 && Z.leb 880 temp_dc) then 1
  else 0.

(* Invariant F5: monotonic thermal/NVMe/breaker governor enforces 93.0 C / 70.0 C / 120.0 kW cutoff and [88.0 C, 91.0 C) shed hysteresis. *)
Theorem f5_thermal_governor_monotonic_safety_and_hysteresis :
  forall prev temp_dc tlim_dc nvme_dc wc_dc dc_dkw fac_dkw reset,
    ((930 <= temp_dc \/ 700 <= nvme_dc \/ 1200 <= dc_dkw) ->
      thermal_step prev temp_dc tlim_dc nvme_dc wc_dc dc_dkw fac_dkw reset = 2) /\
    (prev = 1 -> 880 <= temp_dc ->
      1 <= thermal_step prev temp_dc tlim_dc nvme_dc wc_dc dc_dkw fac_dkw reset) /\
    (prev = 2 -> reset = false ->
      thermal_step prev temp_dc tlim_dc nvme_dc wc_dc dc_dkw fac_dkw reset = 2).
Proof.
  intros prev temp_dc tlim_dc nvme_dc wc_dc dc_dkw fac_dkw reset.
  repeat (refine (conj _ _)).
  - intros Htrip. unfold thermal_step.
    assert (Hht : thermal_hard_trip_b temp_dc tlim_dc nvme_dc wc_dc dc_dkw fac_dkw = true).
    { unfold thermal_hard_trip_b. destruct Htrip as [Ht | [Hn | Hb]].
      - apply Z.leb_le in Ht. rewrite Ht. reflexivity.
      - apply Z.leb_le in Hn. rewrite Hn.
        destruct (Z.leb 930 temp_dc); [reflexivity |].
        destruct (Z.leb tlim_dc 0); reflexivity.
      - apply Z.leb_le in Hb. rewrite Hb.
        destruct (Z.leb 930 temp_dc); [reflexivity |].
        destruct (Z.leb tlim_dc 0); [reflexivity |].
        destruct (Z.leb 700 nvme_dc); [reflexivity |].
        destruct (Z.leb 830 wc_dc); reflexivity. }
    rewrite Hht. rewrite orb_true_r. reflexivity.
  - intros Hp H88. subst prev. unfold thermal_step. simpl.
    apply Z.leb_le in H88. rewrite H88. rewrite orb_true_r.
    destruct (thermal_hard_trip_b temp_dc tlim_dc nvme_dc wc_dc dc_dkw fac_dkw); lia.
  - intros Hp Hrst. subst prev reset. unfold thermal_step. simpl. reflexivity.
Qed.

Definition cold_archive_sync (last_seq cas writers req_seq omen_hot : Z) (fl dg ap : bool) : option (Z * Z) :=
  if negb (Z.eqb omen_hot 0) || negb fl || negb (Z.eqb writers 0) then None
  else if negb dg || negb ap || Z.leb req_seq last_seq then None
  else Some (req_seq, cas + 1).

(* Invariants F6, M12: omen5090 cold-archive sync enforces 0 hot TCP listeners, exclusive flock, and monotonic seq_id. *)
Theorem f6_m12_omen5090_cold_isolation_and_flock_serialization :
  forall ls cas wr rs oh seq' cas' fl dg ap,
    cold_archive_sync ls cas wr rs oh fl dg ap = Some (seq', cas') ->
    oh = 0 /\ fl = true /\ wr = 0 /\ dg = true /\ ap = true /\ ls < seq' /\ cas' = cas + 1.
Proof.
  intros ls cas wr rs oh seq' cas' fl dg ap H. unfold cold_archive_sync in H.
  destruct (Z.eqb oh 0) eqn:Hoh; [| simpl in H; discriminate].
  destruct fl eqn:Hfl; [| simpl in H; discriminate].
  destruct (Z.eqb wr 0) eqn:Hwr; [| simpl in H; discriminate].
  simpl in H.
  destruct dg eqn:Hdg; [| simpl in H; discriminate].
  destruct ap eqn:Hap; [| simpl in H; discriminate].
  simpl in H.
  destruct (Z.leb rs ls) eqn:Hle; [discriminate |].
  apply Z.eqb_eq in Hoh. apply Z.eqb_eq in Hwr. apply Z.leb_gt in Hle.
  inversion H; subst; clear H.
  repeat (refine (conj _ _)); (reflexivity || lia).
Qed.

Definition check_protected_lanes_b (f5 pr ex dis hp : bool) : bool :=
  negb ((f5 || pr) && dis) && negb (ex && hp).

(* Invariant F7: Fleet 5 / protected leases reject soak preemption, and lenovo9 rejects high-intensity prefill. *)
Theorem f7_protected_lanes_and_lenovo9_prefill_fenced :
  forall f5 pr ex dis hp,
    check_protected_lanes_b f5 pr ex dis hp = true ->
    ((f5 = true \/ pr = true) -> dis = false) /\ (ex = true -> hp = false).
Proof.
  intros f5 pr ex dis hp H. unfold check_protected_lanes_b in H.
  destruct f5, pr, ex, dis, hp; simpl in H; try discriminate;
  (refine (conj _ _);
   [intros [Hx | Hx]; try reflexivity; discriminate | intros Hx; try reflexivity; discriminate]).
Qed.

Definition m5u_accept_b (idx wk : Z) : bool :=
  if Z.ltb idx 0 || Z.ltb 7 idx then false
  else if Z.leb idx 1 then Z.eqb wk 1
  else Z.eqb wk 2.

(* Invariant F8: M5-Ultra roles partition disjointly into m5u0..m5u1 (SKL2 Metal=1) and m5u2..m5u7 (Plane-C=2). *)
Theorem f8_m5u_role_partition_disjoint_and_complete :
  forall idx : Z,
    0 <= idx <= 7 ->
    ~(m5u_accept_b idx 1 = true /\ m5u_accept_b idx 2 = true) /\
    (idx <= 1 <-> m5u_accept_b idx 1 = true) /\
    (2 <= idx <-> m5u_accept_b idx 2 = true).
Proof.
  intros idx Hrange. unfold m5u_accept_b.
  assert (H0 : Z.ltb idx 0 = false) by (apply Z.ltb_ge; lia).
  assert (H7 : Z.ltb 7 idx = false) by (apply Z.ltb_ge; lia).
  rewrite H0, H7. simpl.
  destruct (Z.leb idx 1) eqn:H01.
  - apply Z.leb_le in H01. simpl.
    refine (conj _ (conj (conj _ _) (conj _ _))).
    + intros [_ Hbad]. discriminate.
    + intros _. reflexivity.
    + intros _. exact H01.
    + intros Hge. lia.
    + intros Hbad. discriminate.
  - apply Z.leb_gt in H01. simpl.
    refine (conj _ (conj (conj _ _) (conj _ _))).
    + intros [Hbad _]. discriminate.
    + intros Hle. lia.
    + intros Hbad. discriminate.
    + intros _. reflexivity.
    + intros _. lia.
Qed.

Record McpState := mkMcpState {
  ms_last_seq : Z;
  ms_last_req : Z;
  ms_last_rcpt : Z;
  ms_effects : Z
}.

Definition mcp_dispatch (st : McpState) (seq rh now_s exp_s : Z) (lok frz sld : bool)
    : option (McpState * Z * bool) :=
  if negb lok || Z.ltb exp_s now_s || frz || sld || Z.leb seq 0 then None
  else if Z.eqb seq (ms_last_seq st) then
    if Z.eqb rh (ms_last_req st) then Some (st, ms_last_rcpt st, true) else None
  else if Z.ltb seq (ms_last_seq st) then None
  else
    let rcpt := ms_last_rcpt st + seq + rh + 1 in
    Some (mkMcpState seq rh rcpt (ms_effects st + 1), rcpt, false).

(* Invariant F9: audited MCP dispatch blocks frozen/sealed targets and is idempotent under replay. *)
Theorem f9_mcp_mediator_replay_idempotent_and_freeze_safe :
  forall st st1 seq rh now_s exp_s lok frz sld rcpt1 rep1,
    mcp_dispatch st seq rh now_s exp_s lok frz sld = Some (st1, rcpt1, rep1) ->
    frz = false /\ sld = false /\ lok = true /\ now_s <= exp_s /\
    mcp_dispatch st1 seq rh now_s exp_s lok frz sld = Some (st1, rcpt1, true).
Proof.
  intros st st1 seq rh now_s exp_s lok frz sld rcpt1 rep1 H.
  unfold mcp_dispatch in *.
  destruct lok; [| simpl in H; discriminate].
  destruct (Z.ltb exp_s now_s) eqn:Hexp; [simpl in H; discriminate |].
  destruct frz; [simpl in H; discriminate |].
  destruct sld; [simpl in H; discriminate |].
  destruct (Z.leb seq 0) eqn:Hs0; [simpl in H; discriminate |].
  simpl in H.
  destruct (Z.eqb seq (ms_last_seq st)) eqn:Heq.
  - destruct (Z.eqb rh (ms_last_req st)) eqn:Hrh; [| discriminate].
    inversion H; subst; clear H.
    rewrite Hexp, Hs0, Heq, Hrh. simpl.
    apply Z.ltb_ge in Hexp. repeat (refine (conj _ _)); (assumption || reflexivity).
  - destruct (Z.ltb seq (ms_last_seq st)) eqn:Hlt; [discriminate |].
    inversion H; subst; clear H. simpl.
    rewrite Hexp, Hs0, Z.eqb_refl, Z.eqb_refl.
    apply Z.ltb_ge in Hexp. repeat (refine (conj _ _)); (assumption || reflexivity).
Qed.

Definition mcp_emit_digest (prev_seq raw_len : Z) : Z * Z * bool :=
  if Z.ltb 960 raw_len then (prev_seq + 1, 960, true)
  else (prev_seq + 1, raw_len, false).

(* Invariant F10: shadow-manager digest payload never exceeds 960 bytes and increments sequence monotonically. *)
Theorem f10_mcp_shadow_digest_bounded_960_bytes :
  forall prev_seq raw_len,
    0 <= raw_len ->
    snd (fst (mcp_emit_digest prev_seq raw_len)) <= 960 /\
    fst (fst (mcp_emit_digest prev_seq raw_len)) = prev_seq + 1.
Proof.
  intros prev_seq raw_len H0. unfold mcp_emit_digest.
  destruct (Z.ltb 960 raw_len) eqn:Hgt; simpl.
  - split; lia.
  - apply Z.ltb_ge in Hgt. split; lia.
Qed.

Record DualSlotState := mkDualSlotState {
  ds_gen : Z;
  ds_hash : Z;
  ds_active : Z;
  ds_rollbacks : Z
}.

Definition dual_slot_valid_b (active ch tgt exp_s stg_s ms : Z) (csum qsc : bool) : bool :=
  Z.eqb tgt (1 - active) && Z.ltb 0 exp_s && Z.eqb stg_s exp_s &&
  csum && qsc && Z.ltb 0 ch && Z.ltb (-1) ms && Z.leb ms 1800.

Definition dual_slot_flip (st : DualSlotState) (ch tgt exp_s stg_s ms : Z) (csum qsc : bool) : bool * DualSlotState :=
  if Z.ltb (ds_active st) 0 || Z.ltb 1 (ds_active st) then (false, st)
  else if dual_slot_valid_b (ds_active st) ch tgt exp_s stg_s ms csum qsc then
    (true, mkDualSlotState (ds_gen st + 1) ch (1 - ds_active st) (ds_rollbacks st))
  else
    (false, mkDualSlotState (ds_gen st) (ds_hash st) (ds_active st) (ds_rollbacks st + 1)).

(* Invariant T6: dual-slot weight flip commits atomically in <=1,800 ms or rolls back preserving active slot/hash/gen. *)
Theorem t6_dual_slot_weight_flip_atomic_or_rollback_exact :
  forall st ch tgt exp_s stg_s ms csum qsc,
    0 <= ds_active st <= 1 ->
    let res := dual_slot_flip st ch tgt exp_s stg_s ms csum qsc in
    (fst res = true ->
      ds_active (snd res) = 1 - ds_active st /\
      ds_hash (snd res) = ch /\
      ds_gen (snd res) = ds_gen st + 1 /\
      ms <= 1800 /\ stg_s = exp_s /\ csum = true) /\
    (fst res = false ->
      ds_active (snd res) = ds_active st /\
      ds_hash (snd res) = ds_hash st /\
      ds_gen (snd res) = ds_gen st /\
      ds_rollbacks (snd res) = ds_rollbacks st + 1).
Proof.
  intros st ch tgt exp_s stg_s ms csum qsc Hact. simpl. unfold dual_slot_flip.
  assert (Ha0 : Z.ltb (ds_active st) 0 = false) by (apply Z.ltb_ge; lia).
  assert (Ha1 : Z.ltb 1 (ds_active st) = false) by (apply Z.ltb_ge; lia).
  rewrite Ha0, Ha1. simpl.
  destruct (dual_slot_valid_b (ds_active st) ch tgt exp_s stg_s ms csum qsc) eqn:Hv; simpl.
  - split; [intros _ | intros Hbad; discriminate].
    unfold dual_slot_valid_b in Hv. repeat rewrite andb_true_iff in Hv.
    destruct Hv as [[[[[[[Htgt Hexp] Hstg] Hcs] Hqs] Hch] Hm0] Hms].
    apply Z.eqb_eq in Hstg. apply Z.leb_le in Hms.
    repeat (refine (conj _ _)); (assumption || reflexivity).
  - split; [intros Hbad; discriminate | intros _].
    repeat (refine (conj _ _)); reflexivity.
Qed.

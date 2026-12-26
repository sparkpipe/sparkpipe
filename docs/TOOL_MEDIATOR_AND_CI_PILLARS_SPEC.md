# Cross-Repo CI, Invariant Linker & Tool-Mediator MCP — Six-Pillar Specification

Authoritative `BH_V_SPEC` contract for Cross-Repo CI (`tools/ci_lanes.py`, `tools/invariant_link_audit.py`), Fleet Lane & Plane-C M5-Ultra Partitioning, Git-Mediator (`neon_git_mediator_mcp.py`, `neon_mcp_telemetry.py`), and `dsv4.1-1214` Tool-Mediator MCP (`dsv41_mediator_mcp.py`, `sparkpipe_mcp.py`, `dynamic_mcp_registry.py`, `tools/tool_mediator_pillars.py`).

## 1. Zero-Drift Deployment & Dual-Gate CI Contracts (`E33` / `I33`, `E34` / `I34`)

1. **Zero-Drift Deployment Evidence (`E33` / `I33`)** — `[code: spark_manifest_verify_digest, git_preflight_and_ship]`
   - Pull-request and release evaluations accept a build tree if and only if:
     - `commit_sha` is an exact 40-character lowercase hexadecimal Git revision (`len == 40`, all hex digits).
     - `dirty_count == 0` (zero uncommitted or untracked hotpatches in the isolated worktree).
     - `link_count == 0` (zero symbolic links and zero multi-hardlink data aliases).
     - `expected_sha256 == actual_sha256` where both are valid 64-character lowercase hexadecimal SHA-256 `PACKAGE_MANIFEST.json` / `MANIFEST` digests.
   - Any violation fails closed (`ok = False`) with an explicit diagnostic reason code (`bad_commit_sha`, `dirty_worktree`, `link_violation`, `manifest_digest_mismatch`).

2. **Independent Parallel CI & Spark Hardware Gates (`E34` / `I34`)** — `[code: spark_ci_verify_dual_gates, light_tests]`
   - Software CI (`lanes`, `light-tests`, `audit_kllm_pr.py`, `invariant_link_audit.py`) and pinned Spark hardware verification proceed in parallel without serializing hardware probes behind GitHub Actions completion.
   - Production rollout authorization is the strict logical conjunction:
     `rollout_allowed = (ci_passed is True) and (hw_passed is True) and (ci_sha == target_sha) and (hw_sha == target_sha) and is_valid_sha40(target_sha)`.
   - Neither gate can waive, overwrite, or mask a failure or revision mismatch in the other gate.

## 2. Fleet Production Lane & M5-Ultra Partitioning Contracts (`F7`, `F8`)

1. **Production Lane Isolation (`F7`)** — `[code: fleet_policy_check_protected_lanes]`
   - Fleet 5 (`kllm-5.4-fleet5`, nodes `spark50..spark5f` and alias `fleet5`) is fenced against experimental test syncs, worktree mutations, and destructive operations (`op_kind in {"test_sync", "experimental_deploy", "reset", "preempt"}` fails closed). Read-only health/telemetry probes (`op_kind in {"health_probe", "telemetry_read"}`) remain permitted.
   - Bridge lane `lenovo9` (`fleet_b`) rejects high-intensity prefill workloads (`prefill_tokens > 32768` or ` prefill_tokens < 0` fails closed with `lenovo9_prefill_ceiling_exceeded`).

2. **M5-Ultra Disjoint Role Partitioning (`F8`)** — `[code: fleet_m5u_schedule_partition]`
   - Nodes `m5u0` and `m5u1` (`idx in {0, 1}`) are reserved exclusively for `skl2_metal_qual` and `roofline_bench`. Any `plane_c_formal` (`lean4`, `rocq9`, `bv_smt`, `asan_ubsan_tsan`) dispatch targeting `m5u0` or `m5u1` fails closed (`m5u_metal_reserved`).
   - Nodes `m5u2..m5u7` (`idx in {2, 3, 4, 5, 6, 7}`) execute Plane-C formal verification (`lean4`, `rocq9`, `bv_smt`, `asan_ubsan_tsan`) and reject Metal roofline reservations (`m5u_planec_reserved`), forming a strictly disjoint partition `{0, 1} ∩ {2..7} = ∅`.

## 3. Audited Tool-Mediator MCP & Near-Zero Context Telemetry (`F9`, `F10`)

1. **Idempotent, Audited Tool-Mediator MCP Execution (`F9`)** — `[code: mcp_mediator_dispatch_audited, normalize_repo_url]`
   - Canonicalizes repository URLs by stripping trailing slashes prior to `.git` normalization (`https://github.com/org/repo.git/` -> `https://github.com/org/repo.git`).
   - Enforces `0 <= content_length <= 16,777,216` (`16 MiB`), non-empty `caller_id`, valid lease authorization (`lease_valid is True`), non-empty `request_nonce`, and strict `refactor_freeze` immutability (any mutating operation touching `/srv/workspace/*`, `/opt/sparkpipe`, or `/Users/mac/*` fails closed).
   - Enforces replay idempotence over `(caller_id, tool_name, request_nonce)`: re-submitting an already-committed key returns the original tamper-evident SHA-256 receipt (`replayed = True`) without re-executing side effects.

2. **Near-Zero Context Growth Managerial Telemetry (`F10`)** — `[code: mcp_shadow_manager_emit_digest, record_tool_telemetry]`
   - Raw execution traces and receipts live in Drive / MemCore CAS; managerial digests surface only delta counters (`delta_calls >= 0`, `delta_errors >= 0`), sorted latency quantiles (`0.0 <= p50_ms <= p95_ms`), and receipt URI references.
   - Emitted UTF-8 digest payloads never exceed `MAX_DIGEST_BYTES = 960` bytes (`len(digest.encode("utf-8")) <= 960`).

## 4. Cross-Repo Unified Invariant Linker (`BH_V_INV`, `B1`, `B3`)

- `tools/invariant_link_audit.py` parses `docs/UNIFIED_CODEBASE_INVARIANTS.md` (`119` invariants across `E`, `K`, `M`, `B`, `T`, `F`, `X`), expands `I01..I50 <-> E1..E50` aliases, extracts theorem citations from both Rocq 9 (`.v`) and Lean 4 (`.lean`) while enforcing `B3` zero-`Admitted` / zero-`sorry` / zero-unapproved-`Axiom` soundness, links `[code: fn_a, fn_b]` symbols to source definitions (`BH_V_CODE`), `proof_*` harnesses (`BH_V_PROOF`), and `test_*` call graphs (`BH_V_TEST`), and emits `docs/invariant_links.json` including the per-directory `BH_V_EXT..BH_V_CODE` Six-Pillar completeness matrix.

## 5. Rotatable TP4 Context-Shielding Mediator, Elastic 1-to-32 Fleet Scaling & Prompt-Intent Bitemporal Fidelity (`T13`, `T14`, `F11`, `X1..X8`)

1. **Hierarchical Model-Agnostic TP4 Context-Shielding Mediator (`T13`)** — `[code: sparkpipe_mcp_select_tp4_mediator]`
   - Selects the highest M0/MCP crucible-scored healthy TP4 candidate (`tp_degree == 4`, `healthy is True`, `distilled_schema_ok is True`, `crucible_score >= 0.0`) with deterministic lexicographic tie-breaking, failing closed when zero healthy TP4 slots qualify.
2. **Polyglot Strict-Style Internalization (`T14`)** — `[code: sp_bh_compute_canonical_ast_mdl]`
   - Enforces `AXIOM-001` 100% DRY, zero dead wrappers, zero source comments in C11/`skl2`, and `>= 80%` mutant-killing test discipline across C11, `skl2`, Lean 4, Rocq 9, Python tooling, and formal/patent specifications.
3. **Elastic 1-to-32 Fleet & Petabyte-Engram Scaling (`F11`)** — `[code: spark_topology_scale_fleets]`
   - Exposes a continuous `1..32` Fleet (`16..512` Spark, `32..1,024` PUCT lane) allocation contract backed by `<= 2 PB` striped NVMe/Engram storage without model ABI discontinuity.
4. **Domain Transducers & Chronological Prompt-Intent Bitemporal Ingestion (`X1..X8`)** — `[code: verify_prompt_intent_bitemporal, memcore_bitemporal_query, memcore_fact_supersede]`
   - Binds `valid_from` strictly to the original prompt timestamp (`valid_from == prompt_ts <= tx_ts`, never ingestion `tx_time`) and separates `directive_supersede`, `additive_goal`, and `hypothetical_query` intents so backfilled older prompts (`prompt_ts < latest_directive_ts`) never overwrite newer decisions.

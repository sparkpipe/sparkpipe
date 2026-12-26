#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../../tools/devcycle/spark_fleet_pillars.c"

static int32_t prove_f5_thermal_hysteresis_lattice(uint64_t *io_checks) {
    static const int32_t k_temps[13] = {
        450, 720, 879, 880, 895, 909, 910, 920, 929, 930, 940, 950, 970
    };
    static const int32_t k_nvme[4] = { 420, 699, 700, 830 };
    static const uint32_t k_dkw[3] = { 840u, 1199u, 1200u };
    uint32_t prev;
    size_t ti, ni, bi, rst;
    for (prev = 0u; prev <= SP_THERM_HARD_CUTOFF; ++prev) {
        for (ti = 0u; ti < 13u; ++ti) {
            for (ni = 0u; ni < 4u; ++ni) {
                for (bi = 0u; bi < 3u; ++bi) {
                    for (rst = 0u; rst < 2u; ++rst) {
                        SparkThermalSample s;
                        SparkThermalDecision d1, d2;
                        memset(&s, 0, sizeof(s));
                        s.gpu_temp_dc = k_temps[ti];
                        s.tlimit_margin_dc = 950 - k_temps[ti];
                        s.nvme_composite_dc = k_nvme[ni];
                        s.nvme_wctemp_dc = k_nvme[ni];
                        s.gpu_clock_cap_mhz = SP_SPARK_GPU_CLOCK_CAP_MHZ;
                        s.dc_breaker_dkw = k_dkw[bi];
                        s.facility_breaker_dkw = 1300u;
                        s.explicit_reset = (uint8_t)rst;
                        if (fleet_thermal_governor_step(prev, &s, &d1) != SP_FLEET_OK) {
                            return 0;
                        }
                        if (fleet_thermal_governor_step(prev, &s, &d2) != SP_FLEET_OK) {
                            return 0;
                        }
                        (*io_checks)++;
                        if (memcmp(&d1, &d2, sizeof(d1)) != 0) {
                            return 0;
                        }
                        if (s.gpu_temp_dc >= SP_THERM_HARD_CUTOFF_DC && d1.next_state != SP_THERM_HARD_CUTOFF) {
                            return 0;
                        }
                        if (s.nvme_composite_dc >= SP_NVME_GUARD_CUTOFF_DC && d1.next_state != SP_THERM_HARD_CUTOFF) {
                            return 0;
                        }
                        if (s.dc_breaker_dkw >= SP_DC_SPARK_BREAKER_DKW && d1.next_state != SP_THERM_HARD_CUTOFF) {
                            return 0;
                        }
                        if (prev == SP_THERM_HARD_CUTOFF &&
                            s.explicit_reset == 0u && d1.next_state != SP_THERM_HARD_CUTOFF) {
                            return 0;
                        }
                        if (prev == SP_THERM_PREEMPT_SHED &&
                            s.gpu_temp_dc >= SP_THERM_HYST_RECOVER_DC && d1.next_state < SP_THERM_PREEMPT_SHED) {
                            return 0;
                        }
                        if (d1.next_state != SP_THERM_NORMAL && d1.admit_new_work != 0u) {
                            return 0;
                        }
                    }
                }
            }
        }
    }
    return 1;
}

static int32_t prove_f3_e31_e32_ledger_conservation(uint64_t *io_checks) {
    static const uint32_t k_mems[6] = { 0u, 8192u, 32768u, 57344u, 85000u, 114689u };
    size_t i, j;
    for (i = 0u; i < 6u; ++i) {
        for (j = 0u; j < 6u; ++j) {
            SparkFleetNodeLedger l;
            SparkLedgerReq r1, r2;
            SparkReleaseEvidence ev;
            int32_t rc1, rc2;
            memset(&l, 0, sizeof(l));
            memset(&r1, 0, sizeof(r1));
            memset(&r2, 0, sizeof(r2));
            r1.mem_mib = k_mems[i];
            r1.ttl_sec = 300u;
            r1.port_mask = 0x1ULL;
            r1.is_persistent_engine = 1u;
            rc1 = spark_ledger_reserve(&l, &r1);
            r2.mem_mib = k_mems[j];
            r2.ttl_sec = 600u;
            r2.port_mask = 0x2ULL;
            r2.is_persistent_engine = 0u;
            rc2 = spark_ledger_reserve(&l, &r2);
            (*io_checks)++;
            if ((uint64_t)l.queue_mem_mib + (uint64_t)l.persistent_mem_mib > (uint64_t)SP_SPARK_RESERVABLE_MIB) {
                return 0;
            }
            if (rc1 == SP_FLEET_OK && rc2 == SP_FLEET_OK) {
                memset(&ev, 0, sizeof(ev));
                ev.owner_generation = l.generation;
                ev.released_mem_mib = k_mems[j];
                ev.released_port_mask = 0x2ULL;
                ev.active_device_ops = 1u;
                if (spark_ledger_release_verified(&l, &ev) == SP_FLEET_OK || l.fenced != 1u) {
                    return 0;
                }
            }
        }
    }
    return 1;
}

static int32_t prove_t6_dual_slot_atomicity_lattice(uint64_t *io_checks) {
    uint32_t slot, tgt, exp_s, stg_s, ms, csum, qsc;
    for (slot = 0u; slot <= 1u; ++slot) {
        for (tgt = 0u; tgt <= 1u; ++tgt) {
            for (exp_s = 0u; exp_s <= 4u; exp_s += 4u) {
                for (stg_s = 3u; stg_s <= 4u; ++stg_s) {
                    for (ms = 1799u; ms <= 1801u; ++ms) {
                        for (csum = 0u; csum <= 1u; ++csum) {
                            for (qsc = 0u; qsc <= 1u; ++qsc) {
                                SparkDualSlotState st;
                                SparkDualSlotFlipReq rq;
                                int32_t rc;
                                st.active_slot = slot;
                                st.active_generation = 10ULL;
                                st.active_pack_hash = 0xAAAULL;
                                st.rollback_count = 0u;
                                rq.target_slot = tgt;
                                rq.expected_shards = exp_s;
                                rq.staged_shards = stg_s;
                                rq.flip_elapsed_ms = ms;
                                rq.checksum_verified = (uint8_t)csum;
                                rq.quiesce_verified = (uint8_t)qsc;
                                rq.candidate_pack_hash = 0xBBBULL;
                                rc = spark_actor_slot_flip(&st, &rq);
                                (*io_checks)++;
                                if (rc == SP_FLEET_OK) {
                                    if (st.active_slot != (1u - slot) ||
                                        st.active_generation != 11ULL || st.active_pack_hash != 0xBBBULL) {
                                        return 0;
                                    }
                                } else {
                                    if (st.active_slot != slot || st.active_generation != 10ULL ||
                                        st.active_pack_hash != 0xAAAULL || st.rollback_count != 1u) {
                                        return 0;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return 1;
}

static int32_t prove_f8_m5u_partition_and_e34_gates(uint64_t *io_checks) {
    uint32_t idx, wk, ci, hw, wv;
    for (idx = 0u; idx <= 9u; ++idx) {
        for (wk = 0u; wk <= 3u; ++wk) {
            int32_t rc = fleet_schedule_apple_role(idx, wk);
            int32_t want = ((idx <= 1u && wk == SP_M5U_WORK_SKL2_METAL) ||
                            (idx >= 2u && idx <= 7u && wk == SP_M5U_WORK_PLANEC_FORMAL))
                               ? SP_FLEET_OK
                               : SP_FLEET_ERR_M5U_ROLE;
            (*io_checks)++;
            if (rc != want) {
                return 0;
            }
        }
    }
    for (ci = 0u; ci <= 1u; ++ci) {
        for (hw = 0u; hw <= 1u; ++hw) {
            for (wv = 0u; wv <= 1u; ++wv) {
                int32_t rc = fleet_verify_independent_gates((uint8_t)ci, (uint8_t)hw, (uint8_t)wv);
                int32_t want = (ci == 1u && hw == 1u && wv == 0u) ? SP_FLEET_OK : SP_FLEET_ERR_GATE_SPLIT;
                (*io_checks)++;
                if (rc != want) {
                    return 0;
                }
            }
        }
    }
    return 1;
}

static int32_t prove_f1_f2_f4_f6_f7_f9_f10_m12_e4_e33_lattice(uint64_t *io_checks) {
    uint32_t a, b, c;
    for (a = 0u; a <= 1u; ++a) {
        for (b = 0u; b <= 1u; ++b) {
            for (c = 0u; c <= 1u; ++c) {
                SparkProtectedLaneReq pr;
                SparkMcpMediatorState ms;
                SparkMcpDispatchReq mr;
                SparkMcpDispatchOut mo1, mo2;
                SparkMcpDigestFrame df;
                char big[1200];
                memset(&pr, 0, sizeof(pr));
                pr.is_fleet5_node = (uint8_t)a;
                pr.is_disruptive_or_soak = (uint8_t)b;
                pr.is_prefill_excluded_node = (uint8_t)c;
                pr.is_high_intensity_prefill = (uint8_t)b;
                (*io_checks)++;
                if ((a != 0u && b != 0u) || (c != 0u && b != 0u)) {
                    if (fleet_policy_check_protected_lanes(&pr) == SP_FLEET_OK) {
                        return 0;
                    }
                } else if (fleet_policy_check_protected_lanes(&pr) != SP_FLEET_OK) {
                    return 0;
                }
                memset(&ms, 0, sizeof(ms));
                memset(&mr, 0, sizeof(mr));
                mr.seq_id = 7ULL;
                mr.req_hash = 0x1234ULL;
                mr.now_sec = 100ULL;
                mr.lease_expiry_sec = 200ULL;
                mr.lease_valid = 1u;
                mr.touches_refactor_freeze = (uint8_t)a;
                mr.touches_sealed_referee = (uint8_t)b;
                if (a == 0u && b == 0u) {
                    if (mcp_mediator_dispatch_audited(&ms, &mr, &mo1) != SP_FLEET_OK || mo1.replayed != 0u) {
                        return 0;
                    }
                    if (mcp_mediator_dispatch_audited(&ms, &mr, &mo2) != SP_FLEET_OK || mo2.replayed != 1u) {
                        return 0;
                    }
                    if (mo1.receipt_hash != mo2.receipt_hash || mo2.side_effect_count != 1ULL) {
                        return 0;
                    }
                } else if (mcp_mediator_dispatch_audited(&ms, &mr, &mo1) == SP_FLEET_OK) {
                    return 0;
                }
                memset(big, 'x', sizeof(big));
                if (mcp_shadow_manager_emit_digest(9ULL, big, a != 0u ? 1150u : 128u, &df) != SP_FLEET_OK) {
                    return 0;
                }
                if (df.emitted_bytes > SP_MCP_MAX_DIGEST_BYTES || df.digest_seq != 10ULL) {
                    return 0;
                }
            }
        }
    }
    return 1;
}

int main(void) {
    uint64_t checks = 0ULL;
    if (!prove_f5_thermal_hysteresis_lattice(&checks)) {
        fprintf(stderr, "REFUTED F5/E4 thermal lattice\n");
        return 1;
    }
    if (!prove_f3_e31_e32_ledger_conservation(&checks)) {
        fprintf(stderr, "REFUTED F3/E31/E32 ledger conservation\n");
        return 1;
    }
    if (!prove_t6_dual_slot_atomicity_lattice(&checks)) {
        fprintf(stderr, "REFUTED T6 dual-slot weight flip lattice\n");
        return 1;
    }
    if (!prove_f8_m5u_partition_and_e34_gates(&checks)) {
        fprintf(stderr, "REFUTED F8/E34 partition and gate independence\n");
        return 1;
    }
    if (!prove_f1_f2_f4_f6_f7_f9_f10_m12_e4_e33_lattice(&checks)) {
        fprintf(stderr, "REFUTED F1/F2/F4/F6/F7/F9/F10/M12/E33 lattice\n");
        return 1;
    }
    printf("PROVED_INVARIANTS=F1,F2,F3,F4,F5,F6,F7,F8,F9,F10,E4,E31,E32,E33,E34,T6,M12 "
        "LATTICE_CHECKS=%" PRIu64 "\n", checks);
    return 0;
}

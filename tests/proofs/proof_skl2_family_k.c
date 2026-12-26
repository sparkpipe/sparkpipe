#include "sparkpipe/spark_skl2_pillars.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static const char *const k_cited_family_k[] = {
    "K1", "K2", "K3", "K4", "K5", "K6", "K7",
    "K8", "K9", "K10", "K11", "K12", "K13", "K14"
};

static int32_t prove_k1_k2(void)
{
    uint8_t clean_img[32] = { 0x7Fu, 'E', 'L', 'F', 2u, 1u, 1u, 0u };
    uint8_t taint_img[32] = { 0x7Fu, 'E', 'L', 'F', 'l', 'i', 'b', 'c', 'u', 'd', 'a', 0u };
    Skl2RegallocBudget b = { 0u, { 0u, 0u }, { 40u, 64u }, { 32768u, 32768u }, 0u };
    if (skl2_verify_zero_cuda_elf(clean_img, sizeof(clean_img)) != SKL2_PILLAR_OK)
    {
        return 1;
    }
    if (skl2_verify_zero_cuda_elf(taint_img, sizeof(taint_img)) != SKL2_PILLAR_ERR_CUDA_TAINT)
    {
        return 2;
    }
    if (skl2c_regalloc_verify_zero_spill(&b) != SKL2_PILLAR_OK)
    {
        return 3;
    }
    b.lmem_bytes = 4u;
    if (skl2c_regalloc_verify_zero_spill(&b) != SKL2_PILLAR_ERR_SPILL)
    {
        return 4;
    }
    return 0;
}

static int32_t prove_k3_k4_exhaustive(void)
{
    uint32_t dom[2] = { 1u, 3u };
    uint64_t use_m[2] = { 0ULL, 2ULL };
    uint64_t def_m[2] = { 2ULL, 0ULL };
    uint32_t succ[2] = { 2u, 0u };
    uint64_t lin[2] = { 0ULL, 0ULL };
    uint64_t lout[2] = { 0ULL, 0ULL };
    Skl2CfgGraph cfg = { 2u, 4u, dom, use_m, def_m, succ };
    Skl2SsaUseSite u = { 1u, { 0u, 0u }, { 1u, 2u }, 1u };
    uint32_t op = 0u;
    uint32_t pred = 0u;
    uint32_t neg = 0u;
    if (skl2c_ssa_verify_dominance(&cfg, &u, 1u) != SKL2_PILLAR_OK)
    {
        return 10;
    }
    if (skl2c_liveness_analyze(&cfg, lin, lout) != SKL2_PILLAR_OK || (lout[0] & 2ULL) == 0ULL)
    {
        return 11;
    }
    for (op = 0u; op <= SKL2_IR_BAR_SYNC; ++op)
    {
        for (pred = 0u; pred < 8u; ++pred)
        {
            for (neg = 0u; neg < 2u; ++neg)
            {
                Skl2IrInsn ir = { op, { 7u, 3u, 5u }, { pred, neg }, { 4u, 2u, 5u, 19u, 9u }, 120u };
                Skl2SassWord128 w = { 0ULL, 0ULL, 0u, 0u, 0u };
                uint32_t hw = 0u;
                if (skl2c_isel_lower(&ir, &hw) != SKL2_PILLAR_OK)
                {
                    return 12;
                }
                if (skl2c_encode_insn(&ir, &w) != SKL2_PILLAR_OK)
                {
                    return 13;
                }
                if (((w.lo >> 12u) & 7ULL) != pred || ((w.lo >> 15u) & 1ULL) != neg)
                {
                    return 14;
                }
                if (((w.hi >> 41u) & 15ULL) != 4ULL || ((w.hi >> 52u) & 63ULL) != 19ULL)
                {
                    return 15;
                }
            }
        }
    }
    return 0;
}

static int32_t prove_k5_to_k8_exhaustive(void)
{
    Skl2BarrierSite bs = { { 0u, 0u }, { 0xFFu, 0xFFu, 10u }, 120u };
    Skl2SmemInterval ivs[2] = {
        { { 0u, 4096u, 1u }, { 0u, 4u }, 0u, 128u },
        { { 0u, 4096u, 1u }, { 6u, 9u }, 0u, 128u }
    };
    uint32_t bar = 5u;
    uint32_t ref_u[4] = { 11u, 22u, 33u, 44u };
    double rate = 0.0;
    Skl2ParitySpec ps = { NULL, NULL, ref_u, ref_u, 4u, 0.0f, 0.0f, 0u, 1u };
    Skl2SgArgSlot sg = { 0x100000ULL, { SKL2_SG_PTR, 8u, 64u }, 0u, 1u };
    Skl2LaunchSigDesc ld = { &sg, { 1u, 1u }, { 8u, 1u, 1u }, { 128u, 1u, 1u } };
    uint32_t ext = 1u;
    if (skl2c_barrier_verify_uniform(&bs, 1u) != SKL2_PILLAR_OK)
    {
        return 20;
    }
    if (skl2c_smem_alias_check(ivs, 2u, &bar, 1u) != SKL2_PILLAR_OK)
    {
        return 21;
    }
    if (skl2_parity_verify_kernel(&ps, &rate) != SKL2_PILLAR_OK || rate < 1.0)
    {
        return 22;
    }
    if (skl2_launch_validate_sig(&ld) != SKL2_PILLAR_OK)
    {
        return 23;
    }
    for (ext = 1u; ext <= 37u; ++ext)
    {
        Skl2TailPredPlan tp;
        uint32_t l = 0u;
        memset(&tp, 0, sizeof(tp));
        tp.geom[0] = 16u;
        tp.geom[1] = 32u;
        tp.geom[2] = ext;
        if (skl2c_lower_tail_predicates(&tp) != SKL2_PILLAR_OK)
        {
            return 24;
        }
        for (l = 0u; l < 32u; ++l)
        {
            if (tp.clamped_indices[l] >= ext)
            {
                return 25;
            }
        }
    }
    return 0;
}

static int32_t prove_k9_to_k14(void)
{
    float vals[8] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f };
    float s1 = 0.0f;
    float s2 = 0.0f;
    float act[32];
    int8_t wq[32];
    uint8_t ue8 = 127u;
    float qout = 0.0f;
    uint32_t k = 0u;
    uint32_t iter = 0u;
    Skl2QuantGemmSpec qg = { act, wq, &ue8, &qout, { 1u, 1u, 32u }, 0 };
    uint64_t slots[2] = { 0x1000ULL, 0x1040ULL };
    Skl2GraphArenaCtx gctx = { slots, 2u, { 0x1000ULL, 0x1000ULL }, { 1ULL, 2ULL } };
    Skl2GraphPtrPatch gp = { 1u, 0x1200ULL, 63u, 0u };
    Skl2PersistentQueue pq = { { 0u, 0u, 4u, 3u }, { 0u, 0u }, 1ULL, 0u };
    uint32_t item = 0u;
    Skl2SpecTreeM16 tr;
    uint32_t nodes[3] = { 4u, 7u, 9u };
    Skl2AstMdlInput m1 = { nodes, 3u, 0u, 0u, 0u };
    Skl2AstMdlInput m2 = { nodes, 3u, 0u, 0u, 999u };
    uint64_t sc1 = 0ULL;
    uint64_t sc2 = 1ULL;
    for (k = 0u; k < 32u; ++k)
    {
        act[k] = 1.0f;
        wq[k] = 2;
    }
    if (skl2_reduce_deterministic(vals, 8u, &s1) != SKL2_PILLAR_OK
        || skl2_reduce_deterministic(vals, 8u, &s2) != SKL2_PILLAR_OK
        || s1 != s2
        || fabsf(s1 - 36.0f) > 1.0e-5f)
    {
        return 30;
    }
    if (skl2_quant_gemm_launch(&qg) != SKL2_PILLAR_OK || fabsf(qout - 64.0f) > 1.0e-5f)
    {
        return 31;
    }
    if (skl2_graph_patch_expert_ptrs(&gctx, &gp, 1u) != SKL2_PILLAR_OK || slots[1] != 0x1200ULL)
    {
        return 32;
    }
    for (iter = 0u; iter < 3u; ++iter)
    {
        if (skl2_persistent_queue_step(&pq, &item) != SKL2_PILLAR_OK)
        {
            return 33;
        }
    }
    if (pq.ring[3] != 0u
        || skl2_persistent_queue_step(&pq, &item) != SKL2_PILLAR_ERR_PROGRESS)
    {
        return 34;
    }
    memset(&tr, 0, sizeof(tr));
    tr.node_count = 3u;
    tr.parent_idx[0] = -1;
    tr.parent_idx[1] = 0;
    tr.parent_idx[2] = 1;
    tr.draft_tok[1] = 42u;
    tr.target_tok[0] = 42u;
    tr.draft_tok[2] = 99u;
    tr.target_tok[1] = 77u;
    if (skl2_spec_verify_tree_m16(&tr) != SKL2_PILLAR_OK || tr.accepted_len != 1u)
    {
        return 35;
    }
    if (skl2c_ast_mdl_score(&m1, &sc1) != SKL2_PILLAR_OK
        || skl2c_ast_mdl_score(&m2, &sc2) != SKL2_PILLAR_OK
        || sc1 != sc2)
    {
        return 36;
    }
    return 0;
}

int32_t main(void)
{
    int32_t rc = 0;
    (void)k_cited_family_k;
    rc = prove_k1_k2();
    if (rc != 0)
    {
        return rc;
    }
    rc = prove_k3_k4_exhaustive();
    if (rc != 0)
    {
        return rc;
    }
    rc = prove_k5_to_k8_exhaustive();
    if (rc != 0)
    {
        return rc;
    }
    rc = prove_k9_to_k14();
    if (rc != 0)
    {
        return rc;
    }
    printf("PROOF_SKL2_FAMILY_K_OK invariants=14\n");
    return 0;
}

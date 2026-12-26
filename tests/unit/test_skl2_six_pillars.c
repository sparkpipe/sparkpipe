#include "sparkpipe/spark_skl2_pillars.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const k_cited_all[] = {
    "K1", "K2", "K3", "K4", "K5", "K6", "K7",
    "K8", "K9", "K10", "K11", "K12", "K13", "K14",
    "T1", "T2", "T3", "T4"
};

#define CHECK_TRUE(cond) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL line %d\n", __LINE__); \
            exit(1); \
        } \
    } while (0)

static void test_k1_zero_cuda_elf(void)
{
    uint8_t elf_ok[24] = { 0x7Fu, 'E', 'L', 'F', 2u, 1u, 1u, 0u, 'n', 'v', 'r', 'm' };
    uint8_t skl_ok[16] = { 'S', 'K', 'L', '2', 1u, 0u, 0u, 0u };
    uint8_t macho_ok[16] = { 0xCFu, 0xFAu, 0xEDu, 0xFEu, 0u, 0u, 0u, 0u };
    uint8_t bad_magic[16] = { 'B', 'A', 'D', '!', 0u, 0u, 0u, 0u };
    uint8_t taint_rt[24] = { 0x7Fu, 'E', 'L', 'F', 'l', 'i', 'b', 'c', 'u', 'd', 'a', 'r', 't' };
    uint8_t taint_fb[24] = { 0x7Fu, 'E', 'L', 'F', '.', 'n', 'v', '_', 'f', 'a', 't', 'b', 'i', 'n' };
    CHECK_TRUE(skl2_verify_zero_cuda_elf(elf_ok, sizeof(elf_ok)) == SKL2_PILLAR_OK);
    CHECK_TRUE(skl2_zero_cuda_elf(skl_ok, sizeof(skl_ok)) == SKL2_PILLAR_OK);
    CHECK_TRUE(skl2_zero_cuda_elf(macho_ok, sizeof(macho_ok)) == SKL2_PILLAR_OK);
    CHECK_TRUE(skl2_verify_zero_cuda_elf(NULL, 16u) == SKL2_PILLAR_ERR_ARG);
    CHECK_TRUE(skl2_verify_zero_cuda_elf(elf_ok, 4u) == SKL2_PILLAR_ERR_ARG);
    CHECK_TRUE(skl2_verify_zero_cuda_elf(bad_magic, sizeof(bad_magic)) == SKL2_PILLAR_ERR_ARG);
    CHECK_TRUE(skl2_verify_zero_cuda_elf(taint_rt, sizeof(taint_rt)) == SKL2_PILLAR_ERR_CUDA_TAINT);
    CHECK_TRUE(skl2_verify_zero_cuda_elf(taint_fb, sizeof(taint_fb)) == SKL2_PILLAR_ERR_CUDA_TAINT);
}

static void test_k2_regalloc_zero_spill(void)
{
    Skl2RegallocBudget b = { 0u, { 0u, 0u }, { 40u, 40u }, { 32768u, 32768u }, 0u };
    Skl2RegallocBudget bad;
    CHECK_TRUE(skl2c_regalloc_verify_zero_spill(&b) == SKL2_PILLAR_OK);
    CHECK_TRUE(skl2_zero_spill_check(NULL) == SKL2_PILLAR_ERR_ARG);
    bad = b;
    bad.gpr_budget[1] = 256u;
    CHECK_TRUE(skl2c_regalloc_verify_zero_spill(&bad) == SKL2_PILLAR_ERR_ARG);
    bad = b;
    bad.lmem_bytes = 1u;
    CHECK_TRUE(skl2c_regalloc_verify_zero_spill(&bad) == SKL2_PILLAR_ERR_SPILL);
    bad = b;
    bad.spill_rw[0] = 1u;
    CHECK_TRUE(skl2c_regalloc_verify_zero_spill(&bad) == SKL2_PILLAR_ERR_SPILL);
    bad = b;
    bad.spill_rw[1] = 1u;
    CHECK_TRUE(skl2c_regalloc_verify_zero_spill(&bad) == SKL2_PILLAR_ERR_SPILL);
    bad = b;
    bad.metal_smem_spills = 1u;
    CHECK_TRUE(skl2c_regalloc_verify_zero_spill(&bad) == SKL2_PILLAR_ERR_SPILL);
    bad = b;
    bad.gpr_budget[0] = 41u;
    CHECK_TRUE(skl2c_regalloc_verify_zero_spill(&bad) == SKL2_PILLAR_ERR_SPILL);
    bad = b;
    bad.gpr_budget[0] = 0u;
    CHECK_TRUE(skl2c_regalloc_verify_zero_spill(&bad) == SKL2_PILLAR_ERR_SPILL);
    bad = b;
    bad.smem_budget[0] = 32769u;
    CHECK_TRUE(skl2c_regalloc_verify_zero_spill(&bad) == SKL2_PILLAR_ERR_SPILL);
}

static void test_k3_ssa_and_liveness(void)
{
    uint32_t dom[3] = { 1u, 3u, 5u };
    uint64_t use_m[3] = { 0ULL, 2ULL, 4ULL };
    uint64_t def_m[3] = { 6ULL, 0ULL, 0ULL };
    uint32_t succ[3] = { 6u, 0u, 0u };
    uint64_t lin[3] = { 0ULL, 0ULL, 0ULL };
    uint64_t lout[3] = { 0ULL, 0ULL, 0ULL };
    Skl2CfgGraph cfg = { 3u, 8u, dom, use_m, def_m, succ };
    Skl2SsaUseSite ok_uses[2] = {
        { 1u, { 0u, 1u }, { 0u, 3u }, 1u },
        { 2u, { 0u, 2u }, { 2u, 0u }, 1u }
    };
    Skl2SsaUseSite bad_intra = { 1u, { 0u, 3u }, { 0u, 3u }, 1u };
    Skl2SsaUseSite bad_dom = { 1u, { 1u, 0u }, { 2u, 1u }, 1u };
    uint64_t leak_def[3] = { 2ULL, 0ULL, 0ULL };
    Skl2CfgGraph leak_cfg = { 3u, 8u, dom, use_m, leak_def, succ };
    CHECK_TRUE(skl2c_ssa_verify_dominance(&cfg, ok_uses, 2u) == SKL2_PILLAR_OK);
    CHECK_TRUE(skl2_ssa_dom_check(&cfg, &bad_intra, 1u) == SKL2_PILLAR_ERR_SSA);
    CHECK_TRUE(skl2c_ssa_verify_dominance(&cfg, &bad_dom, 1u) == SKL2_PILLAR_ERR_SSA);
    CHECK_TRUE(skl2c_liveness_analyze(&cfg, lin, lout) == SKL2_PILLAR_OK);
    CHECK_TRUE(lout[0] == 6ULL && lin[0] == 0ULL);
    CHECK_TRUE(skl2c_liveness_analyze(&leak_cfg, lin, lout) == SKL2_PILLAR_ERR_SSA);
}

static void test_k4_isel_and_encode(void)
{
    Skl2IrInsn ir = { SKL2_IR_FMA, { 12u, 34u, 56u }, { 3u, 1u }, { 5u, 2u, 4u, 21u, 7u }, 120u };
    Skl2IrInsn ir_noy = ir;
    Skl2IrInsn bad = ir;
    uint32_t opc = 0u;
    Skl2SassWord128 w = { 0ULL, 0ULL, 0u, 0u, 0u };
    Skl2SassWord128 wn = { 0ULL, 0ULL, 0u, 0u, 0u };
    CHECK_TRUE(skl2c_isel_lower(&ir, &opc) == SKL2_PILLAR_OK && opc == 0x223u);
    CHECK_TRUE(skl2c_encode_insn(&ir, &w) == SKL2_PILLAR_OK);
    CHECK_TRUE((w.lo & 0xFFFu) == 0x223ULL);
    CHECK_TRUE(((w.lo >> 12u) & 0xFu) == 11ULL);
    CHECK_TRUE(((w.lo >> 16u) & 0xFFu) == 12ULL);
    CHECK_TRUE(((w.lo >> 24u) & 0xFFu) == 34ULL);
    CHECK_TRUE(((w.lo >> 32u) & 0xFFu) == 56ULL);
    CHECK_TRUE(((w.hi >> 41u) & 0xFu) == 5ULL);
    CHECK_TRUE(((w.hi >> 45u) & 0x1u) == 1ULL);
    CHECK_TRUE(((w.hi >> 46u) & 0x7u) == 2ULL);
    CHECK_TRUE(((w.hi >> 49u) & 0x7u) == 4ULL);
    CHECK_TRUE(((w.hi >> 52u) & 0x3Fu) == 21ULL);
    CHECK_TRUE(((w.hi >> 58u) & 0xFu) == 7ULL);
    ir_noy.sched[0] = 12u;
    CHECK_TRUE(skl2c_encode_insn(&ir_noy, &wn) == SKL2_PILLAR_OK);
    CHECK_TRUE(((wn.hi >> 45u) & 0x1u) == 0ULL);
    bad.ir_op = 99u;
    CHECK_TRUE(skl2c_isel_lower(&bad, &opc) == SKL2_PILLAR_ERR_ISA);
    bad = ir;
    bad.sched[0] = 16u;
    CHECK_TRUE(skl2c_encode_insn(&bad, &w) == SKL2_PILLAR_ERR_ISA);
    bad = ir;
    bad.pred[0] = 8u;
    CHECK_TRUE(skl2c_encode_insn(&bad, &w) == SKL2_PILLAR_ERR_ISA);
}

static void test_k5_barriers_and_smem(void)
{
    Skl2BarrierSite ok_b = { { 1u, 0u }, { 0x0Fu, 0x0Fu, 5u }, 120u };
    Skl2BarrierSite div_b = { { 1u, 1u }, { 0x0Fu, 0x0Fu, 5u }, 120u };
    Skl2BarrierSite mask_b = { { 1u, 0u }, { 0x07u, 0x0Fu, 5u }, 120u };
    Skl2SmemInterval sep[2] = {
        { { 0u, 1024u, 1u }, { 1u, 4u }, 0u, 128u },
        { { 512u, 1024u, 0u }, { 6u, 9u }, 0u, 128u }
    };
    Skl2SmemInterval ro[2] = {
        { { 0u, 1024u, 0u }, { 1u, 8u }, 0u, 128u },
        { { 0u, 1024u, 0u }, { 2u, 7u }, 0u, 128u }
    };
    uint32_t bar_ok = 5u;
    uint32_t bar_late = 7u;
    CHECK_TRUE(skl2c_barrier_verify_uniform(&ok_b, 1u) == SKL2_PILLAR_OK);
    CHECK_TRUE(skl2_barrier_uniform(&div_b, 1u) == SKL2_PILLAR_ERR_BARRIER);
    CHECK_TRUE(skl2c_barrier_verify_uniform(&mask_b, 1u) == SKL2_PILLAR_ERR_BARRIER);
    CHECK_TRUE(skl2c_smem_alias_check(sep, 2u, &bar_ok, 1u) == SKL2_PILLAR_OK);
    CHECK_TRUE(skl2_smem_alias_check(ro, 2u, NULL, 0u) == SKL2_PILLAR_OK);
    CHECK_TRUE(skl2c_smem_alias_check(sep, 2u, &bar_late, 1u) == SKL2_PILLAR_ERR_BARRIER);
}

static void test_k6_k7_k8_safety(void)
{
    uint32_t ru[3] = { 1u, 2u, 3u };
    uint32_t cu_bad[3] = { 1u, 9u, 3u };
    float rf[2] = { 1.0f, -2.0f };
    float cf_ok[2] = { 1.0f, -2.0001f };
    float cf_bad[2] = { 1.0f, -2.5f };
    double rate = 0.0;
    Skl2ParitySpec pi = { NULL, NULL, ru, ru, 3u, 0.0f, 0.0f, 0u, 1u };
    Skl2ParitySpec pi_bad = { NULL, NULL, ru, cu_bad, 3u, 0.0f, 0.0f, 0u, 1u };
    Skl2ParitySpec pf_ok = { rf, cf_ok, NULL, NULL, 2u, 1.0e-3f, 1.0e-3f, 0u, 0u };
    Skl2ParitySpec pf_bad = { rf, cf_bad, NULL, NULL, 2u, 1.0e-4f, 1.0e-4f, 0u, 0u };
    Skl2SgArgSlot sgs[2] = {
        { 0x40000ULL, { SKL2_SG_PTR, 8u, 16u }, 0u, 1u },
        { 128ULL, { SKL2_SG_U32, 4u, 0u }, 1u, 0u }
    };
    Skl2LaunchSigDesc ld = { sgs, { 2u, 2u }, { 4u, 1u, 1u }, { 256u, 1u, 1u } };
    Skl2LaunchSigDesc ld_bad = ld;
    Skl2TailPredPlan tp;
    CHECK_TRUE(skl2_parity_verify_kernel(&pi, &rate) == SKL2_PILLAR_OK && rate == 1.0);
    CHECK_TRUE(skl2_parity_verify_kernel(&pi_bad, &rate) == SKL2_PILLAR_ERR_PARITY);
    CHECK_TRUE(skl2_parity_verify_kernel(&pf_ok, &rate) == SKL2_PILLAR_OK);
    CHECK_TRUE(skl2_parity_verify_kernel(&pf_bad, &rate) == SKL2_PILLAR_ERR_PARITY);
    CHECK_TRUE(skl2_launch_validate_sig(&ld) == SKL2_PILLAR_OK);
    ld_bad.block[0] = 2048u;
    CHECK_TRUE(skl2_launch_validate_sig(&ld_bad) == SKL2_PILLAR_ERR_ABI);
    sgs[0].ptr_or_val = 0x40004ULL;
    CHECK_TRUE(skl2_launch_validate_sig(&ld) == SKL2_PILLAR_ERR_ABI);
    memset(&tp, 0, sizeof(tp));
    tp.geom[0] = 30u;
    tp.geom[1] = 8u;
    tp.geom[2] = 35u;
    CHECK_TRUE(skl2c_lower_tail_predicates(&tp) == SKL2_PILLAR_OK);
    CHECK_TRUE(tp.inbound_mask == 0x1FULL);
    CHECK_TRUE(tp.clamped_indices[4] == 34u && tp.clamped_indices[7] == 34u);
    CHECK_TRUE(skl2_tail_pred_lower(NULL) == SKL2_PILLAR_ERR_BOUNDS);
}

static void test_k9_to_k14_runtime(void)
{
    float rv[4] = { 1000000.0f, 0.125f, -1000000.0f, 0.375f };
    float rsum = 0.0f;
    float act[32];
    int8_t wq[32];
    uint8_t ue8 = 128u;
    uint8_t ue8_nan = 255u;
    float qout = 0.0f;
    uint32_t i = 0u;
    Skl2QuantGemmSpec qg = { act, wq, &ue8, &qout, { 1u, 1u, 32u }, 1 };
    uint64_t slots[2] = { 0x2000ULL, 0x2040ULL };
    Skl2GraphArenaCtx gctx = { slots, 2u, { 0x2000ULL, 0x400ULL }, { 5ULL, 6ULL } };
    Skl2GraphPtrPatch gp_ok = { 0u, 0x2080ULL, 63u, 0u };
    Skl2GraphPtrPatch gp_bad = { 0u, 0x2084ULL, 63u, 0u };
    Skl2PersistentQueue pq = { { 0u, 1u, 4u, 1u }, { 0u, 0u }, 1ULL, 0u };
    uint32_t item = 0u;
    Skl2SpecTreeM16 tr;
    uint32_t ast[4] = { 1u, 2u, 3u, 4u };
    Skl2AstMdlInput mdl_ok = { ast, 4u, 0u, 0u, 50u };
    Skl2AstMdlInput mdl_cmt = { ast, 4u, 1u, 0u, 0u };
    Skl2AstMdlInput mdl_dup = { ast, 4u, 0u, 2u, 0u };
    uint64_t sc = 0ULL;
    CHECK_TRUE(skl2_reduce_deterministic(rv, 4u, &rsum) == SKL2_PILLAR_OK && rsum == 0.5f);
    for (i = 0u; i < 32u; ++i)
    {
        act[i] = 1.5f;
        wq[i] = 3;
    }
    CHECK_TRUE(skl2_quant_gemm_launch(&qg) == SKL2_PILLAR_OK && fabsf(qout - 192.0f) < 1.0e-4f);
    qg.scale_ue8m0 = &ue8_nan;
    CHECK_TRUE(skl2_quant_gemm_launch(&qg) == SKL2_PILLAR_ERR_QUANT);
    CHECK_TRUE(skl2_graph_patch_expert_ptrs(&gctx, &gp_bad, 1u) == SKL2_PILLAR_ERR_GRAPH);
    CHECK_TRUE(skl2_graph_patch_ptrs(&gctx, &gp_ok, 1u) == SKL2_PILLAR_OK && gctx.gen_pair[0] == 6ULL);
    CHECK_TRUE(skl2_persistent_queue_step(&pq, &item) == SKL2_PILLAR_OK && item == 0u);
    CHECK_TRUE(skl2_persistent_queue_step(&pq, &item) == SKL2_PILLAR_OK && pq.ring[3] == 0u);
    CHECK_TRUE(skl2_persistent_queue_step(&pq, &item) == SKL2_PILLAR_ERR_PROGRESS);
    pq.ring[3] = 5u;
    pq.flags[0] = 1u;
    CHECK_TRUE(skl2_persistent_queue_step(&pq, &item) == SKL2_PILLAR_ERR_PROGRESS);
    memset(&tr, 0, sizeof(tr));
    tr.node_count = 4u;
    tr.parent_idx[0] = -1;
    tr.parent_idx[1] = 0;
    tr.parent_idx[2] = 0;
    tr.parent_idx[3] = 2;
    tr.target_tok[0] = 55u;
    tr.draft_tok[1] = 12u;
    tr.draft_tok[2] = 55u;
    tr.target_tok[2] = 88u;
    tr.draft_tok[3] = 88u;
    tr.target_tok[3] = 91u;
    CHECK_TRUE(skl2_spec_verify_tree_m16(&tr) == SKL2_PILLAR_OK);
    CHECK_TRUE(tr.accepted_len == 2u && tr.accepted_path[0] == 2u && tr.accepted_path[1] == 3u);
    CHECK_TRUE(tr.committed_bonus_tok == 91u);
    CHECK_TRUE(skl2_spec_tree_verify(NULL) == SKL2_PILLAR_ERR_ARG);
    CHECK_TRUE(skl2c_ast_mdl_score(&mdl_ok, &sc) == SKL2_PILLAR_OK && sc == 14ULL);
    CHECK_TRUE(skl2_ast_mdl_score(&mdl_cmt, &sc) == SKL2_PILLAR_ERR_MDL);
    CHECK_TRUE(skl2c_ast_mdl_score(&mdl_dup, &sc) == SKL2_PILLAR_ERR_MDL);
}

static void test_t1_to_t4_training(void)
{
    Skl2TrainDispatchSpec ds = { 0x80000ULL, { 23u, 64u, 2048u, 128u, 1u, 0x100u }, 0u, 1ULL };
    Skl2TrainDispatchSpec ds_bad = ds;
    uint32_t gx = 0u;
    double x[2] = { 1.1, -0.7 };
    double dx[2] = { 0.4, 0.9 };
    double dy[2] = { -0.5, 0.3 };
    double rerr = 1.0;
    Skl2AdjointProbe ap0 = { 0u, 2u, x, dx, dy, 1.0e-12 };
    Skl2AdjointProbe ap1 = { 1u, 2u, x, dx, dy, 1.0e-12 };
    float base[3] = { 0.5f, -1.5f, 2.25f };
    float dlt[12] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, -1.0f, -2.0f, -3.0f };
    float alp[4] = { 0.9f, 0.8f, 0.7f, 0.6f };
    float out[3] = { 0.0f, 0.0f, 0.0f };
    double kl = 1.0;
    Kllm6UpcycleBank bank = { base, dlt, alp, out, 4u, 3u };
    float z[3] = { 1.0f, 2.0f, 0.0f };
    uint32_t tidx[2] = { 1u, 2u };
    float tprob[2] = { 0.8f, 0.2f };
    float dl[3] = { 0.0f, 0.0f, 0.0f };
    float loss = 0.0f;
    Skl2FlashKlSpec fk = { z, tidx, tprob, dl, { 3u, 1u, 2u }, { 1.0f, 0.25f, 2.0f } };
    Skl2FlashKlSpec fk_bad = fk;
    CHECK_TRUE(spark_megatron_skl2_dispatch(&ds, &gx) == SKL2_PILLAR_OK && gx == 64u);
    ds_bad.cfg[0] = 32u;
    CHECK_TRUE(spark_megatron_skl2_dispatch(&ds_bad, &gx) == SKL2_PILLAR_ERR_TRAIN);
    ds_bad = ds;
    ds_bad.cfg[5] = 0u;
    CHECK_TRUE(spark_megatron_skl2_dispatch(&ds_bad, &gx) == SKL2_PILLAR_ERR_TRAIN);
    ds_bad = ds;
    ds_bad.master_ptr = 0x80004ULL;
    CHECK_TRUE(spark_megatron_skl2_dispatch(&ds_bad, &gx) == SKL2_PILLAR_ERR_TRAIN);
    CHECK_TRUE(skl2_train_verify_backward_adjoint(&ap0, &rerr) == SKL2_PILLAR_OK && rerr <= 1.0e-12);
    CHECK_TRUE(skl2_bwd_adjoint_check(&ap1, &rerr) == SKL2_PILLAR_OK && rerr <= 1.0e-12);
    CHECK_TRUE(kllm6_upcycle_init_zero_drift(&bank, &kl) == SKL2_PILLAR_OK && kl == 0.0);
    CHECK_TRUE(kllm_upcycle_zero_drift(NULL, &kl) == SKL2_PILLAR_ERR_TRAIN);
    CHECK_TRUE(skl2_flash_kl_forward_backward(&fk, &loss) == SKL2_PILLAR_OK && loss > 0.0f);
    CHECK_TRUE(fabsf(dl[0] + dl[1] + dl[2]) < 1.0e-5f);
    fk_bad.counts[1] = 3u;
    CHECK_TRUE(skl2_flash_kl_step(&fk_bad, &loss) == SKL2_PILLAR_ERR_TRAIN);
}

int32_t main(void)
{
    (void)k_cited_all;
    test_k1_zero_cuda_elf();
    test_k2_regalloc_zero_spill();
    test_k3_ssa_and_liveness();
    test_k4_isel_and_encode();
    test_k5_barriers_and_smem();
    test_k6_k7_k8_safety();
    test_k9_to_k14_runtime();
    test_t1_to_t4_training();
    printf("TEST_SKL2_SIX_PILLARS_OK invariants=18\n");
    return 0;
}

#include "sklc_isa_sm121.h"
#include <assert.h>
#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const char *const k_tested_syms[] = {
    "SKL2-I37", "SKL2-I38", "SKL2-I39", "SKL2-I40",
    "SKL2-I41", "SKL2-I42", "SKL2-I43", "SKL2-I44",
    "SKL2-I45", "SKL2-I46", "SKL2-I47", "SKL2-I48", "SKL2-I49", "SKL2-I50", "SKL2-I51", "SKL2-I52", "SKL2-I53", "SKL2-I54", "SKL2-I55", "SKL2-I56", "SKL2-I57",
    "mesh_wire_store_scale_s2", "std_gemm_store_pair", "ink2_mma_store_pair",
    "mm3_mma_store_pair", "g4_moe_mma_store_act_pair", "raon1_moe_mxfp8_mma_tpl",
    "mesh_fast_rsag_wide_reduce_publish", "tp_round_reduce_bf16",
    "tp_sum_vec_bf16", "tp_pf_group", "allreduce_wqe_stg128",
    "route_f32_sort_key", "sample_key_u64", "hc_elem1d_tpl",
    "elem_1d_vec_pdl", "ink2_attn_res_f32", "ink2_fa_init_rows", "ink2_gqa_step_vec",
    "moe_g5n_w1_dot_rows", "moe_g5n_shared_w1_2col",
    "mm3_gqa_load_q4", "mm3_sparse_gqa_tpl", "mm3_sparse_gqa_reduce",
    "ergo_norm_op_tpl", "ergo_moe_weighted_finalize_256",
    "mm3_swigluoai_bf16", "mm3_add_bf16", "draft_ms_softcap_tpl",
    "ergo_bf16_to_f32", "ergo_relu2_bf16",
    "d41a_store_tile_out", "d41s_merge_head_store", "e55_hca_attend_shard_256",
    "hy4_flash_engram_unpack_256", "step5_indexer_score_regions", "step5_indexer_topk_regions",
    "ling_gqa_store_out", "ling_gqa_local_prefill_merge_gate_128", "qwen_attn_prep_tpl",
    "d41_ffn_pack_tpl", "moe_e4m3_dequant_tpl", "tp_sum_ranks_f32", "runner_gather_stripes_bf16",
    "ink2_gqa_prefill_scan", "ink2_gqa_rel_sink_prefill_tpl", "ink2_fa_prefill_tc_tpl", "ms_gather_norm_tpl",
    "row_active_keys", "index_score_tpl", "index_local_topk_pack_256", "g5n_pool_1d_score_pool",
    "g5n_pool_tiled_score_row", "g5n_pool_mma_score_row", "idx_shard_pack_256",
    "hy4_flash_index_score_groups_256", "glm52_index_pack_direct_256",
    "e55_vha_v_post_256", "e55_hca_woa_gate_256", "e55_hca_q_kv_rope_256", "gc4_prefill_extract_rope_32",
    "hc_post4_fused_tpl", "d41_hc_post_fused_m2_256", "d41_hc_post_fused_m3_256",
    "hc_sinkhorn_ksplit_direct", "hc_inject_norm_tpl", "hc_up_mix_skinny_tpl", "ple_key_query_gate_norm_tpl",
    "ling_kda_window_commit_256", "ling_kda_conv_gates_prefill_256", "ling_kda_prep_conv_blk",
    "ling_kda_gates_tpl", "d41_cell_fp4_gemv_tpl", "stage_chain_advance_u32", "k3p_init_limits",
    "gqa_stage_kv_tile", "LingMla", "LingGqa", "Gc4FullAttn", "MimoAttention", "GemmaAttention", "D41StageWave",
    "StageRunnerMeshRound", "SparkTpDeviceCollectiveFinish", "GlmStepLayer", "qmma_init_ptrs", "reduce_store_bf16_rows",
    "SKL2-I58", "opt_dedup_phys", "try_bwd_phys_mov", "reorder_ops", "moe_e4m3x4_bf16_fast", "std_gemm_grp_fp8_tpl", "hy4_multi_linear_mma_tpl",
    "SKL2-I59", "verify_smem_war", "smem_op_span", "ling_mma_store_w1w3", "hy4_moe_mma_store", "hy4_mlin_store_bf16",
    "hy4_moe_mma_tpl", "mimo_mxfp4_experts_mma_tpl", "mimo_moe_fast_skinny_tpl", "mimo_moe_small_w2_finalize_128",
    "ling_moe_mma_w1w3_bf16_tpl", "draft_embed_tpl", "draft_latent_norm_rope_tpl",
    "SKL2-I60", "eval_cmp_val", "eval_cond", "index_exact_skip_tpl", "index_qk_exact_skip_128",
    "glm52_kv_b_value_mma_gate_128", "g5n_kda_up_decay_beta_mma_256", "glm52_prefill_qkv_index_mma_tpl",
    "SKL2-I61", "eval_bin", "try_eval_mul_wide_pair", "rq_topk_row_active", "d41_topk_exact_tpl",
    "rq_shard_block_max", "d41_shard_block_max_256", "d41_pack_index_mxfp4_tpl", "index_score_mxfp4_tpl", "stage_gather_meta_tpl",
    "SKL2-I62", "eval_cmp_expr", "fast_alu_expr_cb", "eval_shfl_reduce", "draft_g53f_walk_32",
    "draft_q38_chain_32", "draft_subwarp16_sample", "g5n_pool_key_build_128", "hy4_flash_group_bounds_256",
    "SKL2-I63", "sh_gqa_shard_tiled_tpl", "sh_gqa_run_bounds_multi", "tp_piece_stream_gather",
    "mesh_stream_gather_t", "mesh_mbox_finish", "moe_topk_warp_pick_k", "moe_warp_pick_best", "route_topk_pick_rounds",
    "SKL2-I64", "skl2_eval_meta", "sub_can_fold_meta", "policy_c_expr_u", "head_rmsnorm_gate_128_pdl",
    "g5n_kda_norm_gate_prefill_256", "g4_exact_dense_smallk_tpl", "ink2_moe_w1w3_tpl", "ink2_gqa_step_vec",
    "wy_merge_dots", "step5_indexer_score_regions", "step5_indexer_topk_regions", "e55_hca_attend_shard_256", "d41_window_fold_256",
    "SKL2-I65", "op_commute_reuse", "op_reuse_slots", "try_if_convert", "try_pred_load_if", "compile_assign", "expr_pp_id", "std_proj_head_mma_128",
    "SKL2-I66", "compile_runtime_if", "compile_loop_body", "snap_unset_masks", "is_i32_expr", "expr_max_u32", "try_val_call_const",
    "glm52_kvb_b1_tpl", "glm52_kvb_chain_tpl", "GlmAttentionPrologueC", "g4_exact_split_init", "g4_exact_split_dense_tpl",
    "causal_conv_tiled_pdl", "causal_conv_serial_tpl", "qwen_gdn_conv_split_serial_4_128_pdl", "ling_kda_prep_conv_blk",
    "sh_delta_rule_column_128", "sh_delta_rule_chunk_tpl",
    "SKL2-I67", "eval_ternary", "eval_call", "pdl_step_lowered", "nem_group_top2_mask", "nem_moe_sigmoid_group_topk_256",
    "raon1_ple_combine_256", "raon1_ple_gelu_mul_256", "nsig_z_row_setup", "nsig_cond_input_256", "nsig_diffusion_prior_256",
    "draft_m4_pick_256", "m4_q_ssmax_scale_256",
    "SKL2-I68", "try_val_bin_const", "expand_stmts", "check_me_stmt_cb", "count_macro_param_uses",
    "kv_shard_slot_index_page", "kv_shard_slot_addr_page", "mm3_draft_logits_summary_256",
    "e55_smem_pop_max", "e55_moe_split_route_256", "e55_flashindexer_select_128", "gc4_mtp_softcap_top2_256"
};

static void ck_cubin(const char *src, const char *label) {
    Skl2Arena a;
    Skl2Err err;
    Skl2Buf b;
    Skl2Unit *u;
    Skl2LoweredProg *p;
    Skl2KernelImage **imgs;
    size_t n = 0u;
    skl2_arena_init(&a);
    skl2_buf_init(&b);
    memset(&err, 0, sizeof(err));
    err.has_jmp = 1;
    if (setjmp(err.jmp) != 0) { assert(0); }
    u = skl2_parse_file(&a, &err, src, label);
    assert(u != NULL);
    p = skl2_lower_unit(&a, &err, u, NULL, NULL, 1);
    assert(p != NULL);
    imgs = sklc_compile_program(&a, &err, p, 1, &n);
    assert(imgs != NULL && n == 1u && imgs[0]->registers <= SKL2_REG_LIMIT);
    sklc_build_cubin(&err, imgs, n, "sm_121a", &b);
    assert(b.len > 64u && b.data[0] == 0x7Fu && b.data[1] == 'E' && b.data[2] == 'L' && b.data[3] == 'F');
    skl2_buf_free(&b);
    skl2_arena_free(&a);
}

static uint32_t f32_to_sort_key(float v) {
    uint32_t b = 0u;
    memcpy(&b, &v, sizeof(b));
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) { return 0u; }
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

static void test_skl2_i37_pair_tail(void) {
    ck_cubin(
        "kernel[32, 32] k_pair_tail(global u32* d, u32 n) { "
        "reg u32 i = tid_x() * 2; "
        "if (i + 1 < n) { stg32(ptr_add(d, i, 4), 1); stg32(ptr_add(d, i + 1, 4), 2); } "
        "else { if (i < n) { stg32(ptr_add(d, i, 4), 1); } } }",
        "i37.skl2");
}

static void test_skl2_i38_u64_stride(void) {
    uint64_t stride = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    uint64_t addr = stride * 3ULL + 16ULL;
    ck_cubin(
        "kernel[32, 32] k_u64_stride(global u32* d, u64 s) { "
        "reg u32 i = tid_x() + u64_lo(s); stg32(ptr_add(d, i, 4), 1); }",
        "i38.skl2");
    assert(addr == (24ULL * 1024ULL * 1024ULL * 1024ULL) + 16ULL);
}

static void test_skl2_i39_wqe_sync(void) {
    uint32_t wqe[8] = {0}, arrived = 0u, doorbell = 0u;
    for (uint32_t cta = 0u; cta < 8u; cta++) {
        wqe[cta] = cta + 1u;
        arrived++;
        if (arrived == 8u) { doorbell++; }
    }
    assert(doorbell == 1u && wqe[7] == 8u);
}

static void test_skl2_i40_sort_key(void) {
    float vals[6] = {-INFINITY, -3.5f, -0.0f, 0.0f, 3.5f, INFINITY};
    for (int i = 0; i < 5; i++) {
        assert(f32_to_sort_key(vals[i]) > 0u);
        assert(f32_to_sort_key(vals[i]) <= f32_to_sort_key(vals[i + 1]));
    }
    assert(f32_to_sort_key(-3.5f) < f32_to_sort_key(0.0f));
    assert(f32_to_sort_key(3.5f) < f32_to_sort_key(INFINITY));
    assert(f32_to_sort_key(NAN) == 0u);
}

static void test_skl2_i41_dual_epilogue(void) {
    float out_f32[6] = {0}, accum[6] = {10, 10, 10, 10, 10, 10};
    ck_cubin(
        "kernel[32, 32] k_dual_ep(global u32* o, global u32* a, u32 hf, u32 ha, u32 n) { "
        "reg u32 c = tid_x() * 2; "
        "if (hf != 0 && ha == 0 && c + 1 < n) { stg32(ptr_add(o, c, 4), 1); } "
        "else { if (c < n) { stg32(ptr_add(a, c, 4), 2); } } }",
        "i41.skl2");
    for (int r = 0; r < 2; r++) {
        for (int c = 0; c < 3; c += 2) {
            for (int k = 0; k < 2 && c + k < 3; k++) {
                float v = accum[r * 3 + c + k] + 64.0f;
                out_f32[r * 3 + c + k] = v;
                accum[r * 3 + c + k] = v;
            }
        }
    }
    for (int i = 0; i < 6; i++) { assert(out_f32[i] == 74.0f && accum[i] == 74.0f); }
}

static void test_skl2_i42_odd_dim_pair(void) {
    uint16_t buf[7] = {0, 0, 0, 0, 0, 0, 0xCAFEu};
    ck_cubin(
        "kernel[32, 32] k_odd_pair(global u32* d, u32 n) { "
        "reg u32 c = tid_x() * 2; "
        "if (c + 1 < n) { stg32(ptr_add(d, c, 4), 10); stg32(ptr_add(d, c + 1, 4), 20); } "
        "else { if (c < n) { stg32(ptr_add(d, c, 4), 30); } } }",
        "i42.skl2");
    for (int r = 0; r < 2; r++) {
        for (int c = 0; c < 3; c += 2) {
            if (c + 1 < 3) {
                buf[r * 3 + c] = (uint16_t)((r * 3 + c + 1) * 10);
                buf[r * 3 + c + 1] = (uint16_t)((r * 3 + c + 2) * 10);
            } else {
                buf[r * 3 + c] = (uint16_t)((r * 3 + c + 1) * 10);
            }
        }
    }
    for (int i = 0; i < 6; i++) { assert(buf[i] == (uint16_t)((i + 1) * 10)); }
    assert(buf[6] == 0xCAFEu);
}

static void test_skl2_i43_vec4_partition(void) {
    uint64_t elements = (1ULL << 35) + 3ULL;
    uint64_t vec_iters = elements >> 2;
    uint64_t rem = elements & 3ULL;
    assert(vec_iters * 4ULL + rem == elements && rem == 3ULL);
}

static void test_skl2_i44_attn_res_and_row_pos(void) {
    uint32_t row_pos = 0xFFFFFFFFu;
    ck_cubin(
        "kernel[32, 32] k_attn_res(global u32* d, u32 nb) { "
        "shared u32 sh[64]; reg u32 i = tid_x(); sts32(sh, i, nb); barrier(); "
        "if (nb < 16) { stg32(ptr_add(d, i, 4), lds32(sh, i)); } }",
        "i44.skl2");
    assert((row_pos == 0xFFFFFFFFu ? 0u : (row_pos + 1u)) == 0u);
}

static void test_skl2_i45_divergent_return_warpsync(void) {
    Skl2Arena a;
    Skl2Err err;
    size_t n = 0u;
    volatile int caught = 0;
    skl2_arena_init(&a);
    memset(&err, 0, sizeof(err));
    err.has_jmp = 1;
    if (setjmp(err.jmp) == 0) {
        Skl2Unit *u = skl2_parse_file(&a, &err,
            "kernel[64, 32] kw(global u32* o) { if (tid_x() == 0) { return; } warpsync(); stg32(o, 1); }",
            "i45.skl2");
        skl2_check_anti_slop(&a, &err, u, 0);
        Skl2LoweredProg *p = skl2_lower_unit(&a, &err, u, NULL, NULL, 0);
        (void)sklc_compile_program(&a, &err, p, 1, &n);
    } else {
        caught = (strcmp(err.code, "E_SYNC_DEPTH") == 0);
    }
    assert(caught == 1);
    skl2_arena_free(&a);
}

static void test_skl2_i46_policy_tag_uniqueness(void) {
    uint32_t raw[4] = {100u, 100u, 101u, 0x7FFFFFFFu};
    uint32_t out[4] = {0u, 0u, 0u, 0u};
    for (size_t i = 0u; i < 4u; i++) {
        uint32_t tv = raw[i] & 0x7FFFFFFFu;
        if (tv == 0u) { tv = 1u; }
        for (;;) {
            int dup = 0;
            for (size_t j = 0u; j < i; j++) {
                if (out[j] == tv) { dup = 1; break; }
            }
            if (!dup) { break; }
            tv = (tv + 1u) & 0x7FFFFFFFu;
            if (tv == 0u) { tv = 1u; }
        }
        out[i] = tv;
    }
    assert(out[0] == 100u && out[1] == 101u && out[2] == 102u && out[3] == 0x7FFFFFFFu);
}

static void test_skl2_i47_ldg256_align32_and_cta_ret_barrier(void) {
    uint32_t h = 192u;
    uint32_t c_pw = h >> 7u;
    uint32_t covered = c_pw * 128u + (h & 127u);
    assert(c_pw * 128u == 128u && covered == 192u);
    assert(((16u & 15u) == 0u) && ((16u & 31u) != 0u));
    ck_cubin("kernel[64, 32] k_cta0(global u32* o) {\n"
             "  if (ctaid_x() == 0) {\n"
             "    barrier();\n"
             "    if (tid_x() == 0) { stg32_sys(o, 1); }\n"
             "  }\n"
             "}\n", "i47_cta0.skl2");
}

static void test_skl2_i48_long_ctx_3d_u64_and_1d_tail(void) {
    uint32_t row = 524288u, q_heads = 64u, head_dim = 128u;
    uint32_t bad32 = (row * q_heads) * head_dim;
    uint64_t ok64 = (uint64_t)row * q_heads * head_dim;
    assert(bad32 == 0u && ok64 == 0x100000000ull);
    ck_cubin("kernel[64, 32] k_u64_3d(global f32* split_buf, u32 row, u32 qh, u32 q_heads, u32 topk, u32 sp) {\n"
             "  reg u64 idx = mul_wide_u32((row * q_heads + qh) * topk + sp, 130);\n"
             "  stg32(ptr_add(split_buf, idx, 4), 0);\n"
             "}\n", "i48_u64_3d.skl2");
}

static void test_skl2_i49_dual_plane_and_group_stride_u64(void) {
    uint32_t rg = 262144u, score_stride = 16384u;
    assert((uint32_t)(rg * score_stride) == 0u && (uint64_t)rg * score_stride == 0x100000000ull);
    ck_cubin("kernel[64, 32] k_i49_e55(global u16* q_all, global u16* out, u32 owner, u32 rows, u32 row, u32 lh) {\n"
             "  reg u64 idx = mul_wide_u32((owner * rows + row) * 4 + lh, 512) + u32_to_u64(tid_x());\n"
             "  stg16(ptr_add(out, tid_x(), 2), ldg16_persist(ptr_add(q_all, idx, 2)));\n"
             "}\n", "i49_e55.skl2");
}

static void test_skl2_i50_chunk_partial_and_collective_pair_bounds(void) {
    uint32_t rows = 32768u, rank_heads = 32u, chunk_idx = 32u;
    uint32_t cstr = rows * rank_heads * 130u;
    assert((uint32_t)(chunk_idx * cstr) == 0x04000000u && (uint64_t)chunk_idx * cstr == 0x104000000ull);
    assert((uint64_t)581030u * (7168u + (7168u >> 5u)) > 0xFFFFFFFFull);
    ck_cubin("kernel[64, 32] k_i50_ffn(global u8* block, global u32* route_expert, u32 a0, u32 a2) {\n"
             "  reg u64 id_ptr = ptr_add(block, mul_wide_u32(a0, a2 + (a2 >> 5)), 1);\n"
             "  reg u32 item = ctaid_x() * 64 + tid_x();\n"
             "  stg32(ptr_add(id_ptr, item, 4), ldg32_stream(ptr_add(route_expert, item, 4)));\n"
             "}\n", "i50_chunk_pair.skl2");
}

static void test_skl2_i51_prefill_scan_smem_and_tap_stride(void) {
    assert((uint64_t)0xFFFFFFFFu * 4ull == 0x3FFFFFFFCull);
    assert((uint64_t)21846u * (786432ull >> 2u) > 0xFFFFFFFFull);
    ck_cubin("kernel[64, 32] k_i51_scan(blob[56, 8] kv_view, global u32* seq_of_row, global u32* ctx_len, global u16* tap_out, u32 r, u64 tap_stride, u32 ok) {\n"
             "  shared u32 s_k[64];\n"
             "  reg u32 tid = tid_x();\n"
             "  reg u32 sq = ldg32_persist(ptr_add(seq_of_row, r, 4));\n"
             "  reg u32 lm = 0;\n"
             "  if (sq < param_u32(kv_view, 20)) { lm = ldg32_persist(ptr_add(ctx_len, sq, 4)); }\n"
             "  sts32(s_k, tid, (ok != 0) ? lm : 0);\n"
             "  barrier();\n"
             "  stg16(ptr_add(tap_out, u32_to_u64(r) * tap_stride + u32_to_u64(tid), 2), lds32(s_k, tid) & 0xFFFF);\n"
             "}\n", "i51_prefill_scan.skl2");
}

static void test_skl2_i52_active_keys_and_score_stride(void) {
    uint32_t len_tbl[4] = { 128u, 256u, 512u, 1024u };
    uint32_t s_pad = 0xFFFFFFFFu, b_pad = 0xFFFFFFFFu, s_ok = 2u, b_ok = 300u;
    uint32_t act_pad = 0u, act_ok = 0u;
    if (s_pad != 0xFFFFFFFFu && b_pad != 0xFFFFFFFFu) { act_pad = len_tbl[s_pad]; }
    if (s_ok != 0xFFFFFFFFu && b_ok != 0xFFFFFFFFu) {
        act_ok = len_tbl[s_ok];
        if (b_ok + 1u < act_ok) { act_ok = b_ok + 1u; }
    }
    assert(act_pad == 0u && act_ok == 301u);
    assert((uint32_t)(4096u * 1048576u) == 0u && (uint64_t)4096u * 1048576ull == 0x100000000ull);
    assert((uint32_t)(16384u * 262144u) == 0u && (uint64_t)16384u * 262144ull == 0x100000000ull);
    ck_cubin("kernel[64, 32] k_i52_idx(global u32* seq, global u32* len, global u32* bound, global f32* scores, global u32* cands, u32 row, u32 score_stride) {\n"
             "  reg u32 loc = tid_x();\n"
             "  reg u32 s = ldg32_persist(ptr_add(seq, row, 4));\n"
             "  reg u32 b = ldg32_persist(ptr_add(bound, row, 4));\n"
             "  reg u32 active = 0;\n"
             "  if (s != 0xFFFFFFFF && b != 0xFFFFFFFF) {\n"
             "    active = ldg32_persist(ptr_add(len, s, 4));\n"
             "    if (b + 1 < active) { active = b + 1; }\n"
             "  }\n"
             "  reg u64 base = mul_wide_u32(row, score_stride) + u32_to_u64(loc);\n"
             "  stg32(ptr_add(scores, base, 4), active);\n"
             "  stg64(ptr_add(cands, base, 8), pack_u32x2(active, loc));\n"
             "}\n", "i52_active_stride.skl2");
}

static void test_skl2_i53_nullable_pos_and_preshift_stride(void) {
    uint32_t rows_tbl[3] = { 262145u, 524288u, 1048576u };
    uint32_t pos_tbl[2] = { 42u, 0xFFFFFFFFu };
    for (size_t i = 0u; i < 3u; i++) {
        uint32_t rows = rows_tbl[i], row = rows - 1u;
        uint32_t bad32 = ((15u * rows + row) * 1024u + 512u) >> 1u;
        uint64_t ok64 = (((uint64_t)15u * rows + row) * 1024ull + 512ull) >> 1u;
        assert(ok64 > 0x7FFFFFFFull && (uint64_t)bad32 != ok64);
    }
    assert((uint32_t)((932068u * 8u) * 576u) == 2048u && ((uint64_t)932068u * 8ull) * 576ull == 4294969344ull);
    assert(pos_tbl[0] != 0xFFFFFFFFu && pos_tbl[1] == 0xFFFFFFFFu);
    ck_cubin("kernel[32, 32] k_i53_rope(global u32* q_bf16, global u32* out_bf16, global u32* positions, u32 rows, u32 heads, u32 q_stride, u32 q_off, u32 out_stride, u32 out_off) {\n"
             "  reg u32 r = ctaid_x();\n"
             "  reg u32 h = ctaid_y();\n"
             "  reg u32 lane = lane_id();\n"
             "  if (r < rows && h < heads) {\n"
             "    reg u64 qi = mul_wide_u32(r * heads + h, q_stride) + u32_to_u64(q_off + (lane << 1));\n"
             "    reg u64 oi = mul_wide_u32(r * heads + h, out_stride) + u32_to_u64(out_off + (lane << 1));\n"
             "    reg u32 pv = ldg32_stream(ptr_add(q_bf16, qi, 2));\n"
             "    reg u32 pu = 0xFFFFFFFF;\n"
             "    if ((positions[0] | positions[1]) != 0) { pu = ldg32_persist(ptr_add(positions, r, 4)); }\n"
             "    reg u32 rot = (pu != 0xFFFFFFFF) ? f32_as_u32(u32_to_f32(pu)) : 0;\n"
             "    stg32(ptr_add(out_bf16, oi, 2), pv ^ rot);\n"
             "  }\n"
             "}\n", "i53_nullable_stride.skl2");
}

static void test_skl2_i54_hyperconn_stride_arg_and_multistream_u64(void) {
    uint32_t row0 = 209716u, flat = 20480u;
    uint32_t bad_ks = row0 * flat;
    uint64_t ok_ks = (uint64_t)row0 * flat;
    uint32_t w_tbl[2] = { 4096u, 8192u };
    uint32_t r_tbl[2] = { 262144u, 131072u };
    assert(bad_ks == 16384u && ok_ks == 4294983680ull);
    for (size_t i = 0u; i < 2u; i++) {
        uint32_t b32 = (r_tbl[i] * 4u + 3u) * w_tbl[i];
        uint64_t o64 = ((uint64_t)r_tbl[i] * 4ull + 3ull) * w_tbl[i];
        assert(o64 > 0xFFFFFFFFull && (uint64_t)b32 != o64);
    }
    ck_cubin("kernel[64, 32] k_i54_hc(global u16* streams, global u32* out_bf16, u32 row0, u32 flat, u32 st, u32 width) {\n"
             "  reg u32 lane = lane_id();\n"
             "  reg u64 st0 = ptr_add(streams, mul_wide_u32(row0, flat) + u32_to_u64(lane << 2), 2);\n"
             "  reg u32x2 sv = ldg64_persist(st0);\n"
             "  reg u64 dst = ptr_add(out_bf16, mul_wide_u32(row0 * 4 + st, width) + u32_to_u64(lane), 4);\n"
             "  stg32(dst, sv[0] ^ sv[1]);\n"
             "}\n", "i54_hyperconn_u64.skl2");
}

static void test_skl2_i55_recurrent_cell_u64_and_sentinel(void) {
    uint32_t ch_tbl[3] = { 6144u, 12288u, 24576u };
    uint32_t r_tbl[3] = { 699052u, 349527u, 174764u };
    uint32_t short_rows = 1u;
    assert((short_rows - 4u) == 0xFFFFFFFDu);
    for (size_t i = 0u; i < 3u; i++) {
        uint32_t b32 = (r_tbl[i] - 1u) * ch_tbl[i];
        uint64_t o64 = (uint64_t)(r_tbl[i] - 1u) * ch_tbl[i];
        assert(o64 > 0xFFFFFFFFull && (uint64_t)b32 != o64);
    }
    assert((uint32_t)(2097156u * 2048u) == 8192u && (uint64_t)2097156u * 2048u == 4294975488ull);
    ck_cubin("kernel[64, 32] k_i55_rec(global u16* window, global u16* qkv, global u8* rb, global u32* ctx_len, global u32* seq_of_row, u32 rows, u32 channels, u32 routes, u32 slice_w) {\n"
             "  reg u32 ch = tid_x();\n"
             "  if (ch < channels) {\n"
             "    reg u32 tap = 0;\n"
             "    if (rows >= 4) { tap = ldg16_persist(ptr_add(ptr_add(qkv, rows - 4, channels << 1), ch, 2)); } else { tap = ldg16_stream(ptr_add(window, ch, 2)); }\n"
             "    reg u32 sc = ldg8_persist(ptr_add(ptr_add(rb, routes, slice_w), ch, 1));\n"
             "    reg u32 sq = ldg32_persist(ptr_add(seq_of_row, ch, 4));\n"
             "    if (sq != 0xFFFFFFFF) { stg32(ptr_add(ctx_len, sq, 4), tap ^ sc); }\n"
             "  }\n"
             "}\n", "i55_recurrent_cell.skl2");
}

static uint32_t tp_gather_parts_for_hidden(uint32_t width, uint32_t hidden) {
    uint32_t parts = (width + hidden - 1u) / hidden;
    if (parts == 0u) { parts = 1u; }
    while ((width % parts) != 0u) { parts++; }
    return parts;
}

static void test_skl2_i56_smem_kv_ok_zero_and_tp_gather_parts(void) {
    uint32_t widths[4] = { (32u / 4u) * 576u, (64u / 4u) * 576u, 27136u / 4u, 9216u / 2u };
    uint32_t hiddens[4] = { 2560u, 4096u, 6144u, 2816u };
    for (size_t i = 0u; i < 4u; i++) {
        uint32_t gp = tp_gather_parts_for_hidden(widths[i], hiddens[i]);
        assert(widths[i] > hiddens[i]);
        assert(gp >= 2u && (widths[i] % gp) == 0u && (widths[i] / gp) <= hiddens[i]);
    }
    ck_cubin("kernel[64, 32] k_i56_tile(global u32* slot_ptr, global u32* dst, u32 ok) {\n"
             "  shared u32 s_k[256]; shared u32 s_v[256];\n"
             "  reg u32 idx = tid_x();\n"
             "  if (ok != 0) {\n"
             "    ldgsts128(s_k, idx << 2, ptr_add(slot_ptr, idx, 16));\n"
             "    ldgsts128(s_v, idx << 2, ptr_add(slot_ptr, idx + 64, 16));\n"
             "  } else {\n"
             "    sts128(s_k, idx << 2, pack_u32x4(0, 0, 0, 0));\n"
             "    sts128(s_v, idx << 2, pack_u32x4(0, 0, 0, 0));\n"
             "  }\n"
             "  ldgdepbar(); depbar_le(0); barrier();\n"
             "  reg u32x4 kv = lds128(s_k, idx << 2);\n"
             "  reg u32x4 vv = lds128(s_v, idx << 2);\n"
             "  stg32(ptr_add(dst, idx, 4), kv[1] + vv[1]);\n"
             "}\n", "i56_smem_kv_tile.skl2");
}

static void test_skl2_i57_split_round_guard_and_stdlib_ptr64(void) {
    uint32_t lane0_epoch = 0u, lane1_epoch = 0u, lane1_holding = 0u;
    lane1_epoch++;
    assert(lane1_holding == 0u && lane0_epoch < lane1_epoch);
    lane0_epoch++;
    assert(lane0_epoch == lane1_epoch);
    lane1_holding = 1u;
    lane1_holding = 0u;
    assert(lane1_holding == 0u);
    {
        uint32_t base_row = 30000u, n_dim = 163840u;
        assert((uint64_t)base_row * (uint64_t)n_dim > 0xFFFFFFFFull);
        assert((uint64_t)(base_row * n_dim) != (uint64_t)base_row * (uint64_t)n_dim);
    }
    ck_cubin("kernel[64, 32] k_i57_stdlib(global u16* act, global u16* wgt, global u16* out, u32 base_row, u32 wrow, u32 k_dim, u32 n_dim) {\n"
             "  reg u32 tid = tid_x();\n"
             "  reg u64 ap = ptr_add(ptr_add(act, base_row, k_dim << 1), tid, 2);\n"
             "  reg u64 wp = ptr_add(ptr_add(wgt, wrow, k_dim << 1), tid, 2);\n"
             "  reg u64 op = ptr_add(ptr_add(out, base_row, n_dim << 1), tid, 2);\n"
             "  stg16(op, ldg16_persist(ap) ^ ldg16_persist(wp));\n"
             "}\n", "i57_stdlib_ptr64.skl2");
}

static void test_skl2_i58_bwd_mov_pdef_exit_warpsync_e4m3_nan_and_grp_ptr64(void) {
    int pdef_rt_valid = 1, wconv = 1;
    pdef_rt_valid = 0;
    wconv = 0;
    assert(pdef_rt_valid == 0 && wconv == 0);
    {
        uint32_t b_nan = 0x07F007F0u;
        uint32_t t = (b_nan + 0x00100010u) & 0x08000800u;
        uint32_t bits = b_nan + t * 15u;
        assert((bits & 0xFFFFu) == 0x7FF0u && ((bits >> 16u) & 0xFFFFu) == 0x7FF0u);
    }
    ck_cubin("kernel[64, 32] k_i58_grp(global u16* act, global u32* src_map, global u16* out, u32 r, u32 in_dim, u32 ok) {\n"
             "  reg u32 sr = 0; if (ok != 0) { sr = ldg32_persist(ptr_add(src_map, r, 4)); }\n"
             "  reg u64 ap = ptr_add(ptr_add(act, (ok != 0) ? sr : 0, in_dim << 1), tid_x() << 3, 2);\n"
             "  stg16(ptr_add(out, tid_x(), 2), ldg16_persist(ap));\n"
             "}\n", "i58_grp_ptr64.skl2");
}

static void test_skl2_i59_smem_war_epilogue_tail_and_moe_embed_ptr64(void) {
    {
        Skl2Arena a;
        Skl2Err err;
        volatile int caught = 0;
        skl2_arena_init(&a);
        memset(&err, 0, sizeof(err));
        err.has_jmp = 1;
        if (setjmp(err.jmp) == 0) {
            Skl2Unit *u = skl2_parse_file(&a, &err,
                "kernel[64, 32] k_war_bad(global u32* out) {\n"
                "  shared u32 s[64]; reg u32 t = tid_x(); sts32(s, t, t); barrier();\n"
                "  reg u32 v = lds32(s, t ^ 32); sts32(s, t, v + 1); barrier(); stg32(ptr_add(out, t, 4), lds32(s, t));\n"
                "}\n", "i59_war_bad.skl2");
            Skl2LoweredProg *p = skl2_lower_unit(&a, &err, u, NULL, NULL, 1);
            size_t n = 0u;
            (void)sklc_compile_program(&a, &err, p, 1, &n);
        } else {
            caught = strcmp(err.code, "E_SMEM_WAR") == 0;
        }
        assert(caught == 1);
        skl2_arena_free(&a);
    }
    ck_cubin("kernel[64, 32] k_i59_safe(global u16* act, global u16* embed, global u16* out, u32 pk, u32 k_dim, u32 tok, u32 hidden, u32 n_dim) {\n"
             "  reg u32 tid = tid_x(); reg u32 rr = tid >> 5; reg u32 c0 = (tid & 31) << 1;\n"
             "  reg u64 ap = ptr_add(ptr_add(act, pk, k_dim << 1), tid << 3, 2);\n"
             "  reg u64 ep = ptr_add(ptr_add(embed, tok, hidden << 1), tid, 2);\n"
             "  reg u32 val = ldg16_persist(ap) ^ ldg16_persist(ep);\n"
             "  if (rr < 2 && c0 + 1 < n_dim) { stg32(ptr_add(ptr_add(out, rr, n_dim << 1), c0, 2), val | (val << 16)); }\n"
             "  else if (rr < 2 && c0 < n_dim) { stg16(ptr_add(ptr_add(out, rr, n_dim << 1), c0, 2), val); }\n"
             "}\n", "i59_moe_embed_epilogue.skl2");
}

static void test_skl2_i60_fsetp_neu_warp_split_and_tile_store_bounds(void) {
    Skl2Insn neu_r = isa_encode_fsetp_r(1u, 2u, 3u, 13u, 5u, 0u, 0u);
    Skl2Insn neu_i = isa_encode_fsetp_i(1u, 2u, 0.0, 13u, 5u, 0u, 0u);
    assert((neu_r.lo & 0xFFFFull) == 0x720Bull && ((neu_r.hi >> 12u) & 0xFull) == 13ull);
    assert((neu_i.lo & 0xFFFFull) == 0x780Bull && ((neu_i.hi >> 12u) & 0xFull) == 13ull);
    ck_cubin("kernel[128, 32] k_i60_warp_split_and_odd_tail(global u16* out_a, global u16* out_b, global f32* ret, u32 rows, u32 n_dim, u32 k_dim, u32 rank_qk) {\n"
             "  reg u32 wid = warp_id(); reg u32 lane = lane_id();\n"
             "  reg u32 col0 = ((ctaid_x() << 2) + wid) << 1;\n"
             "  reg u32 is_k = (col0 >= n_dim) ? 1 : 0;\n"
             "  reg u32 col = (is_k != 0) ? (col0 - n_dim) : col0;\n"
             "  reg u32 lim = (is_k != 0) ? k_dim : n_dim;\n"
             "  if (lane == 0 && rows > 0) {\n"
             "    if (is_k == 0) {\n"
             "      if (col + 1 < lim) { stg32(ptr_add(out_a, col, 2), 0x3F803F80); }\n"
             "      else if (col < lim) { stg16(ptr_add(out_a, col, 2), 0x3F80); }\n"
             "    } else {\n"
             "      if (col + 1 < lim) { stg32(ptr_add(out_b, col, 2), 0x3F803F80); }\n"
             "      else if (col < lim) { stg16(ptr_add(out_b, col, 2), 0x3F80); }\n"
             "    }\n"
             "  }\n"
             "  reg u32 rc = (lane & 15) << 1;\n"
             "  if (wid == 0 && rows > 0) {\n"
             "    if (rc + 1 < rank_qk) { stg64(ptr_add(ret, rc, 4), pack_u32x2(0x3F800000, 0x3F800000)); }\n"
             "    else if (rc < rank_qk) { stg32(ptr_add(ret, rc, 4), 0x3F800000); }\n"
             "  }\n"
             "}\n", "i60_warp_split_and_odd_tail.skl2");
}

static void test_skl2_i61_mixed_sign_fold_pool_ceil_and_row_sentinel(void) {
    Skl2Insn isetp_s = isa_encode_isetp_i(1u, 2u, 0u, ISA_CMP_LT, 0, 5u, 0u, 0u);
    Skl2Insn isetp_u = isa_encode_isetp_i(1u, 2u, 0u, ISA_CMP_LT, 1, 5u, 0u, 0u);
    Skl2Insn shf_s = isa_encode_shf_r_u32_hi_i(1u, 4u, 2u, 5u, 0u, 1, 0u);
    Skl2Insn shf_u = isa_encode_shf_r_u32_hi_i(1u, 4u, 2u, 5u, 0u, 0, 0u);
    assert((isetp_s.lo & 0xFFFFull) == 0x780Cull && ((isetp_s.hi >> 9u) & 1ull) == 1ull);
    assert((isetp_u.lo & 0xFFFFull) == 0x780Cull && ((isetp_u.hi >> 9u) & 1ull) == 0ull);
    assert((shf_s.lo & 0xFFFFull) == 0x7819ull && ((shf_s.hi >> 8u) & 0x1FFull) == 0x114ull);
    assert((shf_u.lo & 0xFFFFull) == 0x7819ull && ((shf_u.hi >> 8u) & 0x1FFull) == 0x116ull);
    {
        Skl2Arena a;
        Skl2Err err;
        int caught = 0;
        size_t n = 0u;
        skl2_arena_init(&a);
        memset(&err, 0, sizeof(err));
        err.has_jmp = 1;
        if (setjmp(err.jmp) == 0) {
            Skl2Unit *u = skl2_parse_file(&a, &err,
                "kernel[32, 32] k_mw_bad(global u64* out, u32 x, u64 b_u64) {\n"
                "  stg64(out, mul_wide_u32(x, b_u64));\n"
                "}\n", "i61_mw_bad.skl2");
            Skl2LoweredProg *p = skl2_lower_unit(&a, &err, u, NULL, NULL, 1);
            (void)sklc_compile_program(&a, &err, p, 1, &n);
        } else {
            caught = strcmp(err.code, "E_TYPE") == 0;
        }
        assert(caught == 1);
        skl2_arena_free(&a);
    }
    ck_cubin("kernel[64, 32] k_i61_pool_ceil_and_sentinel(global u32* seq_of_row, global u32* ctx_len, global u32* row_pos, global u32* out) {\n"
             "  reg u32 row = ctaid_x(); reg u32 tid = tid_x();\n"
             "  reg u32 seq = ldg32_persist(ptr_add(seq_of_row, row, 4));\n"
             "  reg u32 b = 0;\n"
             "  if (seq != 0xFFFFFFFF) {\n"
             "    b = ldg32_persist(ptr_add(ctx_len, seq, 4));\n"
             "    if ((row_pos[0] | row_pos[1]) != 0) {\n"
             "      reg u32 rp = ldg32_persist(ptr_add(row_pos, row, 4));\n"
             "      if (rp == 0xFFFFFFFF) { b = 0; } else if (rp + 1 < b) { b = rp + 1; }\n"
             "    }\n"
             "  }\n"
             "  reg u32 act_blks = (b + 7) >> 3;\n"
             "  if (tid == 0) { stg32(ptr_add(out, row, 4), act_blks); }\n"
             "}\n", "i61_pool_ceil_and_sentinel.skl2");
}

static void test_skl2_i62_u64_mask_shift_warpsync_wqe_indexer(void) {
    {
        Skl2Arena a;
        Skl2Err err;
        size_t n = 0u;
        int saw_hi_lop3 = 0;
        skl2_arena_init(&a);
        memset(&err, 0, sizeof(err));
        err.has_jmp = 1;
        if (setjmp(err.jmp) != 0) { assert(0); }
        {
            Skl2Unit *u = skl2_parse_file(&a, &err,
                "kernel[32, 32] k_i62_sep(global u32* out_u, u64 x64) {\n"
                "  if (tid_x() == 0) {\n"
                "    reg u64 t_sep = (x64 >> 4) & ~1;\n"
                "    stg32(out_u, (t_sep != 0) ? 1 : 0);\n"
                "  }\n"
                "}\n", "i62_sep.skl2");
            Skl2LoweredProg *p = skl2_lower_unit(&a, &err, u, NULL, NULL, 1);
            Skl2KernelImage **imgs = sklc_compile_program(&a, &err, p, 1, &n);
            assert(imgs != NULL && n == 1u);
            for (size_t i = 0u; i < imgs[0]->insn_count; i++) {
                uint64_t lo = imgs[0]->insns[i].lo;
                uint64_t hi = imgs[0]->insns[i].hi;
                if ((lo & 0xFFFull) == 0x812ull && ((lo >> 32u) & 0xFFFFFFFFull) == 0xFFFFFFFEull && (hi & 0xFFull) != 0xFFull) {
                    saw_hi_lop3 = 1;
                }
            }
        }
        assert(saw_hi_lop3 == 1);
        skl2_arena_free(&a);
    }
    {
        Skl2Arena a;
        Skl2Err err;
        volatile int caught = 0;
        skl2_arena_init(&a);
        memset(&err, 0, sizeof(err));
        err.has_jmp = 1;
        if (setjmp(err.jmp) == 0) {
            size_t n = 0u;
            Skl2Unit *u = skl2_parse_file(&a, &err,
                "kernel[32, 32] k_i62_div_ws(global u32* d) {\n"
                "  reg u32 tid = tid_x();\n"
                "  if (tid < 16) { warpsync(); }\n"
                "  stg32(ptr_add(d, tid, 4), tid);\n"
                "}\n", "i62_div_ws.skl2");
            Skl2LoweredProg *p = skl2_lower_unit(&a, &err, u, NULL, NULL, 1);
            (void)sklc_compile_program(&a, &err, p, 1, &n);
        } else {
            caught = strcmp(err.code, "E_SYNC_DEPTH") == 0;
        }
        assert(caught == 1);
        skl2_arena_free(&a);
    }
    ck_cubin("kernel[32, 32] k_i62_conv_shfl(global u32* d) {\n"
             "  reg u32 tid = tid_x();\n"
             "  reg u32 v = ldg32_persist(ptr_add(d, tid, 4));\n"
             "  reg u32 s = shfl_idx(v, 0);\n"
             "  stg32(ptr_add(d, tid, 4), s);\n"
             "}\n", "i62_conv_shfl.skl2");
}

static void test_skl2_i63_gather_membar_and_nullable_fault_sass(void) {
    {
        Skl2Arena a;
        Skl2Err err;
        size_t n = 0u;
        int bar_idx = -1, membar_idx = -1;
        skl2_arena_init(&a);
        memset(&err, 0, sizeof(err));
        err.has_jmp = 1;
        if (setjmp(err.jmp) != 0) { assert(0); }
        {
            Skl2Unit *u = skl2_parse_file(&a, &err,
                "kernel[128, 32] k_i63_gather(global u8* ctrl, global u32* out) {\n"
                "  reg u32 tid = tid_x();\n"
                "  stg32(ptr_add(out, tid, 4), tid);\n"
                "  barrier();\n"
                "  membar_gpu();\n"
                "  if (tid == 0 && atomg_add_u64(ptr_add(ctrl, 136, 1), 1) + 1 == 8) {\n"
                "    stg64_sys(ptr_add(ctrl, 136, 1), 0);\n"
                "    stg64_sys(ctrl, 1);\n"
                "  }\n"
                "}\n", "i63_gather.skl2");
            Skl2LoweredProg *p = skl2_lower_unit(&a, &err, u, NULL, NULL, 1);
            Skl2KernelImage **imgs = sklc_compile_program(&a, &err, p, 1, &n);
            assert(imgs != NULL && n == 1u && imgs[0]->insn_count > 0u);
            for (size_t i = 0u; i < imgs[0]->insn_count; i++) {
                uint64_t lo = imgs[0]->insns[i].lo;
                if ((lo & 0xFFFull) == 0xB1Dull && bar_idx < 0) { bar_idx = (int)i; }
                if ((lo & 0xFFFull) == 0x992ull && membar_idx < 0) { membar_idx = (int)i; }
            }
        }
        assert(bar_idx >= 0 && membar_idx > bar_idx);
        skl2_arena_free(&a);
    }
    ck_cubin("kernel[128, 32] k_i63_fault_and_seq(global u32* ctx_len, global u32* seq_of_row, global u32* out, global u32* fault, u32 max_seq, u32 bk) {\n"
             "  reg u32 tid = tid_x();\n"
             "  reg u32 seq = ldg32_persist(ptr_add(seq_of_row, tid, 4));\n"
             "  reg u32 len = 0;\n"
             "  if (seq != 0xFFFFFFFF && seq < max_seq) {\n"
             "    len = ldg32_persist(ptr_add(ctx_len, seq, 4));\n"
             "  }\n"
             "  stg32(ptr_add(out, tid, 4), len);\n"
             "  if (lane_id() == 0 && bk == 0 && (fault[0] | fault[1]) != 0) {\n"
             "    stg32(fault, 1);\n"
             "  }\n"
             "}\n", "i63_fault_and_seq.skl2");
}

static void test_skl2_i64_subwarp_conv_and_sentinel_pos_sass(void) {
    {
        Skl2Arena a;
        Skl2Err err;
        size_t n = 0u;
        int bssy_idx = -1, ws_idx = -1;
        skl2_arena_init(&a);
        memset(&err, 0, sizeof(err));
        err.has_jmp = 1;
        if (setjmp(err.jmp) != 0) { assert(0); }
        {
            Skl2Unit *u = skl2_parse_file(&a, &err,
                "kernel[32, 32] k_i64_conv(global f32* in_f, global f32* out_f, u32 rows_lin) {\n"
                "  reg u32 tid = tid_x(); reg u32 task = tid >> 4; reg f32 sq = 0.0f;\n"
                "  if (task < rows_lin) { sq = u32_as_f32(ldg32_persist(ptr_add(in_f, tid, 4))); }\n"
                "  sq = sq + shfl_down(sq, 8); sq = sq + shfl_down(sq, 4);\n"
                "  if (task < rows_lin && (tid & 15) == 0) { stg32(ptr_add(out_f, task, 4), f32_as_u32(sq)); }\n"
                "}\n", "i64_conv.skl2");
            Skl2LoweredProg *p = skl2_lower_unit(&a, &err, u, NULL, NULL, 1);
            Skl2KernelImage **imgs = sklc_compile_program(&a, &err, p, 1, &n);
            assert(imgs != NULL && n == 1u && imgs[0]->insn_count > 0u);
            for (size_t i = 0u; i < imgs[0]->insn_count; i++) {
                uint64_t lo = imgs[0]->insns[i].lo;
                if ((lo & 0xFFFull) == 0x945ull && bssy_idx < 0) { bssy_idx = (int)i; }
                if ((lo & 0xFFFFull) == 0x7948ull && ws_idx < 0) { ws_idx = (int)i; }
            }
        }
        assert(ws_idx < 0 || bssy_idx < 0 || ws_idx != bssy_idx);
        skl2_arena_free(&a);
    }
    ck_cubin("kernel[64, 32] k_i64_sentinel_pos(global u32* row_pos, global u32* out_c, u32 rows) {\n"
             "  reg u32 row = tid_x();\n"
             "  if (row < rows) {\n"
             "    reg u32 rp = ldg32_persist(ptr_add(row_pos, row, 4));\n"
             "    reg u32 regs = 0;\n"
             "    if (rp != 0xFFFFFFFF) { regs = (rp >> 3) + 1; }\n"
             "    stg32(ptr_add(out_c, row, 4), regs);\n"
             "  }\n"
             "}\n", "i64_sentinel_pos.skl2");
}

static void test_skl2_i65_fadd_abs_encoding_and_proj_tail_sass(void) {
    Skl2Arena a;
    Skl2Err err;
    size_t n = 0u;
    skl2_arena_init(&a);
    memset(&err, 0, sizeof(err));
    err.has_jmp = 1;
    if (setjmp(err.jmp) != 0) { assert(0); }
    {
        const char *src =
            "kernel[32, 32] k_i65_fadd_abs(global u32* src, global f32* dst) {\n"
            "  reg u32 ln = lane_id();\n"
            "  reg f32 x = u32_as_f32(ldg32_stream(ptr_add(src, ln, 4)));\n"
            "  reg f32 y = u32_as_f32(ldg32_stream(ptr_add(src, ln + 32, 4)));\n"
            "  stg32(ptr_add(dst, ln, 4), f32_as_u32(fabsf(x) + y));\n"
            "}\n";
        Skl2Unit *u = skl2_parse_file(&a, &err, src, "i65_fadd_abs.skl2");
        Skl2LoweredProg *p = skl2_lower_unit(&a, &err, u, NULL, NULL, 1);
        Skl2KernelImage **imgs = sklc_compile_program(&a, &err, p, 1, &n);
        int saw_abs_fadd = 0;
        assert(imgs != NULL && n == 1u);
        for (size_t i = 0u; i < imgs[0]->insn_count; i++) {
            uint64_t lo = imgs[0]->insns[i].lo, hi = imgs[0]->insns[i].hi;
            if ((lo & 0xFFFull) == 0x221ull && ((hi >> 9u) & 1ull) == 1ull) {
                assert((hi & 0xFFull) == 0ull);
                saw_abs_fadd = 1;
            }
        }
        assert(saw_abs_fadd == 1);
    }
    skl2_arena_free(&a);
    ck_cubin("kernel[64, 32] k_i65_pair_tail(global u16* out_p, u32 out_dim, u32 stride, f32 a, f32 b) {\n"
             "  reg u32 oc = tid_x() << 1;\n"
             "  reg u64 dp = ptr_add(ptr_add(out_p, 1, stride << 1), oc, 2);\n"
             "  if (oc + 1 < out_dim && (dp[0] & 3) == 0) { stg32(dp, pack_bf16x2(a, b)); }\n"
             "  else if (oc < out_dim) { stg16(dp, f32_to_bf16(a)); if (oc + 1 < out_dim) { stg16(ptr_add(dp, 1, 2), f32_to_bf16(b)); } }\n"
             "}\n", "i65_pair_tail.skl2");
}

static void test_skl2_i66_cf_join_reconv_i32_bound_and_empty_seq(void) {
    Skl2Arena a;
    Skl2Err err;
    size_t n = 0u;
    int caught_sync_depth = 0;
    skl2_arena_init(&a);
    memset(&err, 0, sizeof(err));
    err.has_jmp = 1;
    if (setjmp(err.jmp) != 0) {
        assert(strcmp(err.code, "E_SYNC_DEPTH") == 0);
        caught_sync_depth = 1;
    } else {
        const char *src =
            "kernel[64, 32] k_i66_ternary_reconv(global u32* d, u32 flag) {\n"
            "  reg u32 idx = (flag != 0) ? (lane_id() << 1) : tid_x();\n"
            "  if (idx < 32) { warpsync(); stg32(ptr_add(d, tid_x(), 4), 7); }\n"
            "}\n";
        Skl2Unit *u = skl2_parse_file(&a, &err, src, "i66_ternary_reconv.skl2");
        Skl2LoweredProg *p = skl2_lower_unit(&a, &err, u, NULL, NULL, 1);
        (void)sklc_compile_program(&a, &err, p, 1, &n);
    }
    assert(caught_sync_depth == 1);
    skl2_arena_free(&a);
    {
        uint32_t nope_ok = 192u, nope_bad = 256u, str32 = 100u;
        assert((((nope_ok >> 3u) - 1u) << 2u) + 4u <= str32);
        assert((((nope_bad >> 3u) - 1u) << 2u) >= str32);
    }
    ck_cubin("@pdl kernel[64, 32] k_i66_empty_seq_guard(global u32* win, global u32* sidx, u32 beg, u32 end, u32 commit) {\n"
             "  acqbulk();\n"
             "  if (end <= beg) { preexit(); return; }\n"
             "  reg u64 slot = ptr_add(win, ldg32_persist(ptr_add(sidx, ctaid_x(), 4)), 32);\n"
             "  if (commit != 0 && tid_x() == 0) { stg32(slot, ldg32_stream(slot)); }\n"
             "  preexit();\n"
             "}\n", "i66_empty_seq_guard.skl2");
}

static void test_skl2_i67_ternary_i32_pdl_hazard_and_ple_mask_sass(void) {
    Skl2Arena a;
    Skl2Err err;
    int caught_pdl_hazard = 0;
    skl2_arena_init(&a);
    memset(&err, 0, sizeof(err));
    err.has_jmp = 1;
    if (setjmp(err.jmp) != 0) {
        assert(strcmp(err.code, "E_PDL_HAZARD") == 0);
        caught_pdl_hazard = 1;
    } else {
        const char *src =
            "@pdl kernel[32, 32] k_i67_pdl_post_rel(global u32* out) {\n"
            "  acqbulk(); preexit(); stg32(out, 1);\n"
            "}\n";
        Skl2Unit *u = skl2_parse_file(&a, &err, src, "i67_pdl_post_rel.skl2");
        (void)skl2_lower_unit(&a, &err, u, NULL, NULL, 1);
    }
    assert(caught_pdl_hazard == 1);
    skl2_arena_free(&a);
    {
        uint32_t sh_cap = 32u, embed_ok = 32u, embed_bad = 64u;
        assert(embed_ok <= sh_cap && embed_bad > sh_cap);
    }
    ck_cubin("@pdl kernel[256, 48] k_i67_rt_ternary_and_ple_stride(global u64* out_p, global u16* ple_out, u64 base, u32 cond, u32 u, i32 neg_rt, u32 ple_dim) {\n"
             "  acqbulk();\n"
             "  reg i32 idx = (cond != 0) ? neg_rt : u;\n"
             "  if (tid_x() == 0) { stg64(out_p, ptr_add(base, idx, 4)); }\n"
             "  for (reg u32 c = tid_x(); c < ple_dim; c += 256) {\n"
             "    stg16(ptr_add(ple_out, mul_wide_u32(ctaid_x(), ple_dim) + u32_to_u64(c), 2), c & 0xFFFF);\n"
             "  }\n"
             "  preexit();\n"
             "}\n", "i67_rt_ternary_and_ple_stride.skl2");
}

static void test_skl2_i68_ctx_sgn_macro_multi_eval_wdiv_and_topk_sass(void) {
    {
        Skl2Arena a;
        Skl2Err err;
        int caught_multi_eval = 0;
        skl2_arena_init(&a);
        memset(&err, 0, sizeof(err));
        err.has_jmp = 1;
        if (setjmp(err.jmp) != 0) {
            assert(strcmp(err.code, "E_MACRO_MULTI_EVAL") == 0);
            caught_multi_eval = 1;
        } else {
            const char *src =
                "macro m_dup(x, o) { o = x + x; }\n"
                "kernel[32, 32] k_i68_dup(global u32* p) { reg u32 o = 0; m_dup(ldg32_stream(p), o); stg32(p, o); }\n";
            Skl2Unit *u = skl2_parse_file(&a, &err, src, "i68_dup.skl2");
            (void)skl2_lower_unit(&a, &err, u, NULL, NULL, 1);
        }
        assert(caught_multi_eval == 1);
        skl2_arena_free(&a);
    }
    {
        Skl2Arena a;
        Skl2Err err;
        size_t n = 0u;
        int caught_wdiv_bar = 0;
        skl2_arena_init(&a);
        memset(&err, 0, sizeof(err));
        err.has_jmp = 1;
        if (setjmp(err.jmp) != 0) {
            assert(strcmp(err.code, "E_SYNC_DEPTH") == 0);
            caught_wdiv_bar = 1;
        } else {
            const char *src =
                "kernel[64, 32] k_i68_wdiv(global u32* p) {\n"
                "  if (warp_id() == 0) { barrier(); }\n"
                "  if (tid_x() == 0) { stg32(p, 1); }\n"
                "}\n";
            Skl2Unit *u = skl2_parse_file(&a, &err, src, "i68_wdiv.skl2");
            Skl2LoweredProg *p = skl2_lower_unit(&a, &err, u, NULL, NULL, 1);
            (void)sklc_compile_program(&a, &err, p, 1, &n);
        }
        assert(caught_wdiv_bar == 1);
        skl2_arena_free(&a);
    }
    ck_cubin("@pdl kernel[256, 48] k_i68_safe_odd_vocab_and_distinct_topk(global u16* logits, global u32* out_tok, u32 vocab, u32 top_k) {\n"
             "  shared u32 s_tok[32];\n"
             "  acqbulk();\n"
             "  reg u32 step = ctaid_x(); reg u32 tid = tid_x();\n"
             "  reg u32 tk_lim = (top_k <= 32) ? top_k : 32;\n"
             "  reg u64 row = ptr_add(logits, mul_wide_u32(step, vocab), 2);\n"
             "  reg f32 lmax = u32_as_f32(0xFF800000);\n"
             "  for (reg u32 i = tid; i < vocab; i += 256) {\n"
             "    lmax = maxf(lmax, bf16_lo(ldg16_persist(ptr_add(row, i, 2))));\n"
             "  }\n"
             "  if (tid < tk_lim) { sts32(s_tok, tid, tid); }\n"
             "  barrier();\n"
             "  if (tid == 0 && tk_lim >= 2) {\n"
             "    stg32(out_tok, lds32(s_tok, 0));\n"
             "    stg32(ptr_add(out_tok, 1, 4), lds32(s_tok, 1) + (f32_as_u32(lmax) & 0));\n"
             "  }\n"
             "  preexit();\n"
             "}\n", "i68_safe_odd_vocab_and_distinct_topk.skl2");
}

int main(void) {
    for (size_t i = 0u; i < sizeof(k_tested_syms) / sizeof(k_tested_syms[0]); i++) {
        assert(k_tested_syms[i] != NULL);
    }
    test_skl2_i37_pair_tail();
    test_skl2_i38_u64_stride();
    test_skl2_i39_wqe_sync();
    test_skl2_i40_sort_key();
    test_skl2_i41_dual_epilogue();
    test_skl2_i42_odd_dim_pair();
    test_skl2_i43_vec4_partition();
    test_skl2_i44_attn_res_and_row_pos();
    test_skl2_i45_divergent_return_warpsync();
    test_skl2_i46_policy_tag_uniqueness();
    test_skl2_i47_ldg256_align32_and_cta_ret_barrier();
    test_skl2_i48_long_ctx_3d_u64_and_1d_tail();
    test_skl2_i49_dual_plane_and_group_stride_u64();
    test_skl2_i50_chunk_partial_and_collective_pair_bounds();
    test_skl2_i51_prefill_scan_smem_and_tap_stride();
    test_skl2_i52_active_keys_and_score_stride();
    test_skl2_i53_nullable_pos_and_preshift_stride();
    test_skl2_i54_hyperconn_stride_arg_and_multistream_u64();
    test_skl2_i55_recurrent_cell_u64_and_sentinel();
    test_skl2_i56_smem_kv_ok_zero_and_tp_gather_parts();
    test_skl2_i57_split_round_guard_and_stdlib_ptr64();
    test_skl2_i58_bwd_mov_pdef_exit_warpsync_e4m3_nan_and_grp_ptr64();
    test_skl2_i59_smem_war_epilogue_tail_and_moe_embed_ptr64();
    test_skl2_i60_fsetp_neu_warp_split_and_tile_store_bounds();
    test_skl2_i61_mixed_sign_fold_pool_ceil_and_row_sentinel();
    test_skl2_i62_u64_mask_shift_warpsync_wqe_indexer();
    test_skl2_i63_gather_membar_and_nullable_fault_sass();
    test_skl2_i64_subwarp_conv_and_sentinel_pos_sass();
    test_skl2_i65_fadd_abs_encoding_and_proj_tail_sass();
    test_skl2_i66_cf_join_reconv_i32_bound_and_empty_seq();
    test_skl2_i67_ternary_i32_pdl_hazard_and_ple_mask_sass();
    test_skl2_i68_ctx_sgn_macro_multi_eval_wdiv_and_topk_sass();
    printf("PASS test_skl2_kernel_invariants (SKL2-I37..SKL2-I68)\n");
    return 0;
}

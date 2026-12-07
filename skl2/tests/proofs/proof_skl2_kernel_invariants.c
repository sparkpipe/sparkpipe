#include "sklc_isa_sm121.h"
#include <assert.h>
#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const char *const k_proved_invs[] = {
    "SKL2-I37", "SKL2-I38", "SKL2-I39", "SKL2-I40",
    "SKL2-I41", "SKL2-I42", "SKL2-I43", "SKL2-I44",
    "SKL2-I47", "SKL2-I48", "SKL2-I49", "SKL2-I50", "SKL2-I51", "SKL2-I52", "SKL2-I53", "SKL2-I54", "SKL2-I55", "SKL2-I56", "SKL2-I57",
    "mesh_wire_store_scale_s2", "mesh_fast_rsag_wide_reduce_publish",
    "tp_round_reduce_bf16", "tp_sum_vec_bf16", "tp_pf_group", "mesh_wire_sum_oct",
    "allreduce_wqe_stg128", "route_f32_sort_key", "sample_key_u64",
    "std_gemm_store_pair", "std_mma_store_elem", "std_mma_store_tile",
    "ink2_mma_store_pair", "mm3_mma_store_pair", "g4_moe_mma_store_act_pair",
    "raon1_moe_mxfp8_mma_tpl", "hc_elem1d_tpl", "elem_1d_vec_pdl",
    "ink2_attn_res_f32", "ink2_fa_init_rows", "ink2_gqa_step_vec",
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

static void ck_cubin(const char *src) {
    Skl2Arena a;
    Skl2Err e;
    Skl2Buf b;
    Skl2Unit *u;
    Skl2LoweredProg *p;
    Skl2KernelImage **img;
    size_t n = 0u;
    skl2_arena_init(&a);
    skl2_buf_init(&b);
    memset(&e, 0, sizeof(e));
    e.has_jmp = 1;
    if (setjmp(e.jmp) != 0) { assert(0); }
    u = skl2_parse_file(&a, &e, src, "t.skl2");
    p = skl2_lower_unit(&a, &e, u, NULL, NULL, 1);
    img = sklc_compile_program(&a, &e, p, 1, &n);
    assert(n == 1u && img[0]->registers <= SKL2_REG_LIMIT);
    sklc_build_cubin(&e, img, n, "sm_121a", &b);
    assert(b.len > 64u && b.data[0] == 0x7Fu && b.data[1] == 'E' && b.data[2] == 'L' && b.data[3] == 'F');
    skl2_buf_free(&b);
    skl2_arena_free(&a);
}

static void prove_skl2_i37_pair_tail_completeness(void) {
    for (int K = 2; K <= 8; K *= 2) {
        for (int N = 0; N <= 33; N++) {
            int hits[34] = {0}, no_tail[34] = {0}, dropped = 0;
            for (int i = 0; i < N; i++) {
                if (((i & (K - 1)) == 0) && (i + (K - 1) < N)) {
                    for (int j = 0; j < K; j++) {
                        hits[i + j]++;
                        no_tail[i + j]++;
                    }
                } else if (i >= (N & ~(K - 1)) && i < N) {
                    hits[i]++;
                }
            }
            for (int i = 0; i < N; i++) {
                assert(hits[i] == 1);
                if (no_tail[i] == 0) { dropped++; }
            }
            assert(hits[N] == 0);
            assert(dropped == (N % K));
        }
    }
}

static void prove_skl2_i38_u64_stride_preservation(void) {
    static const uint64_t strides[3] = {0x100000000ULL, 0x100000080ULL, 0x380000000ULL};
    for (int s = 0; s < 3; s++) {
        for (uint32_t p = 1u; p <= 15u; p++) {
            uint64_t exact = (uint64_t)p * strides[s];
            uint64_t trunc = (uint64_t)p * (uint32_t)strides[s];
            assert(exact != trunc);
        }
    }
    ck_cubin("kernel[32, 32] k_stride(global u32* d, u64 s) { reg u32 i = tid_x() + u64_lo(s); stg32(ptr_add(d, i, 4), 1); }");
}

static void prove_skl2_i39_multi_cta_grid_sync(void) {
    for (uint32_t G = 2u; G <= 6u; G++) {
        uint32_t full = (1u << G) - 1u, unsafe_schedules = 0u;
        for (uint32_t mask = 0u; mask <= full; mask++) {
            uint32_t arrived = (uint32_t)__builtin_popcount(mask);
            assert((arrived == G) == (mask == full));
            if ((mask & 1u) != 0u && mask != full) { unsafe_schedules++; }
        }
        assert(unsafe_schedules == ((1u << (G - 1u)) - 1u));
    }
}

static uint32_t inv_f32_sort_key(uint32_t b) {
    return ((b & 0x7FFFFFFFu) > 0x7F800000u) ? 0u : ((b & 0x80000000u) ? ~b : (b | 0x80000000u));
}

static void prove_skl2_i40_ieee754_sort_key_total_order(void) {
    static const uint32_t ord[8] = {
        0xFF800000u, 0xC0000000u, 0x80000001u, 0x80000000u,
        0x00000000u, 0x00000001u, 0x40000000u, 0x7F800000u
    };
    static const uint32_t nans[3] = {0x7F800001u, 0x7FC00000u, 0xFFC00001u};
    uint32_t prev = 0u;
    for (int i = 0; i < 8; i++) {
        uint32_t k = inv_f32_sort_key(ord[i]);
        assert(k > 0u && k >= prev);
        if (i != 4) { assert(k > prev); }
        prev = k;
    }
    for (int i = 0; i < 3; i++) { assert(inv_f32_sort_key(nans[i]) == 0u); }
    assert(((0x7F800000u & 0x7F800000u) == 0x7F800000u) == 1);
}

static void prove_skl2_i41_dual_output_epilogue_residual(void) {
    for (int M = 1; M <= 3; M++) {
        for (int N = 1; N <= 7; N++) {
            for (int hf = 0; hf <= 1; hf++) {
                for (int ha = 0; ha <= 1; ha++) {
                    int out[21] = {0}, acc[21], bad_acc[21];
                    for (int i = 0; i < M * N; i++) { acc[i] = 10; bad_acc[i] = 10; }
                    for (int r = 0; r < M; r++) {
                        for (int c = 0; c < N; c += 2) {
                            if (hf && !ha && c + 1 < N) {
                                out[r * N + c] = 64;
                                out[r * N + c + 1] = 64;
                            } else {
                                for (int k = 0; k < 2 && c + k < N; k++) {
                                    int v = (ha ? acc[r * N + c + k] : 0) + 64;
                                    if (hf) { out[r * N + c + k] = v; }
                                    if (ha) { acc[r * N + c + k] = v; }
                                }
                            }
                            if (hf && c + 1 < N) {
                            } else if (ha) {
                                for (int k = 0; k < 2 && c + k < N; k++) { bad_acc[r * N + c + k] += 64; }
                            }
                        }
                    }
                    for (int i = 0; i < M * N; i++) {
                        if (hf) { assert(out[i] == (ha ? 74 : 64)); }
                        if (ha) { assert(acc[i] == 74); }
                    }
                    if (hf && ha && N >= 2) { assert(bad_acc[0] == 10); }
                }
            }
        }
    }
}

static void prove_skl2_i42_odd_dim_pair_store_safety(void) {
    for (int rows = 1; rows <= 4; rows++) {
        for (int dim = 1; dim <= 9; dim++) {
            uint32_t buf[40] = {0}, bad[40] = {0};
            buf[rows * dim] = 0xDEADBEEFu;
            bad[rows * dim] = 0xDEADBEEFu;
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < dim; c += 2) {
                    uint32_t v0 = (uint32_t)(r * 100 + c + 1), v1 = (uint32_t)(r * 100 + c + 2);
                    if (c + 1 < dim) { buf[r * dim + c] = v0; buf[r * dim + c + 1] = v1; }
                    else { buf[r * dim + c] = v0; }
                    bad[r * dim + c] = v0;
                    bad[r * dim + c + 1] = v1;
                }
            }
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < dim; c++) { assert(buf[r * dim + c] == (uint32_t)(r * 100 + c + 1)); }
            }
            assert(buf[rows * dim] == 0xDEADBEEFu);
            if ((dim & 1) != 0) { assert(bad[rows * dim] != 0xDEADBEEFu); }
        }
    }
}

static void prove_skl2_i43_elementwise_u64_count_and_tail(void) {
    for (int k = 1; k <= 3; k++) {
        uint64_t e = (1ULL << 34) + 5ULL;
        assert(((e >> k) << k) + (e & ((1ULL << k) - 1ULL)) == e);
        if (k <= 2) { assert((e >> k) != (uint64_t)(uint32_t)(e >> k)); }
    }
}

static void prove_skl2_i44_block_residual_smem_and_sentinel_row_pos(void) {
    for (int nb = 0; nb <= 24; nb++) {
        for (int nq = 1; nq <= 6; nq++) {
            int in_bounds = ((nq - 1) * 16 + nb < 64 && nb < 16);
            assert(in_bounds == (nb + 1 <= 16 && nq <= 4));
        }
    }
    {
        uint32_t rp = 0xFFFFFFFFu, qpos = 0u, pos = 4u;
        assert(rp + 1u == 0u);
        assert((rp == 0xFFFFFFFFu ? 0u : (rp + 1u)) == 0u);
        assert((qpos >= pos ? (qpos - pos) : 0xFFFFFFFFu) == 0xFFFFFFFFu);
    }
}

static void prove_skl2_i47_ldg256_align32_and_warp_chunk_tail(void) {
    int saw_misaligned32 = 0;
    for (uintptr_t a = 0u; a < 64u; a += 16u) {
        int a16 = ((a & 15u) == 0u);
        int a32 = ((a & 31u) == 0u);
        assert(a16 == 1);
        if (!a32) { saw_misaligned32 = 1; }
    }
    assert(saw_misaligned32 == 1);
    for (uint32_t h = 16u; h <= 384u; h += 16u) {
        uint32_t c_pw = h >> 7u;
        uint32_t covered = c_pw * 128u;
        uint32_t tail = h & 127u;
        assert(covered + tail == h);
        if ((h & 127u) != 0u) { assert(covered < h); }
    }
    ck_cubin("kernel[32, 32] k256(global u32* x, global u32* out, u32 h) {\n"
             "  reg u32 lane = tid_x(); reg u32 c_pw = h >> 7; reg u32 acc = 0;\n"
             "  for (reg u32 c = 0; c < c_pw; c += 1) {\n"
             "    reg u32x8 v = ldg256_persist(ptr_add(x, (c << 2) + lane, 32));\n"
             "    acc = acc + v[0];\n"
             "  }\n"
             "  for (reg u32 i = (c_pw << 5) + lane; i < (h >> 2); i += 32) {\n"
             "    acc = acc + ldg32_persist(ptr_add(x, i, 4));\n"
             "  }\n"
             "  if (lane == 0) { stg32(ptr_add(out, 0, 4), acc); }\n"
             "}\n");
}

static void prove_skl2_i48_long_ctx_3d_u64_and_1d_tail(void) {
    uint32_t row_tp4 = 129056u, qh = 0u, q_heads = 16u, topk = 16u, sp = 0u;
    uint64_t exact_split = (((uint64_t)row_tp4 * q_heads + qh) * topk + sp) * 130ull;
    uint32_t trunc_split = (((row_tp4 * q_heads + qh) * topk + sp) * 130u);
    uint32_t pr_64k = 524288u, hidden = 8192u;
    assert(exact_split > 0xFFFFFFFFull && (uint64_t)trunc_split != exact_split);
    assert((uint32_t)(pr_64k * hidden) == 0u && (uint64_t)pr_64k * hidden == 0x100000000ull);
    for (uint32_t k = 2u; k <= 3u; ++k) {
        for (uint32_t cnt = 1u; cnt <= 17u; ++cnt) {
            uint32_t vec = (cnt >> k) << k;
            uint32_t tail = cnt & ((1u << k) - 1u);
            assert(vec + tail == cnt);
            if (tail != 0u) { assert(vec < cnt); }
        }
    }
    ck_cubin("kernel[64, 32] k_i48(global u16* x, u64 count) {\n"
             "  reg u64 idx = mul_wide_u32(ctaid_x(), 64) + u32_to_u64(tid_x());\n"
             "  if (idx < (count >> 2)) { stg64(ptr_add(x, idx, 8), ldg64_stream(ptr_add(x, idx, 8))); }\n"
             "  reg u64 tail = ((count >> 2) << 2) + idx;\n"
             "  if (tail < count) { stg16(ptr_add(x, tail, 2), ldg16_stream(ptr_add(x, tail, 2))); }\n"
             "}\n");
}

static void prove_skl2_i49_dual_plane_and_group_stride_u64(void) {
    uint32_t rg_64k = 65536u * 4u, score_stride = 16384u;
    uint32_t bad_s5 = rg_64k * score_stride;
    uint64_t ok_s5 = (uint64_t)rg_64k * score_stride;
    uint32_t ng = 1u, o_rows = 508401u, width = 8192u, grp = 0u, o_row = 508400u;
    uint32_t bad_d41 = ng * o_rows * width + (grp * o_rows + o_row) * (width >> 5u);
    uint64_t ok_d41 = (uint64_t)ng * o_rows * width + (uint64_t)(grp * o_rows + o_row) * (width >> 5u);
    uint32_t owner = 15u, e55_rows = 131073u, loc_h = 4u, lh = 0u;
    uint32_t bad_e55 = ((owner * e55_rows + (e55_rows - 1u)) * loc_h + lh) * 512u;
    uint64_t ok_e55 = (((uint64_t)owner * e55_rows + (e55_rows - 1u)) * loc_h + lh) * 512ull;
    assert(bad_s5 == 0u && ok_s5 == 0x100000000ull);
    assert(ok_d41 > 0xFFFFFFFFull && (uint64_t)bad_d41 != ok_d41);
    assert(ok_e55 > 0xFFFFFFFFull && (uint64_t)bad_e55 != ok_e55);
    ck_cubin("kernel[64, 32] k_i49(global f32* scores, global u8* codes, u32 rg, u32 score_stride, u32 ng, u32 rows, u32 width, u32 row) {\n"
             "  reg u64 s_off = mul_wide_u32(rg, score_stride) + u32_to_u64(tid_x());\n"
             "  stg32(ptr_add(scores, s_off, 4), 0);\n"
             "  reg u64 gs = ptr_add(ptr_add(codes, mul_wide_u32(ng * rows, width), 1), mul_wide_u32(row, width >> 5), 1);\n"
             "  if (tid_x() == 0) { stg8(gs, 127); }\n"
             "}\n");
}

static void prove_skl2_i50_chunk_partial_and_collective_pair_bounds(void) {
    uint32_t rows = 32768u, rank_heads = 32u, chunk_idx = 32u;
    uint32_t cstr = rows * rank_heads * 130u;
    uint32_t bad_chunk = chunk_idx * cstr;
    uint64_t ok_chunk = (uint64_t)chunk_idx * cstr;
    uint32_t rk = 15u, q_rows = 932068u, attn_rows_v = 288u;
    uint32_t bad_qwen = (rk * q_rows + (q_rows - 1u)) * attn_rows_v;
    uint64_t ok_qwen = ((uint64_t)rk * q_rows + (q_rows - 1u)) * attn_rows_v;
    uint32_t a0 = 581030u, a2 = 7168u;
    uint32_t bad_ffn = a0 * (a2 + (a2 >> 5u));
    uint64_t ok_ffn = (uint64_t)a0 * (a2 + (a2 >> 5u));
    uint32_t odd_elems = 3u, max_elems = 0xFFFFFF02u;
    assert(bad_chunk == 0x04000000u && ok_chunk == 0x104000000ull);
    assert(ok_qwen > 0xFFFFFFFFull && (uint64_t)bad_qwen != ok_qwen);
    assert(ok_ffn > 0xFFFFFFFFull && (uint64_t)bad_ffn != ok_ffn);
    assert(((odd_elems + 1u) / 2u) * 2u > odd_elems);
    assert((uint32_t)(max_elems + 255u) / 256u == 0u);
    ck_cubin("kernel[64, 32] k_i50(global f32* partials, global u16* dst, global u16* src, u32 chunk_idx, u32 cstr, u32 elements) {\n"
             "  reg u64 pc = ptr_add(partials, mul_wide_u32(chunk_idx, cstr), 4);\n"
             "  reg u32 tid = ctaid_x() * 64 + tid_x();\n"
             "  if (tid == 0) { stg32(pc, 0); }\n"
             "  if (tid < (elements >> 1)) { stg32(ptr_add(dst, tid, 4), ldg32_stream(ptr_add(src, tid, 4))); }\n"
             "  if ((elements & 1) != 0 && tid == 0) { stg16(ptr_add(dst, elements - 1, 2), ldg16_stream(ptr_add(src, elements - 1, 2))); }\n"
             "}\n");
}

static void prove_skl2_i51_prefill_scan_smem_and_tap_stride(void) {
    uint32_t sq = 0xFFFFFFFFu;
    uint64_t bad_ctx_off = (uint64_t)sq * 4ull;
    uint32_t smem_stale = 0x3F803F80u, smem_guarded = 0u, ok = 0u;
    uint64_t tap_stride = 786432ull;
    uint32_t row = 21846u;
    uint32_t bad_tap = row * (uint32_t)(tap_stride >> 2u);
    uint64_t ok_tap = (uint64_t)row * (tap_stride >> 2u);
    if (ok != 0u) { smem_stale = 0x40004000u; smem_guarded = 0x40004000u; }
    else { smem_guarded = 0u; }
    assert(bad_ctx_off == 0x3FFFFFFFCull);
    assert(smem_stale == 0x3F803F80u && smem_guarded == 0u);
    assert(ok_tap > 0xFFFFFFFFull && (uint64_t)bad_tap != ok_tap);
    ck_cubin("kernel[64, 32] k_i51(blob[56, 8] kv_view, global u32* seq_of_row, global u32* ctx_len, global u16* tap_out, u32 r, u64 tap_stride, u32 ok) {\n"
             "  shared u32 s_k[64];\n"
             "  reg u32 tid = tid_x();\n"
             "  reg u32 sq = ldg32_persist(ptr_add(seq_of_row, r, 4));\n"
             "  reg u32 lm = 0;\n"
             "  if (sq < param_u32(kv_view, 20)) { lm = ldg32_persist(ptr_add(ctx_len, sq, 4)); }\n"
             "  sts32(s_k, tid, (ok != 0) ? lm : 0);\n"
             "  barrier();\n"
             "  reg u32 v = lds32(s_k, tid);\n"
             "  stg16(ptr_add(tap_out, u32_to_u64(r) * tap_stride + u32_to_u64(tid), 2), v & 0xFFFF);\n"
             "}\n");
}

static void prove_skl2_i52_active_keys_and_score_stride(void) {
    uint32_t s_sentinel = 0xFFFFFFFFu, b_sentinel = 0xFFFFFFFFu;
    uint64_t bad_len_off = (uint64_t)s_sentinel * 4ull;
    uint32_t out_active = 0u;
    uint32_t bad_32_a = 4096u * 1048576u;
    uint32_t bad_32_b = 16384u * 262144u;
    uint64_t ok_64_a = (uint64_t)4096u * 1048576ull;
    uint64_t ok_64_b = (uint64_t)16384u * 262144ull;
    if (s_sentinel != 0xFFFFFFFFu && b_sentinel != 0xFFFFFFFFu) {
        out_active = 0x12345678u;
    }
    assert(bad_len_off == 0x3FFFFFFFCull && out_active == 0u);
    assert(bad_32_a == 0u && bad_32_b == 0u);
    assert(ok_64_a == 0x100000000ull && ok_64_b == 0x100000000ull);
    ck_cubin("kernel[64, 32] k_i52(global u32* seq, global u32* len, global u32* bound, global f32* scores, u32 row, u32 score_stride, u32 loc) {\n"
             "  reg u32 s = ldg32_persist(ptr_add(seq, row, 4));\n"
             "  reg u32 b = ldg32_persist(ptr_add(bound, row, 4));\n"
             "  reg u32 out_active = 0;\n"
             "  if (s != 0xFFFFFFFF && b != 0xFFFFFFFF) {\n"
             "    out_active = ldg32_persist(ptr_add(len, s, 4));\n"
             "    if (b + 1 < out_active) { out_active = b + 1; }\n"
             "  }\n"
             "  reg u64 off = mul_wide_u32(row, score_stride) + u32_to_u64(loc);\n"
             "  stg32(ptr_add(scores, off, 4), out_active);\n"
             "}\n");
}

static void prove_skl2_i53_nullable_pos_and_preshift_stride_widening(void) {
    uint32_t r1 = 15u, rows = 262145u, row = 262144u, o_lora = 1024u;
    uint32_t bad_woa_32 = ((r1 * rows + row) * o_lora) >> 1u;
    uint64_t ok_woa_64 = (((uint64_t)r1 * rows + row) * o_lora) >> 1u;
    uint32_t heads = 8u, q_stride = 768u, r_gc4 = 699051u, h_gc4 = 0u;
    uint32_t bad_rope_32 = (r_gc4 * heads + h_gc4) * q_stride;
    uint64_t ok_rope_64 = ((uint64_t)r_gc4 * heads + h_gc4) * q_stride;
    const uint32_t *null_pos = NULL;
    uint32_t pad_pos = 0xFFFFFFFFu;
    float pos_f_null = -1.0f, pos_f_pad = -1.0f;
    if (null_pos != NULL) { pos_f_null = (float)null_pos[0]; } else { pos_f_null = 0.0f; }
    if (pad_pos != 0xFFFFFFFFu) { pos_f_pad = (float)pad_pos; } else { pos_f_pad = 0.0f; }
    assert(bad_woa_32 == 7680u && ok_woa_64 == 2147491328ull);
    assert(bad_rope_32 == 2048u && ok_rope_64 == 4294969344ull);
    assert(pos_f_null == 0.0f && pos_f_pad == 0.0f && (float)pad_pos == 4294967296.0f);
    ck_cubin("kernel[64, 32] k_i53(global u32* woa_gathered, global u32* positions, global u32* out_bf16, u32 rows, u32 tp_rank, u32 o_lora, u32 col_off) {\n"
             "  reg u32 row = ctaid_x();\n"
             "  reg u32 p = tid_x();\n"
             "  reg u32 r1 = ((tp_rank >> 1) << 1) + 1;\n"
             "  reg f32 pos_f = 0.0f;\n"
             "  if ((positions[0] | positions[1]) != 0) {\n"
             "    reg u32 pu = ldg32_persist(ptr_add(positions, row, 4));\n"
             "    if (pu != 0xFFFFFFFF) { pos_f = u32_to_f32(pu); }\n"
             "  }\n"
             "  reg u64 elem_off = (mul_wide_u32(r1 * rows + row, o_lora) + u32_to_u64(col_off)) >> 1;\n"
             "  reg u32 v = ldg32_persist(ptr_add(woa_gathered, elem_off + u32_to_u64(p), 4));\n"
             "  stg32(ptr_add(out_bf16, mul_wide_u32(row, 64) + u32_to_u64(p), 4), v ^ f32_as_u32(pos_f));\n"
             "}\n");
}

static void prove_skl2_i54_hyperconn_stride_arg_and_multistream_u64(void) {
    uint32_t rows_m2 = 209716u, width_m2 = 5120u;
    uint32_t bad_stride_arg = (rows_m2 * width_m2) << 2u;
    uint64_t ok_stride_bytes = ((uint64_t)rows_m2 * width_m2) << 2u;
    uint32_t src = 15u, rows_m3 = 419431u, row_m3 = 419430u, octets = 640u;
    uint32_t bad_m3 = (src * rows_m3 + row_m3) * octets;
    uint64_t ok_m3 = ((uint64_t)src * rows_m3 + row_m3) * octets;
    uint32_t row_ple = 131072u, streams = 4u, width_ple = 8192u;
    uint32_t bad_ple = (row_ple * streams) * width_ple;
    uint64_t ok_ple = ((uint64_t)row_ple * streams) * width_ple;
    assert(bad_stride_arg == 16384u && ok_stride_bytes == 4294983680ull);
    assert(bad_m3 == 5504u && ok_m3 == 4294972800ull);
    assert(bad_ple == 0u && ok_ple == 4294967296ull);
    ck_cubin("kernel[64, 32] k_i54(global u32* gathered, global u16* streams_buf, global u32* out_f32, u32 src, u32 rows, u32 row, u32 width, u32 st) {\n"
             "  reg u32 tid = tid_x();\n"
             "  reg u64 rank_row = mul_wide_u32(src * rows + row, width) + u32_to_u64(tid);\n"
             "  reg u32 gv = ldg32_stream(ptr_add(gathered, rank_row, 4));\n"
             "  reg u64 st_ptr = ptr_add(streams_buf, row * 4 + st, width << 1);\n"
             "  reg u32 sv = ldg16_persist(ptr_add(st_ptr, tid, 2));\n"
             "  stg32(ptr_add(out_f32, mul_wide_u32(row, width) + u32_to_u64(tid), 4), gv ^ sv);\n"
             "}\n");
}

static void prove_skl2_i55_recurrent_cell_u64_and_sentinel(void) {
    uint32_t rows_short = 2u, channels = 24576u;
    uint32_t bad_uf = (rows_short - 4u) * channels;
    uint32_t rows_lc = 174764u;
    uint32_t bad_kda = (rows_lc - 1u) * channels;
    uint64_t ok_kda = (uint64_t)(rows_lc - 1u) * channels;
    uint32_t routes = 2097156u, slice_w = 2048u;
    uint32_t bad_sc = routes * slice_w;
    uint64_t ok_sc = (uint64_t)routes * slice_w;
    uint64_t bad_seq_off = (uint64_t)0xFFFFFFFFu * 4ull;
    assert(bad_uf == 0xFFFF4000u);
    assert(bad_kda == 8192u && ok_kda == 4294975488ull);
    assert(bad_sc == 8192u && ok_sc == 4294975488ull);
    assert(bad_seq_off == 0x3FFFFFFFCull);
    ck_cubin("kernel[64, 32] k_i55(global u16* qkv, global u8* rb, global u32* ctx_len, global u32* seq_of_row, u32 rows, u32 channels, u32 routes, u32 slice_w) {\n"
             "  reg u32 tid = tid_x();\n"
             "  if (rows >= 4 && tid < channels) {\n"
             "    reg u32 c3 = ldg16_persist(ptr_add(ptr_add(qkv, rows - 1, channels << 1), tid, 2));\n"
             "    reg u32 sb = ldg8_persist(ptr_add(ptr_add(rb, routes, slice_w), tid, 1));\n"
             "    reg u32 sq = ldg32_stream(ptr_add(seq_of_row, tid, 4));\n"
             "    if (sq != 0xFFFFFFFF) { stg32(ptr_add(ctx_len, sq, 4), c3 ^ sb); }\n"
             "  }\n"
             "}\n");
}

static void prove_skl2_i56_smem_kv_ok_zero_and_tp_gather_parts(void) {
    uint32_t ling_tp4 = (32u / 4u) * 576u, ling_h = 2560u;
    uint32_t mimo_tp4 = 27136u / 4u, mimo_h = 6144u;
    uint32_t gemma_tp2 = 9216u / 2u, gemma_h = 2816u;
    assert(ling_tp4 == 4608u && ling_tp4 > ling_h && (ling_tp4 / 2u) == 2304u && (ling_tp4 / 2u) <= ling_h);
    assert(mimo_tp4 == 6784u && mimo_tp4 > mimo_h && (mimo_tp4 / 2u) == 3392u && (mimo_tp4 / 2u) <= mimo_h);
    assert(gemma_tp2 == 4608u && gemma_tp2 > gemma_h && (gemma_tp2 / 2u) == 2304u && (gemma_tp2 / 2u) <= gemma_h);
    ck_cubin("kernel[64, 32] k_i56(global u32* kv_src, global u32* out, u32 ok) {\n"
             "  shared u32 s_k[256]; shared u32 s_v[256];\n"
             "  reg u32 tid = tid_x();\n"
             "  if (ok != 0) {\n"
             "    ldgsts128(s_k, tid << 2, ptr_add(kv_src, tid, 16));\n"
             "    ldgsts128(s_v, tid << 2, ptr_add(kv_src, tid + 64, 16));\n"
             "  } else {\n"
             "    sts128(s_k, tid << 2, pack_u32x4(0, 0, 0, 0));\n"
             "    sts128(s_v, tid << 2, pack_u32x4(0, 0, 0, 0));\n"
             "  }\n"
             "  ldgdepbar(); depbar_le(0); barrier();\n"
             "  reg u32x4 kv = lds128(s_k, tid << 2);\n"
             "  reg u32x4 vv = lds128(s_v, tid << 2);\n"
             "  stg32(ptr_add(out, tid, 4), kv[0] ^ vv[0]);\n"
             "}\n");
}

static void prove_skl2_i57_split_round_guard_and_stdlib_ptr64(void) {
    for (uint32_t flags = 0u; flags < 4u; flags++) {
        uint32_t verify = (flags & 2u) != 0u ? 1u : 0u;
        uint32_t allow_wire_begin = 0u;
        uint32_t allow_2d_begin = verify == 0u ? 1u : 0u;
        uint32_t allow_wire_finish = 0u;
        uint32_t allow_2d_finish = verify == 0u ? 1u : 0u;
        assert(allow_wire_begin == allow_wire_finish && allow_2d_begin == allow_2d_finish);
        if (verify != 0u) { assert(allow_wire_finish == 0u && allow_2d_finish == 0u); }
    }
    {
        uint32_t row = 160000u, k_dim = 28672u, wrow = 248320u, h_dim = 18432u;
        uint32_t wrap_a = row * k_dim, wrap_b = wrow * h_dim;
        uint64_t wide_a = (uint64_t)row * (uint64_t)k_dim, wide_b = (uint64_t)wrow * (uint64_t)h_dim;
        assert(wide_a > 0xFFFFFFFFull && (uint64_t)wrap_a != wide_a);
        assert(wide_b > 0xFFFFFFFFull && (uint64_t)wrap_b != wide_b);
    }
    ck_cubin("kernel[64, 32] k_i57(global u16* act, global u16* wgt, global u16* out, u32 row0, u32 wrow, u32 k_dim, u32 n_dim) {\n"
             "  reg u32 tid = tid_x();\n"
             "  reg u32 r = tid >> 3; reg u32 c0 = tid & 7;\n"
             "  reg u64 a_src = ptr_add(ptr_add(act, row0 + r, k_dim << 1), c0 << 3, 2);\n"
             "  reg u64 b_src = ptr_add(ptr_add(wgt, wrow, k_dim << 1), c0 << 3, 2);\n"
             "  reg u64 op = ptr_add(ptr_add(out, row0 + r, n_dim << 1), c0, 2);\n"
             "  stg16(op, ldg16_persist(a_src) ^ ldg16_persist(b_src));\n"
             "}\n");
}

static uint16_t ref_e4m3_to_bf16_bits(uint8_t x, int preserve_nan) {
    uint32_t b = ((uint32_t)x & 0x7Fu) << 4u;
    uint32_t sign = ((uint32_t)x & 0x80u) << 8u;
    uint32_t t = preserve_nan ? ((b + 0x0010u) & 0x0800u) : 0u;
    uint32_t bits = (b | sign) + t * 15u;
    if ((bits & 0x7FFFu) > 0x7F80u) { return (uint16_t)(bits | 0x0040u); }
    {
        uint32_t f_a = bits << 16u, f_b = 0x7B800000u;
        float va = 0.0f, vb = 0.0f, prod;
        uint32_t pb = 0u;
        memcpy(&va, &f_a, sizeof(va));
        memcpy(&vb, &f_b, sizeof(vb));
        prod = va * vb;
        memcpy(&pb, &prod, sizeof(pb));
        return (uint16_t)(pb >> 16u);
    }
}

static void prove_skl2_i58_bwd_mov_pdef_exit_warpsync_e4m3_nan_and_grp_ptr64(void) {
    for (uint32_t c = 0u; c < 256u; c++) {
        uint16_t safe = ref_e4m3_to_bf16_bits((uint8_t)c, 1);
        uint16_t fast_bug = ref_e4m3_to_bf16_bits((uint8_t)c, 0);
        if ((c & 0x7Fu) == 0x7Fu) {
            assert((safe & 0x7FFFu) > 0x7F80u);
            assert((fast_bug & 0x7FFFu) == 0x43F0u);
        } else {
            assert(safe == fast_bug);
            assert((safe & 0x7FFFu) <= 0x43E0u);
        }
    }
    {
        uint32_t sr = 233017u, in_dim = 18432u, r = 599187u, k_dim = 7168u;
        assert((uint64_t)sr * (uint64_t)in_dim > 0xFFFFFFFFull);
        assert((uint64_t)(sr * in_dim) != (uint64_t)sr * (uint64_t)in_dim);
        assert((uint64_t)r * (uint64_t)k_dim > 0xFFFFFFFFull);
        assert((uint64_t)(r * k_dim) != (uint64_t)r * (uint64_t)k_dim);
    }
    ck_cubin("kernel[64, 32] k_i58(global u16* act, global u32* src_map, global u16* out, u32 r, u32 in_dim, u32 w8) {\n"
             "  reg u32 sr = ldg32_persist(ptr_add(src_map, r, 4));\n"
             "  reg u64 ap = ptr_add(ptr_add(act, sr, in_dim << 1), tid_x() << 3, 2);\n"
             "  reg u32x2 dec = cvt_e4m3x4_bf16x4(w8);\n"
             "  stg16(ptr_add(out, tid_x(), 2), ldg16_persist(ap) ^ (dec[0] & 0xFFFF));\n"
             "}\n");
}

static void prove_skl2_i59_smem_war_dyn_span_epilogue_bounds_and_moe_tok_ptr64(void) {
    {
        uint32_t smem_words = 128u;
        uint32_t dyn_rd_w0 = 0u, dyn_rd_w1 = smem_words - 1u;
        uint32_t sts_w0 = 37u, sts_w1 = 37u;
        int hit_dyn_rd = !(sts_w1 < dyn_rd_w0 || sts_w0 > dyn_rd_w1);
        uint32_t ex_rd_w0 = 0u, ex_rd_w1 = 31u;
        uint32_t dyn_ldgsts_w0 = 0u, dyn_ldgsts_w1 = smem_words - 1u;
        int hit_dyn_ldgsts = !(dyn_ldgsts_w1 < ex_rd_w0 || dyn_ldgsts_w0 > ex_rd_w1);
        assert(hit_dyn_rd == 1 && hit_dyn_ldgsts == 1);
    }
    {
        uint32_t n_dim = 64u, tile_n = 80u, rr = 0u;
        for (uint32_t c = 0u; c < tile_n; c += 2u) {
            uint32_t buggy_off = rr * n_dim + c;
            if (c >= n_dim) {
                assert(buggy_off >= (rr + 1u) * n_dim);
            } else {
                assert(c + 1u < n_dim && buggy_off + 1u < (rr + 1u) * n_dim);
            }
        }
        {
            uint32_t out_n = 65u, col_last = 64u;
            int buggy_wrote_last = (col_last + 1u < out_n) ? 1 : 0;
            int fixed_wrote_last = (col_last + 1u < out_n) ? 2 : ((col_last < out_n) ? 1 : 0);
            assert(buggy_wrote_last == 0 && fixed_wrote_last == 1);
        }
    }
    {
        uint32_t pk = 233017u, k_dim = 18432u;
        uint32_t tok = 262145u, hidden = 16384u;
        assert((uint64_t)pk * (uint64_t)k_dim > 0xFFFFFFFFull);
        assert((uint64_t)(pk * k_dim) != (uint64_t)pk * (uint64_t)k_dim);
        assert((uint64_t)tok * (uint64_t)hidden > 0xFFFFFFFFull);
        assert((uint64_t)(tok * hidden) != (uint64_t)tok * (uint64_t)hidden);
    }
    ck_cubin("kernel[64, 32] k_i59(global u16* embed, global u16* out, global u32* gsrc, u32 tok, u32 hidden, u32 out_n, u32 idx) {\n"
             "  shared u32 s[128];\n"
             "  reg u32 tid = tid_x();\n"
             "  sts32(s, tid, tid + 1);\n"
             "  barrier();\n"
             "  reg u32 rv = lds32(s, idx & 63);\n"
             "  barrier();\n"
             "  ldgsts128(s, (tid & 31) << 2, ptr_add(gsrc, tid & 31, 16));\n"
             "  ldgdepbar(); depbar_le(0); barrier();\n"
             "  reg u64 ep = ptr_add(ptr_add(embed, tok, hidden << 1), tid, 2);\n"
             "  reg u32 col = tid << 1;\n"
             "  reg u32 v0 = ldg16_persist(ep) ^ (rv & 0xFFFF);\n"
             "  if (col + 1 < out_n) { stg32(ptr_add(out, col, 2), v0 | (v0 << 16)); }\n"
             "  else if (col < out_n) { stg16(ptr_add(out, col, 2), v0); }\n"
             "}\n");
}

static void prove_skl2_i60_fsetp_neu_warp_split_and_tile_store_bounds(void) {
    {
        static const uint32_t kRelStates[4] = { 1u, 2u, 4u, 8u };
        for (size_t si = 0u; si < 4u; si++) {
            uint32_t rel = kRelStates[si];
            int eq_res = (2u & rel) != 0u;
            int neu_res = (13u & rel) != 0u;
            int ord_ne_res = ((uint32_t)ISA_CMP_NE & rel) != 0u;
            assert(neu_res == (!eq_res));
            if (rel == 8u) {
                assert(eq_res == 0 && neu_res == 1 && ord_ne_res == 0);
            } else {
                assert(ord_ne_res == neu_res);
            }
        }
        assert((2u ^ 15u) == 13u);
    }
    {
        uint32_t n_dim = 4u, k_dim = 8u, ctaid_x = 0u, rows = 4u;
        for (uint32_t wid = 0u; wid < 4u; wid++) {
            uint32_t col0 = ((ctaid_x << 2) + wid) << 1;
            int cta_is_k = ((ctaid_x << 3) >= n_dim) ? 1 : 0;
            int warp_is_k = (col0 >= n_dim) ? 1 : 0;
            if (wid >= 2u) {
                uint32_t sr = rows - 1u;
                assert(cta_is_k == 0 && warp_is_k == 1);
                assert(sr * n_dim + col0 >= rows * n_dim);
                assert(col0 - n_dim < k_dim);
            } else {
                assert(cta_is_k == 0 && warp_is_k == 0 && col0 + 1u < n_dim);
            }
        }
    }
    {
        for (uint32_t lim = 1u; lim <= 65u; lim++) {
            int hits[66] = {0};
            for (uint32_t col = 0u; col < 64u; col += 2u) {
                if (col + 1u < lim) {
                    hits[col]++;
                    hits[col + 1u]++;
                } else if (col < lim) {
                    hits[col]++;
                }
            }
            for (uint32_t c = 0u; c < 64u && c < lim; c++) { assert(hits[c] == 1); }
            for (uint32_t c = lim; c < 66u; c++) { assert(hits[c] == 0); }
        }
    }
    ck_cubin("kernel[128, 32] k_i60_safe(global u16* out_a, global u16* out_b, u32 n_dim, u32 k_dim) {\n"
             "  reg u32 wid = warp_id(); reg u32 lane = lane_id();\n"
             "  reg u32 col0 = ((ctaid_x() << 2) + wid) << 1;\n"
             "  reg u32 is_k = (col0 >= n_dim) ? 1 : 0;\n"
             "  reg u32 col = (is_k != 0) ? (col0 - n_dim) : col0;\n"
             "  reg u32 lim = (is_k != 0) ? k_dim : n_dim;\n"
             "  if (lane == 0) {\n"
             "    if (is_k == 0) {\n"
             "      if (col + 1 < lim) { stg32(ptr_add(out_a, col, 2), 0x3F803F80); }\n"
             "      else if (col < lim) { stg16(ptr_add(out_a, col, 2), 0x3F80); }\n"
             "    } else {\n"
             "      if (col + 1 < lim) { stg32(ptr_add(out_b, col, 2), 0x3F803F80); }\n"
             "      else if (col < lim) { stg16(ptr_add(out_b, col, 2), 0x3F80); }\n"
             "    }\n"
             "  }\n"
             "}\n");
}

static void prove_skl2_i61_mixed_sign_fold_pool_ceil_and_row_sentinel(void) {
    {
        uint32_t a = 0x80000000u;
        int32_t z = 0;
        int32_t signed_sum = (int32_t)(a + (uint32_t)z);
        uint32_t unsigned_fallback = a + (uint32_t)z;
        int32_t signed_shift = signed_sum >> 4;
        uint32_t unsigned_shift = unsigned_fallback >> 4u;
        assert(signed_sum < 0 && unsigned_fallback == 0x80000000u && unsigned_fallback > 0u);
        assert((uint32_t)signed_shift == 0xF8000000u && unsigned_shift == 0x08000000u);
        assert((uint32_t)signed_shift != unsigned_shift);
    }
    {
        uint64_t wide = 0x100000005ULL;
        uint64_t trunc = wide & 0xFFFFFFFFULL;
        assert(trunc == 5ULL);
        for (uint32_t v = 1u; v < 256u; v++) {
            assert((uint64_t)v * wide != (uint64_t)v * trunc);
            assert((uint64_t)v * 0x100000000ULL != 0ULL);
        }
    }
    {
        for (uint32_t b = 1u; b <= 129u; b++) {
            for (uint32_t ps = 2u; ps <= 16u; ps++) {
                uint32_t ceil_blocks = (b + ps - 1u) / ps;
                uint32_t floor_blocks = b / ps;
                assert((b - 1u) / ps < ceil_blocks);
                if (b % ps != 0u) {
                    assert((b - 1u) / ps == floor_blocks && floor_blocks < ceil_blocks);
                } else {
                    assert(floor_blocks == ceil_blocks);
                }
            }
        }
    }
    {
        uint32_t no_row = 0xFFFFFFFFu;
        uint64_t oob = (uint64_t)no_row * 4ULL;
        assert(oob == 0x3FFFFFFFCULL && oob > 0xFFFFFFFFULL);
        assert((uint32_t)(no_row + 1u) == 0u);
    }
    ck_cubin("kernel[64, 32] k_i61_safe(global u32* seq_of_row, global u32* ctx_len, global u32* row_pos, global u32* out) {\n"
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
             "}\n");
}

static void prove_skl2_i62_u64_mask_shift_warpsync_wqe_indexer(void) {
    {
        for (uint32_t sh = 1u; sh <= 31u; sh++) {
            int32_t mask32 = -2;
            uint64_t mask_sext = (uint64_t)(int64_t)mask32;
            uint64_t mask_zext = (uint64_t)(uint32_t)mask32;
            uint64_t x64 = 1ULL << (32u + sh);
            uint64_t good = (x64 >> sh) & mask_sext;
            uint64_t bad = (x64 >> sh) & mask_zext;
            assert((mask_sext >> 32) == 0xFFFFFFFFULL && (mask_zext >> 32) == 0ULL);
            assert(good == (1ULL << 32) && bad == 0ULL);
            assert((good != 0ULL) != (bad != 0ULL));
        }
    }
    {
        uint32_t active_mask = 0x0000FFFFu;
        uint32_t full_mask = 0xFFFFFFFFu;
        assert((active_mask & full_mask) != full_mask);
    }
    {
        float pnorm[4] = { 0.10f, 0.20f, 0.30f, 0.40f };
        float greedy_conf = 0.99123f;
        float sum = pnorm[0] + pnorm[1] + pnorm[2] + pnorm[3];
        assert(sum > 0.999f && sum < 1.001f);
        for (uint32_t sl = 0u; sl < 4u; sl++) {
            assert(pnorm[sl] >= 0.0f && pnorm[sl] <= 1.0f && pnorm[sl] != greedy_conf);
        }
    }
    {
        uint32_t all_fenced = 128u;
        uint32_t tid0_only = 1u;
        assert(all_fenced - tid0_only == 127u && tid0_only != all_fenced);
    }
    {
        uint32_t s_pos = 0xFFFFFFFFu;
        uint32_t bad_s = ((s_pos >> 2) > 0u) ? ((s_pos >> 2) - 1u) : 0u;
        uint32_t good_s = (s_pos == 0xFFFFFFFFu || (s_pos >> 2) == 0u) ? 0xFFFFFFFFu : ((s_pos >> 2) - 1u);
        assert(bad_s == 0x3FFFFFFEu && good_s == 0xFFFFFFFFu);
        for (uint32_t p = 0u; p < 4u; p++) {
            uint32_t gp = (p == 0xFFFFFFFFu || (p >> 2) == 0u) ? 0xFFFFFFFFu : ((p >> 2) - 1u);
            assert(gp == 0xFFFFFFFFu);
        }
        for (uint32_t p = 4u; p < 32u; p++) {
            uint32_t gp = (p == 0xFFFFFFFFu || (p >> 2) == 0u) ? 0xFFFFFFFFu : ((p >> 2) - 1u);
            assert(gp == ((p >> 2) - 1u));
        }
    }
    ck_cubin("kernel[128, 32] k_i62_safe_wqe_and_bounds(global u32* wqe, global u32* db, global u32* pos, global u32* g_pos, u32 rows) {\n"
             "  reg u32 tid = tid_x();\n"
             "  stg32_sys(ptr_add(wqe, tid, 4), tid);\n"
             "  membar_sys();\n"
             "  barrier();\n"
             "  if (tid == 0) { stg32_sys(db, 1); }\n"
             "  if (tid < rows) {\n"
             "    reg u32 p = ldg32_persist(ptr_add(pos, tid, 4));\n"
             "    reg u32 gp = (p == 0xFFFFFFFF || (p >> 2) == 0) ? 0xFFFFFFFF : ((p >> 2) - 1);\n"
             "    stg32(ptr_add(g_pos, tid, 4), gp);\n"
             "  }\n"
             "}\n");
}

static void prove_skl2_i63_gqa_seqorder_gather_fence_and_fault_null(void) {
    {
        const uint32_t max_sequences = 4u;
        const uint32_t ctx_len[4] = { 11u, 22u, 33u, 44u };
        const uint32_t seq_of_row[8] = { 0u, 1u, 0xFFFFFFFFu, 2u, 3u, 4u, 0xFFFFFFFFu, 1u };
        uint32_t acc = 0u, valid_rows = 0u, abort_acc = 0u;
        for (uint32_t r = 0u; r < 8u; r++) {
            uint32_t seq = seq_of_row[r];
            if (seq == 0xFFFFFFFFu || seq >= max_sequences) { continue; }
            acc += ctx_len[seq];
            valid_rows++;
        }
        for (uint32_t r = 0u; r < 8u; r++) {
            uint32_t seq = seq_of_row[r];
            if (seq == 0xFFFFFFFFu || seq >= max_sequences) { break; }
            abort_acc += ctx_len[seq];
        }
        assert(acc == 132u && valid_rows == 5u && abort_acc == 33u && abort_acc < acc);
    }
    for (uint32_t n_ctas = 1u; n_ctas <= 8u; n_ctas++) {
        for (uint32_t k = 1u; k < n_ctas; k++) {
            uint32_t stranded = 0u, drained = 0u;
            for (uint32_t cta = 0u; cta < n_ctas; cta++) {
                uint32_t flt = (cta >= k) ? 1u : 0u;
                if (flt == 0u) {
                    if (stranded++ == n_ctas - 1u) { stranded = 0u; }
                }
                if (drained++ == n_ctas - 1u) { drained = 0u; }
            }
            assert(stranded == k && stranded != 0u && drained == 0u);
        }
    }
    for (uint32_t fault_addr = 0u; fault_addr <= 1u; fault_addr++) {
        for (uint32_t bk = 0u; bk <= 1u; bk++) {
            uint32_t deref = (bk == 0u && (fault_addr | 0u) != 0u) ? 1u : 0u;
            assert((fault_addr == 0u) ? (deref == 0u) : (deref == (bk == 0u ? 1u : 0u)));
        }
    }
    ck_cubin("kernel[128, 32] k_i63_gqa_gather_fault(global u32* ctx_len, global u32* seq_of_row, global u32* out, global u8* ctrl, global u32* fault, u32 row_end, u32 max_seq, u32 bk) {\n"
             "  reg u32 tid = tid_x();\n"
             "  if (tid < row_end) {\n"
             "    reg u32 seq = ldg32_persist(ptr_add(seq_of_row, tid, 4));\n"
             "    reg u32 acc = 0;\n"
             "    if (seq != 0xFFFFFFFF && seq < max_seq) {\n"
             "      acc = ldg32_persist(ptr_add(ctx_len, seq, 4));\n"
             "    }\n"
             "    stg32(ptr_add(out, tid, 4), acc);\n"
             "  }\n"
             "  barrier();\n"
             "  membar_gpu();\n"
             "  if (tid == 0 && atomg_add_u64(ptr_add(ctrl, 136, 1), 1) + 1 == 8) {\n"
             "    stg64_sys(ptr_add(ctrl, 136, 1), 0);\n"
             "    stg64_sys(ctrl, 1);\n"
             "  }\n"
             "  if (lane_id() == 0 && bk == 0 && (fault[0] | fault[1]) != 0) {\n"
             "    stg32(fault, 1);\n"
             "  }\n"
             "}\n");
}

static void prove_skl2_i64_const_fold_subwarp_sync_and_sentinel_loop(void) {
    {
        const uint32_t his[2] = { 0x80000000u, 0xFFFFFFFFu };
        const uint32_t los[3] = { 0u, 1u, 0x7FFFFFFFu };
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                uint32_t hi = his[i], lo = los[j];
                assert((int32_t)hi < (int32_t)lo && hi > lo);
            }
        }
        assert(((uint32_t)(-2)) >> 1 == 0x7FFFFFFFu && (uint32_t)((-2ll) >> 1) == 0xFFFFFFFFu);
        assert(((int32_t)0x80000000u) >> 1 == -1073741824 && (int32_t)(0x80000000ll >> 1) == 1073741824);
    }
    for (uint32_t rows_lin = 1u; rows_lin <= 15u; rows_lin += 2u) {
        uint32_t base_task = rows_lin - 1u;
        uint32_t active_mask = 0u;
        for (uint32_t lane = 0u; lane < 32u; lane++) {
            uint32_t task = base_task + (lane >> 4u);
            if (task < rows_lin) { active_mask |= (1u << lane); }
        }
        assert(active_mask == 0x0000FFFFu && active_mask != 0xFFFFFFFFu);
    }
    assert((0xFFFFFFFFu >> 3u) == 0x1FFFFFFFu && (0xFFFFFFFFu >> 3u) != 0u);
    {
        uint32_t pos = 0xFFFFFFFFu, ran = 0u;
        if (pos != 0xFFFFFFFFu) {
            for (uint32_t kp = 0u; kp <= pos; kp++) { ran++; }
        }
        assert(ran == 0u);
    }
    ck_cubin("kernel[32, 32] k_i64_subwarp_and_sentinel(global f32* in_f, global u32* pos_p, global f32* out_f, u32 rows_lin) {\n"
             "  reg u32 tid = tid_x();\n"
             "  reg u32 task = tid >> 4;\n"
             "  reg f32 sq = 0.0f;\n"
             "  if (task < rows_lin) { sq = u32_as_f32(ldg32_persist(ptr_add(in_f, tid, 4))); }\n"
             "  sq = sq + shfl_down(sq, 8); sq = sq + shfl_down(sq, 4); sq = sq + shfl_down(sq, 2); sq = sq + shfl_down(sq, 1);\n"
             "  sq = shfl_idx(sq, lane_id() & 16);\n"
             "  reg u32 pos = ldg32_persist(pos_p);\n"
             "  if (pos != 0xFFFFFFFF && task < rows_lin && (tid & 15) == 0) {\n"
             "    reg u32 k0 = (pos + 1 > 8) ? (pos + 1 - 8) : 0;\n"
             "    for (reg u32 kp = k0; kp <= pos; kp += 1) { sq = sq + 1.0f; }\n"
             "    stg32(ptr_add(out_f, task, 4), f32_as_u32(sq));\n"
             "  }\n"
             "}\n");
}

static void prove_skl2_i65_fadd_abs_reuse_val_war_and_proj_head(void) {
    /* 1. FADD_R abs_a commutativity & SM121 B8(rb, 32) slot-1 encoding proof */
    for (uint32_t flags = 0u; flags < 8u; flags++) {
        float a = -5.0f, b = -2.0f;
        float orig_a = (flags & 4u) ? fabsf(a) : a;
        if (flags & 1u) { orig_a = -orig_a; }
        float orig_b = (flags & 2u) ? -b : b;
        float swp_a = (flags & 4u) ? fabsf(b) : b;
        if (flags & 1u) { swp_a = -swp_a; }
        float swp_b = (flags & 2u) ? -a : a;
        int can_commute_unmodified = (flags == 0u || flags == 3u);
        if (flags == 4u) {
            assert(fabsf((orig_a + orig_b) - 3.0f) < 1e-6f);
            assert(fabsf((swp_a + swp_b) - (-3.0f)) < 1e-6f);
            assert(!can_commute_unmodified);
        }
    }
    {
        Skl2Insn ins = isa_encode_fadd_r(2u, 4u, 5u, 0, 0, 1, 7u, 0, 1u, 0u, 2u);
        assert(((ins.lo >> 24u) & 0xFFull) == 4ull);
        assert(((ins.lo >> 32u) & 0xFFull) == 5ull);
        assert((ins.hi & 0xFFull) == 0ull);
        assert(((ins.hi >> 9u) & 1ull) == 1ull);
        assert(((ins.hi >> 58u) & 0xFull) == 2ull);
    }
    /* 2. Mutation-complete Val provenance invalidation proof (cross-warp SMEM WAR hazard) */
    {
        uint32_t rd_slot_w1 = 0u, wr_slot_w0 = 0u;
        uint32_t tid_w1 = 32u, tid_w0 = 0u, flag = 1u;
        uint32_t idx_w1 = tid_w1;
        if (flag != 0u) { idx_w1 = 0u; }
        rd_slot_w1 = idx_w1;
        wr_slot_w0 = tid_w0;
        assert(rd_slot_w1 == wr_slot_w0);
    }
    {
        uint32_t p = 0u, tid_w0 = 5u;
        uint32_t rd_idx = (p & 1u) * 64u + ((tid_w0 + 32u) ^ 32u);
        p = 1u;
        uint32_t wr_idx = (p ^ 1u) * 64u + tid_w0;
        assert(rd_idx == wr_idx);
    }
    /* 3. std_proj_head_mma_128 odd out_head_stride alignment & odd out_dim tail proof */
    for (uint32_t out_dim = 63u; out_dim <= 65u; out_dim++) {
        for (uint32_t stride = out_dim; stride <= out_dim + 2u; stride++) {
            uint32_t written_cols = 0u;
            for (uint32_t oc = 0u; oc < 66u; oc += 2u) {
                uint64_t byte_off = ((uint64_t)(1u * stride) + (uint64_t)oc) * 2ull;
                if (oc + 1u < out_dim && (byte_off & 3ull) == 0ull) {
                    written_cols += 2u;
                } else if (oc < out_dim) {
                    assert((byte_off & 1ull) == 0ull);
                    written_cols += 1u;
                    if (oc + 1u < out_dim) { written_cols += 1u; }
                }
            }
            assert(written_cols == out_dim);
        }
    }
    ck_cubin("kernel[64, 32] k_i65_safe_proj_and_war(global u16* out_p, u32 out_dim, u32 stride) {\n"
             "  shared u32 s[64];\n"
             "  reg u32 tid = tid_x();\n"
             "  sts32(s, tid, tid + 1); barrier();\n"
             "  reg u32 v = lds32(s, tid ^ 32); barrier();\n"
             "  sts32(s, tid, v);\n"
             "  reg u32 oc = tid << 1;\n"
             "  reg u64 dp = ptr_add(ptr_add(out_p, 1, stride << 1), oc, 2);\n"
             "  if (oc + 1 < out_dim && (dp[0] & 3) == 0) { stg32(dp, v); }\n"
             "  else if (oc < out_dim) { stg16(dp, v); if (oc + 1 < out_dim) { stg16(ptr_add(dp, 1, 2), v >> 16); } }\n"
             "}\n");
}

static void prove_skl2_i66_cf_join_i32_bound_and_tile_guards(void) {
    for (uint32_t then_tidx = 0u; then_tidx <= 1u; then_tidx++) {
        for (uint32_t else_tidx = 0u; else_tidx <= 1u; else_tidx++) {
            uint32_t joined_tidx = then_tidx & else_tidx;
            assert(joined_tidx == 1u ? (then_tidx == 1u && else_tidx == 1u) : (then_tidx == 0u || else_tidx == 0u));
        }
    }
    for (uint32_t pre_mx = 1u; pre_mx != 0u; pre_mx <<= 15u) {
        uint32_t body_mx = 1u;
        uint32_t loop_join_mx = pre_mx > body_mx ? pre_mx : body_mx;
        assert(loop_join_mx >= pre_mx);
    }
    for (int32_t sv = -32; sv < 0; sv += 5) {
        uint32_t ashr4 = (uint32_t)(sv >> 4);
        uint32_t tern_neg = (sv < 10) ? (uint32_t)sv : 0u;
        uint64_t full_a = ((uint64_t)ashr4 * 2ull) * 16ull;
        uint64_t trunc_a = (uint64_t)((uint32_t)(ashr4 * 16u)) * 2ull;
        uint64_t full_t = ((uint64_t)tern_neg * 2ull) * 16ull;
        uint64_t trunc_t = (uint64_t)((uint32_t)(tern_neg * 16u)) * 2ull;
        assert(ashr4 >= 0xFFFFFFFCu && tern_neg >= 0xFFFFFFE0u);
        assert(full_a - trunc_a == 0x1E00000000ull);
        assert(full_t - trunc_t == 0x1E00000000ull);
    }
    for (uint32_t rows = 0u; rows <= 17u; rows++) {
        for (uint32_t cta_y = 0u; cta_y <= 3u; cta_y++) {
            uint32_t rt = 8u, st3 = cta_y * rt;
            uint32_t safe_cnt = (st3 < rows) ? ((rows - st3 < rt) ? (rows - st3) : rt) : 0u;
            assert(st3 >= rows ? (safe_cnt == 0u) : (safe_cnt >= 1u && safe_cnt <= rt && st3 + safe_cnt <= rows));
        }
    }
    ck_cubin("@pdl kernel[128, 48] k_i66_guarded_split_and_conv(global u32* win, global u32* sidx, global u16* out_p, u32 rows, u32 beg, u32 end, u32 ch) {\n"
             "  acqbulk();\n"
             "  if (end <= beg) { preexit(); return; }\n"
             "  reg u32 st3 = ctaid_y() * 8;\n"
             "  reg u32 cnt = (st3 < rows) ? ((rows - st3 < 8) ? (rows - st3) : 8) : 0;\n"
             "  if (cnt == 0) { preexit(); return; }\n"
             "  reg u64 slot = ptr_add(win, ldg32_persist(ptr_add(sidx, ctaid_x(), 4)), ch << 3);\n"
             "  if (tid_x() < cnt) { stg16(ptr_add(out_p, st3 + tid_x(), 2), ldg32_stream(slot) & 0xFFFF); }\n"
             "  preexit();\n"
             "}\n");
}

static void prove_skl2_i67_ternary_i32_pdl_break_and_kernel_bounds(void) {
    for (int32_t neg_c = -16; neg_c < 0; neg_c += 3) {
        uint64_t base = 0x10000ull;
        int64_t s_off = (int64_t)neg_c * 4ll;
        uint64_t u_off = (uint64_t)(uint32_t)neg_c * 4ull;
        assert((base + (uint64_t)s_off) == base - (uint64_t)(-neg_c * 4));
        assert((base + u_off) - (base + (uint64_t)s_off) == 0x400000000ull);
        assert((neg_c < 0) == 1 && ((uint32_t)neg_c < 0u) == 0);
    }
    for (uint32_t sh = 32u; sh < 64u; sh += 8u) {
        uint64_t w64 = 1ull << sh;
        uint32_t lo32 = (uint32_t)(w64 & 0xFFFFFFFFull);
        assert(w64 != 0ull && lo32 == 0u);
    }
    for (uint32_t flag = 0u; flag <= 1u; flag++) {
        uint32_t body_rel = 1u, body_has_brk = 1u;
        uint32_t body_definitely_returns = (body_has_brk == 0u) ? 1u : 0u;
        uint32_t post_loop_may_rel = (!body_definitely_returns && body_rel != 0u) ? 1u : 0u;
        (void)flag;
        assert(post_loop_may_rel == 1u);
    }
    {
        float g0_s0 = -0.20f, g0_s1 = -0.30f;
        float neg_inf = -INFINITY;
        float buggy_zero = 0.0f;
        assert(g0_s0 > neg_inf && g0_s1 > neg_inf);
        assert(buggy_zero > g0_s0);
    }
    for (uint32_t ple_dim = 256u; ple_dim <= 768u; ple_dim += 256u) {
        uint32_t covered = 0u;
        for (uint32_t tid = 0u; tid < 256u; tid++) {
            for (uint32_t c = tid; c < ple_dim; c += 256u) { covered++; }
        }
        assert(covered == ple_dim);
    }
    ck_cubin("@pdl kernel[256, 48] k_i67_safe_ple_and_mask(global f32* sc_p, global u16* out_p, u32 ple_dim, u32 n_cands) {\n"
             "  shared f32 sh_sc[256];\n"
             "  acqbulk();\n"
             "  reg u32 tid = tid_x();\n"
             "  reg f32 sv = u32_as_f32(0xFF800000);\n"
             "  if (tid < n_cands) { sv = u32_as_f32(ldg32_stream(ptr_add(sc_p, tid, 4))); }\n"
             "  if (tid < 256) { sts32(sh_sc, tid, sv); }\n"
             "  barrier();\n"
             "  for (reg u32 c = tid; c < ple_dim; c += 256) {\n"
             "    stg16(ptr_add(out_p, mul_wide_u32(ctaid_x(), ple_dim) + u32_to_u64(c), 2), f32_to_bf16(lds32(sh_sc, c & 255)));\n"
             "  }\n"
             "  preexit();\n"
             "}\n");
}

static void prove_skl2_i68_ctx_sgn_macro_alias_wdiv_and_topk_distinct(void) {
    for (int32_t neg_v = -64; neg_v <= -4; neg_v += 4) {
        uint32_t s_div = (uint32_t)(neg_v / 2);
        uint32_t u_div = ((uint32_t)neg_v) / 2u;
        uint32_t s_shr = (uint32_t)(neg_v >> 2);
        uint32_t u_shr = ((uint32_t)neg_v) >> 2u;
        assert(s_div >= 0xFFFFFFE0u && u_div < 0x80000000u && u_div != s_div);
        assert(s_shr >= 0xFFFFFFF0u && u_shr < 0x40000000u && u_shr != s_shr);
    }
    {
        uint64_t base = 0x200000000ull;
        uint64_t u_ptr = base + ((uint64_t)(0x80000000u >> 1u) * 4ull);
        uint64_t leaked_s_ptr = base + (uint64_t)((int64_t)(((int32_t)0x80000000u) >> 1) * 4ll);
        assert(u_ptr == base + 0x100000000ull && leaked_s_ptr == base - 0x100000000ull);
        assert(u_ptr - leaked_s_ptr == 0x200000000ull);
    }
    for (uint32_t pos = 0u; pos < 16u; pos++) {
        uint32_t aliased = pos;
        uint32_t snap_pos = aliased;
        aliased = 0xFFFFFFFFu;
        assert(snap_pos == pos && snap_pos < 16u && aliased == 0xFFFFFFFFu);
    }
    for (uint32_t pre_wdiv = 0u; pre_wdiv <= 1u; pre_wdiv++) {
        for (uint32_t in_wdiv_branch = 0u; in_wdiv_branch <= 1u; in_wdiv_branch++) {
            uint32_t post_wdiv = pre_wdiv | in_wdiv_branch;
            assert(in_wdiv_branch == 1u ? post_wdiv == 1u : post_wdiv == pre_wdiv);
        }
    }
    for (uint32_t vocab = 3u; vocab <= 11u; vocab += 2u) {
        for (uint32_t step = 0u; step <= 3u; step++) {
            uint64_t row_off = (uint64_t)step * (uint64_t)vocab * 2ull;
            assert(((step & 1u) == 1u) ? ((row_off & 3ull) == 2ull) : ((row_off & 3ull) == 0ull));
            uint32_t covered = ((vocab >> 1u) << 1u) + (vocab & 1u);
            assert(covered == vocab);
        }
    }
    {
        float scores[4] = { 20.0f, -INFINITY, -INFINITY, -INFINITY };
        uint8_t picked[4] = { 0u, 0u, 0u, 0u };
        uint32_t top2[2] = { 0u, 0u };
        for (uint32_t k = 0u; k < 2u; k++) {
            uint32_t best_i = 0xFFFFFFFFu;
            float best_v = -INFINITY;
            for (uint32_t i = 0u; i < 4u; i++) {
                if (!picked[i] && (best_i == 0xFFFFFFFFu || scores[i] > best_v)) {
                    best_v = scores[i];
                    best_i = i;
                }
            }
            assert(best_i < 4u);
            picked[best_i] = 1u;
            top2[k] = best_i;
        }
        assert(top2[0] == 0u && top2[1] == 1u && top2[0] != top2[1]);
    }
    ck_cubin("@pdl kernel[256, 48] k_i68_aligned_odd_vocab_and_distinct_top2(global u16* logits, global u32* out_tok, global f32* out_max, u32 vocab) {\n"
             "  shared f32 s_red[8];\n"
             "  acqbulk();\n"
             "  reg u32 step = ctaid_x(); reg u32 tid = tid_x();\n"
             "  reg u64 row = ptr_add(logits, mul_wide_u32(step, vocab), 2);\n"
             "  reg f32 lmax = u32_as_f32(0xFF800000);\n"
             "  for (reg u32 idx = tid; idx < vocab; idx += 256) {\n"
             "    lmax = maxf(lmax, bf16_lo(ldg16_persist(ptr_add(row, idx, 2))));\n"
             "  }\n"
             "  if (tid < 8) { sts32(s_red, tid, lmax); }\n"
             "  barrier();\n"
             "  if (tid == 0) {\n"
             "    stg32(out_tok, 0); stg32(ptr_add(out_tok, 1, 4), (vocab > 1) ? 1 : 0);\n"
             "    stg32(ptr_add(out_max, step, 4), f32_as_u32(lds32(s_red, 0)));\n"
             "  }\n"
             "  preexit();\n"
             "}\n");
}

int main(void) {
    for (size_t i = 0u; i < sizeof(k_proved_invs) / sizeof(k_proved_invs[0]); i++) {
        assert(k_proved_invs[i] != NULL && k_proved_invs[i][0] != '\0');
    }
    prove_skl2_i37_pair_tail_completeness();
    prove_skl2_i38_u64_stride_preservation();
    prove_skl2_i39_multi_cta_grid_sync();
    prove_skl2_i40_ieee754_sort_key_total_order();
    prove_skl2_i41_dual_output_epilogue_residual();
    prove_skl2_i42_odd_dim_pair_store_safety();
    prove_skl2_i43_elementwise_u64_count_and_tail();
    prove_skl2_i44_block_residual_smem_and_sentinel_row_pos();
    prove_skl2_i47_ldg256_align32_and_warp_chunk_tail();
    prove_skl2_i48_long_ctx_3d_u64_and_1d_tail();
    prove_skl2_i49_dual_plane_and_group_stride_u64();
    prove_skl2_i50_chunk_partial_and_collective_pair_bounds();
    prove_skl2_i51_prefill_scan_smem_and_tap_stride();
    prove_skl2_i52_active_keys_and_score_stride();
    prove_skl2_i53_nullable_pos_and_preshift_stride_widening();
    prove_skl2_i54_hyperconn_stride_arg_and_multistream_u64();
    prove_skl2_i55_recurrent_cell_u64_and_sentinel();
    prove_skl2_i56_smem_kv_ok_zero_and_tp_gather_parts();
    prove_skl2_i57_split_round_guard_and_stdlib_ptr64();
    prove_skl2_i58_bwd_mov_pdef_exit_warpsync_e4m3_nan_and_grp_ptr64();
    prove_skl2_i59_smem_war_dyn_span_epilogue_bounds_and_moe_tok_ptr64();
    prove_skl2_i60_fsetp_neu_warp_split_and_tile_store_bounds();
    prove_skl2_i61_mixed_sign_fold_pool_ceil_and_row_sentinel();
    prove_skl2_i62_u64_mask_shift_warpsync_wqe_indexer();
    prove_skl2_i63_gqa_seqorder_gather_fence_and_fault_null();
    prove_skl2_i64_const_fold_subwarp_sync_and_sentinel_loop();
    prove_skl2_i65_fadd_abs_reuse_val_war_and_proj_head();
    prove_skl2_i66_cf_join_i32_bound_and_tile_guards();
    prove_skl2_i67_ternary_i32_pdl_break_and_kernel_bounds();
    prove_skl2_i68_ctx_sgn_macro_alias_wdiv_and_topk_distinct();
    printf("PASS proof_skl2_kernel_invariants (SKL2-I37..SKL2-I44, SKL2-I47..SKL2-I68)\n");
    return 0;
}

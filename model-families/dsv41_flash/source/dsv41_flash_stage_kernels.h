#pragma once
#define SPARKPIPE_DSV41_FLASH_STAGE_KERNELS_H 1

#include <math.h>
#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "inference/kernels/hc.h"
#include "inference/kernels/index_score.h"
#include "inference/kernels/kv.h"
#include "inference/kernels/kv_shard.h"
#include "inference/kernels/moe_local.h"
#include "inference/kernels/norm.h"
#include "inference/kernels/route.h"
#include "inference/kernels/stream_gemm.h"
#include "inference/kernels/topk_exact.h"
#include "inference/kernels/topk_warp.h"
#include "dsv41_flash_kernels.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

#define D41K_THREADS 256u
#define D41K_HC 4u
#define D41K_ROPE_PAIRS 32u
#define D41K_LATENT 512u
#define D41K_RECORD (D41K_LATENT + 2u)
#define D41K_WINDOW_KEYS 128u
#define D41K_WINDOW_PARTS 8u
#define D41K_GRID_ITEMS 32768u
#define D41K_BACKUP_EXPERT_ROUTES 93u
#define D41K_BACKUP_ROUNDS 64u
#define D41K_BACKUP_PAIR_SLACK (2u * D41K_BACKUP_EXPERT_ROUTES)
#define D41K_ENGRAM_DIM 256u
#define D41K_ENGRAM_RECORD_BYTES (D41K_ENGRAM_DIM + 16u)
#define D41K_MAX_RANKS 16u
#define D41K_MAX_EXPERTS 384u
#define D41K_MAX_COPIES 2u
#define D41_MX_TILE_K 128u
#define D41_MX_BLOCK 32u
#define D41_MX_QUANTIZE_GRID 4096u
#define D41_MX_MAX_GROUPS 8u
#define D41_CELL_MX_MAPPED 0x80000000u

D41_STATIC_ASSERT(D41K_HC * sizeof(float) == sizeof(D41U32x4),
	"a row's four stream weights travel as one 16-byte vector after its streams");

static inline float D41Powf(float a, float b)
{
	if (b == 0.0f) return 1.0f;
	if (!(a > 0.0f)) return a == 0.0f && b > 0.0f ? 0.0f : NAN;
	double lg = log2(a);
	float hi = (float)lg, lo = (float)(lg - hi), ph = b * hi;
	if (!isfinite(ph)) return ph > 0.0f ? INFINITY : (ph < 0.0f ? 0.0f : NAN);
	if (ph >= 128.0f || ph <= -150.0f) return ph > 0.0f ? INFINITY : 0.0f;
	float pl = fmaf(b, lo, fmaf(b, hi, -ph)), ri = nearbyintf(ph), f = ph - ri + pl;
	float p = fmaf(f, fmaf(f, fmaf(f, fmaf(f, fmaf(f, 0x1.3f971cp-13f,
		0.0013391353422775864601f), 0.0096188392490148544312f),
		0.055503588169813156128f), 0.24022644758224487305f), 0.69314718246459960938f);
	return ldexpf(fmaf(f, p, 1.0f), (int32_t)ri);
}
typedef struct D41FreqCfg {
	double th, cth, fac, orig, bf, bs;
} D41FreqCfg;
#define D41LaunchFrequencies(t, ...) D41FreqUpload(t, (D41FreqCfg){ __VA_ARGS__ })
static inline SparkGpuError D41FreqUpload(float *table, D41FreqCfg c)
{
	if (!table || !(c.th > 0.0) || !(c.cth > 0.0) || c.cth == 1.0) return SPARK_GPU_ERROR_INVALID_VALUE;
	if (!(c.fac > 0.0) || !(c.orig > 0.0) || !(c.bf > 0.0) || !(c.bs > 0.0)) return SPARK_GPU_ERROR_INVALID_VALUE;
	double rp = 2.0 * D41K_ROPE_PAIRS, dn = 2.0 * log(c.cth), mp = 6.28318530717958647692;
	double lr = floor(rp * log(c.orig / (c.bf * mp)) / dn), hr = ceil(rp * log(c.orig / (c.bs * mp)) / dn);
	double lo = lr > 0.0 ? lr : 0.0, hi = hr < rp - 1.0 ? hr : rp - 1.0, sp = hi - lo > 1e-3 ? hi - lo : 1e-3;
	float host[2u * D41K_ROPE_PAIRS], ir = 1.0f / (float)rp, ifc = 1.0f / (float)c.fac;
	float lf = (float)lo, is = 1.0f / (float)sp;
	for (uint32_t i = 0u; i < D41K_ROPE_PAIRS; ++i) {
		float ev = (float)(2u * i) * ir, cf = 1.0f / D41Powf((float)c.cth, ev);
		float sm = 1.0f - fminf(fmaxf(((float)i - lf) * is, 0.0f), 1.0f);
		host[i] = 1.0f / D41Powf((float)c.th, ev);
		host[D41K_ROPE_PAIRS + i] = cf * ifc * (1.0f - sm) + cf * sm;
	}
	return SparkGpuMemcpy(table, host, sizeof(host), SPARK_GPU_COPY_HOST_TO_DEVICE);
}

static inline D41Grid D41ItemGridC(uint32_t b, uint32_t n)
{
	uint32_t s = !n ? 1u : (n < D41K_GRID_ITEMS ? n : D41K_GRID_ITEMS);
	return D41Grid3(b, s, (n + s - 1u) / s);
}

#define D41_RVP(T, x) (&((const struct { T v_; }){ .v_ = x }).v_)
#define D41_G(fn, g, s, ...) (fn)((g).x, (g).y, (g).z, 0u, 1u, s, __VA_ARGS__)
#define D41_GSH(fn, g, sh, s, ...) (fn)((g).x, (g).y, (g).z, sh, 1u, s, __VA_ARGS__)
#define D41_GR4S(q, sx, st, r, ...) \
	D41_G((r) == (q) ? D41Skl2_d41_##st##_r4##sx : D41Skl2_d41_##st##_r16##sx, __VA_ARGS__)
#define D41_GKV(fn, ps, sb, g, s, v, ...) D41_G(fn, g, s, D41_RVP(LmKvShardView, v), __VA_ARGS__, ps, sb)

#define D41RopeTableLaunchC(...) D41_G(*D41Skl2_d41_rope_table_32, __VA_ARGS__)
#define D41RopeRowsLaunchC(...) D41_G(*D41Skl2_d41_rope_rows_32, __VA_ARGS__)
#define D41Fp8SliceLaunchC(...) D41_G(*D41Skl2_d41_fp8_slice_256, __VA_ARGS__)
#define D41CompressorRowsLaunchC(...) D41_G(*D41Skl2_d41_compressor_rows_256, __VA_ARGS__)
#define D41CompressorSaveLaunchC(...) D41_G(*D41Skl2_d41_compressor_save_256, __VA_ARGS__)
#define D41CompressedTreeMapLaunchC(...) D41_G(*D41Skl2_d41_compressed_tree_map_256, __VA_ARGS__)
#define D41RowLanesLaunchC(...) D41_G(*D41Skl2_ngram_row_lanes_256, __VA_ARGS__)
#define D41NgramHistoryLaunchC(...) D41_G(*D41Skl2_ngram_history_64, __VA_ARGS__)
#define D41NgramGatherE8m0LaunchC(...) D41_G(*D41Skl2_ngram_gather_e8m0_256, __VA_ARGS__)
#define D41NgramGatherFetchedE8m0LaunchC(...) D41_G(*D41Skl2_ngram_gather_fetched_e8m0_256, __VA_ARGS__)
#define D41CompressedEmitPositionLaunchC(...) D41_G(*D41Skl2_d41_compressed_emit_position_256, __VA_ARGS__)
#define D41CompressedLengthLaunchC(...) D41_G(*D41Skl2_d41_compressed_length_256, __VA_ARGS__)
#define D41IndexQueryPrepLaunchC(...) D41_G(*D41Skl2_d41_index_query_prep_64, __VA_ARGS__)
#define D41GatherPlanLaunch(s, ...) D41Skl2_d41_gather_plan_32(1u, 1u, 1u, 0u, 1u, s, __VA_ARGS__)
#define D41RingPackLaunchC(...) D41_G(*D41Skl2_d41_ring_pack_256, __VA_ARGS__)
#define D41WindowFoldLaunchC(...) D41_G(*D41Skl2_d41_window_fold_256, __VA_ARGS__)
#define D41WindowFoldWholeLaunchC(...) D41_G(*D41Skl2_d41_window_fold_whole_256, __VA_ARGS__)
#define D41WindowFoldWholeTiled4LaunchC(...) D41_G(*D41Skl2_d41_window_fold_whole_tiled4_256, __VA_ARGS__)
#define D41WindowFoldClusterLaunchC(...) D41_G(*D41Skl2_d41_window_fold_cluster_256, __VA_ARGS__)
#define D41WindowRingStoreLaunchC(...) D41_G(*D41Skl2_d41_window_ring_store_256, __VA_ARGS__)
#define D41MergeSinkLaunchC(...) D41_G(*D41Skl2_d41_merge_sink_256, __VA_ARGS__)
#define D41WindowFoldSpreadLaunchC(h, g, s, rec, hc, ...) \
	D41_G(D41Skl2_d41_window_fold_spread_256, g, s, rec, hc, h, __VA_ARGS__)
#define D41WindowFoldSpreadClusterLaunchC(...) D41_G(*D41Skl2_d41_window_fold_spread_cluster_256, __VA_ARGS__)
#define D41SwigluRowsLaunchC(...) D41_G(*D41Skl2_d41_swiglu_rows_256, __VA_ARGS__)
#define D41SwigluQdqRowsLaunchC(...) D41_G(*D41Skl2_d41_swiglu_qdq_rows_256, __VA_ARGS__)
#define D41SwigluMxLaunchC(...) D41_G(*D41Skl2_d41_swiglu_mx_256, __VA_ARGS__)
#define D41RankMajorMxLaunchC(...) D41_G(*D41Skl2_d41_rank_major_mx_256, __VA_ARGS__)
#define D41RankMajorQdqLaunchC(...) D41_G(*D41Skl2_d41_rank_major_qdq_256, __VA_ARGS__)
#define D41HcPostFusedLaunchC(m, ...) \
	D41_G((m) == 1u ? D41Skl2_d41_hc_post_fused_m1_256 \
		: ((m) == 2u ? D41Skl2_d41_hc_post_fused_m2_256 : D41Skl2_d41_hc_post_fused_m3_256), __VA_ARGS__)
#define D41IndexPackLaunchC(...) D41_G(*D41Skl2_d41_index_pack_256, __VA_ARGS__)
#define D41IndexUnpackLaunchC(...) D41_G(*D41Skl2_d41_index_unpack_256, __VA_ARGS__)
#define D41MoeSendLaunchC(...) D41_G(*D41Skl2_d41_moe_send_256, __VA_ARGS__)
#define D41ActAssembleMxLaunchC(...) D41_G(*D41Skl2_d41_act_assemble_mx_256, __VA_ARGS__)
#define D41ActAssembleQdqLaunchC(...) D41_G(*D41Skl2_d41_act_assemble_qdq_256, __VA_ARGS__)
#define D41MoeSendVecLaunchC(...) D41_G(*D41Skl2_d41_moe_send_vec_256, __VA_ARGS__)
#define D41ActAssembleQdqVecLaunchC(...) D41_G(*D41Skl2_d41_act_assemble_qdq_vec_256, __VA_ARGS__)
#define D41ActAssembleCodesLaunchC(...) D41_G(*D41Skl2_d41_act_assemble_codes_256, __VA_ARGS__)
#define D41SharedSendLaunchC(...) D41_G(*D41Skl2_d41_shared_send_256, __VA_ARGS__)
#define D41SharedDequantAllLaunchC(...) D41_G(*D41Skl2_d41_shared_dequant_all_256, __VA_ARGS__)
#define D41WaveRowIndicesLaunchC(...) D41_G(*D41Skl2_d41_wave_row_indices_256, __VA_ARGS__)
#define D41RmsNormQdqLaunchC(...) D41_GSH(*D41Skl2_d41_rms_norm_qdq_256, __VA_ARGS__)
#define D41QKvNormRopeQdqLaunchC(...) D41_GSH(*D41Skl2_d41_qkv_norm_rope_qdq_256, __VA_ARGS__)
#define D41FfnPackLaunchC(...) D41_G(*D41Skl2_d41_ffn_pack_256, __VA_ARGS__)
#define D41FfnUnpackLaunchC(...) D41_G(*D41Skl2_d41_ffn_unpack_256, __VA_ARGS__)
#define D41ExchangeCountsLaunchC(r, g, s, re, rw, fi, tk, ow, bk, c) \
	D41_GR4S(4u, _e384, exchange_counts, r, \
		g, s, re, rw, fi, tk, ow, bk, (uint8_t *)(c))
#define D41ExchangeTotalsLaunchC(...) \
	D41_GR4S(4u, _e384, exchange_totals, __VA_ARGS__)
#define D41ExchangeSlotsLaunchC(r, cp, g, s, ...) \
	D41_GR4S(4u, _e384, exchange_slots, r, g, s, __VA_ARGS__, cp)
#define D41RouteLocalLaunchC(...) D41_G(*D41Skl2_d41_route_local_256, __VA_ARGS__)
#define D41BalanceRouteLaunchC(r, l, hp, g, s, ...) \
	D41_G(D41Skl2_d41_balance_route_256, g, s, __VA_ARGS__, r, l, hp)
#define D41TopkBalanceRouteLaunchC(r, l, hp, dt, g, s, ...) \
	D41_G(D41Skl2_d41_topk_balance_route_256, g, s, __VA_ARGS__, r, l, hp, dt)
#define D41HcMixNormStagedLaunchC(mr, ...) \
	D41_G((mr) == 4u ? D41Skl2_d41_hc_mix_norm_staged_r4_256 \
		: ((mr) == 8u ? D41Skl2_d41_hc_mix_norm_staged_r8_256 \
			: D41Skl2_d41_hc_mix_norm_staged_r16_256), __VA_ARGS__)
#define D41HcMixNormKSplitLaunchC(mr, ...) \
	D41_G((mr) == 1u ? D41Skl2_d41_hc_mix_norm_ksplit_r1_256 \
		: ((mr) == 4u ? D41Skl2_d41_hc_mix_norm_ksplit_r4_256 \
			: ((mr) == 8u ? D41Skl2_d41_hc_mix_norm_ksplit_r8_256 \
				: D41Skl2_d41_hc_mix_norm_ksplit_r16_256)), __VA_ARGS__)
#define D41UnpackQCodesLaunchC(ql, g, s, ...) D41_G(D41Skl2_d41_unpack_q_codes_128, g, s, __VA_ARGS__, ql)
#define D41MxGemmSmallLaunchC(tm, f32, g, s, act, as, w0, ws0, o0, d0, w1, ws1, o1, d1, ...) \
	D41_G(tm == 32u \
		? ((f32) ? D41Skl2_d41_mx_gemm_small_32x64_f32 : D41Skl2_d41_mx_gemm_small_32x64_bf16) \
		: ((f32) ? D41Skl2_d41_mx_gemm_small_16x32_f32 : D41Skl2_d41_mx_gemm_small_16x32_bf16), \
		g, s, act, as, w0, ws0, (uint8_t *)(o0), d0, w1, ws1, (uint8_t *)(o1), d1, __VA_ARGS__)
#define D41ExchangePackLaunchC(...) D41_G(*D41Skl2_d41_exchange_pack_256, __VA_ARGS__)
#define D41ExchangeUnpackLaunchC(...) D41_GR4S(4u, , exchange_unpack, __VA_ARGS__)
#define D41RecordPlaceLaunchC(...) D41_GR4S(4u, , record_place, __VA_ARGS__)
#define D41ExchangeFinalizeLaunchC(...) D41_GR4S(4u, , exchange_finalize, __VA_ARGS__)
#define D41FinalizeMapLaunchC(...) D41_GR4S(4u, , finalize_map, __VA_ARGS__)
#define D41ShufflePackLaunchC(...) D41_G(*D41Skl2_d41_shuffle_pack_256, __VA_ARGS__)
#define D41ShuffleUnpackLaunchC(...) D41_GR4S(4u, , shuffle_unpack, __VA_ARGS__)
#define D41ShuffleSumLaunchC(...) D41_GR4S(4u, , shuffle_sum, __VA_ARGS__)
#define D41ShuffleFinishLaunchC(...) D41_G(*D41Skl2_d41_shuffle_finish_256, __VA_ARGS__)
#define D41DirectFinishLaunchC(...) D41_GR4S(4u, , direct_finish, __VA_ARGS__)
#define D41WindowAssembleLaunchC(...) D41_G(*D41Skl2_d41_window_assemble_256, __VA_ARGS__)
#define D41TailPackLaunchC(...) D41_G(*D41Skl2_d41_tail_pack_256, __VA_ARGS__)
#define D41TailUnpackLaunchC(...) D41_G(*D41Skl2_d41_tail_unpack_256, __VA_ARGS__)
#define D41TailRowsPackLaunchC(...) D41_G(*D41Skl2_d41_tail_rows_pack_256, __VA_ARGS__)
#define D41TailRowsUnpackLaunchC(...) D41_G(*D41Skl2_d41_tail_rows_unpack_256, __VA_ARGS__)
#define D41EngramSlotsLaunchC(...) D41_GR4S(4u, , engram_slots, __VA_ARGS__)
#define D41EngramPackLaunchC(...) D41_G(*D41Skl2_d41_engram_pack_256, __VA_ARGS__)
#define D41EngramUnpackLaunchC(...) D41_G(*D41Skl2_d41_engram_unpack_256, __VA_ARGS__)
#define D41FinalizeSliceLaunchC(...) D41_G(*D41Skl2_d41_finalize_slice_256, __VA_ARGS__)
#define D41ExpertActLaunchC(...) D41_G(*D41Skl2_d41_expert_act_256, __VA_ARGS__)
#define D41MoeFinalizeF32LaunchC(...) D41_G(*D41Skl2_d41_moe_finalize_f32_256, __VA_ARGS__)
#define D41MoeFinalizeF32ToBf16LaunchC(...) D41_G(*D41Skl2_d41_moe_finalize_f32_bf16_256, __VA_ARGS__)
#define D41SumSourcesF32LaunchC(...) D41_G(*D41Skl2_d41_sum_sources_f32_256, __VA_ARGS__)
#define D41SumGatheredLaunchC(...) D41_G(*D41Skl2_d41_sum_gathered_256, __VA_ARGS__)
#define D41PackIndexQueriesMxfp4LaunchC(...) D41_G(*D41Skl2_d41_pack_index_queries_mxfp4_256, __VA_ARGS__)
#define D41WholeBlockMaxLaunchC(...) D41_G(*D41Skl2_d41_whole_block_max_256, __VA_ARGS__)
#define D41WholeBlockMaskLaunchC(...) D41_G(*D41Skl2_d41_whole_block_mask_256, __VA_ARGS__)
#define D41TopkRoutePackedLaunchC(...) D41_G(*D41Skl2_d41_topk_route_packed_256, __VA_ARGS__)
#define D41FusedRouterBalanceLaunchC(r, l, hp, mr, g, s, ...) \
	D41_G((mr) == 1u ? D41Skl2_d41_fused_router_balance_r1_256 \
		: ((mr) == 4u ? D41Skl2_d41_fused_router_balance_r4_256 \
			: ((mr) == 8u ? D41Skl2_d41_fused_router_balance_r8_256 \
				: D41Skl2_d41_fused_router_balance_r12_256)), g, s, __VA_ARGS__, r, l, hp)
#define D41FusedRouterPackedLaunchC(mr, ...) \
	D41_G((mr) == 1u ? D41Skl2_d41_fused_router_packed_r1_256 \
		: ((mr) == 4u ? D41Skl2_d41_fused_router_packed_r4_256 \
			: D41Skl2_d41_fused_router_packed_r8_256), __VA_ARGS__)
#define D41CompactActiveExpertsLaunchC(e, g, s, gro, ao, c) \
	D41_G(D41Skl2_d41_compact_active_experts_256, g, s, gro, ao, e, c)
#define D41MxGemmBatch16LaunchC(tn, ...) \
	D41_G((tn) == 8u ? D41Skl2_d41_mx_gemm_batch16_n8 : D41Skl2_d41_mx_gemm_batch16_n16, __VA_ARGS__)
#define D41SharedPartialsFusedLaunchC(mr, od, g, s, ...) \
	D41_G((mr) == 1u ? D41Skl2_d41_shared_partials_r1_256 \
		: D41Skl2_d41_shared_partials_r8_256, g, s, __VA_ARGS__, od)
#define D41CellMxW2DirectLaunchC(wc, e, sl, it, od, g, s, w2, rb, ob, gro, ae, rt, rs) \
	D41_G((wc) == 1u ? D41Skl2_d41_cell_mx_w2recv_c1s3 : D41Skl2_d41_cell_mx_w2recv_c2s2, \
		g, s, w2, 0, 0, rb, ob, gro, 0, ae, rt, rs, 0, 0u, e, sl, it, od)
#define D41CellMxSplitW13DirectLaunchC(wc, e, id, od, g, s, w13, bc, sa, ac, as, ob, gro, rst, ae, rt) \
	D41_G((wc) == 1u ? D41Skl2_d41_cell_mx_w13_c1s3 : D41Skl2_d41_cell_mx_w13_c2s2, \
		g, s, w13, ac, as, 0, ob, gro, rst, ae, rt, 0u, bc, sa, e, 128u, id, od)
#define D41CellMxW13DirectLaunchC(wc, e, id, od, g, s, w13, ...) \
	D41CellMxSplitW13DirectLaunchC(wc, e, id, od, g, s, w13, 0, 0u, __VA_ARGS__)
#define D41CellMxSplitW2DirectLaunchC(e, id, od, g, s, w2, bc, sa, ac, as, ob, gro, ae, rt) \
	D41_G(D41Skl2_d41_cell_mx_w2act_c1s3, g, s, w2, ac, as, 0, ob, gro, 0, ae, rt, 0u, bc, sa, e, 128u, id, od)

#define D41CompressedPathMoveLaunchC(...) D41_GKV(*D41Skl2_d41_compressed_path_move_256, __VA_ARGS__)
#define D41TreeNgramHashLaunchC(...) D41_G(*D41Skl2_d41_tree_ngram_hash_64, __VA_ARGS__)
#define D41NgramHashLaunchC(...) D41_G(*D41Skl2_ngram_hash_64, __VA_ARGS__)
#define D41CompressFinishStoreLaunchC(...) D41_GKV(*D41Skl2_d41_compress_finish_store_256, __VA_ARGS__)
#define D41PackIndexKeysMxfp4LaunchC(...) D41_GKV(*D41Skl2_d41_pack_index_keys_mxfp4_256, __VA_ARGS__)
#define D41IndexScoreMxfp4LaunchC(r16, g, s, qc, qs, hw, kc, ks, sh, ...) \
	D41_G((r16) ? D41Skl2_d41_index_score_mxfp4_bf16 : D41Skl2_d41_index_score_mxfp4_f32, \
		g, s, qc, qs, hw, kc, ks, D41_RVP(SparkKvShard, sh), __VA_ARGS__)
#define D41IndexScoreDirectLaunchC(ps, sb, g, s, iq, hw, iv, ...) \
	D41_G(D41Skl2_d41_index_score_direct_256, g, s, iq, hw, D41_RVP(LmKvShardView, iv), __VA_ARGS__, ps, sb)

static inline SparkGpuError D41InitRec(float *rec, uint64_t ds, uint32_t sp, uint32_t dst, SparkGpuStream sm)
{
	uint32_t b = (sp + D41K_THREADS - 1u) / D41K_THREADS;
	return D41Skl2_d41_init_records_256(!b ? 1u : (b < 1024u ? b : 1024u), 1u, 1u, 0u, 1u, sm, rec, ds, sp, dst);
}
#define D41InitRecords(rec, ds, rows, hpd, dst, sm) D41InitRec(rec, ds, (rows) * (hpd) * D41K_RECORD, dst, sm)
static inline uint32_t D41MinU(uint32_t a, uint32_t b) { return a < b ? a : b; }
static inline uint32_t D41ShuffleLive(uint32_t s, uint32_t r, uint32_t o)
{ return s * o < r ? D41MinU(r - s * o, o) : 0u; }
static inline uint32_t D41ShuffleCount(uint32_t s, uint32_t tg, uint32_t r, uint32_t o, uint32_t rk)
{
	uint32_t lv = D41ShuffleLive(s, r, o), of = (tg + rk - (s * o) % rk) % rk;
	return lv > of ? (lv - of - 1u) / rk + 1u : 0u;
}
static inline uint32_t D41TailCalc(const uint32_t q[7], uint32_t *low)
{
	uint32_t sb = q[3] + D41MinU(q[0] * q[4], q[2] - q[3]), se = q[3] + D41MinU((q[0] + 1u) * q[4], q[2] - q[3]);
	uint32_t tb = q[5] + D41MinU(q[1] * q[6], q[2] - q[5]), te = q[5] + D41MinU((q[1] + 1u) * q[6], q[2] - q[5]);
	uint32_t b = sb > tb ? sb : tb, e = se < te ? se : te;
	*low = b;
	return e > b ? e - b : 0u;
}
#define D41TailSpan(s, t, r, sf, o, f, to, lo) D41TailCalc((const uint32_t[7]){ s, t, r, sf, o, f, to }, lo)
static inline void D41PartSlice(const uint32_t g[4], uint32_t *f, uint32_t *w)
{
	uint32_t b = g[2] / g[1], e = g[2] % g[1];
	*f = (g[0] * b + D41MinU(g[0], e)) * g[3];
	*w = (b + (uint32_t)(g[0] < e)) * g[3];
}
#define D41SharedPart(p, ps, gs, gr, f, w) D41PartSlice((const uint32_t[4]){ p, ps, gs, gr }, f, w)

typedef struct D41BkIn {
	uint32_t rk, ex, lc, cp;
	const uint32_t *bp, *rt;
	const uint16_t *sl;
	const uint8_t *ow, *bk;
	const uint16_t *ea;
	uint32_t lim;
	uint16_t *qt;
	uint32_t *pr;
} D41BkIn;
typedef struct D41BkWork {
	uint64_t ld[D41K_MAX_RANKS], ceil;
	uint32_t av[D41K_MAX_EXPERTS], lf[D41K_MAX_RANKS * D41K_MAX_EXPERTS];
	uint32_t mv[D41K_MAX_COPIES][D41K_MAX_EXPERTS], any;
	uint8_t pd[D41K_MAX_COPIES][D41K_MAX_EXPERTS];
} D41BkWork;

static inline void D41BkReset(const D41BkIn *in)
{
	memcpy(in->pr, in->bp, (size_t)in->rk * in->rk * sizeof(*in->pr));
	memset(in->qt, 0, (size_t)in->cp * in->rk * in->ex * sizeof(*in->qt));
}
static inline void D41BkInit(const D41BkIn *in, D41BkWork *w)
{
	uint32_t rk = in->rk, ex = in->ex, cp = in->cp;
	memset(w, 0, sizeof(*w));
	D41BkReset(in);
	for (uint32_t e = 0u; e < ex; ++e) {
		uint32_t tot = 0u, ok = 0u;
		for (uint32_t t = 0u; t < rk; ++t)
			tot += (w->lf[t * ex + e] = in->sl[t * ex + e]);
		for (uint32_t c = 0u; c < cp; ++c) {
			uint32_t b = in->bk[c * ex + e];
			ok |= (uint32_t)(b < rk && b != in->ow[e]);
		}
		w->av[e] = ok ? tot : 0u;
		if (in->rt[e])
			w->ld[in->ow[e]] += D41K_BACKUP_EXPERT_ROUTES + in->rt[e];
	}
}

static inline uint64_t D41BkCandLoad(const D41BkIn *in, const D41BkWork *w, uint32_t e, uint32_t c)
{
	uint32_t t = in->bk[c * in->ex + e];
	return (t < in->rk && t != in->ow[e]) ? w->ld[t] : UINT64_MAX;
}

static inline uint32_t D41BkPickLoad(const D41BkIn *in, const D41BkWork *w, uint32_t busy, uint32_t *bc)
{
	uint32_t ex = in->ex, best = ex, bcp = 0u;
	uint64_t bl = UINT64_MAX;
	for (uint32_t p = 0u; p < in->lc; ++p) {
		uint32_t e = in->ea[busy * in->lc + p];
		for (uint32_t c = 0u; e < ex && w->av[e] && c < in->cp; ++c) {
			uint64_t cl = D41BkCandLoad(in, w, e, c);
			if (cl < UINT64_MAX && (cl < bl || (cl == bl && w->av[e] > w->av[best]))) {
				bl = cl;
				best = e;
				bcp = c;
			}
		}
	}
	*bc = bcp;
	return best;
}

static inline void D41BkShareOne(const D41BkIn *in, D41BkWork *w, uint32_t c, uint32_t e)
{
	uint32_t rk = in->rk, ex = in->ex, mv = w->mv[c][e], giv = 0u, rem = 0u;
	if (!mv)
		return;
	uint16_t *sh = in->qt + (uint64_t)c * rk * ex;
	uint32_t ti = 0u;
	for (uint32_t t = 0u; t < rk; ++t)
		rem += w->lf[t * ex + e];
	for (uint32_t t = 0u; t < rk; ++t) {
		ti = t * ex + e;
		giv += (sh[ti] = (uint16_t)((uint64_t)mv * w->lf[ti] / rem));
	}
	for (uint32_t t = 0u; giv < mv; t = (t + 1u) % rk)
		if (sh[t * ex + e] < w->lf[t * ex + e])
			{
			sh[t * ex + e]++;
			giv++;
		}
	for (uint32_t t = 0u; t < rk; ++t) {
		ti = t * ex + e;
		uint16_t q = sh[ti];
		w->lf[ti] -= q;
		in->pr[t * rk + in->ow[e]] -= q;
		in->pr[t * rk + in->bk[c * ex + e]] += q;
	}
}

static inline uint32_t D41BkPairVal(const D41BkIn *in, const D41BkWork *w, uint32_t fr, uint32_t e, uint32_t c)
{
	uint32_t t = in->bk[c * in->ex + e];
	if (t >= in->rk || t == in->ow[e])
		return UINT32_MAX;
	uint64_t ex = w->pd[c][e] ? 0u : D41K_BACKUP_EXPERT_ROUTES;
	return w->ld[t] + 1u + ex <= w->ceil ? in->pr[fr * in->rk + t] : UINT32_MAX;
}

static inline uint32_t D41BkPickPair(const D41BkIn *in, const D41BkWork *w, uint32_t fr, uint32_t to, uint32_t *bc)
{
	uint32_t ex = in->ex, best = ex, bcp = 0u, bv = in->pr[fr * in->rk + to] - 1u;
	for (uint32_t p = 0u; p < in->lc; ++p) {
		uint32_t e = in->ea[to * in->lc + p];
		for (uint32_t c = 0u; e < ex && w->lf[fr * ex + e] && c < in->cp; ++c) {
			uint32_t v = D41BkPairVal(in, w, fr, e, c);
			if (v < bv) {
				bv = v;
				best = e;
				bcp = c;
			}
		}
	}
	*bc = bcp;
	return best;
}

static inline void D41BkTrimPairs(const D41BkIn *in, D41BkWork *w)
{
	uint32_t rk = in->rk, ex = in->ex;
	for (uint32_t r = 0u; r < rk; ++r)
		w->ceil = w->ld[r] > w->ceil ? w->ld[r] : w->ceil;
	w->ceil += D41K_BACKUP_PAIR_SLACK;
	for (;;) {
		uint32_t top = 0u, fr = 0u, to = 0u, bc = 0u;
		for (uint32_t i = 0u; i < rk * rk; ++i)
			if (in->pr[i] > top) {
				top = in->pr[i];
				fr = i / rk;
				to = i % rk;
			}
		uint32_t best = top ? D41BkPickPair(in, w, fr, to, &bc) : ex;
		if (best == ex)
			break;
		uint32_t t = in->bk[bc * ex + best];
		in->qt[((uint64_t)bc * rk + fr) * ex + best]++;
		w->lf[fr * ex + best]--;
		in->pr[fr * rk + to]--;
		in->pr[fr * rk + t]++;
		w->ld[to] -= 1u;
		w->ld[t] += 1u + (w->pd[bc][best] ? 0u : D41K_BACKUP_EXPERT_ROUTES);
		w->pd[bc][best] = 1u;
		w->any = 1u;
	}
}

static inline void D41BkBalance(const D41BkIn *in, D41BkWork *w)
{
	uint32_t rk = in->rk, ex = in->ex;
	for (uint32_t rnd = 0u; rnd < D41K_BACKUP_ROUNDS * in->cp; ++rnd) {
		uint32_t busy = 0u, bc = 0u;
		for (uint32_t r = 1u; r < rk; ++r)
			busy = w->ld[r] > w->ld[busy] ? r : busy;
		uint32_t best = D41BkPickLoad(in, w, busy, &bc);
		if (best == ex)
			break;
		uint32_t t = in->bk[bc * ex + best];
		uint64_t oth = w->ld[t] + (w->pd[bc][best] ? 0u : D41K_BACKUP_EXPERT_ROUTES);
		uint64_t half = w->ld[busy] > oth ? (w->ld[busy] - oth) / 2u : 0u;
		uint32_t take = half < w->av[best] ? (uint32_t)half : w->av[best];
		if (!take)
			break;
		w->ld[busy] -= take;
		w->ld[t] = oth + take;
		w->pd[bc][best] = 1u;
		w->av[best] -= take;
		w->mv[bc][best] += take;
		w->any = 1u;
	}
}

static inline uint32_t D41BkRun(D41BkIn in)
{
	if (in.rk > D41K_MAX_RANKS || in.ex > D41K_MAX_EXPERTS || in.cp > D41K_MAX_COPIES)
		return 0u;
	D41BkWork w;
	D41BkInit(&in, &w);
	D41BkBalance(&in, &w);
	for (uint32_t c = 0u; w.any && c < in.cp; ++c)
		for (uint32_t e = 0u; e < in.ex; ++e)
			D41BkShareOne(&in, &w, c, e);
	D41BkTrimPairs(&in, &w);
	for (uint32_t i = 0u; w.any && i < in.rk * in.rk; ++i)
		if (in.pr[i] > in.lim) {
			D41BkReset(&in);
			return 0u;
		}
	return w.any;
}

#define D41BackupPlanForC(...) D41BkRun((D41BkIn){ __VA_ARGS__ })

typedef struct D41TopkReq {
	const float *scores;
	uint32_t rows, n, k, *out_idx;
	SparkGpuStream sm;
	const uint32_t *seq, *len, *bnd;
	uint32_t dlim, pstr;
	float *tval;
	uint32_t *tpos;
	uint64_t tent;
} D41TopkReq;
#define D41_TK(fn, gx, gy, tv, tp, ch, nc, oi) \
	fn(gx, gy, 1u, 0u, 1u, r.sm, r.scores, tv, tp, r.n, r.k, \
		ch, nc, oi, r.seq, r.len, r.bnd, r.dlim, r.pstr)
static inline SparkGpuError D41TopkRun(D41TopkReq r)
{
	if (!r.rows)
		return SPARK_GPU_SUCCESS;
	if (r.rows <= 16u && r.n > 4096u && r.tval) {
		uint32_t ch = !r.tpos ? 0u : ((uint64_t)r.rows * ((r.n + 4095u) / 4096u) * r.k <= r.tent ? 4096u : 0u);
		if (!ch && r.tpos && (uint64_t)r.rows * ((r.n + 8191u) / 8192u) * r.k <= r.tent)
			ch = 8192u;
		if(ch) {
			uint32_t nc = (r.n + ch - 1u) / ch;
			SparkGpuError st = D41_TK(D41Skl2_d41_topk_exact_chunk_reg_256,
				nc, r.rows, r.tval, r.tpos, ch, nc, 0);
			return st ? st : D41_TK(D41Skl2_d41_topk_exact_gather_reg_256,
				r.rows, 1u, r.tval, r.tpos, ch, nc, r.out_idx);
		}
	}
	return D41_TK(D41Skl2_d41_topk_exact_fast_256, r.rows, 1u, 0, 0, 0u, 0u, r.out_idx);
}
#undef D41_TK
#define D41TopkExactLaunchC(...) D41TopkRun((D41TopkReq){ __VA_ARGS__ })

typedef struct D41MxBatchDesc {
	const uint8_t *act[4], *act_scale[4], *w[4], *ws[4];
	uint16_t *out[4];
	uint32_t in_dim[4], out_dim[4], out_stride[4], out_col[4], tile_end[4];
	const uint32_t *skip_seq, *skip_len, *skip_bound;
	uint32_t skip_max, skip_grp;
} D41MxBatchDesc;

D41_STATIC_ASSERT(sizeof(D41MxBatchDesc) == 272u && alignof(D41MxBatchDesc) == 8u, "d41 mx batch desc layout");

typedef struct D41SharedPartialsDesc {
	const uint8_t *w[4], *ws[4];
	uint16_t *out[4];
	uint32_t width[4];
} D41SharedPartialsDesc;

typedef struct D41MxGemmDesc {
	const uint8_t *activation[D41_MX_MAX_GROUPS], *activation_scale[D41_MX_MAX_GROUPS];
	const uint8_t *weight[D41_MX_MAX_GROUPS], *weight_scale[D41_MX_MAX_GROUPS];
	uint32_t output_column_offset[D41_MX_MAX_GROUPS], count, pad;
} D41MxGemmDesc;

D41_STATIC_ASSERT(sizeof(D41MxGemmDesc) == 296u && alignof(D41MxGemmDesc) == 8u, "d41 mx gemm desc layout");

typedef struct D41CellMxCodes {
	const uint8_t *codes, *scales;
	uint64_t code_stride, scale_stride;
	const uint32_t *output_rows;
	uint16_t *mapped_output;
} D41CellMxCodes;

#define D41CellPackBytes(g, od, id) ((uint64_t)(g) * ((id) / 32u) * ((od) / 16u) * 272u)

static inline int32_t D41CellPackGo(const void *p, const void *sc, void *cl, const uint32_t d[3], SparkGpuStream sm)
{
	if (!p || !sc || !cl || (((uintptr_t)cl) & 15u))
		return LM_LAUNCH_ERR_SHAPE;
	if (!d[0] || !d[1] || !d[2])
		return LM_LAUNCH_ERR_SHAPE;
	if ((d[1] % 16u) || (d[2] % 32u))
		return LM_LAUNCH_ERR_SHAPE;
	uint64_t ch = D41CellPackBytes(d[0], d[1], d[2]) / 16u;
	return D41Skl2_d41_cell_pack_mxfp4_256((uint32_t)((ch + 255u) / 256u), 1u, 1u, 0u, 1u, sm,
		(const uint8_t *)p, (const uint8_t *)sc, (uint8_t *)cl, d[1], d[2], (uint32_t)ch) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define D41CellPackMxfp4(p, sc, cl, g, od, id, sm) \
	D41CellPackGo(p, sc, cl, (const uint32_t[3]){ g, od, id }, sm)

static inline int32_t D41MxQCore(const uint16_t *s, uint8_t *cd, uint8_t *sc, const uint64_t d[3], SparkGpuStream sm)
{
	if (!s || !cd || !sc || !d[0])
		return LM_LAUNCH_ERR_SHAPE;
	if (!d[1] || (d[1] % D41_MX_BLOCK) || d[2] < d[1] || (d[2] % 8u))
		return LM_LAUNCH_ERR_SHAPE;
	if ((((uintptr_t)s) & 15u) || (((uintptr_t)cd) & 7u))
		return LM_LAUNCH_ERR_SHAPE;
	uint32_t fl = d[2] == d[1] ? 1u : 0u, rn = fl ? 1u : (uint32_t)d[0];
	uint64_t oct = (fl ? d[0] * d[1] : d[1]) / 8u, b = (oct + 255u) / 256u;
	uint32_t gx = (uint32_t)(fl && b > D41_MX_QUANTIZE_GRID ? D41_MX_QUANTIZE_GRID : b);
	return D41Skl2_d41_mx_quantize_rows_256(gx, fl ? 1u : LmLaunchGridRows(rn), 1u, 0u, 1u, sm,
		s, cd, sc, rn, (uint32_t)oct, fl ? 0u : (uint32_t)(d[2] * 2u)) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#define D41MxQuantize(s, cd, sc, el, sm) D41MxQCore(s, cd, sc, (const uint64_t[3]){ 1u, el, el }, sm)
#define D41MxQuantizeRows(s, st, cd, sc, rw, wd, sm) \
	D41MxQCore(s, cd, sc, (const uint64_t[3]){ rw, wd, st }, sm)

typedef struct D41MxCall {
	uint16_t *out;
	SparkGpuStream sm;
	uint32_t rows, in_dim, out_dim, stride, sms, cap;
} D41MxCall;

static inline int32_t D41MxCheck(const D41MxCall *c, const uint8_t *a, const uint8_t *as,
	const uint8_t *w, const uint8_t *ws)
{
	if (!a || !as || !w || !ws) return LM_LAUNCH_ERR_SHAPE;
	if (!c->out || !c->sms || !c->rows || !c->in_dim) return LM_LAUNCH_ERR_SHAPE;
	if ((c->in_dim % D41_MX_TILE_K) || !c->out_dim || ((c->out_dim | c->stride) & 1u)) return LM_LAUNCH_ERR_SHAPE;
	return ((((uintptr_t)a | (uintptr_t)w) & 15u) || (((uintptr_t)as | (uintptr_t)ws | (uintptr_t)c->out) & 3u))
		? LM_LAUNCH_ERR_SHAPE : LM_LAUNCH_OK;
}

typedef SparkGpuError (*D41MxTileFn)(uint32_t, uint32_t, uint32_t, size_t, uint32_t, SparkGpuStream,
	const void *, const void *, uint32_t, uint32_t, uint32_t, uint32_t);

static inline int32_t D41MxRun(const D41MxGemmDesc *d, const D41MxCall *c)
{
	static const D41MxTileFn kF[7] = {
		D41Skl2_d41_mx_gemm_dense_16x32, D41Skl2_d41_mx_gemm_dense_16x64,
		D41Skl2_d41_mx_gemm_dense_32x32, D41Skl2_d41_mx_gemm_dense_32x64,
		D41Skl2_d41_mx_gemm_dense_64x64, D41Skl2_d41_mx_gemm_dense_64x128, D41Skl2_d41_mx_gemm_dense_128x128
	};
	static const uint8_t kM[7] = { 16u, 16u, 32u, 32u, 64u, 64u, 128u };
	static const uint8_t kN[7] = { 32u, 64u, 32u, 64u, 64u, 128u, 128u };
	uint32_t r = c->rows, od = c->out_dim, s = c->sms, k = 4u;
	uint64_t n128 = (uint64_t)((od + 127u) / 128u) * d->count, n64 = (uint64_t)((od + 63u) / 64u) * d->count;
	uint64_t m64 = (r + 63u) / 64u, t128 = (uint64_t)((r + 127u) / 128u) * n128;
	if (r <= 16u) k = n64 < 2u * s ? 0u : 1u;
	else if (r <= 32u) k = n64 < 2u * s ? 2u : 3u;
	else if (t128 >= 2u * s && (t128 >= 4u * s || !(t128 % s))) k = 6u;
	else if (m64 * n128 >= 2u * s) k = 5u;
	else if (m64 * n64 < s && r <= 64u) k = 2u;
	uint64_t tl = (uint64_t)((r + kM[k] - 1u) / kM[k]) * ((od + kN[k] - 1u) / kN[k]) * d->count;
	return kF[k]((uint32_t)(tl < c->cap ? tl : c->cap), 1u, 1u, 396u * (kM[k] + kN[k]), 1u, c->sm,
		d, c->out, r, c->in_dim, od, c->stride) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

typedef struct D41MxGroupReq {
	const uint8_t *const *act, *const *as, *const *w, *const *ws;
	const uint32_t *col;
	uint32_t cnt, glim;
	uint16_t *out;
	uint32_t rows, in_dim, out_dim, stride, sms;
	SparkGpuStream sm;
} D41MxGroupReq;

static inline int32_t D41MxGroupGo(D41MxGroupReq r)
{
	if (!r.cnt || r.cnt > D41_MX_MAX_GROUPS || !r.act || !r.as) return LM_LAUNCH_ERR_SHAPE;
	if (!r.w || !r.ws || !r.col || !r.glim) return LM_LAUNCH_ERR_SHAPE;
	uint32_t st = r.stride ? r.stride : r.out_dim;
	D41MxCall c = { r.out, r.sm, r.rows, r.in_dim, r.out_dim, st, r.sms, r.glim < r.sms ? r.glim : UINT32_MAX };
	D41MxGemmDesc d;
	memset(&d, 0, sizeof(d));
	for (uint32_t m = 0u; m < r.cnt; ++m) {
		if ((r.col[m] & 1u) || st < r.col[m] + r.out_dim || D41MxCheck(&c, r.act[m], r.as[m], r.w[m], r.ws[m]))
			return LM_LAUNCH_ERR_SHAPE;
		d.activation[m] = r.act[m];
		d.activation_scale[m] = r.as[m];
		d.weight[m] = r.w[m];
		d.weight_scale[m] = r.ws[m];
		d.output_column_offset[m] = r.col[m];
	}
	d.count = r.cnt;
	return D41MxRun(&d, &c);
}
#define D41_P1(T, x) (&(const T){ x })
#define D41MxGemmGrouped(a, as_, w, ws, oc, cn, ...) \
	D41MxGroupGo((D41MxGroupReq){ a, as_, w, ws, oc, cn, UINT32_MAX, __VA_ARGS__ })
#define D41MxGemmDenseGrid(a, as_, w, ws, o, rw, id, od, os, oc, sms, gl, sm) \
	D41MxGroupGo((D41MxGroupReq){ D41_P1(uint8_t *, a), D41_P1(uint8_t *, as_), D41_P1(uint8_t *, w), \
		D41_P1(uint8_t *, ws), D41_P1(uint32_t, oc), 1u, gl, o, rw, id, od, os, sms, sm })
#define D41MxGemmDense(a, as_, w, ws, o, rw, id, od, os, oc, sms, sm) \
	D41MxGemmDenseGrid(a, as_, w, ws, o, rw, id, od, os, oc, sms, sms, sm)

#define D41CellMxPacked(c, cs, id) ((D41CellMxCodes){ (c), (cs), (id), (id) / 32u, 0, 0 })

typedef struct D41CellExpReq {
	const void *w, *up;
	uint32_t sp;
	const D41CellMxCodes *mx;
	uint16_t *out;
	const uint32_t *gro, *rst;
	uint32_t gr, pr, ap, id, od;
	SparkGpuStream sm;
} D41CellExpReq;

static inline bool D41CellExpOk(const D41CellExpReq *r)
{
	const D41CellMxCodes *m = r->mx;
	if (!r->w || (((uintptr_t)r->w) & 15u) || !m || !m->codes)
		return false;
	if (!m->scales || (((uintptr_t)m->codes | (uintptr_t)r->up) & 15u) || (((uintptr_t)m->scales) & 3u))
		return false;
	if (!r->out || !r->gro || !r->gr)
		return false;
	if (!r->ap && !r->rst)
		return false;
	if (!r->pr || !r->id || (r->id % 128u) || !r->od)
		return false;
	if ((r->od % 32u) || m->code_stride < r->id || (m->code_stride % 16u))
		return false;
	if (m->scale_stride < r->id / 32u || (m->scale_stride % 4u) || (m->output_rows && !m->mapped_output))
		return false;
	return !r->up || (r->sp && r->sp < r->gr);
}

static inline uint32_t D41CellExpPlan(const D41CellExpReq *r, uint32_t *gx, size_t *sh)
{
	uint32_t cl = r->od / 16u, kt = r->id / 32u;
	uint64_t pr = r->pr, gr = r->gr, wb = gr * (cl / 16u);
	if (!(cl % 16u) && (pr <= gr * 4u || (pr <= gr * 20u && wb >= 48u))) {
		*gx = (uint32_t)wb;
		*sh = pr <= gr * 16u ? 58496u : 64768u;
		return pr <= gr * 16u ? D41SKL2_d41_cell_mx_exp_wide_c1 : D41SKL2_d41_cell_mx_exp_wide_c2;
	}
	uint32_t tm = pr <= gr * 32u ? 32u : (pr <= gr * 64u ? 64u : 128u);
	uint64_t sl = (pr + gr * tm - 1u) / (gr * tm);
	sl += (uint32_t)(kt >= 32u && tm == 128u && pr >= gr * (sl * 128u - 64u));
	sl = kt < 32u ? 1u : (sl > 8u ? 8u : sl);
	*gx = (uint32_t)(gr * sl * ((cl / 2u + 3u) / 4u));
	*sh = 26112u + 392u * tm;
	return tm == 32u ? D41SKL2_d41_cell_mx_exp_c1
		: (tm == 64u ? D41SKL2_d41_cell_mx_exp_c2 : D41SKL2_d41_cell_mx_exp_c4);
}

#define D41_P SparkGpuArgP
#define D41_U SparkGpuArgU32
static inline int32_t D41CellExpGo(const D41CellExpReq *r)
{
	if (!D41CellExpOk(r)) return LM_LAUNCH_ERR_SHAPE;
	size_t sh;
	uint32_t gx, id = D41CellExpPlan(r, &gx, &sh);
	const D41CellMxCodes *m = r->mx;
	SparkGpuArg ga[16] = {
		D41_P(r->w), D41_P(r->up), D41_U(r->up ? r->sp : 0u), D41_P(m->codes), D41_P(m->scales),
		D41_U((uint32_t)m->code_stride), D41_U((uint32_t)m->scale_stride), D41_P(r->out),
		D41_P(m->output_rows), D41_P(m->mapped_output), D41_P(r->gro), D41_P(r->rst),
		D41_U(r->gr), D41_U(r->ap), D41_U(r->id), D41_U(r->od)
	};
	return D41Skl2LaunchArgs(id, gx, 1u, 1u, 256u, 1u, sh, r->sm, ga, 16u) == SPARK_GPU_SUCCESS
		? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}
#undef D41_P
#undef D41_U
#define D41CellMxExpertsSplitC(...) D41CellExpGo(&(const D41CellExpReq){ __VA_ARGS__ })
#define D41CellMxExperts(w, c, cs, ob, gro, rst, g, pr, ap, id, od, sm) \
	D41CellMxExpertsSplitC(w, 0, 0u, D41_RVP(D41CellMxCodes, D41CellMxPacked(c, cs, id)), \
		ob, gro, rst, g, pr, ap, id, od, sm)

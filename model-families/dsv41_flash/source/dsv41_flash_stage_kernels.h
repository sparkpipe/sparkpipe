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
#define D41K_NO_ROW 0xffffffffu
#define D41K_FOLD_KEYS 8u
#define D41K_WINDOW_KEYS 128u
#define D41K_WINDOW_BATCH 16u
#define D41K_WINDOW_PARTS 8u
#define D41K_WINDOW_PART_KEYS (D41K_WINDOW_KEYS / D41K_WINDOW_PARTS)
#define D41K_WINDOW_PART_SLICE (D41K_LATENT / D41K_WINDOW_PARTS)
#define D41K_GRID_ITEMS 32768u
#define D41K_BACKUP_FLAG 0x80000000u
#define D41K_BACKUP_EXPERT_ROUTES 93u
#define D41K_BACKUP_ROUNDS 64u
#define D41K_BACKUP_PAIR_SLACK (2u * D41K_BACKUP_EXPERT_ROUTES)
#define D41K_SLOT_WARPS 32u
#define D41K_ENGRAM_DIM 256u
#define D41K_ENGRAM_SCALES (D41K_ENGRAM_DIM / 32u)
#define D41K_ENGRAM_RECORD_BYTES (D41K_ENGRAM_DIM + 16u)
#define D41K_MAX_RANKS 16u
#define D41K_MAX_EXPERTS 384u
#define D41K_MAX_COPIES 2u
#define D41_MX_TILE_K 128u
#define D41_MX_BLOCK 32u
#define D41_MX_QUANTIZE_GRID 4096u
#define D41_MX_MAX_GROUPS 8u
#define D41_CELL_MX_MAPPED 0x80000000u

D41_STATIC_ASSERT(D41K_HC * sizeof(float) == sizeof(D41U32x4), "a row's four stream weights travel as one 16-byte vector after its streams");

static inline float D41Powf(float a, float b)
{
	if ( b == 0.0f ) return 1.0f;
	if ( !(a > 0.0f) ) return a == 0.0f && b > 0.0f ? 0.0f : NAN;
	const double lg = log2((double)a);
	const float hi = (float)lg, lo = (float)(lg - (double)hi), ph = b * hi;
	if ( !isfinite(ph) ) return ph > 0.0f ? INFINITY : (ph < 0.0f ? 0.0f : NAN);
	if ( ph >= 128.0f ) return INFINITY;
	if ( ph <= -150.0f ) return 0.0f;
	const float pl = fmaf(b, lo, fmaf(b, hi, -ph)), ri = nearbyintf(ph), f = (ph - ri) + pl;
	float p = 0x1.3f971cp-13f;
	p = fmaf(f, p, 0.0013391353422775864601f);
	p = fmaf(f, p, 0.0096188392490148544312f);
	p = fmaf(f, p, 0.055503588169813156128f);
	p = fmaf(f, p, 0.24022644758224487305f);
	p = fmaf(f, p, 0.69314718246459960938f);
	return ldexpf(fmaf(f, p, 1.0f), (int)ri);
}

static inline SparkGpuError D41LaunchFrequencies(float *table, double theta, double compress_theta, double factor, double original, double beta_fast, double beta_slow)
{
	if ( table == 0 || !(theta > 0.0) || !(compress_theta > 0.0) || compress_theta == 1.0 || !(factor > 0.0) || !(original > 0.0) || !(beta_fast > 0.0) || !(beta_slow > 0.0) )
		return SPARK_GPU_ERROR_INVALID_VALUE;
	const double rope = 2.0 * D41K_ROPE_PAIRS;
	const double low_raw = rope * log(original / (beta_fast * 2.0 * M_PI)) / (2.0 * log(compress_theta));
	const double high_raw = rope * log(original / (beta_slow * 2.0 * M_PI)) / (2.0 * log(compress_theta));
	const double low = floor(low_raw) > 0.0 ? floor(low_raw) : 0.0;
	const double high = ceil(high_raw) < rope - 1.0 ? ceil(high_raw) : rope - 1.0;
	const double span = high - low > 1e-3 ? high - low : 1e-3;
	float host[2u * D41K_ROPE_PAIRS];
	const float inv_rope = 1.0f / (float)(2u * D41K_ROPE_PAIRS), inv_factor = 1.0f / (float)factor, low_f = (float)low, inv_span = 1.0f / (float)span;
	for ( uint32_t pair = 0u; pair < D41K_ROPE_PAIRS; ++pair )
	{
		const float exp_v = (float)(2u * pair) * inv_rope, cf = 1.0f / D41Powf((float)compress_theta, exp_v);
		const float smooth = 1.0f - fminf(fmaxf(((float)pair - low_f) * inv_span, 0.0f), 1.0f);
		host[pair] = 1.0f / D41Powf((float)theta, exp_v);
		host[D41K_ROPE_PAIRS + pair] = (cf * inv_factor) * (1.0f - smooth) + cf * smooth;
	}
	return SparkGpuMemcpy(table, host, sizeof(host), SPARK_GPU_COPY_HOST_TO_DEVICE);
}

static inline D41Grid D41ItemGridC(uint32_t blocks, uint32_t items)
{
	const uint32_t span = items < D41K_GRID_ITEMS ? (items != 0u ? items : 1u) : D41K_GRID_ITEMS;
	return D41Grid3(blocks, span, (items + span - 1u) / span);
}

#define D41_G(fn, g, s, ...) fn((g).x, (g).y, (g).z, 0u, 1u, (s), __VA_ARGS__)
#define D41_GSH(fn, g, sh, s, ...) fn((g).x, (g).y, (g).z, (sh), 1u, (s), __VA_ARGS__)
#define D41_GR4(r, fn4, fn16, g, s, ...) ((r) == 4u ? D41_G(fn4, g, s, __VA_ARGS__) : D41_G(fn16, g, s, __VA_ARGS__))

#define D41RopeTableLaunchC(g, s, ...) D41_G(D41Skl2_d41_rope_table_32, g, s, __VA_ARGS__)
#define D41RopeRowsLaunchC(g, s, ...) D41_G(D41Skl2_d41_rope_rows_32, g, s, __VA_ARGS__)
#define D41Fp8SliceLaunchC(g, s, ...) D41_G(D41Skl2_d41_fp8_slice_256, g, s, __VA_ARGS__)
#define D41CompressorRowsLaunchC(g, s, ...) D41_G(D41Skl2_d41_compressor_rows_256, g, s, __VA_ARGS__)
#define D41CompressorSaveLaunchC(g, s, ...) D41_G(D41Skl2_d41_compressor_save_256, g, s, __VA_ARGS__)
#define D41CompressedTreeMapLaunchC(g, s, ...) D41_G(D41Skl2_d41_compressed_tree_map_256, g, s, __VA_ARGS__)
#define D41RowLanesLaunchC(g, s, ...) D41_G(D41Skl2_ngram_row_lanes_256, g, s, __VA_ARGS__)
#define D41NgramHistoryLaunchC(g, s, ...) D41_G(D41Skl2_ngram_history_64, g, s, __VA_ARGS__)
#define D41NgramGatherE8m0LaunchC(g, s, ...) D41_G(D41Skl2_ngram_gather_e8m0_256, g, s, __VA_ARGS__)
#define D41NgramGatherFetchedE8m0LaunchC(g, s, ...) D41_G(D41Skl2_ngram_gather_fetched_e8m0_256, g, s, __VA_ARGS__)
#define D41CompressedEmitPositionLaunchC(g, s, ...) D41_G(D41Skl2_d41_compressed_emit_position_256, g, s, __VA_ARGS__)
#define D41CompressedLengthLaunchC(g, s, ...) D41_G(D41Skl2_d41_compressed_length_256, g, s, __VA_ARGS__)
#define D41IndexQueryPrepLaunchC(g, s, ...) D41_G(D41Skl2_d41_index_query_prep_64, g, s, __VA_ARGS__)
#define D41GatherPlanLaunch(s, ...) D41Skl2_d41_gather_plan_32(1u, 1u, 1u, 0u, 1u, (s), __VA_ARGS__)
#define D41RingPackLaunchC(g, s, ...) D41_G(D41Skl2_d41_ring_pack_256, g, s, __VA_ARGS__)
#define D41WindowFoldLaunchC(g, s, ...) D41_G(D41Skl2_d41_window_fold_256, g, s, __VA_ARGS__)
#define D41WindowFoldWholeLaunchC(g, s, ...) D41_G(D41Skl2_d41_window_fold_whole_256, g, s, __VA_ARGS__)
#define D41WindowFoldWholeTiled4LaunchC(g, s, ...) D41_G(D41Skl2_d41_window_fold_whole_tiled4_256, g, s, __VA_ARGS__)
#define D41WindowFoldClusterLaunchC(g, s, ...) D41_G(D41Skl2_d41_window_fold_cluster_256, g, s, __VA_ARGS__)
#define D41WindowRingStoreLaunchC(g, s, ...) D41_G(D41Skl2_d41_window_ring_store_256, g, s, __VA_ARGS__)
#define D41MergeSinkLaunchC(g, s, ...) D41_G(D41Skl2_d41_merge_sink_256, g, s, __VA_ARGS__)
#define D41SpreadOutputLaunchC(g, s, ...) D41_G(D41Skl2_d41_spread_output_256, g, s, __VA_ARGS__)
#define D41SpreadOutputRingLaunchC(g, s, ...) D41_G(D41Skl2_d41_spread_output_ring_256, g, s, __VA_ARGS__)
#define D41WindowFoldSpreadLaunchC(h, g, s, rec, hc, ...) D41_G(D41Skl2_d41_window_fold_spread_256, g, s, rec, hc, h, __VA_ARGS__)
#define D41WindowFoldSpreadClusterLaunchC(g, s, ...) D41_G(D41Skl2_d41_window_fold_spread_cluster_256, g, s, __VA_ARGS__)
#define D41SwigluRowsLaunchC(g, s, ...) D41_G(D41Skl2_d41_swiglu_rows_256, g, s, __VA_ARGS__)
#define D41SwigluQdqRowsLaunchC(g, s, ...) D41_G(D41Skl2_d41_swiglu_qdq_rows_256, g, s, __VA_ARGS__)
#define D41SwigluMxLaunchC(g, s, ...) D41_G(D41Skl2_d41_swiglu_mx_256, g, s, __VA_ARGS__)
#define D41RankMajorMxLaunchC(g, s, ...) D41_G(D41Skl2_d41_rank_major_mx_256, g, s, __VA_ARGS__)
#define D41RankMajorQdqLaunchC(g, s, ...) D41_G(D41Skl2_d41_rank_major_qdq_256, g, s, __VA_ARGS__)
#define D41HcPostFusedLaunchC(m, g, s, ...) ((m) == 1u ? D41_G(D41Skl2_d41_hc_post_fused_m1_256, g, s, __VA_ARGS__) : (m) == 2u ? D41_G(D41Skl2_d41_hc_post_fused_m2_256, g, s, __VA_ARGS__) : D41_G(D41Skl2_d41_hc_post_fused_m3_256, g, s, __VA_ARGS__))
#define D41ColumnsLaunchC(g, s, ...) D41_G(D41Skl2_d41_columns_256, g, s, __VA_ARGS__)
#define D41IndexPackLaunchC(g, s, ...) D41_G(D41Skl2_d41_index_pack_256, g, s, __VA_ARGS__)
#define D41IndexUnpackLaunchC(g, s, ...) D41_G(D41Skl2_d41_index_unpack_256, g, s, __VA_ARGS__)
#define D41MoeSendLaunchC(g, s, ...) D41_G(D41Skl2_d41_moe_send_256, g, s, __VA_ARGS__)
#define D41ActAssembleMxLaunchC(g, s, ...) D41_G(D41Skl2_d41_act_assemble_mx_256, g, s, __VA_ARGS__)
#define D41ActAssembleQdqLaunchC(g, s, ...) D41_G(D41Skl2_d41_act_assemble_qdq_256, g, s, __VA_ARGS__)
#define D41MoeSendVecLaunchC(g, s, ...) D41_G(D41Skl2_d41_moe_send_vec_256, g, s, __VA_ARGS__)
#define D41ActAssembleQdqVecLaunchC(g, s, ...) D41_G(D41Skl2_d41_act_assemble_qdq_vec_256, g, s, __VA_ARGS__)
#define D41ActAssembleCodesLaunchC(g, s, ...) D41_G(D41Skl2_d41_act_assemble_codes_256, g, s, __VA_ARGS__)
#define D41SharedSendLaunchC(g, s, ...) D41_G(D41Skl2_d41_shared_send_256, g, s, __VA_ARGS__)
#define D41SharedDequantAllLaunchC(g, s, ...) D41_G(D41Skl2_d41_shared_dequant_all_256, g, s, __VA_ARGS__)
#define D41L2PrefetchLaunchC(g, s, ...) D41_G(D41Skl2_d41_l2_prefetch_64, g, s, __VA_ARGS__)
#define D41WaveRowIndicesLaunchC(g, s, ...) D41_G(D41Skl2_d41_wave_row_indices_256, g, s, __VA_ARGS__)
#define D41RmsNormQdqLaunchC(g, sh, s, ...) D41_GSH(D41Skl2_d41_rms_norm_qdq_256, g, sh, s, __VA_ARGS__)
#define D41QKvNormRopeQdqLaunchC(g, sh, s, ...) D41_GSH(D41Skl2_d41_qkv_norm_rope_qdq_256, g, sh, s, __VA_ARGS__)
#define D41SharedDequantLaunchC(g, s, ...) D41_G(D41Skl2_d41_shared_dequant_256, g, s, __VA_ARGS__)
#define D41FfnPackLaunchC(g, s, ...) D41_G(D41Skl2_d41_ffn_pack_256, g, s, __VA_ARGS__)
#define D41FfnUnpackLaunchC(g, s, ...) D41_G(D41Skl2_d41_ffn_unpack_256, g, s, __VA_ARGS__)
#define D41ExchangeCountsLaunchC(r, g, s, re, rw, fi, tk, ow, bk, c) D41_GR4(r, D41Skl2_d41_exchange_counts_r4_e384, D41Skl2_d41_exchange_counts_r16_e384, g, s, re, rw, fi, tk, ow, bk, (uint8_t *)(c))
#define D41ExchangeTotalsLaunchC(r, g, s, ...) D41_GR4(r, D41Skl2_d41_exchange_totals_r4_e384, D41Skl2_d41_exchange_totals_r16_e384, g, s, __VA_ARGS__)
#define D41ExchangeSlotsLaunchC(r, cp, g, s, ...) D41_GR4(r, D41Skl2_d41_exchange_slots_r4_e384, D41Skl2_d41_exchange_slots_r16_e384, g, s, __VA_ARGS__, (cp))
#define D41RouteLocalLaunchC(g, s, ...) D41_G(D41Skl2_d41_route_local_256, g, s, __VA_ARGS__)
#define D41BalanceRouteLaunchC(r, l, hp, g, s, ...) D41_G(D41Skl2_d41_balance_route_256, g, s, __VA_ARGS__, (r), (l), (hp))
#define D41TopkBalanceRouteLaunchC(r, l, hp, dt, g, s, ...) D41_G(D41Skl2_d41_topk_balance_route_256, g, s, __VA_ARGS__, (r), (l), (hp), (dt))
#define D41HcMixNormLaunchC(mr, g, s, ...) ((mr) == 1u ? D41_G(D41Skl2_d41_hc_mix_norm_r1_128, g, s, __VA_ARGS__) : D41_G(D41Skl2_d41_hc_mix_norm_r8_128, g, s, __VA_ARGS__))
#define D41HcMixNormStagedLaunchC(mr, g, s, ...) ((mr) == 4u ? D41_G(D41Skl2_d41_hc_mix_norm_staged_r4_256, g, s, __VA_ARGS__) : (mr) == 8u ? D41_G(D41Skl2_d41_hc_mix_norm_staged_r8_256, g, s, __VA_ARGS__) : D41_G(D41Skl2_d41_hc_mix_norm_staged_r16_256, g, s, __VA_ARGS__))
#define D41HcMixNormKSplitLaunchC(mr, g, s, ...) ((mr) == 1u ? D41_G(D41Skl2_d41_hc_mix_norm_ksplit_r1_256, g, s, __VA_ARGS__) : (mr) == 4u ? D41_G(D41Skl2_d41_hc_mix_norm_ksplit_r4_256, g, s, __VA_ARGS__) : (mr) == 8u ? D41_G(D41Skl2_d41_hc_mix_norm_ksplit_r8_256, g, s, __VA_ARGS__) : D41_G(D41Skl2_d41_hc_mix_norm_ksplit_r16_256, g, s, __VA_ARGS__))
#define D41UnpackQCodesLaunchC(ql, g, s, ...) D41_G(D41Skl2_d41_unpack_q_codes_128, g, s, __VA_ARGS__, (ql))
#define D41MxGemmSmallLaunchC(tm, f32, g, s, act, as, w0, ws0, o0, d0, w1, ws1, o1, d1, ...) \
	((tm) == 32u ? ((f32) != 0u ? D41_G(D41Skl2_d41_mx_gemm_small_32x64_f32, g, s, act, as, w0, ws0, (uint8_t *)(o0), d0, w1, ws1, (uint8_t *)(o1), d1, __VA_ARGS__) : D41_G(D41Skl2_d41_mx_gemm_small_32x64_bf16, g, s, act, as, w0, ws0, (uint8_t *)(o0), d0, w1, ws1, (uint8_t *)(o1), d1, __VA_ARGS__)) \
	             : ((f32) != 0u ? D41_G(D41Skl2_d41_mx_gemm_small_16x32_f32, g, s, act, as, w0, ws0, (uint8_t *)(o0), d0, w1, ws1, (uint8_t *)(o1), d1, __VA_ARGS__) : D41_G(D41Skl2_d41_mx_gemm_small_16x32_bf16, g, s, act, as, w0, ws0, (uint8_t *)(o0), d0, w1, ws1, (uint8_t *)(o1), d1, __VA_ARGS__)))
#define D41ExchangePackLaunchC(g, s, ...) D41_G(D41Skl2_d41_exchange_pack_256, g, s, __VA_ARGS__)
#define D41ExchangeUnpackLaunchC(r, g, s, ...) D41_GR4(r, D41Skl2_d41_exchange_unpack_r4, D41Skl2_d41_exchange_unpack_r16, g, s, __VA_ARGS__)
#define D41RecordPlaceLaunchC(r, g, s, ...) D41_GR4(r, D41Skl2_d41_record_place_r4, D41Skl2_d41_record_place_r16, g, s, __VA_ARGS__)
#define D41ExchangeFinalizeLaunchC(r, g, s, ...) D41_GR4(r, D41Skl2_d41_exchange_finalize_r4, D41Skl2_d41_exchange_finalize_r16, g, s, __VA_ARGS__)
#define D41FinalizeMapLaunchC(r, g, s, ...) D41_GR4(r, D41Skl2_d41_finalize_map_r4, D41Skl2_d41_finalize_map_r16, g, s, __VA_ARGS__)
#define D41ShufflePackLaunchC(g, s, ...) D41_G(D41Skl2_d41_shuffle_pack_256, g, s, __VA_ARGS__)
#define D41ShuffleUnpackLaunchC(r, g, s, ...) D41_GR4(r, D41Skl2_d41_shuffle_unpack_r4, D41Skl2_d41_shuffle_unpack_r16, g, s, __VA_ARGS__)
#define D41ShuffleSumLaunchC(r, g, s, ...) D41_GR4(r, D41Skl2_d41_shuffle_sum_r4, D41Skl2_d41_shuffle_sum_r16, g, s, __VA_ARGS__)
#define D41ShuffleFinishLaunchC(g, s, ...) D41_G(D41Skl2_d41_shuffle_finish_256, g, s, __VA_ARGS__)
#define D41DirectFinishLaunchC(r, g, s, ...) D41_GR4(r, D41Skl2_d41_direct_finish_r4, D41Skl2_d41_direct_finish_r16, g, s, __VA_ARGS__)
#define D41WindowAssembleLaunchC(g, s, ...) D41_G(D41Skl2_d41_window_assemble_256, g, s, __VA_ARGS__)
#define D41TailPackLaunchC(g, s, ...) D41_G(D41Skl2_d41_tail_pack_256, g, s, __VA_ARGS__)
#define D41TailUnpackLaunchC(g, s, ...) D41_G(D41Skl2_d41_tail_unpack_256, g, s, __VA_ARGS__)
#define D41TailRowsPackLaunchC(g, s, ...) D41_G(D41Skl2_d41_tail_rows_pack_256, g, s, __VA_ARGS__)
#define D41TailRowsUnpackLaunchC(g, s, ...) D41_G(D41Skl2_d41_tail_rows_unpack_256, g, s, __VA_ARGS__)
#define D41EngramSlotsLaunchC(r, g, s, ...) D41_GR4(r, D41Skl2_d41_engram_slots_r4, D41Skl2_d41_engram_slots_r16, g, s, __VA_ARGS__)
#define D41EngramPackLaunchC(g, s, ...) D41_G(D41Skl2_d41_engram_pack_256, g, s, __VA_ARGS__)
#define D41EngramUnpackLaunchC(g, s, ...) D41_G(D41Skl2_d41_engram_unpack_256, g, s, __VA_ARGS__)
#define D41FinalizeSliceLaunchC(g, s, ...) D41_G(D41Skl2_d41_finalize_slice_256, g, s, __VA_ARGS__)
#define D41SliceGatherLaunchC(g, s, ...) D41_G(D41Skl2_d41_slice_gather_256, g, s, __VA_ARGS__)
#define D41ExpertActLaunchC(g, s, ...) D41_G(D41Skl2_d41_expert_act_256, g, s, __VA_ARGS__)
#define D41MoeFinalizeF32LaunchC(g, s, ...) D41_G(D41Skl2_d41_moe_finalize_f32_256, g, s, __VA_ARGS__)
#define D41MoeFinalizeF32ToBf16LaunchC(g, s, ...) D41_G(D41Skl2_d41_moe_finalize_f32_bf16_256, g, s, __VA_ARGS__)
#define D41SumSourcesF32LaunchC(g, s, ...) D41_G(D41Skl2_d41_sum_sources_f32_256, g, s, __VA_ARGS__)
#define D41SumGatheredLaunchC(g, s, ...) D41_G(D41Skl2_d41_sum_gathered_256, g, s, __VA_ARGS__)
#define D41PackIndexQueriesMxfp4LaunchC(g, s, ...) D41_G(D41Skl2_d41_pack_index_queries_mxfp4_256, g, s, __VA_ARGS__)
#define D41WholeBlockMaxLaunchC(g, s, ...) D41_G(D41Skl2_d41_whole_block_max_256, g, s, __VA_ARGS__)
#define D41WholeBlockApplyLaunchC(g, s, ...) D41_G(D41Skl2_d41_whole_block_apply_256, g, s, __VA_ARGS__)
#define D41WholeBlockMaskLaunchC(g, s, ...) D41_G(D41Skl2_d41_whole_block_mask_256, g, s, __VA_ARGS__)
#define D41TopkRoutePackedLaunchC(g, s, ...) D41_G(D41Skl2_d41_topk_route_packed_256, g, s, __VA_ARGS__)
#define D41FusedRouterBalanceLaunchC(r, l, hp, mr, g, s, ...) ((mr) == 1u ? D41_G(D41Skl2_d41_fused_router_balance_r1_256, g, s, __VA_ARGS__, (r), (l), (hp)) : (mr) == 4u ? D41_G(D41Skl2_d41_fused_router_balance_r4_256, g, s, __VA_ARGS__, (r), (l), (hp)) : (mr) == 8u ? D41_G(D41Skl2_d41_fused_router_balance_r8_256, g, s, __VA_ARGS__, (r), (l), (hp)) : D41_G(D41Skl2_d41_fused_router_balance_r12_256, g, s, __VA_ARGS__, (r), (l), (hp)))
#define D41FusedRouterPackedLaunchC(mr, g, s, ...) ((mr) == 1u ? D41_G(D41Skl2_d41_fused_router_packed_r1_256, g, s, __VA_ARGS__) : (mr) == 4u ? D41_G(D41Skl2_d41_fused_router_packed_r4_256, g, s, __VA_ARGS__) : D41_G(D41Skl2_d41_fused_router_packed_r8_256, g, s, __VA_ARGS__))
#define D41CompactActiveExpertsLaunchC(e, g, s, gro, ao, c) D41_G(D41Skl2_d41_compact_active_experts_256, g, s, gro, ao, (e), c)
#define D41MxGemmBatch16LaunchC(tn, g, s, ...) ((tn) == 8u ? D41_G(D41Skl2_d41_mx_gemm_batch16_n8, g, s, __VA_ARGS__) : D41_G(D41Skl2_d41_mx_gemm_batch16_n16, g, s, __VA_ARGS__))
#define D41SharedPartialsFusedLaunchC(mr, od, g, s, ...) ((mr) == 1u ? D41_G(D41Skl2_d41_shared_partials_r1_256, g, s, __VA_ARGS__, (od)) : D41_G(D41Skl2_d41_shared_partials_r8_256, g, s, __VA_ARGS__, (od)))
#define D41CellMxW2DirectLaunchC(wc, e, sl, it, od, g, s, w2, rb, ob, gro, ae, rt, rs) \
	((wc) == 1u ? D41_G(D41Skl2_d41_cell_mx_w2recv_c1s3, g, s, w2, (const uint8_t *)0, (const uint8_t *)0, rb, ob, gro, (const uint32_t *)0, ae, rt, rs, (const uint8_t *)0, 0u, e, sl, it, od) \
	            : D41_G(D41Skl2_d41_cell_mx_w2recv_c2s2, g, s, w2, (const uint8_t *)0, (const uint8_t *)0, rb, ob, gro, (const uint32_t *)0, ae, rt, rs, (const uint8_t *)0, 0u, e, sl, it, od))
#define D41CellMxSplitW13DirectLaunchC(wc, e, id, od, g, s, w13, bc, sa, ac, as, ob, gro, rst, ae, rt) \
	((wc) == 1u ? D41_G(D41Skl2_d41_cell_mx_w13_c1s3, g, s, w13, ac, as, (const uint16_t *)0, ob, gro, rst, ae, rt, (uint64_t)0u, bc, sa, e, 128u, id, od) \
	            : D41_G(D41Skl2_d41_cell_mx_w13_c2s2, g, s, w13, ac, as, (const uint16_t *)0, ob, gro, rst, ae, rt, (uint64_t)0u, bc, sa, e, 128u, id, od))
#define D41CellMxW13DirectLaunchC(wc, e, id, od, g, s, w13, ac, as, ob, gro, rst, ae, rt) \
	D41CellMxSplitW13DirectLaunchC(wc, e, id, od, g, s, w13, (const uint8_t *)0, 0u, ac, as, ob, gro, rst, ae, rt)
#define D41CellMxSplitW2DirectLaunchC(e, id, od, g, s, w2, bc, sa, ac, as, ob, gro, ae, rt) \
	D41_G(D41Skl2_d41_cell_mx_w2act_c1s3, g, s, w2, ac, as, (const uint16_t *)0, ob, gro, (const uint32_t *)0, ae, rt, (uint64_t)0u, bc, sa, e, 128u, id, od)
#define D41CellFp4GemvLaunchC(e, id, od, mr, sl, cpb, g, s, ...) \
	((cpb) == 4u ? ((mr) == 0u ? D41_G(D41Skl2_d41_cell_fp4_gemv_c4_m0, g, s, __VA_ARGS__, e, id, od, sl) : D41_G(D41Skl2_d41_cell_fp4_gemv_c4_m1, g, s, __VA_ARGS__, e, id, od, sl)) \
	             : ((mr) == 0u ? D41_G(D41Skl2_d41_cell_fp4_gemv_c8_m0, g, s, __VA_ARGS__, e, id, od, sl) : D41_G(D41Skl2_d41_cell_fp4_gemv_c8_m1, g, s, __VA_ARGS__, e, id, od, sl)))

static inline SparkGpuError D41CompressedPathMoveLaunchC(uint32_t ps, uint32_t sb, D41Grid g, SparkGpuStream s, LmKvShardView v, const uint32_t *seq, const uint32_t *pos, const uint32_t *pr, const uint32_t *pc, const uint32_t *sl, uint32_t r, uint32_t el)
{ return D41_G(D41Skl2_d41_compressed_path_move_256, g, s, &v, seq, pos, pr, pc, sl, r, el, ps, sb); }

static inline SparkGpuError D41TreeNgramHashLaunchC(D41Grid g, SparkGpuStream s, const uint32_t *t, const int32_t *tm, const uint32_t *pos, const uint32_t *pr, const uint32_t *rs, const int32_t *h, uint32_t hs, const int64_t *m, const int64_t *p, const int64_t *o, int64_t *ids, uint32_t rows, uint32_t ord, uint32_t hds, int32_t pad)
{ return D41_G(D41Skl2_d41_tree_ngram_hash_64, g, s, t, tm, pos, pr, rs, h, hs, m, p, o, ids, rows, ord, hds, (uint32_t)pad); }

static inline SparkGpuError D41NgramHashLaunchC(D41Grid g, SparkGpuStream s, const uint32_t *t, const int32_t *tm, const uint32_t *pos, const uint32_t *rl, const uint32_t *ro, const uint32_t *srb, const uint32_t *sri, const uint32_t *rs, const int32_t *h, uint32_t hs, const int64_t *m, const int64_t *p, const int64_t *o, int64_t *ids, uint32_t rows, uint32_t ord, uint32_t hds, int32_t pad, int32_t bt, uint32_t bf)
{ return D41_G(D41Skl2_ngram_hash_64, g, s, t, tm, pos, rl, ro, srb, sri, rs, h, hs, m, p, o, ids, rows, ord, hds, (uint32_t)pad, (uint32_t)bt, bf); }

static inline SparkGpuError D41StoreCompressedLaunchC(uint32_t ps, uint32_t sb, D41Grid g, SparkGpuStream s, LmKvShardView v, const uint16_t *lat, const uint16_t *ik, const uint32_t *er, const uint32_t *seq, uint32_t iw)
{ return D41_G(D41Skl2_d41_store_compressed_256, g, s, &v, lat, ik, er, seq, iw, ps, sb); }

static inline SparkGpuError D41CompressFinishStoreLaunchC(uint32_t ps, uint32_t sb, D41Grid g, SparkGpuStream s, LmKvShardView v, const uint16_t *lat, const uint16_t *ik, const uint16_t *kn, const uint32_t *pos, int32_t sh, const float *fq, const uint32_t *er, const uint32_t *seq, uint32_t iw, float eps)
{ return D41_G(D41Skl2_d41_compress_finish_store_256, g, s, &v, lat, ik, kn, pos, sh, fq, er, seq, iw, eps, ps, sb); }

static inline SparkGpuError D41PackIndexKeysMxfp4LaunchC(uint32_t ps, uint32_t sb, D41Grid g, SparkGpuStream s, LmKvShardView v, const uint32_t *seq, const uint32_t *len, uint32_t st, uint32_t *oc, uint32_t *os)
{ return D41_G(D41Skl2_d41_pack_index_keys_mxfp4_256, g, s, &v, seq, len, st, oc, os, ps, sb); }

static inline SparkGpuError D41IndexScoreMxfp4LaunchC(uint32_t r16, D41Grid g, SparkGpuStream s, const uint32_t *qc, const uint32_t *qs, const uint16_t *hw, const uint32_t *kc, const uint32_t *ks, SparkKvShard sh, const uint32_t *seq, const uint32_t *len, const uint32_t *rb, const uint8_t *bm, uint32_t bs, uint32_t rows, uint32_t ss, float *sc, uint32_t dl)
{ return r16 != 0u ? D41_G(D41Skl2_d41_index_score_mxfp4_bf16, g, s, qc, qs, hw, kc, ks, &sh, seq, len, rb, bm, bs, rows, ss, sc, dl) : D41_G(D41Skl2_d41_index_score_mxfp4_f32, g, s, qc, qs, hw, kc, ks, &sh, seq, len, rb, bm, bs, rows, ss, sc, dl); }

static inline SparkGpuError D41IndexScoreDirectLaunchC(uint32_t ps, uint32_t sb, D41Grid g, SparkGpuStream s, const uint16_t *iq, const uint16_t *hw, LmKvShardView iv, const uint32_t *seq, const uint32_t *cl, const uint32_t *rp, const uint8_t *bm, uint32_t bs, uint32_t rows, uint32_t ss, float qk, float *sc, const uint32_t *fp, const uint32_t *so, uint32_t dl)
{ return D41_G(D41Skl2_d41_index_score_direct_256, g, s, iq, hw, &iv, seq, cl, rp, bm, bs, rows, ss, qk, sc, fp, so, dl, ps, sb); }

static inline SparkGpuError D41InitRecords(float *records, uint64_t destination_stride, uint32_t rows, uint32_t heads_per_destination, uint32_t destinations, SparkGpuStream stream)
{
	const uint32_t span = rows * heads_per_destination * D41K_RECORD, blocks = (span + D41K_THREADS - 1u) / D41K_THREADS;
	return D41Skl2_d41_init_records_256(blocks < 1024u ? (blocks == 0u ? 1u : blocks) : 1024u, 1u, 1u, 0u, 1u, stream, records, destination_stride, span, destinations);
}

static inline uint32_t D41ShuffleLive(uint32_t source, uint32_t rows, uint32_t own)
{ const uint32_t first = source * own; return first < rows ? (rows - first < own ? rows - first : own) : 0u; }

static inline uint32_t D41ShuffleCount(uint32_t source, uint32_t target, uint32_t rows, uint32_t own, uint32_t ranks)
{ const uint32_t live = D41ShuffleLive(source, rows, own), off = (target + ranks - (source * own) % ranks) % ranks; return live > off ? (live - off - 1u) / ranks + 1u : 0u; }

static inline uint32_t D41TailSpan(uint32_t source, uint32_t target, uint32_t rows, uint32_t source_first, uint32_t own, uint32_t first, uint32_t tail_own, uint32_t *low)
{
	const uint32_t tr = rows - first, sr = rows - source_first;
	const uint32_t sb = source_first + (source * own < sr ? source * own : sr);
	const uint32_t se = source_first + ((source + 1u) * own < sr ? (source + 1u) * own : sr);
	const uint32_t tb = first + (target * tail_own < tr ? target * tail_own : tr);
	const uint32_t te = first + ((target + 1u) * tail_own < tr ? (target + 1u) * tail_own : tr);
	const uint32_t b = sb > tb ? sb : tb, e = se < te ? se : te;
	*low = b;
	return e > b ? e - b : 0u;
}

static inline void D41SharedPart(uint32_t part, uint32_t parts, uint32_t granules, uint32_t granule, uint32_t *first, uint32_t *width)
{
	const uint32_t base = granules / parts, extra = granules % parts;
	*first = (part * base + (part < extra ? part : extra)) * granule;
	*width = (base + (part < extra ? 1u : 0u)) * granule;
}

static inline uint32_t D41BackupPlanForC(uint32_t ranks, uint32_t experts, uint32_t local, uint32_t copies,
	const uint32_t *base_pair, const uint32_t *routes, const uint16_t *sole, const uint8_t *owner,
	const uint8_t *backup, const uint16_t *expert_at, uint32_t limit, uint16_t *quota, uint32_t *pair)
{
	uint64_t load[D41K_MAX_RANKS], ceiling = 0u;
	uint32_t avail[D41K_MAX_EXPERTS], left[D41K_MAX_RANKS * D41K_MAX_EXPERTS], moved[D41K_MAX_COPIES][D41K_MAX_EXPERTS], any = 0u;
	uint8_t paid[D41K_MAX_COPIES][D41K_MAX_EXPERTS];
	const size_t pair_bytes = (size_t)ranks * ranks * sizeof(uint32_t), quota_bytes = (size_t)copies * ranks * experts * sizeof(uint16_t);
	if ( ranks > D41K_MAX_RANKS || experts > D41K_MAX_EXPERTS || copies > D41K_MAX_COPIES ) return 0u;
	memset(load, 0, sizeof(load)); memcpy(pair, base_pair, pair_bytes); memset(quota, 0, quota_bytes);
	memset(moved, 0, sizeof(moved)); memset(paid, 0, sizeof(paid));
	for ( uint32_t e = 0u; e < experts; ++e )
	{
		uint32_t total = 0u, usable = 0u;
		for ( uint32_t t = 0u; t < ranks; ++t ) { total += sole[t * experts + e]; left[t * experts + e] = sole[t * experts + e]; }
		for ( uint32_t c = 0u; c < copies; ++c ) usable |= backup[c * experts + e] < ranks && backup[c * experts + e] != owner[e] ? 1u : 0u;
		avail[e] = usable != 0u ? total : 0u;
		if ( routes[e] != 0u ) load[owner[e]] += D41K_BACKUP_EXPERT_ROUTES + routes[e];
	}
	for ( uint32_t round = 0u; round < D41K_BACKUP_ROUNDS * copies; ++round )
	{
		uint32_t busiest = 0u, best = experts, best_copy = 0u;
		for ( uint32_t r = 1u; r < ranks; ++r ) busiest = load[r] > load[busiest] ? r : busiest;
		for ( uint32_t p = 0u; p < local; ++p )
		{
			const uint32_t e = expert_at[busiest * local + p];
			for ( uint32_t c = 0u; c < copies && e < experts && avail[e] != 0u; ++c )
			{
				const uint32_t t = backup[c * experts + e];
				if ( t >= ranks || t == owner[e] ) continue;
				if ( best == experts || load[t] < load[backup[best_copy * experts + best]] || (load[t] == load[backup[best_copy * experts + best]] && avail[e] > avail[best]) )
					{ best = e; best_copy = c; }
			}
		}
		if ( best == experts ) break;
		const uint32_t t = backup[best_copy * experts + best];
		const uint64_t extra = paid[best_copy][best] != 0u ? 0u : D41K_BACKUP_EXPERT_ROUTES, other = load[t] + extra;
		const uint64_t half = load[busiest] > other ? (load[busiest] - other) / 2u : 0u;
		const uint32_t take = half < avail[best] ? (uint32_t)half : avail[best];
		if ( take == 0u ) break;
		load[busiest] -= take; load[t] += take + extra; paid[best_copy][best] = 1u; avail[best] -= take; moved[best_copy][best] += take; any = 1u;
	}
	for ( uint32_t c = 0u; c < copies && any != 0u; ++c )
		for ( uint32_t e = 0u; e < experts; ++e )
		{
			uint32_t given = 0u, rem = 0u;
			uint16_t *share = quota + (uint64_t)c * ranks * experts;
			if ( moved[c][e] == 0u ) continue;
			for ( uint32_t t = 0u; t < ranks; ++t ) rem += left[t * experts + e];
			for ( uint32_t t = 0u; t < ranks; ++t ) { const uint32_t part = (uint32_t)((uint64_t)moved[c][e] * left[t * experts + e] / rem); share[t * experts + e] = (uint16_t)part; given += part; }
			for ( uint32_t t = 0u; given < moved[c][e]; t = (t + 1u) % ranks ) if ( share[t * experts + e] < left[t * experts + e] ) { share[t * experts + e]++; given++; }
			for ( uint32_t t = 0u; t < ranks; ++t ) { left[t * experts + e] -= share[t * experts + e]; pair[t * ranks + owner[e]] -= share[t * experts + e]; pair[t * ranks + backup[c * experts + e]] += share[t * experts + e]; }
		}
	for ( uint32_t r = 0u; r < ranks; ++r ) ceiling = load[r] > ceiling ? load[r] : ceiling;
	ceiling += D41K_BACKUP_PAIR_SLACK;
	for ( ;; )
	{
		uint32_t top = 0u, from = 0u, to = 0u, best = experts, best_copy = 0u;
		for ( uint32_t i = 0u; i < ranks * ranks; ++i ) if ( pair[i] > top ) { top = pair[i]; from = i / ranks; to = i % ranks; }
		for ( uint32_t p = 0u; p < local; ++p )
		{
			const uint32_t e = expert_at[to * local + p];
			if ( e >= experts || left[from * experts + e] == 0u ) continue;
			for ( uint32_t c = 0u; c < copies; ++c )
			{
				const uint32_t t = backup[c * experts + e];
				if ( t >= ranks || t == owner[e] || pair[from * ranks + t] + 1u >= top || load[t] + 1u + (paid[c][e] != 0u ? 0u : D41K_BACKUP_EXPERT_ROUTES) > ceiling ) continue;
				if ( best == experts || pair[from * ranks + t] < pair[from * ranks + backup[best_copy * experts + best]] ) { best = e; best_copy = c; }
			}
		}
		if ( best == experts ) break;
		const uint32_t t = backup[best_copy * experts + best];
		quota[((uint64_t)best_copy * ranks + from) * experts + best]++; left[from * experts + best]--;
		pair[from * ranks + to]--; pair[from * ranks + t]++;
		load[to] -= 1u; load[t] += 1u + (paid[best_copy][best] != 0u ? 0u : D41K_BACKUP_EXPERT_ROUTES); paid[best_copy][best] = 1u; any = 1u;
	}
	for ( uint32_t i = 0u; i < ranks * ranks && any != 0u; ++i )
		if ( pair[i] > limit ) { memcpy(pair, base_pair, pair_bytes); memset(quota, 0, quota_bytes); return 0u; }
	return any;
}

static inline SparkGpuError D41TopkExactLaunchC(const float *scores, uint32_t rows, uint32_t n, uint32_t k, uint32_t *out_indices,
	SparkGpuStream stream, const uint32_t *seq, const uint32_t *len, const uint32_t *bound, uint32_t dense_limit,
	uint32_t pool_stride, float *topk_values, uint32_t *topk_positions, uint64_t topk_entries)
{
	if ( rows == 0u ) return SPARK_GPU_SUCCESS;
	if ( rows <= 16u && n > 4096u && topk_values != 0 && topk_positions != 0 )
	{
		const uint32_t chunk = (uint64_t)rows * ((n + 4095u) / 4096u) * k <= topk_entries ? 4096u : (uint64_t)rows * ((n + 8191u) / 8192u) * k <= topk_entries ? 8192u : 0u;
		if ( chunk != 0u )
		{
			const uint32_t chunks = (n + chunk - 1u) / chunk;
			const SparkGpuError status = D41Skl2_d41_topk_exact_chunk_reg_256(chunks, rows, 1u, 0u, 1u, stream, scores, topk_values, topk_positions, n, k, chunk, chunks, (uint32_t *)0, seq, len, bound, dense_limit, pool_stride);
			if ( status != SPARK_GPU_SUCCESS ) return status;
			return D41Skl2_d41_topk_exact_gather_reg_256(rows, 1u, 1u, 0u, 1u, stream, scores, topk_values, topk_positions, n, k, chunk, chunks, out_indices, seq, len, bound, dense_limit, pool_stride);
		}
	}
	return D41Skl2_d41_topk_exact_fast_256(rows, 1u, 1u, 0u, 1u, stream, scores, (const float *)0, (const uint32_t *)0, n, k, 0u, 0u, out_indices, seq, len, bound, dense_limit, pool_stride);
}

typedef struct D41MxBatchDesc
{
	const uint8_t *act[4], *act_scale[4], *w[4], *ws[4];
	uint16_t *out[4];
	uint32_t in_dim[4], out_dim[4], out_stride[4], out_col[4], tile_end[4];
	const uint32_t *skip_seq, *skip_len, *skip_bound;
	uint32_t skip_max, skip_grp;
} D41MxBatchDesc;

D41_STATIC_ASSERT(sizeof(D41MxBatchDesc) == 272u && alignof(D41MxBatchDesc) == 8u, "d41 mx batch desc layout");

typedef struct D41SharedPartialsDesc { const uint8_t *w[4], *ws[4]; uint16_t *out[4]; uint32_t width[4]; } D41SharedPartialsDesc;

typedef struct D41MxGemmDesc
{
	const uint8_t *activation[D41_MX_MAX_GROUPS], *activation_scale[D41_MX_MAX_GROUPS], *weight[D41_MX_MAX_GROUPS], *weight_scale[D41_MX_MAX_GROUPS];
	uint32_t output_column_offset[D41_MX_MAX_GROUPS], count, pad;
} D41MxGemmDesc;

D41_STATIC_ASSERT(sizeof(D41MxGemmDesc) == 296u && alignof(D41MxGemmDesc) == 8u, "d41 mx gemm desc layout");

typedef struct D41CellMxCodes
{
	const uint8_t *codes, *scales;
	uint64_t code_stride, scale_stride;
	const uint32_t *output_rows;
	uint16_t *mapped_output;
} D41CellMxCodes;

static inline uint64_t D41CellPackBytes(uint32_t groups, uint32_t out_dim, uint32_t in_dim)
{ return (uint64_t)groups * (in_dim / 32u) * (out_dim / 16u) * 17u * 16u; }

static inline int32_t D41CellPackMxfp4(const void *payload, const void *scales, void *cells, uint32_t groups, uint32_t out_dim, uint32_t in_dim, SparkGpuStream stream)
{
	if ( payload == 0 || scales == 0 || cells == 0 || groups == 0u || out_dim == 0u || in_dim == 0u || (out_dim % 16u) != 0u || (in_dim % 32u) != 0u || (((uintptr_t)cells) & 15u) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	const uint64_t chunks = D41CellPackBytes(groups, out_dim, in_dim) / 16u;
	return D41Skl2_d41_cell_pack_mxfp4_256((uint32_t)((chunks + 255u) / 256u), 1u, 1u, 0u, 1u, stream, (const uint8_t *)payload, (const uint8_t *)scales, (uint8_t *)cells, out_dim, in_dim, (uint32_t)chunks) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t D41MxQuantize(const uint16_t *source, uint8_t *codes, uint8_t *scales, uint64_t elements, SparkGpuStream stream)
{
	if ( source == 0 || codes == 0 || scales == 0 || elements == 0u || (elements % D41_MX_BLOCK) != 0u || (((uintptr_t)source) & 15u) != 0u || (((uintptr_t)codes) & 7u) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	const uint64_t octets = elements / 8u, blocks = (octets + 255u) / 256u;
	return D41Skl2_d41_mx_quantize_rows_256((uint32_t)(blocks < D41_MX_QUANTIZE_GRID ? blocks : D41_MX_QUANTIZE_GRID), 1u, 1u, 0u, 1u, stream, source, codes, scales, 1u, (uint32_t)octets, 0u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t D41MxQuantizeRows(const uint16_t *source, uint64_t row_stride, uint8_t *codes, uint8_t *scales, uint32_t rows, uint32_t width, SparkGpuStream stream)
{
	if ( source == 0 || codes == 0 || scales == 0 || rows == 0u || width == 0u || (width % D41_MX_BLOCK) != 0u || row_stride < width || (row_stride % 8u) != 0u || (((uintptr_t)source) & 15u) != 0u || (((uintptr_t)codes) & 7u) != 0u )
		return LM_LAUNCH_ERR_SHAPE;
	if ( row_stride == width ) return D41MxQuantize(source, codes, scales, (uint64_t)rows * width, stream);
	const uint32_t row_octets = width / 8u;
	return D41Skl2_d41_mx_quantize_rows_256((row_octets + 255u) / 256u, LmLaunchGridRows(rows), 1u, 0u, 1u, stream, source, codes, scales, rows, row_octets, (uint32_t)(row_stride * 2u)) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t D41MxGemmValidate(const uint8_t *act, const uint8_t *act_s, const uint8_t *w, const uint8_t *ws, uint16_t *out,
	uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t out_stride, uint32_t out_col, uint32_t sms)
{
	if ( act == 0 || act_s == 0 || w == 0 || ws == 0 || out == 0 || sms == 0u || rows == 0u || in_dim == 0u || (in_dim % D41_MX_TILE_K) != 0u ||
		out_dim == 0u || ((out_dim | out_col | out_stride) & 1u) != 0u || out_stride < out_col + out_dim ||
		((((uintptr_t)act | (uintptr_t)w) & 15u) != 0u) || ((((uintptr_t)act_s | (uintptr_t)ws | (uintptr_t)out) & 3u) != 0u) )
		return LM_LAUNCH_ERR_SHAPE;
	return LM_LAUNCH_OK;
}

static inline int32_t D41MxGemmLaunchTile(uint32_t id, uint32_t tile_m, uint32_t tile_n, const D41MxGemmDesc *desc,
	uint16_t *out, uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t out_stride, uint32_t grid_cap, SparkGpuStream stream)
{
	const uint64_t tiles = (uint64_t)((rows + tile_m - 1u) / tile_m) * ((out_dim + tile_n - 1u) / tile_n) * desc->count;
	const uint32_t gx = (uint32_t)(tiles < grid_cap ? tiles : grid_cap);
	const size_t sh = (size_t)(3u * ((tile_m + tile_n) * 132u));
	SparkGpuError err;
	switch ( id )
	{
	case D41SKL2_d41_mx_gemm_dense_16x32: err = D41Skl2_d41_mx_gemm_dense_16x32(gx, 1u, 1u, sh, 1u, stream, desc, out, rows, in_dim, out_dim, out_stride); break;
	case D41SKL2_d41_mx_gemm_dense_16x64: err = D41Skl2_d41_mx_gemm_dense_16x64(gx, 1u, 1u, sh, 1u, stream, desc, out, rows, in_dim, out_dim, out_stride); break;
	case D41SKL2_d41_mx_gemm_dense_32x32: err = D41Skl2_d41_mx_gemm_dense_32x32(gx, 1u, 1u, sh, 1u, stream, desc, out, rows, in_dim, out_dim, out_stride); break;
	case D41SKL2_d41_mx_gemm_dense_32x64: err = D41Skl2_d41_mx_gemm_dense_32x64(gx, 1u, 1u, sh, 1u, stream, desc, out, rows, in_dim, out_dim, out_stride); break;
	case D41SKL2_d41_mx_gemm_dense_64x64: err = D41Skl2_d41_mx_gemm_dense_64x64(gx, 1u, 1u, sh, 1u, stream, desc, out, rows, in_dim, out_dim, out_stride); break;
	case D41SKL2_d41_mx_gemm_dense_64x128: err = D41Skl2_d41_mx_gemm_dense_64x128(gx, 1u, 1u, sh, 1u, stream, desc, out, rows, in_dim, out_dim, out_stride); break;
	default: err = D41Skl2_d41_mx_gemm_dense_128x128(gx, 1u, 1u, sh, 1u, stream, desc, out, rows, in_dim, out_dim, out_stride); break;
	}
	return err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t D41MxGemmDispatch(const D41MxGemmDesc *desc, uint16_t *out, uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t out_stride, uint32_t sms, uint32_t grid, SparkGpuStream stream)
{
	const uint64_t n128 = (uint64_t)((out_dim + 127u) / 128u) * desc->count, n64 = (uint64_t)((out_dim + 63u) / 64u) * desc->count, t128 = (uint64_t)((rows + 127u) / 128u) * n128;
	uint32_t id = D41SKL2_d41_mx_gemm_dense_64x64, tm = 64u, tn = 64u;
	if ( rows <= 16u ) { tm = 16u; tn = n64 < 2u * sms ? 32u : 64u; id = n64 < 2u * sms ? D41SKL2_d41_mx_gemm_dense_16x32 : D41SKL2_d41_mx_gemm_dense_16x64; }
	else if ( rows <= 32u ) { tm = 32u; tn = n64 < 2u * sms ? 32u : 64u; id = n64 < 2u * sms ? D41SKL2_d41_mx_gemm_dense_32x32 : D41SKL2_d41_mx_gemm_dense_32x64; }
	else if ( t128 >= 2u * sms && (t128 >= 4u * sms || (t128 % sms) == 0u) ) { tm = 128u; tn = 128u; id = D41SKL2_d41_mx_gemm_dense_128x128; }
	else if ( (uint64_t)((rows + 63u) / 64u) * n128 >= 2u * sms ) { tm = 64u; tn = 128u; id = D41SKL2_d41_mx_gemm_dense_64x128; }
	else if ( (uint64_t)((rows + 63u) / 64u) * n64 < sms && rows <= 64u ) { tm = 32u; tn = 32u; id = D41SKL2_d41_mx_gemm_dense_32x32; }
	return D41MxGemmLaunchTile(id, tm, tn, desc, out, rows, in_dim, out_dim, out_stride, grid, stream);
}

static inline int32_t D41MxGemmDenseGrid(const uint8_t *act, const uint8_t *act_s, const uint8_t *w, const uint8_t *ws, uint16_t *out,
	uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t out_stride, uint32_t out_col, uint32_t sms, uint32_t grid_limit, SparkGpuStream stream)
{
	const uint32_t stride = out_stride != 0u ? out_stride : out_dim;
	const int32_t status = D41MxGemmValidate(act, act_s, w, ws, out, rows, in_dim, out_dim, stride, out_col, sms);
	D41MxGemmDesc desc;
	if ( status != LM_LAUNCH_OK || grid_limit == 0u ) return status != LM_LAUNCH_OK ? status : LM_LAUNCH_ERR_SHAPE;
	memset(&desc, 0, sizeof(desc));
	desc.activation[0] = act; desc.activation_scale[0] = act_s; desc.weight[0] = w; desc.weight_scale[0] = ws;
	desc.output_column_offset[0] = out_col; desc.count = 1u;
	return D41MxGemmDispatch(&desc, out, rows, in_dim, out_dim, stride, sms, grid_limit < sms ? grid_limit : UINT32_MAX, stream);
}

static inline int32_t D41MxGemmDense(const uint8_t *act, const uint8_t *act_s, const uint8_t *w, const uint8_t *ws, uint16_t *out,
	uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t out_stride, uint32_t out_col, uint32_t sms, SparkGpuStream stream)
{ return D41MxGemmDenseGrid(act, act_s, w, ws, out, rows, in_dim, out_dim, out_stride, out_col, sms, sms, stream); }

static inline int32_t D41MxGemmGrouped(const uint8_t *const *act, const uint8_t *const *act_s, const uint8_t *const *w, const uint8_t *const *ws,
	const uint32_t *out_col, uint32_t count, uint16_t *out, uint32_t rows, uint32_t in_dim, uint32_t out_dim, uint32_t out_stride, uint32_t sms, SparkGpuStream stream)
{
	const uint32_t stride = out_stride != 0u ? out_stride : out_dim;
	D41MxGemmDesc desc;
	if ( count == 0u || count > D41_MX_MAX_GROUPS || act == 0 || act_s == 0 || w == 0 || ws == 0 || out_col == 0 ) return LM_LAUNCH_ERR_SHAPE;
	memset(&desc, 0, sizeof(desc));
	for ( uint32_t m = 0u; m < count; ++m )
	{
		const int32_t st = D41MxGemmValidate(act[m], act_s[m], w[m], ws[m], out, rows, in_dim, out_dim, stride, out_col[m], sms);
		if ( st != LM_LAUNCH_OK ) return st;
		desc.activation[m] = act[m]; desc.activation_scale[m] = act_s[m]; desc.weight[m] = w[m]; desc.weight_scale[m] = ws[m]; desc.output_column_offset[m] = out_col[m];
	}
	desc.count = count;
	return D41MxGemmDispatch(&desc, out, rows, in_dim, out_dim, stride, sms, UINT32_MAX, stream);
}

static inline D41CellMxCodes D41CellMxPacked(const uint8_t *codes, const uint8_t *code_scales, uint32_t input_dimension)
{ D41CellMxCodes mx = { codes, code_scales, input_dimension, input_dimension / 32u, 0, 0 }; return mx; }

static inline int32_t D41CellMxExpertsSplitC(const void *weight, const void *upper, uint32_t split, const D41CellMxCodes *mx,
	uint16_t *output_bf16, const uint32_t *group_row_offset, const uint32_t *route_source_token, uint32_t groups, uint32_t packed_rows,
	uint32_t activation_packed, uint32_t input_dimension, uint32_t output_dimension, SparkGpuStream stream)
{
	if ( weight == 0 || (((uintptr_t)weight) & 15u) != 0u || mx == 0 || mx->codes == 0 || mx->scales == 0 || (((uintptr_t)mx->codes) & 15u) != 0u ||
		(((uintptr_t)mx->scales) & 3u) != 0u || output_bf16 == 0 || group_row_offset == 0 ||
		(activation_packed == 0u && route_source_token == 0) || groups == 0u || packed_rows == 0u || input_dimension == 0u ||
		(input_dimension % 128u) != 0u || output_dimension == 0u || (output_dimension % 32u) != 0u || mx->code_stride < input_dimension ||
		(mx->code_stride % 16u) != 0u || mx->scale_stride < input_dimension / 32u || (mx->scale_stride % 4u) != 0u ||
		(mx->output_rows != 0 && mx->mapped_output == 0) ||
		(upper != 0 && ((((uintptr_t)upper) & 15u) != 0u || split == 0u || split >= groups)) )
		return LM_LAUNCH_ERR_SHAPE;
	const uint32_t cells = output_dimension / 16u, k_tiles = input_dimension / 32u, up_split = upper != 0 ? split : 0u;
	const uint64_t wide_blocks = (uint64_t)groups * (cells / 16u);
	uint32_t id, gx;
	size_t sh;
	if ( (cells % 16u) == 0u && ((uint64_t)packed_rows <= (uint64_t)groups * 4u || ((uint64_t)packed_rows <= (uint64_t)groups * 20u && wide_blocks >= 48u)) )
	{
		const uint32_t small = (uint64_t)packed_rows <= (uint64_t)groups * 16u ? 1u : 0u;
		id = small != 0u ? D41SKL2_d41_cell_mx_exp_wide_c1 : D41SKL2_d41_cell_mx_exp_wide_c2;
		gx = (uint32_t)wide_blocks; sh = small != 0u ? 58496u : 64768u;
	}
	else
	{
		const uint32_t tile_m = (uint64_t)packed_rows <= (uint64_t)groups * 32u ? 32u : ((uint64_t)packed_rows <= (uint64_t)groups * 64u ? 64u : 128u);
		uint64_t slots = ((uint64_t)packed_rows + (uint64_t)groups * tile_m - 1u) / ((uint64_t)groups * tile_m);
		if ( k_tiles >= 32u && tile_m == 128u && (uint64_t)packed_rows >= (uint64_t)groups * (slots * 128u - 64u) ) slots++;
		slots = k_tiles < 32u ? 1u : (slots < 8u ? slots : 8u);
		gx = (uint32_t)((uint64_t)groups * slots * ((cells / 2u + 3u) / 4u));
		id = tile_m == 32u ? D41SKL2_d41_cell_mx_exp_c1 : (tile_m == 64u ? D41SKL2_d41_cell_mx_exp_c2 : D41SKL2_d41_cell_mx_exp_c4);
		sh = tile_m == 32u ? 38656u : (tile_m == 64u ? 51200u : 76288u);
	}
	const SparkGpuArg ga[16] = {
		SparkGpuArgP(weight), SparkGpuArgP(upper), SparkGpuArgU32(up_split), SparkGpuArgP(mx->codes), SparkGpuArgP(mx->scales),
		SparkGpuArgU32((uint32_t)mx->code_stride), SparkGpuArgU32((uint32_t)mx->scale_stride), SparkGpuArgP(output_bf16),
		SparkGpuArgP(mx->output_rows), SparkGpuArgP(mx->mapped_output), SparkGpuArgP(group_row_offset), SparkGpuArgP(route_source_token),
		SparkGpuArgU32(groups), SparkGpuArgU32(activation_packed), SparkGpuArgU32(input_dimension), SparkGpuArgU32(output_dimension)
	};
	return D41Skl2LaunchArgs(id, gx, 1u, 1u, 256u, 1u, sh, stream, ga, 16u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline int32_t D41CellMxExperts(const void *w, const uint8_t *c, const uint8_t *cs, uint16_t *ob, const uint32_t *gro, const uint32_t *rst,
	uint32_t g, uint32_t pr, uint32_t ap, uint32_t id, uint32_t od, SparkGpuStream s)
{ const D41CellMxCodes mx = D41CellMxPacked(c, cs, id); return D41CellMxExpertsSplitC(w, 0, 0u, &mx, ob, gro, rst, g, pr, ap, id, od, s); }

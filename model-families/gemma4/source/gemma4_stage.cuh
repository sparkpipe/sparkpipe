#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "runtime/launch.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weight_codec.h"
#include "inference/runner/stage_model_cuda.cuh"
#include "inference/kernels/attn.cuh"
#include "inference/kernels/dense_rows.cuh"
#include "inference/kernels/dependent_launch.cuh"
#include "inference/kernels/gqa_shard.cuh"
#include "inference/kernels/kv.cuh"
#include "inference/kernels/kv_shard.cuh"
#include "inference/kernels/moe_experts.cuh"
#include "inference/kernels/moe_local.cuh"
#include "inference/kernels/norm.cuh"
#include "inference/kernels/project.cuh"
#include "inference/kernels/route.cuh"
#include "inference/kernels/skinny.cuh"
#include "inference/kernels/stream_gemm.cuh"
#include "inference/kernels/topk_group.cuh"
#include "inference/kernels/topk_warp.cuh"
#include "runtime/gemm.cuh"
#include "sparkpipe/spark_rope_plan.h"
#include "sparkpipe/spark_gemma4_family.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_gemma4_embedded.h"

#define GM_THREADS 256u
#define GM_PREFILL_MAX_SEQS 64u

struct Gemma4Skl2BundleTag {};

template<typename... Args>
static inline SparkGpuError Gemma4Skl2Launch(uint32_t id, dim3 grid, dim3 block, size_t shared, SparkGpuStream stream, Args... args)
{
	return LmLaunchEmbedded<Gemma4Skl2BundleTag>(kGemma4Skl2Cubin, sizeof(kGemma4Skl2Cubin), (const char *)kGemma4Skl2Manifest,
		sizeof(kGemma4Skl2Manifest) - 1u, kGemma4Skl2Names, (uint32_t)GEMMA4SKL2_COUNT, id, grid, block, shared, stream, args...);
}

static inline uint32_t GemmaTileShift(uint32_t tile_m)
{
	return tile_m == 128u ? 7u : (tile_m == 64u ? 6u : (tile_m == 32u ? 5u : 4u));
}

static inline uint32_t GemmaMoePersistentBlocks(uint32_t sms, uint32_t sh)
{
	return sh <= 49152u ? sms * 2u : sms;
}

template<class G>
struct GemmaShape : GemmaLayout<G>
{
	using SlidingKvGeometry = LmKvHeads<16u, G::kSlidingKvHeads, G::kSlidingDim, G::kPageSlots>;
	using FullKvGeometry = LmKvHeads<16u, G::kFullKvHeads, G::kFullDim, G::kPageSlots>;
};

typedef struct GemmaLayer
{
	const uint16_t *qkv;
	const uint16_t *out;
	const uint16_t *gate_up;
	const uint16_t *down;
	const float *input_norm;
	const float *post_attn_norm;
	const float *pre_ff_norm;
	const float *post_ff_norm;
	const float *layer_scalar;
	const float *q_norm;
	const float *k_norm;
	const uint16_t *gate;
	const uint16_t *router_proj;
	const float *router_scale;
	const float *expert_scale;
	const uint16_t *moe_w1;
	const uint16_t *moe_w3;
	const uint16_t *moe_w2;
	const float *post_ff_norm_1;
	const float *pre_ff_norm_2;
	const float *post_ff_norm_2;
	uint32_t kv_index;
	const float *expert_bias;
	uint32_t ffn_rows;
	uint32_t gate_up_rows;
	uint32_t window;
	float swiglu_limit;
} GemmaLayer;

template<class G>
struct GemmaState : CudaStagePackState
{
	uint32_t ffn_rows;
	uint32_t expert_first;
	uint32_t router_fused_done;
	uint64_t record_stride;
	GemmaLayer layers[G::kLayers];
	uint16_t *normed;
	uint16_t *partial;
	uint16_t *attn_local;
	uint16_t *attn_gathered;
	uint16_t *attn_full;
	uint16_t *query;
	uint16_t *key;
	uint16_t *value;
	uint16_t *slot;
	float *send;
	float *received;
	uint16_t *merged;
	uint16_t *gate_logits;
	uint16_t *gate_up;
	uint16_t *intermediate;
	float *full_inv_freq;
	uint16_t *moe_normed;
	uint16_t *router_logits;
	float *router_probs;
	uint32_t *route_expert;
	uint32_t *route_global;
	float *route_weight;
	uint32_t *group_row_offset;
	uint32_t *route_packed_row;
	uint32_t *route_source_token;
	uint32_t *tile_prefix_up;
	uint32_t *tile_prefix_down;
	float *packed_weight;
	uint16_t *expert_gate;
	uint16_t *expert_up;
	uint16_t *expert_act;
	uint16_t *expert_out;
	LmKvShardView sliding_views[GemmaShape<G>::kSlidingLayers];
	LmKvShardView full_views[GemmaShape<G>::kFullLayers];
	int16_t tap_output[G::kLayers];
	uint16_t *tap_slab;
	uint64_t tap_stride;
};

typedef struct GemmaPrefillSeqPlan
{
	uint32_t count;
	uint32_t total_prior;
	uint32_t total_peer;
	uint32_t seq_id[GM_PREFILL_MAX_SEQS];
	uint32_t row_begin[GM_PREFILL_MAX_SEQS];
	uint32_t row_len[GM_PREFILL_MAX_SEQS];
	uint32_t old_ctx[GM_PREFILL_MAX_SEQS];
	uint32_t win_begin[GM_PREFILL_MAX_SEQS];
	uint32_t b0[GM_PREFILL_MAX_SEQS];
	uint32_t prior_off[GM_PREFILL_MAX_SEQS];
	uint32_t prior_keys[GM_PREFILL_MAX_SEQS];
	uint32_t peer_off[GM_PREFILL_MAX_SEQS];
	uint32_t peer_keys[GM_PREFILL_MAX_SEQS];
}
GemmaPrefillSeqPlan;

static_assert(sizeof(GemmaPrefillSeqPlan) == 2572u, "GemmaPrefillSeqPlan matches skl2 blob[2572, 4]");
static_assert(sizeof(LmKvShardView) == 56u, "LmKvShardView matches skl2 blob[56, 8]");

template<uint32_t HD>
static constexpr uint32_t GemmaLocalPrefillKvTile(void)
{
	return HD <= 128u ? 64u : 32u;
}

template<uint32_t HD, uint32_t Q_WARPS_OVR = 0u>
static constexpr uint32_t GemmaLocalPrefillQWarps(void)
{
	return Q_WARPS_OVR != 0u ? Q_WARPS_OVR : (HD <= 128u ? 4u : 2u);
}

template<uint32_t HD, uint32_t Q_WARPS_OVR = 0u>
static constexpr uint32_t GemmaLocalPrefillSharedBytes(void)
{
	constexpr uint32_t V_WARPS = HD <= 128u ? 1u : (HD / 128u);
	constexpr uint32_t Q_WARPS = GemmaLocalPrefillQWarps<HD, Q_WARPS_OVR>();
	constexpr uint32_t KV_TILE = GemmaLocalPrefillKvTile<HD>();
	constexpr uint32_t ROW_BYTES = HD * 2u;
	constexpr uint32_t KV_BYTES = 2u * KV_TILE * ROW_BYTES;
	constexpr uint32_t SCORE_BYTES = V_WARPS > 1u ? Q_WARPS * V_WARPS * (KV_TILE / 2u) * 32u * 4u : 0u;
	return KV_BYTES + SCORE_BYTES;
}

template<uint32_t HD, uint32_t QW, bool CHUNKED>
static constexpr uint32_t GemmaLocalPrefillAttnId(void)
{
	if constexpr ( HD == 128u )
		return QW == 2u ? (CHUNKED ? GEMMA4SKL2_g4_local_prefill_attn_128_q2_c : GEMMA4SKL2_g4_local_prefill_attn_128_q2) :
			(CHUNKED ? GEMMA4SKL2_g4_local_prefill_attn_128_q4_c : GEMMA4SKL2_g4_local_prefill_attn_128_q4);
	else if constexpr ( HD == 256u )
		return QW == 1u ? (CHUNKED ? GEMMA4SKL2_g4_local_prefill_attn_256_q1_c : GEMMA4SKL2_g4_local_prefill_attn_256_q1) :
			QW == 4u ? (CHUNKED ? GEMMA4SKL2_g4_local_prefill_attn_256_q4_c : GEMMA4SKL2_g4_local_prefill_attn_256_q4) :
			(CHUNKED ? GEMMA4SKL2_g4_local_prefill_attn_256_q2_c : GEMMA4SKL2_g4_local_prefill_attn_256_q2);
	else
		return QW == 1u ? (CHUNKED ? GEMMA4SKL2_g4_local_prefill_attn_512_q1_c : GEMMA4SKL2_g4_local_prefill_attn_512_q1) :
			(CHUNKED ? GEMMA4SKL2_g4_local_prefill_attn_512_q2_c : GEMMA4SKL2_g4_local_prefill_attn_512_q2);
}

template<uint32_t HD>
static constexpr uint32_t GemmaLocalPrefillMergeId(void)
{
	return HD == 128u ? GEMMA4SKL2_g4_local_prefill_merge_128 :
		(HD == 256u ? GEMMA4SKL2_g4_local_prefill_merge_256 : GEMMA4SKL2_g4_local_prefill_merge_512);
}

template<uint32_t HD, bool LOCAL>
static constexpr uint32_t GemmaAttnPrepId(void)
{
	if constexpr ( LOCAL )
		return HD == 128u ? GEMMA4SKL2_g4_attn_prep_store_local_128 :
			(HD == 256u ? GEMMA4SKL2_g4_attn_prep_store_local_256 : GEMMA4SKL2_g4_attn_prep_store_local_512);
	else
		return HD == 128u ? GEMMA4SKL2_g4_attn_prep_store_128 :
			(HD == 256u ? GEMMA4SKL2_g4_attn_prep_store_256 : GEMMA4SKL2_g4_attn_prep_store_512);
}

template<uint32_t HD, uint32_t GRP>
static constexpr uint32_t GemmaGqaDecodeId(void)
{
	if constexpr ( HD == 128u && GRP == 6u ) return GEMMA4SKL2_g4_gqa_decode_128_g6;
	else if constexpr ( HD == 128u && GRP == 8u ) return GEMMA4SKL2_g4_gqa_decode_128_g8;
	else if constexpr ( HD == 256u && GRP == 2u ) return GEMMA4SKL2_g4_gqa_decode_256_g2;
	else if constexpr ( HD == 512u && GRP == 4u ) return GEMMA4SKL2_g4_gqa_decode_512_g4;
	else if constexpr ( HD == 512u && GRP == 8u ) return GEMMA4SKL2_g4_gqa_decode_512_g8;
	else return GEMMA4SKL2_COUNT;
}

template<class G>
struct GemmaModel : CudaStage<GemmaModel<G>>
{
	using S = GemmaShape<G>;
	using State = GemmaState<G>;
	using Layer = GemmaLayer;
	using Schedule = GemmaSchedule<G, GemmaModel>;
	using Kv = CudaStageKv<CudaStageKvViews<typename S::SlidingKvGeometry, &State::sliding_views, 0u, S::kSlidingLayers>,
		CudaStageKvViews<typename S::FullKvGeometry, &State::full_views, 1u, S::kFullLayers>>;
	using LaneShared = CudaStageFields<&State::full_inv_freq, &State::kv_error>;

	static constexpr bool kLanes = true;
	static constexpr bool kKeepRows = true;
	static constexpr bool kTapPlan = true;
	static constexpr bool kFusedPostNorm = true;
	static constexpr uint32_t kTpDegree = G::kTpDegree;
	static constexpr uint32_t kHidden = G::kHidden;
	static constexpr uint32_t kVocab = G::kVocab;
	static constexpr uint32_t kLayers = G::kLayers;
	static constexpr float kEpsilon = G::kNormEpsilon;
	static constexpr uint32_t kPackAlignment = GEMMA_PACK_ALIGNMENT;

	static_assert(G::kHidden <= GM_THREADS * 32u && (G::kHidden & 7u) == 0u, "hidden width fits four vectorized register slots per thread");
	static_assert(!G::kMoe || G::kSigmoidRouter || S::kMaxFused >= G::kHidden, "attn_full holds router_input during FFN");

	struct Frame
	{
		const SparkStageRunnerStep *step;
		SparkGpuStream stream;
	};

	static const char *Tag(void) { return G::Tag(); }
	static const char *ReportTag(void) { return G::ReportTag(); }
	static const char *WeightdModel(void) { return G::Name(); }

	static bool PrefillWave(const SparkStageRunnerStep *step) { return CudaStagePrefillWave(step); }
	static bool PrefillUnified(const SparkStageRunnerStep *step) { return CudaStagePrefillUnified(step); }

	template<uint32_t TM, uint32_t TN, uint32_t THREADS, uint32_t ID>
	static int32_t LaunchGemmaMma(const uint16_t *w0, const uint16_t *w1, const uint16_t *source, uint16_t *out0, uint16_t *out1,
		uint32_t rows, uint32_t K, uint32_t n0, uint32_t n1, SparkGpuStream stream)
	{
		const uint32_t nt = (n0 + TN - 1u) / TN + (n1 != 0u ? (n1 + TN - 1u) / TN : 0u);
		return Gemma4Skl2Launch(ID, ((rows + TM - 1u) / TM) * nt, THREADS, 0u, stream,
			(const uint32_t *)w0, (const uint32_t *)w1, (const uint32_t *)source, (uint32_t *)out0, (uint32_t *)out1,
			rows, K, n0, n1) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}

	static int32_t DenseMma(const uint16_t *w, const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t K, uint32_t N, uint32_t sms, SparkGpuStream s)
	{
		if ( rows > 128u && (N > 3072u || (N >= 640u && K > 512u)) )
			return LmStreamGemmDense<LmBf16Format>(w, LmScaleTensorNone(), src, dst, (float *)0, rows, K, N, 0u, 0u, sms, s);
		if ( rows <= 16u )
			return N <= 1024u ? LaunchGemmaMma<16u, 16u, 32u, GEMMA4SKL2_g4_dense_mma_16x16>(w, 0, src, dst, 0, rows, K, N, 0u, s) :
				(N >= 4096u && (N & 63u) == 0u) ? LaunchGemmaMma<16u, 64u, 128u, GEMMA4SKL2_g4_dense_mma_16x64>(w, 0, src, dst, 0, rows, K, N, 0u, s) :
				LaunchGemmaMma<16u, 32u, 64u, GEMMA4SKL2_g4_dense_mma_16x32>(w, 0, src, dst, 0, rows, K, N, 0u, s);
		if ( rows <= 32u )
			return N <= 1024u ? LaunchGemmaMma<32u, 16u, 64u, GEMMA4SKL2_g4_dense_mma_32x16>(w, 0, src, dst, 0, rows, K, N, 0u, s) :
				LaunchGemmaMma<32u, 32u, 128u, GEMMA4SKL2_g4_dense_mma_32x32>(w, 0, src, dst, 0, rows, K, N, 0u, s);
		if ( rows <= 64u )
			return N <= 1024u ? LaunchGemmaMma<64u, 16u, 128u, GEMMA4SKL2_g4_dense_mma_64x16>(w, 0, src, dst, 0, rows, K, N, 0u, s) :
				LaunchGemmaMma<64u, 32u, 128u, GEMMA4SKL2_g4_dense_mma_64x32>(w, 0, src, dst, 0, rows, K, N, 0u, s);
		if ( rows <= 128u )
			return (N >= 2048u && (N & 63u) == 0u) ? LaunchGemmaMma<64u, 64u, 256u, GEMMA4SKL2_g4_dense_mma_64x64>(w, 0, src, dst, 0, rows, K, N, 0u, s) :
				LaunchGemmaMma<64u, 32u, 128u, GEMMA4SKL2_g4_dense_mma_64x32>(w, 0, src, dst, 0, rows, K, N, 0u, s);
		if ( N <= 256u )
			return LaunchGemmaMma<64u, 32u, 128u, GEMMA4SKL2_g4_dense_mma_64x32>(w, 0, src, dst, 0, rows, K, N, 0u, s);
		return LaunchGemmaMma<64u, 64u, 256u, GEMMA4SKL2_g4_dense_mma_64x64>(w, 0, src, dst, 0, rows, K, N, 0u, s);
	}

	static int32_t DualDenseMma(const uint16_t *w0, const uint16_t *w1, const uint16_t *src, uint16_t *out0, uint16_t *out1,
		uint32_t rows, uint32_t K, uint32_t n0, uint32_t n1, SparkGpuStream s)
	{
		const bool small_n = (n0 + n1) <= 1024u;
		if ( rows <= 16u )
			return small_n ? LaunchGemmaMma<16u, 16u, 32u, GEMMA4SKL2_g4_dense_mma_16x16>(w0, w1, src, out0, out1, rows, K, n0, n1, s) :
				LaunchGemmaMma<16u, 32u, 64u, GEMMA4SKL2_g4_dense_mma_16x32>(w0, w1, src, out0, out1, rows, K, n0, n1, s);
		if ( rows <= 32u )
			return small_n ? LaunchGemmaMma<32u, 16u, 64u, GEMMA4SKL2_g4_dense_mma_32x16>(w0, w1, src, out0, out1, rows, K, n0, n1, s) :
				LaunchGemmaMma<32u, 32u, 128u, GEMMA4SKL2_g4_dense_mma_32x32>(w0, w1, src, out0, out1, rows, K, n0, n1, s);
		if ( rows <= 64u && small_n )
			return LaunchGemmaMma<64u, 16u, 128u, GEMMA4SKL2_g4_dense_mma_64x16>(w0, w1, src, out0, out1, rows, K, n0, n1, s);
		if ( rows <= 128u )
			return LaunchGemmaMma<64u, 32u, 128u, GEMMA4SKL2_g4_dense_mma_64x32>(w0, w1, src, out0, out1, rows, K, n0, n1, s);
		return rows <= 1024u ? LaunchGemmaMma<64u, 64u, 256u, GEMMA4SKL2_g4_dense_mma_64x64>(w0, w1, src, out0, out1, rows, K, n0, n1, s) :
			LaunchGemmaMma<128u, 64u, 256u, GEMMA4SKL2_g4_dense_mma_128x64>(w0, w1, src, out0, out1, rows, K, n0, n1, s);
	}

	template<uint32_t TM, uint32_t TN, uint32_t THREADS, uint32_t SMEM, bool ROUTER, uint32_t ID>
	static int32_t LaunchGateUpActMma(const uint16_t *gu_w, const uint16_t *rt_w, const uint16_t *act, uint16_t *out_inter, float *rt_f32,
		uint32_t rows, uint32_t K, uint32_t ffn_rows, uint32_t experts, uint32_t act_mode, float limit, SparkGpuStream stream)
	{
		const uint32_t nt = (ffn_rows + TN - 1u) / TN + (ROUTER ? (experts + TN - 1u) / TN : 0u);
		return Gemma4Skl2Launch(ID, dim3((rows + TM - 1u) / TM, nt), THREADS, SMEM, stream,
			(const uint32_t *)gu_w, (const uint32_t *)rt_w, (const uint32_t *)act, (uint32_t *)out_inter, rt_f32,
			rows, K, ffn_rows, experts, act_mode, limit) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}

	template<uint32_t ACT_MODE>
	static int32_t DenseGateUpRouterF32Mma(const uint16_t *gu_w, const uint16_t *rt_w, const uint16_t *act, uint16_t *out_inter, float *rt_f32,
		uint32_t rows, uint32_t K, uint32_t ffn_rows, uint32_t experts, float limit, SparkGpuStream s)
	{
		if ( rows <= 16u )
			return LaunchGateUpActMma<16u, 32u, 64u, 0u, true, GEMMA4SKL2_g4_dense_gu_rt_mma_16x32>(gu_w, rt_w, act, out_inter, rt_f32, rows, K, ffn_rows, experts, ACT_MODE, limit, s);
		if ( rows <= 32u )
			return LaunchGateUpActMma<32u, 32u, 128u, 0u, true, GEMMA4SKL2_g4_dense_gu_rt_mma_32x32>(gu_w, rt_w, act, out_inter, rt_f32, rows, K, ffn_rows, experts, ACT_MODE, limit, s);
		return LaunchGateUpActMma<64u, 32u, 256u, 0u, true, GEMMA4SKL2_g4_dense_gu_rt_mma_64x32>(gu_w, rt_w, act, out_inter, rt_f32, rows, K, ffn_rows, experts, ACT_MODE, limit, s);
	}

	template<uint32_t ACT_MODE>
	static int32_t DenseGateUpActMma(const uint16_t *gu_w, const uint16_t *act, uint16_t *out_inter,
		uint32_t rows, uint32_t K, uint32_t ffn_rows, float limit, uint32_t sms, SparkGpuStream s)
	{
		(void)sms;
		if ( rows <= 16u )
			return LaunchGateUpActMma<16u, 16u, 32u, 0u, false, GEMMA4SKL2_g4_dense_gu_mma_16x16>(gu_w, 0, act, out_inter, 0, rows, K, ffn_rows, 0u, ACT_MODE, limit, s);
		if ( rows <= 64u )
			return LaunchGateUpActMma<32u, 16u, 64u, 0u, false, GEMMA4SKL2_g4_dense_gu_mma_32x16>(gu_w, 0, act, out_inter, 0, rows, K, ffn_rows, 0u, ACT_MODE, limit, s);
		if ( rows <= 128u )
			return (ffn_rows >= 512u && (ffn_rows & 31u) == 0u) ?
				LaunchGateUpActMma<64u, 32u, 128u, 3u * (64u + 64u) * 128u, false, GEMMA4SKL2_g4_dense_gu_mma_64x32>(gu_w, 0, act, out_inter, 0, rows, K, ffn_rows, 0u, ACT_MODE, limit, s) :
				LaunchGateUpActMma<32u, 16u, 64u, 0u, false, GEMMA4SKL2_g4_dense_gu_mma_32x16>(gu_w, 0, act, out_inter, 0, rows, K, ffn_rows, 0u, ACT_MODE, limit, s);
		return (ffn_rows >= 512u && (ffn_rows & 63u) == 0u) ?
			LaunchGateUpActMma<128u, 64u, 256u, 3u * (128u + 128u) * 128u, false, GEMMA4SKL2_g4_dense_gu_mma_128x64>(gu_w, 0, act, out_inter, 0, rows, K, ffn_rows, 0u, ACT_MODE, limit, s) :
			LaunchGateUpActMma<64u, 16u, 128u, 0u, false, GEMMA4SKL2_g4_dense_gu_mma_64x16>(gu_w, 0, act, out_inter, 0, rows, K, ffn_rows, 0u, ACT_MODE, limit, s);
	}

	template<bool GELU>
	static int32_t MoeW1W3ActMma(const State *state, const GemmaLayer *layer, const uint16_t *act, uint32_t rows, uint32_t sms, SparkGpuStream stream)
	{
		constexpr bool MANY_EXPERTS = G::kLocalExperts >= 64u;
		const uint32_t local_mean = (rows * G::kTopK + G::kExperts - 1u) / G::kExperts;
		const uint32_t tile_m = (!MANY_EXPERTS && local_mean >= 50u) ? 128u : local_mean >= 22u ? 64u : local_mean >= 10u ? 32u : 16u;
		if ( Gemma4Skl2Launch(GEMMA4SKL2_glm52_build_tile_prefix_32, 1u, 32u, 0u, stream,
				state->group_row_offset, state->tile_prefix_up, GemmaTileShift(tile_m), G::kMoeInter / 64u, G::kLocalExperts) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
		const uint32_t id = tile_m == 16u ? GEMMA4SKL2_g4_moe_mma_w1_act_m16 :
			tile_m == 32u ? GEMMA4SKL2_g4_moe_mma_w1_act_m32 :
			tile_m == 64u ? GEMMA4SKL2_g4_moe_mma_w1_act_m64 : GEMMA4SKL2_g4_moe_mma_w1_act_m128;
		const uint32_t threads = tile_m == 16u ? 128u : 256u;
		const uint32_t stages = tile_m == 64u ? 2u : 3u;
		const uint32_t smem = stages * (tile_m + 128u) * 128u;
		const uint32_t blocks = GemmaMoePersistentBlocks(sms, smem);
		return Gemma4Skl2Launch(id, blocks, threads, smem, stream,
			(const uint32_t *)layer->moe_w1, (const uint32_t *)layer->moe_w3, (const uint32_t *)act,
			state->packed_weight, state->group_row_offset, state->tile_prefix_up, state->route_source_token,
			(uint32_t *)state->expert_act, G::kLocalExperts, G::kHidden, G::kMoeInter,
			GELU ? 1u : 0u, layer->swiglu_limit) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}

	static int32_t MoeDownMma(const State *state, const GemmaLayer *layer, uint32_t rows, uint32_t sms, SparkGpuStream stream)
	{
		constexpr uint32_t STREAM_OUT = G::kLocalExperts == G::kExperts ? 1u : 0u;
		const uint32_t local_mean = (rows * G::kTopK + G::kExperts - 1u) / G::kExperts;
		const uint32_t tile_m = (G::kMoeInter != 128u && (G::kHidden & 127u) == 0u && local_mean >= 96u) ? 128u :
			local_mean >= 22u ? 64u : local_mean >= 10u ? 32u : 16u;
		if constexpr ( G::kMoeInter == 128u && (G::kHidden & 127u) == 0u )
		{
			if ( Gemma4Skl2Launch(GEMMA4SKL2_glm52_build_tile_prefix_32, 1u, 32u, 0u, stream,
					state->group_row_offset, state->tile_prefix_down, GemmaTileShift(tile_m), G::kHidden / 128u, G::kLocalExperts) != SPARK_GPU_SUCCESS )
				return LM_LAUNCH_ERR_LAUNCH;
			const uint32_t id = tile_m == 16u ? GEMMA4SKL2_glm52_moe_mma_w2_k128_bf16_m16 :
				tile_m == 32u ? GEMMA4SKL2_glm52_moe_mma_w2_k128_bf16_m32 : GEMMA4SKL2_glm52_moe_mma_w2_k128_bf16_m64;
			const uint32_t smem = 2u * (tile_m + 128u) * 128u;
			return Gemma4Skl2Launch(id, GemmaMoePersistentBlocks(sms, smem), 256u, smem, stream,
				(const uint8_t *)layer->moe_w2, (const uint32_t *)state->expert_act,
				state->group_row_offset, state->tile_prefix_down, (uint32_t *)state->expert_out,
				0u, G::kHidden / 128u, STREAM_OUT, G::kHidden, G::kLocalExperts) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
		const uint32_t tile_n = (tile_m >= 64u && (G::kHidden & 127u) == 0u) ? 128u : 64u;
		if ( Gemma4Skl2Launch(GEMMA4SKL2_glm52_build_tile_prefix_32, 1u, 32u, 0u, stream,
				state->group_row_offset, state->tile_prefix_down, GemmaTileShift(tile_m), G::kHidden / tile_n, G::kLocalExperts) != SPARK_GPU_SUCCESS )
			return LM_LAUNCH_ERR_LAUNCH;
		const uint32_t id = tile_m == 16u ? GEMMA4SKL2_g4_moe_mma_w2_16x64 :
			tile_m == 32u ? GEMMA4SKL2_g4_moe_mma_w2_32x64 :
			tile_m == 128u ? GEMMA4SKL2_g4_moe_mma_w2_128x128 :
			tile_n == 128u ? GEMMA4SKL2_g4_moe_mma_w2_64x128 : GEMMA4SKL2_g4_moe_mma_w2_64x64;
		const uint32_t threads = tile_m == 16u ? 128u : 256u;
		const uint32_t stages = tile_m == 64u ? 2u : 3u;
		const uint32_t smem = stages * (tile_m + tile_n) * 128u;
		return Gemma4Skl2Launch(id, GemmaMoePersistentBlocks(sms, smem), threads, smem, stream,
			(const uint32_t *)layer->moe_w2, (const uint32_t *)state->expert_act,
			state->group_row_offset, state->tile_prefix_down, (uint32_t *)state->expert_out,
			G::kLocalExperts, G::kMoeInter, G::kHidden, STREAM_OUT) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}

	template<uint32_t K8, uint32_t RM, uint32_t ID>
	static int32_t LaunchExactSmallK(const uint16_t *w, const uint16_t *src, uint16_t *dst, float *dst_f32, uint32_t rows, uint32_t N, SparkGpuStream s)
	{
		constexpr uint32_t COL_TILE = K8 == 16u ? 16u : 32u;
		return Gemma4Skl2Launch(ID, dim3((N + COL_TILE - 1u) / COL_TILE, (rows + RM - 1u) / RM), 128u, 0u, s,
			(const uint32_t *)w, (const uint32_t *)src, dst, dst_f32, rows, N) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}

	static int32_t ExactDenseLaunch(const uint16_t *weight, const uint16_t *source, uint16_t *destination, float *destination_f32,
		uint32_t rows, uint32_t K, uint32_t N, SparkGpuStream stream)
	{
		if ( N <= LM_SKINNY_SPLIT_MAX_OUTPUTS && K >= 2048u )
		{
			if ( rows <= 8u )
				return Gemma4Skl2Launch(GEMMA4SKL2_g4_exact_split_dense_r8_b4, dim3((N + 3u) / 4u, 1u), GM_THREADS, 0u, stream,
					(const uint32_t *)weight, (const uint32_t *)0, (const uint32_t *)source,
					destination, destination_f32, (uint16_t *)0, (float *)0, rows, K, N, 0u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
			return Gemma4Skl2Launch(GEMMA4SKL2_g4_exact_split_dense_r16_b2, dim3((N + 1u) / 2u, (rows + 15u) / 16u), GM_THREADS, 0u, stream,
				(const uint32_t *)weight, (const uint32_t *)0, (const uint32_t *)source,
				destination, destination_f32, (uint16_t *)0, (float *)0, rows, K, N, 0u) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
		if ( K >= 256u )
		{
			if ( rows <= 4u )
				return Gemma4Skl2Launch(GEMMA4SKL2_g4_exact_dense_w1x4_r4_n4, dim3((N + 15u) / 16u, 1u), 128u, 0u, stream,
					(const uint32_t *)weight, (const uint32_t *)source, destination, destination_f32, rows, K, N) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
			if ( rows <= 8u )
				return Gemma4Skl2Launch(GEMMA4SKL2_g4_exact_dense_w1x4_r8_n2, dim3((N + 7u) / 8u, 1u), 128u, 0u, stream,
					(const uint32_t *)weight, (const uint32_t *)source, destination, destination_f32, rows, K, N) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
			if ( rows <= 16u )
				return Gemma4Skl2Launch(GEMMA4SKL2_g4_exact_dense_w1x4_r16_n2, dim3((N + 7u) / 8u, 1u), 128u, 0u, stream,
					(const uint32_t *)weight, (const uint32_t *)source, destination, destination_f32, rows, K, N) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
			return Gemma4Skl2Launch(GEMMA4SKL2_g4_exact_dense_w2x4_r16_n2_sw, dim3((N + 7u) / 8u, (rows + 31u) / 32u), 256u, 0u, stream,
				(const uint32_t *)weight, (const uint32_t *)source, destination, destination_f32, rows, K, N) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
		}
		if ( K == 128u )
		{
			if ( rows <= 4u ) return LaunchExactSmallK<16u, 4u, GEMMA4SKL2_g4_exact_smallk_l16_r4>(weight, source, destination, destination_f32, rows, N, stream);
			if ( rows <= 8u ) return LaunchExactSmallK<16u, 8u, GEMMA4SKL2_g4_exact_smallk_l16_r8>(weight, source, destination, destination_f32, rows, N, stream);
			return LaunchExactSmallK<16u, 16u, GEMMA4SKL2_g4_exact_smallk_l16_r16>(weight, source, destination, destination_f32, rows, N, stream);
		}
		if ( K == 64u )
		{
			if ( rows <= 4u ) return LaunchExactSmallK<8u, 4u, GEMMA4SKL2_g4_exact_smallk_l8_r4>(weight, source, destination, destination_f32, rows, N, stream);
			if ( rows <= 8u ) return LaunchExactSmallK<8u, 8u, GEMMA4SKL2_g4_exact_smallk_l8_r8>(weight, source, destination, destination_f32, rows, N, stream);
			return LaunchExactSmallK<8u, 16u, GEMMA4SKL2_g4_exact_smallk_l8_r16>(weight, source, destination, destination_f32, rows, N, stream);
		}
		return LM_LAUNCH_ERR_SHAPE;
	}

	static int32_t Project(const uint16_t *weight, const uint16_t *source, uint16_t *destination, float *destination_f32, uint32_t rows,
		uint32_t input_dimension, uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t exact = step->commit == 0u ? 1u : 0u;
		const bool prefill_wave = PrefillWave(step);
		const bool mma_n_ok = (output_dimension & 31u) == 0u || (output_dimension <= 1024u && (output_dimension & 15u) == 0u);
		if ( prefill_wave )
		{
			if ( destination_f32 == 0 && (input_dimension & 63u) == 0u && mma_n_ok )
				return DenseMma(weight, source, destination, rows, input_dimension, output_dimension, step->multiprocessors, stream);
			return LmStreamGemmDense<LmBf16Format>(weight, LmScaleTensorNone(), source, destination, destination_f32, rows, input_dimension,
				output_dimension, 0u, 0u, step->multiprocessors, stream);
		}
		if ( exact == 0u && destination_f32 == 0 && rows > 8u && (input_dimension & 63u) == 0u && mma_n_ok )
			return DenseMma(weight, source, destination, rows, input_dimension, output_dimension, step->multiprocessors, stream);
		if ( rows >= 2u && (input_dimension & 7u) == 0u )
		{
			const int32_t fast = ExactDenseLaunch(weight, source, destination, destination_f32, rows, input_dimension, output_dimension, stream);
			if ( fast != LM_LAUNCH_ERR_SHAPE )
				return fast;
		}
		return LmDenseRows<LmBf16Format>(weight, LmScaleTensorNone(), source, destination, destination_f32, rows, input_dimension, output_dimension,
			exact, step->multiprocessors, stream);
	}

	static int32_t Linear(const uint16_t *weight, const uint16_t *source, uint16_t *destination, uint32_t rows, uint32_t input_dimension,
		uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		return Project(weight, source, destination, (float *)0, rows, input_dimension, output_dimension, step, stream);
	}

	static int32_t Linear(const uint16_t *weight, const uint16_t *source, float *destination, uint32_t rows, uint32_t input_dimension,
		uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		return Project(weight, source, (uint16_t *)0, destination, rows, input_dimension, output_dimension, step, stream);
	}

	static int32_t ExpertProjection(const LmLocalExpertRoutes &routes, const uint16_t *weight, const uint16_t *activation, uint16_t *output, uint32_t down,
		uint32_t input_dimension, uint32_t output_dimension, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t exact = step->commit == 0u ? 1u : 0u;
		const bool prefill_wave = PrefillWave(step);
		if ( exact == 0u && (routes.rows > 1u || prefill_wave) )
		{
			const bool use_stream = prefill_wave || (down != 0u ? (routes.routes >= 8u) : (routes.rows >= 16u || routes.routes >= 128u));
			if ( use_stream )
			{
				const int32_t launch = LmStreamGemmGrouped<LmBf16Format>(weight, LmScaleTensorNone(), activation, output, routes.group_row_offset,
					down != 0u ? (const uint32_t *)0 : routes.route_source_token, routes.local_experts, routes.routes, input_dimension, output_dimension,
					routes.multiprocessors, stream);
				if ( launch != LM_LAUNCH_ERR_SHAPE )
					return launch;
			}
		}
		return down != 0u ? LmLocalExpertsDown<LmBf16Format>(routes, weight, LmScaleTensorNone(), activation, output, input_dimension, output_dimension, stream, exact) :
			LmLocalExpertsUp<LmBf16Format>(routes, weight, LmScaleTensorNone(), activation, output, input_dimension, output_dimension, stream, exact);
	}

	static void ExpertRoutes(const State *state, const SparkStageRunnerStep *step, uint32_t rows, LmLocalExpertRoutes *routes)
	{
		*routes = CudaStageBuildExpertRoutes<LmLocalExpertRoutes>(state, rows, G::kTopK, G::kLocalExperts, step->multiprocessors);
	}

	static SparkStatus BuildRoutesPacked(State *state, uint32_t rows, uint32_t routes, SparkGpuStream stream)
	{
		const uint32_t tile_m = LmLaunchGroupedTileM(rows, G::kTopK, G::kLocalExperts + 1u);
		const uint32_t n_up = (G::kMoeInter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
		const uint32_t n_down = (G::kHidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
		if ( Gemma4Skl2Launch(GEMMA4SKL2_moe_route_build_packed_256, 1u, GM_THREADS, 0u, stream,
				state->route_expert, state->route_weight, routes, G::kTopK, G::kLocalExperts + 1u,
				state->group_row_offset, state->route_packed_row, state->route_source_token,
				state->route_global, state->packed_weight, tile_m, n_up, state->tile_prefix_up, n_down, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	template<uint32_t HD, uint32_t Q_WARPS_OVR, uint32_t GATE_MODE>
	static SparkStatus LaunchLocalPrefillAttn(const State *state, const SparkStageRunnerStep *step, SparkGpuStream stream,
		const uint16_t *kv_prior, const uint16_t *kv_cur, const GemmaPrefillSeqPlan &plan, uint32_t max_seq_rows, uint32_t rank_heads,
		uint32_t q_first, uint32_t group, uint32_t kv_first, uint32_t window, uint32_t gate_stride, bool use_split_k,
		uint32_t kv_chunk, uint32_t max_chunks)
	{
		constexpr uint32_t V_WARPS = HD <= 128u ? 1u : (HD / 128u);
		constexpr uint32_t Q_WARPS = GemmaLocalPrefillQWarps<HD, Q_WARPS_OVR>();
		constexpr uint32_t ATTN_THREADS = Q_WARPS * V_WARPS * 32u;
		constexpr uint32_t Q_TILE = Q_WARPS * 16u;
		constexpr uint32_t KV_TILE = GemmaLocalPrefillKvTile<HD>();
		constexpr uint32_t shared_bytes = GemmaLocalPrefillSharedBytes<HD, Q_WARPS_OVR>();
		const uint32_t q_blocks = (max_seq_rows + Q_TILE - 1u) / Q_TILE;
		if ( use_split_k )
		{
			if ( Gemma4Skl2Launch(GemmaLocalPrefillAttnId<HD, Q_WARPS, true>(),
					dim3(rank_heads, q_blocks, plan.count * max_chunks), ATTN_THREADS, shared_bytes, stream,
					(const uint32_t *)state->query, (const uint32_t *)kv_prior, (const uint32_t *)kv_cur, step->positions,
					plan, step->rows, rank_heads, q_first, group, kv_first, window, G::kAttentionScale,
					(const uint32_t *)0, 0u, 0u, (uint32_t *)0, kv_chunk / KV_TILE, max_chunks, state->received) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( Gemma4Skl2Launch(GemmaLocalPrefillMergeId<HD>(),
					dim3(rank_heads, max_seq_rows, plan.count), HD / 2u, 0u, stream,
					state->received, step->positions, plan, (const uint32_t *)state->gate_logits, step->rows, rank_heads,
					window, kv_chunk, max_chunks, G::kAttentionScale, gate_stride, GATE_MODE, (uint32_t *)state->merged) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			return SPARK_STATUS_OK;
		}
		if ( Gemma4Skl2Launch(GemmaLocalPrefillAttnId<HD, Q_WARPS, false>(),
				dim3(rank_heads, q_blocks, plan.count), ATTN_THREADS, shared_bytes, stream,
				(const uint32_t *)state->query, (const uint32_t *)kv_prior, (const uint32_t *)kv_cur, step->positions,
				plan, step->rows, rank_heads, q_first, group, kv_first, window, G::kAttentionScale,
				(const uint32_t *)state->gate_logits, gate_stride, GATE_MODE, (uint32_t *)state->merged, 0u, 1u, (float *)0) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	template<uint32_t HD, uint32_t GATE_MODE>
	static SparkStatus LaunchLocalPrefillQDispatch(const State *state, const SparkStageRunnerStep *step, SparkGpuStream stream,
		const uint16_t *kv_prior, const uint16_t *kv_cur, const GemmaPrefillSeqPlan &plan, uint32_t max_seq_rows, uint32_t rank_heads,
		uint32_t q_first, uint32_t group, uint32_t kv_first, uint32_t window, uint32_t gate_stride, bool use_split_k,
		uint32_t kv_chunk, uint32_t max_chunks)
	{
		constexpr uint32_t BIG_QW = GemmaLocalPrefillQWarps<HD, 0u>();
		constexpr uint32_t HALF_QW = BIG_QW > 1u ? (BIG_QW / 2u) : 1u;
		constexpr uint32_t BIG_Q_TILE = BIG_QW * 16u;
		const uint32_t z_mult = plan.count * (use_split_k ? max_chunks : 1u);
		if constexpr ( HD == 256u )
		{
			const uint32_t q4_ctas = rank_heads * ((max_seq_rows + 63u) / 64u) * z_mult;
			if ( max_seq_rows >= 64u && q4_ctas >= step->multiprocessors )
				return LaunchLocalPrefillAttn<HD, 4u, GATE_MODE>(state, step, stream, kv_prior, kv_cur, plan, max_seq_rows, rank_heads,
					q_first, group, kv_first, window, gate_stride, use_split_k, kv_chunk, max_chunks);
		}
		const uint32_t big_ctas = rank_heads * ((max_seq_rows + BIG_Q_TILE - 1u) / BIG_Q_TILE) * z_mult;
		const bool use_half_q = (HALF_QW < BIG_QW) && (big_ctas < step->multiprocessors);
		return use_half_q ?
			LaunchLocalPrefillAttn<HD, HALF_QW, GATE_MODE>(state, step, stream, kv_prior, kv_cur, plan, max_seq_rows, rank_heads,
				q_first, group, kv_first, window, gate_stride, use_split_k, kv_chunk, max_chunks) :
			LaunchLocalPrefillAttn<HD, 0u, GATE_MODE>(state, step, stream, kv_prior, kv_cur, plan, max_seq_rows, rank_heads,
				q_first, group, kv_first, window, gate_stride, use_split_k, kv_chunk, max_chunks);
	}

	template<bool FULL>
	static SparkStatus LaunchLocalPrefillGateDispatch(const State *state, const SparkStageRunnerStep *step, SparkGpuStream stream,
		const uint16_t *kv_prior, const uint16_t *kv_cur, const GemmaPrefillSeqPlan &plan, uint32_t max_seq_rows, uint32_t rank_heads,
		uint32_t q_first, uint32_t group, uint32_t kv_first, uint32_t window, bool fuse_gate, uint64_t buf_cap_bytes)
	{
		constexpr uint32_t HD = FULL ? G::kFullDim : G::kSlidingDim;
		constexpr uint32_t KV_CHUNK = HD == 512u ? 1024u : (HD == 256u ? 256u : 512u);
		const uint32_t gate_stride = G::kHeadGate ? (FULL ? S::kFullGateRows : S::kSlidingGateRows) : (rank_heads * HD);
		uint32_t max_chunks = 1u;
		for ( uint32_t s = 0u; s < plan.count; ++s )
		{
			const uint32_t c_base = plan.win_begin[s] / KV_CHUNK;
			const uint32_t c_end = (plan.old_ctx[s] + plan.row_len[s] - 1u) / KV_CHUNK + 1u;
			const uint32_t nc = c_end > c_base ? (c_end - c_base) : 1u;
			if ( nc > max_chunks )
				max_chunks = nc;
		}
		const uint64_t cap_need = (uint64_t)max_chunks * state->max_rows * rank_heads * (HD + 2u) * sizeof(float);
		const bool use_split_k = max_chunks > 1u && cap_need <= buf_cap_bytes;
		if constexpr ( G::kOutputGate )
		{
			if ( fuse_gate )
				return LaunchLocalPrefillQDispatch<HD, 1u>(state, step, stream, kv_prior, kv_cur, plan, max_seq_rows, rank_heads,
					q_first, group, kv_first, window, gate_stride, use_split_k, KV_CHUNK, max_chunks);
		}
		else if constexpr ( G::kHeadGate )
		{
			if ( fuse_gate )
				return LaunchLocalPrefillQDispatch<HD, 2u>(state, step, stream, kv_prior, kv_cur, plan, max_seq_rows, rank_heads,
					q_first, group, kv_first, window, gate_stride, use_split_k, KV_CHUNK, max_chunks);
		}
		return LaunchLocalPrefillQDispatch<HD, 0u>(state, step, stream, kv_prior, kv_cur, plan, max_seq_rows, rank_heads,
			q_first, group, kv_first, window, gate_stride, use_split_k, KV_CHUNK, max_chunks);
	}

	template<bool HEAD_GATE>
	static SparkStatus LaunchExactGateOut(const State *state, const GemmaLayer *layer, uint32_t rows, uint32_t width, uint32_t hd,
		uint32_t gate_stride, SparkGpuStream stream)
	{
		const uint32_t id = rows == 1u ? GEMMA4SKL2_g4_exact_gate_out_r1 : GEMMA4SKL2_g4_exact_gate_out_r4;
		if ( Gemma4Skl2Launch(id, dim3((G::kHidden + 15u) / 16u, 1u), 128u, 0u, stream,
				(const uint32_t *)state->merged, (const uint32_t *)state->gate_logits, (const uint32_t *)layer->out,
				state->partial, rows, width, G::kHidden, hd, gate_stride, HEAD_GATE ? 1u : 0u) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	template<bool FULL>
	static SparkStatus Attention(State *state, const Frame &frame, const GemmaLayer &entry)
	{
		const GemmaLayer *layer = &entry;
		const SparkStageRunnerStep *step = frame.step;
		SparkGpuStream stream = frame.stream;
		using Kv = typename std::conditional<FULL, typename S::FullKvGeometry, typename S::SlidingKvGeometry>::type;
		constexpr uint32_t HD = FULL ? G::kFullDim : G::kSlidingDim, KVH = FULL ? G::kFullKvHeads : G::kSlidingKvHeads;
		constexpr uint32_t QW = FULL ? S::kFullQ : S::kSlidingQ;
		constexpr uint32_t FUSED = FULL ? S::kFullFused : S::kSlidingFused;
		constexpr uint32_t HEADS = FULL ? G::kFullHeads : G::kSlidingHeads;
		constexpr uint32_t WARPS = GM_THREADS / LM_WARP_LANES;
		constexpr uint32_t TASKS = HEADS + 2u * KVH;
		constexpr uint32_t LOCAL_V = (FUSED / G::kTpDegree) >> 3u;
		constexpr uint32_t ROPE_W = FULL ? S::kFullRopeWidth : HD;
		constexpr uint32_t ROT_PAIRS = FULL ? G::kFullRopePairs : 0u;
		constexpr uint32_t PREP_FLAGS = (G::kQkNormWeighted ? 1u : 0u) | (G::kNormRoundFirst ? 2u : 0u) |
			(G::kValueNorm ? 4u : 0u) | ((FULL && G::kKeyIsValue) ? 8u : 0u) | ((!FULL || G::kFullRope) ? 16u : 0u);
		constexpr float ROPE_SCALE = FULL ? G::kFullRopeScale : 1.0f;
		const uint32_t rows = step->rows, degree = state->tp_degree, local_rows = FUSED / degree;
		const uint32_t width = QW / degree, exact = step->commit == 0u ? 1u : 0u;
		const bool prefill_wave = PrefillWave(step);
		const uint64_t units = ((uint64_t)rows * LmGqaShardRecordFloats(HEADS, HD, degree) * sizeof(float) + G::kHidden * sizeof(uint16_t) - 1u) /
			(G::kHidden * sizeof(uint16_t));
		const uint64_t stride = units * G::kHidden * sizeof(uint16_t) / sizeof(float);
		const LmKvShardView *view = FULL ? &state->full_views[layer->kv_index] : &state->sliding_views[layer->kv_index];
		bool gate_done = false, gate_applied = false;
		SparkStatus status;
		if ( state->kv_attached == 0u || stride > state->record_stride )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if constexpr ( G::kOutputGate || G::kHeadGate )
		{
			const uint32_t gate_out = G::kOutputGate ? width : (FULL ? S::kFullGateRows : S::kSlidingGateRows);
			const bool both_split = local_rows <= LM_SKINNY_SPLIT_MAX_OUTPUTS && gate_out <= LM_SKINNY_SPLIT_MAX_OUTPUTS;
			const bool both_nosplit = local_rows > LM_SKINNY_SPLIT_MAX_OUTPUTS && gate_out > LM_SKINNY_SPLIT_MAX_OUTPUTS;
			const bool allow_multi = both_split || both_nosplit;
			const bool dual_n_ok = (local_rows & 1u) == 0u && (gate_out & 1u) == 0u && (!G::kHeadGate || rows <= 128u || local_rows < 640u);
			if ( (prefill_wave || (exact == 0u && rows > 8u)) && (G::kHidden & 63u) == 0u && dual_n_ok )
			{
				if ( DualDenseMma(layer->qkv, layer->gate, state->normed, state->attn_local, state->gate_logits, rows, G::kHidden, local_rows, gate_out, stream) == LM_LAUNCH_OK )
					gate_done = true;
			}
			else if ( !prefill_wave && both_split && rows >= 2u && (rows <= 8u || exact != 0u) && G::kHidden >= 2048u && (G::kHidden & 7u) == 0u )
			{
				SparkGpuError ge;
				if ( rows <= 8u )
				{
					const uint32_t nt = (local_rows + 3u) / 4u + (gate_out + 3u) / 4u;
					ge = Gemma4Skl2Launch(GEMMA4SKL2_g4_exact_split_dense_r8_b4, dim3(nt, 1u), GM_THREADS, 0u, stream,
						(const uint32_t *)layer->qkv, (const uint32_t *)layer->gate, (const uint32_t *)state->normed,
						state->attn_local, (float *)0, state->gate_logits, (float *)0, rows, G::kHidden, local_rows, gate_out);
				}
				else
				{
					const uint32_t nt = (local_rows + 1u) / 2u + (gate_out + 1u) / 2u;
					ge = Gemma4Skl2Launch(GEMMA4SKL2_g4_exact_split_dense_r16_b2, dim3(nt, (rows + 15u) / 16u), GM_THREADS, 0u, stream,
						(const uint32_t *)layer->qkv, (const uint32_t *)layer->gate, (const uint32_t *)state->normed,
						state->attn_local, (float *)0, state->gate_logits, (float *)0, rows, G::kHidden, local_rows, gate_out);
				}
				if ( ge == SPARK_GPU_SUCCESS )
					gate_done = true;
			}
			else if ( !prefill_wave && allow_multi && (rows <= 8u || exact != 0u) )
			{
				const uint32_t allow_split = both_split ? 2u : 0u;
				const LmSkinnyDenseTarget targets[2] =
				{
					{ layer->qkv, state->attn_local, (float *)0, local_rows, local_rows, 0u, LmScaleTensorNone() },
					{ layer->gate, state->gate_logits, (float *)0, gate_out, gate_out, 0u, LmScaleTensorNone() }
				};
				if ( LmSkinnyDenseMulti<LmBf16Format>(targets, 2u, state->normed, rows, G::kHidden, stream, exact, allow_split) == LM_LAUNCH_OK )
					gate_done = true;
			}
		}
		if ( !gate_done && Linear(layer->qkv, state->normed, state->attn_local, rows, G::kHidden, local_rows, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, local_rows, state->attn_local, state->attn_gathered);
		if ( status != SPARK_STATUS_OK )
			return status;
		const uint32_t rank_heads = HEADS / degree;
		const uint32_t group = HEADS / KVH;
		const bool uniform_kvh = (degree == 1u) || ((HEADS % degree) == 0u && ((group % rank_heads) == 0u || (rank_heads % group) == 0u));
		const uint32_t q_first = state->tp_rank * rank_heads;
		const uint32_t kv_first = q_first / group;
		const uint32_t kv_last = (q_first + rank_heads - 1u) / group;
		const uint32_t local_kvh = kv_last - kv_first + 1u;
		const uint32_t window = FULL ? 0u : layer->window;
		const uint32_t grain = view->shard.grain;
		constexpr uint32_t KV_TILE_ALIGN = GemmaLocalPrefillKvTile<HD>();
		GemmaPrefillSeqPlan plan;
		memset(&plan, 0, sizeof(plan));
		bool plan_ok = false;
		uint32_t max_seq_rows = 0u, max_seq_prior = 0u, max_seq_peer = 0u;
		if ( prefill_wave && uniform_kvh && (HD % 64u) == 0u )
		{
			plan_ok = CudaStageScanPrefillRuns(step, GM_PREFILL_MAX_SEQS, &plan.count,
				[&](uint32_t s, uint32_t seq_id, uint32_t r0, uint32_t len, uint32_t old_ctx)
				{
					const uint32_t raw_win = (window != 0u && old_ctx + 1u > window) ? (old_ctx + 1u - window) : 0u;
					const uint32_t win_begin = raw_win & ~(KV_TILE_ALIGN - 1u);
					const uint32_t prior_keys = old_ctx > win_begin ? old_ctx - win_begin : 0u;
					const uint32_t b0 = win_begin / grain, b1 = (old_ctx + grain - 1u) / grain;
					const uint32_t peer_keys = prior_keys != 0u ? (((b1 - b0 + degree - 1u) / degree) * grain) : 0u;
					plan.seq_id[s] = seq_id;
					plan.row_begin[s] = r0;
					plan.row_len[s] = len;
					plan.old_ctx[s] = old_ctx;
					plan.win_begin[s] = win_begin;
					plan.b0[s] = b0;
					plan.prior_off[s] = plan.total_prior;
					plan.prior_keys[s] = prior_keys;
					plan.peer_off[s] = plan.total_peer;
					plan.peer_keys[s] = peer_keys;
					plan.total_prior += prior_keys;
					plan.total_peer += peer_keys;
					if ( len > max_seq_rows ) max_seq_rows = len;
					if ( prior_keys > max_seq_prior ) max_seq_prior = prior_keys;
					if ( peer_keys > max_seq_peer ) max_seq_peer = peer_keys;
				});
		}
		const uint64_t unit_bytes = (uint64_t)G::kHidden * sizeof(uint16_t);
		const uint64_t peer_bytes = (uint64_t)plan.total_peer * local_kvh * (2u * HD) * sizeof(uint16_t);
		const uint32_t a2a_units = (degree > 1u && plan.total_prior != 0u) ? (uint32_t)((peer_bytes + unit_bytes - 1u) / unit_bytes) : 0u;
		const uint64_t a2a_stride_bytes = (uint64_t)a2a_units * unit_bytes;
		const uint64_t prior_bytes = (uint64_t)local_kvh * plan.total_prior * (2u * HD) * sizeof(uint16_t);
		const uint64_t buf_cap_bytes = (uint64_t)degree * state->record_stride * sizeof(float);
		const bool use_local_prefill = plan_ok && (uint64_t)degree * a2a_stride_bytes <= buf_cap_bytes && prior_bytes <= buf_cap_bytes;
		const float *inv_freq_ptr = FULL ? state->full_inv_freq : state->full_inv_freq + (G::kFullDim / 2u);
		if ( use_local_prefill )
		{
			uint16_t *kv_cur = state->slot;
			uint16_t *kv_prior = (uint16_t *)state->send;
			CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
			const SparkGpuError pe = Gemma4Skl2Launch(GemmaAttnPrepId<HD, true>(), rows, 128u, 0u, stream,
				(const uint32_t *)state->attn_gathered, G::kQkNormWeighted ? layer->q_norm : (const float *)0,
				G::kQkNormWeighted ? layer->k_norm : (const float *)0, step->positions, step->positions, step->sequence_of_row,
				inv_freq_ptr, *view, (uint32_t *)state->query, (uint32_t *)kv_cur,
				rows, HEADS, KVH, G::kTpDegree, LOCAL_V, q_first, rank_heads, kv_first, local_kvh,
				ROPE_W, ROT_PAIRS, G::kNormEpsilon, G::kQueryMultiply, ROPE_SCALE, PREP_FLAGS);
			CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
			if ( pe != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( plan.total_prior != 0u )
			{
				if ( degree > 1u )
				{
					if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_prior_kv_pack_256, dim3((max_seq_peer + 7u) / 8u, degree, plan.count), GM_THREADS, 0u, stream,
							*view, step->sequence_of_row, plan, rank_heads, group, local_kvh, KVH, HD >> 3u,
							a2a_stride_bytes, (uint8_t *)state->send) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
					status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, a2a_units, 0u, state->send, state->received);
					if ( status != SPARK_STATUS_OK )
						return status;
					if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_prior_kv_unpack_256, dim3((max_seq_peer + 7u) / 8u, degree, plan.count), GM_THREADS, 0u, stream,
							view->shard.degree, view->shard.grain, (const uint8_t *)state->received, a2a_stride_bytes,
							plan, local_kvh, HD >> 3u, (uint32_t *)kv_prior) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
				else if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_prior_kv_direct_256, dim3((max_seq_prior + 7u) / 8u, local_kvh, plan.count), GM_THREADS, 0u, stream,
						*view, step->sequence_of_row, plan, kv_first, local_kvh, KVH, HD >> 3u, (uint32_t *)kv_prior) != SPARK_GPU_SUCCESS )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
			const bool fuse_gate = (G::kOutputGate || G::kHeadGate) && gate_done;
			if ( LaunchLocalPrefillGateDispatch<FULL>(state, step, stream, kv_prior, kv_cur, plan, max_seq_rows, rank_heads,
					q_first, group, kv_first, window, fuse_gate, buf_cap_bytes) != SPARK_STATUS_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			gate_applied = fuse_gate;
		}
		else
		{
			CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
			const SparkGpuError pe = Gemma4Skl2Launch(GemmaAttnPrepId<HD, false>(), dim3((TASKS + WARPS - 1u) / WARPS, rows), GM_THREADS, 0u, stream,
				(const uint32_t *)state->attn_gathered, G::kQkNormWeighted ? layer->q_norm : (const float *)0,
				G::kQkNormWeighted ? layer->k_norm : (const float *)0, step->positions,
				step->tree != 0u ? step->slots : step->positions, step->sequence_of_row,
				inv_freq_ptr, *view, (uint32_t *)state->query,
				rows, HEADS, KVH, G::kTpDegree, LOCAL_V, ROPE_W, ROT_PAIRS, G::kNormEpsilon, G::kQueryMultiply, ROPE_SCALE, PREP_FLAGS);
			CudaStageRowState(state, layer->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
			if ( pe != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			constexpr uint32_t kFastGqaId = (HEADS % KVH == 0u) ? GemmaGqaDecodeId<HD, HEADS / KVH>() : GEMMA4SKL2_COUNT;
			if ( kFastGqaId != GEMMA4SKL2_COUNT && exact == 0u && step->tree == 0u && rows >= 32u && rows <= 64u )
			{
				if constexpr ( kFastGqaId != GEMMA4SKL2_COUNT )
				{
					constexpr uint32_t DEC_THREADS = (HEADS / KVH) * 32u;
					const uint32_t gqa_w = LmGqaShardWidth(HEADS, HD, degree);
					const uint32_t gqa_rec = LmGqaShardRecordFloats(HEADS, HD, degree);
					if ( Gemma4Skl2Launch(kFastGqaId, dim3(rows, KVH), DEC_THREADS, 0u, stream,
							*view, (const uint32_t *)state->query, step->sequence_of_row, step->context_length, step->positions,
							G::kAttentionScale, state->send, stride, rows, window, KVH, HEADS, gqa_w, gqa_rec) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
			}
			else if ( LmGqaShardPartialLaunch<Kv,LmKvShardView,KVH,HD,HD>(*view, state->query, HEADS, step->sequence_of_row, step->context_length,
					step->positions, G::kAttentionScale, state->send, stride, rows, stream, (const uint32_t *)0, 0u, 1u, FULL ? 0u : layer->window,
					step->tree != 0u ? step->fork_positions : (const uint32_t *)0, step->tree != 0u ? step->slot_offsets : (const uint32_t *)0) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			status = CudaStageRound(state, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, (uint32_t)units, 0u, state->send, state->received);
			if ( status != SPARK_STATUS_OK )
				return status;
			if ( LmGqaShardMergeLaunch<HD>(state->received, stride, degree, HEADS, state->tp_rank, state->merged, rows, stream) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if constexpr ( G::kOutputGate || G::kHeadGate )
		{
			if ( !gate_applied )
			{
				const uint32_t gate_out = G::kOutputGate ? width : (FULL ? S::kFullGateRows : S::kSlidingGateRows);
				if ( !gate_done && Linear(layer->gate, state->normed, state->gate_logits, rows, G::kHidden, gate_out, step, stream) != LM_LAUNCH_OK )
					SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				if ( !prefill_wave && rows <= 4u && width >= 256u && width <= 1024u && (width & 7u) == 0u )
					return LaunchExactGateOut<G::kHeadGate>(state, layer, rows, width, HD, gate_out, stream);
				if constexpr ( G::kOutputGate )
				{
					if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_output_gate_round_256, rows, GM_THREADS, 0u, stream,
							(uint32_t *)state->merged, (const uint32_t *)state->gate_logits, width) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
				else
				{
					if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_head_gate_bcast_128, rows, 128u, 0u, stream,
							(uint32_t *)state->merged, state->gate_logits, width / HD, HD, gate_out) != SPARK_GPU_SUCCESS )
						SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
				}
			}
		}
		if ( Linear(layer->out, state->merged, state->partial, rows, width, G::kHidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	template<uint32_t ACT_MODE, bool HAS_ROUTER, uint32_t RM, uint32_t ID>
	static SparkStatus LaunchExactSplitGateUpRows(State *state, const GemmaLayer *layer, uint32_t rows, uint32_t ffn_rows, SparkGpuStream stream)
	{
		constexpr uint32_t NPG = (RM == 4u || RM == 8u) ? 2u : 1u;
		const uint32_t nt = (ffn_rows + NPG - 1u) / NPG + (HAS_ROUTER ? (G::kExperts + 2u * NPG - 1u) / (2u * NPG) : 0u);
		if ( Gemma4Skl2Launch(ID, dim3(nt, (rows + RM - 1u) / RM), GM_THREADS, 0u, stream,
				(const uint32_t *)layer->gate_up, HAS_ROUTER ? (const uint32_t *)layer->router_proj : (const uint32_t *)0,
				(const uint32_t *)state->normed, state->intermediate,
				HAS_ROUTER && !G::kRouterFloat ? state->router_logits : (uint16_t *)0,
				HAS_ROUTER && G::kRouterFloat ? state->router_probs : (float *)0,
				rows, G::kHidden, ffn_rows, HAS_ROUTER ? G::kExperts : 0u, ACT_MODE, layer->swiglu_limit) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	template<uint32_t ACT_MODE, bool HAS_ROUTER>
	static SparkStatus LaunchExactSplitGateUp(State *state, const GemmaLayer *layer, uint32_t rows, uint32_t ffn_rows, SparkGpuStream stream)
	{
		if ( rows == 1u ) return LaunchExactSplitGateUpRows<ACT_MODE, HAS_ROUTER, 1u, GEMMA4SKL2_g4_exact_split_gu_r1>(state, layer, rows, ffn_rows, stream);
		if ( rows <= 4u ) return LaunchExactSplitGateUpRows<ACT_MODE, HAS_ROUTER, 4u, GEMMA4SKL2_g4_exact_split_gu_r4>(state, layer, rows, ffn_rows, stream);
		if ( rows <= 8u ) return LaunchExactSplitGateUpRows<ACT_MODE, HAS_ROUTER, 8u, GEMMA4SKL2_g4_exact_split_gu_r8>(state, layer, rows, ffn_rows, stream);
		return LaunchExactSplitGateUpRows<ACT_MODE, HAS_ROUTER, 16u, GEMMA4SKL2_g4_exact_split_gu_r16>(state, layer, rows, ffn_rows, stream);
	}

	template<uint32_t ACT_MODE>
	static SparkStatus LaunchExactGateUp(State *state, const GemmaLayer *layer, uint32_t rows, uint32_t ffn_rows, SparkGpuStream stream)
	{
		const dim3 grid((ffn_rows + 3u) / 4u, 1u);
		const uint32_t id = rows == 1u ? GEMMA4SKL2_g4_exact_gate_up_act_r1 :
			rows <= 4u ? GEMMA4SKL2_g4_exact_gate_up_act_r4 :
			rows <= 8u ? GEMMA4SKL2_g4_exact_gate_up_act_r8 : GEMMA4SKL2_g4_exact_gate_up_act_r16;
		if ( Gemma4Skl2Launch(id, grid, 128u, 0u, stream,
				(const uint32_t *)layer->gate_up, (const uint32_t *)state->normed, state->intermediate,
				rows, G::kHidden, ffn_rows, ACT_MODE, layer->swiglu_limit) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	template<uint32_t ACT_MODE>
	static SparkStatus MlpGateUpAct(State *state, const GemmaLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t rows = step->rows, ffn_rows = layer->ffn_rows, exact = step->commit == 0u ? 1u : 0u;
		const bool prefill_wave = PrefillWave(step);
		const bool has_sig_router = G::kMoe && G::kSigmoidRouter && layer->router_proj != 0;
		bool fused_router = false;
		state->router_fused_done = 0u;
		if constexpr ( G::kMoe && G::kSigmoidRouter )
		{
			if ( has_sig_router && (prefill_wave || (exact == 0u && rows > 8u)) && (G::kHidden & 63u) == 0u )
			{
				if constexpr ( G::kRouterFloat )
				{
					if ( (prefill_wave || rows >= 64u) && (ffn_rows & 31u) == 0u && (G::kExperts & 1u) == 0u )
					{
						if ( DenseGateUpRouterF32Mma<ACT_MODE>(layer->gate_up, layer->router_proj, state->normed, state->intermediate,
								state->router_probs, rows, G::kHidden, ffn_rows, G::kExperts, layer->swiglu_limit, stream) != LM_LAUNCH_OK )
							SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
						state->router_fused_done = 1u;
						return SPARK_STATUS_OK;
					}
				}
				else
				{
					const uint32_t gu_out = 2u * ffn_rows;
					const bool dual_n_ok = ((gu_out + G::kExperts <= 1024u) && (gu_out & 15u) == 0u && (G::kExperts & 15u) == 0u) ||
						((gu_out & 31u) == 0u && (G::kExperts & 31u) == 0u);
					if ( dual_n_ok && DualDenseMma(layer->gate_up, layer->router_proj, state->normed, state->gate_up, state->router_logits,
							rows, G::kHidden, gu_out, G::kExperts, stream) == LM_LAUNCH_OK )
					{
						fused_router = true;
						state->router_fused_done = 1u;
					}
				}
			}
		}
		if ( !fused_router && !prefill_wave && (rows <= 8u || exact != 0u) && (G::kHidden & 7u) == 0u )
		{
			if ( 2u * ffn_rows <= LM_SKINNY_SPLIT_MAX_OUTPUTS && G::kHidden >= 2048u )
			{
				if constexpr ( G::kMoe && G::kSigmoidRouter )
				{
					if ( has_sig_router && G::kExperts <= LM_SKINNY_SPLIT_MAX_OUTPUTS )
					{
						if ( LaunchExactSplitGateUp<ACT_MODE, true>(state, layer, rows, ffn_rows, stream) != SPARK_STATUS_OK )
							SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
						state->router_fused_done = 1u;
						return SPARK_STATUS_OK;
					}
				}
				return LaunchExactSplitGateUp<ACT_MODE, false>(state, layer, rows, ffn_rows, stream);
			}
			if ( 2u * ffn_rows > LM_SKINNY_SPLIT_MAX_OUTPUTS && G::kHidden >= 256u && rows <= 16u )
				return LaunchExactGateUp<ACT_MODE>(state, layer, rows, ffn_rows, stream);
		}
		if ( !fused_router && (prefill_wave || (exact == 0u && rows > 8u)) && (ffn_rows < 512u || rows > 64u) && (ffn_rows & 15u) == 0u && (G::kHidden & 63u) == 0u )
		{
			if ( DenseGateUpActMma<ACT_MODE>(layer->gate_up, state->normed, state->intermediate, rows, G::kHidden, ffn_rows, layer->swiglu_limit, step->multiprocessors, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			return SPARK_STATUS_OK;
		}
		if ( !fused_router && Linear(layer->gate_up, state->normed, state->gate_up, rows, G::kHidden, 2u * ffn_rows, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_gate_up_act_256, dim3(LmVecBlocks<GM_THREADS>(ffn_rows), rows), GM_THREADS, 0u, stream,
				(const uint32_t *)state->gate_up, (uint32_t *)state->intermediate, ffn_rows, ACT_MODE,
				ACT_MODE == 2u ? layer->swiglu_limit : INFINITY) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus Mlp(State *state, const Frame &frame, const GemmaLayer &entry)
	{
		const GemmaLayer *layer = &entry;
		const SparkStageRunnerStep *step = frame.step;
		SparkGpuStream stream = frame.stream;
		SparkStatus status;
		if constexpr ( G::kGeluMlp )
			status = MlpGateUpAct<0u>(state, layer, step, stream);
		else if ( layer->swiglu_limit != INFINITY )
			status = MlpGateUpAct<2u>(state, layer, step, stream);
		else
			status = MlpGateUpAct<1u>(state, layer, step, stream);
		if ( status != SPARK_STATUS_OK ||
			Linear(layer->down, state->intermediate, state->partial, step->rows, layer->ffn_rows, G::kHidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	template<bool GELU, bool HAS_SHARED>
	static SparkStatus RunExpertsBody(State *state, const GemmaLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream,
		const uint16_t *act_in, uint16_t *output)
	{
		const uint32_t rows = step->rows, routes = rows * G::kTopK;
		const bool prefill_wave = PrefillWave(step);
		if ( !prefill_wave && rows == 1u )
		{
			constexpr uint32_t WARPS = 4u;
			const uint32_t w1_blocks = (G::kMoeInter + WARPS * 2u - 1u) / (WARPS * 2u);
			if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_moe_b1_w1_w3_act_128, dim3(w1_blocks, routes), 128u, 0u, stream,
					(const uint32_t *)layer->moe_w1, (const uint32_t *)layer->moe_w3, (const uint32_t *)act_in,
					state->packed_weight, state->route_global, state->group_row_offset, state->expert_act,
					G::kLocalExperts, G::kHidden, G::kMoeInter, GELU ? 1u : 0u, layer->swiglu_limit) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			constexpr bool HALF_WARP = G::kMoeInter == 128u;
			constexpr uint32_t W2_COLS = HALF_WARP ? 32u : 8u;
			const uint32_t w2_blocks = (G::kHidden + W2_COLS - 1u) / W2_COLS;
			if ( Gemma4Skl2Launch(HALF_WARP ? GEMMA4SKL2_g4_moe_b1_w2_fin_hw_128 : GEMMA4SKL2_g4_moe_b1_w2_fin_fw_128,
					w2_blocks, 128u, 0u, stream,
					(const uint32_t *)layer->moe_w2, (const uint32_t *)state->expert_act,
					state->route_packed_row, state->route_expert, HAS_SHARED ? state->partial : (const uint16_t *)0, output,
					G::kTopK, G::kLocalExperts, G::kMoeInter, G::kHidden, HAS_SHARED ? 1u : 0u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			return SPARK_STATUS_OK;
		}
		LmLocalExpertRoutes expert_routes;
		ExpertRoutes(state, step, rows, &expert_routes);
		const uint32_t exact = step->commit == 0u ? 1u : 0u;
		const uint32_t local_mean = (routes + G::kExperts - 1u) / G::kExperts;
		const bool use_fast_moe = (exact != 0u) || (!prefill_wave && (rows <= 8u || local_mean <= 3u));
		if ( !use_fast_moe && (prefill_wave || rows >= 16u || routes >= 128u) && (G::kHidden & 63u) == 0u && (G::kMoeInter & 63u) == 0u && G::kLocalExperts <= 256u )
		{
			if ( MoeW1W3ActMma<GELU>(state, layer, act_in, rows, step->multiprocessors, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( G::kHidden >= 256u && G::kLocalExperts <= 256u )
		{
			const uint32_t id = local_mean <= 1u ? GEMMA4SKL2_g4_moe_exact_w1_w3_r4 : GEMMA4SKL2_g4_moe_exact_w1_w3_r8;
			if ( Gemma4Skl2Launch(id, dim3((G::kMoeInter + 7u) / 8u, G::kLocalExperts), 128u, 0u, stream,
					(const uint32_t *)layer->moe_w1, (const uint32_t *)layer->moe_w3, (const uint32_t *)act_in,
					state->packed_weight, state->group_row_offset, state->route_source_token, state->expert_act,
					G::kHidden, G::kMoeInter, GELU ? 1u : 0u, layer->swiglu_limit) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else
		{
			if ( ExpertProjection(expert_routes, layer->moe_w1, act_in, state->expert_gate, 0u, G::kHidden, G::kMoeInter, step, stream) != LM_LAUNCH_OK ||
				ExpertProjection(expert_routes, layer->moe_w3, act_in, state->expert_up, 0u, G::kHidden, G::kMoeInter, step, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_moe_act_packed_256, dim3(LmVecBlocks<GM_THREADS>(G::kMoeInter), routes), GM_THREADS, 0u, stream,
					(const uint32_t *)state->expert_gate, (const uint32_t *)state->expert_up, state->packed_weight,
					state->group_row_offset, G::kLocalExperts, (uint32_t *)state->expert_act, G::kMoeInter,
					GELU ? 1u : 0u, layer->swiglu_limit) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( !use_fast_moe && (prefill_wave || routes >= 8u) && (G::kMoeInter & 63u) == 0u && (G::kHidden & 63u) == 0u && G::kLocalExperts <= 256u )
		{
			if ( MoeDownMma(state, layer, rows, step->multiprocessors, stream) != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( use_fast_moe && G::kMoeInter == 128u && G::kLocalExperts <= 256u )
		{
			if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_moe_exact_w2_k128_256, dim3((G::kHidden + 63u) / 64u, G::kLocalExperts), 256u, 0u, stream,
					(const uint32_t *)layer->moe_w2, (const uint32_t *)state->expert_act,
					state->group_row_offset, state->expert_out, G::kHidden) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( use_fast_moe && G::kMoeInter >= 256u && G::kMoeInter <= 2048u && G::kLocalExperts <= 256u )
		{
			constexpr uint32_t w2_smem = 8u * G::kMoeInter * (uint32_t)sizeof(uint16_t);
			const uint32_t stream_w = local_mean <= 8u ? 1u : 0u;
			if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_moe_exact_w2_gen_128, dim3((G::kHidden + 7u) / 8u, G::kLocalExperts), 128u, w2_smem, stream,
					(const uint32_t *)layer->moe_w2, (const uint32_t *)state->expert_act,
					state->group_row_offset, (uint32_t *)state->expert_out, G::kMoeInter, G::kHidden, stream_w) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		else if ( ExpertProjection(expert_routes, layer->moe_w2, state->expert_act, state->expert_out, 1u, G::kMoeInter, G::kHidden, step, stream) != LM_LAUNCH_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		constexpr uint32_t FIN_FLAGS = (HAS_SHARED ? 1u : 0u) | (G::kLocalExperts == G::kExperts ? 2u : 0u);
		const uint32_t fin_x = rows >= step->multiprocessors ? 1u : LmVecBlocks<GM_THREADS>(G::kHidden);
		if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_moe_local_finalize_256, dim3(fin_x, rows), GM_THREADS, 0u, stream,
				(const uint32_t *)state->expert_out, state->route_packed_row, state->route_expert,
				HAS_SHARED ? (const uint32_t *)state->partial : (const uint32_t *)0, (uint32_t *)output,
				G::kTopK, G::kLocalExperts, G::kHidden, FIN_FLAGS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	template<bool SIGMOID>
	static SparkStatus RouteExperts(State *state, const GemmaLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream, const void *logits_ptr)
	{
		const uint32_t rows = step->rows, routes = rows * G::kTopK;
		const float *aux_f32 = SIGMOID ? layer->expert_bias : layer->expert_scale;
		const uint32_t bf16_in = SIGMOID ? (G::kRouterFloat ? 0u : 1u) : 1u;
		if ( routes <= 256u )
		{
			const uint32_t tile_m = LmLaunchGroupedTileM(rows, G::kTopK, G::kLocalExperts + 1u);
			const uint32_t n_up = (G::kMoeInter + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
			const uint32_t n_down = (G::kHidden + LM_MOE_GEMM_TILE_N - 1u) / LM_MOE_GEMM_TILE_N;
			const uint32_t id = SIGMOID ? GEMMA4SKL2_g4_moe_sigmoid_route_small_256 : GEMMA4SKL2_g4_moe_softmax_route_small_256;
			if ( Gemma4Skl2Launch(id, 1u, GM_THREADS, 0u, stream,
					(const uint8_t *)logits_ptr, aux_f32, rows, G::kExperts, G::kTopK, state->expert_first, G::kLocalExperts,
					G::kRoutedScale, bf16_in, step->route_fault, state->route_expert, state->route_weight, state->route_global,
					state->group_row_offset, state->route_packed_row, state->route_source_token, state->packed_weight,
					tile_m, n_up, state->tile_prefix_up, n_down, state->tile_prefix_down) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			return SPARK_STATUS_OK;
		}
		constexpr uint32_t WARPS = GM_THREADS / LM_WARP_LANES;
		const uint32_t id = SIGMOID ? GEMMA4SKL2_g4_moe_sigmoid_topk_local_256 : GEMMA4SKL2_g4_moe_softmax_topk_local_256;
		if ( Gemma4Skl2Launch(id, (rows + WARPS - 1u) / WARPS, GM_THREADS, 0u, stream,
				(const uint8_t *)logits_ptr, aux_f32, rows, G::kExperts, G::kTopK, state->expert_first, G::kLocalExperts,
				G::kRoutedScale, bf16_in, step->route_fault, state->route_expert, state->route_weight) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return BuildRoutesPacked(state, rows, routes, stream);
	}

	static SparkStatus ExpertRows(State *state, const GemmaLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t rows = step->rows;
		if ( Linear(layer->router_proj, state->attn_full, state->router_logits, rows, G::kHidden, G::kExperts, step, stream) != LM_LAUNCH_OK ||
			RouteExperts<false>(state, layer, step, stream, state->router_logits) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return RunExpertsBody<true, false>(state, layer, step, stream, state->moe_normed, state->partial + (uint64_t)rows * G::kHidden);
	}

	static SparkStatus SigmoidExpertRows(State *state, const GemmaLayer *layer, const SparkStageRunnerStep *step, SparkGpuStream stream)
	{
		const uint32_t rows = step->rows;
		const bool already_projected = state->router_fused_done != 0u;
		state->router_fused_done = 0u;
		if ( !already_projected )
		{
			const int32_t st = G::kRouterFloat ?
				Linear(layer->router_proj, state->normed, state->router_probs, rows, G::kHidden, G::kExperts, step, stream) :
				Linear(layer->router_proj, state->normed, state->router_logits, rows, G::kHidden, G::kExperts, step, stream);
			if ( st != LM_LAUNCH_OK )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if ( RouteExperts<true>(state, layer, step, stream, G::kRouterFloat ? (const void *)state->router_probs : (const void *)state->router_logits) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return RunExpertsBody<false, true>(state, layer, step, stream, state->normed, state->partial + (uint64_t)rows * G::kHidden);
	}

	static SparkStatus Experts(State *state, const Frame &frame, const GemmaLayer &entry) { return ExpertRows(state, &entry, frame.step, frame.stream); }
	static SparkStatus SigmoidExperts(State *state, const Frame &frame, const GemmaLayer &entry) { return SigmoidExpertRows(state, &entry, frame.step, frame.stream); }
	static uint16_t *BranchRows(State *state, const Frame &frame, GemmaBranch branch) { return state->partial + (uint64_t)branch * frame.step->rows * G::kHidden; }

	static SparkStatus Begin(State *state, const SparkStageRunnerStep *step, void *stream, Frame *frame)
	{
		const SparkStatus status = CudaStageCheckTreeBegin(step);
		if ( status != SPARK_STATUS_OK )
			return status;
		state->router_fused_done = 0u;
		return CudaStage<GemmaModel>::Begin(state, step, stream, frame);
	}

	static SparkStatus KeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream_void)
	{
		State *state = (State *)model;
		SparkGpuStream stream = (SparkGpuStream)stream_void;
		const SparkStatus status = CudaStageKeepRowsCheck(state, step, kept);
		if ( status != SPARK_STATUS_OK || step->tree == 0u )
			return status;
		CudaStageKeepMoveViews<typename S::SlidingKvGeometry, GM_THREADS>(state, state->sliding_views, S::kSlidingLayers, 2u * S::kSlidingKv, step->rows, step, kept, stream);
		CudaStageKeepMoveViews<typename S::FullKvGeometry, GM_THREADS>(state, state->full_views, S::kFullLayers, 2u * S::kFullKv, step->rows, step, kept, stream);
		return CudaStageLaunched();
	}

	static SparkStatus EmbedNorm(State *state, const Frame &frame)
	{
		uint16_t *hidden = frame.step->hidden_bf16;
		(void)state;
		LM_LAUNCH((LmHeadRmsNormKernel<GM_THREADS,float>), dim3(1u,frame.step->rows), GM_THREADS, 0, frame.stream,
			hidden, (const float *)0, hidden, frame.step->rows, 1u, G::kHidden, G::kNormEpsilon, 1.0f);
		return SPARK_STATUS_OK;
	}

	static SparkStatus EmbedScale(State *state, const Frame &frame, float scale)
	{
		const uint64_t width = (uint64_t)frame.step->rows * G::kHidden;
		(void)state;
		LM_LAUNCH((LmScaleElementsKernel<uint16_t>), LmVecBlocks<GM_THREADS>(width), GM_THREADS, 0, frame.stream, frame.step->hidden_bf16, width, scale);
		return SPARK_STATUS_OK;
	}

	static SparkStatus RmsNorm(State *state, const Frame &frame, const float *weight)
	{
		constexpr uint32_t FLAGS = G::kNormRoundFirst ? 1u : 0u;
		if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_add_rms_norm_256, frame.step->rows, GM_THREADS, 0u, frame.stream,
				(const uint32_t *)frame.step->hidden_bf16, (uint32_t *)0, weight, (uint32_t *)state->normed,
				G::kHidden, G::kNormEpsilon, FLAGS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus AddRmsNorm(State *state, const Frame &frame, GemmaBranch branch, const float *weight)
	{
		constexpr uint32_t FLAGS = (G::kNormRoundFirst ? 1u : 0u) | 2u;
		if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_add_rms_norm_256, frame.step->rows, GM_THREADS, 0u, frame.stream,
				(const uint32_t *)BranchRows(state, frame, branch), (uint32_t *)frame.step->hidden_bf16, weight,
				(uint32_t *)state->normed, G::kHidden, G::kNormEpsilon, FLAGS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus PostAttnNorm(State *state, const Frame &frame, const GemmaLayer &layer)
	{
		constexpr bool TRIPLE = G::kMoe && !G::kSigmoidRouter;
		constexpr uint32_t FLAGS = (G::kNormRoundFirst ? 1u : 0u) | (TRIPLE ? 4u : 0u);
		if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_post_norm_add_next_256, frame.step->rows, GM_THREADS, 0u, frame.stream,
				(uint32_t *)frame.step->hidden_bf16, (const uint32_t *)state->partial, layer.post_attn_norm, (const float *)0,
				layer.pre_ff_norm, (uint32_t *)state->normed,
				TRIPLE ? layer.router_scale : (const float *)0, TRIPLE ? (uint32_t *)state->attn_full : (uint32_t *)0,
				TRIPLE ? layer.pre_ff_norm_2 : (const float *)0, TRIPLE ? (uint32_t *)state->moe_normed : (uint32_t *)0,
				G::kHidden, G::kPostEpsilon, G::kNormEpsilon, TRIPLE ? (float)(1.0 / sqrt((double)G::kHidden)) : 1.0f, FLAGS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus PostFfnNorm(State *state, const Frame &frame, const GemmaLayer &layer, const float *next_norm)
	{
		const uint32_t rows = frame.step->rows;
		if constexpr ( G::kMoe )
		{
			if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_moe_combine_next_256, rows, GM_THREADS, 0u, frame.stream,
					(uint32_t *)frame.step->hidden_bf16, (const uint32_t *)state->partial,
					(const uint32_t *)(state->partial + (uint64_t)rows * G::kHidden),
					layer.post_ff_norm_1, layer.post_ff_norm_2, layer.post_ff_norm, layer.layer_scalar,
					next_norm, next_norm != 0 ? (uint32_t *)state->normed : (uint32_t *)0,
					G::kHidden, G::kPostEpsilon, G::kNormEpsilon, G::kNormRoundFirst ? 1u : 0u) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			return SPARK_STATUS_OK;
		}
		constexpr uint32_t FLAGS = (G::kNormRoundFirst ? 1u : 0u) | (G::kLayerScalar ? 2u : 0u);
		if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_post_norm_add_next_256, rows, GM_THREADS, 0u, frame.stream,
				(uint32_t *)frame.step->hidden_bf16, (const uint32_t *)state->partial, layer.post_ff_norm,
				G::kLayerScalar ? layer.layer_scalar : (const float *)0,
				next_norm, next_norm != 0 ? (uint32_t *)state->normed : (uint32_t *)0,
				(const float *)0, (uint32_t *)0, (const float *)0, (uint32_t *)0,
				G::kHidden, G::kPostEpsilon, G::kNormEpsilon, 1.0f, FLAGS) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus AddRows(State *state, const Frame &frame, GemmaBranch branch)
	{
		const uint64_t width = (uint64_t)frame.step->rows * G::kHidden;
		LM_LAUNCH((LmAddElementsKernel), LmVecBlocks<GM_THREADS>(width), GM_THREADS, 0, frame.stream, frame.step->hidden_bf16, BranchRows(state, frame, branch), width);
		return SPARK_STATUS_OK;
	}

	static SparkStatus AllReduce(State *state, const Frame &frame, GemmaBranch branch, uint32_t blocks)
	{
		uint16_t *rows = BranchRows(state, frame, branch);
		return CudaStageRound(state, frame.stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, blocks * frame.step->rows, 0u, rows, rows);
	}

	static SparkStatus LayerDone(State *state, const Frame &frame, uint32_t index)
	{
		SparkStatus status = SPARK_STATUS_OK;
		if ( state->tap_slab != 0 && state->tap_output[index] >= 0 )
		{
			LM_LAUNCH((LmCopyRowsStridedKernel<GM_THREADS>), dim3(LmGridBlocks<GM_THREADS>(G::kHidden), frame.step->rows), GM_THREADS, 0, frame.stream,
				frame.step->hidden_bf16, state->tap_slab + (uint64_t)frame.step->dispatch_row_offset * state->tap_stride +
				(uint64_t)state->tap_output[index] * G::kHidden, frame.step->rows, G::kHidden, state->tap_stride);
			status = CudaStageLaunched();
		}
		if ( status == SPARK_STATUS_OK )
			CudaStageLayerDone(state, index);
		return status;
	}

	static uint64_t Plan(State *state, uint8_t *base, uint32_t lane)
	{
		const uint64_t rows = state->max_rows, width = rows * G::kHidden * sizeof(uint16_t), routes = rows * G::kTopK;
		const uint64_t groups = G::kMoe ? G::kLocalExperts + 2u : 0u;
		const CudaStageSlice plan[] =
		{
			{ (void **)&state->normed, width },
			{ (void **)&state->partial, G::kMoe ? 2u * width : width },
			{ (void **)&state->attn_local, rows * (S::kMaxFused / state->tp_degree) * sizeof(uint16_t) },
			{ (void **)&state->attn_gathered, rows * S::kMaxFused * sizeof(uint16_t) },
			{ (void **)&state->attn_full, rows * S::kMaxFused * sizeof(uint16_t) },
			{ (void **)&state->query, rows * S::kMaxQ * sizeof(uint16_t) },
			{ (void **)&state->key, rows * S::kMaxKv * sizeof(uint16_t) },
			{ (void **)&state->value, rows * S::kMaxKv * sizeof(uint16_t) },
			{ (void **)&state->slot, rows * 2u * S::kMaxKv * sizeof(uint16_t) },
			{ (void **)&state->send, (uint64_t)state->tp_degree * state->record_stride * sizeof(float) },
			{ (void **)&state->received, (uint64_t)state->tp_degree * state->record_stride * sizeof(float) },
			{ (void **)&state->merged, rows * (S::kMaxQ / state->tp_degree) * sizeof(uint16_t) },
			{ (void **)&state->gate_logits, G::kOutputGate ? rows * (S::kMaxQ / state->tp_degree) * sizeof(uint16_t) : G::kHeadGate ? rows * S::kMaxGateRows * sizeof(uint16_t) : 0u },
			{ (void **)&state->gate_up, rows * 2u * state->ffn_rows * sizeof(uint16_t) },
			{ (void **)&state->intermediate, rows * state->ffn_rows * sizeof(uint16_t) },
			{ (void **)&state->full_inv_freq, lane == 0u ? (G::kFullDim / 2u + G::kSlidingDim / 2u) * sizeof(float) : 0u },
			{ (void **)&state->moe_normed, G::kMoe ? width : 0u },
			{ (void **)&state->router_logits, rows * G::kExperts * sizeof(uint16_t) },
			{ (void **)&state->router_probs, rows * G::kExperts * sizeof(float) },
			{ (void **)&state->route_expert, routes * sizeof(uint32_t) },
			{ (void **)&state->route_global, routes * sizeof(uint32_t) },
			{ (void **)&state->route_weight, routes * sizeof(float) },
			{ (void **)&state->group_row_offset, groups * sizeof(uint32_t) },
			{ (void **)&state->route_packed_row, routes * sizeof(uint32_t) },
			{ (void **)&state->route_source_token, routes * sizeof(uint32_t) },
			{ (void **)&state->tile_prefix_up, groups * sizeof(uint32_t) },
			{ (void **)&state->tile_prefix_down, groups * sizeof(uint32_t) },
			{ (void **)&state->packed_weight, routes * sizeof(float) },
			{ (void **)&state->expert_gate, routes * G::kMoeInter * sizeof(uint16_t) },
			{ (void **)&state->expert_up, routes * G::kMoeInter * sizeof(uint16_t) },
			{ (void **)&state->expert_act, routes * G::kMoeInter * sizeof(uint16_t) },
			{ (void **)&state->expert_out, routes * G::kHidden * sizeof(uint16_t) },
			{ (void **)&state->kv_error, lane == 0u ? sizeof(LmKvAccessError) : 0u },
		};
		return CudaStagePlace(plan, base);
	}

	static SparkStatus Prepare(State *state, const SparkStageRunnerConfiguration *configuration)
	{
		(void)configuration;
		for ( uint32_t index = 0u; index < G::kLayers; ++index )
			state->tap_output[index] = -1;
		return SPARK_STATUS_OK;
	}

	static SparkStatus Shape(State *state)
	{
		const uint64_t full = LmGqaShardRecordFloats(G::kFullHeads, G::kFullDim, state->tp_degree);
		const uint64_t sliding = LmGqaShardRecordFloats(G::kSlidingHeads, G::kSlidingDim, state->tp_degree);
		state->record_stride = CudaStageRecordStride(state->max_rows, full > sliding ? full : sliding, G::kHidden);
		return SPARK_STATUS_OK;
	}

	static uint32_t Accepts(const SparkStageRunnerConfiguration *configuration) { return configuration->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u; }

	static SparkStatus Config(State *state, const SparkStageRunnerConfiguration *configuration)
	{
		const CudaStagePackCheck checks[] =
		{
			{ "tp_degree", configuration->tp_degree }, { "tp_rank", configuration->tp_rank }, { "hidden", G::kHidden }, { "layers", G::kLayers },
			{ "vocab_rows", G::kVocab / configuration->tp_degree }, { "sliding_window", G::kWindow }
		};
		SparkStatus status = CudaStagePackExpect(G::Tag(), &state->pack, checks);
		if ( status != SPARK_STATUS_OK )
			return status;
		if ( SparkNamedPackConfigU32(&state->pack, "ffn_rows", &state->ffn_rows) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( state->ffn_rows == 0u || state->ffn_rows % 64u != 0u )
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		if ( G::kMoe )
		{
			const uint32_t expected_first = G::kLocalExperts == G::kExperts ? 0u : configuration->tp_rank * G::kLocalExperts;
			const CudaStagePackCheck moe[] =
			{
				{ "experts", G::kExperts }, { "local_experts", G::kLocalExperts }, { "expert_first", expected_first }, { "top_k", G::kTopK }
			};
			status = CudaStagePackExpect(G::Tag(), &state->pack, moe);
			if ( status != SPARK_STATUS_OK )
				return status;
			state->expert_first = expected_first;
		}
		return SPARK_STATUS_OK;
	}

	static SparkStatus Head(State *state, SparkStageRunnerModelGeometry *geometry)
	{
		geometry->tree_verify = 1u;
		geometry->head_norm_round_first = G::kNormRoundFirst ? 1u : 0u;
		geometry->logit_softcap = G::kLogitSoftcap;
		geometry->logit_scale = G::kLogitScale;
		if constexpr ( G::kEmbedAliasCount != 0u )
		{
			geometry->embed_alias_first = G::kEmbedAliasFirst;
			geometry->embed_alias_count = G::kEmbedAliasCount;
			geometry->embed_alias_row = G::kEmbedAliasRow;
		}
		return CudaStage<GemmaModel>::HeadCheck(state, geometry, !G::kUntiedHead, false, false);
	}

	static SparkStatus LayerTensors(State *state, uint32_t index, CudaStageTensors *tensors)
	{
		GemmaLayer *layer = &state->layers[index];
		const bool full = S::Full(index);
		const uint64_t hidden = G::kHidden, norm = hidden * sizeof(float);
		char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
		uint64_t offset, bytes;
		uint32_t gate_rows = 0u;
		snprintf(key, sizeof(key), "layers.%u.ffn_gate_up", index);
		layer->gate_up_rows = 0u;
		if ( SparkNamedPackTensorRange(&state->pack, G::Tag(), key, "bf16", &offset, &bytes, &layer->gate_up_rows) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		tensors->Add("attn_qkv", "bf16", (uint64_t)((full ? S::kFullFused : S::kSlidingFused) / state->tp_degree) * hidden * sizeof(uint16_t), &layer->qkv);
		tensors->Add("attn_out", "bf16", hidden * ((full ? S::kFullQ : S::kSlidingQ) / state->tp_degree) * sizeof(uint16_t), &layer->out);
		tensors->Add("ffn_gate_up", "bf16", (uint64_t)layer->gate_up_rows * hidden * sizeof(uint16_t), &layer->gate_up);
		tensors->Add("ffn_down", "bf16", hidden * (layer->gate_up_rows / 2u) * sizeof(uint16_t), &layer->down);
		tensors->Add("input_norm", "f32", norm, &layer->input_norm);
		if ( !G::kPreNorm )
			tensors->Add("post_attn_norm", "f32", norm, &layer->post_attn_norm);
		tensors->Add("pre_ff_norm", "f32", norm, &layer->pre_ff_norm);
		if ( !G::kPreNorm )
			tensors->Add("post_ff_norm", "f32", norm, &layer->post_ff_norm);
		if ( G::kLayerScalar )
			tensors->Add("layer_scalar", "f32", (uint64_t)sizeof(float), &layer->layer_scalar);
		if ( G::kQkNormWeighted )
		{
			tensors->Add("attn_q_norm", "f32", (uint64_t)(full ? G::kFullDim : G::kSlidingDim) * sizeof(float), &layer->q_norm);
			tensors->Add("attn_k_norm", "f32", (uint64_t)(full ? G::kFullDim : G::kSlidingDim) * sizeof(float), &layer->k_norm);
		}
		if ( G::kOutputGate )
			tensors->Add("attn_gate", "bf16", ((full ? S::kFullQ : S::kSlidingQ) / state->tp_degree) * hidden * sizeof(uint16_t), &layer->gate);
		if ( G::kHeadGate )
		{
			snprintf(key, sizeof(key), "layers.%u.attn_gate", index);
			if ( SparkNamedPackTensorRange(&state->pack, G::Tag(), key, "bf16", &offset, &bytes, &gate_rows) != SPARK_STATUS_OK )
				SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
			if ( gate_rows != (full ? S::kFullGateRows : S::kSlidingGateRows) )
			{
				fprintf(stderr, "%s: layer %u attn_gate has %u rows, the rank's padded head count is %u\n", G::Tag(), index, gate_rows,
					full ? S::kFullGateRows : S::kSlidingGateRows);
				SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
			}
			tensors->Add("attn_gate", "bf16", (uint64_t)gate_rows * hidden * sizeof(uint16_t), &layer->gate);
		}
		if ( (G::kSigmoidRouter && index >= G::kFirstMoeLayer) || (G::kMoe && !G::kSigmoidRouter) )
		{
			const uint64_t experts = (uint64_t)G::kLocalExperts * G::kMoeInter * hidden * sizeof(uint16_t);
			tensors->Add("router_proj", "bf16", (uint64_t)G::kExperts * hidden * sizeof(uint16_t), &layer->router_proj);
			if ( G::kSigmoidRouter )
				tensors->Add("expert_bias", "f32", (uint64_t)G::kExperts * sizeof(float), &layer->expert_bias);
			else
			{
				tensors->Add("router_scale", "f32", norm, &layer->router_scale);
				tensors->Add("expert_scale", "f32", (uint64_t)G::kExperts * sizeof(float), &layer->expert_scale);
			}
			tensors->Add("moe_w1", "bf16", experts, &layer->moe_w1);
			tensors->Add("moe_w3", "bf16", experts, &layer->moe_w3);
			tensors->Add("moe_w2", "bf16", experts, &layer->moe_w2);
			if ( !G::kSigmoidRouter )
			{
				tensors->Add("post_ff_norm_1", "f32", norm, &layer->post_ff_norm_1);
				tensors->Add("pre_ff_norm_2", "f32", norm, &layer->pre_ff_norm_2);
				tensors->Add("post_ff_norm_2", "f32", norm, &layer->post_ff_norm_2);
			}
		}
		return SPARK_STATUS_OK;
	}

	static SparkStatus LayerBound(State *state, uint32_t index)
	{
		GemmaLayer *layer = &state->layers[index];
		layer->ffn_rows = layer->gate_up_rows / 2u;
		if ( layer->gate_up_rows % 128u != 0u || layer->ffn_rows == 0u || layer->ffn_rows > state->ffn_rows )
		{
			fprintf(stderr, "%s: layer %u ffn_gate_up has %u rows; a rank holds gate|up in 64-row blocks of at most %u rows each\n", G::Tag(),
				index, layer->gate_up_rows, state->ffn_rows);
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		}
		return SPARK_STATUS_OK;
	}

	static SparkStatus Arrange(State *state)
	{
		uint32_t sliding = 0u, full = 0u;
		for ( uint32_t index = 0u; index < G::kLayers; ++index )
		{
			GemmaLayer *layer = &state->layers[index];
			layer->kv_index = S::Full(index) ? full++ : sliding++;
			layer->window = S::Window(index);
			layer->swiglu_limit = S::SwigluLimit(index);
		}
		return SPARK_STATUS_OK;
	}

	static SparkStatus Upload(State *state)
	{
		float inv_freq[G::kFullDim / 2u];
		for ( uint32_t pair = 0u; pair < G::kFullDim / 2u; ++pair )
		{
			if constexpr ( G::kFullRopePairs != 0u )
				inv_freq[pair] = pair < G::kFullRopePairs ? (float)(1.0 / pow((double)G::kFullTheta, 2.0 * pair / (double)G::kFullDim)) : 0.0f;
			else
				inv_freq[pair] = 0.0f;
		}
		if constexpr ( G::kYarnFactor > 1.0f )
		{
			const SparkRopePlanDomain yarn = { G::kFullTheta, G::kYarnFactor, G::kYarnOriginal, G::kYarnBetaFast, G::kYarnBetaSlow, G::kFullRopeScale,
				S::kFullRopeWidth };
			memset(inv_freq, 0, sizeof(inv_freq));
			SparkRopePlanBuildYarnInvFrequency(&yarn, inv_freq);
			if ( SparkRopePlanYarnTableIsValid(&yarn, inv_freq) == 0u )
			{
				fprintf(stderr, "%s: the YaRN inverse-frequency table is invalid\n", G::Tag());
				SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
			}
		}
		if ( Gemma4Skl2Launch(GEMMA4SKL2_g4_init_sliding_inv_freq_256, 1u, GM_THREADS, 0u, (SparkGpuStream)0,
				state->full_inv_freq + (G::kFullDim / 2u), G::kSlidingDim / 2u, G::kSlidingDim, log2f(G::kSlidingTheta)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( SparkGpuMemcpy(state->full_inv_freq, inv_freq, sizeof(inv_freq), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		return SPARK_STATUS_OK;
	}

	static SparkStatus TapPlan(void *model, const SparkStageRunnerTapPlan *plan)
	{
		State *state = (State *)model;
		if ( state == 0 )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		return CudaStageTapPlanApply(G::Tag(), "a layer output is its residual after the feed-forward add", plan, state->tap_output, G::kLayers,
			&state->tap_slab, &state->tap_stride);
	}

	static uint32_t ReportFields(const State *state, CudaStageReportField *fields)
	{
		return CudaStageStandardReport(state, fields, state->ffn_rows, state->expert_first);
	}
};

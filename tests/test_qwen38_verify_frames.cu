#include "modules/qwen38_27b_resident_decode_stage/source/spark_qwen38_27b_stage_model.c"
#include "modules/qwen38_max_resident_decode_stage/source/spark_qwen38_max_stage_model.c"
#include "modules/qwen38_flash_resident_decode_stage/source/spark_qwen38_flash_stage_model.c"
#include "sparkpipe/spark_model_serving_adapter.h"
#include "sparkpipe/spark_speculation_tree_frame.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "tests/cuda/verify_frames_common.cuh"
#include "tests/cuda/test_family_geometries.cuh"
#include "tests/cuda/legacy_cpp_shims.cuh"

template<class G>
struct QwenHybridShape : QwenHybridLayout<G>
{
	using Kv = LmKvHeads<16u, G::kKvHeads, G::kHeadDim, G::kPageSlots>;
	using IndexKv = LmKvGeometry<QwenHybridLayout<G>::kIndexer ? G::kIndexDim * 2u : 16u, G::kPageSlots / G::kIndexRatio, true>;
};

template<class G, class = void> struct QwenTestExpertCodec { static constexpr uint32_t value = 0u; };
template<class G> struct QwenTestExpertCodec<G, std::void_t<decltype(G::kExpertCodec)>> { static constexpr uint32_t value = G::kExpertCodec; };
template<class G, class = void> struct QwenTestPleCodec { static constexpr uint32_t value = 0u; };
template<class G> struct QwenTestPleCodec<G, std::void_t<decltype(G::kPleTableCodec)>> { static constexpr uint32_t value = G::kPleTableCodec; };

template<class G>
struct QwenHybridModel
{
	using S = QwenHybridShape<G>;
	static constexpr bool kTreeVerify = !S::kPle && !S::kIndexer && G::kVerifyRows != 0u;
	static const SparkGpuStageSpec *Spec(void)
	{
		static QwenHybridConfig cfg;
		static CudaStageKvViewDesc kv[2];
		static SparkGpuStageSpec spec;
		static bool init = false;
		if ( !init )
		{
			memset(&cfg, 0, sizeof(cfg));
			cfg.tp_degree = G::kTpDegree; cfg.hidden = G::kHidden; cfg.layers = G::kLayers; cfg.vocab = G::kVocab;
			cfg.period = G::kPeriod; cfg.phase = G::kPhase; cfg.gdn_key_heads = G::kGdnKeyHeads; cfg.gdn_value_heads = G::kGdnValueHeads;
			cfg.heads = G::kHeads; cfg.kv_heads = G::kKvHeads; cfg.head_dim = G::kHeadDim; cfg.rope_dim = G::kRopeDim;
			cfg.page_slots = G::kPageSlots; cfg.verify_rows = G::kVerifyRows; cfg.experts = G::kExperts; cfg.local_experts = G::kLocalExperts;
			cfg.top_k = G::kTopK; cfg.moe_inter = G::kMoeInter; cfg.shared_rows = G::kSharedRows; cfg.streams = G::kStreams;
			cfg.hc_low_rank = G::kHcLowRank; cfg.ple_layer = G::kPleLayer; cfg.ple_orders = G::kPleOrders;
			cfg.ple_heads_per_order = G::kPleHeadsPerOrder; cfg.ple_head_dim = G::kPleHeadDim; cfg.ple_conv = G::kPleConv;
			cfg.ple_dilation = G::kPleDilation; cfg.ple_eos = G::kPleEos; cfg.index_heads = G::kIndexHeads; cfg.index_dim = G::kIndexDim;
			cfg.index_budget = G::kIndexBudget; cfg.index_ratio = G::kIndexRatio; cfg.expert_codec = QwenTestExpertCodec<G>::value;
			cfg.ple_table_codec = QwenTestPleCodec<G>::value; cfg.rank_heads = G::kRankHeads ? 1u : 0u; cfg.moe = G::kMoe ? 1u : 0u;
			cfg.gdn_sigmoid_gate = G::kGdnSigmoidGate ? 1u : 0u; cfg.rope_rounded_terms = G::kRopeRoundedTerms ? 1u : 0u;
			cfg.tied_head = G::kTiedHead ? 1u : 0u; cfg.rope_theta = G::kRopeTheta;
			cfg.tag = G::Tag(); cfg.name = G::Name(); cfg.dump_env = G::DumpEnv(); cfg.report_tag = G::ReportTag();
			QwenInitSpec(kv, &spec, &cfg);
			init = true;
		}
		return &spec;
	}
	static const SparkStageRunnerModelInterface *Interface(void) { return SparkQwen38_27bStageModel(); }
	static SparkStatus Size(QwenHybridState *s) { QwenBase(s)->spec = Spec(); return SparkGpuStageSize(Spec(), s); }
	static SparkStatus Shape(QwenHybridState *s) { QwenBase(s)->spec = Spec(); return QwenShapeFn(s); }
	static uint64_t Plan(QwenHybridState *s, uint8_t *base, uint32_t lane) { QwenBase(s)->spec = Spec(); return QwenPlan(s, base, lane); }
	static SparkStatus Allocate(QwenHybridState *s) { QwenBase(s)->spec = Spec(); return SparkGpuStageAllocate(Spec(), s); }
	static uint64_t RecurrentBytes(const QwenHybridState *s)
	{
		CudaStageRecurrent parts[CUDA_STAGE_MAX_RECURRENT];
		return CudaStageRecurrentBytes(parts, QwenRecurrentPartsFn(s, parts));
	}
	static SparkStatus AttachKv(QwenHybridState *s, const SparkStageRunnerKv *kv) { return SparkGpuStageAttachKv(s, kv); }
	static SparkStatus Step(QwenHybridState *s, const SparkStageRunnerStep *step, void *stream) { return QwenStep(s, step, stream); }
	static SparkStatus KeepRows(QwenHybridState *s, const SparkStageRunnerStep *step, const uint32_t *kept, void *stream) { return QwenKeepRows(s, step, kept, stream); }
	static uint32_t GraphKey(QwenHybridState *s, const SparkStageRunnerStep *step) { return QwenGraphKey(s, step); }
	static uint32_t Exact(const SparkStageRunnerStep *step) { return QwenExact(step); }
	static SparkStatus RecurrentCopy(QwenHybridState *s, uint32_t to_buf, uint32_t slot, void *buf, uint64_t bytes, void *stream)
	{
		return SparkGpuStageRecurrentCopy(s, to_buf, slot, buf, bytes, stream);
	}
};

#define VF_MAX_FRAME SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE
#define VF_SLOTS 16u
#define VF_PAGES 8u
#define VF_PREFIX 160u
#define VF_OTHER_PREFIX 100u
#define VF_FILL_ROWS 16u
#define VF_FFN 512u
#define VF_TREE_ROWS 8u
#define VF_TREE_TOLERANCE 0.05f

struct Small27b : Qwen38_27bGeometry<16u>
{
	static constexpr uint32_t kTpDegree = 1u;
	static constexpr uint32_t kHidden = 1024u;
	static constexpr uint32_t kLayers = 4u;
	static constexpr uint32_t kGdnKeyHeads = 2u;
	static constexpr uint32_t kGdnValueHeads = 4u;
	static constexpr uint32_t kHeads = 4u;
	static constexpr uint32_t kKvHeads = 1u;
	static const char *Tag(void) { return "qwen3.8-27b"; }
};

struct SmallMax : Qwen38MaxGeometry<SPARK_QWEN38_MAX_STAGE_TP_DEGREE>
{
	static constexpr uint32_t kTpDegree = 1u;
	static constexpr uint32_t kHidden = 1024u;
	static constexpr uint32_t kLayers = 4u;
	static constexpr uint32_t kGdnKeyHeads = 2u;
	static constexpr uint32_t kGdnValueHeads = 4u;
	static constexpr uint32_t kHeads = 4u;
	static constexpr uint32_t kKvHeads = 1u;
	static constexpr uint32_t kExperts = 32u;
	static constexpr uint32_t kLocalExperts = 32u;
	static constexpr uint32_t kMoeInter = 256u;
	static constexpr uint32_t kSharedRows = 256u;
	static const char *Tag(void) { return "qwen3.8-max"; }
};

struct SmallFlash : Qwen38FlashGeometry<SPARK_QWEN38_FLASH_STAGE_TP_DEGREE, QWEN38_FLASH_EXPERT_CODEC, QWEN38_FLASH_PLE_TABLE_CODEC>
{
	static constexpr uint32_t kTpDegree = 1u;
	static constexpr uint32_t kHidden = 1280u;
	static constexpr uint32_t kLayers = 4u;
	static constexpr uint32_t kGdnKeyHeads = 2u;
	static constexpr uint32_t kGdnValueHeads = 4u;
	static constexpr uint32_t kHeads = 4u;
	static constexpr uint32_t kKvHeads = 1u;
	static constexpr uint32_t kExperts = 32u;
	static constexpr uint32_t kLocalExperts = 32u;
	static constexpr uint32_t kMoeInter = 128u;
	static constexpr uint32_t kHcLowRank = 128u;
	static constexpr uint32_t kPleHeadDim = 80u;
	static constexpr uint32_t kIndexBudget = 64u;
	static const char *Tag(void) { return "qwen3.8-flash"; }
};

static_assert(QwenHybridShape<SmallFlash>::kPleColumns * SmallFlash::kPleHeadDim == SmallFlash::kHidden, "the n-gram heads tile the hidden width");
static_assert(VF_PREFIX / SmallFlash::kIndexRatio > QwenHybridShape<SmallFlash>::kIndexBlocks, "the frames start where the indexer selects blocks");

static void Need(int condition, const char *model, const char *what, uint32_t a, uint32_t b, uint32_t c)
{
	if ( condition )
		return;
	printf("FAIL %s: %s (%u %u %u)\n", model, what, a, b, c);
	exit(1);
}

static uint8_t *Bytes(uint64_t count, uint32_t kind)
{
	std::vector<uint8_t> host(count);
	void *device = 0;
	const uint32_t seed = vf_seed++;
	for ( uint64_t index = 0u; index < count; ++index )
	{
		const uint32_t z = Mix(seed * 0x9e3779b9u + (uint32_t)index);
		host[index] = kind == 0u ? (uint8_t)(((z & 1u) << 7u) | ((3u + (z >> 1u) % 8u) << 3u) | ((z >> 8u) & 7u)) :
			kind == 1u ? (uint8_t)z : (uint8_t)(0x30u + (z >> 4u) % 16u);
	}
	Need(cudaMalloc(&device, count) == cudaSuccess && cudaMemcpy(device, host.data(), count, cudaMemcpyHostToDevice) == cudaSuccess,
		"weights", "byte tensor allocates", (uint32_t)count, 0u, 0u);
	return (uint8_t *)device;
}

template<class G>
static void Experts(uint64_t rows, uint64_t columns, const uint8_t **payload, const uint8_t **scale)
{
	if constexpr ( G::kExpertCodec == SPARK_WEIGHT_CODEC_BF16 )
	{
		*payload = (const uint8_t *)Matrix((uint64_t)G::kLocalExperts * rows, columns);
		*scale = 0;
		return;
	}
	const uint64_t scale_bytes = SparkWeightCodecScaleBytes(SPARK_WEIGHT_CODEC_NVFP4_E2M1, G::kLocalExperts, rows, columns);
	uint8_t *scales = Bytes(scale_bytes, 2u);
	const float *global = Tensor<float>(G::kLocalExperts, 0.0f, 0.5f / sqrtf((float)columns));
	Need(cudaMemcpy(scales, global, G::kLocalExperts * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess, "weights", "expert scales copy", 0u, 0u, 0u);
	*payload = Bytes(SparkWeightCodecPayloadBytes(SPARK_WEIGHT_CODEC_NVFP4_E2M1, G::kLocalExperts * rows, columns), 1u);
	*scale = scales;
}

template<class G>
struct VfRig
{
	using M = QwenHybridModel<G>;
	using S = QwenHybridShape<G>;
	using State = QwenHybridState;
	static constexpr uint64_t kKvRegion = (uint64_t)S::kAttnLayers * VF_SLOTS * VF_PAGES * S::Kv::kPageBytes;
	static constexpr uint64_t kIndexRegion = S::kIndexer ? (uint64_t)S::kAttnLayers * VF_SLOTS * VF_PAGES * S::IndexKv::kPageBytes : 0u;
	State *state;
	VfBus bus;
	SparkStageRunnerServices services;
	cudaStream_t stream;
	uint32_t multiprocessors;
	uint8_t *kv, *index_kv, *recurrent_buffer;
	uint32_t *page_table, *positions, *context, *sequence_of_row, *row_begin, *row_indices, *recurrent, *kept, *tokens;
	uint32_t *tree_slots, *forks, *offsets, *parents, *loads, *saves, *path_begin;
	uint16_t *hidden;
	uint32_t host_context[VF_SLOTS];
	uint32_t host_slots[VF_MAX_FRAME], host_parents[VF_MAX_FRAME];
	uint32_t linear_bytes;
	uint64_t recurrent_bytes;
	SparkStageRunnerStep last;
	std::vector<uint32_t> frame_tables[7];

	void Linear(uint64_t rows, uint64_t columns, const uint8_t **weight, const float **scale)
	{
		if ( linear_bytes == 2u )
		{
			*weight = (const uint8_t *)Matrix(rows, columns);
			*scale = 0;
			return;
		}
		*weight = Bytes(rows * columns, 0u);
		*scale = Tensor<float>(rows * ((columns + QH_SCALE_K - 1u) / QH_SCALE_K), 0.3f / sqrtf((float)columns), 0.6f / sqrtf((float)columns));
	}

	void Layer(QwenHybridLayer *layer, uint32_t index)
	{
		if ( !S::kHyper )
		{
			layer->input_norm = Norm(G::kHidden);
			layer->post_norm = Norm(G::kHidden);
		}
		for ( uint32_t part = 0u; part < 2u && S::kHyper; ++part )
		{
			layer->hc_norm[part] = Norm(S::kResidual);
			layer->hc_down[part] = Matrix(G::kHcLowRank, S::kResidual);
			layer->hc_up[part] = Matrix(S::kResidual, G::kHcLowRank);
			layer->hc_inject[part] = Tensor<uint16_t>((uint64_t)G::kStreams * S::kResidual, 0.5f / sqrtf((float)S::kResidual), 0.0f);
		}
		if ( index % G::kPeriod == G::kPhase )
		{
			Linear(S::kQkvWidth, G::kHidden, &layer->mix_weight, &layer->mix_scale);
			Linear(G::kHidden, S::kQWidth, &layer->out_weight, &layer->out_scale);
			layer->q_norm = Norm(G::kHeadDim);
			layer->k_norm = Norm(G::kHeadDim);
			if ( S::kIndexer )
			{
				layer->index_qk = Matrix(S::kIndexWidth, G::kHidden);
				layer->index_q_norm = Norm(G::kIndexDim);
				layer->index_k_norm = Norm(G::kIndexDim);
			}
		}
		else
		{
			Linear(2u * state->gdn_qk + 2u * state->gdn_v, G::kHidden, &layer->mix_weight, &layer->mix_scale);
			Linear(G::kHidden, state->gdn_v, &layer->out_weight, &layer->out_scale);
			layer->gdn_ba = Matrix(2u * state->gdn_heads, G::kHidden);
			layer->gdn_conv = Tensor<uint16_t>((uint64_t)state->gdn_channels * QH_CONV, 0.5f, 0.0f);
			layer->gdn_norm = Tensor<uint16_t>(QH_VALUE_DIM, 0.2f, 1.0f);
			layer->gdn_a_log = Tensor<float>(state->gdn_heads, 0.5f, 0.0f);
			layer->gdn_dt_bias = Tensor<float>(state->gdn_heads, 0.5f, 0.0f);
		}
		if constexpr ( G::kMoe )
		{
			layer->moe_router = Matrix(G::kExperts, G::kHidden);
			Experts<G>(G::kMoeInter, G::kHidden, &layer->moe_w1, &layer->moe_w1_scale);
			Experts<G>(G::kMoeInter, G::kHidden, &layer->moe_w3, &layer->moe_w3_scale);
			Experts<G>(G::kHidden, G::kMoeInter, &layer->moe_w2, &layer->moe_w2_scale);
			layer->moe_shared_gate_up = Matrix(2u * G::kSharedRows, G::kHidden);
			layer->moe_shared_down = Matrix(G::kHidden, G::kSharedRows);
			layer->moe_shared_gate = Tensor<uint16_t>(G::kHidden, 1.0f / sqrtf((float)G::kHidden), 0.0f);
		}
		else
		{
			Linear(2u * state->ffn_rows, G::kHidden, &layer->ffn_gate_up, &layer->ffn_gate_up_scale);
			Linear(G::kHidden, state->ffn_rows, &layer->ffn_down, &layer->ffn_down_scale);
		}
	}

	void Ple(void)
	{
		std::vector<int64_t> multipliers(G::kPleOrders + 1u), primes(S::kPleColumns), offsets(S::kPleColumns);
		int64_t rows = 0;
		void *device[3] = { 0, 0, 0 };
		for ( uint32_t order = 0u; order <= G::kPleOrders; ++order )
			multipliers[order] = 1000003 + 7919 * (int64_t)order;
		for ( uint32_t column = 0u; column < S::kPleColumns; ++column )
		{
			primes[column] = 61 + 6 * (int64_t)column;
			offsets[column] = rows;
			rows += primes[column];
		}
		state->ple_table_first = 0u;
		state->ple_table_rows = (uint32_t)rows;
		state->ple_key_weight = Matrix(S::kResidual, G::kHidden);
		state->ple_value_weight = Matrix(G::kHidden, G::kHidden);
		state->ple_norm_key = Norm(S::kResidual);
		state->ple_norm_query = Norm(S::kResidual);
		state->ple_norm_conv = Norm(S::kResidual);
		state->ple_conv_weight = Tensor<uint16_t>((uint64_t)S::kResidual * G::kPleConv, 0.5f, 0.0f);
		if constexpr ( G::kPleTableCodec == SPARK_WEIGHT_CODEC_BF16 )
		{
			state->ple_table = (const uint8_t *)Tensor<uint16_t>((uint64_t)rows * G::kPleHeadDim, 0.5f, 0.0f);
			state->ple_table_scale = 0;
		}
		else
		{
			state->ple_table = Bytes((uint64_t)rows * G::kPleHeadDim, 0u);
			state->ple_table_scale = Tensor<float>(1u, 0.0f, 0.5f);
		}
		Need(cudaMalloc(&device[0], multipliers.size() * sizeof(int64_t)) == cudaSuccess &&
			cudaMalloc(&device[1], primes.size() * sizeof(int64_t)) == cudaSuccess && cudaMalloc(&device[2], offsets.size() * sizeof(int64_t)) == cudaSuccess &&
			cudaMemcpy(device[0], multipliers.data(), multipliers.size() * sizeof(int64_t), cudaMemcpyHostToDevice) == cudaSuccess &&
			cudaMemcpy(device[1], primes.data(), primes.size() * sizeof(int64_t), cudaMemcpyHostToDevice) == cudaSuccess &&
			cudaMemcpy(device[2], offsets.data(), offsets.size() * sizeof(int64_t), cudaMemcpyHostToDevice) == cudaSuccess, G::Tag(),
			"the n-gram tables load", 0u, 0u, 0u);
		state->ple_multipliers = (const int64_t *)device[0];
		state->ple_vocab_sizes = (const int64_t *)device[1];
		state->ple_offsets = (const int64_t *)device[2];
	}

	int Open(uint32_t bytes)
	{
		std::vector<uint32_t> table(VF_SLOTS * VF_PAGES);
		SparkStageRunnerKv attach;
		memset(this, 0, sizeof(*this));
		linear_bytes = bytes;
		bus.hidden = G::kHidden;
		services.context = &bus;
		services.round = VfRound;
		state = (State *)calloc(1u, sizeof(State));
		QwenBase(state)->services = &services;
		QwenBase(state)->tp_degree = 1u;
		QwenBase(state)->max_rows = VF_MAX_FRAME;
		QwenBase(state)->slots = VF_SLOTS;
		state->ffn_rows = VF_FFN;
		state->linear_bytes = bytes;
		state->linear_kind = bytes == 1u ? "fp8_e4m3" : "bf16";
		state->max_positions = VF_PAGES * G::kPageSlots;
		if ( M::Size(state) != SPARK_STATUS_OK )
			return 0;
		for ( uint32_t index = 0u; index < G::kLayers; ++index )
			Layer(&state->layers[index], index);
		if constexpr ( S::kHyper )
		{
			state->final_hc_norm = Norm(S::kResidual);
			state->final_hc_down = Matrix(G::kHcLowRank, S::kResidual);
			state->final_hc_up = Matrix(S::kResidual, G::kHcLowRank);
		}
		if constexpr ( S::kPle )
			Ple();
		recurrent_bytes = M::RecurrentBytes(state);
		if ( M::Allocate(state) != SPARK_STATUS_OK || cudaStreamCreate(&stream) != cudaSuccess ||
			cudaDeviceGetAttribute((int *)&multiprocessors, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess ||
			cudaMalloc((void **)&kv, kKvRegion) != cudaSuccess || cudaMemset(kv, 0, kKvRegion) != cudaSuccess ||
			(S::kIndexer && (cudaMalloc((void **)&index_kv, kIndexRegion) != cudaSuccess || cudaMemset(index_kv, 0, kIndexRegion) != cudaSuccess)) ||
			cudaMalloc((void **)&recurrent_buffer, VF_SLOTS * recurrent_bytes) != cudaSuccess ||
			cudaMalloc((void **)&page_table, table.size() * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&positions, VF_MAX_FRAME * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&tokens, VF_MAX_FRAME * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&sequence_of_row, VF_MAX_FRAME * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&row_indices, VF_MAX_FRAME * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&row_begin, (VF_SLOTS + 1u) * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&recurrent, VF_SLOTS * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&kept, VF_SLOTS * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&context, VF_SLOTS * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&tree_slots, VF_MAX_FRAME * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&forks, VF_MAX_FRAME * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&offsets, VF_MAX_FRAME * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&parents, VF_MAX_FRAME * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&loads, VF_MAX_FRAME * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&saves, VF_MAX_FRAME * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&path_begin, 2u * sizeof(uint32_t)) != cudaSuccess ||
			cudaMalloc((void **)&hidden, (uint64_t)VF_MAX_FRAME * G::kHidden * sizeof(uint16_t)) != cudaSuccess )
			return 0;
		for ( uint32_t index = 0u; index < table.size(); ++index )
			table[index] = index;
		if ( cudaMemcpy(page_table, table.data(), table.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess )
			return 0;
		memset(&attach, 0, sizeof(attach));
		attach.pool = kv;
		attach.layer_stride_bytes = (uint64_t)VF_SLOTS * VF_PAGES * S::Kv::kPageBytes;
		attach.layer_page_bytes = S::Kv::kPageBytes;
		attach.layer_count = S::kAttnLayers;
		attach.page_table = page_table;
		attach.page_table_stride = VF_PAGES;
		attach.pool_page_count = VF_SLOTS * VF_PAGES;
		attach.sequence_count = VF_SLOTS;
		attach.context_shard.degree = 1u;
		attach.context_shard.grain = 1u;
		if ( S::kIndexer )
		{
			attach.second_pool = index_kv;
			attach.second_layer_stride_bytes = (uint64_t)VF_SLOTS * VF_PAGES * S::IndexKv::kPageBytes;
			attach.second_layer_page_bytes = S::IndexKv::kPageBytes;
			attach.second_layer_count = S::kAttnLayers;
		}
		return M::AttachKv(state, &attach) == SPARK_STATUS_OK;
	}

	void Input(const VfRow &row, uint16_t *target, uint32_t *token) const
	{
		const uint32_t seed = Mix(row.sequence * 7919u + row.variant * 104729u) ^ row.position;
		for ( uint32_t index = 0u; index < G::kHidden; ++index )
			target[index] = Bf16(Uniform(seed, index));
		*token = row.position % 37u == 5u ? G::kPleEos : Mix(seed) % 4093u + 1u;
	}

	int Run(const VfRow *rows, uint32_t count, uint32_t commit, std::vector<uint16_t> *output, uint32_t last_rows_only = 0u, uint32_t gather_context = 0u)
	{
		std::vector<uint16_t> input((uint64_t)count * G::kHidden);
		std::vector<uint32_t> position(count), sequence(count), order(count), token(count), begin(1u, 0u), slots;
		SparkStageRunnerStep step;
		for ( uint32_t row = 0u; row < count; ++row )
		{
			Input(rows[row], input.data() + (uint64_t)row * G::kHidden, &token[row]);
			position[row] = rows[row].position;
			sequence[row] = rows[row].sequence;
			order[row] = row;
			if ( slots.empty() || slots.back() != rows[row].sequence )
			{
				if ( !slots.empty() )
					begin.push_back(row);
				slots.push_back(rows[row].sequence);
			}
			host_context[rows[row].sequence] = rows[row].position + 1u;
		}
		begin.push_back(count);
		memset(&step, 0, sizeof(step));
		step.hidden_bf16 = hidden;
		step.positions = positions;
		step.context_length = context;
		step.sequence_of_row = sequence_of_row;
		step.sequence_row_begin = row_begin;
		step.sequence_row_indices = row_indices;
		step.recurrent_index = recurrent;
		step.token_ids = tokens;
		step.rows = count;
		step.sequences = (uint32_t)slots.size();
		step.commit = commit;
		step.last_rows_only = last_rows_only;
		step.gather_context = gather_context;
		step.host_positions = position.data();
		step.host_sequence_of_row = sequence.data();
		step.context = VF_PAGES * G::kPageSlots;
		step.multiprocessors = multiprocessors;
		step.route_fault = VfRouteFault();
		last = step;
		if ( commit == 0u )
		{
			frame_tables[0] = position;
			frame_tables[1] = token;
			frame_tables[2] = sequence;
			frame_tables[3] = order;
			frame_tables[4] = begin;
			frame_tables[5] = slots;
			frame_tables[6].assign(host_context, host_context + VF_SLOTS);
		}
		if ( cudaMemcpyAsync(hidden, input.data(), input.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
			cudaMemcpyAsync(positions, position.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
			cudaMemcpyAsync(tokens, token.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
			cudaMemcpyAsync(sequence_of_row, sequence.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
			cudaMemcpyAsync(row_indices, order.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
			cudaMemcpyAsync(row_begin, begin.data(), begin.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
			cudaMemcpyAsync(recurrent, slots.data(), slots.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
			cudaMemcpyAsync(context, host_context, sizeof(host_context), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
			M::Step(state, &step, stream) != SPARK_STATUS_OK || cudaStreamSynchronize(stream) != cudaSuccess )
			return 0;
		if ( output != 0 )
		{
			const uint64_t offset = output->size();
			output->resize(offset + input.size());
			if ( cudaMemcpy(output->data() + offset, hidden, input.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess )
				return 0;
			Need(Finite(std::vector<uint16_t>(output->begin() + offset, output->end())) != 0u, G::Tag(), "every step output is finite and not constant",
				count, commit, 0u);
		}
		return 1;
	}

	int Keep(const uint32_t *counts)
	{
		uint32_t *targets[7] = { positions, tokens, sequence_of_row, row_indices, row_begin, recurrent, context };
		for ( uint32_t table = 0u; table < 7u; ++table )
			if ( cudaMemcpy(targets[table], frame_tables[table].data(), frame_tables[table].size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess )
				return 0;
		return cudaMemcpy(kept, counts, last.sequences * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
			M::KeepRows(state, &last, kept, stream) == SPARK_STATUS_OK && cudaStreamSynchronize(stream) == cudaSuccess;
	}

	int UploadTree(const VfRow *rows, const uint32_t *parent_rows, uint32_t count, SparkStageRunnerStep *step_out, uint32_t slot_grain = 1u)
	{
		std::vector<uint16_t> input((uint64_t)count * G::kHidden);
		std::vector<uint32_t> position(count), sequence(count, rows[0].sequence), order(count), token(count), begin(2u), slot_table(count), fork_table(count);
		std::vector<uint32_t> offset_table(count), load_table(count), save_table(count, 0u), tok_layout(count);
		SparkSpeculationTreeLayout layout;
		SparkStageRunnerStep step;
		for ( uint32_t row = 0u; row < count; ++row )
			tok_layout[row] = rows[row].variant;
		if ( count > VF_MAX_FRAME || SparkSpeculationTreeLayoutBuild(parent_rows, tok_layout.data(), count, rows[0].position, slot_grain, &layout) != SPARK_STATUS_OK )
			return 0;
		for ( uint32_t row = 0u; row < count; ++row )
		{
			Input(rows[row], input.data() + (uint64_t)row * G::kHidden, &token[row]);
			position[row] = layout.anchor_position + layout.row[row].depth;
			if ( position[row] != rows[row].position )
				return 0;
			order[row] = row;
			slot_table[row] = layout.row[row].slot;
			fork_table[row] = layout.row[row].fork_position;
			offset_table[row] = layout.row[row].slot_offset;
			load_table[row] = row != 0u && layout.row[row].branch != layout.row[parent_rows[row]].branch ? layout.row[row].branch : 0u;
			host_slots[row] = layout.row[row].slot;
			host_parents[row] = parent_rows[row];
		}
		for ( uint32_t row = 1u; row < count; ++row )
			if ( load_table[row] != 0u )
				save_table[parent_rows[row]] |= 1u << (load_table[row] - 1u);
		begin[0] = 0u;
		begin[1] = count;
		host_context[rows[0].sequence] = layout.context;
		memset(&step, 0, sizeof(step));
		step.hidden_bf16 = hidden;
		step.positions = positions;
		step.context_length = context;
		step.sequence_of_row = sequence_of_row;
		step.sequence_row_begin = row_begin;
		step.sequence_row_indices = row_indices;
		step.recurrent_index = recurrent;
		step.token_ids = tokens;
		step.rows = count;
		step.sequences = 1u;
		step.commit = 0u;
		step.context = VF_PAGES * G::kPageSlots;
		step.multiprocessors = multiprocessors;
		step.route_fault = VfRouteFault();
		step.tree = 1u;
		step.slots = tree_slots;
		step.fork_positions = forks;
		step.slot_offsets = offsets;
		step.parent_rows = parents;
		step.state_loads = loads;
		step.state_saves = saves;
		step.host_slots = host_slots;
		step.host_parent_rows = host_parents;
		step.graph_key = M::GraphKey(state, &step);
		last = step;
		*step_out = step;
		return cudaMemcpyAsync(hidden, input.data(), input.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(positions, position.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(tokens, token.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(sequence_of_row, sequence.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(row_indices, order.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(row_begin, begin.data(), begin.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(recurrent, sequence.data(), sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(context, host_context, sizeof(host_context), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(tree_slots, slot_table.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(forks, fork_table.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(offsets, offset_table.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(parents, parent_rows, count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(loads, load_table.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(saves, save_table.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess ? 1 : 0;
	}

	int RunTree(const VfRow *rows, const uint32_t *parent_rows, uint32_t count, std::vector<uint16_t> *output, uint32_t slot_grain = 1u)
	{
		SparkStageRunnerStep step;
		if ( UploadTree(rows, parent_rows, count, &step, slot_grain) == 0 || M::Step(state, &step, stream) != SPARK_STATUS_OK || cudaStreamSynchronize(stream) != cudaSuccess )
		{
			(void)cudaStreamSynchronize(stream);
			return 0;
		}
		if ( output != 0 )
		{
			const uint64_t offset = output->size(), elems = (uint64_t)count * G::kHidden;
			output->resize(offset + elems);
			if ( cudaMemcpy(output->data() + offset, hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess )
				return 0;
			Need(Finite(std::vector<uint16_t>(output->begin() + offset, output->end())) != 0u, G::Tag(), "every tree step output is finite and not constant",
				count, 0u, 0u);
		}
		return 1;
	}

	int KeepPath(const uint32_t *path, uint32_t length)
	{
		const uint32_t begin[2] = { 0u, length };
		if ( cudaMemcpy(row_indices, path, length * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
			cudaMemcpy(path_begin, begin, sizeof(begin), cudaMemcpyHostToDevice) != cudaSuccess ||
			cudaMemcpy(kept, &length, sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess )
			return 0;
		last.sequence_row_indices = row_indices;
		last.sequence_row_begin = path_begin;
		return M::KeepRows(state, &last, kept, stream) == SPARK_STATUS_OK && cudaStreamSynchronize(stream) == cudaSuccess;
	}

	int UploadChain(const VfRow *rows, uint32_t count, SparkStageRunnerStep *step_out)
	{
		std::vector<uint16_t> input((uint64_t)count * G::kHidden);
		std::vector<uint32_t> position(count), sequence(count), order(count), token(count), begin(2u);
		SparkStageRunnerStep step;
		for ( uint32_t row = 0u; row < count; ++row )
		{
			Input(rows[row], input.data() + (uint64_t)row * G::kHidden, &token[row]);
			position[row] = rows[row].position;
			sequence[row] = rows[row].sequence;
			order[row] = row;
			host_context[rows[row].sequence] = rows[row].position + 1u;
		}
		begin[0] = 0u;
		begin[1] = count;
		memset(&step, 0, sizeof(step));
		step.hidden_bf16 = hidden;
		step.positions = positions;
		step.context_length = context;
		step.sequence_of_row = sequence_of_row;
		step.sequence_row_begin = row_begin;
		step.sequence_row_indices = row_indices;
		step.recurrent_index = recurrent;
		step.token_ids = tokens;
		step.rows = count;
		step.sequences = 1u;
		step.commit = 0u;
		step.context = VF_PAGES * G::kPageSlots;
		step.multiprocessors = multiprocessors;
		step.route_fault = VfRouteFault();
		step.graph_key = M::GraphKey(state, &step);
		*step_out = step;
		return cudaMemcpyAsync(hidden, input.data(), input.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(positions, position.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(tokens, token.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(sequence_of_row, sequence.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(row_indices, order.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(row_begin, begin.data(), begin.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(recurrent, sequence.data(), sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
			cudaMemcpyAsync(context, host_context, sizeof(host_context), cudaMemcpyHostToDevice, stream) == cudaSuccess ? 1 : 0;
	}

	int Decode(uint32_t sequence, uint32_t position, uint32_t variant, std::vector<uint16_t> *output)
	{
		const VfRow row = { sequence, position, variant };
		return Run(&row, 1u, 1u, output);
	}

	std::vector<uint8_t> Save(void) const
	{
		std::vector<uint8_t> copy(kKvRegion + kIndexRegion + VF_SLOTS * recurrent_bytes);
		for ( uint32_t slot = 0u; slot < VF_SLOTS; ++slot )
			if ( M::RecurrentCopy(state, 1u, slot, recurrent_buffer + slot * recurrent_bytes, recurrent_bytes, 0) != SPARK_STATUS_OK )
				copy.clear();
		if ( copy.empty() || cudaMemcpy(copy.data(), kv, kKvRegion, cudaMemcpyDeviceToHost) != cudaSuccess ||
			(S::kIndexer && cudaMemcpy(copy.data() + kKvRegion, index_kv, kIndexRegion, cudaMemcpyDeviceToHost) != cudaSuccess) ||
			cudaMemcpy(copy.data() + kKvRegion + kIndexRegion, recurrent_buffer, VF_SLOTS * recurrent_bytes, cudaMemcpyDeviceToHost) != cudaSuccess )
			copy.clear();
		return copy;
	}

	int Load(const std::vector<uint8_t> &copy)
	{
		if ( copy.size() != kKvRegion + kIndexRegion + VF_SLOTS * recurrent_bytes || cudaMemcpy(kv, copy.data(), kKvRegion, cudaMemcpyHostToDevice) != cudaSuccess ||
			(S::kIndexer && cudaMemcpy(index_kv, copy.data() + kKvRegion, kIndexRegion, cudaMemcpyHostToDevice) != cudaSuccess) ||
			cudaMemcpy(recurrent_buffer, copy.data() + kKvRegion + kIndexRegion, VF_SLOTS * recurrent_bytes, cudaMemcpyHostToDevice) != cudaSuccess )
			return 0;
		for ( uint32_t slot = 0u; slot < VF_SLOTS; ++slot )
			if ( M::RecurrentCopy(state, 0u, slot, recurrent_buffer + slot * recurrent_bytes, recurrent_bytes, 0) != SPARK_STATUS_OK )
				return 0;
		return 1;
	}

	int Reset(void)
	{
		memset(host_context, 0, sizeof(host_context));
		if ( cudaMemset(kv, 0, kKvRegion) != cudaSuccess ||
			(S::kIndexer && cudaMemset(index_kv, 0, kIndexRegion) != cudaSuccess) ||
			cudaMemset(recurrent_buffer, 0, VF_SLOTS * recurrent_bytes) != cudaSuccess )
			return 0;
		for ( uint32_t slot = 0u; slot < VF_SLOTS; ++slot )
			if ( M::RecurrentCopy(state, 0u, slot, recurrent_buffer + slot * recurrent_bytes, recurrent_bytes, 0) != SPARK_STATUS_OK )
				return 0;
		return 1;
	}

	uint32_t RecurrentMatches(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) const
	{
		const uint64_t offset = kKvRegion + kIndexRegion;
		return a.size() == b.size() && memcmp(a.data() + offset, b.data() + offset, VF_SLOTS * recurrent_bytes) == 0 ? 1u : 0u;
	}

	uint32_t RecurrentDifference(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) const
	{
		const uint64_t offset = kKvRegion + kIndexRegion;
		for ( uint64_t index = 0u; index < VF_SLOTS * recurrent_bytes && a.size() == b.size(); ++index )
			if ( a[offset + index] != b[offset + index] )
				return (uint32_t)index;
		return UINT32_MAX;
	}

	template<class Kv>
	static uint32_t RegionMatches(const uint8_t *a, const uint8_t *b, uint32_t layers, uint32_t limit)
	{
		for ( uint32_t layer = 0u; layer < layers; ++layer )
			for ( uint32_t sequence = 0u; sequence < VF_SLOTS; ++sequence )
				for ( uint32_t slot = 0u; slot < VF_PAGES * Kv::kPageSlots; ++slot )
				{
					const uint64_t offset = ((uint64_t)layer * VF_SLOTS * VF_PAGES + sequence * VF_PAGES + slot / Kv::kPageSlots) * Kv::kPageBytes +
						(uint64_t)(slot % Kv::kPageSlots) * Kv::kSlotBytes;
					if ( (sequence != 0u || slot < limit) && memcmp(a + offset, b + offset, Kv::kSlotBytes) != 0 )
						return 0u;
				}
		return 1u;
	}

	static uint32_t KvMatches(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b, uint32_t limit)
	{
		if ( a.size() != b.size() || RegionMatches<typename S::Kv>(a.data(), b.data(), S::kAttnLayers, limit) == 0u )
			return 0u;
		return S::kIndexer ? RegionMatches<typename S::IndexKv>(a.data() + kKvRegion, b.data() + kKvRegion, S::kAttnLayers,
			limit == UINT32_MAX ? UINT32_MAX : limit / G::kIndexRatio) : 1u;
	}

	static void PoisonUnwrittenKv(std::vector<uint8_t> *copy, uint32_t limit)
	{
		for ( uint32_t layer = 0u; layer < S::kAttnLayers; ++layer )
			for ( uint32_t slot = limit; slot < VF_PAGES * S::Kv::kPageSlots; ++slot )
			{
				const uint64_t offset = ((uint64_t)layer * VF_SLOTS * VF_PAGES + slot / S::Kv::kPageSlots) * S::Kv::kPageBytes +
					(uint64_t)(slot % S::Kv::kPageSlots) * S::Kv::kSlotBytes;
				memset(copy->data() + offset, 0xff, S::Kv::kSlotBytes);
			}
	}

	uint32_t KvClean(void) const
	{
		LmKvAccessError error, zero;
		memset(&zero, 0, sizeof(zero));
		return cudaMemcpy(&error, QwenBaseC(state)->kv_error, sizeof(error), cudaMemcpyDeviceToHost) == cudaSuccess && memcmp(&error, &zero, sizeof(error)) == 0 ? 1u : 0u;
	}
};

static float RowDistance(const std::vector<uint16_t> &a, uint32_t a_row, const std::vector<uint16_t> &b, uint32_t b_row, uint32_t width)
{
	float worst = 0.0f;
	for ( uint32_t index = 0u; index < width; ++index )
	{
		const float difference = fabsf(VfFloat(a[(uint64_t)a_row * width + index]) - VfFloat(b[(uint64_t)b_row * width + index]));
		worst = difference > worst ? difference : worst;
	}
	return worst;
}

static float RelativeRowDistance(const std::vector<uint16_t> &a, uint32_t a_row, const std::vector<uint16_t> &b, uint32_t b_row, uint32_t width)
{
	double diff_sq = 0.0, ref_sq = 0.0;
	for ( uint32_t index = 0u; index < width; ++index )
	{
		const double av = (double)VfFloat(a[(uint64_t)a_row * width + index]);
		const double bv = (double)VfFloat(b[(uint64_t)b_row * width + index]);
		const double d = av - bv;
		diff_sq += d * d;
		ref_sq += bv * bv;
	}
	return (float)sqrt(diff_sq / (ref_sq > 1.0e-12 ? ref_sq : 1.0e-12));
}

template<class G>
static void CheckTree(VfRig<G> &rig, const std::vector<uint8_t> &prefix, const char *model)
{
	using M = QwenHybridModel<G>;
	static const uint32_t parents[VF_TREE_ROWS] = { SPARK_SPECULATION_TREE_FRAME_NO_ROW, 0u, 1u, 2u, 3u, 1u, 5u, 0u };
	static const uint32_t depths[VF_TREE_ROWS] = { 0u, 1u, 2u, 3u, 4u, 2u, 3u, 1u };
	static const uint32_t variants[VF_TREE_ROWS] = { 10u, 11u, 12u, 13u, 14u, 25u, 26u, 37u };
	static const uint32_t paths[3][5] = { { 0u, 1u, 2u, 3u, 4u }, { 0u, 1u, 5u, 6u, 0u }, { 0u, 7u, 0u, 0u, 0u } };
	static const uint32_t lengths[3] = { 5u, 4u, 2u };
	VfRow tree_rows[VF_TREE_ROWS];
	std::vector<uint16_t> tree_out, seq_out[3];
	std::vector<uint8_t> after_tree;
	SparkStageRunnerStep tree_step;
	for ( uint32_t row = 0u; row < VF_TREE_ROWS; ++row )
		tree_rows[row] = { 0u, VF_PREFIX + depths[row], variants[row] };
	Need(M::Interface()->graph_key != 0, model, "the stage interface exposes graph_key", 0u, 0u, 0u);
	if constexpr ( !M::kTreeVerify )
	{
		Need(rig.Load(prefix) != 0, model, "the prefix state loads for unsupported tree check", 0u, 0u, 0u);
		Need(rig.RunTree(tree_rows, parents, VF_TREE_ROWS, &tree_out) == 0, model, "a tree frame on the indexer/PLE stage is refused", 0u, 0u, 0u);
		Need(M::GraphKey(rig.state, &rig.last) == 0u, model, "graph_key returns 0 for unsupported tree frame", 0u, 0u, 0u);
	}
	else
	{
		for ( uint32_t path = 0u; path < 3u; ++path )
		{
			Need(rig.Load(prefix) != 0, model, "the prefix state loads for sequential path decode", path, 0u, 0u);
			for ( uint32_t k = 0u; k < lengths[path]; ++k )
				Need(rig.Decode(0u, VF_PREFIX + k, variants[paths[path][k]], &seq_out[path]) != 0, model, "one-row decode of a path row runs", path, k, 0u);
		}
		Need(rig.Load(prefix) != 0, model, "the prefix state loads for tree verify", 0u, 0u, 0u);
		Need(rig.RunTree(tree_rows, parents, VF_TREE_ROWS, &tree_out) != 0, model, "the tree frame runs", 0u, 0u, 0u);
		after_tree = rig.Save();
		tree_step = rig.last;
		Need(M::GraphKey(rig.state, &tree_step) == 2u, model, "graph_key returns 2 for tree verify", 0u, 0u, 0u);
		Need(memcmp(tree_out.data(), seq_out[0].data(), (uint64_t)lengths[0] * G::kHidden * sizeof(uint16_t)) == 0, model,
			"the trunk rows of a tree frame equal sequential single-token decode bit for bit (first differing row)",
			FirstDifference(tree_out, seq_out[0], G::kHidden), 0u, 0u);
		float worst_branch = 0.0f;
		uint32_t branch_bit_mismatches = 0u;
		for ( uint32_t path = 1u; path < 3u; ++path )
			for ( uint32_t k = 1u; k < lengths[path]; ++k )
			{
				const float distance = RowDistance(tree_out, paths[path][k], seq_out[path], k, G::kHidden);
				if ( distance > worst_branch )
					worst_branch = distance;
				if ( memcmp(tree_out.data() + (uint64_t)paths[path][k] * G::kHidden, seq_out[path].data() + (uint64_t)k * G::kHidden,
						G::kHidden * sizeof(uint16_t)) != 0 )
					branch_bit_mismatches++;
				Need(distance < VF_TREE_TOLERANCE, model, "a branch row matches sequential decode (path, row, distance x 1e6)", path, paths[path][k],
					(uint32_t)(distance * 1.0e6f));
			}
		Need(branch_bit_mismatches == 0u, model, "all branch rows equal sequential single-token decode bit for bit (mismatched rows)", branch_bit_mismatches, 0u, 0u);
		Need(RowDistance(tree_out, 5u, tree_out, 2u, G::kHidden) >= VF_TREE_TOLERANCE, model, "siblings at one position differ (distance x 1e6)",
			(uint32_t)(RowDistance(tree_out, 5u, tree_out, 2u, G::kHidden) * 1.0e6f), 0u, 0u);
		Need(rig.RecurrentMatches(after_tree, prefix) != 0u, model, "a tree frame leaves every recurrent part untouched", 0u, 0u, 0u);
		for ( uint32_t path = 0u; path < 3u; ++path )
		{
			const uint32_t length = lengths[path], limit = VF_PREFIX + length + 2u;
			std::vector<uint16_t> plain, speculated, unused;
			std::vector<uint8_t> reference, after_keep, plain_state, speculated_state;
			Need(rig.Load(prefix) != 0, model, "the prefix state loads for path reference", path, 0u, 0u);
			for ( uint32_t k = 0u; k < length; ++k )
				Need(rig.Decode(0u, VF_PREFIX + k, variants[paths[path][k]], &unused) != 0, model, "reference decode runs", path, k, 0u);
			reference = rig.Save();
			Need(rig.Decode(0u, VF_PREFIX + length, 1u, &plain) != 0 && rig.Decode(0u, VF_PREFIX + length + 1u, 2u, &plain) != 0, model,
				"the two decodes of the run that never saw the tree run", path, 0u, 0u);
			plain_state = rig.Save();
			Need(rig.Load(after_tree) != 0, model, "the verified tree state loads for keep_path", path, 0u, 0u);
			rig.last = tree_step;
			Need(rig.KeepPath(paths[path], length) != 0, model, "keep_rows folds the accepted path and relocates its KV", path, 0u, 0u);
			after_keep = rig.Save();
			Need(rig.KvMatches(after_keep, reference, VF_PREFIX + length) != 0u, model,
				"after keeping a path the relocated KV equals one-row decodes bit for bit", path, 0u, 0u);
			Need(rig.RecurrentMatches(after_keep, reference) != 0u, model,
				"after keeping a path the recurrent state equals one-row decodes bit for bit", path, rig.RecurrentDifference(after_keep, reference), 0u);
			Need(rig.Decode(0u, VF_PREFIX + length, 1u, &speculated) != 0 && rig.Decode(0u, VF_PREFIX + length + 1u, 2u, &speculated) != 0, model,
				"the two decodes after an accepted path run", path, 0u, 0u);
			speculated_state = rig.Save();
			Need(FirstDifference(speculated, plain, G::kHidden) == UINT32_MAX, model,
				"after keeping a path the next two decodes equal a run that never saw the tree bit for bit (path, first differing step)", path,
				FirstDifference(speculated, plain, G::kHidden), 0u);
			Need(rig.KvMatches(speculated_state, plain_state, limit) != 0u && rig.RecurrentMatches(speculated_state, plain_state) != 0u, model,
				"after keeping a path and two decodes the KV and recurrent state equal a plain run bit for bit", path, 0u, 0u);
		}
		printf("  %s: 8-node multi-branch tree verified (trunk bit-exact, branch max_diff=%.6f bit_mismatches=%u, all 3 KeepPath + 2 post-decode steps bit-exact)\n",
			model, worst_branch, branch_bit_mismatches);
	}
}

template<class G>
static void CheckTreeBranches(VfRig<G> &rig, const std::vector<uint8_t> &prefix, const char *model)
{
	using M = QwenHybridModel<G>;
	if constexpr ( !M::kTreeVerify )
		return;
	struct Case
	{
		uint32_t rows;
		uint32_t slot_grain;
		uint32_t parents[16];
		uint32_t depths[16];
		uint32_t path_count;
		uint32_t paths[3][6];
		uint32_t lengths[3];
	};
	static const uint32_t NR = SPARK_SPECULATION_TREE_FRAME_NO_ROW;
	static const Case cases[] = {
		{ 6u, 16u, { NR, 0u, 0u, 2u, 3u, 4u }, { 0u, 1u, 1u, 2u, 3u, 4u },
			2u, { { 0u, 1u }, { 0u, 2u, 3u, 4u, 5u } }, { 2u, 5u } },
		{ 6u, 1u, { NR, 0u, 0u, 2u, 3u, 4u }, { 0u, 1u, 1u, 2u, 3u, 4u },
			1u, { { 0u, 2u, 3u, 4u, 5u } }, { 5u } },
		{ 8u, 16u, { NR, 0u, 1u, 2u, 3u, 4u, 1u, 6u }, { 0u, 1u, 2u, 3u, 4u, 5u, 2u, 3u },
			2u, { { 0u, 1u, 2u }, { 0u, 1u, 6u, 7u } }, { 3u, 4u } },
		{ 12u, 16u, { NR, 0u, 1u, 2u, 3u, 4u, 5u, 1u, 7u, 8u, 9u, 2u }, { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 2u, 3u, 4u, 5u, 3u },
			3u, { { 0u, 1u, 2u, 3u, 4u }, { 0u, 1u, 7u, 8u, 9u }, { 0u, 1u, 2u, 11u } }, { 5u, 5u, 4u } },
		{ 12u, 1u, { NR, 0u, 1u, 2u, 3u, 4u, 5u, 1u, 7u, 8u, 9u, 2u }, { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 2u, 3u, 4u, 5u, 3u },
			1u, { { 0u, 1u, 7u, 8u, 9u } }, { 5u } },
		{ 16u, 16u, { NR, 0u, 1u, 2u, 3u, 4u, 1u, 6u, 7u, 8u, 2u, 10u, 11u, 0u, 13u, 14u },
			{ 0u, 1u, 2u, 3u, 4u, 5u, 2u, 3u, 4u, 5u, 3u, 4u, 5u, 1u, 2u, 3u },
			3u, { { 0u, 1u, 2u, 3u, 4u, 5u }, { 0u, 1u, 6u, 7u, 8u, 9u }, { 0u, 13u, 14u, 15u } }, { 6u, 6u, 4u } }
	};
	const uint32_t anchor = VF_PREFIX + 13u;
	std::vector<uint8_t> poisoned;
	Need(rig.Load(prefix) != 0, model, "prefix loads for poisoned branch tree checks", 0u, 0u, 0u);
	for ( uint32_t p = VF_PREFIX; p < anchor; ++p )
		Need(rig.Decode(0u, p, 90u + (p - VF_PREFIX), 0) != 0, model, "unaligned prefix decode runs", p, 0u, 0u);
	poisoned = rig.Save();
	VfRig<G>::PoisonUnwrittenKv(&poisoned, anchor);
	for ( uint32_t c = 0u; c < sizeof(cases) / sizeof(cases[0]); ++c )
	{
		const Case &tc = cases[c];
		VfRow tree_rows[16];
		std::vector<uint16_t> tree_out;
		std::vector<uint8_t> after_tree;
		SparkStageRunnerStep tree_step;
		for ( uint32_t row = 0u; row < tc.rows; ++row )
			tree_rows[row] = { 0u, anchor + tc.depths[row], 200u + c * 32u + row };
		Need(rig.Load(poisoned) != 0, model, "poisoned prefix loads for branch tree", tc.rows, tc.slot_grain, 0u);
		Need(rig.RunTree(tree_rows, tc.parents, tc.rows, &tree_out, tc.slot_grain) != 0, model, "poisoned branch tree runs", tc.rows, tc.slot_grain, 0u);
		after_tree = rig.Save();
		tree_step = rig.last;
		for ( uint32_t p = 0u; p < tc.path_count; ++p )
		{
			const uint32_t length = tc.lengths[p], limit = anchor + length + 2u;
			std::vector<uint16_t> seq_out, plain, speculated;
			std::vector<uint8_t> reference, after_keep, plain_state, speculated_state;
			Need(rig.Load(poisoned) != 0, model, "poisoned prefix loads for branch reference", tc.rows, p, 0u);
			for ( uint32_t k = 0u; k < length; ++k )
				Need(rig.Decode(0u, anchor + k, tree_rows[tc.paths[p][k]].variant, &seq_out) != 0, model, "branch sequential reference runs", tc.rows, p, k);
			for ( uint32_t k = 0u; k < length; ++k )
				Need(memcmp(tree_out.data() + (uint64_t)tc.paths[p][k] * G::kHidden, seq_out.data() + (uint64_t)k * G::kHidden,
					G::kHidden * sizeof(uint16_t)) == 0, model, "poisoned tree row equals sequential decode bit for bit (rows, path, k)", tc.rows, p, k);
			reference = rig.Save();
			Need(rig.Decode(0u, anchor + length, 3u, &plain) != 0 && rig.Decode(0u, anchor + length + 1u, 4u, &plain) != 0, model,
				"post-branch plain decodes run", tc.rows, p, 0u);
			plain_state = rig.Save();
			Need(rig.Load(after_tree) != 0, model, "tree state loads for branch keep_path", tc.rows, p, 0u);
			rig.last = tree_step;
			Need(rig.KeepPath(tc.paths[p], length) != 0, model, "keep_rows folds branch path", tc.rows, p, 0u);
			after_keep = rig.Save();
			Need(rig.KvMatches(after_keep, reference, anchor + length) != 0u && rig.RecurrentMatches(after_keep, reference) != 0u, model,
				"after keeping branch path KV and recurrent state match sequential decode bit for bit", tc.rows, p, 0u);
			Need(rig.Decode(0u, anchor + length, 3u, &speculated) != 0 && rig.Decode(0u, anchor + length + 1u, 4u, &speculated) != 0, model,
				"post-branch decodes run after keep_rows", tc.rows, p, 0u);
			speculated_state = rig.Save();
			Need(FirstDifference(speculated, plain, G::kHidden) == UINT32_MAX, model,
				"post-branch decodes equal sequential run bit for bit (rows, path, first diff)", tc.rows, p, FirstDifference(speculated, plain, G::kHidden));
			Need(rig.KvMatches(speculated_state, plain_state, limit) != 0u && rig.RecurrentMatches(speculated_state, plain_state) != 0u, model,
				"post-branch KV and recurrent state equal sequential run bit for bit", tc.rows, p, 0u);
		}
	}
	printf("  %s: poisoned-KV tree branches verified (rows=6,8,12,16; grain=1,16; anchor=%u; trunk & non-trunk KeepPath + 2 post-decodes bit-exact)\n",
		model, anchor);
}

template<class G>
static void CheckGraph(VfRig<G> &rig, const std::vector<uint8_t> &prefix, const char *model)
{
	using M = QwenHybridModel<G>;
	VfRow chain_a[VF_TREE_ROWS], chain_b[VF_TREE_ROWS];
	std::vector<uint16_t> eager_a, eager_b, graph_a((uint64_t)VF_TREE_ROWS * G::kHidden), graph_b((uint64_t)VF_TREE_ROWS * G::kHidden);
	SparkStageRunnerStep step_a, step_b;
	cudaGraph_t graph = 0;
	cudaGraphExec_t exec = 0;
	for ( uint32_t row = 0u; row < VF_TREE_ROWS; ++row )
	{
		chain_a[row] = { 0u, VF_PREFIX + row, 41u + row };
		chain_b[row] = { 0u, VF_PREFIX + row, 53u + row };
	}
	Need(rig.Load(prefix) != 0 && rig.Run(chain_a, VF_TREE_ROWS, 0u, &eager_a) != 0, model, "eager chain A runs for graph check", 0u, 0u, 0u);
	Need(rig.Load(prefix) != 0 && rig.Run(chain_b, VF_TREE_ROWS, 0u, &eager_b) != 0, model, "eager chain B runs for graph check", 0u, 0u, 0u);
	Need(rig.Load(prefix) != 0 && rig.UploadChain(chain_a, VF_TREE_ROWS, &step_a) != 0, model, "chain A uploads for capture", 0u, 0u, 0u);
	Need(step_a.graph_key == 2u, model, "chain verify graph_key is 2", step_a.graph_key, 0u, 0u);
	Need(cudaStreamSynchronize(rig.stream) == cudaSuccess &&
		cudaStreamBeginCapture(rig.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
		M::Step(rig.state, &step_a, rig.stream) == SPARK_STATUS_OK &&
		cudaStreamEndCapture(rig.stream, &graph) == cudaSuccess &&
		cudaGraphInstantiate(&exec, graph, 0, 0, 0) == cudaSuccess, model, "chain verify CUDA graph captures cleanly", 0u, 0u, 0u);
	Need(cudaGraphLaunch(exec, rig.stream) == cudaSuccess && cudaStreamSynchronize(rig.stream) == cudaSuccess &&
		cudaMemcpy(graph_a.data(), rig.hidden, graph_a.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess,
		model, "chain verify CUDA graph launches for input A", 0u, 0u, 0u);
	Need(FirstDifference(graph_a, eager_a, G::kHidden) == UINT32_MAX, model, "chain verify graph launch A equals eager bit for bit",
		FirstDifference(graph_a, eager_a, G::kHidden), 0u, 0u);
	Need(rig.Load(prefix) != 0 && rig.UploadChain(chain_b, VF_TREE_ROWS, &step_b) != 0 &&
		cudaGraphLaunch(exec, rig.stream) == cudaSuccess && cudaStreamSynchronize(rig.stream) == cudaSuccess &&
		cudaMemcpy(graph_b.data(), rig.hidden, graph_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess,
		model, "chain verify CUDA graph replays input B with 0 recaptures", 0u, 0u, 0u);
	Need(FirstDifference(graph_b, eager_b, G::kHidden) == UINT32_MAX, model, "chain verify graph replay B equals eager bit for bit",
		FirstDifference(graph_b, eager_b, G::kHidden), 0u, 0u);
	cudaGraphExecDestroy(exec);
	cudaGraphDestroy(graph);
	if constexpr ( !M::kTreeVerify )
		printf("  %s: chain verify CUDA graph captured and replayed across 2 inputs with 0 recaptures (bit-exact)\n", model);
	else
	{
		static const uint32_t parents_a[VF_TREE_ROWS] = { SPARK_SPECULATION_TREE_FRAME_NO_ROW, 0u, 1u, 2u, 3u, 1u, 5u, 0u };
		static const uint32_t depths_a[VF_TREE_ROWS] = { 0u, 1u, 2u, 3u, 4u, 2u, 3u, 1u };
		static const uint32_t parents_b[VF_TREE_ROWS] = { SPARK_SPECULATION_TREE_FRAME_NO_ROW, 0u, 1u, 2u, 2u, 4u, 0u, 6u };
		static const uint32_t depths_b[VF_TREE_ROWS] = { 0u, 1u, 2u, 3u, 3u, 4u, 1u, 2u };
		VfRow tree_a[VF_TREE_ROWS], tree_b[VF_TREE_ROWS];
		std::vector<uint16_t> eager_ta, eager_tb;
		for ( uint32_t row = 0u; row < VF_TREE_ROWS; ++row )
		{
			tree_a[row] = { 0u, VF_PREFIX + depths_a[row], 10u + row };
			tree_b[row] = { 0u, VF_PREFIX + depths_b[row], 70u + row };
		}
		Need(rig.Load(prefix) != 0 && rig.RunTree(tree_a, parents_a, VF_TREE_ROWS, &eager_ta) != 0, model, "eager tree A runs for graph check", 0u, 0u, 0u);
		Need(rig.Load(prefix) != 0 && rig.RunTree(tree_b, parents_b, VF_TREE_ROWS, &eager_tb) != 0, model, "eager tree B runs for graph check", 0u, 0u, 0u);
		Need(rig.Load(prefix) != 0 && rig.UploadTree(tree_a, parents_a, VF_TREE_ROWS, &step_a) != 0, model, "tree A uploads for capture", 0u, 0u, 0u);
		Need(step_a.graph_key == 2u, model, "tree verify graph_key is 2", step_a.graph_key, 0u, 0u);
		graph = 0;
		exec = 0;
		Need(cudaStreamSynchronize(rig.stream) == cudaSuccess &&
			cudaStreamBeginCapture(rig.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
			M::Step(rig.state, &step_a, rig.stream) == SPARK_STATUS_OK &&
			cudaStreamEndCapture(rig.stream, &graph) == cudaSuccess &&
			cudaGraphInstantiate(&exec, graph, 0, 0, 0) == cudaSuccess, model, "tree verify CUDA graph captures cleanly", 0u, 0u, 0u);
		Need(cudaGraphLaunch(exec, rig.stream) == cudaSuccess && cudaStreamSynchronize(rig.stream) == cudaSuccess &&
			cudaMemcpy(graph_a.data(), rig.hidden, graph_a.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess,
			model, "tree verify CUDA graph launches for tree A", 0u, 0u, 0u);
		Need(FirstDifference(graph_a, eager_ta, G::kHidden) == UINT32_MAX, model, "tree verify graph launch A equals eager bit for bit",
			FirstDifference(graph_a, eager_ta, G::kHidden), 0u, 0u);
		Need(rig.Load(prefix) != 0 && rig.UploadTree(tree_b, parents_b, VF_TREE_ROWS, &step_b) != 0 &&
			cudaGraphLaunch(exec, rig.stream) == cudaSuccess && cudaStreamSynchronize(rig.stream) == cudaSuccess &&
			cudaMemcpy(graph_b.data(), rig.hidden, graph_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess,
			model, "tree verify CUDA graph replays tree B with 0 recaptures", 0u, 0u, 0u);
		Need(FirstDifference(graph_b, eager_tb, G::kHidden) == UINT32_MAX, model, "tree verify graph replay B equals eager bit for bit",
			FirstDifference(graph_b, eager_tb, G::kHidden), 0u, 0u);
		cudaGraphExecDestroy(exec);
		cudaGraphDestroy(graph);
		printf("  %s: chain & tree verify CUDA graphs captured and replayed across 2 topologies with 0 recaptures (bit-exact)\n", model);
	}
}

template<class G>
static void Check(uint32_t linear_bytes, const char *model)
{
	static const uint32_t frames[] = { 1u, 2u, 7u, 16u, 17u, 40u, VF_MAX_FRAME };
	VfRig<G> rig;
	std::vector<VfRow> rows;
	std::vector<uint8_t> prefix;
	uint32_t checked = 0u;
	Need(rig.Open(linear_bytes) != 0, model, "the synthetic stage sizes, allocates and attaches its KV pools", 0u, 0u, 0u);
	Need(QwenHybridModel<G>::Interface()->keep_rows != 0, model, "the stage interface carries keep_rows", 0u, 0u, 0u);
	for ( uint32_t sequence = 0u; sequence < 2u; ++sequence )
		for ( uint32_t first = 0u; first < (sequence == 0u ? VF_PREFIX : VF_OTHER_PREFIX); first += VF_FILL_ROWS )
		{
			rows.clear();
			for ( uint32_t position = first; position < first + VF_FILL_ROWS; ++position )
				rows.push_back({ sequence, position, 0u });
			Need(rig.Run(rows.data(), (uint32_t)rows.size(), 1u, 0) != 0, model, "the prefix fill runs", sequence, first, 0u);
		}
	prefix = rig.Save();
	Need(!prefix.empty(), model, "the prefix state saves", 0u, 0u, 0u);
	for ( uint32_t frame : frames )
	{
		std::vector<uint16_t> decoded, verified;
		std::vector<std::vector<uint8_t> > before;
		std::vector<uint32_t> kept;
		std::vector<uint8_t> after_decode, after_verify;
		Kept(frame, &kept);
		Need(rig.Load(prefix) != 0, model, "the prefix state loads", frame, 0u, 0u);
		for ( uint32_t row = 0u; row < frame; ++row )
		{
			for ( uint32_t k : kept )
				if ( k == row )
					before.push_back(rig.Save());
			Need(rig.Decode(0u, VF_PREFIX + row, 0u, &decoded) != 0, model, "one-row decode runs", frame, row, 0u);
		}
		before.push_back(rig.Save());
		after_decode = before.back();
		Need(rig.Load(prefix) != 0, model, "the prefix state loads", frame, 0u, 0u);
		rows.clear();
		for ( uint32_t row = 0u; row < frame; ++row )
			rows.push_back({ 0u, VF_PREFIX + row, 0u });
		Need(rig.Run(rows.data(), frame, 0u, &verified) != 0, model, "the verify frame runs", frame, 0u, 0u);
		after_verify = rig.Save();
		const SparkStageRunnerStep frame_step = rig.last;
		Need(FirstDifference(verified, decoded, G::kHidden) == UINT32_MAX, model,
			"every verify row equals its one-row decode bit for bit (frame rows, first differing row)", frame, FirstDifference(verified, decoded, G::kHidden), 0u);
		Need(rig.KvMatches(after_verify, after_decode, UINT32_MAX) != 0u, model,
			"the attention and index KV the verify frame leaves equals the KV of the one-row decodes", frame, 0u, 0u);
		Need(rig.RecurrentMatches(after_verify, prefix) != 0u, model, "a verify frame leaves every recurrent part untouched (frame rows, first differing byte)",
			frame, rig.RecurrentDifference(after_verify, prefix), 0u);
		for ( uint32_t index = 0u; index < kept.size(); ++index )
		{
			const uint32_t k = kept[index], limit = VF_PREFIX + k + 2u, counts[1] = { k };
			std::vector<uint16_t> speculated, plain;
			Need(rig.Load(after_verify) != 0, model, "the verified state loads", frame, k, 0u);
			rig.last = frame_step;
			Need(rig.Keep(counts) != 0, model, "keep_rows folds the kept rows", frame, k, 0u);
			const std::vector<uint8_t> kept_state = rig.Save();
			Need(rig.RecurrentMatches(kept_state, before[index]) != 0u, model,
				"after keeping k rows every recurrent part equals k one-row decodes (frame rows, k, first differing state byte)", frame, k,
				rig.RecurrentDifference(kept_state, before[index]));
			Need(rig.Decode(0u, VF_PREFIX + k, 1u, &speculated) != 0 && rig.Decode(0u, VF_PREFIX + k + 1u, 2u, &speculated) != 0, model,
				"the decodes after a rejected tail run", frame, k, 0u);
			const std::vector<uint8_t> speculated_state = rig.Save();
			Need(rig.Load(before[index]) != 0, model, "the never-drafted state loads", frame, k, 0u);
			Need(rig.Decode(0u, VF_PREFIX + k, 1u, &plain) != 0 && rig.Decode(0u, VF_PREFIX + k + 1u, 2u, &plain) != 0, model,
				"the decodes of the run that never saw the draft run", frame, k, 0u);
			Need(FirstDifference(speculated, plain, G::kHidden) == UINT32_MAX, model,
				"after keeping k rows the next two decodes equal a run that never saw the draft (frame rows, k, first differing step)", frame, k,
				FirstDifference(speculated, plain, G::kHidden));
			const std::vector<uint8_t> plain_state = rig.Save();
			Need(rig.KvMatches(speculated_state, plain_state, limit) != 0u && rig.RecurrentMatches(speculated_state, plain_state) != 0u, model,
				"after keeping k rows the KV and recurrent state equal a run that never saw the draft (frame rows, k)", frame, k, 0u);
			checked++;
		}
		printf("  %s: %3u-row frame equals its one-row decodes; keeps of %zu row counts restore the state\n", model, frame, kept.size());
	}
	{
		std::vector<uint16_t> decoded, verified;
		std::vector<uint8_t> after_decode;
		const uint32_t first = 7u, second = 16u, counts[2] = { first, second };
		Need(rig.Load(prefix) != 0, model, "the prefix state loads", 0u, 0u, 0u);
		rows.clear();
		for ( uint32_t row = 0u; row < first; ++row )
		{
			rows.push_back({ 0u, VF_PREFIX + row, 0u });
			Need(rig.Decode(0u, VF_PREFIX + row, 0u, &decoded) != 0, model, "one-row decode of the first sequence runs", row, 0u, 0u);
		}
		for ( uint32_t row = 0u; row < second; ++row )
		{
			rows.push_back({ 1u, VF_OTHER_PREFIX + row, 0u });
			Need(rig.Decode(1u, VF_OTHER_PREFIX + row, 0u, &decoded) != 0, model, "one-row decode of the second sequence runs", row, 0u, 0u);
		}
		after_decode = rig.Save();
		Need(rig.Load(prefix) != 0, model, "the prefix state loads", 0u, 0u, 0u);
		Need(rig.Run(rows.data(), first + second, 0u, &verified) != 0 && rig.Keep(counts) != 0, model, "a verify frame over two sequences runs and keeps",
			first, second, 0u);
		Need(FirstDifference(verified, decoded, G::kHidden) == UINT32_MAX, model,
			"every row of a two-sequence verify frame equals its one-row decode (first differing row)", FirstDifference(verified, decoded, G::kHidden), 0u, 0u);
		const std::vector<uint8_t> kept_state = rig.Save();
		Need(rig.KvMatches(kept_state, after_decode, UINT32_MAX) != 0u && rig.RecurrentMatches(kept_state, after_decode) != 0u, model,
			"a two-sequence verify frame, every row kept, leaves the decodes' KV and recurrent state", 0u, 0u, 0u);
	}
	CheckTree<G>(rig, prefix, model);
	CheckTreeBranches<G>(rig, prefix, model);
	CheckGraph<G>(rig, prefix, model);
	Need(rig.KvClean() != 0u, model, "no step reported a KV access error", 0u, 0u, 0u);
	printf("ok %s: frames of 1-%u rows, %u rejection points, %llu recurrent bytes per slot\n", model, VF_MAX_FRAME, checked,
		(unsigned long long)rig.recurrent_bytes);
}

static void CheckOverlayAndBatchInvariance(void)
{
	using G27 = Qwen38_27bGeometry<1u>;
	using M27 = QwenHybridModel<G27>;
	QwenHybridState st;
	memset(&st, 0, sizeof(st));
	QwenBase(&st)->tp_degree = 1u;
	QwenBase(&st)->tp_rank = 0u;
	QwenBase(&st)->max_rows = 1024u;
	QwenBase(&st)->slots = 64u;
	st.ffn_rows = 17408u;
	st.linear_bytes = 2u;
	st.max_positions = 32768u;
	Need(M27::Shape(&st) == SPARK_STATUS_OK, "qwen3.8-27b", "Shape succeeds", 0u, 0u, 0u);
	const uint64_t lane_bytes = M27::Plan(&st, 0, 1u);
	Need(lane_bytes <= 132u * 1024u * 1024u, "qwen3.8-27b", "overlaid lane scratch stays within 132 MiB", (uint32_t)(lane_bytes >> 20u), 0u, 0u);
	uint8_t *fake_base = (uint8_t *)0x100000000ULL;
	(void)M27::Plan(&st, fake_base, 1u);
	Need(st.attn_gathered == st.attn_local && st.received == st.send && st.merged_gate == 0, "qwen3.8-27b",
		"tp1 attention aliases hold", 0u, 0u, 0u);
	Need(st.gdn_qkvz == st.qkv && (uint8_t *)st.ba >= (uint8_t *)st.gdn_qkvz + 1024u * (st.gdn_channels + st.gdn_v) * sizeof(uint16_t),
		"qwen3.8-27b", "gdn_qkvz overlays qkv+z without aliasing ba", 0u, 0u, 0u);
	SparkStageRunnerStep step;
	memset(&step, 0, sizeof(step));
	step.commit = 0u;
	step.sequences = 1u;
	Need(M27::Exact(&step) == 1u, "qwen3.8-27b", "verify with <8 sequences is exact", 0u, 0u, 0u);
	step.sequences = 8u;
	Need(M27::Exact(&step) == 0u, "qwen3.8-27b", "batched verify with >=8 sequences uses fast path", 0u, 0u, 0u);
	step.commit = 1u;
	step.sequences = 1u;
	Need(M27::Exact(&step) == 0u, "qwen3.8-27b", "commit step uses fast path", 0u, 0u, 0u);
	printf("ok qwen3.8-27b overlay & exactness contract: lane_bytes=%llu MiB\n", (unsigned long long)(lane_bytes >> 20u));
}

template<class G>
static void CheckPrefixExact(uint32_t linear_bytes, const char *model, uint32_t cached)
{
	static const uint32_t deltas[] = { 1u, 4u, 8u, 12u, 16u, 23u, 64u, 128u };
	const uint32_t max_total = cached + 128u;
	VfRig<G> rig;
	std::vector<VfRow> all_rows(max_total);
	std::vector<uint8_t> cached_state;
	Need(rig.Open(linear_bytes) != 0 && rig.Reset() != 0, model, "prefix-exact synthetic stage opens", cached, 0u, 0u);
	for ( uint32_t position = 0u; position < max_total; ++position )
		all_rows[position] = { 0u, position, 0u };
	Need(rig.Run(all_rows.data(), cached, 1u, 0, 1u, cached) != 0, model, "cached prefix prefill runs", cached, 0u, 0u);
	cached_state = rig.Save();
	Need(!cached_state.empty(), model, "cached prefix state saves", cached, 0u, 0u);
	for ( uint32_t delta : deltas )
	{
		const uint32_t total = cached + delta;
		std::vector<uint16_t> cold_out, warm_out;
		std::vector<uint8_t> cold_state, warm_state;
		Need(rig.Reset() != 0 && rig.Run(all_rows.data(), total, 1u, &cold_out, 1u, total) != 0, model, "cold prefill runs", total, delta, 0u);
		cold_state = rig.Save();
		std::vector<uint16_t> cold_tail(cold_out.begin() + (ptrdiff_t)((uint64_t)cached * G::kHidden), cold_out.end());
		memset(rig.host_context, 0, sizeof(rig.host_context));
		rig.host_context[0] = cached;
		Need(rig.Load(cached_state) != 0 && rig.Run(all_rows.data() + cached, delta, 1u, &warm_out, 1u, total) != 0,
			model, "warm delta prefill runs", cached, delta, 0u);
		warm_state = rig.Save();
		Need(FirstDifference(warm_out, cold_tail, G::kHidden) == UINT32_MAX, model,
			"warm delta prefill equals cold prefill bit for bit (delta, first differing row)", delta, FirstDifference(warm_out, cold_tail, G::kHidden), 0u);
		Need(rig.KvMatches(warm_state, cold_state, total) != 0u, model,
			"warm delta prefill leaves the same KV as cold prefill bit for bit (delta)", delta, 0u, 0u);
		Need(rig.RecurrentMatches(warm_state, cold_state) != 0u, model,
			"warm delta prefill leaves the same recurrent state as cold prefill bit for bit (delta, first byte)", delta,
			rig.RecurrentDifference(warm_state, cold_state), 0u);
	}
	{
		std::vector<uint16_t> ref_out, pref_out;
		const uint32_t check_len = cached + 24u;
		Need(rig.Reset() != 0 && rig.Run(all_rows.data(), check_len, 1u, &ref_out, 1u, 0u) != 0, model, "reference GQA prefill runs", check_len, 0u, 0u);
		Need(rig.Reset() != 0 && rig.Run(all_rows.data(), check_len, 1u, &pref_out, 1u, check_len) != 0, model, "local-head prefill runs", check_len, 0u, 0u);
		uint32_t moe_flips = 0u;
		for ( uint32_t p = 0u; p < check_len; ++p )
		{
			const float dist = RelativeRowDistance(pref_out, p, ref_out, p, G::kHidden);
			if constexpr ( G::kMoe )
			{
				if ( dist >= 0.02f )
					moe_flips++;
			}
			else
				Need(dist < 0.02f, model, "local-head prefill matches reference GQA prefill (pos, rel x 1e6)", p, (uint32_t)(dist * 1.0e6f), 0u);
		}
		if constexpr ( G::kMoe )
			Need(moe_flips <= 2u, model, "local-head prefill matches reference GQA prefill modulo synthetic router ties (flips)", moe_flips, 0u, 0u);
	}
	{
		std::vector<uint16_t> b1_out, b8_out;
		VfRow b8_rows[8];
		VfRow b1_row = { 0u, cached, 5u };
		memset(rig.host_context, 0, sizeof(rig.host_context));
		rig.host_context[0] = cached;
		Need(rig.Load(cached_state) != 0 && rig.Run(&b1_row, 1u, 1u, &b1_out, 0u, 0u) != 0, model, "B1 decode runs", cached, 0u, 0u);
		memset(rig.host_context, 0, sizeof(rig.host_context));
		rig.host_context[0] = cached;
		Need(rig.Load(cached_state) != 0, model, "B8 decode state loads", cached, 0u, 0u);
		b8_rows[0] = b1_row;
		for ( uint32_t s = 1u; s < 8u; ++s )
			b8_rows[s] = { s, 0u, 20u + s };
		Need(rig.Run(b8_rows, 8u, 1u, &b8_out, 0u, 0u) != 0, model, "B8 decode runs", cached, 0u, 0u);
		Need(memcmp(b1_out.data(), b8_out.data(), G::kHidden * sizeof(uint16_t)) == 0, model,
			"B8 lane0 equals B1 decode bit for bit", cached, 0u, 0u);
		std::vector<uint16_t> b16_out;
		VfRow b16_rows[16];
		memset(rig.host_context, 0, sizeof(rig.host_context));
		rig.host_context[0] = cached;
		Need(rig.Load(cached_state) != 0, model, "B16 decode state loads", cached, 0u, 0u);
		b16_rows[0] = b1_row;
		for ( uint32_t s = 1u; s < 16u; ++s )
			b16_rows[s] = { s, 0u, 20u + s };
		Need(rig.Run(b16_rows, 16u, 1u, &b16_out, 0u, 0u) != 0, model, "B16 decode runs", cached, 0u, 0u);
		Need(memcmp(b1_out.data(), b16_out.data(), G::kHidden * sizeof(uint16_t)) == 0, model,
			"B16 lane0 equals B1 decode bit for bit", cached, 0u, 0u);
	}
	{
		static const uint32_t mix_rows[2] = { 20u, 60u };
		static const uint32_t mix_seqs[2] = { 8u, 4u };
		for ( uint32_t c = 0u; c < 2u; ++c )
		{
			const uint32_t per_seq = mix_rows[c], seqs = mix_seqs[c];
			std::vector<VfRow> solo(per_seq), batch((uint64_t)per_seq * seqs);
			std::vector<uint16_t> solo_out, batch_out;
			for ( uint32_t r = 0u; r < per_seq; ++r )
			{
				solo[r] = { 0u, cached + r, 31u + c };
				batch[r] = solo[r];
			}
			for ( uint32_t s = 1u; s < seqs; ++s )
				for ( uint32_t r = 0u; r < per_seq; ++r )
					batch[(uint64_t)s * per_seq + r] = { s, r, 41u + s };
			memset(rig.host_context, 0, sizeof(rig.host_context));
			rig.host_context[0] = cached;
			Need(rig.Load(cached_state) != 0 && rig.Run(solo.data(), per_seq, 1u, &solo_out, 0u, 0u) != 0, model,
				"solo mixed-prefill reference runs", per_seq, seqs, 0u);
			memset(rig.host_context, 0, sizeof(rig.host_context));
			rig.host_context[0] = cached;
			Need(rig.Load(cached_state) != 0 && rig.Run(batch.data(), (uint32_t)batch.size(), 1u, &batch_out, 0u, 0u) != 0, model,
				"batched mixed-prefill runs", per_seq, seqs, 0u);
			Need(memcmp(solo_out.data(), batch_out.data(), (uint64_t)per_seq * G::kHidden * sizeof(uint16_t)) == 0, model,
				"batched mixed-prefill lane0 equals solo prefill bit for bit (per_seq, seqs, first diff row)", per_seq, seqs,
				FirstDifference(solo_out, std::vector<uint16_t>(batch_out.begin(), batch_out.begin() + (ptrdiff_t)solo_out.size()), G::kHidden));
		}
		{
			static const uint32_t rais_lens[8] = { 24u, 36u, 18u, 40u, 28u, 20u, 44u, 32u };
			std::vector<VfRow> solo_pf(rais_lens[0]), b8_pf, b8_dec(8u);
			std::vector<uint16_t> solo_pf_out, solo_dec_out, b8_pf_out, b8_dec_out;
			for ( uint32_t r = 0u; r < rais_lens[0]; ++r )
			{
				solo_pf[r] = { 0u, r, 61u };
				b8_pf.push_back(solo_pf[r]);
			}
			for ( uint32_t s = 1u; s < 8u; ++s )
			{
				const uint32_t base_pos = (s == 2u || s == 5u) ? cached : 0u;
				for ( uint32_t r = 0u; r < rais_lens[s]; ++r )
					b8_pf.push_back({ s, base_pos + r, 71u + s });
			}
			VfRow solo_dec = { 0u, rais_lens[0], 91u };
			b8_dec[0] = solo_dec;
			for ( uint32_t s = 1u; s < 8u; ++s )
			{
				const uint32_t base_pos = (s == 2u || s == 5u) ? cached : 0u;
				b8_dec[s] = { s, base_pos + rais_lens[s], 101u + s };
			}
			memset(rig.host_context, 0, sizeof(rig.host_context));
			Need(rig.Load(cached_state) != 0 && rig.Run(solo_pf.data(), (uint32_t)solo_pf.size(), 1u, &solo_pf_out, 1u, rais_lens[0]) != 0, model,
				"RAIS solo prefill wave runs", rais_lens[0], 0u, 0u);
			Need(rig.Run(&solo_dec, 1u, 1u, &solo_dec_out, 0u, 0u) != 0, model, "RAIS solo post-prefill B1 decode runs", rais_lens[0], 0u, 0u);
			memset(rig.host_context, 0, sizeof(rig.host_context));
			Need(rig.Load(cached_state) != 0, model, "RAIS B8 state restores", rais_lens[0], 0u, 0u);
			for ( uint32_t warm_s : { 2u, 5u } )
			{
				std::vector<VfRow> wp(cached);
				for ( uint32_t r = 0u; r < cached; ++r )
					wp[r] = { warm_s, r, 55u + warm_s };
				Need(rig.Run(wp.data(), cached, 1u, 0, 1u, cached) != 0, model, "RAIS B8 warm prefix seed runs", warm_s, cached, 0u);
			}
			Need(rig.Run(b8_pf.data(), (uint32_t)b8_pf.size(), 1u, &b8_pf_out, 1u, 0u) != 0, model,
				"RAIS B8 mixed cold+warm prefill wave runs", (uint32_t)b8_pf.size(), 8u, 0u);
			Need(rig.Run(b8_dec.data(), 8u, 1u, &b8_dec_out, 0u, 0u) != 0, model, "RAIS B8 post-prefill decode runs", 8u, 0u, 0u);
			Need(memcmp(solo_pf_out.data(), b8_pf_out.data(), (uint64_t)rais_lens[0] * G::kHidden * sizeof(uint16_t)) == 0, model,
				"RAIS B8 mixed prefill wave lane0 equals solo prefill wave bit for bit (first diff row)",
				FirstDifference(solo_pf_out, std::vector<uint16_t>(b8_pf_out.begin(), b8_pf_out.begin() + (ptrdiff_t)solo_pf_out.size()), G::kHidden), 0u, 0u);
			Need(memcmp(solo_dec_out.data(), b8_dec_out.data(), G::kHidden * sizeof(uint16_t)) == 0, model,
				"RAIS B8 post-prefill decode lane0 equals B1 decode bit for bit", 0u, 0u, 0u);
		}
	}
	Need(rig.KvClean() != 0u, model, "prefix-exact steps reported no KV access error", cached, 0u, 0u);
	printf("ok %s prefix-exact + 5c B1==B8==B16: cached=%u warm deltas 1..128 + mixed prefill bit-exact\n", model, cached);
}

template<class G>
static void CheckSubBlockResume(uint32_t linear_bytes, const char *model, uint32_t cached)
{
	static const uint32_t deltas[] = { 1u, 4u, 8u, 16u, 23u };
	const uint32_t max_total = cached + 32u;
	VfRig<G> rig;
	std::vector<VfRow> all_rows(max_total);
	std::vector<uint8_t> cached_state;
	Need(rig.Open(linear_bytes) != 0 && rig.Reset() != 0, model, "sub-block synthetic stage opens", cached, 0u, 0u);
	for ( uint32_t position = 0u; position < max_total; ++position )
		all_rows[position] = { 0u, position, 0u };
	Need(rig.Run(all_rows.data(), cached, 1u, 0, 1u, cached) != 0, model, "sub-block cached prefix prefill runs", cached, 0u, 0u);
	cached_state = rig.Save();
	Need(!cached_state.empty(), model, "sub-block cached prefix state saves", cached, 0u, 0u);
	for ( uint32_t delta : deltas )
	{
		const uint32_t total = cached + delta;
		std::vector<uint16_t> cold_out, warm_out;
		std::vector<uint8_t> cold_state, warm_state;
		Need(rig.Reset() != 0 && rig.Run(all_rows.data(), total, 1u, &cold_out, 1u, total) != 0, model, "sub-block cold prefill runs", total, delta, 0u);
		cold_state = rig.Save();
		std::vector<uint16_t> cold_tail(cold_out.begin() + (ptrdiff_t)((uint64_t)cached * G::kHidden), cold_out.end());
		memset(rig.host_context, 0, sizeof(rig.host_context));
		rig.host_context[0] = cached;
		Need(rig.Load(cached_state) != 0 && rig.Run(all_rows.data() + cached, delta, 1u, &warm_out, 1u, total) != 0,
			model, "sub-block warm delta prefill runs", cached, delta, 0u);
		warm_state = rig.Save();
		Need(FirstDifference(warm_out, cold_tail, G::kHidden) == UINT32_MAX, model,
			"sub-block warm delta equals cold bit for bit (delta, first diff row)", delta, FirstDifference(warm_out, cold_tail, G::kHidden), 0u);
		Need(rig.KvMatches(warm_state, cold_state, total) != 0u && rig.RecurrentMatches(warm_state, cold_state) != 0u, model,
			"sub-block warm delta matches cold KV and recurrent state bit for bit", delta, 0u, 0u);
	}
	{
		std::vector<uint16_t> cold_out, b8_lro1_out, b8_lro0_out;
		Need(rig.Reset() != 0 && rig.Run(all_rows.data(), cached + 1u, 1u, &cold_out, 1u, cached + 1u) != 0, model, "sub-block B1 cold runs", cached, 0u, 0u);
		std::vector<VfRow> b8_rows;
		b8_rows.push_back(all_rows[cached]);
		for ( uint32_t s = 1u; s < 8u; ++s )
			for ( uint32_t r = 0u; r < 30u; ++r )
				b8_rows.push_back({ s, r, 41u + s });
		memset(rig.host_context, 0, sizeof(rig.host_context));
		rig.host_context[0] = cached;
		Need(rig.Load(cached_state) != 0 && rig.Run(b8_rows.data(), (uint32_t)b8_rows.size(), 1u, &b8_lro1_out, 1u, 0u) != 0,
			model, "sub-block B8 lro=1 runs", cached, 0u, 0u);
		Need(memcmp(cold_out.data() + (uint64_t)cached * G::kHidden, b8_lro1_out.data(), G::kHidden * sizeof(uint16_t)) == 0,
			model, "sub-block B8 lro=1 warm(+1) lane0 equals cold bit for bit", cached, 0u, 0u);
		memset(rig.host_context, 0, sizeof(rig.host_context));
		rig.host_context[0] = cached;
		Need(rig.Load(cached_state) != 0 && rig.Run(b8_rows.data(), (uint32_t)b8_rows.size(), 1u, &b8_lro0_out, 0u, 0u) != 0,
			model, "sub-block B8 lro=0 runs", cached, 0u, 0u);
		Need(memcmp(cold_out.data() + (uint64_t)cached * G::kHidden, b8_lro0_out.data(), G::kHidden * sizeof(uint16_t)) == 0,
			model, "sub-block B8 lro=0 warm(+1) lane0 equals cold bit for bit", cached, 0u, 0u);
	}
	Need(rig.KvClean() != 0u, model, "sub-block resume reported no KV access error", cached, 0u, 0u);
	printf("ok %s sub-block 5c: cached=%u warm(+1..23) + B8 warm(+1) lro=0/1 == cold bit-exact\n", model, cached);
}

int main(void)
{
	CheckOverlayAndBatchInvariance();
	Check<Small27b>(1u, "qwen3.8-27b (fp8 linear)");
	Check<Small27b>(2u, "qwen3.8-27b (bf16 linear)");
	Check<SmallMax>(2u, "qwen3.8-max");
	Check<SmallFlash>(2u, "qwen3.8-flash");
	CheckPrefixExact<Small27b>(1u, "qwen3.8-27b (fp8 linear)", 64u);
	CheckPrefixExact<Small27b>(2u, "qwen3.8-27b (bf16 linear)", 64u);
	CheckPrefixExact<SmallMax>(2u, "qwen3.8-max", 64u);
	CheckPrefixExact<SmallFlash>(2u, "qwen3.8-flash (dense skip)", 32u);
	CheckPrefixExact<SmallFlash>(2u, "qwen3.8-flash (32-aligned sub-block)", 96u);
	CheckPrefixExact<SmallFlash>(2u, "qwen3.8-flash (compact indexer)", 128u);
	CheckSubBlockResume<SmallFlash>(2u, "qwen3.8-flash (unaligned prompt ckpt)", 69u);
	printf("PASS qwen38 verify frames: every row of every verify frame equals one-row decode bit for bit, keep_rows restores the gated delta-net, "
		"n-gram and index-tail state of the kept rows, and a rejected tail leaves no trace\n");
	return 0;
}

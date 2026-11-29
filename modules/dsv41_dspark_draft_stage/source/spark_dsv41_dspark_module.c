#include "inference/kernels/dspark_draft_stage_common.h"
#include "inference/kernels/topk_exact_plan.h"
#include "skl2_norm_embedded.h"
#include "skl2_route_embedded.h"

#define DS41_HIDDEN 5120u
#define DS41_TAPS 3u
#define DS41_TAP_WIDTH (DS41_TAPS * DS41_HIDDEN)
#define DS41_STAGES 3u
#define DS41_LAYERS 40u
#define DS41_HEADS 64u
#define DS41_HEAD_DIM 512u
#define DS41_ROPE 64u
#define DS41_QUERY_RANK 1280u
#define DS41_QUERY_WIDTH (DS41_HEADS * DS41_HEAD_DIM)
#define DS41_GROUPS 8u
#define DS41_GROUP_WIDTH (DS41_QUERY_WIDTH / DS41_GROUPS)
#define DS41_O_RANK 1024u
#define DS41_O_WIDTH (DS41_GROUPS * DS41_O_RANK)
#define DS41_WINDOW 128u
#define DS41_BLOCK 5u
#define DS41_BRANCHES 2u
#define DS41_BRANCH_LEN 3u
#define DS41_VOCAB 129280u
#define DS41_MARKOV 256u
#define DS41_EXPERTS 128u
#define DS41_ACTIVE 3u
#define DS41_PAIRS (DS41_BLOCK * DS41_ACTIVE)
#define DS41_MOE 2304u
#define DS41_HC 4u
#define DS41_HC_MIX ((2u + DS41_HC) * DS41_HC)
#define DS41_HC_TASKS (DS41_HC_MIX + 1u)
#define DS41_HC_PARTIALS (DS41_HC_TASKS * 8u)
#define DS41_HC_FLAT (DS41_HC * DS41_HIDDEN)
#define DS41_SINKHORN 20u
#define DS41_CONFIDENCE (DS41_HIDDEN + DS41_MARKOV)
#define DS41_SAMPLED 64u
#define DS41_QDQ 32u
#define DS41_INGEST_ROWS DS41_WINDOW
#define DS41_LINEAR_ROWS DSPARK_SKINNY_ROWS_WIDE
#define DS41_TOPK_CHUNK 2048u
#define DS41_EXPERT_NEURONS 64u
#define DS41_SEQUENCES_MAX 1024u
#define DS41_RING_ELEMENTS ((uint64_t)DS41_STAGES * DS41_WINDOW * DS41_HEAD_DIM)
#define DS41_RING_BYTES (DS41_RING_ELEMENTS * sizeof(uint16_t))
#define DS41_STAGE_RING (DS41_WINDOW * DS41_HEAD_DIM)
#define DS41_EXPERT_PARTS 6u

typedef char ds41_check_active[(DS41_ACTIVE == 3u) ? 1 : -1];

typedef struct Ds41Matrix
{
	const uint8_t *weight;
	const uint8_t *scale;
	uint8_t *rows_scale;
	uint32_t rows;
	uint32_t columns;
} Ds41Matrix;

typedef struct Ds41Stage
{
	const float *sink;
	const uint16_t *q_norm;
	const uint16_t *kv_norm;
	const uint16_t *attn_norm;
	const uint16_t *ffn_norm;
	const uint16_t *gate;
	const float *gate_bias;
	const float *hc_attn_fn;
	const float *hc_attn_base;
	const float *hc_attn_scale;
	const float *hc_ffn_fn;
	const float *hc_ffn_base;
	const float *hc_ffn_scale;
	Ds41Matrix wq_a;
	Ds41Matrix wq_b;
	Ds41Matrix wkv;
	Ds41Matrix wo_a;
	Ds41Matrix wo_b;
	Ds41Matrix shared_w1;
	Ds41Matrix shared_w2;
	Ds41Matrix shared_w3;
	const uint8_t *const *experts;
} Ds41Stage;

typedef struct Ds41Draft
{
	const uint16_t *ring;
	uint64_t seed;
	uint32_t positions[DS41_BLOCK];
	uint32_t anchor;
	uint32_t noise;
	uint32_t greedy;
	uint32_t tree;
	uint32_t drafts;
	uint32_t top_k;
	float inverse_temperature;
	float nucleus;
	uint8_t valid[DS41_WINDOW];
} Ds41Draft;

typedef struct Ds41RoutePlan
{
	uint32_t expert[DS41_PAIRS];
	uint32_t count[DS41_PAIRS];
	uint32_t pairs[DS41_PAIRS][DS41_BLOCK];
} Ds41RoutePlan;

typedef struct Ds41Picks
{
	uint64_t keys[DS41_BLOCK];
	uint64_t alt_keys[DS41_BLOCK];
	uint64_t branch_keys[DS41_BRANCHES];
	uint32_t tokens[DS41_BLOCK];
	float scores[DS41_BLOCK];
	uint32_t alt_tokens[DS41_BLOCK];
	float alt_scores[DS41_BLOCK];
	uint32_t branch_fork[DS41_BRANCHES];
	uint32_t branch_len[DS41_BRANCHES];
	uint32_t branch_tokens[DS41_BRANCHES][DS41_BRANCH_LEN];
	float branch_scores[DS41_BRANCHES][DS41_BRANCH_LEN];
} Ds41Picks;

typedef struct Ds41Forward
{
	Ds41Draft *host_draft;
	Ds41Draft *draft;
	Ds41Picks *host_picks;
	Ds41Picks *picks;
	uint16_t *streams[2];
	float *mix_partials;
	float *pre_initial;
	float *attn_pre;
	float *attn_post;
	float *attn_comb;
	float *ffn_pre[2];
	float *ffn_post;
	float *ffn_comb;
	uint16_t *collapsed;
	uint16_t *x;
	uint16_t *xq;
	uint16_t *q_raw;
	uint16_t *q_normed;
	uint16_t *q_quant;
	uint16_t *q;
	uint16_t *kv_raw;
	uint16_t *kv;
	uint16_t *attended;
	uint16_t *grouped;
	uint16_t *projected;
	uint16_t *projected_quant;
	uint16_t *attn_out;
	float *route_weight;
	uint32_t *route_expert;
	Ds41RoutePlan *route_plan;
	float *gate_scores;
	uint16_t *pair_gate;
	uint16_t *pair_up;
	uint16_t *pair_hidden;
	uint16_t *pair_down;
	uint16_t *shared_gate;
	uint16_t *shared_up;
	uint16_t *shared_hidden;
	uint16_t *shared_out;
	uint16_t *moe_out;
	uint16_t *hidden;
	uint16_t *normed;
	float *logits;
	float *row;
	float *softmax_partials;
	float *topk_values;
	uint32_t *topk_positions;
	uint32_t *candidates;
} Ds41Forward;

typedef struct Ds41State
{
	SparkWeightdLazyPack *pack;
	SparkGpuStream stream;
	uint32_t multiprocessors;
	uint32_t noise_token;
	float epsilon;
	float hc_epsilon;
	float route_scale;
	float swiglu_limit;
	float rope_theta;
	float softmax_scale;
	float *rope_inverse;
	const uint16_t *embed;
	const uint16_t *head;
	const uint16_t *final_norm;
	const uint16_t *markov_embed;
	const uint16_t *markov_head;
	const uint16_t *confidence;
	const uint16_t *main_norm;
	Ds41Matrix main_proj;
	Ds41Stage stages[DS41_STAGES];
	const uint8_t **expert_table;
	uint8_t *rows_scales;
	uint64_t rows_scales_bytes;
	Ds41Forward forward;
	SparkDrafterGraphCache graphs;
	uint16_t *host_taps;
	uint32_t *host_positions;
	uint16_t *taps;
	uint16_t *taps_quant;
	uint32_t *positions;
	uint16_t *main_raw;
	uint16_t *main;
	uint16_t *main_quant;
	uint16_t *key_raw;
	uint16_t *rings;
	DsparkRingPool ring;
	uint64_t frames;
	uint64_t rows;
} Ds41State;

#define DS41_NORM(id, gx, gy, bx, s, ...) SPARK_GPU_LAUNCH(kNormSkl2Cubin, kNormSkl2Cubin, sizeof(kNormSkl2Cubin), (const char *)kNormSkl2Manifest, sizeof(kNormSkl2Manifest) - 1u, kNormSkl2Names, (uint32_t)NORMSKL2_COUNT, (id), (gx), (gy), 1u, (bx), 1u, 1u, 1u, 0u, (s), __VA_ARGS__)
#define DS41_ROUTE(id, gx, gy, bx, s, ...) SPARK_GPU_LAUNCH(kRouteSkl2Cubin, kRouteSkl2Cubin, sizeof(kRouteSkl2Cubin), (const char *)kRouteSkl2Manifest, sizeof(kRouteSkl2Manifest) - 1u, kRouteSkl2Names, (uint32_t)ROUTESKL2_COUNT, (id), (gx), (gy), 1u, (bx), 1u, 1u, 1u, 0u, (s), __VA_ARGS__)

static SparkGpuError Ds41TopkExactLaunch(const float *scores, uint32_t rows, uint32_t n, uint32_t k, uint32_t chunk, uint32_t chunked_rows,
	float *scratch_values, uint32_t *scratch_positions, uint64_t scratch_entries, uint32_t *out_indices, SparkGpuStream stream)
{
	const uint64_t level = LmTopkExactCandidateEntries(n, k, chunk);
	if ( rows == 0u || k == 0u )
		return SPARK_GPU_SUCCESS;
	if ( rows <= chunked_rows && level != 0u )
	{
		if ( scratch_values == 0 || scratch_positions == 0 || (uint64_t)rows * level * 2u > scratch_entries )
			return SPARK_GPU_ERROR_INVALID_VALUE;
		if ( LmTopkExactCandidateEntries((uint32_t)level, k, chunk) == 0u )
		{
			const uint32_t chunks = (n + chunk - 1u) / chunk;
			const SparkGpuArg a[] = { DA_P(scores), DA_P(scratch_values), DA_P(scratch_positions), DA_U32(n), DA_U32(k), DA_U32(chunk),
				DA_U32(chunks), DA_P(out_indices), DA_P(0), DA_P(0), DA_P(0), DA_U32(0u), DA_U32(1u) };
			SparkGpuError err = SparkGpuLaunchArgs(kRouteSkl2Cubin, kRouteSkl2Cubin, sizeof(kRouteSkl2Cubin), (const char *)kRouteSkl2Manifest,
				sizeof(kRouteSkl2Manifest) - 1u, kRouteSkl2Names, (uint32_t)ROUTESKL2_COUNT, ROUTESKL2_d41_topk_exact_chunk_reg_256,
				chunks, rows, 1u, DSPARK_THREADS, 1u, 1u, 1u, 0u, stream, a, (uint32_t)(sizeof(a) / sizeof(a[0])));
			if ( err != SPARK_GPU_SUCCESS )
				return err;
			return SparkGpuLaunchArgs(kRouteSkl2Cubin, kRouteSkl2Cubin, sizeof(kRouteSkl2Cubin), (const char *)kRouteSkl2Manifest,
				sizeof(kRouteSkl2Manifest) - 1u, kRouteSkl2Names, (uint32_t)ROUTESKL2_COUNT, ROUTESKL2_d41_topk_exact_gather_reg_256,
				rows, 1u, 1u, DSPARK_THREADS, 1u, 1u, 1u, 0u, stream, a, (uint32_t)(sizeof(a) / sizeof(a[0])));
		}
	}
	return DS41_ROUTE(ROUTESKL2_d41_topk_exact_fast_256, rows, 1u, DSPARK_THREADS, stream, DA_P(scores), DA_P(0), DA_P(0), DA_U32(n),
		DA_U32(k), DA_U32(n), DA_U32(1u), DA_P(out_indices), DA_P(0), DA_P(0), DA_P(0), DA_U32(0u), DA_U32(1u));
}

static SparkStatus Ds41ConfigFloat(const SparkJsonDocument *document, int32_t object, const char *name, float *value)
{
	const int32_t token = DsparkMember(document, object, name);
	if ( token < 0 || SparkJsonGetFloat(document, token, value) != SPARK_STATUS_OK )
	{
		fprintf(stderr, "dsv41 dspark: checkpoint_config %s is missing\n", name);
		return SPARK_STATUS_SCHEMA_ERROR;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus Ds41Shape(Ds41State *state, const SparkJsonDocument *document)
{
	const int32_t config = DsparkMember(document, SparkJsonGetRootToken(document), "config");
	const int32_t checkpoint = DsparkMember(document, config, "checkpoint_config");
	const int32_t noise = DsparkMember(document, checkpoint, "dspark_noise_token_id");
	const DsparkExpectedU64 expected[] = {
		{checkpoint, "dim", DS41_HIDDEN}, {checkpoint, "n_heads", DS41_HEADS}, {checkpoint, "head_dim", DS41_HEAD_DIM},
		{checkpoint, "rope_head_dim", DS41_ROPE}, {checkpoint, "q_lora_rank", DS41_QUERY_RANK}, {checkpoint, "o_groups", DS41_GROUPS},
		{checkpoint, "o_lora_rank", DS41_O_RANK}, {checkpoint, "window_size", DS41_WINDOW}, {checkpoint, "dspark_block_size", DS41_BLOCK},
		{checkpoint, "vocab_size", DS41_VOCAB}, {checkpoint, "dspark_markov_rank", DS41_MARKOV}, {checkpoint, "dspark_n_routed_experts", DS41_EXPERTS},
		{checkpoint, "dspark_n_activated_experts", DS41_ACTIVE}, {checkpoint, "moe_inter_dim", DS41_MOE}, {checkpoint, "hc_mult", DS41_HC},
		{checkpoint, "hc_sinkhorn_iters", DS41_SINKHORN}, {checkpoint, "n_mtp_layers", DS41_STAGES}, {checkpoint, "n_layers", DS41_LAYERS},
	};
	uint64_t value = 0u;
	SparkStatus status = DsparkCheckU64Table(document, "dsv41 dspark", expected, (uint32_t)(sizeof(expected) / sizeof(expected[0])));
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( noise < 0 || SparkJsonGetUInt64(document, noise, &value) != SPARK_STATUS_OK || value >= DS41_VOCAB )
	{
		fprintf(stderr, "dsv41 dspark: checkpoint_config dspark_noise_token_id is missing or outside the vocabulary\n");
		return SPARK_STATUS_SCHEMA_ERROR;
	}
	state->noise_token = (uint32_t)value;
	status = Ds41ConfigFloat(document, checkpoint, "norm_eps", &state->epsilon);
	if ( status == SPARK_STATUS_OK )
		status = Ds41ConfigFloat(document, checkpoint, "hc_eps", &state->hc_epsilon);
	if ( status == SPARK_STATUS_OK )
		status = Ds41ConfigFloat(document, checkpoint, "route_scale", &state->route_scale);
	if ( status == SPARK_STATUS_OK )
		status = Ds41ConfigFloat(document, checkpoint, "swiglu_limit", &state->swiglu_limit);
	if ( status == SPARK_STATUS_OK )
		status = Ds41ConfigFloat(document, checkpoint, "rope_theta", &state->rope_theta);
	state->softmax_scale = (float)(1.0 / sqrt((double)DS41_HEAD_DIM));
	return status;
}

static SparkStatus Ds41Named(const Ds41State *state, const SparkJsonDocument *document, uint64_t payload_base, const char *format, uint32_t stage,
	const char *suffix, uint64_t bytes, const void **pointer)
{
	char name[160];
	snprintf(name, sizeof(name), format, stage, suffix);
	return DsparkTensorBytes(state->pack, document, payload_base, "dsv41 dspark", name, bytes, pointer);
}

static SparkStatus Ds41MatrixLoad(Ds41State *state, const SparkJsonDocument *document, uint64_t payload_base, uint32_t stage, const char *prefix,
	uint32_t rows, uint32_t columns, Ds41Matrix *matrix)
{
	char weight[128], scale[128];
	const void *pointer = 0;
	SparkStatus status;
	snprintf(weight, sizeof(weight), "%s.weight", prefix);
	snprintf(scale, sizeof(scale), "%s.scale", prefix);
	matrix->rows = rows;
	matrix->columns = columns;
	status = Ds41Named(state, document, payload_base, "mtp.%u.%s", stage, weight, (uint64_t)rows * columns, &pointer);
	matrix->weight = (const uint8_t *)pointer;
	if ( status == SPARK_STATUS_OK )
		status = Ds41Named(state, document, payload_base, "mtp.%u.%s", stage, scale, (uint64_t)(rows / DS41_QDQ) * (columns / DS41_QDQ), &pointer);
	matrix->scale = (const uint8_t *)pointer;
	state->rows_scales_bytes += (uint64_t)rows * (columns / DS41_QDQ);
	return status;
}

static SparkStatus Ds41StageLoad(Ds41State *state, const SparkJsonDocument *document, uint64_t payload_base, uint32_t stage, const uint8_t **table)
{
	Ds41Stage *s = &state->stages[stage];
	const struct
	{
		const char *suffix;
		uint64_t bytes;
		const void **pointer;
	} plain[] = {
		{"attn.attn_sink", DS41_HEADS * sizeof(float), (const void **)&s->sink},
		{"attn.q_norm.weight", DS41_QUERY_RANK * sizeof(uint16_t), (const void **)&s->q_norm},
		{"attn.kv_norm.weight", DS41_HEAD_DIM * sizeof(uint16_t), (const void **)&s->kv_norm},
		{"attn_norm.weight", DS41_HIDDEN * sizeof(uint16_t), (const void **)&s->attn_norm},
		{"ffn_norm.weight", DS41_HIDDEN * sizeof(uint16_t), (const void **)&s->ffn_norm},
		{"ffn.gate.weight", (uint64_t)DS41_EXPERTS * DS41_HIDDEN * sizeof(uint16_t), (const void **)&s->gate},
		{"ffn.gate.bias", DS41_EXPERTS * sizeof(float), (const void **)&s->gate_bias},
		{"hc_attn_fn", (uint64_t)DS41_HC_MIX * DS41_HC_FLAT * sizeof(float), (const void **)&s->hc_attn_fn},
		{"hc_attn_base", DS41_HC_MIX * sizeof(float), (const void **)&s->hc_attn_base},
		{"hc_attn_scale", 3u * sizeof(float), (const void **)&s->hc_attn_scale},
		{"hc_ffn_fn", (uint64_t)DS41_HC_MIX * DS41_HC_FLAT * sizeof(float), (const void **)&s->hc_ffn_fn},
		{"hc_ffn_base", DS41_HC_MIX * sizeof(float), (const void **)&s->hc_ffn_base},
		{"hc_ffn_scale", 3u * sizeof(float), (const void **)&s->hc_ffn_scale},
	};
	const struct
	{
		const char *prefix;
		uint32_t rows;
		uint32_t columns;
		Ds41Matrix *matrix;
	} matrices[] = {
		{"attn.wq_a", DS41_QUERY_RANK, DS41_HIDDEN, &s->wq_a}, {"attn.wq_b", DS41_QUERY_WIDTH, DS41_QUERY_RANK, &s->wq_b},
		{"attn.wkv", DS41_HEAD_DIM, DS41_HIDDEN, &s->wkv}, {"attn.wo_a", DS41_O_WIDTH, DS41_GROUP_WIDTH, &s->wo_a},
		{"attn.wo_b", DS41_HIDDEN, DS41_O_WIDTH, &s->wo_b}, {"ffn.shared_experts.w1", DS41_MOE, DS41_HIDDEN, &s->shared_w1},
		{"ffn.shared_experts.w2", DS41_HIDDEN, DS41_MOE, &s->shared_w2}, {"ffn.shared_experts.w3", DS41_MOE, DS41_HIDDEN, &s->shared_w3},
	};
	const struct
	{
		const char *name;
		uint32_t rows;
		uint32_t columns;
	} parts[DS41_EXPERT_PARTS / 2u] = {{"w1", DS41_MOE, DS41_HIDDEN}, {"w2", DS41_HIDDEN, DS41_MOE}, {"w3", DS41_MOE, DS41_HIDDEN}};
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t index = 0u; index < sizeof(plain) / sizeof(plain[0]) && status == SPARK_STATUS_OK; index++ )
		status = Ds41Named(state, document, payload_base, "mtp.%u.%s", stage, plain[index].suffix, plain[index].bytes, plain[index].pointer);
	for ( uint32_t index = 0u; index < sizeof(matrices) / sizeof(matrices[0]) && status == SPARK_STATUS_OK; index++ )
		status = Ds41MatrixLoad(state, document, payload_base, stage, matrices[index].prefix, matrices[index].rows, matrices[index].columns,
			matrices[index].matrix);
	for ( uint32_t expert = 0u; expert < DS41_EXPERTS && status == SPARK_STATUS_OK; expert++ )
		for ( uint32_t part = 0u; part < DS41_EXPERT_PARTS / 2u && status == SPARK_STATUS_OK; part++ )
		{
			char name[128];
			const void *pointer = 0;
			snprintf(name, sizeof(name), "ffn.experts.%u.%s.scale", expert, parts[part].name);
			status = Ds41Named(state, document, payload_base, "mtp.%u.%s", stage, name,
				(uint64_t)parts[part].rows * (parts[part].columns / DS41_QDQ), &pointer);
			table[((uint64_t)stage * DS41_EXPERTS + expert) * DS41_EXPERT_PARTS + 2u * part] = (const uint8_t *)pointer;
			snprintf(name, sizeof(name), "ffn.experts.%u.%s.weight", expert, parts[part].name);
			if ( status == SPARK_STATUS_OK )
				status = Ds41Named(state, document, payload_base, "mtp.%u.%s", stage, name, (uint64_t)parts[part].rows * (parts[part].columns / 2u),
					&pointer);
			table[((uint64_t)stage * DS41_EXPERTS + expert) * DS41_EXPERT_PARTS + 2u * part + 1u] = (const uint8_t *)pointer;
		}
	return status;
}

static SparkStatus Ds41Weights(Ds41State *state, const char *pack_path, const uint8_t **table)
{
	SparkJsonDocument document;
	uint64_t payload_base = 0u;
	SparkStatus status;
	memset(&document, 0, sizeof(document));
	status = DsparkLoadManifest(pack_path, &document, &payload_base);
	if ( status == SPARK_STATUS_OK )
		status = Ds41Shape(state, &document);
	if ( status == SPARK_STATUS_OK )
		status = DsparkTensorBf16(state->pack, &document, payload_base, "dsv41 dspark", "target.embed", (uint64_t)DS41_VOCAB * DS41_HIDDEN, &state->embed);
	if ( status == SPARK_STATUS_OK )
		status = DsparkTensorBf16(state->pack, &document, payload_base, "dsv41 dspark", "target.head", (uint64_t)DS41_VOCAB * DS41_HIDDEN, &state->head);
	if ( status == SPARK_STATUS_OK )
		status = Ds41Named(state, &document, payload_base, "mtp.%u.%s", DS41_STAGES - 1u, "norm.weight", DS41_HIDDEN * sizeof(uint16_t),
			(const void **)&state->final_norm);
	if ( status == SPARK_STATUS_OK )
		status = Ds41Named(state, &document, payload_base, "mtp.%u.%s", DS41_STAGES - 1u, "markov_head.embed.weight",
			(uint64_t)DS41_VOCAB * DS41_MARKOV * sizeof(uint16_t), (const void **)&state->markov_embed);
	if ( status == SPARK_STATUS_OK )
		status = Ds41Named(state, &document, payload_base, "mtp.%u.%s", DS41_STAGES - 1u, "markov_head.head.weight",
			(uint64_t)DS41_VOCAB * DS41_MARKOV * sizeof(uint16_t), (const void **)&state->markov_head);
	if ( status == SPARK_STATUS_OK )
		status = Ds41Named(state, &document, payload_base, "mtp.%u.%s", DS41_STAGES - 1u, "confidence_head.proj.weight",
			DS41_CONFIDENCE * sizeof(uint16_t), (const void **)&state->confidence);
	if ( status == SPARK_STATUS_OK )
		status = Ds41Named(state, &document, payload_base, "mtp.%u.%s", 0u, "main_norm.weight", DS41_HIDDEN * sizeof(uint16_t),
			(const void **)&state->main_norm);
	if ( status == SPARK_STATUS_OK )
		status = Ds41MatrixLoad(state, &document, payload_base, 0u, "main_proj", DS41_HIDDEN, DS41_TAP_WIDTH, &state->main_proj);
	for ( uint32_t stage = 0u; stage < DS41_STAGES && status == SPARK_STATUS_OK; stage++ )
		status = Ds41StageLoad(state, &document, payload_base, stage, table);
	SparkJsonDocumentDestroy(&document);
	return status;
}

static SparkStatus Ds41Expand(Ds41State *state, Ds41Matrix *matrix, uint64_t *used)
{
	const uint32_t groups = matrix->columns / DS41_QDQ;
	matrix->rows_scale = state->rows_scales + *used;
	*used += (uint64_t)matrix->rows * groups;
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_expand_scales_256, state->multiprocessors, 1u, DSPARK_THREADS, 0u, state->stream,
			DA_P(matrix->scale), DA_P(0), DA_P(matrix->rows_scale), DA_U32(matrix->rows), DA_U32(groups), DA_U32(0u), DA_U32(0u)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus Ds41Tables(Ds41State *state, const uint8_t **table)
{
	static const float initial[DS41_BLOCK * DS41_HC] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
		0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
	uint64_t used = 0u;
	SparkStatus status;
	if ( !DSPARK_DEVICE(state->rows_scales, state->rows_scales_bytes) ||
		!DSPARK_DEVICE(state->expert_table, (uint64_t)DS41_STAGES * DS41_EXPERTS * DS41_EXPERT_PARTS) ||
		!DSPARK_DEVICE(state->rope_inverse, DS41_ROPE / 2u) )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	if ( SparkGpuMemcpy(state->expert_table, table, (size_t)DS41_STAGES * DS41_EXPERTS * DS41_EXPERT_PARTS * sizeof(*table),
			SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpy(state->forward.pre_initial, initial, sizeof(initial), SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	status = Ds41Expand(state, &state->main_proj, &used);
	for ( uint32_t stage = 0u; stage < DS41_STAGES && status == SPARK_STATUS_OK; stage++ )
	{
		Ds41Stage *s = &state->stages[stage];
		Ds41Matrix *matrices[] = {&s->wq_a, &s->wq_b, &s->wkv, &s->wo_a, &s->wo_b, &s->shared_w1, &s->shared_w2, &s->shared_w3};
		s->experts = (const uint8_t *const *)(state->expert_table + (uint64_t)stage * DS41_EXPERTS * DS41_EXPERT_PARTS);
		for ( uint32_t index = 0u; index < sizeof(matrices) / sizeof(matrices[0]) && status == SPARK_STATUS_OK; index++ )
			status = Ds41Expand(state, matrices[index], &used);
	}
	if ( status == SPARK_STATUS_OK )
		status = DsparkUploadRopeTable(state->rope_inverse, DS41_ROPE / 2u, DS41_ROPE, state->rope_theta, state->stream);
	if ( status == SPARK_STATUS_OK && (SparkGpuGetLastError() != SPARK_GPU_SUCCESS || SparkGpuStreamSynchronize(state->stream) != SPARK_GPU_SUCCESS) )
		status = SPARK_STATUS_INTERNAL_ERROR;
	return status;
}

static SparkStatus Ds41Scratch(Ds41State *state, uint64_t context_bytes)
{
	Ds41Forward *f = &state->forward;
	int multiprocessors = 0;
	if ( !DsparkRingPoolInit(&state->ring, DS41_WINDOW, DS41_SEQUENCES_MAX, context_bytes, DS41_RING_ELEMENTS, &state->rings) ||
		SparkGpuDeviceGetAttribute(&multiprocessors, SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) != SPARK_GPU_SUCCESS ||
		!DSPARK_HOST(state->host_taps, (size_t)DS41_INGEST_ROWS * DS41_TAP_WIDTH) ||
		!DSPARK_HOST(state->host_positions, DS41_INGEST_ROWS) || !DSPARK_HOST(f->host_draft, 1u) || !DSPARK_HOST(f->host_picks, 1u) ||
		!DSPARK_DEVICE(state->taps, (uint64_t)DS41_INGEST_ROWS * DS41_TAP_WIDTH) ||
		!DSPARK_DEVICE(state->taps_quant, (uint64_t)DS41_INGEST_ROWS * DS41_TAP_WIDTH) || !DSPARK_DEVICE(state->positions, DS41_INGEST_ROWS) ||
		!DSPARK_DEVICE(state->main_raw, (uint64_t)DS41_INGEST_ROWS * DS41_HIDDEN) ||
		!DSPARK_DEVICE(state->main, (uint64_t)DS41_INGEST_ROWS * DS41_HIDDEN) ||
		!DSPARK_DEVICE(state->main_quant, (uint64_t)DS41_INGEST_ROWS * DS41_HIDDEN) ||
		!DSPARK_DEVICE(state->key_raw, (uint64_t)DS41_INGEST_ROWS * DS41_HEAD_DIM) || !DSPARK_DEVICE(f->draft, 1u) || !DSPARK_DEVICE(f->picks, 1u) ||
		!DSPARK_DEVICE(f->streams[0], DS41_BLOCK * DS41_HC_FLAT) || !DSPARK_DEVICE(f->streams[1], DS41_BLOCK * DS41_HC_FLAT) ||
		!DSPARK_DEVICE(f->mix_partials, DS41_BLOCK * DS41_HC_PARTIALS) ||
		!DSPARK_DEVICE(f->pre_initial, DS41_BLOCK * DS41_HC) || !DSPARK_DEVICE(f->attn_pre, DS41_BLOCK * DS41_HC) ||
		!DSPARK_DEVICE(f->attn_post, DS41_BLOCK * DS41_HC) || !DSPARK_DEVICE(f->attn_comb, DS41_BLOCK * DS41_HC * DS41_HC) ||
		!DSPARK_DEVICE(f->ffn_pre[0], DS41_BLOCK * DS41_HC) || !DSPARK_DEVICE(f->ffn_pre[1], DS41_BLOCK * DS41_HC) ||
		!DSPARK_DEVICE(f->ffn_post, DS41_BLOCK * DS41_HC) || !DSPARK_DEVICE(f->ffn_comb, DS41_BLOCK * DS41_HC * DS41_HC) ||
		!DSPARK_DEVICE(f->collapsed, DS41_BLOCK * DS41_HIDDEN) || !DSPARK_DEVICE(f->x, DS41_BLOCK * DS41_HIDDEN) ||
		!DSPARK_DEVICE(f->xq, DS41_BLOCK * DS41_HIDDEN) || !DSPARK_DEVICE(f->q_raw, DS41_BLOCK * DS41_QUERY_RANK) ||
		!DSPARK_DEVICE(f->q_normed, DS41_BLOCK * DS41_QUERY_RANK) || !DSPARK_DEVICE(f->q_quant, DS41_BLOCK * DS41_QUERY_RANK) ||
		!DSPARK_DEVICE(f->q, (uint64_t)DS41_BLOCK * DS41_QUERY_WIDTH) || !DSPARK_DEVICE(f->kv_raw, DS41_BLOCK * DS41_HEAD_DIM) ||
		!DSPARK_DEVICE(f->kv, DS41_BLOCK * DS41_HEAD_DIM) || !DSPARK_DEVICE(f->attended, (uint64_t)DS41_BLOCK * DS41_QUERY_WIDTH) ||
		!DSPARK_DEVICE(f->grouped, (uint64_t)DS41_BLOCK * DS41_QUERY_WIDTH) || !DSPARK_DEVICE(f->projected, DS41_BLOCK * DS41_O_WIDTH) ||
		!DSPARK_DEVICE(f->projected_quant, DS41_BLOCK * DS41_O_WIDTH) || !DSPARK_DEVICE(f->attn_out, DS41_BLOCK * DS41_HIDDEN) ||
		!DSPARK_DEVICE(f->route_weight, DS41_PAIRS) || !DSPARK_DEVICE(f->route_expert, DS41_PAIRS) || !DSPARK_DEVICE(f->route_plan, 1u) ||
		!DSPARK_DEVICE(f->gate_scores, DS41_BLOCK * DS41_EXPERTS) || !DSPARK_DEVICE(f->pair_gate, DS41_PAIRS * DS41_MOE) ||
		!DSPARK_DEVICE(f->pair_up, DS41_PAIRS * DS41_MOE) || !DSPARK_DEVICE(f->pair_hidden, DS41_PAIRS * DS41_MOE) ||
		!DSPARK_DEVICE(f->pair_down, DS41_PAIRS * DS41_HIDDEN) || !DSPARK_DEVICE(f->shared_gate, DS41_BLOCK * DS41_MOE) ||
		!DSPARK_DEVICE(f->shared_up, DS41_BLOCK * DS41_MOE) || !DSPARK_DEVICE(f->shared_hidden, DS41_BLOCK * DS41_MOE) ||
		!DSPARK_DEVICE(f->shared_out, DS41_BLOCK * DS41_HIDDEN) || !DSPARK_DEVICE(f->moe_out, DS41_BLOCK * DS41_HIDDEN) ||
		!DSPARK_DEVICE(f->hidden, DS41_BLOCK * DS41_HIDDEN) || !DSPARK_DEVICE(f->normed, DS41_BLOCK * DS41_HIDDEN) ||
		!DSPARK_DEVICE(f->logits, (uint64_t)DS41_BLOCK * DS41_VOCAB) || !DSPARK_DEVICE(f->row, DS41_VOCAB) ||
		!DSPARK_DEVICE(f->candidates, DS41_SAMPLED) ||
		!DSPARK_DEVICE(f->softmax_partials, (uint64_t)DS41_BLOCK * 8u * (uint64_t)multiprocessors) ||
		!DSPARK_DEVICE(f->topk_values, 2u * LmTopkExactCandidateEntries(DS41_VOCAB, DS41_SAMPLED, DS41_TOPK_CHUNK)) ||
		!DSPARK_DEVICE(f->topk_positions, 2u * LmTopkExactCandidateEntries(DS41_VOCAB, DS41_SAMPLED, DS41_TOPK_CHUNK)) )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	state->multiprocessors = (uint32_t)multiprocessors;
	return SPARK_STATUS_OK;
}

static SparkStatus Ds41Linear(Ds41State *state, const Ds41Matrix *matrix, uint64_t row_offset, uint32_t outputs, const uint16_t *input,
	uint16_t *output, uint32_t rows)
{
	const uint32_t groups = matrix->columns / DS41_QDQ;
	for ( uint32_t first = 0u; first < rows; first += DS41_LINEAR_ROWS )
	{
		const uint32_t part = rows - first < DS41_LINEAR_ROWS ? rows - first : DS41_LINEAR_ROWS;
		if ( DsparkSkinnyMxfp8(matrix->weight + row_offset * matrix->columns, matrix->rows_scale + row_offset * groups,
				input + (uint64_t)first * matrix->columns, output + (uint64_t)first * outputs, part, matrix->columns, outputs, DS41_QDQ,
				state->stream) != SPARK_STATUS_OK )
			return SPARK_STATUS_INTERNAL_ERROR;
	}
	return SPARK_STATUS_OK;
}

static void Ds41Qdq(Ds41State *state, const uint16_t *input, uint16_t *output, uint32_t rows, uint32_t parts, uint32_t part_width,
	uint32_t to_part_major)
{
	const uint64_t groups = (uint64_t)rows * parts * part_width / DS41_QDQ;
	const uint64_t blocks = (groups + DSPARK_WARPS - 1u) / DSPARK_WARPS;
	const uint32_t grid = blocks < 4u * state->multiprocessors ? (uint32_t)blocks : 4u * state->multiprocessors;
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_qdq_transpose_256, grid, 1u, DSPARK_THREADS, 0u, state->stream, DA_P(input), DA_P(0),
		DA_P(output), DA_U32(rows), DA_U32(parts), DA_U32(part_width), DA_U32(to_part_major));
}

static SparkStatus Ds41IngestRows(DsparkRingSequence *sequence, uint32_t rows, void *ctx)
{
	Ds41State *state = (Ds41State *)ctx;
	SparkStatus status;
	Ds41Qdq(state, state->taps, state->taps_quant, rows, 1u, DS41_TAP_WIDTH, 0u);
	status = Ds41Linear(state, &state->main_proj, 0u, DS41_HIDDEN, state->taps_quant, state->main_raw, rows);
	if ( status != SPARK_STATUS_OK )
		return status;
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_rms_qdq_256, rows, 1u, DSPARK_THREADS, 0u, state->stream, DA_P(state->main_raw), DA_P(0),
		DA_P(0), DA_P(state->main_norm), DA_P(state->main_quant), DA_P(0), DA_U32(DS41_HIDDEN), DA_F32(state->epsilon));
	for ( uint32_t stage = 0u; stage < DS41_STAGES && status == SPARK_STATUS_OK; stage++ )
	{
		status = Ds41Linear(state, &state->stages[stage].wkv, 0u, DS41_HEAD_DIM, state->main_quant, state->key_raw, rows);
		if ( status == SPARK_STATUS_OK )
			(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_key_rows_256, rows, 1u, DSPARK_THREADS, 0u, state->stream, DA_P(state->key_raw),
				DA_P(state->stages[stage].kv_norm), DA_P(state->rope_inverse), DA_P(state->positions),
				DA_P(sequence->cache + (uint64_t)stage * DS41_STAGE_RING), DA_P(0), DA_U32(DS41_HEAD_DIM), DA_U32(DS41_ROPE),
				DA_F32(0.0f), DA_F32(state->epsilon));
	}
	if ( status == SPARK_STATUS_OK && SparkGpuGetLastError() != SPARK_GPU_SUCCESS )
		status = SPARK_STATUS_INTERNAL_ERROR;
	return DsparkSettle(state->stream, status);
}

static SparkStatus Ds41Ingest(void *opaque, const SparkTapStreamReaderFrame *frame)
{
	Ds41State *state = (Ds41State *)opaque;
	return DsparkRingIngestFrame(&state->ring, DS41_TAPS, DS41_HIDDEN, DS41_INGEST_ROWS, frame, state->host_taps, state->host_positions,
		state->taps, state->positions, state->stream, &state->frames, &state->rows, Ds41IngestRows, state);
}

static SparkStatus Ds41Attention(Ds41State *state, uint32_t stage)
{
	Ds41Forward *f = &state->forward;
	const Ds41Stage *s = &state->stages[stage];
	const SparkGpuStream stream = state->stream;
	const uint32_t *positions = f->draft->positions;
	const uint32_t rope_grid = (DS41_BLOCK * DS41_HEADS * (DS41_ROPE / 2u) + DSPARK_THREADS - 1u) / DSPARK_THREADS;
	SparkStatus status = Ds41Linear(state, &s->wq_a, 0u, DS41_QUERY_RANK, f->xq, f->q_raw, DS41_BLOCK);
	if ( status != SPARK_STATUS_OK )
		return status;
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_rms_qdq_256, DS41_BLOCK, 1u, DSPARK_THREADS, 0u, stream, DA_P(f->q_raw), DA_P(0), DA_P(0),
		DA_P(s->q_norm), DA_P(f->q_quant), DA_P(0), DA_U32(DS41_QUERY_RANK), DA_F32(state->epsilon));
	status = Ds41Linear(state, &s->wq_b, 0u, DS41_QUERY_WIDTH, f->q_quant, f->q, DS41_BLOCK);
	if ( status == SPARK_STATUS_OK )
		status = Ds41Linear(state, &s->wkv, 0u, DS41_HEAD_DIM, f->xq, f->kv_raw, DS41_BLOCK);
	if ( status != SPARK_STATUS_OK )
		return status;
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_rope_256, rope_grid, 1u, DSPARK_THREADS, 0u, stream, DA_P(f->q), DA_P(0),
		DA_P(state->rope_inverse), DA_P(positions), DA_P(0), DA_P(0), DA_U32(DS41_BLOCK), DA_U32(DS41_HEADS), DA_F32(1.0f), DA_F32(0.0f));
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_key_rows_256, DS41_BLOCK, 1u, DSPARK_THREADS, 0u, stream, DA_P(f->kv_raw), DA_P(s->kv_norm),
		DA_P(state->rope_inverse), DA_P(positions), DA_P(0), DA_P(f->kv), DA_U32(DS41_HEAD_DIM), DA_U32(DS41_ROPE), DA_F32(0.0f),
		DA_F32(state->epsilon));
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_attn_256, DS41_HEADS, DS41_BLOCK, DSPARK_THREADS, 0u, stream, DA_P(f->q), DA_P(f->kv),
		DA_P((const uint64_t *)(const void *)&f->draft->ring), DA_P(f->draft->valid), DA_P(s->sink), DA_P(f->attended), DA_U32(stage),
		DA_F32(state->softmax_scale));
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_rope_256, rope_grid, 1u, DSPARK_THREADS, 0u, stream, DA_P(f->attended), DA_P(0),
		DA_P(state->rope_inverse), DA_P(positions), DA_P(0), DA_P(0), DA_U32(DS41_BLOCK), DA_U32(DS41_HEADS), DA_F32(-1.0f), DA_F32(0.0f));
	Ds41Qdq(state, f->attended, f->grouped, DS41_BLOCK, DS41_GROUPS, DS41_GROUP_WIDTH, 1u);
	if ( DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_wo_a_256, DS41_O_RANK / DSPARK_WARPS, DS41_GROUPS, DSPARK_THREADS, 0u, stream,
			DA_P(s->wo_a.weight), DA_P(s->wo_a.rows_scale), DA_P(f->grouped), DA_P(f->projected)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	Ds41Qdq(state, f->projected, f->projected_quant, DS41_BLOCK, DS41_GROUPS, DS41_O_RANK, 0u);
	return Ds41Linear(state, &s->wo_b, 0u, DS41_HIDDEN, f->projected_quant, f->attn_out, DS41_BLOCK);
}

static SparkStatus Ds41Moe(Ds41State *state, uint32_t stage)
{
	Ds41Forward *f = &state->forward;
	const Ds41Stage *s = &state->stages[stage];
	const SparkGpuStream stream = state->stream;
	const uint32_t swiglu_blocks = (DS41_PAIRS * DS41_MOE / DS41_QDQ + DSPARK_WARPS - 1u) / DSPARK_WARPS;
	SparkStatus status;
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_gate_score_256, DS41_EXPERTS / DSPARK_WARPS, 1u, DSPARK_THREADS, 0u, stream,
		DA_P(f->x), DA_P(s->gate), DA_P(f->gate_scores));
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_gate_top_160, 1u, 1u, DS41_BLOCK * DSPARK_WARP, 0u, stream, DA_P(f->gate_scores),
		DA_P(s->gate_bias), DA_F32(state->route_scale), DA_P(f->route_expert), DA_P(f->route_weight), DA_P(f->route_plan->expert),
		DA_P(f->route_plan->count), DA_P(&f->route_plan->pairs[0][0]));
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_expert_up_256, DS41_PAIRS, DS41_MOE / DS41_EXPERT_NEURONS, DSPARK_THREADS, 0u, stream,
		DA_P(f->xq), DA_P(s->experts), DA_P(f->route_plan->expert), DA_P(f->route_plan->count), DA_P(&f->route_plan->pairs[0][0]),
		DA_P(f->pair_gate), DA_P(f->pair_up));
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_swiglu_qdq_256, swiglu_blocks, 1u, DSPARK_THREADS, 0u, stream, DA_P(f->pair_gate),
		DA_P(f->pair_up), DA_P(f->route_weight), DA_P(f->pair_hidden), DA_U32(DS41_MOE), DA_U32(DS41_PAIRS), DA_F32(state->swiglu_limit));
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_expert_down_256, DS41_PAIRS, DS41_HIDDEN / DS41_EXPERT_NEURONS, DSPARK_THREADS, 0u, stream,
		DA_P(f->pair_hidden), DA_P(s->experts), DA_P(f->route_plan->expert), DA_P(f->route_plan->count), DA_P(&f->route_plan->pairs[0][0]),
		DA_P(f->pair_down), DA_P(f->pair_down));
	status = Ds41Linear(state, &s->shared_w1, 0u, DS41_MOE, f->xq, f->shared_gate, DS41_BLOCK);
	if ( status == SPARK_STATUS_OK )
		status = Ds41Linear(state, &s->shared_w3, 0u, DS41_MOE, f->xq, f->shared_up, DS41_BLOCK);
	if ( status != SPARK_STATUS_OK )
		return status;
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_swiglu_qdq_256, (DS41_BLOCK * DS41_MOE / DS41_QDQ + DSPARK_WARPS - 1u) / DSPARK_WARPS,
		1u, DSPARK_THREADS, 0u, stream, DA_P(f->shared_gate), DA_P(f->shared_up), DA_P(0), DA_P(f->shared_hidden), DA_U32(DS41_MOE),
		DA_U32(DS41_BLOCK), DA_F32(state->swiglu_limit));
	status = Ds41Linear(state, &s->shared_w2, 0u, DS41_HIDDEN, f->shared_hidden, f->shared_out, DS41_BLOCK);
	if ( status != SPARK_STATUS_OK )
		return status;
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_moe_sum_256, DS41_HIDDEN / DSPARK_THREADS, DS41_BLOCK, DSPARK_THREADS, 0u, stream,
		DA_P(f->pair_down), DA_P(f->shared_out), DA_P(f->moe_out), DA_U32(DS41_HIDDEN), DA_U32(0u), DA_U32(0u), DA_U32(0u));
	return SPARK_STATUS_OK;
}

static SparkStatus Ds41Mixes(Ds41State *state, const uint16_t *streams, const float *fn, const float *scale, const float *base, float *pre,
	float *post, float *comb)
{
	if ( DS41_NORM(NORMSKL2_hc_sinkhorn_partial_4_256, DS41_HC_TASKS, DS41_BLOCK, DSPARK_THREADS, state->stream, DA_P(streams), DA_P(fn),
			DA_P(state->forward.mix_partials), DA_U32(DS41_HIDDEN)) != SPARK_GPU_SUCCESS ||
		DS41_NORM(NORMSKL2_hc_sinkhorn_row_4_32, DS41_BLOCK, 1u, DSPARK_WARP, state->stream, DA_P(state->forward.mix_partials), DA_P(scale),
			DA_P(base), DA_P(pre), DA_P(post), DA_P(comb), DA_U32(DS41_HIDDEN), DA_F32(state->epsilon), DA_U32(DS41_SINKHORN),
			DA_F32(state->hc_epsilon)) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	return SPARK_STATUS_OK;
}

static SparkStatus Ds41RunForward(Ds41State *state, uint32_t stages, const uint16_t **streams_out, const float **pre_out)
{
	Ds41Forward *f = &state->forward;
	const SparkGpuStream stream = state->stream;
	const float *pre = f->pre_initial;
	uint32_t current = 0u;
	SparkStatus status = SPARK_STATUS_OK;
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_embed_hc4_256, DS41_BLOCK, 1u, DSPARK_THREADS, 0u, stream, DA_P(state->embed),
		DA_P(&f->draft->anchor), DA_P(&f->draft->noise), DA_P(f->streams[0]), DA_U32(DS41_HIDDEN));
	for ( uint32_t stage = 0u; stage < stages && status == SPARK_STATUS_OK; stage++ )
	{
		const Ds41Stage *s = &state->stages[stage];
		uint16_t *cur = f->streams[current], *nxt = f->streams[1u - current];
		status = Ds41Mixes(state, cur, s->hc_attn_fn, s->hc_attn_scale, s->hc_attn_base, f->attn_pre, f->attn_post, f->attn_comb);
		if ( status != SPARK_STATUS_OK )
			break;
		(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_collapse_rms_qdq_256, DS41_BLOCK, 1u, DSPARK_THREADS, 0u, stream, DA_P(cur), DA_P(pre),
			DA_P(s->attn_norm), DA_P(0), DA_P(f->xq), DA_U32(DS41_HIDDEN), DA_F32(state->epsilon));
		status = Ds41Attention(state, stage);
		if ( status != SPARK_STATUS_OK )
			break;
		(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_hc_post_256, DS41_HIDDEN / DSPARK_THREADS, DS41_BLOCK, DSPARK_THREADS, 0u, stream,
			DA_P(f->attn_out), DA_P(cur), DA_P(f->attn_post), DA_P(f->attn_comb), DA_P(nxt), DA_U32(DS41_HIDDEN));
		current = 1u - current;
		cur = f->streams[current];
		nxt = f->streams[1u - current];
		status = Ds41Mixes(state, cur, s->hc_ffn_fn, s->hc_ffn_scale, s->hc_ffn_base, f->ffn_pre[stage % 2u], f->ffn_post, f->ffn_comb);
		if ( status != SPARK_STATUS_OK )
			break;
		(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_collapse_rms_qdq_256, DS41_BLOCK, 1u, DSPARK_THREADS, 0u, stream, DA_P(cur),
			DA_P(f->attn_pre), DA_P(s->ffn_norm), DA_P(f->x), DA_P(f->xq), DA_U32(DS41_HIDDEN), DA_F32(state->epsilon));
		status = Ds41Moe(state, stage);
		if ( status != SPARK_STATUS_OK )
			break;
		(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_hc_post_256, DS41_HIDDEN / DSPARK_THREADS, DS41_BLOCK, DSPARK_THREADS, 0u, stream,
			DA_P(f->moe_out), DA_P(cur), DA_P(f->ffn_post), DA_P(f->ffn_comb), DA_P(nxt), DA_U32(DS41_HIDDEN));
		current = 1u - current;
		pre = f->ffn_pre[stage % 2u];
	}
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( streams_out != 0 )
		*streams_out = f->streams[current];
	if ( pre_out != 0 )
		*pre_out = pre;
	if ( stages < DS41_STAGES )
		return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_collapse_rms_256, DS41_BLOCK, 1u, DSPARK_THREADS, 0u, stream, DA_P(f->streams[current]),
		DA_P(pre), DA_P(state->final_norm), DA_P(f->hidden), DA_P(f->normed), DA_U32(DS41_HIDDEN), DA_F32(state->epsilon));
	status = DsparkGemmF32(state->head, f->normed, f->logits, DS41_BLOCK, DS41_HIDDEN, DS41_VOCAB, state->multiprocessors, stream);
	if ( status != SPARK_STATUS_OK )
		return status;
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus Ds41Heads(Ds41State *state, uint32_t greedy, uint32_t drafts, uint32_t tree)
{
	Ds41Forward *f = &state->forward;
	const SparkGpuStream stream = state->stream;
	const uint32_t blocks = 4u * state->multiprocessors;
	const uint64_t entries = 2u * LmTopkExactCandidateEntries(DS41_VOCAB, DS41_SAMPLED, DS41_TOPK_CHUNK);
	if ( SparkGpuMemsetAsync(f->picks, 0, sizeof(Ds41Picks), stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	for ( uint32_t step = 0u; step < DS41_BLOCK; step++ )
	{
		(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_markov_row_256, blocks, 1u, DSPARK_THREADS, 0u, stream, DA_P(&f->draft->anchor),
			DA_P(&f->draft->greedy), DA_P(&f->draft->tree), DA_P(&f->draft->inverse_temperature), DA_P(f->picks->keys),
			DA_P(f->picks->alt_keys), DA_P(f->picks->tokens), DA_P(f->logits), DA_P(state->markov_embed), DA_P(state->markov_head),
			DA_P(f->row), DA_P(f->softmax_partials), DA_U32(step));
		if ( greedy != 0u )
			continue;
		if ( Ds41TopkExactLaunch(f->row, 1u, DS41_VOCAB, DS41_SAMPLED, DS41_TOPK_CHUNK, LM_TOPK_EXACT_CHUNKED_ROWS, f->topk_values,
				f->topk_positions, entries, f->candidates, stream) != SPARK_GPU_SUCCESS )
			return SPARK_STATUS_INTERNAL_ERROR;
		(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_sample_1024, 1u, 1u, DSPARK_PICK_THREADS, 0u, stream, DA_P(&f->draft->seed),
			DA_P(f->draft->positions), DA_P(&f->draft->top_k), DA_P(&f->draft->inverse_temperature), DA_P(&f->draft->nucleus), DA_P(f->row),
			DA_P(f->candidates), DA_P(f->softmax_partials + (uint64_t)step * 2u * blocks), DA_P(f->picks->tokens), DA_P(f->picks->alt_tokens),
			DA_P(f->picks->alt_scores), DA_U32(step), DA_U32(blocks));
	}
	(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_confidence_256, DS41_BLOCK, 1u, DSPARK_THREADS, 0u, stream, DA_P(&f->draft->anchor),
		DA_P(&f->draft->greedy), DA_P(&f->draft->tree), DA_P(f->picks->keys), DA_P(f->picks->alt_keys), DA_P(f->picks->tokens),
		DA_P(f->picks->scores), DA_P(f->picks->alt_tokens), DA_P(f->picks->alt_scores), DA_P(f->hidden), DA_P(state->markov_embed),
		DA_P(state->confidence), DA_P(f->softmax_partials), DA_U32(blocks));
	if ( tree != 0u && drafts >= 2u )
	{
		(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_branch_select_32, 1u, 1u, DSPARK_WARP, 0u, stream, DA_P(&f->draft->drafts),
			DA_P(f->picks->tokens), DA_P(f->picks->alt_tokens), DA_P(f->picks->alt_scores), DA_P(f->picks->branch_fork),
			DA_P(f->picks->branch_len), DA_P(&f->picks->branch_tokens[0][0]), DA_P(&f->picks->branch_scores[0][0]), DA_U32(DS41_BLOCK),
			DA_U32(DS41_BRANCHES), DA_U32(DS41_BRANCH_LEN), DA_F32(SPARK_DRAFT_TREE_DEFAULT_MIN_SCORE));
		for ( uint32_t offset = 1u; offset < DS41_BRANCH_LEN && offset < drafts; offset++ )
		{
			(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_branch_row_256, blocks, 1u, DSPARK_THREADS, 0u, stream, DA_P(&f->draft->greedy),
				DA_P(&f->draft->inverse_temperature), DA_P(f->picks->branch_fork), DA_P(&f->picks->branch_tokens[0][0]),
				DA_P(f->picks->branch_keys), DA_P(f->logits), DA_P(state->markov_embed), DA_P(state->markov_head),
				DA_P(f->softmax_partials), DA_U32(offset), DA_U32(drafts));
			(void)DSPARK_DRAFTERS(DRAFTERSSKL2_draft_ds41_branch_reduce_256, DS41_BRANCHES, 1u, DSPARK_THREADS, 0u, stream,
				DA_P(&f->draft->greedy), DA_P(&f->draft->inverse_temperature), DA_P(f->picks->branch_fork), DA_P(f->picks->branch_len),
				DA_P(&f->picks->branch_tokens[0][0]), DA_P(&f->picks->branch_scores[0][0]), DA_P(f->picks->branch_keys),
				DA_P(f->softmax_partials), DA_U32(offset), DA_U32(drafts), DA_U32(blocks));
		}
	}
	if ( SparkGpuMemcpyAsync(f->host_picks, f->picks, sizeof(Ds41Picks), SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	return SparkGpuGetLastError() == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus Ds41FillDraft(Ds41State *state, const DsparkRingSequence *sequence, uint32_t anchor, uint64_t position, uint32_t tree,
	uint32_t drafts, const SparkRowSampling *sampling)
{
	Ds41Draft *draft = state->forward.host_draft;
	if ( anchor >= DS41_VOCAB || position + DS41_BLOCK > UINT32_MAX )
		return SPARK_STATUS_INVALID_ARGUMENT;
	memset(draft, 0, sizeof(*draft));
	draft->ring = sequence->cache;
	for ( uint32_t row = 0u; row < DS41_BLOCK; row++ )
		draft->positions[row] = (uint32_t)(position + row);
	for ( uint32_t slot = 0u; slot < DS41_WINDOW; slot++ )
	{
		const int64_t held = sequence->positions[slot];
		draft->valid[slot] = held >= 0 && held < (int64_t)position && held >= (int64_t)position - (int64_t)DS41_WINDOW ? 1u : 0u;
	}
	draft->anchor = anchor;
	draft->noise = state->noise_token;
	draft->greedy = sampling->inverse_temperature > 0.0f ? 0u : 1u;
	draft->tree = tree;
	draft->drafts = drafts;
	draft->seed = sampling->seed;
	draft->inverse_temperature = sampling->inverse_temperature;
	draft->nucleus = sampling->nucleus < 1.0f ? sampling->nucleus : 0.0f;
	draft->top_k = sampling->top_k;
	return SPARK_STATUS_OK;
}

static SparkStatus Ds41Prepare(Ds41State *state, const DsparkRingSequence *sequence, uint32_t anchor, uint64_t position, const SparkRowSampling *sampling)
{
	const SparkStatus status = Ds41FillDraft(state, sequence, anchor, position, 1u, DS41_BLOCK, sampling);
	if ( status != SPARK_STATUS_OK )
		return status;
	return SparkGpuMemcpyAsync(state->forward.draft, state->forward.host_draft, sizeof(Ds41Draft), SPARK_GPU_COPY_HOST_TO_DEVICE, state->stream) ==
		SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static SparkStatus Ds41Close(void *opaque)
{
	Ds41State *state = (Ds41State *)opaque;
	SparkStatus status = SPARK_STATUS_OK;
	if ( state == 0 )
		return SPARK_STATUS_OK;
	if ( state->stream != 0 )
		(void)SparkGpuStreamSynchronize(state->stream);
	SparkDrafterGraphCacheDestroy(&state->graphs);
	{
		Ds41Forward *f = &state->forward;
		void *buffers[] = {
			f->draft, f->picks, f->streams[0], f->streams[1], f->mix_partials, f->pre_initial, f->attn_pre, f->attn_post, f->attn_comb,
			f->ffn_pre[0], f->ffn_pre[1], f->ffn_post, f->ffn_comb, f->collapsed, f->x, f->xq, f->q_raw, f->q_normed, f->q_quant, f->q, f->kv_raw,
			f->kv, f->attended, f->grouped, f->projected, f->projected_quant, f->attn_out, f->route_weight, f->route_expert, f->route_plan,
			f->gate_scores, f->pair_gate, f->pair_up, f->pair_hidden, f->pair_down, f->shared_gate, f->shared_up, f->shared_hidden, f->shared_out,
			f->moe_out, f->hidden, f->normed, f->logits, f->row, f->candidates, f->softmax_partials, f->topk_values, f->topk_positions,
			state->rings, state->taps, state->taps_quant, state->positions, state->main_raw, state->main, state->main_quant, state->key_raw,
			state->rows_scales, (void *)state->expert_table, state->rope_inverse,
		};
		void *host_buffers[] = { f->host_draft, f->host_picks, state->host_taps, state->host_positions };
		DsparkFreeDeviceBuffers(buffers, (uint32_t)(sizeof(buffers) / sizeof(buffers[0])));
		DsparkFreeHostBuffers(host_buffers, (uint32_t)(sizeof(host_buffers) / sizeof(host_buffers[0])));
	}
	if ( state->stream != 0 )
		(void)SparkGpuStreamDestroy(state->stream);
	if ( state->pack != 0 )
		status = SparkWeightdLazyPackDestroy(state->pack);
	DsparkRingPoolDestroy(&state->ring);
	free(state);
	return status;
}

static SparkStatus Ds41InitCb(void *opaque, const SparkDrafterModuleLane *lane)
{
	Ds41State *state = (Ds41State *)opaque;
	const uint8_t **table = (const uint8_t **)calloc((size_t)DS41_STAGES * DS41_EXPERTS * DS41_EXPERT_PARTS, sizeof(*table));
	SparkStatus status;
	if ( table == 0 )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	status = Ds41Weights(state, lane->pack_path, table);
	if ( status == SPARK_STATUS_OK )
		status = Ds41Scratch(state, lane->context_bytes);
	if ( status == SPARK_STATUS_OK )
		status = Ds41Tables(state, table);
	free(table);
	return status;
}

static uint32_t Ds41CapCb(const void *opaque)
{
	return ((const Ds41State *)opaque)->ring.capacity;
}

static SparkStatus Ds41Open(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	Ds41State *state = (Ds41State *)calloc(1u, sizeof(*state));
	return DsparkDrafterOpen(lane, DS41_RING_BYTES, "lane %s has a context cap below one sequence's window",
		"lane %s: the pack %s is not a DeepSeek V4.1 Flash DSpark pack this module reads", true, state_out, bind, state,
		state != 0 ? &state->pack : 0, state != 0 ? &state->stream : 0, Ds41Close, Ds41InitCb, Ds41CapCb);
}

static SparkStatus Ds41CopyCb(DsparkRingSequence *dst, const DsparkRingSequence *src, uint32_t slot, uint32_t n, void *ctx)
{
	Ds41State *state = (Ds41State *)ctx;
	const size_t bytes = (size_t)n * DS41_HEAD_DIM * sizeof(uint16_t);
	for ( uint32_t stage = 0u; stage < DS41_STAGES; stage++ )
		if ( SparkGpuMemcpyAsync(dst->cache + (uint64_t)stage * DS41_STAGE_RING + (uint64_t)slot * DS41_HEAD_DIM,
				src->cache + (uint64_t)stage * DS41_STAGE_RING + (uint64_t)slot * DS41_HEAD_DIM, bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE,
				state->stream) != SPARK_GPU_SUCCESS )
			return SPARK_STATUS_IO_ERROR;
	return SPARK_STATUS_OK;
}

typedef struct Ds41ReplayCtx
{
	Ds41State *state;
	uint32_t greedy;
	uint32_t drafts;
	uint32_t tree;
} Ds41ReplayCtx;

static SparkStatus Ds41ReplayCb(void *opaque)
{
	Ds41ReplayCtx *rc = (Ds41ReplayCtx *)opaque;
	Ds41State *state = rc->state;
	SparkStatus inner;
	if ( SparkGpuMemcpyAsync(state->forward.draft, state->forward.host_draft, sizeof(Ds41Draft), SPARK_GPU_COPY_HOST_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	inner = Ds41RunForward(state, DS41_STAGES, (const uint16_t **)0, (const float **)0);
	if ( inner == SPARK_STATUS_OK )
		inner = Ds41Heads(state, rc->greedy, rc->drafts, rc->tree);
	return inner;
}

static SparkStatus Ds41Propose(void *opaque, const SparkDraftServerRequest *request, SparkDraftBridgeNode *nodes, uint32_t capacity, uint32_t *count)
{
	Ds41State *state = (Ds41State *)opaque;
	const uint32_t source = request->speculator_mask & (~request->speculator_mask + 1u);
	const uint64_t first = request->position > DS41_WINDOW ? request->position - DS41_WINDOW : 0u;
	const uint32_t requested = request->depth < request->max_depth ? request->depth : request->max_depth;
	const uint32_t limit = request->node_capacity != 0u && request->node_capacity < capacity ? request->node_capacity : capacity;
	uint32_t drafts = requested;
	DsparkRingSequence *sequence = 0;
	uint64_t checked = first;
	SparkStatus status;
	*count = 0u;
	if ( limit == 0u )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	status = DsparkRingPrepareProposeContext(&state->ring, request, first, state->stream, &sequence, &checked, Ds41CopyCb, state);
	if ( status != SPARK_STATUS_OK )
		return status;
	drafts = drafts < DS41_BLOCK ? drafts : DS41_BLOCK;
	drafts = drafts < limit - 1u ? drafts : limit - 1u;
	{
		const uint32_t tree = limit > (requested > drafts ? requested : drafts) + 1u ? 1u : 0u;
		const uint32_t greedy = request->sampling.inverse_temperature > 0.0f ? 0u : 1u;
		const uint64_t graph_key = ((uint64_t)greedy << 32u) | ((uint64_t)tree << 16u) | (uint64_t)drafts;
		status = Ds41FillDraft(state, sequence, request->anchor_token_id, request->position, tree, drafts, &request->sampling);
		if ( status == SPARK_STATUS_OK )
		{
			Ds41ReplayCtx rc = { state, greedy, drafts, tree };
			status = SparkDrafterGraphRun(&state->graphs, state->stream, graph_key, Ds41ReplayCb, &rc);
		}
		status = DsparkSettle(state->stream, status);
		if ( status != SPARK_STATUS_OK )
			return status;
		{
			const Ds41Picks *p = state->forward.host_picks;
			*count = DsparkPackMarkovTree(request->anchor_token_id, source, p->tokens, p->scores, p->alt_tokens, p->alt_scores,
				p->branch_fork, p->branch_len, &p->branch_tokens[0][0], &p->branch_scores[0][0], DS41_BRANCHES, DS41_BRANCH_LEN,
				tree, drafts, requested, limit, nodes);
		}
	}
	return SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS;
}

static const SparkDrafterModuleInterface ds41_interface = {
	SPARK_DRAFTER_MODULE_ABI_VERSION, (uint32_t)sizeof(SparkDrafterModuleInterface), "dsv41-dspark",
	Ds41Open, Ds41Ingest, Ds41Propose, Ds41Close,
};

__attribute__((visibility("default"))) const SparkDrafterModuleInterface *spark_drafter_module_interface(void)
{
	return &ds41_interface;
}

__attribute__((visibility("default"))) SparkStatus spark_dsv41_dspark_ring(void *opaque, uint64_t sequence_id, uint16_t *keys, int64_t *positions)
{
	Ds41State *state = (Ds41State *)opaque;
	const DsparkRingSequence *sequence = state != 0 ? DsparkRingLive(&state->ring, sequence_id) : 0;
	if ( sequence == 0 || keys == 0 || positions == 0 )
		return SPARK_STATUS_NOT_FOUND;
	memcpy(positions, sequence->positions, (size_t)DS41_WINDOW * sizeof(int64_t));
	return DsparkReadback(keys, sequence->cache, DS41_RING_BYTES);
}

__attribute__((visibility("default"))) SparkStatus spark_dsv41_dspark_forward(void *opaque, uint64_t sequence_id, uint32_t anchor,
	uint64_t position, uint16_t *hidden, float *logits, uint64_t *elapsed_ns)
{
	Ds41State *state = (Ds41State *)opaque;
	const DsparkRingSequence *sequence = state != 0 ? DsparkRingLive(&state->ring, sequence_id) : 0;
	const uint64_t started = SparkMonotonicNs();
	SparkRowSampling greedy;
	SparkStatus status;
	if ( sequence == 0 )
		return SPARK_STATUS_NOT_FOUND;
	memset(&greedy, 0, sizeof(greedy));
	status = Ds41Prepare(state, sequence, anchor, position, &greedy);
	if ( status == SPARK_STATUS_OK )
		status = Ds41RunForward(state, DS41_STAGES, (const uint16_t **)0, (const float **)0);
	status = DsparkSettle(state->stream, status);
	if ( elapsed_ns != 0 )
		*elapsed_ns = SparkMonotonicNs() - started;
	if ( status == SPARK_STATUS_OK && hidden != 0 )
		status = DsparkReadback(hidden, state->forward.hidden, (size_t)DS41_BLOCK * DS41_HIDDEN * sizeof(uint16_t));
	if ( status == SPARK_STATUS_OK && logits != 0 )
		status = DsparkReadback(logits, state->forward.logits, (size_t)DS41_BLOCK * DS41_VOCAB * sizeof(float));
	return status;
}

__attribute__((visibility("default"))) SparkStatus spark_dsv41_dspark_trace(void *opaque, uint64_t sequence_id, uint32_t anchor,
	uint64_t position, uint32_t stages, uint16_t *streams, float *pre)
{
	Ds41State *state = (Ds41State *)opaque;
	const DsparkRingSequence *sequence = state != 0 ? DsparkRingLive(&state->ring, sequence_id) : 0;
	const uint16_t *streams_at = 0;
	const float *pre_at = 0;
	SparkRowSampling greedy;
	SparkStatus status;
	if ( sequence == 0 || streams == 0 || pre == 0 || stages > DS41_STAGES )
		return SPARK_STATUS_INVALID_ARGUMENT;
	memset(&greedy, 0, sizeof(greedy));
	status = Ds41Prepare(state, sequence, anchor, position, &greedy);
	if ( status == SPARK_STATUS_OK )
		status = Ds41RunForward(state, stages, &streams_at, &pre_at);
	status = DsparkSettle(state->stream, status);
	if ( status == SPARK_STATUS_OK )
		status = DsparkReadback(streams, streams_at, (size_t)DS41_BLOCK * DS41_HC_FLAT * sizeof(uint16_t));
	if ( status == SPARK_STATUS_OK )
		status = DsparkReadback(pre, pre_at, (size_t)DS41_BLOCK * DS41_HC * sizeof(float));
	return status;
}

#include "inference/kernels/dspark_standard_transformer.h"

#define Q38M_HIDDEN 8192u
#define Q38M_TAPS 6u
#define Q38M_LAYERS 5u
#define Q38M_HEADS 64u
#define Q38M_KV_HEADS 8u
#define Q38M_HEAD_DIM 128u
#define Q38M_MLP 16384u
#define Q38M_BLOCK 7u
#define Q38M_SLIDING 8192u
#define Q38M_VOCAB 248320u
#define Q38M_MARKOV 256u

static SparkStatus Q38MCheckShape(DsparkStandardState *state, const SparkJsonDocument *document)
{
	const int32_t config = DsparkMember(document, SparkJsonGetRootToken(document), "config");
	const int32_t checkpoint = DsparkMember(document, config, "checkpoint_config");
	const int32_t dflash = DsparkMember(document, checkpoint, "dflash_config");
	const int32_t rope = DsparkMember(document, checkpoint, "rope_parameters");
	const int32_t taps = DsparkMember(document, dflash, "target_layer_ids");
	const DsparkExpectedU64 expected[] = {
		{checkpoint, "block_size", Q38M_BLOCK}, {checkpoint, "hidden_size", Q38M_HIDDEN}, {checkpoint, "intermediate_size", Q38M_MLP},
		{checkpoint, "num_hidden_layers", Q38M_LAYERS}, {checkpoint, "num_attention_heads", Q38M_HEADS}, {checkpoint, "num_key_value_heads", Q38M_KV_HEADS},
		{checkpoint, "head_dim", Q38M_HEAD_DIM}, {checkpoint, "vocab_size", Q38M_VOCAB}, {checkpoint, "markov_rank", Q38M_MARKOV},
	};
	const DsparkExpectedBool flags[] = {
		{checkpoint, "enable_confidence_head", true},
		{checkpoint, "confidence_head_with_markov", true},
		{checkpoint, "use_sliding_window", false},
	};
	uint64_t value = 0u;
	float theta = 0.0f, factor = 0.0f, original = 0.0f, fast = 0.0f, slow = 0.0f, attention_factor = 0.0f;
	int32_t token;
	SparkStatus status = DsparkCheckU64Table(document, "qwen38-max dspark", expected, (uint32_t)(sizeof(expected) / sizeof(expected[0])));
	if ( status == SPARK_STATUS_OK )
		status = DsparkCheckBoolTable(document, "qwen38-max dspark", flags, (uint32_t)(sizeof(flags) / sizeof(flags[0])));
	if ( status != SPARK_STATUS_OK )
		return status;
	token = DsparkMember(document, checkpoint, "markov_head_type");
	if ( token < 0 || !SparkJsonStringEquals(document, token, "vanilla") )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, dflash, "projector_type");
	if ( token < 0 || !SparkJsonStringEquals(document, token, "dspark") )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, dflash, "attention_mode");
	if ( token < 0 || !SparkJsonStringEquals(document, token, "gqa") )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( taps < 0 || SparkJsonGetArrayElementCount(document, taps) != Q38M_TAPS )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, dflash, "mask_token_id");
	if ( token < 0 || SparkJsonGetUInt64(document, token, &value) != SPARK_STATUS_OK || value >= Q38M_VOCAB )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	state->mask_token = (uint32_t)value;
	token = DsparkMember(document, checkpoint, "rms_norm_eps");
	if ( token < 0 || SparkJsonGetFloat(document, token, &state->epsilon) != SPARK_STATUS_OK || state->epsilon <= 0.0f )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, rope, "rope_type");
	if ( token < 0 || !SparkJsonStringEquals(document, token, "yarn") )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( DsparkMember(document, rope, "rope_theta") < 0 || SparkJsonGetFloat(document, DsparkMember(document, rope, "rope_theta"), &theta) != SPARK_STATUS_OK ||
		theta <= 0.0f || DsparkMember(document, rope, "factor") < 0 || SparkJsonGetFloat(document, DsparkMember(document, rope, "factor"), &factor) != SPARK_STATUS_OK ||
		factor <= 0.0f || DsparkMember(document, rope, "original_max_position_embeddings") < 0 ||
		SparkJsonGetFloat(document, DsparkMember(document, rope, "original_max_position_embeddings"), &original) != SPARK_STATUS_OK || original <= 0.0f ||
		DsparkMember(document, rope, "beta_fast") < 0 || SparkJsonGetFloat(document, DsparkMember(document, rope, "beta_fast"), &fast) != SPARK_STATUS_OK ||
		fast <= 0.0f || DsparkMember(document, rope, "beta_slow") < 0 ||
		SparkJsonGetFloat(document, DsparkMember(document, rope, "beta_slow"), &slow) != SPARK_STATUS_OK || slow <= 0.0f )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, rope, "attention_factor");
	if ( token >= 0 && SparkJsonGetFloat(document, token, &attention_factor) == SPARK_STATUS_OK && attention_factor > 0.0f )
		state->rope_gain = attention_factor;
	else
		state->rope_gain = (float)(factor > 1.0f ? 0.1 * log((double)factor) + 1.0 : 1.0);
	state->softmax_scale = (float)(1.0 / sqrt((double)Q38M_HEAD_DIM));
	if ( SparkGpuMalloc((void **)&state->rope_inverse, (Q38M_HEAD_DIM / 2u) * sizeof(float)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DsparkUploadYarnTable(state->rope_inverse, Q38M_HEAD_DIM / 2u, Q38M_HEAD_DIM, (double)theta, (double)factor, (double)original,
		(double)fast, (double)slow, state->stream);
}

static const DsparkStandardConfig q38m_config = {
	Q38M_HIDDEN, Q38M_TAPS, Q38M_LAYERS, Q38M_HEADS, Q38M_KV_HEADS, Q38M_HEAD_DIM, 128u, Q38M_MLP,
	Q38M_BLOCK, Q38M_SLIDING, Q38M_SLIDING - Q38M_BLOCK, Q38M_VOCAB, Q38M_VOCAB, Q38M_MARKOV,
	2048u, 2u, 4u, 256u, 256u, 32u, 4u, 256u, 1u, 1u, 1u, 1u, 1u,
	false, true, true, false, DSPARK_NORM_BF16_BOTH, DSPARK_ATTN_RING_SPLIT_GQA128,
	"qwen38-max dspark", "lane %s: the pack %s is not a Qwen3.8-Max DSpark pack this module reads",
	"fc.weight", "hidden_norm.weight", "norm.weight", "markov_head.markov_w1.weight", "markov_head.markov_w2.weight",
	"confidence_head.proj.weight", "confidence_head.proj.bias", "layers.%u.%s", Q38MCheckShape,
};

static SparkStatus Q38MOpen(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	return DsparkStandardOpen(&q38m_config, lane, state_out, bind);
}

static const SparkDrafterModuleInterface q38m_interface = {
	SPARK_DRAFTER_MODULE_ABI_VERSION, (uint32_t)sizeof(SparkDrafterModuleInterface), "qwen38-max-dspark",
	Q38MOpen, DsparkStandardIngest, DsparkStandardPropose, DsparkStandardClose,
};

__attribute__((visibility("default"))) const SparkDrafterModuleInterface *spark_drafter_module_interface(void)
{
	return &q38m_interface;
}

__attribute__((visibility("default"))) SparkStatus spark_qwen38_max_dspark_cache(void *opaque, uint64_t sequence_id, uint32_t layer,
	uint16_t *keys, uint16_t *values, int64_t *positions)
{
	return DsparkStandardCacheRing(opaque, sequence_id, layer, keys, values, positions);
}

__attribute__((visibility("default"))) SparkStatus spark_qwen38_max_dspark_forward(void *opaque, uint64_t sequence_id, uint32_t anchor,
	uint64_t position, uint16_t *y, uint64_t *elapsed_ns)
{
	return DsparkStandardForwardDiag(opaque, sequence_id, anchor, position, y, elapsed_ns);
}

__attribute__((visibility("default"))) SparkStatus spark_qwen38_max_dspark_trace(void *opaque, uint64_t sequence_id, uint32_t anchor,
	uint64_t position, uint32_t layers, uint16_t *hidden)
{
	return DsparkStandardTraceDiag(opaque, sequence_id, anchor, position, layers, hidden);
}

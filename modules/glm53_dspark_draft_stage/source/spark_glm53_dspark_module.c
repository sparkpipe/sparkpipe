#include "sparkpipe/spark_glm52_model.h"
#include "inference/kernels/dspark_standard_transformer.h"

#define G53_HIDDEN SPARK_GLM52_MODEL_HIDDEN_DIMENSION
#define G53_TAPS 5u
#define G53_LAYERS 3u
#define G53_HEADS 64u
#define G53_KV_HEADS 64u
#define G53_HEAD_DIM 64u
#define G53_MLP SPARK_GLM52_MODEL_DENSE_INTERMEDIATE_DIMENSION
#define G53_BLOCK 8u
#define G53_SLIDING 2048u
#define G53_VOCAB SPARK_GLM52_MODEL_OUTPUT_VOCAB_COUNT
#define G53_MARKOV 256u

static SparkStatus G53CheckShape(DsparkStandardState *state, const SparkJsonDocument *document)
{
	const int32_t config = DsparkMember(document, SparkJsonGetRootToken(document), "config");
	const int32_t checkpoint = DsparkMember(document, config, "checkpoint_config");
	const int32_t transformer = DsparkMember(document, checkpoint, "transformer_layer_config");
	const int32_t rope = DsparkMember(document, transformer, "rope_parameters");
	const int32_t aux = DsparkMember(document, checkpoint, "aux_hidden_state_layer_ids");
	const DsparkExpectedU64 expected[] = {
		{checkpoint, "block_size", G53_BLOCK}, {checkpoint, "draft_vocab_size", G53_VOCAB}, {checkpoint, "markov_rank", G53_MARKOV},
		{transformer, "hidden_size", G53_HIDDEN}, {transformer, "intermediate_size", G53_MLP}, {transformer, "num_hidden_layers", G53_LAYERS},
		{transformer, "num_attention_heads", G53_HEADS}, {transformer, "num_key_value_heads", G53_KV_HEADS}, {transformer, "head_dim", G53_HEAD_DIM},
		{transformer, "sliding_window", G53_SLIDING}, {transformer, "vocab_size", G53_VOCAB},
	};
	const DsparkExpectedBool flags[] = {
		{checkpoint, "sample_from_anchor", true}, {checkpoint, "enable_confidence_head", true},
		{checkpoint, "confidence_head_with_markov", true}, {checkpoint, "sliding_window_non_causal", false},
	};
	uint64_t value = 0u;
	float theta = 0.0f;
	int32_t token;
	SparkStatus status = DsparkCheckU64Table(document, "glm53 dspark", expected, (uint32_t)(sizeof(expected) / sizeof(expected[0])));
	if ( status == SPARK_STATUS_OK )
		status = DsparkCheckBoolTable(document, "glm53 dspark", flags, (uint32_t)(sizeof(flags) / sizeof(flags[0])));
	if ( status != SPARK_STATUS_OK )
		return status;
	token = DsparkMember(document, checkpoint, "markov_head_type");
	if ( token < 0 || !SparkJsonStringEquals(document, token, "vanilla") )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( aux < 0 || SparkJsonGetArrayElementCount(document, aux) != G53_TAPS )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, checkpoint, "mask_token_id");
	if ( token < 0 || SparkJsonGetUInt64(document, token, &value) != SPARK_STATUS_OK || value >= G53_VOCAB )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	state->mask_token = (uint32_t)value;
	token = DsparkMember(document, transformer, "rms_norm_eps");
	if ( token < 0 || SparkJsonGetFloat(document, token, &state->epsilon) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, rope, "rope_theta");
	if ( token < 0 || SparkJsonGetFloat(document, token, &theta) != SPARK_STATUS_OK || theta <= 0.0f )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	state->softmax_scale = (float)(1.0 / sqrt((double)G53_HEAD_DIM));
	if ( SparkGpuMalloc((void **)&state->rope_inverse, (G53_HEAD_DIM / 2u) * sizeof(float)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DsparkUploadRopeTable(state->rope_inverse, G53_HEAD_DIM / 2u, G53_HEAD_DIM, theta, state->stream);
}

static const DsparkStandardConfig g53_config = {
	G53_HIDDEN, G53_TAPS, G53_LAYERS, G53_HEADS, G53_KV_HEADS, G53_HEAD_DIM, 64u, G53_MLP,
	G53_BLOCK, G53_SLIDING, G53_SLIDING - G53_BLOCK, G53_VOCAB, G53_VOCAB, G53_MARKOV,
	2048u, 2u, 4u, 256u, 256u, 32u, 1u, 256u, 1u, 1u, 1u, 1u, 1u,
	false, true, false, true, DSPARK_NORM_BF16_BOTH, DSPARK_ATTN_RING_SPLIT_MHA64,
	"glm53 dspark", "lane %s: the pack %s is not a GLM-5.3 DSpark pack this module reads",
	"fc.weight", "hidden_norm.weight", "norm.weight", "markov_head.markov_w1.weight", "markov_head.markov_w2.weight",
	"confidence_head.proj.weight", "confidence_head.proj.bias", "layers.%u.%s", G53CheckShape,
};

static SparkStatus G53Open(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	return DsparkStandardOpen(&g53_config, lane, state_out, bind);
}

static const SparkDrafterModuleInterface g53_interface = {
	SPARK_DRAFTER_MODULE_ABI_VERSION, (uint32_t)sizeof(SparkDrafterModuleInterface), "glm53-dspark",
	G53Open, DsparkStandardIngest, DsparkStandardPropose, DsparkStandardClose,
};

__attribute__((visibility("default"))) const SparkDrafterModuleInterface *spark_drafter_module_interface(void)
{
	return &g53_interface;
}

__attribute__((visibility("default"))) SparkStatus spark_glm53_dspark_cache(void *opaque, uint64_t sequence_id, uint32_t layer,
	uint16_t *keys, uint16_t *values, int64_t *positions)
{
	return DsparkStandardCacheRing(opaque, sequence_id, layer, keys, values, positions);
}

__attribute__((visibility("default"))) SparkStatus spark_glm53_dspark_forward(void *opaque, uint64_t sequence_id, uint32_t anchor,
	uint64_t position, uint16_t *y, uint64_t *elapsed_ns)
{
	return DsparkStandardForwardDiag(opaque, sequence_id, anchor, position, y, elapsed_ns);
}

__attribute__((visibility("default"))) SparkStatus spark_glm53_dspark_trace(void *opaque, uint64_t sequence_id, uint32_t anchor,
	uint64_t position, uint32_t layers, uint16_t *hidden)
{
	return DsparkStandardTraceDiag(opaque, sequence_id, anchor, position, layers, hidden);
}

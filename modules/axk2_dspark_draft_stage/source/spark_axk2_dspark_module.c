#include "inference/kernels/dspark_standard_transformer.h"

#define AXK2_HIDDEN 7168u
#define AXK2_TAPS 3u
#define AXK2_LAYERS 3u
#define AXK2_HEADS 64u
#define AXK2_KV_HEADS 64u
#define AXK2_HEAD_DIM 112u
#define AXK2_MLP 18432u
#define AXK2_BLOCK 5u
#define AXK2_SLIDING 128u
#define AXK2_VOCAB 163840u
#define AXK2_DRAFT_VOCAB 32768u
#define AXK2_MARKOV 256u

static SparkStatus Axk2CheckShape(DsparkStandardState *state, const SparkJsonDocument *document)
{
	const int32_t config = DsparkMember(document, SparkJsonGetRootToken(document), "config");
	const int32_t checkpoint = DsparkMember(document, config, "checkpoint_config");
	const int32_t transformer = DsparkMember(document, checkpoint, "transformer_layer_config");
	const int32_t rope = DsparkMember(document, transformer, "rope_parameters");
	const int32_t aux = DsparkMember(document, checkpoint, "aux_hidden_state_layer_ids");
	const int32_t layer_types = DsparkMember(document, transformer, "layer_types");
	const DsparkExpectedU64 expected[] = {
		{checkpoint, "block_size", AXK2_BLOCK}, {checkpoint, "draft_vocab_size", AXK2_DRAFT_VOCAB}, {checkpoint, "markov_rank", AXK2_MARKOV},
		{transformer, "hidden_size", AXK2_HIDDEN}, {transformer, "intermediate_size", AXK2_MLP}, {transformer, "num_hidden_layers", AXK2_LAYERS},
		{transformer, "num_attention_heads", AXK2_HEADS}, {transformer, "num_key_value_heads", AXK2_KV_HEADS}, {transformer, "head_dim", AXK2_HEAD_DIM},
		{transformer, "sliding_window", AXK2_SLIDING}, {transformer, "vocab_size", AXK2_VOCAB},
	};
	const DsparkExpectedBool flags[] = {
		{checkpoint, "sample_from_anchor", true}, {checkpoint, "enable_confidence_head", true}, {checkpoint, "confidence_head_with_markov", true},
		{checkpoint, "sliding_window_non_causal", false}, {transformer, "use_sliding_window", true},
	};
	uint64_t value = 0u, original = 0u;
	float theta = 0.0f, factor = 1.0f, beta_fast = 32.0f, beta_slow = 1.0f, mscale = 1.0f, mscale_all = 1.0f;
	int32_t token;
	SparkStatus status = DsparkCheckU64Table(document, "axk2 dspark", expected, (uint32_t)(sizeof(expected) / sizeof(expected[0])));
	if ( status == SPARK_STATUS_OK )
		status = DsparkCheckBoolTable(document, "axk2 dspark", flags, (uint32_t)(sizeof(flags) / sizeof(flags[0])));
	if ( status != SPARK_STATUS_OK )
		return status;
	token = DsparkMember(document, checkpoint, "markov_head_type");
	if ( token < 0 || !SparkJsonStringEquals(document, token, "vanilla") )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( aux < 0 || SparkJsonGetArrayElementCount(document, aux) != AXK2_TAPS )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( layer_types < 0 || SparkJsonGetArrayElementCount(document, layer_types) != AXK2_LAYERS )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	for ( uint32_t layer = 0u; layer < AXK2_LAYERS; layer++ )
	{
		const int32_t elem = SparkJsonGetArrayElement(document, layer_types, layer);
		if ( elem < 0 || !SparkJsonStringEquals(document, elem, "sliding_attention") )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	token = DsparkMember(document, checkpoint, "mask_token_id");
	if ( token < 0 || SparkJsonGetUInt64(document, token, &value) != SPARK_STATUS_OK || value >= AXK2_VOCAB )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	state->mask_token = (uint32_t)value;
	token = DsparkMember(document, transformer, "rms_norm_eps");
	if ( token < 0 || SparkJsonGetFloat(document, token, &state->epsilon) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, rope, "rope_type");
	if ( token < 0 || !SparkJsonStringEquals(document, token, "yarn") )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, rope, "rope_theta");
	if ( token < 0 || SparkJsonGetFloat(document, token, &theta) != SPARK_STATUS_OK || theta <= 0.0f )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, rope, "factor");
	if ( token < 0 || SparkJsonGetFloat(document, token, &factor) != SPARK_STATUS_OK || factor < 1.0f )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, rope, "original_max_position_embeddings");
	if ( token < 0 || SparkJsonGetUInt64(document, token, &original) != SPARK_STATUS_OK || original == 0u )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, rope, "beta_fast");
	if ( token < 0 || SparkJsonGetFloat(document, token, &beta_fast) != SPARK_STATUS_OK || beta_fast <= 0.0f )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, rope, "beta_slow");
	if ( token < 0 || SparkJsonGetFloat(document, token, &beta_slow) != SPARK_STATUS_OK || beta_slow <= 0.0f )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, rope, "mscale");
	if ( token >= 0 && SparkJsonGetFloat(document, token, &mscale) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, rope, "mscale_all_dim");
	if ( token >= 0 && SparkJsonGetFloat(document, token, &mscale_all) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	state->rope_gain = (float)(DsparkYarnScale((double)factor, (double)mscale) / DsparkYarnScale((double)factor, (double)mscale_all));
	state->softmax_scale = (float)(1.0 / sqrt((double)AXK2_HEAD_DIM));
	if ( SparkGpuMalloc((void **)&state->rope_inverse, (AXK2_HEAD_DIM / 2u) * sizeof(float)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DsparkUploadYarnTable(state->rope_inverse, AXK2_HEAD_DIM / 2u, AXK2_HEAD_DIM, (double)theta, (double)factor, (double)original,
		(double)beta_fast, (double)beta_slow, state->stream);
}

static const DsparkStandardConfig axk2_config = {
	AXK2_HIDDEN, AXK2_TAPS, AXK2_LAYERS, AXK2_HEADS, AXK2_KV_HEADS, AXK2_HEAD_DIM, 128u, AXK2_MLP,
	AXK2_BLOCK, AXK2_SLIDING, AXK2_SLIDING - AXK2_BLOCK, AXK2_VOCAB, AXK2_DRAFT_VOCAB, AXK2_MARKOV,
	2048u, 2u, 4u, 256u, 0u, 32u, 1u, 256u, 1u, 1u, 1u, 1u, 1u,
	false, true, true, true, DSPARK_NORM_BF16_BOTH, DSPARK_ATTN_RING_SINGLE_PASS,
	"axk2 dspark", "lane %s: the pack %s is not an A.X-K2 DSpark pack this module reads",
	"fc.weight", "hidden_norm.weight", "norm.weight", "markov_head.markov_w1.weight", "markov_head.markov_w2.weight",
	"confidence_head.proj.weight", "confidence_head.proj.bias", "layers.%u.%s", Axk2CheckShape,
};

static SparkStatus Axk2Open(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	return DsparkStandardOpen(&axk2_config, lane, state_out, bind);
}

static const SparkDrafterModuleInterface axk2_interface = {
	SPARK_DRAFTER_MODULE_ABI_VERSION, (uint32_t)sizeof(SparkDrafterModuleInterface), "axk2-dspark",
	Axk2Open, DsparkStandardIngest, DsparkStandardPropose, DsparkStandardClose,
};

__attribute__((visibility("default"))) const SparkDrafterModuleInterface *spark_drafter_module_interface(void)
{
	return &axk2_interface;
}

__attribute__((visibility("default"))) SparkStatus spark_axk2_dspark_cache(void *opaque, uint64_t sequence_id, uint32_t layer,
	uint16_t *keys, uint16_t *values, int64_t *positions)
{
	return DsparkStandardCacheRing(opaque, sequence_id, layer, keys, values, positions);
}

__attribute__((visibility("default"))) SparkStatus spark_axk2_dspark_forward(void *opaque, uint64_t sequence_id, uint32_t anchor,
	uint64_t position, uint16_t *y, uint64_t *elapsed_ns)
{
	return DsparkStandardForwardDiag(opaque, sequence_id, anchor, position, y, elapsed_ns);
}

__attribute__((visibility("default"))) SparkStatus spark_axk2_dspark_trace(void *opaque, uint64_t sequence_id, uint32_t anchor,
	uint64_t position, uint32_t layers, uint16_t *hidden)
{
	return DsparkStandardTraceDiag(opaque, sequence_id, anchor, position, layers, hidden);
}

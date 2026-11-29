#include "inference/kernels/dspark_standard_transformer.h"

#define KX2_HIDDEN 6144u
#define KX2_TAPS 5u
#define KX2_LAYERS 5u
#define KX2_TARGET_LAYERS 78u
#define KX2_HEADS 64u
#define KX2_KV_HEADS 8u
#define KX2_HEAD_DIM 128u
#define KX2_MLP 18432u
#define KX2_BLOCK 7u
#define KX2_VOCAB 153600u
#define KX2_MARKOV 256u

static SparkStatus KX2CheckShape(DsparkStandardState *state, const SparkJsonDocument *document)
{
	const int32_t config = DsparkMember(document, SparkJsonGetRootToken(document), "config");
	const int32_t checkpoint = DsparkMember(document, config, "checkpoint_config");
	const int32_t rope = DsparkMember(document, checkpoint, "rope_parameters");
	const int32_t taps = DsparkMember(document, checkpoint, "dspark_target_layer_ids");
	const int32_t layer_types = DsparkMember(document, checkpoint, "mtp_layer_types");
	const DsparkExpectedU64 expected[] = {
		{checkpoint, "dspark_block_size", KX2_BLOCK}, {checkpoint, "dspark_num_hidden_layers", KX2_LAYERS},
		{checkpoint, "dspark_num_target_layers", KX2_TARGET_LAYERS}, {checkpoint, "dspark_markov_rank", KX2_MARKOV},
		{checkpoint, "hidden_size", KX2_HIDDEN}, {checkpoint, "intermediate_size", KX2_MLP}, {checkpoint, "num_attention_heads", KX2_HEADS},
		{checkpoint, "num_key_value_heads", KX2_KV_HEADS}, {checkpoint, "head_dim", KX2_HEAD_DIM}, {checkpoint, "vocab_size", KX2_VOCAB},
	};
	const DsparkExpectedBool flags[] = {
		{checkpoint, "dspark_enable_confidence_head", true},
		{checkpoint, "dspark_confidence_head_with_markov", true},
	};
	uint64_t value = 0u;
	float theta = 0.0f;
	int32_t token;
	SparkStatus status = DsparkCheckU64Table(document, "kexaone2 dspark", expected, (uint32_t)(sizeof(expected) / sizeof(expected[0])));
	if ( status == SPARK_STATUS_OK )
		status = DsparkCheckBoolTable(document, "kexaone2 dspark", flags, (uint32_t)(sizeof(flags) / sizeof(flags[0])));
	if ( status != SPARK_STATUS_OK )
		return status;
	token = DsparkMember(document, checkpoint, "dspark_markov_head_type");
	if ( token < 0 || !SparkJsonStringEquals(document, token, "vanilla") )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( taps < 0 || SparkJsonGetArrayElementCount(document, taps) != KX2_TAPS )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( layer_types < 0 || SparkJsonGetArrayElementCount(document, layer_types) != KX2_LAYERS )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	for ( uint32_t layer = 0u; layer < KX2_LAYERS; layer++ )
	{
		const int32_t elem = SparkJsonGetArrayElement(document, layer_types, layer);
		if ( elem < 0 || !SparkJsonStringEquals(document, elem, "full_attention") )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	token = DsparkMember(document, checkpoint, "dspark_noise_token_id");
	if ( token < 0 || SparkJsonGetUInt64(document, token, &value) != SPARK_STATUS_OK || value >= KX2_VOCAB )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	state->mask_token = (uint32_t)value;
	token = DsparkMember(document, checkpoint, "rms_norm_eps");
	if ( token < 0 || SparkJsonGetFloat(document, token, &state->epsilon) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, rope, "rope_theta");
	if ( token < 0 || SparkJsonGetFloat(document, token, &theta) != SPARK_STATUS_OK || theta <= 0.0f )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	state->softmax_scale = (float)(1.0 / sqrt((double)KX2_HEAD_DIM));
	if ( SparkGpuMalloc((void **)&state->rope_inverse, (KX2_HEAD_DIM / 2u) * sizeof(float)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DsparkUploadRopeTable(state->rope_inverse, KX2_HEAD_DIM / 2u, KX2_HEAD_DIM, theta, state->stream);
}

static const DsparkStandardConfig kx2_config = {
	KX2_HIDDEN, KX2_TAPS, KX2_LAYERS, KX2_HEADS, KX2_KV_HEADS, KX2_HEAD_DIM, 128u, KX2_MLP,
	KX2_BLOCK, 1u, 1u, KX2_VOCAB, KX2_VOCAB, KX2_MARKOV,
	2048u, 2u, 4u, 256u, 0u, 32u, 4u, 64u, 1024u, 1024u, 16u, 256u, 256u,
	true, false, false, false, DSPARK_NORM_BF16_OUT, DSPARK_ATTN_PAGED_GQA128,
	"kexaone2 dspark", "lane %s: the pack %s is not a K-EXAONE 2.0 DSpark pack this module reads",
	"mtp.fc.weight", "mtp.hidden_norm.weight", "mtp.norm.weight", "mtp.markov_head.markov_w1.weight", "mtp.markov_head.markov_w2.weight",
	"mtp.confidence_head.proj.weight", "mtp.confidence_head.proj.bias", "mtp.layers.%u.%s", KX2CheckShape,
};

static SparkStatus KX2Open(const SparkDrafterModuleLane *lane, void **state_out, SparkDrafterModuleBind *bind)
{
	return DsparkStandardOpen(&kx2_config, lane, state_out, bind);
}

static const SparkDrafterModuleInterface kx2_interface = {
	SPARK_DRAFTER_MODULE_ABI_VERSION, (uint32_t)sizeof(SparkDrafterModuleInterface), "kexaone2-dspark",
	KX2Open, DsparkStandardIngest, DsparkStandardPropose, DsparkStandardClose,
};

__attribute__((visibility("default"))) const SparkDrafterModuleInterface *spark_drafter_module_interface(void)
{
	return &kx2_interface;
}

__attribute__((visibility("default"))) SparkStatus spark_kexaone2_dspark_cache(void *opaque, uint64_t sequence_id, uint32_t layer,
	uint64_t first, uint32_t count, uint16_t *keys, uint16_t *values)
{
	return DsparkStandardCachePaged(opaque, sequence_id, layer, first, count, keys, values);
}

__attribute__((visibility("default"))) SparkStatus spark_kexaone2_dspark_forward(void *opaque, uint64_t sequence_id, uint32_t anchor,
	uint64_t position, uint16_t *y, uint64_t *elapsed_ns)
{
	return DsparkStandardForwardDiag(opaque, sequence_id, anchor, position, y, elapsed_ns);
}

__attribute__((visibility("default"))) SparkStatus spark_kexaone2_dspark_trace(void *opaque, uint64_t sequence_id, uint32_t anchor,
	uint64_t position, uint32_t layers, uint16_t *hidden)
{
	return DsparkStandardTraceDiag(opaque, sequence_id, anchor, position, layers, hidden);
}

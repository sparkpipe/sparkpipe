#include "inference/kernels/dspark_standard_transformer.h"

#define ERGO_D_HIDDEN 8192u
#define ERGO_D_TAPS 5u
#define ERGO_D_LAYERS 5u
#define ERGO_D_TARGET_LAYERS 64u
#define ERGO_D_HEADS 64u
#define ERGO_D_KV_HEADS 8u
#define ERGO_D_HEAD_DIM 128u
#define ERGO_D_MLP 16384u
#define ERGO_D_BLOCK 8u
#define ERGO_D_SLIDING 32768u
#define ERGO_D_VOCAB 262144u
#define ERGO_D_MARKOV 256u

static SparkStatus ErgoDsparkCheckShape(DsparkStandardState *state, const SparkJsonDocument *document)
{
	const int32_t config = DsparkMember(document, SparkJsonGetRootToken(document), "config");
	const int32_t checkpoint = DsparkMember(document, config, "checkpoint_config");
	const int32_t dflash = DsparkMember(document, checkpoint, "dflash_config");
	const int32_t rope = DsparkMember(document, checkpoint, "rope_parameters");
	const int32_t taps = DsparkMember(document, dflash, "target_layer_ids");
	const int32_t layer_types = DsparkMember(document, checkpoint, "layer_types");
	const DsparkExpectedU64 expected[] = {
		{checkpoint, "block_size", ERGO_D_BLOCK}, {checkpoint, "num_hidden_layers", ERGO_D_LAYERS},
		{checkpoint, "num_target_layers", ERGO_D_TARGET_LAYERS}, {checkpoint, "markov_rank", ERGO_D_MARKOV},
		{checkpoint, "hidden_size", ERGO_D_HIDDEN}, {checkpoint, "intermediate_size", ERGO_D_MLP},
		{checkpoint, "num_attention_heads", ERGO_D_HEADS}, {checkpoint, "num_key_value_heads", ERGO_D_KV_HEADS},
		{checkpoint, "head_dim", ERGO_D_HEAD_DIM}, {checkpoint, "vocab_size", ERGO_D_VOCAB},
		{checkpoint, "draft_vocab_size", ERGO_D_VOCAB}, {checkpoint, "sliding_window", ERGO_D_SLIDING},
	};
	const DsparkExpectedBool flags[] = {
		{checkpoint, "enable_confidence_head", true},
		{checkpoint, "confidence_head_with_markov", true},
		{checkpoint, "use_sliding_window", true},
	};
	uint64_t value = 0u;
	float theta = 0.0f;
	int32_t token;
	SparkStatus status = DsparkCheckU64Table(document, "ergo dspark", expected, (uint32_t)(sizeof(expected) / sizeof(expected[0])));
	if ( status == SPARK_STATUS_OK )
		status = DsparkCheckBoolTable(document, "ergo dspark", flags, (uint32_t)(sizeof(flags) / sizeof(flags[0])));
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
	if ( taps < 0 || SparkJsonGetArrayElementCount(document, taps) != ERGO_D_TAPS )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( layer_types < 0 || SparkJsonGetArrayElementCount(document, layer_types) != ERGO_D_LAYERS )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	for ( uint32_t layer = 0u; layer < ERGO_D_LAYERS; layer++ )
	{
		const int32_t elem = SparkJsonGetArrayElement(document, layer_types, layer);
		if ( elem < 0 || !SparkJsonStringEquals(document, elem, "sliding_attention") )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	token = DsparkMember(document, dflash, "mask_token_id");
	if ( token < 0 || SparkJsonGetUInt64(document, token, &value) != SPARK_STATUS_OK || value >= ERGO_D_VOCAB )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	state->mask_token = (uint32_t)value;
	token = DsparkMember(document, checkpoint, "rms_norm_eps");
	if ( token < 0 || SparkJsonGetFloat(document, token, &state->epsilon) != SPARK_STATUS_OK || state->epsilon <= 0.0f )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = DsparkMember(document, rope, "rope_theta");
	if ( token < 0 ) token = DsparkMember(document, checkpoint, "rope_theta");
	if ( token < 0 || SparkJsonGetFloat(document, token, &theta) != SPARK_STATUS_OK || theta <= 0.0f )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	state->softmax_scale = (float)(1.0 / sqrt((double)ERGO_D_HEAD_DIM));
	if ( SparkGpuMalloc((void **)&state->rope_inverse, (ERGO_D_HEAD_DIM / 2u) * sizeof(float)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DsparkUploadRopeTable(state->rope_inverse, ERGO_D_HEAD_DIM / 2u, ERGO_D_HEAD_DIM, theta, state->stream);
}

static const DsparkStandardConfig ergo_dspark_config = {
	ERGO_D_HIDDEN, ERGO_D_TAPS, ERGO_D_LAYERS, ERGO_D_HEADS, ERGO_D_KV_HEADS, ERGO_D_HEAD_DIM, 128u, ERGO_D_MLP,
	ERGO_D_BLOCK, ERGO_D_SLIDING, ERGO_D_SLIDING - ERGO_D_BLOCK, ERGO_D_VOCAB, ERGO_D_VOCAB, ERGO_D_MARKOV,
	2048u, 2u, 4u, 256u, 0u, 32u, 4u, 64u, 1024u, 1024u, 16u, 256u, 256u,
	true, true, false, false, DSPARK_NORM_BF16_BOTH, DSPARK_ATTN_PAGED_GQA128,
	"ergo dspark", "lane %s: the pack %s is not an Amazon Ergo DSpark pack this module reads",
	"fc.weight", "hidden_norm.weight", "norm.weight", "markov_head.markov_w1.weight", "markov_head.markov_w2.weight",
	"confidence_head.proj.weight", "confidence_head.proj.bias", "layers.%u.%s", ErgoDsparkCheckShape,
};

SPARK_DRAFT_STAGE_EXPORT_STANDARD_PAGED(ERGO_D, "ergo-dspark", ergo_dspark_config, ergo_dspark)

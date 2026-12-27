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

static bool ErgoMatchStr(const SparkJsonDocument *doc, int32_t obj, const char *key, const char *val)
{
	const int32_t tok = DsparkMember(doc, obj, key);
	return tok >= 0 && SparkJsonStringEquals(doc, tok, val);
}

static SparkStatus ErgoCheckFields(
	DsparkStandardState *state, const SparkJsonDocument *doc, int32_t ckpt, int32_t dflash)
{
	const int32_t rope = DsparkMember(doc, ckpt, "rope_parameters");
	const int32_t taps = DsparkMember(doc, dflash, "target_layer_ids");
	float theta = 0.0f;
	if (!ErgoMatchStr(doc, ckpt, "markov_head_type", "vanilla") ||
			!ErgoMatchStr(doc, dflash, "projector_type", "dspark") ||
			!ErgoMatchStr(doc, dflash, "attention_mode", "gqa")) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (taps < 0 || SparkJsonGetArrayElementCount(doc, taps) != ERGO_D_TAPS) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	SparkStatus s = DsparkGetU32Bound(doc, dflash, "mask_token_id", ERGO_D_VOCAB, &state->mask_token);
	if (s == SPARK_STATUS_OK) {
		s = DsparkGetFloatReq(doc, ckpt, "rms_norm_eps", &state->epsilon, true);
	}
	const int32_t rope_obj = DsparkMember(doc, rope, "rope_theta") >= 0 ? rope : ckpt;
	if (s == SPARK_STATUS_OK) {
		s = DsparkGetFloatReq(doc, rope_obj, "rope_theta", &theta, true);
	}
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	state->softmax_scale = (float)(1.0 / sqrt((double)ERGO_D_HEAD_DIM));
	if (!DSPARK_DEVICE(state->rope_inverse, ERGO_D_HEAD_DIM / 2u)) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return DsparkUploadRopeTable(
		state->rope_inverse, ERGO_D_HEAD_DIM / 2u, ERGO_D_HEAD_DIM, theta, state->stream);
}

static SparkStatus ErgoDsparkCheckShape(DsparkStandardState *state, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config");
	const int32_t ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const int32_t dflash = DsparkMember(doc, ckpt, "dflash_config");
	const int32_t ltypes = DsparkMember(doc, ckpt, "layer_types");
	const DsparkExpectedU64 exp[] = {
		{ ckpt, "block_size", ERGO_D_BLOCK }, { ckpt, "num_hidden_layers", ERGO_D_LAYERS },
		{ ckpt, "num_target_layers", ERGO_D_TARGET_LAYERS }, { ckpt, "markov_rank", ERGO_D_MARKOV },
		{ ckpt, "hidden_size", ERGO_D_HIDDEN }, { ckpt, "intermediate_size", ERGO_D_MLP },
		{ ckpt, "num_attention_heads", ERGO_D_HEADS }, { ckpt, "num_key_value_heads", ERGO_D_KV_HEADS },
		{ ckpt, "head_dim", ERGO_D_HEAD_DIM }, { ckpt, "vocab_size", ERGO_D_VOCAB },
		{ ckpt, "draft_vocab_size", ERGO_D_VOCAB }, { ckpt, "sliding_window", ERGO_D_SLIDING },
	};
	const DsparkExpectedBool flags[] = {
		{ ckpt, "enable_confidence_head", true },
		{ ckpt, "confidence_head_with_markov", true },
		{ ckpt, "use_sliding_window", true },
	};
	SparkStatus s = DsparkCheckU64Table(doc, "ergo dspark", exp, 12u);
	if (s == SPARK_STATUS_OK) {
		s = DsparkCheckBoolTable(doc, "ergo dspark", flags, 3u);
	}
	if (s == SPARK_STATUS_OK) {
		s = DsparkCheckStrArray(doc, ltypes, ERGO_D_LAYERS, "sliding_attention");
	}
	return s == SPARK_STATUS_OK ? ErgoCheckFields(state, doc, ckpt, dflash) : s;
}

static const DsparkStandardConfig ergo_dspark_config = {
	ERGO_D_HIDDEN, ERGO_D_TAPS, ERGO_D_LAYERS, ERGO_D_HEADS, ERGO_D_KV_HEADS, ERGO_D_HEAD_DIM, 128u, ERGO_D_MLP,
	ERGO_D_BLOCK, ERGO_D_SLIDING, ERGO_D_SLIDING - ERGO_D_BLOCK, ERGO_D_VOCAB, ERGO_D_VOCAB, ERGO_D_MARKOV,
	2048u, 2u, 4u, 256u, 0u, 32u, 4u, 64u, 1024u, 1024u, 16u, 256u, 256u,
	true, true, false, false, DSPARK_NORM_BF16_BOTH, DSPARK_ATTN_PAGED_GQA128,
	"ergo dspark", "lane %s: the pack %s is not an Amazon Ergo DSpark pack this module reads",
	"fc.weight", "hidden_norm.weight", "norm.weight",
	"markov_head.markov_w1.weight", "markov_head.markov_w2.weight",
	"confidence_head.proj.weight", "confidence_head.proj.bias", "layers.%u.%s", ErgoDsparkCheckShape,
};

SPARK_DRAFT_STAGE_EXPORT_STANDARD_PAGED(ERGO_D, "ergo-dspark", ergo_dspark_config, ergo_dspark)

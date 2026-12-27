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

static SparkStatus AxkOptFloat(const SparkJsonDocument *doc, int32_t obj, const char *key, float *out)
{
	const int32_t tok = DsparkMember(doc, obj, key);
	if (tok >= 0 && SparkJsonGetFloat(doc, tok, out) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus AxkUploadYarn(
	DsparkStandardState *state, const SparkJsonDocument *doc, int32_t rope)
{
	uint64_t original = 0u;
	float theta = 0.0f;
	float factor = 1.0f;
	float bfast = 32.0f;
	float bslow = 1.0f;
	float mscale = 1.0f;
	float mscale_all = 1.0f;
	const int32_t rtype = DsparkMember(doc, rope, "rope_type");
	const int32_t orig_tok = DsparkMember(doc, rope, "original_max_position_embeddings");
	if (rtype < 0 || !SparkJsonStringEquals(doc, rtype, "yarn")) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (orig_tok < 0 || SparkJsonGetUInt64(doc, orig_tok, &original) != SPARK_STATUS_OK || original == 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	SparkStatus s = DsparkGetFloatReq(doc, rope, "rope_theta", &theta, true);
	if (s == SPARK_STATUS_OK) {
		s = DsparkGetFloatReq(doc, rope, "factor", &factor, false);
	}
	if (s == SPARK_STATUS_OK && factor < 1.0f) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (s == SPARK_STATUS_OK) {
		s = DsparkGetFloatReq(doc, rope, "beta_fast", &bfast, true);
	}
	if (s == SPARK_STATUS_OK) {
		s = DsparkGetFloatReq(doc, rope, "beta_slow", &bslow, true);
	}
	if (s == SPARK_STATUS_OK) {
		s = AxkOptFloat(doc, rope, "mscale", &mscale);
	}
	if (s == SPARK_STATUS_OK) {
		s = AxkOptFloat(doc, rope, "mscale_all_dim", &mscale_all);
	}
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	state->rope_gain = (float)(
		DsparkYarnScale((double)factor, (double)mscale) / DsparkYarnScale((double)factor, (double)mscale_all));
	state->softmax_scale = (float)(1.0 / sqrt((double)AXK2_HEAD_DIM));
	if (!DSPARK_DEVICE(state->rope_inverse, AXK2_HEAD_DIM / 2u)) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return DsparkUploadYarnTable(
		state->rope_inverse, AXK2_HEAD_DIM / 2u, AXK2_HEAD_DIM,
		(double)theta, (double)factor, (double)original, (double)bfast, (double)bslow, state->stream);
}

static SparkStatus AxkCheckShape(DsparkStandardState *state, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config");
	const int32_t ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const int32_t tf = DsparkMember(doc, ckpt, "transformer_layer_config");
	const int32_t rope = DsparkMember(doc, tf, "rope_parameters");
	const int32_t aux = DsparkMember(doc, ckpt, "aux_hidden_state_layer_ids");
	const int32_t ltypes = DsparkMember(doc, tf, "layer_types");
	const DsparkExpectedU64 exp[] = {
		{ ckpt, "block_size", AXK2_BLOCK }, { ckpt, "draft_vocab_size", AXK2_DRAFT_VOCAB },
		{ ckpt, "markov_rank", AXK2_MARKOV }, { tf, "hidden_size", AXK2_HIDDEN },
		{ tf, "intermediate_size", AXK2_MLP }, { tf, "num_hidden_layers", AXK2_LAYERS },
		{ tf, "num_attention_heads", AXK2_HEADS }, { tf, "num_key_value_heads", AXK2_KV_HEADS },
		{ tf, "head_dim", AXK2_HEAD_DIM }, { tf, "sliding_window", AXK2_SLIDING },
		{ tf, "vocab_size", AXK2_VOCAB },
	};
	const DsparkExpectedBool flags[] = {
		{ ckpt, "sample_from_anchor", true }, { ckpt, "enable_confidence_head", true },
		{ ckpt, "confidence_head_with_markov", true }, { ckpt, "sliding_window_non_causal", false },
		{ tf, "use_sliding_window", true },
	};
	SparkStatus s = DsparkCheckU64Table(doc, "axk2 dspark", exp, 11u);
	if (s == SPARK_STATUS_OK) {
		s = DsparkCheckBoolTable(doc, "axk2 dspark", flags, 5u);
	}
	if (s == SPARK_STATUS_OK) {
		s = DsparkCheckStrArray(doc, ltypes, AXK2_LAYERS, "sliding_attention");
	}
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	const int32_t mht = DsparkMember(doc, ckpt, "markov_head_type");
	if (mht < 0 || !SparkJsonStringEquals(doc, mht, "vanilla") ||
			aux < 0 || SparkJsonGetArrayElementCount(doc, aux) != AXK2_TAPS) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	s = DsparkGetU32Bound(doc, ckpt, "mask_token_id", AXK2_VOCAB, &state->mask_token);
	if (s == SPARK_STATUS_OK) {
		s = DsparkGetFloatReq(doc, tf, "rms_norm_eps", &state->epsilon, false);
	}
	return s == SPARK_STATUS_OK ? AxkUploadYarn(state, doc, rope) : s;
}

static const DsparkStandardConfig axk2_config = {
	AXK2_HIDDEN, AXK2_TAPS, AXK2_LAYERS, AXK2_HEADS, AXK2_KV_HEADS, AXK2_HEAD_DIM, 128u, AXK2_MLP,
	AXK2_BLOCK, AXK2_SLIDING, AXK2_SLIDING - AXK2_BLOCK, AXK2_VOCAB, AXK2_DRAFT_VOCAB, AXK2_MARKOV,
	2048u, 2u, 4u, 256u, 0u, 32u, 1u, 256u, 1u, 1u, 1u, 1u, 1u,
	false, true, true, true, DSPARK_NORM_BF16_BOTH, DSPARK_ATTN_RING_SINGLE_PASS,
	"axk2 dspark", "lane %s: the pack %s is not an A.X-K2 DSpark pack this module reads",
	"fc.weight", "hidden_norm.weight", "norm.weight",
	"markov_head.markov_w1.weight", "markov_head.markov_w2.weight",
	"confidence_head.proj.weight", "confidence_head.proj.bias", "layers.%u.%s", AxkCheckShape,
};

SPARK_DRAFT_STAGE_EXPORT_STANDARD_RING(Axk2, "axk2-dspark", axk2_config, axk2_dspark)

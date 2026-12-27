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

static SparkStatus QwenMaxUploadYarn(
	DsparkStandardState *state, const SparkJsonDocument *doc, int32_t rope)
{
	const char *keys[5] = {
		"rope_theta", "factor", "original_max_position_embeddings", "beta_fast", "beta_slow"
	};
	float vals[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
	float af = 0.0f;
	const int32_t rtype = DsparkMember(doc, rope, "rope_type");
	if (rtype < 0 || !SparkJsonStringEquals(doc, rtype, "yarn")) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	for (uint32_t i = 0u; i < 5u; ++i) {
		SparkStatus s = DsparkGetFloatReq(doc, rope, keys[i], &vals[i], true);
		if (s != SPARK_STATUS_OK) {
			return s;
		}
	}
	const int32_t aftok = DsparkMember(doc, rope, "attention_factor");
	if (aftok >= 0 && SparkJsonGetFloat(doc, aftok, &af) == SPARK_STATUS_OK && af > 0.0f) {
		state->rope_gain = af;
	} else {
		state->rope_gain = (float)(vals[1] > 1.0f ? 0.1 * log((double)vals[1]) + 1.0 : 1.0);
	}
	state->softmax_scale = (float)(1.0 / sqrt((double)Q38M_HEAD_DIM));
	if (!DSPARK_DEVICE(state->rope_inverse, Q38M_HEAD_DIM / 2u)) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return DsparkUploadYarnTable(
		state->rope_inverse, Q38M_HEAD_DIM / 2u, Q38M_HEAD_DIM,
		(double)vals[0], (double)vals[1], (double)vals[2], (double)vals[3], (double)vals[4], state->stream);
}

static SparkStatus QwenMaxCheckShape(DsparkStandardState *state, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config");
	const int32_t ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const int32_t dflash = DsparkMember(doc, ckpt, "dflash_config");
	const int32_t rope = DsparkMember(doc, ckpt, "rope_parameters");
	const int32_t taps = DsparkMember(doc, dflash, "target_layer_ids");
	const DsparkExpectedU64 exp[] = {
		{ ckpt, "block_size", Q38M_BLOCK }, { ckpt, "hidden_size", Q38M_HIDDEN },
		{ ckpt, "intermediate_size", Q38M_MLP }, { ckpt, "num_hidden_layers", Q38M_LAYERS },
		{ ckpt, "num_attention_heads", Q38M_HEADS }, { ckpt, "num_key_value_heads", Q38M_KV_HEADS },
		{ ckpt, "head_dim", Q38M_HEAD_DIM }, { ckpt, "vocab_size", Q38M_VOCAB },
		{ ckpt, "markov_rank", Q38M_MARKOV },
	};
	const DsparkExpectedBool flags[] = {
		{ ckpt, "enable_confidence_head", true },
		{ ckpt, "confidence_head_with_markov", true },
		{ ckpt, "use_sliding_window", false },
	};
	SparkStatus s = DsparkCheckU64Table(doc, "qwen38-max dspark", exp, 9u);
	if (s == SPARK_STATUS_OK) {
		s = DsparkCheckBoolTable(doc, "qwen38-max dspark", flags, 3u);
	}
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	const int32_t mht = DsparkMember(doc, ckpt, "markov_head_type");
	const int32_t prj = DsparkMember(doc, dflash, "projector_type");
	const int32_t amd = DsparkMember(doc, dflash, "attention_mode");
	if (mht < 0 || !SparkJsonStringEquals(doc, mht, "vanilla") ||
			prj < 0 || !SparkJsonStringEquals(doc, prj, "dspark")) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (amd < 0 || !SparkJsonStringEquals(doc, amd, "gqa") ||
			taps < 0 || SparkJsonGetArrayElementCount(doc, taps) != Q38M_TAPS) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	s = DsparkGetU32Bound(doc, dflash, "mask_token_id", Q38M_VOCAB, &state->mask_token);
	if (s == SPARK_STATUS_OK) {
		s = DsparkGetFloatReq(doc, ckpt, "rms_norm_eps", &state->epsilon, true);
	}
	return s == SPARK_STATUS_OK ? QwenMaxUploadYarn(state, doc, rope) : s;
}

static const DsparkStandardConfig q38m_config = {
	Q38M_HIDDEN, Q38M_TAPS, Q38M_LAYERS, Q38M_HEADS, Q38M_KV_HEADS, Q38M_HEAD_DIM, 128u, Q38M_MLP,
	Q38M_BLOCK, Q38M_SLIDING, Q38M_SLIDING - Q38M_BLOCK, Q38M_VOCAB, Q38M_VOCAB, Q38M_MARKOV,
	2048u, 2u, 4u, 256u, 256u, 32u, 4u, 256u, 1u, 1u, 1u, 1u, 1u,
	false, true, true, false, DSPARK_NORM_BF16_BOTH, DSPARK_ATTN_RING_SPLIT_GQA128,
	"qwen38-max dspark", "lane %s: the pack %s is not a Qwen3.8-Max DSpark pack this module reads",
	"fc.weight", "hidden_norm.weight", "norm.weight",
	"markov_head.markov_w1.weight", "markov_head.markov_w2.weight",
	"confidence_head.proj.weight", "confidence_head.proj.bias", "layers.%u.%s", QwenMaxCheckShape,
};

SPARK_DRAFT_STAGE_EXPORT_STANDARD_RING(Q38M, "qwen38-max-dspark", q38m_config, qwen38_max_dspark)

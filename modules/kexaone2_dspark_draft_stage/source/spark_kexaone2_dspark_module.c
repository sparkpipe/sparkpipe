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

static SparkStatus KexaCheckShape(DsparkStandardState *state, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config");
	const int32_t ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const int32_t rope = DsparkMember(doc, ckpt, "rope_parameters");
	const int32_t taps = DsparkMember(doc, ckpt, "dspark_target_layer_ids");
	const int32_t ltypes = DsparkMember(doc, ckpt, "mtp_layer_types");
	const DsparkExpectedU64 exp[] = {
		{ ckpt, "dspark_block_size", KX2_BLOCK }, { ckpt, "dspark_num_hidden_layers", KX2_LAYERS },
		{ ckpt, "dspark_num_target_layers", KX2_TARGET_LAYERS }, { ckpt, "dspark_markov_rank", KX2_MARKOV },
		{ ckpt, "hidden_size", KX2_HIDDEN }, { ckpt, "intermediate_size", KX2_MLP },
		{ ckpt, "num_attention_heads", KX2_HEADS }, { ckpt, "num_key_value_heads", KX2_KV_HEADS },
		{ ckpt, "head_dim", KX2_HEAD_DIM }, { ckpt, "vocab_size", KX2_VOCAB },
	};
	const DsparkExpectedBool flags[] = {
		{ ckpt, "dspark_enable_confidence_head", true },
		{ ckpt, "dspark_confidence_head_with_markov", true },
	};
	float theta = 0.0f;
	SparkStatus s = DsparkCheckU64Table(doc, "kexaone2 dspark", exp, 10u);
	if (s == SPARK_STATUS_OK) {
		s = DsparkCheckBoolTable(doc, "kexaone2 dspark", flags, 2u);
	}
	if (s == SPARK_STATUS_OK) {
		s = DsparkCheckStrArray(doc, ltypes, KX2_LAYERS, "full_attention");
	}
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	const int32_t mht = DsparkMember(doc, ckpt, "dspark_markov_head_type");
	if (mht < 0 || !SparkJsonStringEquals(doc, mht, "vanilla") ||
			taps < 0 || SparkJsonGetArrayElementCount(doc, taps) != KX2_TAPS) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	s = DsparkGetU32Bound(doc, ckpt, "dspark_noise_token_id", KX2_VOCAB, &state->mask_token);
	if (s == SPARK_STATUS_OK) {
		s = DsparkGetFloatReq(doc, ckpt, "rms_norm_eps", &state->epsilon, false);
	}
	if (s == SPARK_STATUS_OK) {
		s = DsparkGetFloatReq(doc, rope, "rope_theta", &theta, true);
	}
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	state->softmax_scale = (float)(1.0 / sqrt((double)KX2_HEAD_DIM));
	if (!DSPARK_DEVICE(state->rope_inverse, KX2_HEAD_DIM / 2u)) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return DsparkUploadRopeTable(state->rope_inverse, KX2_HEAD_DIM / 2u, KX2_HEAD_DIM, theta, state->stream);
}

static const DsparkStandardConfig kx2_config = {
	KX2_HIDDEN, KX2_TAPS, KX2_LAYERS, KX2_HEADS, KX2_KV_HEADS, KX2_HEAD_DIM, 128u, KX2_MLP,
	KX2_BLOCK, 1u, 1u, KX2_VOCAB, KX2_VOCAB, KX2_MARKOV,
	2048u, 2u, 4u, 256u, 0u, 32u, 4u, 64u, 1024u, 1024u, 16u, 256u, 256u,
	true, false, false, false, DSPARK_NORM_BF16_OUT, DSPARK_ATTN_PAGED_GQA128,
	"kexaone2 dspark", "lane %s: the pack %s is not a K-EXAONE 2.0 DSpark pack this module reads",
	"mtp.fc.weight", "mtp.hidden_norm.weight", "mtp.norm.weight",
	"mtp.markov_head.markov_w1.weight", "mtp.markov_head.markov_w2.weight",
	"mtp.confidence_head.proj.weight", "mtp.confidence_head.proj.bias", "mtp.layers.%u.%s", KexaCheckShape,
};

SPARK_DRAFT_STAGE_EXPORT_STANDARD_PAGED(KX2, "kexaone2-dspark", kx2_config, kexaone2_dspark)

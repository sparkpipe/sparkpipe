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

static SparkStatus GlmCheckShape(DsparkStandardState *state, const SparkJsonDocument *doc)
{
	const int32_t cfg = DsparkMember(doc, SparkJsonGetRootToken(doc), "config");
	const int32_t ckpt = DsparkMember(doc, cfg, "checkpoint_config");
	const int32_t tf = DsparkMember(doc, ckpt, "transformer_layer_config");
	const int32_t rope = DsparkMember(doc, tf, "rope_parameters");
	const int32_t aux = DsparkMember(doc, ckpt, "aux_hidden_state_layer_ids");
	const DsparkExpectedU64 exp[] = {
		{ ckpt, "block_size", G53_BLOCK }, { ckpt, "draft_vocab_size", G53_VOCAB },
		{ ckpt, "markov_rank", G53_MARKOV }, { tf, "hidden_size", G53_HIDDEN },
		{ tf, "intermediate_size", G53_MLP }, { tf, "num_hidden_layers", G53_LAYERS },
		{ tf, "num_attention_heads", G53_HEADS }, { tf, "num_key_value_heads", G53_KV_HEADS },
		{ tf, "head_dim", G53_HEAD_DIM }, { tf, "sliding_window", G53_SLIDING },
		{ tf, "vocab_size", G53_VOCAB },
	};
	const DsparkExpectedBool flags[] = {
		{ ckpt, "sample_from_anchor", true }, { ckpt, "enable_confidence_head", true },
		{ ckpt, "confidence_head_with_markov", true }, { ckpt, "sliding_window_non_causal", false },
	};
	float theta = 0.0f;
	SparkStatus s = DsparkCheckU64Table(doc, "glm53 dspark", exp, 11u);
	if (s == SPARK_STATUS_OK) {
		s = DsparkCheckBoolTable(doc, "glm53 dspark", flags, 4u);
	}
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	const int32_t mht = DsparkMember(doc, ckpt, "markov_head_type");
	if (mht < 0 || !SparkJsonStringEquals(doc, mht, "vanilla") ||
			aux < 0 || SparkJsonGetArrayElementCount(doc, aux) != G53_TAPS) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	s = DsparkGetU32Bound(doc, ckpt, "mask_token_id", G53_VOCAB, &state->mask_token);
	if (s == SPARK_STATUS_OK) {
		s = DsparkGetFloatReq(doc, tf, "rms_norm_eps", &state->epsilon, false);
	}
	if (s == SPARK_STATUS_OK) {
		s = DsparkGetFloatReq(doc, rope, "rope_theta", &theta, true);
	}
	if (s != SPARK_STATUS_OK) {
		return s;
	}
	state->softmax_scale = (float)(1.0 / sqrt((double)G53_HEAD_DIM));
	if (!DSPARK_DEVICE(state->rope_inverse, G53_HEAD_DIM / 2u)) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return DsparkUploadRopeTable(state->rope_inverse, G53_HEAD_DIM / 2u, G53_HEAD_DIM, theta, state->stream);
}

static const DsparkStandardConfig g53_config = {
	G53_HIDDEN, G53_TAPS, G53_LAYERS, G53_HEADS, G53_KV_HEADS, G53_HEAD_DIM, 64u, G53_MLP,
	G53_BLOCK, G53_SLIDING, G53_SLIDING - G53_BLOCK, G53_VOCAB, G53_VOCAB, G53_MARKOV,
	2048u, 2u, 4u, 256u, 256u, 32u, 1u, 256u, 1u, 1u, 1u, 1u, 1u,
	false, true, false, true, DSPARK_NORM_BF16_BOTH, DSPARK_ATTN_RING_SPLIT_MHA64,
	"glm53 dspark", "lane %s: the pack %s is not a GLM-5.3 DSpark pack this module reads",
	"fc.weight", "hidden_norm.weight", "norm.weight",
	"markov_head.markov_w1.weight", "markov_head.markov_w2.weight",
	"confidence_head.proj.weight", "confidence_head.proj.bias", "layers.%u.%s", GlmCheckShape,
};

SPARK_DRAFT_STAGE_EXPORT_STANDARD_RING(G53, "glm53-dspark", g53_config, glm53_dspark)

#include "sparkpipe/spark_gemma4_31b_stage_model.h"
#include "gemma4_stage.h"

#if !defined(GEMMA4_31B_TP_DEGREE)
#error "GEMMA4_31B_TP_DEGREE must name the rank count of this build"
#endif

#if defined(GEMMA4_12B)
enum { G4V_H = 3840u, G4V_L = 48u, G4V_V = 262144u, G4V_PER = 6u, G4V_PH = 5u, G4V_Q = 16u, G4V_SKV = 8u,
	G4V_SD = 256u, G4V_FKV = 1u, G4V_FD = 512u, G4V_WIN = 1024u, G4V_KEQV = 1u, G4V_UNT = 0u, G4V_QKN = 1u,
	G4V_VN = 1u, G4V_GELU = 1u, G4V_SC = 1u, G4V_PRE = 0u, G4V_SKIP = 0u };
#define G4V_ASC 1.0f
#define G4V_FLOATS .sliding_theta = 10000.0f, .full_theta = 1000000.0f, .embed_scale = 62.0f, \
	.logit_softcap = 30.0f
#define G4V_TAG "sparkpipe_gemma4_12b"
#define G4V_NAME "gemma4-12b"
#define G4V_REP "GEMMA4_12B-STATE"
#elif defined(DEEPSEEK_PROVER_V2_7B)
enum { G4V_H = 4096u, G4V_L = 30u, G4V_V = 102400u, G4V_PER = 1u, G4V_PH = 0u, G4V_Q = 32u, G4V_SKV = 32u,
	G4V_SD = 128u, G4V_FKV = 32u, G4V_FD = 128u, G4V_WIN = 0u, G4V_KEQV = 0u, G4V_UNT = 1u, G4V_QKN = 0u,
	G4V_VN = 0u, G4V_GELU = 0u, G4V_SC = 0u, G4V_PRE = 1u, G4V_SKIP = 1u };
#define G4V_ASC 0.08838834764831845f
#define G4V_FLOATS .sliding_theta = 10000.0f, .full_theta = 10000.0f, .embed_scale = 1.0f, \
	.logit_softcap = 0.0f, .yarn_factor = 16.0f, .yarn_original = 4096.0f, .yarn_beta_fast = 32.0f, \
	.yarn_beta_slow = 1.0f
#define G4V_TAG "sparkpipe_deepseek_prover_v2_7b"
#define G4V_NAME "deepseek-prover-v2-7b"
#define G4V_REP "DSPROVER7B-STATE"
#elif defined(JOYAI_VL_INTERACTION)
enum { G4V_H = 4096u, G4V_L = 36u, G4V_V = 151936u, G4V_PER = 1u, G4V_PH = 0u, G4V_Q = 32u, G4V_SKV = 8u,
	G4V_SD = 128u, G4V_FKV = 8u, G4V_FD = 128u, G4V_WIN = 0u, G4V_KEQV = 0u, G4V_UNT = 1u, G4V_QKN = 1u, G4V_VN = 0u,
	G4V_GELU = 0u, G4V_SC = 0u, G4V_PRE = 1u, G4V_SKIP = 0u };
#define G4V_ASC 0.08838834764831845f
#define G4V_FLOATS .sliding_theta = 5000000.0f, .full_theta = 5000000.0f, .embed_scale = 1.0f, \
	.logit_softcap = 0.0f
#define G4V_TAG "sparkpipe_joyai_vl"
#define G4V_NAME "joyai-vl-interaction"
#define G4V_REP "JOYAIVL-STATE"
#else
enum { G4V_H = SPARK_GEMMA4_31B_STAGE_HIDDEN, G4V_L = SPARK_GEMMA4_31B_STAGE_LAYERS, G4V_V = 262144u,
	G4V_PER = SPARK_GEMMA4_31B_STAGE_PERIOD, G4V_PH = 5u, G4V_Q = 32u,
	G4V_SKV = SPARK_GEMMA4_31B_STAGE_SLIDING_KV_HEADS, G4V_SD = SPARK_GEMMA4_31B_STAGE_SLIDING_DIM,
	G4V_FKV = SPARK_GEMMA4_31B_STAGE_FULL_KV_HEADS, G4V_FD = SPARK_GEMMA4_31B_STAGE_FULL_DIM, G4V_WIN = 1024u,
	G4V_KEQV = 1u, G4V_UNT = 0u, G4V_QKN = 1u, G4V_VN = 1u, G4V_GELU = 1u, G4V_SC = 1u, G4V_PRE = 0u,
	G4V_SKIP = 0u };
#define G4V_ASC 1.0f
#define G4V_FLOATS .sliding_theta = 10000.0f, .full_theta = 1000000.0f, .embed_scale = 73.5f, \
	.logit_softcap = 30.0f
#define G4V_TAG "sparkpipe_gemma4_31b"
#define G4V_NAME "gemma4-31b"
#define G4V_REP "GEMMA4_31B-STATE"
#endif

static const GemmaConfig kGemma4_31bCfg =
{
	.tp_degree = GEMMA4_31B_TP_DEGREE, .hidden = G4V_H, .layers = G4V_L, .vocab = G4V_V, .period = G4V_PER,
		.phase = G4V_PH,
	.sliding_heads = G4V_Q, .full_heads = G4V_Q, .sliding_kv_heads = G4V_SKV, .sliding_dim = G4V_SD,
	.full_kv_heads = G4V_FKV, .full_dim = G4V_FD, .window = G4V_WIN, .full_rope_pairs = 64u,
		.page_slots = SPARK_GEMMA4_31B_STAGE_PAGE_SLOTS,
	.key_is_value = G4V_KEQV, .untied_head = G4V_UNT, .norm_round_first = 0u, .qk_norm_weighted = G4V_QKN,
		.value_norm = G4V_VN,
	.full_rope = 1u, .gelu_mlp = G4V_GELU, .layer_scalar = G4V_SC, .pre_norm = G4V_PRE, .sigmoid_router = 0u,
		.router_float = 0u, .skip_qk_norm = G4V_SKIP,
	G4V_FLOATS, .attention_scale = G4V_ASC, .norm_epsilon = 1e-6f, .post_epsilon = 1e-6f, .query_multiply = 1.0f,
		.routed_scale = 1.0f, .full_rope_scale = 1.0f,
	.tag = G4V_TAG, .name = G4V_NAME, .report_tag = G4V_REP
};

GEMMA_DEFINE_STAGE(Gemma4_31b, kGemma4_31bCfg, G4V_TAG, G4V_NAME, SparkGemma4_31bStageModel)

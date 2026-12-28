#include "sparkpipe/spark_gemma4_31b_stage_model.h"
#include "gemma4_stage.h"

#define G4_STAGE(h, l, v, per, ph, q, skv, sd, fkv, fd, win, sth, fth, esc, asc, tag_s, name_s, rep_s, ...) \
	static const GemmaConfig kGemma4_31bCfg = { \
		GEMMA4_31B_TP_DEGREE, h, l, v, per, ph, q, q, skv, sd, fkv, fd, win, 64u, \
		64u, .full_rope = 1u, \
		.sliding_theta = sth, fth, esc, .norm_epsilon = 1e-6f, 1e-6f, 1.0f, asc, 1.0f, 1.0f, \
		.tag = tag_s, name_s, rep_s, __VA_ARGS__ \
	}; \
	GEMMA_DEFINE_STAGE(Gemma4_31b, kGemma4_31bCfg, tag_s, name_s, SparkGemma4_31bStageModel)

#if defined(GEMMA4_12B)
G4_STAGE(3840u, 48u, 262144u, 6u, 5u, 16u, 8u, 256u, 1u, 512u, 1024u, 10000.0f, 1000000.0f, 62.0f, 1.0f,
	"sparkpipe_gemma4_12b", "gemma4-12b", "GEMMA4_12B-STATE",
	.key_is_value = 1u, .qk_norm_weighted = 1u, .value_norm = 1u, .gelu_mlp = 1u, .layer_scalar = 1u,
	.logit_softcap = 30.0f)
#elif defined(DEEPSEEK_PROVER_V2_7B)
G4_STAGE(4096u, 30u, 102400u, 1u, 0u, 32u, 32u, 128u, 32u, 128u, 0u, 10000.0f, 10000.0f, 1.0f,
	0.08838834764831845f, "sparkpipe_deepseek_prover_v2_7b", "deepseek-prover-v2-7b", "DSPROVER7B-STATE",
	.untied_head = 1u, .pre_norm = 1u, .skip_qk_norm = 1u, .yarn_factor = 16.0f, 4096.0f, 32.0f, 1.0f)
#elif defined(JOYAI_VL_INTERACTION)
G4_STAGE(4096u, 36u, 151936u, 1u, 0u, 32u, 8u, 128u, 8u, 128u, 0u, 5000000.0f, 5000000.0f, 1.0f,
	0.08838834764831845f, "sparkpipe_joyai_vl", "joyai-vl-interaction", "JOYAIVL-STATE",
	.untied_head = 1u, .qk_norm_weighted = 1u, .pre_norm = 1u)
#else
G4_STAGE(5376u, SPARK_GEMMA4_31B_STAGE_LAYERS, 262144u, SPARK_GEMMA4_31B_STAGE_PERIOD,
	5u, 32u, 16u, 256u,
	4u, 512u, 1024u, 10000.0f, 1000000.0f, 73.5f,
	1.0f, "sparkpipe_gemma4_31b", "gemma4-31b", "GEMMA4_31B-STATE",
	.key_is_value = 1u, .qk_norm_weighted = 1u, .value_norm = 1u, .gelu_mlp = 1u, .layer_scalar = 1u,
	.logit_softcap = 30.0f)
#endif

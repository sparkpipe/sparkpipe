#include "sparkpipe/spark_qwen38_max_stage_model.h"
#include "qwen38_hybrid_stage.h"

#define QMAX_STAGE(voc, vh, q, mi, ec, rh, tag_s, name_s, env_s, rep_s) \
	static const QwenHybridConfig kQwen38MaxCfg = { \
		QWEN38_MAX_TP_DEGREE, SPARK_QWEN38_MAX_STAGE_HIDDEN, SPARK_QWEN38_MAX_STAGE_LAYERS, voc, 4u, 3u, 16u, vh, q, \
		SPARK_QWEN38_MAX_STAGE_KV_HEADS, SPARK_QWEN38_MAX_STAGE_HEAD_DIM, 64u, 64u, \
		256u, 512u, 512u / QWEN38_MAX_TP_DEGREE, 10u, mi, (mi) / QWEN38_MAX_TP_DEGREE, 1u, 0, \
		0xffffffffu, .ple_conv = 1u, 1u, .index_ratio = 1u, ec, 0, rh, 1u, \
		.gdn_sigmoid_gate = 0u, .rope_rounded_terms = 1u, 0, 10000000.0f, tag_s, name_s, env_s, rep_s \
}; \
	QWEN_DEFINE_STAGE( \
		Qwen38Max, \
		kQwen38MaxCfg, \
		tag_s, \
		name_s, \
		SparkQwen38MaxStageModel, \
		QH_MOE_LANE_ROWS, \
		1u, \
		1u \
	)

#ifdef INTERN_S2_397B
QMAX_STAGE(251392u, 64u, 32u, 1024u, SPARK_WEIGHT_CODEC_BF16, 0u,
	"sparkpipe_intern_s2_397b", "intern-s2-397b-bf16", "SPARK_INTERN_S2_397B_LAYER_DUMP", "INTERN_S2_397B-STATE")
#else
QMAX_STAGE(248320u, 128u, 64u, 2048u, SPARK_WEIGHT_CODEC_NVFP4_E2M1, 1u,
	"sparkpipe_qwen38_max", "qwen3.8-max", "SPARK_QWEN38_MAX_LAYER_DUMP", "QWEN38_MAX-STATE")
#endif

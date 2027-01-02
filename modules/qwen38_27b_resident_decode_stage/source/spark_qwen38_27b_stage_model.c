#include "sparkpipe/spark_qwen38_27b_stage_model.h"
#include "qwen38_hybrid_stage.h"

#define Q27_STAGE(h, l, vh, q, kv, tied, tag_s, name_s, rep_s) \
	static const QwenHybridConfig kQwen38_27bCfg = { \
		QWEN38_27B_TP_DEGREE, h, l, 248320u, 4u, 3u, 16u, vh, q, kv, SPARK_QWEN38_27B_STAGE_HEAD_DIM, 64u, \
		64u, SPARK_QWEN38_27B_STAGE_VERIFY_ROWS, .streams = 1u, 0, 0xffffffffu, \
		.ple_conv = 1u, 1u, .index_ratio = 1u, .gdn_sigmoid_gate = 0u, .rope_rounded_terms = 1u, tied, \
		10000000.0f, tag_s, name_s, "SPARK_QWEN38_27B_LAYER_DUMP", rep_s \
}; \
	QWEN_DEFINE_STAGE( \
		Qwen38_27b, \
		kQwen38_27bCfg, \
		tag_s, \
		name_s, \
		SparkQwen38_27bStageModel, \
		0u, \
		(QWEN38_27B_TP_DEGREE > 1u), \
		1u \
	)

#if defined(QWEN35_2B)
Q27_STAGE(2048u, 24u, 16u, 8u, 2u, 1u, "sparkpipe_qwen35_2b", "qwen3.5-2b", "QWEN35_2B-STATE")
#elif defined(QWEN35_4B)
Q27_STAGE(2560u, 32u, 32u, 16u, 4u, 1u, "sparkpipe_qwen35_4b", "qwen3.5-4b", "QWEN35_4B-STATE")
#elif defined(MIMO26_DISTILL_QWEN_9B)
Q27_STAGE(4096u, 32u, 32u, 16u, 4u, 0u, "sparkpipe_mimo26_distill_qwen_9b", "mimo-v2.6-distill-qwen-9b",
	"MIMO26_9B-STATE")
#elif defined(RIVER_DECIDER_V0)
Q27_STAGE(SPARK_QWEN38_27B_STAGE_HIDDEN, 64u, 48u, 24u, SPARK_QWEN38_27B_STAGE_KV_HEADS, 0u,
	"sparkpipe_river_decider_v0", "river-decider-v0", "RIVER_DECIDER_V0-STATE")
#else
Q27_STAGE(SPARK_QWEN38_27B_STAGE_HIDDEN, 64u, 48u, 24u, SPARK_QWEN38_27B_STAGE_KV_HEADS, 0u,
	"sparkpipe_qwen38_27b", "qwen3.8-27b", "QWEN38_27B-STATE")
#endif

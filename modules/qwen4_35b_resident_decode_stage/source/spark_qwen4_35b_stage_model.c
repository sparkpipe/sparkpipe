#include "sparkpipe/spark_qwen4_35b_stage_model.h"
#include "qwen38_hybrid_stage.h"

static const QwenHybridConfig kQwen4_35bCfg = {
	QWEN4_35B_TP_DEGREE, 2048u, 40u, 248320u, 4u, 3u, 16u, 32u, 16u,
	SPARK_QWEN4_35B_STAGE_KV_HEADS, SPARK_QWEN4_35B_STAGE_HEAD_DIM,
	64u, 64u, 256u, 256u, 256u / QWEN4_35B_TP_DEGREE, 8u, 512u, 512u / QWEN4_35B_TP_DEGREE,
	4u, 256u, 1u, 2u, 8u, 128u, 4u, 3u, 248044u,
	4u, 128u, 2048u, 4u, QWEN4_35B_EXPERT_CODEC, QWEN4_35B_PLE_TABLE_CODEC, 0, 1u,
	.gdn_sigmoid_gate = 1u, .rope_rounded_terms = 0u,
	.rope_theta = 10000000.0f,
	"sparkpipe_qwen4_35b", "qwen4-35b-a3b", "SPARK_QWEN4_35B_LAYER_DUMP", "QWEN4_35B-STATE"
};

QWEN_DEFINE_STAGE(
	Qwen4_35b,
	kQwen4_35bCfg,
	"sparkpipe_qwen4_35b",
	"qwen4-35b-a3b",
	SparkQwen4_35bStageModel,
	QH_MOE_LANE_ROWS,
	1u,
	1u
)

#include "sparkpipe/spark_qwen38_27b_stage_model.h"
#include "qwen38_hybrid_stage.h"

#ifndef QWEN38_27B_TP_DEGREE
#error "QWEN38_27B_TP_DEGREE must name the rank count of this build"
#endif

static const QwenHybridConfig kQwen38_27bCfg =
{
	.tp_degree = QWEN38_27B_TP_DEGREE, .hidden = SPARK_QWEN38_27B_STAGE_HIDDEN, .layers = 64u, .vocab = 248320u, .period = 4u, .phase = 3u,
	.gdn_key_heads = 16u, .gdn_value_heads = 48u, .heads = 24u, .kv_heads = SPARK_QWEN38_27B_STAGE_KV_HEADS, .head_dim = SPARK_QWEN38_27B_STAGE_HEAD_DIM,
	.rope_dim = 64u, .page_slots = SPARK_QWEN38_27B_STAGE_PAGE_SLOTS, .verify_rows = SPARK_QWEN38_27B_STAGE_VERIFY_ROWS,
	.streams = 1u, .ple_layer = 0xffffffffu, .ple_conv = 1u, .ple_dilation = 1u, .index_ratio = 1u,
	.gdn_sigmoid_gate = 0u, .rope_rounded_terms = 1u, .rope_theta = 10000000.0f,
	.tag = "sparkpipe_qwen38_27b", .name = "qwen3.8-27b", .dump_env = "SPARK_QWEN38_27B_LAYER_DUMP", .report_tag = "QWEN38_27B-STATE"
};

QWEN_DEFINE_STAGE(Qwen38_27b, kQwen38_27bCfg, "sparkpipe_qwen38_27b", "qwen3.8-27b", SparkQwen38_27bStageModel, 0u, (QWEN38_27B_TP_DEGREE > 1u), 1u)

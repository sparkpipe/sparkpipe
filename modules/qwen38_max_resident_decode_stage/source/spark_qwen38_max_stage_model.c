#include "sparkpipe/spark_qwen38_max_stage_model.h"
#include "qwen38_hybrid_stage.h"

#if !defined(QWEN38_MAX_TP_DEGREE)
#error "QWEN38_MAX_TP_DEGREE must name the rank count of this build"
#endif

#ifdef INTERN_S2_397B
static const QwenHybridConfig kQwen38MaxCfg =
{
	.tp_degree = QWEN38_MAX_TP_DEGREE, .hidden = SPARK_QWEN38_MAX_STAGE_HIDDEN,
		.layers = SPARK_QWEN38_MAX_STAGE_LAYERS,
	.vocab = 251392u, .period = 4u, .phase = 3u, .gdn_key_heads = 16u, .gdn_value_heads = 64u, .heads = 32u,
	.kv_heads = SPARK_QWEN38_MAX_STAGE_KV_HEADS, .head_dim = SPARK_QWEN38_MAX_STAGE_HEAD_DIM, .rope_dim = 64u,
	.page_slots = SPARK_QWEN38_MAX_STAGE_PAGE_SLOTS, .verify_rows = SPARK_QWEN38_MAX_STAGE_VERIFY_ROWS,
	.experts = 512u, .local_experts = 512u / QWEN38_MAX_TP_DEGREE, .top_k = 10u, .moe_inter = 1024u,
	.shared_rows = 1024u / QWEN38_MAX_TP_DEGREE, .streams = 1u, .ple_layer = 0xffffffffu, .ple_conv = 1u,
		.ple_dilation = 1u, .index_ratio = 1u,
	.expert_codec = SPARK_WEIGHT_CODEC_BF16, .rank_heads = 0u, .moe = 1u, .gdn_sigmoid_gate = 0u,
		.rope_rounded_terms = 1u, .rope_theta = 10000000.0f,
	.tag = "sparkpipe_intern_s2_397b", .name = "intern-s2-397b-bf16", .dump_env = "SPARK_INTERN_S2_397B_LAYER_DUMP",
		.report_tag = "INTERN_S2_397B-STATE"
};

QWEN_DEFINE_STAGE(Qwen38Max, kQwen38MaxCfg, "sparkpipe_intern_s2_397b", "intern-s2-397b-bf16",
	SparkQwen38MaxStageModel, QH_MOE_LANE_ROWS, 1u, 1u)
#else
static const QwenHybridConfig kQwen38MaxCfg =
{
	.tp_degree = QWEN38_MAX_TP_DEGREE, .hidden = SPARK_QWEN38_MAX_STAGE_HIDDEN,
		.layers = SPARK_QWEN38_MAX_STAGE_LAYERS,
	.vocab = 248320u, .period = 4u, .phase = 3u, .gdn_key_heads = 16u, .gdn_value_heads = 128u, .heads = 64u,
	.kv_heads = SPARK_QWEN38_MAX_STAGE_KV_HEADS, .head_dim = SPARK_QWEN38_MAX_STAGE_HEAD_DIM, .rope_dim = 64u,
	.page_slots = SPARK_QWEN38_MAX_STAGE_PAGE_SLOTS, .verify_rows = SPARK_QWEN38_MAX_STAGE_VERIFY_ROWS,
	.experts = 512u, .local_experts = 512u / QWEN38_MAX_TP_DEGREE, .top_k = 10u, .moe_inter = 2048u,
	.shared_rows = 2048u / QWEN38_MAX_TP_DEGREE, .streams = 1u, .ple_layer = 0xffffffffu, .ple_conv = 1u,
		.ple_dilation = 1u, .index_ratio = 1u,
	.expert_codec = SPARK_WEIGHT_CODEC_NVFP4_E2M1, .rank_heads = 1u, .moe = 1u, .gdn_sigmoid_gate = 0u,
		.rope_rounded_terms = 1u, .rope_theta = 10000000.0f,
	.tag = "sparkpipe_qwen38_max", .name = "qwen3.8-max", .dump_env = "SPARK_QWEN38_MAX_LAYER_DUMP",
		.report_tag = "QWEN38_MAX-STATE"
};

QWEN_DEFINE_STAGE(Qwen38Max, kQwen38MaxCfg, "sparkpipe_qwen38_max", "qwen3.8-max", SparkQwen38MaxStageModel,
	QH_MOE_LANE_ROWS, 1u, 1u)
#endif

#include "sparkpipe/spark_qwen38_flash_stage_model.h"
#include "qwen38_hybrid_stage.h"

#if !defined(QWEN38_FLASH_EXPERT_CODEC) || !defined(QWEN38_FLASH_PLE_TABLE_CODEC) || \
	!defined(QWEN38_FLASH_TP_DEGREE)
#error "QWEN38_FLASH_EXPERT_CODEC, QWEN38_FLASH_PLE_TABLE_CODEC and QWEN38_FLASH_TP_DEGREE must name this build"
#endif

static const QwenHybridConfig kQwen38FlashCfg =
{
	.tp_degree = QWEN38_FLASH_TP_DEGREE, .hidden = SPARK_QWEN38_FLASH_STAGE_HIDDEN,
		.layers = SPARK_QWEN38_FLASH_STAGE_LAYERS,
	.vocab = 248320u, .period = 4u, .phase = 3u, .gdn_key_heads = 16u, .gdn_value_heads = 48u, .heads = 24u,
	.kv_heads = SPARK_QWEN38_FLASH_STAGE_KV_HEADS, .head_dim = SPARK_QWEN38_FLASH_STAGE_HEAD_DIM, .rope_dim = 64u,
	.page_slots = SPARK_QWEN38_FLASH_STAGE_PAGE_SLOTS, .verify_rows = SPARK_QWEN38_FLASH_STAGE_VERIFY_ROWS,
	.experts = 512u, .local_experts = 512u / QWEN38_FLASH_TP_DEGREE, .top_k = 10u, .moe_inter = 640u,
	.shared_rows = (640u / QWEN38_FLASH_TP_DEGREE + 63u) / 64u * 64u,
	.streams = 4u, .hc_low_rank = 320u, .ple_layer = 1u, .ple_orders = 2u, .ple_heads_per_order = 8u,
		.ple_head_dim = 160u,
	.ple_conv = 4u, .ple_dilation = 3u, .ple_eos = 248044u,
	.index_heads = 4u, .index_dim = 128u, .index_budget = 2048u, .index_ratio = 4u,
	.expert_codec = QWEN38_FLASH_EXPERT_CODEC, .ple_table_codec = QWEN38_FLASH_PLE_TABLE_CODEC,
	.moe = 1u, .gdn_sigmoid_gate = 1u, .rope_rounded_terms = 0u, .rope_theta = 10000000.0f,
	.tag = "sparkpipe_qwen38_flash", .name = "qwen3.8-flash", .dump_env = "SPARK_QWEN38_FLASH_LAYER_DUMP",
		.report_tag = "QWEN38_FLASH-STATE"
};

QWEN_DEFINE_STAGE(Qwen38Flash, kQwen38FlashCfg, "sparkpipe_qwen38_flash", "qwen3.8-flash",
	SparkQwen38FlashStageModel, QH_MOE_LANE_ROWS, 1u, 1u)

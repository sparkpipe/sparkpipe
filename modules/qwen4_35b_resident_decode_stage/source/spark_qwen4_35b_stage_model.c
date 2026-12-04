#include "sparkpipe/spark_qwen4_35b_stage_model.h"
#include "qwen38_hybrid_stage.h"

#if !defined(QWEN4_35B_EXPERT_CODEC) || !defined(QWEN4_35B_PLE_TABLE_CODEC)
#error "QWEN4_35B_EXPERT_CODEC and QWEN4_35B_PLE_TABLE_CODEC must name the routed-expert and PLE table codecs of the packs this build serves"
#endif

static const QwenHybridConfig kQwen4_35bCfg =
{
	.tp_degree = SPARK_QWEN4_35B_STAGE_TP_DEGREE, .hidden = SPARK_QWEN4_35B_STAGE_HIDDEN, .layers = SPARK_QWEN4_35B_STAGE_LAYERS,
	.vocab = 248320u, .period = 4u, .phase = 3u, .gdn_key_heads = 16u, .gdn_value_heads = 32u, .heads = 16u,
	.kv_heads = SPARK_QWEN4_35B_STAGE_KV_HEADS, .head_dim = SPARK_QWEN4_35B_STAGE_HEAD_DIM, .rope_dim = 64u,
	.page_slots = SPARK_QWEN4_35B_STAGE_PAGE_SLOTS, .verify_rows = SPARK_QWEN4_35B_STAGE_VERIFY_ROWS,
	.experts = 256u, .local_experts = 256u / SPARK_QWEN4_35B_STAGE_TP_DEGREE, .top_k = 8u, .moe_inter = 512u,
	.shared_rows = 512u / SPARK_QWEN4_35B_STAGE_TP_DEGREE,
	.streams = 4u, .hc_low_rank = 256u, .ple_layer = 1u, .ple_orders = 2u, .ple_heads_per_order = 8u, .ple_head_dim = 128u,
	.ple_conv = 4u, .ple_dilation = 3u, .ple_eos = 248044u,
	.index_heads = 4u, .index_dim = 128u, .index_budget = 2048u, .index_ratio = 4u,
	.expert_codec = QWEN4_35B_EXPERT_CODEC, .ple_table_codec = QWEN4_35B_PLE_TABLE_CODEC,
	.moe = 1u, .gdn_sigmoid_gate = 1u, .rope_rounded_terms = 0u, .rope_theta = 10000000.0f,
	.tag = "sparkpipe_qwen4_35b", .name = "qwen4-35b-a3b", .dump_env = "SPARK_QWEN4_35B_LAYER_DUMP", .report_tag = "QWEN4_35B-STATE"
};

QWEN_DEFINE_STAGE(Qwen4_35b, kQwen4_35bCfg, "sparkpipe_qwen4_35b", "qwen4-35b-a3b", SparkQwen4_35bStageModel, QH_MOE_LANE_ROWS, 1u, 1u)

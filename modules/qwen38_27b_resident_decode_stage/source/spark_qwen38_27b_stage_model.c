#include "sparkpipe/spark_qwen38_27b_stage_model.h"
#include "qwen38_hybrid_stage.h"

#ifndef QWEN38_27B_TP_DEGREE
#error "QWEN38_27B_TP_DEGREE must name the rank count of this build"
#endif

#if defined(QWEN35_2B)
enum { Q38V_H = 2048u, Q38V_L = 24u, Q38V_VH = 16u, Q38V_Q = 8u, Q38V_KV = 2u, Q38V_TIED = 1u };
#define Q38V_TAG "sparkpipe_qwen35_2b"
#define Q38V_NAME "qwen3.5-2b"
#define Q38V_REP "QWEN35_2B-STATE"
#elif defined(QWEN35_4B)
enum { Q38V_H = 2560u, Q38V_L = 32u, Q38V_VH = 32u, Q38V_Q = 16u, Q38V_KV = 4u, Q38V_TIED = 1u };
#define Q38V_TAG "sparkpipe_qwen35_4b"
#define Q38V_NAME "qwen3.5-4b"
#define Q38V_REP "QWEN35_4B-STATE"
#elif defined(MIMO26_DISTILL_QWEN_9B)
enum { Q38V_H = 4096u, Q38V_L = 32u, Q38V_VH = 32u, Q38V_Q = 16u, Q38V_KV = 4u, Q38V_TIED = 0u };
#define Q38V_TAG "sparkpipe_mimo26_distill_qwen_9b"
#define Q38V_NAME "mimo-v2.6-distill-qwen-9b"
#define Q38V_REP "MIMO26_9B-STATE"
#else
enum { Q38V_H = SPARK_QWEN38_27B_STAGE_HIDDEN, Q38V_L = 64u, Q38V_VH = 48u, Q38V_Q = 24u,
	Q38V_KV = SPARK_QWEN38_27B_STAGE_KV_HEADS, Q38V_TIED = 0u };
#define Q38V_TAG "sparkpipe_qwen38_27b"
#define Q38V_NAME "qwen3.8-27b"
#define Q38V_REP "QWEN38_27B-STATE"
#endif

static const QwenHybridConfig kQwen38_27bCfg =
{
	.tp_degree = QWEN38_27B_TP_DEGREE, .hidden = Q38V_H, .layers = Q38V_L, .vocab = 248320u, .period = 4u,
		.phase = 3u,
	.gdn_key_heads = 16u, .gdn_value_heads = Q38V_VH, .heads = Q38V_Q, .kv_heads = Q38V_KV,
		.head_dim = SPARK_QWEN38_27B_STAGE_HEAD_DIM,
	.rope_dim = 64u, .page_slots = SPARK_QWEN38_27B_STAGE_PAGE_SLOTS,
		.verify_rows = SPARK_QWEN38_27B_STAGE_VERIFY_ROWS,
	.streams = 1u, .ple_layer = 0xffffffffu, .ple_conv = 1u, .ple_dilation = 1u, .index_ratio = 1u,
		.tied_head = Q38V_TIED,
	.gdn_sigmoid_gate = 0u, .rope_rounded_terms = 1u, .rope_theta = 10000000.0f,
	.tag = Q38V_TAG, .name = Q38V_NAME, .dump_env = "SPARK_QWEN38_27B_LAYER_DUMP", .report_tag = Q38V_REP
};

QWEN_DEFINE_STAGE(Qwen38_27b, kQwen38_27bCfg, Q38V_TAG, Q38V_NAME, SparkQwen38_27bStageModel, 0u,
	(QWEN38_27B_TP_DEGREE > 1u), 1u)

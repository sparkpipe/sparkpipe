#include "sparkpipe/spark_qwen4_35b_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

SPARK_STAGE_KV_SPLIT_FN(Qwen35bKvLayout,
	(uint64_t)64u * SPARK_QWEN4_35B_STAGE_KV_SLOT_BYTES,
	10u, SPARK_QWEN4_35B_STAGE_KV_HEADS, SPARK_QWEN4_35B_STAGE_HEAD_DIM,
	SPARK_QWEN4_35B_STAGE_HEAD_DIM,
	(uint64_t)(64u / 4u) *
		128u * 2u, 10u)

static uint32_t Qwen35bCollectiveSeqs(uint32_t rows, uint32_t tp_degree)
{
	const uint32_t c = tp_degree * 512u * 4u;
	return SparkStageCollectiveWidthRows(rows,
		9216u > c ? 9216u : c,
		2048u);
}

SPARK_STAGE_SERVING_DEFINE(
	QWEN4_35B_ADAPTER_ID,
	"Qwen/Qwen4-35B-A3B",
	QWEN4_35B_ADAPTER_ID,
	"qwen4_35b",
	QWEN4_35B_CONTRACT_SHA256,
	QWEN4_35B_MODULE_TAG,
	SparkQwen4_35bStageModel,
	QWEN4_35B_TP_DEGREE,
	40u,
	2048u,
	SPARK_WEIGHT_CODEC_BF16,
	QWEN4_35B_EXPERT_CODEC,
	2048u,
	256u,
	0u,
	SPARK_STAGE_SERVING_SPEC_MAX,
	64u,
	16384u,
	Qwen35bKvLayout,
	Qwen35bCollectiveSeqs
)

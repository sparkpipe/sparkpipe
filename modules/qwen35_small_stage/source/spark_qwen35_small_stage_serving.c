#include "inference/runner/device_stage_model.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_qwen38_device_stage.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#define Q35_SERVE(aid, mid, prog, fn, h, l, q, kv) \
	SPARK_STAGE_KV_FULL_FN(Qwen35KvLayout, (uint64_t)SPARK_DEVICE_RUNNER_PAGE_SLOTS * (kv) * 1024u, \
		(l) / 4u, kv, 256u, 256u) \
	SPARK_STAGE_COLLECTIVE_WIDTH_FN(Qwen35CollectiveSeqs, 512u * ((q) + (kv)), h) \
	SPARK_STAGE_SERVING_DEFINE( \
		aid, \
		mid, \
		aid, \
		prog, \
		QWEN35_SMALL_CONTRACT_SHA256, \
		prog "_stage", \
		fn, \
		1u, \
		l, \
		h, \
		SPARK_WEIGHT_CODEC_BF16, \
		SPARK_WEIGHT_CODEC_BF16, \
		2048u, \
		SPARK_DEVICE_STAGE_VERIFY_ROWS, \
		SPARK_DEVICE_RUNNER_TREE_SLOT_GRAIN, \
		SPARK_DEVICE_STAGE_VERIFY_ROWS - 1u, \
		SPARK_DEVICE_RUNNER_PAGE_SLOTS, \
		16384u, \
		Qwen35KvLayout, \
		Qwen35CollectiveSeqs \
	)

#if defined(QWEN35_4B)
Q35_SERVE("qwen35_4b-bf16-tp1", "Qwen/Qwen3.5-4B", "qwen35_4b", SparkQwen35_4bDeviceStageModel, 2560u, 32u, 16u, 4u)
#elif defined(QWEN35_2B)
Q35_SERVE("qwen35_2b-bf16-tp1", "Qwen/Qwen3.5-2B", "qwen35_2b", SparkQwen35_2bDeviceStageModel, 2048u, 24u, 8u, 2u)
#else
#error "QWEN35_4B or QWEN35_2B required"
#endif

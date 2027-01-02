#include "sparkpipe/spark_qwen38_27b_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#if defined(QWEN38_27B_DEVICE_STAGE)
#include "inference/runner/device_stage_model.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_qwen38_device_stage.h"
#define Q27_EXP(mid, prog, h, l) SPARK_STAGE_SERVING_DEFINE("qwen38_27b-bf16-tp1", mid, "qwen38_27b-bf16-tp1", prog, \
	QWEN38_27B_CONTRACT_SHA256, "qwen38_27b_stage", SparkQwen38_27bDeviceStageModel, 1u, l, h, \
	SPARK_WEIGHT_CODEC_BF16, SPARK_WEIGHT_CODEC_BF16, 2048u, SPARK_DEVICE_STAGE_VERIFY_ROWS, \
	SPARK_DEVICE_RUNNER_TREE_SLOT_GRAIN, SPARK_DEVICE_STAGE_VERIFY_ROWS - 1u, \
	64u, 16384u, Qwen27bKvLayout, Qwen27bCollectiveSeqs)
#else
#define Q27_EXP(mid, prog, h, l) SPARK_STAGE_SERVING_DEFINE( \
		QWEN38_27B_ADAPTER_ID, mid, QWEN38_27B_ADAPTER_ID, prog, QWEN38_27B_CONTRACT_SHA256, QWEN38_27B_MODULE_TAG, \
		SparkQwen38_27bStageModel, QWEN38_27B_TP_DEGREE, l, h, QWEN38_27B_LINEAR_CODEC, QWEN38_27B_LINEAR_CODEC, \
		2048u, SPARK_QWEN38_27B_STAGE_VERIFY_ROWS, QWEN38_27B_TP_DEGREE, SPARK_STAGE_SERVING_SPEC_MAX, \
		64u, 16384u, Qwen27bKvLayout, Qwen27bCollectiveSeqs)
#endif

#define Q27_SERVE(h, l, q, kv, mid, prog) \
	SPARK_STAGE_KV_FULL_FN(Qwen27bKvLayout, \
		(uint64_t)64u * (kv) * 1024u, (l) / 4u, kv, 256u, 256u) \
	SPARK_STAGE_COLLECTIVE_WIDTH_FN(Qwen27bCollectiveSeqs, 512u * ((q) + (kv)), h) \
	Q27_EXP(mid, prog, h, l)

#define Q27_STD(mid, prog) \
	Q27_SERVE(SPARK_QWEN38_27B_STAGE_HIDDEN, 64u, 24u, SPARK_QWEN38_27B_STAGE_KV_HEADS, mid, prog)

#if defined(QWEN35_2B)
Q27_SERVE(2048u, 24u, 8u, 2u, "Qwen/Qwen3.5-2B", "qwen35_2b")
#elif defined(QWEN35_4B)
Q27_SERVE(2560u, 32u, 16u, 4u, "Qwen/Qwen3.5-4B", "qwen35_4b")
#elif defined(MIMO26_DISTILL_QWEN_9B)
Q27_SERVE(4096u, 32u, 16u, 4u, "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B", "mimo26_distill_qwen_9b")
#elif defined(DAISYROSE_27B)
Q27_STD("daisyrose-27b", "daisyrose_27b")
#elif defined(RIVER_DECIDER_V0)
Q27_STD("river-decider-v0", "river_decider_v0")
#else
Q27_STD("Qwen/Qwen3.8-27B", "qwen38_27b")
#endif

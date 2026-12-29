#include "sparkpipe/spark_hy4_tp16_stage_model.h"
#include "hy4_stage.h"

#ifdef HY4_FLASH
#ifdef HY4_FLASH_BF16
#define HY4_TAG "sparkpipe_hy4_flash_bf16"
#define HY4_NAME "hy4-flash-bf16"
#define HY4_REP "HY4_FLASH_BF16-STATE"
#else
#define HY4_TAG "sparkpipe_hy4_flash_fp8"
#define HY4_NAME "hy4-flash-fp8"
#define HY4_REP "HY4_FLASH_FP8-STATE"
#endif
static const HyConfig kHy4Config = {
	HY4_TAG, HY4_NAME, HY4_REP, 16u, 3072u,
	42u, 120832u, 4u, 32u, 192u, SPARK_HY4_TP16_STAGE_ROPE, 256u,
	SPARK_HY4_TP16_STAGE_LATENT, 1024u, 10000000.0f, 16u, SPARK_HY4_TP16_STAGE_INDEX_DIM, 2048u,
	12u, 1u, 512u, 512u / 16u, 16u, 1536u,
	3.998f, 10.0f, 1e-5f, 1e-6f, 1e-6f, 2.0f, 64u,
	64u, 512u, 4u, 1536u, 1u, 10000.0f, 4u, 8u, 96u, 120002u
};
#else
#ifdef HY4_FP8
#define HY4_TAG "sparkpipe_hy4_fp8"
#define HY4_NAME "hy4-fp8"
#define HY4_REP "HY4_FP8-STATE"
#else
#define HY4_TAG "sparkpipe_hy4"
#define HY4_NAME "hy4-preview"
#define HY4_REP "HY4-STATE"
#endif
static const HyConfig kHy4Config = {
	HY4_TAG, HY4_NAME, HY4_REP, 16u, SPARK_HY4_TP16_STAGE_HIDDEN,
	SPARK_HY4_TP16_STAGE_LAYERS, 120832u, 4u, 64u, 192u, SPARK_HY4_TP16_STAGE_ROPE, 256u,
	SPARK_HY4_TP16_STAGE_LATENT, 2048u, 10000000.0f, 32u, SPARK_HY4_TP16_STAGE_INDEX_DIM, 2048u,
	SPARK_HY4_TP16_STAGE_INDEX_LAYERS, 1u, 256u, 256u / 16u, 8u, 2048u,
	2.827f, 10.0f, 1e-5f, 1e-6f, 1e-6f, 2.0f, 64u, 0u, 0u, 1u, .engram_pad_id = 0u
};
#endif

CUDA_STAGE_DEFINE_OPEN(Hy4, Hy4Open, 2u, HyInitSpec, kHy4Config)
SPARK_GPU_STAGE_DEFINE_INTERFACE(SparkHy4Tp16StageModel, HY4_TAG, HY4_NAME, "official", Hy4Open, HyStep,
	HyStepBegin, HyStepLayer, HyStepEnd, HyFrame, .lane = SparkGpuStageLane, .keep_rows = HyKeepRows)

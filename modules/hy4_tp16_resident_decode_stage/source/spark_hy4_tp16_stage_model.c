#include "sparkpipe/spark_hy4_tp16_stage_model.h"
#include "hy4_stage.h"

#ifdef HY4_FP8
#define HY4_TAG_STR "sparkpipe_hy4_fp8"
#define HY4_NAME_STR "hy4-fp8"
#define HY4_REPORT_STR "HY4_FP8-STATE"
#else
#define HY4_TAG_STR "sparkpipe_hy4"
#define HY4_NAME_STR "hy4-preview"
#define HY4_REPORT_STR "HY4-STATE"
#endif

static const HyConfig kHy4Config =
{
	HY4_TAG_STR, HY4_NAME_STR, HY4_REPORT_STR,
	SPARK_HY4_TP16_STAGE_TP_DEGREE, SPARK_HY4_TP16_STAGE_HIDDEN, SPARK_HY4_TP16_STAGE_LAYERS, 120832u, 4u, 64u,
	192u, SPARK_HY4_TP16_STAGE_ROPE, 256u, SPARK_HY4_TP16_STAGE_LATENT, 2048u, 10000000.0f,
	32u, SPARK_HY4_TP16_STAGE_INDEX_DIM, 2048u, SPARK_HY4_TP16_STAGE_INDEX_LAYERS, 1u,
	256u, 256u / SPARK_HY4_TP16_STAGE_TP_DEGREE, 8u, 2048u, 2.827f, 10.0f, 1e-5f, 1e-6f, 1e-6f, 2.0f,
	SPARK_HY4_TP16_STAGE_PAGE_SLOTS
};

static SparkStatus Hy4Open(const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom)
{
	static CudaStageKvViewDesc kv[2];
	static SparkGpuStageSpec spec;
	HyInitSpec(kv, &spec, &kHy4Config);
	return SparkGpuStageOpen(&spec, req, model, geom);
}

const SparkStageRunnerModelInterface *SparkHy4Tp16StageModel(void)
{
	static const SparkStageRunnerModelInterface iface =
	{
		SPARK_STAGE_RUNNER_MODEL_ABI_VERSION, HY4_TAG_STR, HY4_NAME_STR, "official",
		Hy4Open, SparkGpuStageDenseManifest, SparkGpuStageBind, SparkGpuStageClose, HyStep,
		SparkGpuStageUnsupportedSideband, SparkGpuStageAttachKv, SparkGpuStageRecurrentCopy,
		SparkGpuStageResetSlot, SparkGpuStageProbeBuffers, SparkGpuStageReport, 0, SparkGpuStageLane,
		HyKeepRows, 0, 0, 0, 0, HyStepBegin, 0, HyStepLayer, 0, HyStepEnd, (uint32_t)sizeof(HyFrame), 0u, 0
	};
	return &iface;
}

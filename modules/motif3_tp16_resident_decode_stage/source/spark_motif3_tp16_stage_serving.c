#include "sparkpipe/spark_motif3_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifdef SPARK_STAGE_LINK_MODEL
#include "motif_stage.h"

SPARK_GPU_STAGE_DEFINE_INTERFACE(SparkMotif3Tp16StageModel, MO_TAG, "motif3_stage",
	"2ed2ed5cfabffa10fdabb2fc0d0288f8e6de893a",
	MotifOpen, MotifStep, MotifStepBegin, MotifStepLayer, MotifStepEnd, MotifFrame, .lane = SparkGpuStageLane,
		.keep_rows = MotifKeepRows)
#endif

SPARK_STAGE_KV_COMP_FN(Motif3KvLayout, SPARK_STAGE_KV_REGION_LAYER_MAJOR,
	(uint64_t)SPARK_MOTIF_MODEL_KV_PAGE_SLOTS * SPARK_MOTIF_MODEL_LATENT_ROW_BYTES,
	SPARK_MOTIF_MODEL_LATENT_ROW_DIMENSION, SPARK_MOTIF_MODEL_LAYER_COUNT,
	SPARK_MOTIF_MODEL_KV_LORA_RANK, SPARK_MOTIF_MODEL_ROPE_DIMENSION)

SPARK_STAGE_SERVING_STD_2K(
	MOTIF3_ADAPTER_ID,
	"Motif-Technologies/Motif-3",
	"2ed2ed5cfabffa10fdabb2fc0d0288f8e6de893a",
	"motif3",
	MOTIF3_TP16_CONTRACT_SHA256,
	MOTIF3_MODULE_TAG,
	SparkMotif3Tp16StageModel,
	MOTIF3_TP_DEGREE,
	SPARK_MOTIF_MODEL_LAYER_COUNT,
	SPARK_MOTIF_MODEL_HIDDEN_DIMENSION,
	SPARK_WEIGHT_CODEC_BF16,
	SPARK_WEIGHT_CODEC_BF16,
	MOTIF3_TP_DEGREE,
	SPARK_MOTIF_MODEL_KV_PAGE_SLOTS,
	Motif3KvLayout,
	SparkStageCollectiveDoubleRows
)

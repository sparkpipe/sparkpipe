#include "sparkpipe/spark_mimo26_flash_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

SPARK_STAGE_KV_SPLIT_FN(MimoFlashKvLayout,
	(uint64_t)64u * 5120u,
	39u, 8u,
	192u, 128u,
	(uint64_t)64u * 2560u,
	9u)

SPARK_STAGE_COLLECTIVE_WIDTH_FN(MimoFlashCollectiveSeqs,
	14848u > 13568u
		? 14848u : 13568u,
	4096u)

SPARK_STAGE_SERVING_STD_2K(
	MIMO26_FLASH_ADAPTER_ID,
	"XiaomiMiMo/MiMo-V2.6-Flash-RL",
	"3b38d063180c3e4aed9691fdc735f3d10b266ee4",
	"mimo26_flash",
	MIMO26_FLASH_TP16_CONTRACT_SHA256,
	MIMO26_FLASH_MODULE_TAG,
	SparkMimo26FlashTp16StageModel,
	MIMO26_FLASH_TP_DEGREE,
	48u,
	4096u,
	SPARK_WEIGHT_CODEC_FP8_E4M3,
	SPARK_WEIGHT_CODEC_MXFP4_E2M1,
	MIMO26_FLASH_TP_DEGREE,
	64u,
	MimoFlashKvLayout,
	MimoFlashCollectiveSeqs
)

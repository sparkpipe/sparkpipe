#include "sparkpipe/spark_mimo26_pro_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

SPARK_STAGE_KV_SPLIT_FN(MimoProKvLayout,
	(uint64_t)64u * 5120u,
	60u, 8u,
	192u, 128u,
	(uint64_t)64u * 5120u,
	10u)

SPARK_STAGE_COLLECTIVE_WIDTH_FN(MimoProCollectiveSeqs,
	27136u > 27136u
		? 27136u : 27136u,
	6144u)

SPARK_STAGE_SERVING_STD_2K(
	MIMO26_PRO_ADAPTER_ID,
	"XiaomiMiMo/MiMo-V2.6-Pro-RL",
	"54b10491b1811c76aa9681a9d0ff872396a4064c",
	"mimo26_pro",
	MIMO26_PRO_TP16_CONTRACT_SHA256,
	MIMO26_PRO_MODULE_TAG,
	SparkMimo26ProTp16StageModel,
	MIMO26_PRO_TP_DEGREE,
	70u,
	6144u,
	SPARK_WEIGHT_CODEC_FP8_E4M3,
	SPARK_WEIGHT_CODEC_MXFP4_E2M1,
	MIMO26_PRO_TP_DEGREE,
	64u,
	MimoProKvLayout,
	MimoProCollectiveSeqs
)

#include "sparkpipe/spark_dsv41_flash_stage_model.h"
#include "dsv41_flash_stage.h"

const SparkStageRunnerModelInterface *SparkDsv41FlashStageModel(void)
{
	return D41StageInterface();
}

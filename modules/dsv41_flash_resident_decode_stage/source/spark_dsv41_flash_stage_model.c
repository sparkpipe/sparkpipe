#include "sparkpipe/spark_dsv41_flash_stage_model.h"
#include "dsv41_flash_stage.h"

const SparkStageRunnerModelInterface *SparkDsvFlashStageModel(void)
{
	return D41StageInterface();
}

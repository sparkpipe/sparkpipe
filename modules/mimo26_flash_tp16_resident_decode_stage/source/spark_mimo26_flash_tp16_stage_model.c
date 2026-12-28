#include "sparkpipe/spark_mimo26_flash_tp16_stage_model.h"
#include "mimo26_stage.h"

static const MimoConfig kMimo26FlashConfig = {
	"sparkpipe_mimo26_flash", "mimo-v2.6-flash", "MIMO26-FLASH-STATE",
	"011110111110111110111110111110111110111110111110",
	MIMO26_FLASH_TP_DEGREE, 4096u,
	48u, 9u,
	152576u, 64u,
	8u, 4u,
	192u, 128u,
	64u, 128u, 10000.0f, 10000000.0f, 0.707f, 0.07216878364870322f, 1e-6f,
	1u, 16384u, 256u, 256u / MIMO26_FLASH_TP_DEGREE, 8u, 2048u,
	64u
};

MIMO_DEFINE_STAGE(
	kMimo26Flash,
	kMimo26FlashConfig,
	"sparkpipe_mimo26_flash",
	"mimo-v2.6-flash",
	Mimo26FlashOpen
);

const SparkStageRunnerModelInterface *SparkMimoFlashModel(void)
{
	return &kMimo26Flash_iface;
}

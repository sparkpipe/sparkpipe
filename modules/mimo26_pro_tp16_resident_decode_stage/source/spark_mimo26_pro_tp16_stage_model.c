#include "sparkpipe/spark_mimo26_pro_tp16_stage_model.h"
#include "mimo26_stage.h"

static const MimoConfig kMimo26ProConfig = {
	"sparkpipe_mimo26_pro", "mimo-v2.6-pro", "MIMO26-PRO-STATE",
	"0111111011111110111111101111111011111110111111101111111011111101111110",
	MIMO26_PRO_TP_DEGREE, 6144u,
	70u, 10u,
	152576u, 128u,
	8u, 8u,
	192u, 128u,
	64u, 128u, 10000.0f, 10000000.0f, 0.612f, 0.07216878364870322f, 1e-5f,
	1u, 16384u, 384u, 384u / MIMO26_PRO_TP_DEGREE, 8u, 2048u,
	64u
};

MIMO_DEFINE_STAGE(
	kMimo26Pro,
	kMimo26ProConfig,
	"sparkpipe_mimo26_pro",
	"mimo-v2.6-pro",
	Mimo26ProOpen
);

const SparkStageRunnerModelInterface *SparkMimoProModel(void)
{
	return &kMimo26Pro_iface;
}

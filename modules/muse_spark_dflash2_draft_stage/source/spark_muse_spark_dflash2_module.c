#include "inference/kernels/dflash2_stage_common.h"

static const Dflash2Config kMsDf2Cfg =
{
	.hidden = 8192u, .layers = 5u, .taps = 5u, .q_width = 8192u, .kv_width = 1024u, .vocab = 202048u,
	.causal = false, .default_softcap_after = false,
	.default_output_multiplier = 0.17677669529663687f, .default_softcap = 20.0f,
	.log_tag = "muse spark dflash2",
	.bad_pack_fmt = "lane %s: the pack %s is not a Muse Spark DFlash2 pack this module reads",
};

SPARK_DFLASH2_STAGE_EXPORT(msdf2, "muse-spark-dflash2", kMsDf2Cfg, muse_spark_dflash2)

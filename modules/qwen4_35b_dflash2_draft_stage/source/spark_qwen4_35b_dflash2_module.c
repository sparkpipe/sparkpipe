#include "inference/kernels/dflash2_stage_common.h"

static const Dflash2Config kQwen4_35bDflash2Cfg =
{
	.hidden = 2048u, .mlp = 3u * 2048u, .layers = 5u, .taps = 5u, .heads = 16u, .kv_heads = 2u, .head_dim = 128u,
	.vocab = 248320u, .causal = true, .default_softcap_after = false,
	.default_output_multiplier = 1.0f, .default_softcap = 0.0f,
	.log_tag = "qwen4 35b dflash2",
	.bad_pack_fmt = "lane %s: the pack %s is not a Qwen4-35B-A3B DFlash2 pack this module reads",
};

SPARK_DFLASH2_STAGE_EXPORT(q4df2, "qwen4-35b-dflash2", kQwen4_35bDflash2Cfg, qwen4_35b_dflash2)

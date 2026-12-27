#include "inference/kernels/dflash2_stage_common.h"

static const Dflash2Config kRaon1MiniDflash2Cfg = {
	.hidden = 2560u, .tap_hidden = 10240u, .mlp = 8192u, .layers = 5u,
	.taps = 5u, .heads = 20u, .kv_heads = 5u, .head_dim = 128u,
	.vocab = 259840u, .causal = false, .default_softcap_after = false,
	.default_output_multiplier = 1.0f, .default_softcap = 0.0f,
	.log_tag = "raon1 mini dflash2",
	.bad_pack_fmt = "lane %s: the pack %s is not a Raon-1-Mini DFlash2 pack this module reads",
};

SPARK_DFLASH2_STAGE_EXPORT(r1df2, "raon1-mini-dflash2", kRaon1MiniDflash2Cfg, raon1_mini_dflash2)

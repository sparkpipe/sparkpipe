#include "inference/kernels/dflash2_stage_common.h"

static const Dflash2Config kInkling2MiniDflash2Cfg =
{
	.hidden = 2304u, .mlp = 6912u, .layers = 5u, .taps = 4u, .heads = 32u, .kv_heads = 8u, .head_dim = 128u,
	.vocab = 201024u, .causal = false, .default_softcap_after = true,
	.default_output_multiplier = 1.0f, .default_softcap = 30.0f,
	.log_tag = "inkling2 mini dflash2",
	.bad_pack_fmt = "lane %s: the pack %s is not an Inkling-2-Mini DFlash2 pack this module reads",
};

SPARK_DFLASH2_STAGE_EXPORT(ink2df2, "inkling2-mini-dflash2", kInkling2MiniDflash2Cfg, inkling2_mini_dflash2)

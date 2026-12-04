#include "sparkpipe/spark_glm52_model.h"
#include "inference/kernels/dflash2_stage_common.h"

static const Dflash2Config kG53fDflash2Cfg =
{
	.hidden = 4096u, .mlp = SPARK_GLM52_MODEL_DENSE_INTERMEDIATE_DIMENSION, .layers = 5u, .taps = 5u,
	.heads = 32u, .kv_heads = 8u, .head_dim = 128u, .vocab = SPARK_GLM52_MODEL_OUTPUT_VOCAB_COUNT,
	.causal = false, .default_softcap_after = false,
	.default_output_multiplier = 1.0f, .default_softcap = 0.0f,
	.log_tag = "glm53 flash dflash2",
	.bad_pack_fmt = "lane %s: the pack %s is not a GLM-5.3-Flash DFlash2 pack this module reads",
};

SPARK_DFLASH2_STAGE_EXPORT(g53f, "glm53-flash-dflash2", kG53fDflash2Cfg, glm53_flash_dflash2)

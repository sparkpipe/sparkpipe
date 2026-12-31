#include "inference/kernels/dflash2_stage_common.h"

#if defined(SPARK_DFLASH2_GLM53_FLASH)
#include "sparkpipe/spark_glm52_model.h"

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

#elif defined(SPARK_DFLASH2_MUSE_SPARK)
static const Dflash2Config kMsDf2Cfg =
{
	.hidden = 8192u, .layers = 5u, .taps = 5u, .q_width = 8192u, .kv_width = 1024u, .vocab = 202048u,
	.causal = false, .default_softcap_after = false,
	.default_output_multiplier = 0.17677669529663687f, .default_softcap = 20.0f,
	.log_tag = "muse spark dflash2",
	.bad_pack_fmt = "lane %s: the pack %s is not a Muse Spark DFlash2 pack this module reads",
};

SPARK_DFLASH2_STAGE_EXPORT(msdf2, "muse-spark-dflash2", kMsDf2Cfg, muse_spark_dflash2)

#elif defined(SPARK_DFLASH2_QWEN4_35B)
static const Dflash2Config kQwen4_35bDflash2Cfg =
{
	.hidden = 2048u, .mlp = 3u * 2048u, .layers = 5u, .taps = 5u, .heads = 16u, .kv_heads = 2u, .head_dim = 128u,
	.vocab = 248320u, .causal = true, .default_softcap_after = false,
	.default_output_multiplier = 1.0f, .default_softcap = 0.0f,
	.log_tag = "qwen4 35b dflash2",
	.bad_pack_fmt = "lane %s: the pack %s is not a Qwen4-35B-A3B DFlash2 pack this module reads",
};

SPARK_DFLASH2_STAGE_EXPORT(q4df2, "qwen4-35b-dflash2", kQwen4_35bDflash2Cfg, qwen4_35b_dflash2)

#elif defined(SPARK_DFLASH2_INKLING2_MINI)
static const Dflash2Config kInkling2MiniDflash2Cfg =
{
	.hidden = 2304u, .mlp = 6912u, .layers = 5u, .taps = 4u, .heads = 32u, .kv_heads = 8u, .head_dim = 128u,
	.vocab = 201024u, .causal = false, .default_softcap_after = true,
	.default_output_multiplier = 1.0f, .default_softcap = 30.0f,
	.log_tag = "inkling2 mini dflash2",
	.bad_pack_fmt = "lane %s: the pack %s is not an Inkling-2-Mini DFlash2 pack this module reads",
};

SPARK_DFLASH2_STAGE_EXPORT(ink2df2, "inkling2-mini-dflash2", kInkling2MiniDflash2Cfg, inkling2_mini_dflash2)

#elif defined(SPARK_DFLASH2_RAON1_MINI)
static const Dflash2Config kRaon1MiniDflash2Cfg = {
	.hidden = 2560u, .tap_hidden = 10240u, .mlp = 8192u, .layers = 5u,
	.taps = 5u, .heads = 20u, .kv_heads = 5u, .head_dim = 128u,
	.vocab = 259840u, .causal = false, .default_softcap_after = false,
	.default_output_multiplier = 1.0f, .default_softcap = 0.0f,
	.log_tag = "raon1 mini dflash2",
	.bad_pack_fmt = "lane %s: the pack %s is not a Raon-1-Mini DFlash2 pack this module reads",
};

SPARK_DFLASH2_STAGE_EXPORT(r1df2, "raon1-mini-dflash2", kRaon1MiniDflash2Cfg, raon1_mini_dflash2)

#else
#error "SPARK_DFLASH2_* target macro required"
#endif

#include "sparkpipe/spark_hy4_tp16_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifdef HY4_FLASH
#define SPARK_HY4_SERVING_HIDDEN 3072u
#else
#define SPARK_HY4_SERVING_HIDDEN SPARK_HY4_TP16_STAGE_HIDDEN
#endif

#ifdef Hy4Tp16ServingCollectiveSequences
#define Hy4CollectiveSeqs Hy4Tp16ServingCollectiveSequences
#endif

static uint32_t Hy4CollectiveSeqs(uint32_t rows, uint32_t tp_degree)
{
	const uint32_t deg = tp_degree ? tp_degree : 1u;
	const uint32_t base = SparkStageCollectiveDoubleRows(rows, deg);
	const uint64_t ub = (uint64_t)SPARK_HY4_SERVING_HIDDEN * sizeof(uint16_t);
	const uint64_t raw = (uint64_t)rows * (((64u + deg - 1u) / deg) * SPARK_HY4_TP16_STAGE_KV_SLOT_BYTES + 16384u);
	const uint32_t idx = (uint32_t)((raw + ub - 1u) / ub);
	return idx > base ? idx : base;
}

#define HY4_SERVE(aid, mid, rev, prog, tag, codec, lay, ilay, gr) \
	SPARK_STAGE_KV_COMP_IDX_FN(Hy4Tp16ServingKvLayout, SPARK_STAGE_KV_REGION_LAYER_MAJOR, \
		(uint64_t)64u * SPARK_HY4_TP16_STAGE_KV_SLOT_BYTES, \
		SPARK_HY4_TP16_STAGE_LATENT + SPARK_HY4_TP16_STAGE_ROPE, lay, \
		SPARK_HY4_TP16_STAGE_LATENT, SPARK_HY4_TP16_STAGE_ROPE, \
		(uint64_t)64u * SPARK_HY4_TP16_STAGE_INDEX_SLOT_BYTES, \
		ilay, SPARK_HY4_TP16_STAGE_INDEX_DIM) \
	SPARK_STAGE_SERVING_STD_2K(aid, mid, rev, prog, HY4_TP16_CONTRACT_SHA256, tag, SparkHy4Tp16StageModel, \
		16u, lay, SPARK_HY4_SERVING_HIDDEN, codec, codec, gr, \
		64u, Hy4Tp16ServingKvLayout, Hy4CollectiveSeqs)

#ifdef HY4_FLASH
#ifdef HY4_FLASH_BF16
HY4_SERVE("hy4_flash_bf16-tp16", "tencent/Hy4-flash", "b2498eba6a1a3f9bbcab4190bc1313a3c7010c2f",
	"hy4_flash_bf16", "hy4_flash_bf16_tp16_stage", SPARK_WEIGHT_CODEC_BF16, 42u,
	24u, 16u * 4u)
#else
HY4_SERVE("hy4_flash_fp8-tp16", "tencent/Hy4-flash-FP8", "bd0e136e89a9ecd5ea17668cd89cf54fa127e795",
	"hy4_flash_fp8", "hy4_flash_fp8_tp16_stage", SPARK_WEIGHT_CODEC_FP8_E4M3, 42u,
	24u, 16u * 4u)
#endif
#elif defined(HY4_FP8)
HY4_SERVE("hy4_fp8-tp16", "tencent/Hy4-FP8", "d063b5853ecf56e0776266dab28305fc17a137cc",
	"hy4_fp8", "hy4_fp8_tp16_stage", SPARK_WEIGHT_CODEC_FP8_E4M3, SPARK_HY4_TP16_STAGE_LAYERS,
	SPARK_HY4_TP16_STAGE_INDEX_LAYERS, 16u)
#else
HY4_SERVE("hy4-tp16", "tencent/Hy4-preview-FP8", "hy4-tp16",
	"hy4", "hy4_tp16_stage", SPARK_WEIGHT_CODEC_FP8_E4M3, SPARK_HY4_TP16_STAGE_LAYERS,
	SPARK_HY4_TP16_STAGE_INDEX_LAYERS, 16u)
#endif
#undef HY4_SERVE
#undef Hy4CollectiveSeqs

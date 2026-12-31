#include "sparkpipe/spark_dsv41_flash_stage_model.h"
#include "sparkpipe/spark_stage_serving_adapter.h"

#ifdef SPARK_STAGE_LINK_MODEL
#include "dsv41_flash_stage.h"

const SparkStageRunnerModelInterface *SparkDsv41StageModel(void)
{
	return D41StageInterface();
}
#endif

static void Dsv41KvLayout(uint32_t tp_rank, uint32_t tp_degree, SparkStageKvConfiguration *kv)
{
	const uint32_t caches = SPARK_DSV41_FLASH_STAGE_RATIO2_CACHES + SPARK_DSV41_FLASH_STAGE_RATIO1_CACHES;
	const uint64_t r1 = (uint64_t)SPARK_DSV41_FLASH_STAGE_PAGE_TOKENS * SPARK_DSV41_FLASH_STAGE_SLOT_BYTES;
	SparkStageKvInitCompressed(kv, tp_rank, tp_degree, SPARK_STAGE_KV_REGION_LAYER_MAJOR, r1 / 2u,
		SPARK_DSV41_FLASH_STAGE_SLOT_BYTES / 2u, caches, 512u, 0u, 0u);
	SparkStageKvSetRegion2(kv, SPARK_STAGE_KV_REGION_LAYER_MAJOR, r1, SPARK_DSV41_FLASH_STAGE_RATIO1_CACHES);
	kv->capacity_request.index_key_layer_count = caches;
	kv->capacity_request.index_key_dimension = 128u;
	kv->capacity_request.index_key_bytes_per_scalar = (uint32_t)sizeof(uint16_t);
	SparkStageKvSetShard(kv, tp_degree == 16u ? SPARK_DSV41_FLASH_STAGE_KV_DEGREE : 1u,
		(tp_degree == 16u && SPARK_DSV41_FLASH_STAGE_KV_DEGREE == 16u) ? tp_rank : 0u,
		SPARK_DSV41_FLASH_STAGE_SHARD_GRAIN);
}

static uint32_t Dsv41CollectiveSeqs(uint32_t rows, uint32_t tp_degree)
{
	const uint64_t eng = ((uint64_t)rows * 6144u + SPARK_DSV41_FLASH_STAGE_HIDDEN - 1u) /
		SPARK_DSV41_FLASH_STAGE_HIDDEN;
	const uint64_t spl = 2u * (rows < SPARK_DSV41_FLASH_STAGE_ENGRAM_SPLIT_ROWS
		? rows : SPARK_DSV41_FLASH_STAGE_ENGRAM_SPLIT_ROWS);
	const uint64_t lnd = (tp_degree == 16u && SPARK_DSV41_FLASH_STAGE_KV_DEGREE == 16u)
		? SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(SPARK_DSV41_FLASH_STAGE_MAX_POSITIONS, 1u) : 0u;
	const uint64_t prt = (uint64_t)rows * SPARK_DSV41_FLASH_STAGE_ENGRAM_KV_PARTS;
	const uint64_t stp = SPARK_DSV41_FLASH_STAGE_OWN_ROWS_STEP;
	const uint64_t own = SPARK_DSV41_FLASH_STAGE_KV_DEGREE == 1u ? 2u * ((rows + stp - 1u) / stp) * stp : 0u;
	uint64_t cap = eng > prt ? eng : prt;
	if (spl > cap)
		cap = spl;
	if (own > cap)
		cap = own;
	if (lnd > cap)
		cap = lnd;
	return (uint32_t)cap + 1u;
}

SPARK_STAGE_SERVING_DEFINE(DSV41_FLASH_ADAPTER_ID, "deepseek-ai/DeepSeek-V4.1-Flash", DSV41_FLASH_ADAPTER_ID,
	"dsv41_flash", DSV41_FLASH_CONTRACT_SHA256, DSV41_FLASH_MODULE_TAG, SparkDsv41FlashStageModel,
	SPARK_DSV41_FLASH_STAGE_TP_DEGREE, 40u, SPARK_DSV41_FLASH_STAGE_HIDDEN, SPARK_WEIGHT_CODEC_FP8_E4M3,
	SPARK_WEIGHT_CODEC_MXFP4_E2M1, SPARK_DSV41_FLASH_STAGE_KV_DEGREE == 16u ? 2048u : SPARK_STAGE_SERVING_MAX_ROWS,
	SPARK_DSV41_FLASH_STAGE_VERIFY_ROWS,
	(SPARK_DSV41_FLASH_STAGE_KV_DEGREE > 1u ? 2u : 1u) * SPARK_DSV41_FLASH_STAGE_SHARD_GRAIN *
	SPARK_DSV41_FLASH_STAGE_KV_DEGREE, SPARK_STAGE_SERVING_SPEC_MAX, SPARK_DSV41_FLASH_STAGE_PAGE_TOKENS,
	1048576u, Dsv41KvLayout, Dsv41CollectiveSeqs)

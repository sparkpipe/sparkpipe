#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include "sparkpipe/spark_model_serving_adapter.h"
#include "sparkpipe/spark_axk2_tp16_stage_model.h"
#include "sparkpipe/spark_k3_stage_model.h"
#include "sparkpipe/spark_qwen38_27b_stage_model.h"

#define DSV41_FLASH_TP_DEGREE 16u
#include "sparkpipe/spark_dsv41_flash_stage_model.h"

static uint32_t axk2_collective_sequences_ref(uint32_t rows, uint32_t tp_degree) {
    uint32_t share;
    uint32_t dbl;
    if (tp_degree <= 1u) {
        return rows;
    }
    share = ((rows + tp_degree - 1u) / tp_degree) * tp_degree;
    dbl = 2u * rows + 1u;
    return share > dbl ? share : dbl;
}

static void test_serving_work_kind_and_flags(void) {
    const char *cited = "E28 E29";
    (void)cited;
    assert(SparkModelServingWorkKindUsesRows(0u) == 0u);
    assert(SparkModelServingWorkKindUsesRows(SPARK_MODEL_SERVING_WORK_KIND_PREFILL) == 1u);
    assert(SparkModelServingWorkKindUsesRows(SPARK_MODEL_SERVING_WORK_KIND_DECODE) == 1u);
    assert(SparkModelServingWorkKindUsesRows(SPARK_MODEL_SERVING_WORK_KIND_RELEASE) == 0u);
    assert(SparkModelServingWorkKindUsesRows(SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH) == 0u);
    assert(SparkModelServingWorkKindUsesRows(99u) == 0u);
    assert(SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION == 40u);
    assert((SPARK_MODEL_SERVING_SUBMISSION_KNOWN_FLAGS & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u);
    assert((SPARK_MODEL_SERVING_SUBMISSION_KNOWN_FLAGS & SPARK_MODEL_SERVING_SUBMISSION_FLAG_DEFER) != 0u);
    assert((SPARK_MODEL_SERVING_SUBMISSION_KNOWN_FLAGS & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u);
    assert((SPARK_MODEL_SERVING_LANE_KNOWN_FLAGS & SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN) != 0u);
    assert((SPARK_MODEL_SERVING_LANE_KNOWN_FLAGS & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u);
}

static void test_stage_module_geometry_and_landing(void) {
    const char *cited = "E28 E29";
    uint64_t axk2_page_bytes = (uint64_t)SPARK_AXK2_TP16_STAGE_PAGE_SLOTS * SPARK_AXK2_TP16_STAGE_KV_SLOT_BYTES;
    uint64_t axk2_idx_bytes = (uint64_t)SPARK_AXK2_TP16_STAGE_PAGE_SLOTS * SPARK_AXK2_TP16_STAGE_INDEX_SLOT_BYTES;
    (void)cited;
    assert(SPARK_AXK2_TP16_STAGE_TP_DEGREE == 16u);
    assert(axk2_page_bytes == 73728ULL && axk2_idx_bytes == 16384ULL);
    assert(axk2_collective_sequences_ref(7u, 1u) == 7u);
    assert(axk2_collective_sequences_ref(1u, 16u) == 16u);
    assert(axk2_collective_sequences_ref(16u, 16u) == 33u);
    assert(axk2_collective_sequences_ref(17u, 16u) == 35u);
    assert(SPARK_K3_RESIDUAL_BANK_BYTES_PER_ROW == 129024u);
    assert(SPARK_K3_SERVING_VERIFY_ROWS == 256u);
    assert(SPARK_QWEN38_27B_STAGE_KV_SLOT_BYTES == 4096u);
    assert(SPARK_QWEN38_27B_STAGE_VERIFY_ROWS == 256u);
    assert(SPARK_DSV41_FLASH_STAGE_KV_DEGREE == 16u);
    assert(SPARK_DSV41_FLASH_STAGE_ATTENTION_DEGREE == 16u);
    assert(SPARK_DSV41_FLASH_STAGE_ENGRAM_KV_PARTS == 1u);
    assert(SPARK_DSV41_FLASH_STAGE_OWN_ROWS_STEP == 128u);
    assert(SPARK_DSV41_FLASH_STAGE_LANDING_KEYS(256u, 2u) == 8u);
    assert(SPARK_DSV41_FLASH_STAGE_LANDING_KEYS(258u, 2u) == 16u);
    assert(SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(256u, 2u) == 1u);
    assert(SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(4096u, 2u) == 16u);
    assert(SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(25600u, 2u) == 100u);
}

int main(void) {
    test_serving_work_kind_and_flags();
    test_stage_module_geometry_and_landing();
    printf("test_sparkpipe_modules_unit: PASS\n");
    return 0;
}

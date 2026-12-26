#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include "sparkpipe/spark_model_serving_adapter.h"
#include "sparkpipe/spark_axk2_tp16_stage_model.h"
#include "sparkpipe/spark_k3_stage_model.h"
#include "sparkpipe/spark_qwen38_27b_stage_model.h"

#define DSV41_FLASH_TP_DEGREE 16u
#include "sparkpipe/spark_dsv41_flash_stage_model.h"

static int32_t proof_modules_serving_work_partition(uint64_t *checks) {
    const char *cited = "E28 E29";
    uint32_t kind;
    (void)cited;
    for (kind = 0u; kind <= 32u; ++kind) {
        uint32_t uses = SparkModelServingWorkKindUsesRows(kind);
        uint32_t is_row_work = (kind == 1u || kind == 2u) ? 1u : 0u;
        (*checks) += 1u;
        if (uses != is_row_work) {
            return 0;
        }
    }
    return 1;
}

static int32_t proof_modules_landing_monotonicity(uint64_t *checks) {
    const char *cited = "E28 E29";
    uint32_t step;
    uint32_t prev_keys = 0u;
    uint32_t prev_rows = 0u;
    (void)cited;
    for (step = 1u; step <= 64u; ++step) {
        uint32_t pos = step * 128u;
        uint32_t keys = SPARK_DSV41_FLASH_STAGE_LANDING_KEYS(pos, 2u);
        uint32_t rows = SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(pos, 2u);
        (*checks) += 1u;
        if (keys < prev_keys || rows < prev_rows || (keys % SPARK_DSV41_FLASH_STAGE_SHARD_GRAIN) != 0u) {
            return 0;
        }
        prev_keys = keys;
        prev_rows = rows;
    }
    return 1;
}

int main(void) {
    uint64_t checks = 0u;
    if (!proof_modules_serving_work_partition(&checks)) {
        return 1;
    }
    if (!proof_modules_landing_monotonicity(&checks)) {
        return 2;
    }
    printf("MODULES_FAMILY_E_PROVED checks=%" PRIu64 " E28 E29\n", checks);
    return 0;
}

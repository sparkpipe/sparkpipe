#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "sparkpipe/spark_kv_model_table.h"
#include "sparkpipe/spark_kv_page_store.h"

SparkStatus SparkKvCacheArenaInitialize(SparkKvCacheArena *arena, const SparkKvCacheConfiguration *cfg) {
    (void)arena;
    return cfg != 0 ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
}

SparkStatus SparkKvPageStoreInitialize(SparkKvPageStore *store, const SparkKvPageStoreConfiguration *cfg) {
    (void)store;
    return cfg != 0 ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
}

void SparkKvPageStoreDestroy(SparkKvPageStore *store) {
    (void)store;
}

SparkStatus SparkKvPageCacheInitialize(SparkKvPageCache *cache, const SparkKvPageCacheConfiguration *cfg) {
    (void)cache;
    return cfg != 0 ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
}

static SparkStatus copy_layer_probe(void *ctx, uint32_t dir, uintptr_t dev_addr, void *host_addr, uint64_t bytes) {
    uint64_t *total_bytes = (uint64_t *)ctx;
    if (dir == 0u || dev_addr == 0u || host_addr == 0 || bytes == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    *total_bytes += bytes;
    return SPARK_STATUS_OK;
}

static void init_valid_model_table(
    SparkKvModelTable *tbl,
    SparkKvPageCacheEntry *ent,
    SparkKvPageCacheSequence *seq,
    uint32_t *heads
) {
    memset(tbl, 0, sizeof(*tbl));
    tbl->abi_version = SPARK_KV_MODEL_TABLE_ABI_VERSION;
    tbl->descriptor_bytes = SPARK_KV_MODEL_TABLE_BYTES;
    tbl->capacity_request.abi_version = SPARK_KV_CACHE_ABI_VERSION;
    tbl->capacity_request.descriptor_bytes = SPARK_KV_CACHE_CAPACITY_REQUEST_DESCRIPTOR_BYTES;
    tbl->arena_configuration.abi_version = SPARK_KV_CACHE_ABI_VERSION;
    tbl->arena_configuration.descriptor_bytes = SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
    tbl->arena_configuration.logical_block_count = 8u;
    tbl->page_store_config.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
    tbl->page_store_config.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
    tbl->sequence_capacity = 4u;
    tbl->entry_capacity = 4u;
    tbl->hash_bucket_count = 8u;
    tbl->entries = ent;
    tbl->sequences = seq;
    tbl->hash_bucket_heads = heads;
    tbl->entry_indices_by_logical_page = heads;
}

static int32_t proof_cache_table_bounds(uint64_t *checks) {
    const char *cited = "E24 E25 E27";
    SparkKvPageCacheEntry ent;
    SparkKvPageCacheSequence seq;
    uint32_t heads = 0u;
    SparkKvModelTable tbl;
    uint32_t cap;
    (void)cited;
    memset(&ent, 0, sizeof(ent));
    memset(&seq, 0, sizeof(seq));
    init_valid_model_table(&tbl, &ent, &seq, &heads);
    for (cap = 1u; cap <= 16u; ++cap) {
        SparkStatus status;
        tbl.entry_capacity = cap;
        status = SparkKvModelTableValidate(&tbl);
        (*checks) += 1u;
        if ((cap <= 8u && status != SPARK_STATUS_OK) ||
            (cap > 8u && status != SPARK_STATUS_CAPACITY_EXCEEDED)) {
            return 0;
        }
    }
    return 1;
}

static int32_t proof_cache_layered_copy_bounds(uint64_t *checks) {
    const char *cited = "E24 E25 E27";
    uint8_t host_buf[256];
    SparkKvLayeredPageLayout layout;
    uint32_t page;
    (void)cited;
    memset(host_buf, 0, sizeof(host_buf));
    layout.device_base = (uintptr_t)0x10000u;
    layout.device_bytes = 4096u;
    layout.layer_stride_bytes = 512u;
    layout.layer_page_bytes = 64u;
    layout.layer_count = 3u;
    layout.page_count = 4u;
    for (page = 0u; page < 6u; ++page) {
        uint64_t copied = 0u;
        SparkStatus status = SparkKvPageStoreCopyLayered(
            &layout, SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST, page, host_buf, 192u, copy_layer_probe, &copied);
        (*checks) += 1u;
        if ((page < 4u && (status != SPARK_STATUS_OK || copied != 192u)) ||
            (page >= 4u && status != SPARK_STATUS_INVALID_ARGUMENT)) {
            return 0;
        }
    }
    return 1;
}

int main(void) {
    uint64_t checks = 0u;
    if (!proof_cache_table_bounds(&checks)) {
        return 1;
    }
    if (!proof_cache_layered_copy_bounds(&checks)) {
        return 2;
    }
    printf("CACHE_FAMILY_E_PROVED checks=%" PRIu64 " E24 E25 E27\n", checks);
    return 0;
}

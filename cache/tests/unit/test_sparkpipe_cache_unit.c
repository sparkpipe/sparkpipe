#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "sparkpipe/spark_kv_model_table.h"
#include "sparkpipe/spark_kv_page_store.h"

static SparkStatus g_arena_rc = SPARK_STATUS_OK;
static SparkStatus g_store_rc = SPARK_STATUS_OK;
static SparkStatus g_pcache_rc = SPARK_STATUS_OK;
static uint32_t g_store_destroy_calls = 0u;

SparkStatus SparkKvCacheArenaInitialize(SparkKvCacheArena *arena, const SparkKvCacheConfiguration *cfg) {
    if (arena == 0 || cfg == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    return g_arena_rc;
}

SparkStatus SparkKvPageStoreInitialize(SparkKvPageStore *store, const SparkKvPageStoreConfiguration *cfg) {
    if (store == 0 || cfg == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    return g_store_rc;
}

void SparkKvPageStoreDestroy(SparkKvPageStore *store) {
    if (store != 0) {
        g_store_destroy_calls += 1u;
    }
}

SparkStatus SparkKvPageCacheInitialize(SparkKvPageCache *cache, const SparkKvPageCacheConfiguration *cfg) {
    if (cache == 0 || cfg == 0 || cfg->abi_version != SPARK_KV_PAGE_CACHE_ABI_VERSION) {
        return SPARK_STATUS_ABI_MISMATCH;
    }
    return g_pcache_rc;
}

typedef struct CopyTrace {
    uint32_t calls;
    uint32_t fail_at;
    uintptr_t first_dev;
    uint64_t total_bytes;
} CopyTrace;

static SparkStatus trace_copy_cb(void *ctx, uint32_t dir, uintptr_t dev_addr, void *host_addr, uint64_t bytes) {
    CopyTrace *trace = (CopyTrace *)ctx;
    if (dir == 0u || host_addr == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (trace->calls == 0u) {
        trace->first_dev = dev_addr;
    }
    trace->calls += 1u;
    trace->total_bytes += bytes;
    if (trace->fail_at != 0u && trace->calls == trace->fail_at) {
        return SPARK_STATUS_IO_ERROR;
    }
    return SPARK_STATUS_OK;
}

static void fill_valid_table(
    SparkKvModelTable *tbl,
    SparkKvPageCacheEntry *ent,
    SparkKvPageCacheSequence *seq,
    uint32_t *buf
) {
    memset(tbl, 0, sizeof(*tbl));
    tbl->abi_version = SPARK_KV_MODEL_TABLE_ABI_VERSION;
    tbl->descriptor_bytes = SPARK_KV_MODEL_TABLE_BYTES;
    tbl->capacity_request.abi_version = SPARK_KV_CACHE_ABI_VERSION;
    tbl->capacity_request.descriptor_bytes = SPARK_KV_CACHE_CAPACITY_REQUEST_DESCRIPTOR_BYTES;
    tbl->arena_configuration.abi_version = SPARK_KV_CACHE_ABI_VERSION;
    tbl->arena_configuration.descriptor_bytes = SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
    tbl->arena_configuration.logical_block_count = 16u;
    tbl->page_store_config.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION;
    tbl->page_store_config.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
    tbl->sequence_capacity = 8u;
    tbl->entry_capacity = 16u;
    tbl->hash_bucket_count = 16u;
    tbl->entries = ent;
    tbl->sequences = seq;
    tbl->hash_bucket_heads = buf;
    tbl->entry_indices_by_logical_page = buf;
}

static void test_model_table_abi_and_capacity(void) {
    const char *cited = "E24 E25 E27";
    SparkKvPageCacheEntry ent;
    SparkKvPageCacheSequence seq;
    uint32_t buf[2] = {0u, 0u};
    SparkKvModelTable tbl;
    (void)cited;
    memset(&ent, 0, sizeof(ent));
    memset(&seq, 0, sizeof(seq));
    assert(SparkKvModelTableValidate(0) == SPARK_STATUS_ABI_MISMATCH);
    fill_valid_table(&tbl, &ent, &seq, buf);
    assert(SparkKvModelTableValidate(&tbl) == SPARK_STATUS_OK);
    tbl.abi_version = 99u;
    assert(SparkKvModelTableValidate(&tbl) == SPARK_STATUS_ABI_MISMATCH);
    fill_valid_table(&tbl, &ent, &seq, buf);
    tbl.descriptor_bytes -= 1u;
    assert(SparkKvModelTableValidate(&tbl) == SPARK_STATUS_ABI_MISMATCH);
    fill_valid_table(&tbl, &ent, &seq, buf);
    tbl.page_store_config.abi_version = 0u;
    assert(SparkKvModelTableValidate(&tbl) == SPARK_STATUS_ABI_MISMATCH);
    fill_valid_table(&tbl, &ent, &seq, buf);
    tbl.sequence_capacity = 0u;
    assert(SparkKvModelTableValidate(&tbl) == SPARK_STATUS_INVALID_ARGUMENT);
    fill_valid_table(&tbl, &ent, &seq, buf);
    tbl.entries = 0;
    assert(SparkKvModelTableValidate(&tbl) == SPARK_STATUS_INVALID_ARGUMENT);
    fill_valid_table(&tbl, &ent, &seq, buf);
    tbl.entry_capacity = 17u;
    assert(SparkKvModelTableValidate(&tbl) == SPARK_STATUS_CAPACITY_EXCEEDED);
}

static void test_backend_init_rollback(void) {
    const char *cited = "E24 E25 E27";
    SparkKvPageCacheEntry ent;
    SparkKvPageCacheSequence seq;
    uint32_t buf[2] = {0u, 0u};
    SparkKvModelTable tbl;
    SparkKvCacheArena arena;
    SparkKvPageCache pcache;
    SparkKvPageStore pstore;
    (void)cited;
    memset(&ent, 0, sizeof(ent));
    memset(&seq, 0, sizeof(seq));
    memset(&arena, 0, sizeof(arena));
    memset(&pcache, 0, sizeof(pcache));
    memset(&pstore, 0, sizeof(pstore));
    fill_valid_table(&tbl, &ent, &seq, buf);
    assert(SparkKvBackendInitialize(&tbl, 0, &pcache, &pstore) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(SparkKvBackendInitialize(&tbl, &arena, 0, &pstore) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(SparkKvBackendInitialize(&tbl, &arena, &pcache, 0) == SPARK_STATUS_INVALID_ARGUMENT);
    g_arena_rc = SPARK_STATUS_OK;
    g_store_rc = SPARK_STATUS_OK;
    g_pcache_rc = SPARK_STATUS_CAPACITY_EXCEEDED;
    g_store_destroy_calls = 0u;
    assert(SparkKvBackendInitialize(&tbl, &arena, &pcache, &pstore) == SPARK_STATUS_CAPACITY_EXCEEDED);
    assert(g_store_destroy_calls == 1u);
    g_pcache_rc = SPARK_STATUS_OK;
    assert(SparkKvBackendInitialize(&tbl, &arena, &pcache, &pstore) == SPARK_STATUS_OK);
    assert(g_store_destroy_calls == 1u);
}

static void test_layered_page_copy_guards(void) {
    const char *cited = "E24 E25 E27";
    uint8_t host_buf[256];
    SparkKvLayeredPageLayout layout;
    CopyTrace trace;
    (void)cited;
    memset(host_buf, 0, sizeof(host_buf));
    memset(&trace, 0, sizeof(trace));
    layout.device_base = (uintptr_t)0x20000u;
    layout.device_bytes = 1024u;
    layout.layer_stride_bytes = 256u;
    layout.layer_page_bytes = 64u;
    layout.layer_count = 3u;
    layout.page_count = 4u;
    assert(SparkKvPageStoreCopyLayered(0, 1u, 0u, host_buf, 192u, trace_copy_cb, &trace) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(SparkKvPageStoreCopyLayered(&layout, 0u, 0u, host_buf, 192u, trace_copy_cb, &trace) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(SparkKvPageStoreCopyLayered(&layout, 1u, 4u, host_buf, 192u, trace_copy_cb, &trace) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(SparkKvPageStoreCopyLayered(&layout, 1u, 0u, host_buf, 191u, trace_copy_cb, &trace) == SPARK_STATUS_CAPACITY_EXCEEDED);
    layout.layer_stride_bytes = 200u;
    assert(SparkKvPageStoreCopyLayered(&layout, 1u, 0u, host_buf, 192u, trace_copy_cb, &trace) == SPARK_STATUS_CAPACITY_EXCEEDED);
    layout.layer_stride_bytes = 256u;
    layout.device_bytes = 767u;
    assert(SparkKvPageStoreCopyLayered(&layout, 1u, 0u, host_buf, 192u, trace_copy_cb, &trace) == SPARK_STATUS_CAPACITY_EXCEEDED);
    layout.device_bytes = 768u;
    assert(SparkKvPageStoreCopyLayered(&layout, 2u, 2u, host_buf, 192u, trace_copy_cb, &trace) == SPARK_STATUS_OK);
    assert(trace.calls == 3u && trace.total_bytes == 192u && trace.first_dev == (uintptr_t)0x20080u);
    memset(&trace, 0, sizeof(trace));
    trace.fail_at = 2u;
    assert(SparkKvPageStoreCopyLayered(&layout, 1u, 1u, host_buf, 192u, trace_copy_cb, &trace) == SPARK_STATUS_IO_ERROR);
    assert(trace.calls == 2u);
}

int main(void) {
    test_model_table_abi_and_capacity();
    test_backend_init_rollback();
    test_layered_page_copy_guards();
    printf("test_sparkpipe_cache_unit: PASS\n");
    return 0;
}

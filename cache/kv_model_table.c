#include "sparkpipe/spark_kv_model_table.h"
#include "sparkpipe/spark_error_site.h"
#include <string.h>

static int32_t kv_table_abi_ok(const SparkKvModelTable *t)
{
    if (!t || t->abi_version != SPARK_KV_MODEL_TABLE_ABI_VERSION ||
        t->descriptor_bytes != SPARK_KV_MODEL_TABLE_BYTES)
        return 0;
    if (t->capacity_request.abi_version != SPARK_KV_CACHE_ABI_VERSION ||
        t->capacity_request.descriptor_bytes !=
            SPARK_KV_CACHE_CAPACITY_REQUEST_DESCRIPTOR_BYTES)
        return 0;
    if (t->arena_configuration.abi_version != SPARK_KV_CACHE_ABI_VERSION ||
        t->arena_configuration.descriptor_bytes !=
            SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES)
        return 0;
    return t->page_store_config.abi_version == SPARK_KV_PAGE_STORE_ABI_VERSION &&
        t->page_store_config.descriptor_bytes == SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES;
}

static int32_t kv_table_ptrs_ok(const SparkKvModelTable *t)
{
    if (!t->sequence_capacity || !t->entry_capacity || !t->hash_bucket_count)
        return 0;
    return t->entries && t->sequences && t->hash_bucket_heads &&
        t->entry_indices_by_logical_page;
}

SparkStatus SparkKvModelTableValidate(const SparkKvModelTable *t)
{
    if (!kv_table_abi_ok(t))
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    if (!kv_table_ptrs_ok(t))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (t->entry_capacity > t->arena_configuration.logical_block_count)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    return SPARK_STATUS_OK;
}

SparkStatus SparkKvBackendInitialize(const SparkKvModelTable *t,
    SparkKvCacheArena *arena, SparkKvPageCache *cache, SparkKvPageStore *store)
{
    SparkKvPageCacheConfiguration cfg = {0};
    SparkStatus st = SparkKvModelTableValidate(t);
    if (st != SPARK_STATUS_OK)
        return st;
    if (!arena || !cache || !store)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    st = SparkKvCacheArenaInitialize(arena, &t->arena_configuration);
    if (st != SPARK_STATUS_OK)
        return st;
    st = SparkKvPageStoreInitialize(store, &t->page_store_config);
    if (st != SPARK_STATUS_OK)
        return st;
    cfg.abi_version = SPARK_KV_PAGE_CACHE_ABI_VERSION;
    cfg.descriptor_bytes = SPARK_KV_PAGE_CACHE_CONFIGURATION_BYTES;
    cfg.sequence_capacity = t->sequence_capacity;
    cfg.entry_capacity = t->entry_capacity;
    cfg.hash_bucket_count = t->hash_bucket_count;
    cfg.kv_cache_arena = arena;
    cfg.page_store = store;
    cfg.entries = t->entries;
    cfg.sequences = t->sequences;
    cfg.hash_bucket_heads = t->hash_bucket_heads;
    cfg.entry_indices_by_logical_page = t->entry_indices_by_logical_page;
    st = SparkKvPageCacheInitialize(cache, &cfg);
    if (st != SPARK_STATUS_OK)
        SparkKvPageStoreDestroy(store);
    return st;
}

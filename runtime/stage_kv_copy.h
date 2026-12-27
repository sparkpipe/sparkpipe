#ifndef SPARKPIPE_STAGE_KV_COPY_H
#define SPARKPIPE_STAGE_KV_COPY_H

#include "stage_kv_types.h"

typedef struct KvRegionCopyReq {
	uint32_t direction;
	uint32_t region;
	uint64_t offset;
	uint64_t bytes;
	void *host_address;
} KvRegionCopyReq;

static uint32_t KvBindHostRange(const SparkStageKvBinding *binding, const void *host,
	uint64_t bytes, SparkDeviceRange *range)
{
	const SparkDeviceBuffer *const buffers[] = {
		&binding->staging, &binding->snapshot_page, &binding->restore_page
	};
	for ( uint32_t index = 0u; index < sizeof(buffers) / sizeof(buffers[0]); ++index ) {
		const uintptr_t base = (uintptr_t)buffers[index]->host;
		if ( base != 0u && (uintptr_t)host >= base && bytes <= buffers[index]->bytes &&
			(uintptr_t)host - base <= buffers[index]->bytes - bytes ) {
			range->buffer = buffers[index];
			range->offset = (uint64_t)((uintptr_t)host - base);
			return 1u;
		}
	}
	return 0u;
}

static SparkStatus KvBindCopyRegion(const SparkStageKvBinding *binding, const KvRegionCopyReq *req,
	SparkDeviceRange host)
{
	SparkDeviceRange device = KvBindPoolRange(binding, (uintptr_t)binding->region_base[req->region]);
	uint64_t piece = req->bytes;
	uint64_t step = 0u;
	uint32_t layers = 1u;
	SparkStatus status = SPARK_STATUS_OK;
	if ( binding->regions[req->region].layout == SPARK_STAGE_KV_REGION_PAGE_MAJOR ) {
		device.offset += req->offset;
	} else {
		layers = binding->regions[req->region].layer_count;
		piece = binding->regions[req->region].layer_page_bytes;
		step = binding->region_layer_stride_bytes[req->region];
		device.offset += req->offset / binding->region_packed_page_bytes[req->region] * piece;
	}
	for ( uint32_t layer = 0u; status == SPARK_STATUS_OK && layer < layers; ++layer ) {
		SparkDeviceRange at = device;
		SparkDeviceRange line = host;
		at.offset += layer * step;
		line.offset += layer * piece;
		status = req->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST
			? SparkDeviceCopy(binding->copy_queue, line, at, piece)
			: SparkDeviceCopy(binding->copy_queue, at, line, piece);
	}
	if ( status == SPARK_STATUS_OK )
		status = SparkDeviceQueueWait(binding->copy_queue, SPARK_DEVICE_WAIT_FOREVER);
	return KvBindDeviceStatus(binding->module_tag, status, "kv_page_copy");
}

static SparkStatus KvBindBounceRegion(SparkStageKvBinding *binding, const KvRegionCopyReq *req)
{
	const SparkDeviceRange bounce = { &binding->bounce, 0u };
	SparkStatus status;
	if ( req->bytes > binding->bounce.bytes || pthread_mutex_lock(&binding->bounce_mutex) != 0 )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( req->direction == SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE )
		memcpy(binding->bounce.host, req->host_address, (size_t)req->bytes);
	status = KvBindCopyRegion(binding, req, bounce);
	if ( status == SPARK_STATUS_OK && req->direction == SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST )
		memcpy(req->host_address, binding->bounce.host, (size_t)req->bytes);
	(void)pthread_mutex_unlock(&binding->bounce_mutex);
	SPARK_RETURN(status);
}

static uint32_t KvPageCopyBadLayout(const SparkStageKvBinding *binding, uint32_t region,
	uint64_t offset, uint64_t span, uint64_t bytes)
{
	const uint64_t packed = binding->region_packed_page_bytes[region];
	if ( binding->regions[region].layout == SPARK_STAGE_KV_REGION_PAGE_MAJOR )
		return bytes > span - offset ? 1u : 0u;
	return offset % packed != 0u || bytes != packed ? 1u : 0u;
}

static SparkStatus KvBindPageCopy(void *context, uint32_t direction, uintptr_t device_address,
	void *host_address, uint64_t bytes)
{
	SparkStageKvBinding *binding = (SparkStageKvBinding *)context;
	SparkDeviceRange host;
	if ( binding == 0 || device_address == 0u || host_address == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( direction != SPARK_KV_PAGE_STORE_COPY_DEVICE_TO_HOST &&
		direction != SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t region = 0u; region < binding->region_count; ++region ) {
		const uintptr_t base = (uintptr_t)binding->region_base[region];
		const uint64_t packed = binding->region_packed_page_bytes[region];
		const uint64_t span = ((uint64_t)binding->physical_page_count + binding->shared_page_count) * packed;
		if ( device_address < base || device_address - base >= span )
			continue;
		const uint64_t offset = device_address - base;
		if ( KvPageCopyBadLayout(binding, region, offset, span, bytes) != 0u )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ( bytes == 0u )
			return SPARK_STATUS_OK;
		const KvRegionCopyReq req = { direction, region, offset, bytes, host_address };
		if ( KvBindHostRange(binding, host_address, bytes, &host) != 0u )
			return KvBindCopyRegion(binding, &req, host);
		return KvBindBounceRegion(binding, &req);
	}
	SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

static uint32_t KvBindHostTablesValid(const SparkStageKvBinding *b)
{
	const void *const ptrs[] = {
		b->blocks, b->resident_slot_logical_block_indices, b->entries, b->sequences,
		b->hash_bucket_heads, b->entry_indices_by_logical_page, b->lanes, b->logical_pages,
		b->page_table_shadow, b->lane_bound, b->lane_sequence_ids, b->lane_next_positions,
		b->continuity_touched_scratch, b->write_jobs_scratch, b->restore_jobs_scratch
	};
	return KvAllNonNull(ptrs, 15u);
}

static SparkStatus KvBindAllocHost(SparkStageKvBinding *binding, uint64_t lane_entries)
{
	const uint32_t lpages = binding->logical_page_count;
	const uint32_t cap = binding->resident_sequence_capacity;
	binding->blocks = kv_bind_alloc_zero(lpages, sizeof(*binding->blocks));
	binding->resident_slot_logical_block_indices = kv_bind_alloc_zero(binding->physical_page_count, sizeof(uint32_t));
	binding->entries = kv_bind_alloc_zero(lpages, sizeof(*binding->entries));
	binding->sequences = kv_bind_alloc_zero(cap, sizeof(*binding->sequences));
	binding->hash_bucket_heads = kv_bind_alloc_zero(lpages, sizeof(uint32_t));
	binding->entry_indices_by_logical_page = kv_bind_alloc_zero(lpages, sizeof(uint32_t));
	binding->lanes = kv_bind_alloc_zero(cap, sizeof(*binding->lanes));
	binding->logical_pages = kv_bind_alloc_zero((size_t)lane_entries, sizeof(uint32_t));
	binding->page_table_shadow = kv_bind_alloc_bytes((size_t)lane_entries * sizeof(uint32_t));
	binding->lane_bound = kv_bind_alloc_zero(cap, sizeof(*binding->lane_bound));
	binding->lane_sequence_ids = kv_bind_alloc_zero(cap, sizeof(*binding->lane_sequence_ids));
	binding->lane_next_positions = kv_bind_alloc_zero(cap, sizeof(*binding->lane_next_positions));
	binding->continuity_touched_scratch = kv_bind_alloc_zero(cap, 1u);
	binding->write_jobs_scratch = kv_bind_alloc_zero(cap, sizeof(SparkStageKvStateJob));
	binding->restore_jobs_scratch = kv_bind_alloc_zero(cap, sizeof(SparkStageKvStateJob));
	if ( KvBindHostTablesValid(binding) == 0u )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( KvBindPin(binding, &binding->physical_page_buffer, lane_entries * sizeof(uint32_t)) != SPARK_STATUS_OK ||
		KvBindPin(binding, &binding->staging, binding->page_bytes) != SPARK_STATUS_OK ||
		KvBindPin(binding, &binding->bounce, binding->page_bytes) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	binding->physical_pages = (uint32_t *)binding->physical_page_buffer.host;
	if ( pthread_mutex_init(&binding->bounce_mutex, 0) != 0 )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	binding->bounce_initialized = 1u;
	memset(binding->page_table_shadow, 0xff, (size_t)lane_entries * sizeof(uint32_t));
	for ( uint32_t index = 0u; index < cap; ++index ) {
		atomic_init(&binding->lane_bound[index], 0u);
		atomic_init(&binding->lane_sequence_ids[index], 0u);
		atomic_init(&binding->lane_next_positions[index], 0u);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus KvBindStateBudget(SparkStageKvBinding *binding,
	const SparkStageKvConfiguration *configuration, uint64_t spill_pages)
{
	const uint64_t lane_bytes = configuration->recurrent.lane_bytes;
	if ( lane_bytes == 0u ) {
		binding->page_store_backing_bytes = configuration->backing_maximum_bytes > binding->page_bytes
			? configuration->backing_maximum_bytes : binding->page_bytes;
		return SPARK_STATUS_OK;
	}
	uint64_t kv_cap = spill_pages * binding->page_bytes;
	if ( kv_cap < binding->page_bytes )
		kv_cap = binding->page_bytes;
	const uint64_t minimum = 2u * (uint64_t)configuration->resident_sequence_capacity + 2u;
	uint64_t slots = configuration->recurrent.memory_bytes / lane_bytes;
	if ( slots > configuration->logical_page_count )
		slots = configuration->logical_page_count;
	if ( slots < minimum ) {
		fprintf(stderr, "%s kv binding refused: recurrent checkpoints of %" PRIu64 " bytes live in memory "
			"and need %" PRIu64 " slots (two per resident lane and two in flight); "
			"state_memory_bytes %" PRIu64 " holds %" PRIu64 "\n",
			configuration->module_tag, lane_bytes, minimum,
			configuration->recurrent.memory_bytes, slots);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	binding->page_store_backing_bytes = kv_cap;
	binding->state_slot_count = (uint32_t)slots;
	return SPARK_STATUS_OK;
}

static SparkStatus KvBindRegionGeometry(SparkStageKvBinding *binding,
	const SparkStageKvConfiguration *configuration, uint32_t shards)
{
	binding->page_bytes = 0u;
	for ( uint32_t region = 0u; region < configuration->region_count; ++region ) {
		const SparkStageKvRegion *declared = &configuration->regions[region];
		const uint32_t layout_ok = declared->layout == SPARK_STAGE_KV_REGION_PAGE_MAJOR ||
			declared->layout == SPARK_STAGE_KV_REGION_LAYER_MAJOR ? 1u : 0u;
		if ( layout_ok == 0u || declared->layer_count == 0u || declared->layer_page_bytes == 0u )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ( declared->layer_page_bytes % shards != 0u ||
			declared->layer_page_bytes > UINT64_MAX / declared->layer_count )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		const uint64_t layer_page = declared->layer_page_bytes / shards;
		const uint64_t packed = layer_page * declared->layer_count;
		if ( packed > UINT64_MAX / configuration->physical_page_count ||
			packed > UINT64_MAX - binding->page_bytes )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		binding->regions[region] = *declared;
		binding->regions[region].layer_page_bytes = layer_page;
		binding->region_packed_page_bytes[region] = packed;
		binding->region_layer_stride_bytes[region] = declared->layout == SPARK_STAGE_KV_REGION_PAGE_MAJOR
			? layer_page : (uint64_t)configuration->physical_page_count * layer_page;
		binding->page_bytes += packed;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus KvBindGeometry(SparkStageKvBinding *binding, const SparkStageKvConfiguration *cfg)
{
	binding->pages_per_sequence = (cfg->max_sequence_positions + cfg->block_token_count - 1u) / cfg->block_token_count;
	if ( binding->pages_per_sequence == 0u || cfg->resident_sequence_capacity > UINT32_MAX / binding->pages_per_sequence )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( cfg->resident_sequence_capacity > SPARK_STAGE_KV_RESTORE_SLOTS ) {
		fprintf(stderr, "%s kv binding refused: %u resident lanes exceed the %u restore slots a wave needs "
			"to restore every lane at once\n", cfg->module_tag,
			cfg->resident_sequence_capacity, SPARK_STAGE_KV_RESTORE_SLOTS);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( cfg->physical_page_count < binding->pages_per_sequence ||
		cfg->logical_page_count < cfg->resident_sequence_capacity * binding->pages_per_sequence ||
		cfg->logical_page_count < cfg->physical_page_count ) {
		fprintf(stderr, "%s kv binding refused: physical pages %u must hold one lane's %u pages and logical "
			"pages %u must cover %u lanes x %u pages and be >= physical\n",
			cfg->module_tag, cfg->physical_page_count, binding->pages_per_sequence,
			cfg->logical_page_count, cfg->resident_sequence_capacity, binding->pages_per_sequence);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ( cfg->max_input_row_count > SPARK_KV_PAGE_CACHE_MAX_MUTABLE_PAGES * cfg->block_token_count ) {
		fprintf(stderr, "%s kv binding refused: %u input rows exceed one lane transaction (%u pages of %u tokens)\n",
			cfg->module_tag, cfg->max_input_row_count, SPARK_KV_PAGE_CACHE_MAX_MUTABLE_PAGES, cfg->block_token_count);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	const uint32_t shards = SparkStageKvIsSharded(cfg) != 0u ? cfg->context_shard.degree : 1u;
	if ( shards > 1u && (SparkKvShardValid(cfg->context_shard, cfg->block_token_count) == 0u ||
		cfg->arena_head_dim % shards != 0u) ) {
		fprintf(stderr, "%s kv binding refused: context shard degree %u rank %u grain %u cannot split "
			"%u-token pages (arena head %u)\n", cfg->module_tag, cfg->context_shard.degree,
			cfg->context_shard.rank, cfg->context_shard.grain, cfg->block_token_count, cfg->arena_head_dim);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const SparkStatus st = KvBindRegionGeometry(binding, cfg, shards);
	if ( st != SPARK_STATUS_OK )
		return st;
	const uint64_t missing = (uint64_t)(cfg->logical_page_count - binding->pages_per_sequence);
	const uint32_t in_flight = cfg->logical_page_count < 2u ? cfg->logical_page_count : 2u;
	if ( missing != 0u && (cfg->backing_maximum_bytes == 0u ||
		missing + in_flight > cfg->backing_maximum_bytes / binding->page_bytes) ) {
		fprintf(stderr, "%s kv binding refused: %" PRIu64 " spill pages (logical pages beyond the %u of one "
			"sequence the pool minimum keeps resident) and %u in flight of %" PRIu64 " bytes need backing, "
			"%" PRIu64 " bytes configured\n", cfg->module_tag, missing, binding->pages_per_sequence,
			in_flight, binding->page_bytes, cfg->backing_maximum_bytes);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return KvBindStateBudget(binding, cfg, missing + in_flight);
}

static SparkStatus KvBindPark(KV_PARK_PARAMS)
{
	SparkStageKvBinding *binding = (SparkStageKvBinding *)context;
	const SparkStatus status = SparkKvPageStoreWriteback(&binding->page_store, logical_page_index,
		physical_page_index, generation, key_device_address, key_bytes, value_device_address, value_bytes);
	if ( status == SPARK_STATUS_OK && binding->sync_initialized != 0u &&
		SparkKvPageCacheSaveParked(&binding->page_cache, logical_page_index) != 0u )
		(void)pthread_cond_signal(&binding->save_ready);
	return status;
}

static void KvBindFillTable(SparkStageKvBinding *binding,
	const SparkStageKvConfiguration *configuration, SparkKvModelTable *table)
{
	const uint32_t shard_deg = SparkStageKvIsSharded(configuration) != 0u
		? configuration->context_shard.degree : 1u;
	memset(table, 0, sizeof(*table));
	table->abi_version = SPARK_KV_MODEL_TABLE_ABI_VERSION;
	table->descriptor_bytes = SPARK_KV_MODEL_TABLE_BYTES;
	table->capacity_request = configuration->capacity_request;
	table->arena_configuration = (SparkKvCacheConfiguration){
		.abi_version = SPARK_KV_CACHE_ABI_VERSION,
		.descriptor_bytes = SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES,
		.logical_block_count = binding->logical_page_count, .block_token_count = binding->block_token_count,
		.resident_block_capacity = binding->physical_page_count, .layer_count = binding->regions[0].layer_count,
		.kv_head_count = configuration->arena_kv_head_count,
		.head_dim = configuration->arena_head_dim / shard_deg,
		.bytes_per_scalar = configuration->arena_bytes_per_scalar,
		.key_device_base = binding->region_base[0],
		.key_block_stride_bytes = binding->region_packed_page_bytes[0],
		.blocks = binding->blocks,
		.resident_slot_logical_block_indices = binding->resident_slot_logical_block_indices,
		.evict_function = KvBindPark, .evict_context = binding
	};
	if ( binding->region_count > 1u ) {
		table->arena_configuration.value_device_base = binding->region_base[1];
		table->arena_configuration.value_block_stride_bytes = binding->region_packed_page_bytes[1];
	}
	table->page_store_config = (SparkKvPageStoreConfiguration){
		.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION,
		.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES,
		.flags = SPARK_KV_PAGE_STORE_FLAG_ANONYMOUS, .logical_page_capacity = binding->logical_page_count,
		.transfer_capacity = binding->logical_page_count < 2u ? binding->logical_page_count : 2u,
		.page_bytes = binding->page_bytes, .backing_path = configuration->backing_directory,
		.maximum_backing_bytes = binding->page_store_backing_bytes, .staging_address = binding->staging.host,
		.staging_bytes = binding->page_bytes, .copy_function = KvBindPageCopy, .copy_context = binding
	};
	table->sequence_capacity = binding->resident_sequence_capacity;
	table->entry_capacity = binding->logical_page_count;
	table->hash_bucket_count = binding->logical_page_count;
	table->entries = binding->entries;
	table->sequences = binding->sequences;
	table->hash_bucket_heads = binding->hash_bucket_heads;
	table->entry_indices_by_logical_page = binding->entry_indices_by_logical_page;
}

static SparkStatus KvBindAttachCopier(SparkStageKvBinding *binding)
{
	SparkKvDeviceCopyConfiguration copy = {
		.module_tag = binding->module_tag, .queue = binding->copy_queue, .arena = &binding->arena,
		.physical_page_count = binding->physical_page_count + binding->shared_page_count,
		.region_count = binding->region_count,
		.pending_capacity = 2u * binding->resident_sequence_capacity
	};
	for ( uint32_t region = 0u; region < binding->region_count; ++region ) {
		copy.regions[region] = (SparkKvDeviceCopyRegion){
			.layout = binding->regions[region].layout == SPARK_STAGE_KV_REGION_PAGE_MAJOR
				? SPARK_KV_DEVICE_COPY_PAGE_MAJOR : SPARK_KV_DEVICE_COPY_LAYER_MAJOR,
			.layer_count = binding->regions[region].layer_count,
			.base = KvBindPoolRange(binding, (uintptr_t)binding->region_base[region]),
			.layer_page_bytes = binding->regions[region].layer_page_bytes,
			.layer_stride_bytes = binding->region_layer_stride_bytes[region]
		};
	}
	const SparkStatus status = SparkKvDeviceCopierInitialize(&binding->copier, &copy);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	binding->copier_initialized = 1u;
	SparkKvPageCacheDeviceCopy hook = {
		.copy_page = SparkKvDeviceCopierCopyPage, .retire_copies = SparkKvDeviceCopierRetire,
		.destination_pins = SparkKvDeviceCopierDestinationPins,
		.defer_free = SparkKvDeviceCopierDeferFree, .context = &binding->copier
	};
	return SparkKvPageCacheAttachDeviceCopy(&binding->page_cache, &hook);
}

static SparkStatus KvBindAllocCompletions(SparkStageKvBinding *binding)
{
	const uint32_t lanes = binding->resident_sequence_capacity;
	binding->completion_records = kv_bind_alloc_zero(binding->pipeline_slot_count,
		sizeof(*binding->completion_records));
	binding->completion_queue = kv_bind_alloc_zero(binding->pipeline_slot_count, sizeof(uint32_t));
	if ( binding->completion_records == 0 || binding->completion_queue == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t slot = 0u; slot < binding->pipeline_slot_count; ++slot ) {
		SparkStageKvBindingCompletionRecord *rec = &binding->completion_records[slot];
		rec->resident_slots = kv_bind_alloc_zero(lanes, sizeof(uint32_t));
		rec->bound = kv_bind_alloc_zero(lanes, sizeof(uint8_t));
		rec->sequence_ids = kv_bind_alloc_zero(lanes, sizeof(uint64_t));
		rec->next_positions = kv_bind_alloc_zero(lanes, sizeof(uint64_t));
		if ( rec->resident_slots == 0 || rec->bound == 0 ||
			rec->sequence_ids == 0 || rec->next_positions == 0 )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static void KvBindFreeCompletions(SparkStageKvBinding *binding)
{
	if ( binding->completion_records != 0 ) {
		for ( uint32_t slot = 0u; slot < binding->pipeline_slot_count; ++slot ) {
			kv_bind_free_ptr(binding->completion_records[slot].resident_slots);
			kv_bind_free_ptr(binding->completion_records[slot].bound);
			kv_bind_free_ptr(binding->completion_records[slot].sequence_ids);
			kv_bind_free_ptr(binding->completion_records[slot].next_positions);
		}
	}
	kv_bind_free_ptr(binding->completion_records);
	kv_bind_free_ptr(binding->completion_queue);
	binding->completion_records = 0;
	binding->completion_queue = 0;
}

static SparkStatus KvBindOpenCopyQueue(SparkStageKvBinding *binding, uint64_t lane_entries)
{
	SparkStatus status = SparkDeviceQueueCreate(&binding->copy_queue, binding->module_tag);
	if ( status == SPARK_STATUS_OK )
		status = SparkDeviceFill(binding->copy_queue,
			KvBindPoolRange(binding, (uintptr_t)binding->page_table), 0xffu,
			lane_entries * sizeof(uint32_t));
	if ( status == SPARK_STATUS_OK )
		status = SparkDeviceQueueWait(binding->copy_queue, SPARK_DEVICE_WAIT_FOREVER);
	return KvBindDeviceStatus(binding->module_tag, status, "kv_copy_queue");
}

#endif

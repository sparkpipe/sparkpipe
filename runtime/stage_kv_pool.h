#ifndef SPARKPIPE_STAGE_KV_POOL_H
#define SPARKPIPE_STAGE_KV_POOL_H

#include "stage_kv_restore.h"

static uint32_t KvPoolSlotBefore(SparkStageKvPoolSlot a, SparkStageKvPoolSlot b)
{
	if ( a.need != b.need )
		return a.need < b.need ;
	return a.offset < b.offset ;
}

static void KvOrderPoolSlots(SparkStageKvPoolSlot *slots, uint32_t count)
{
	for ( uint32_t gap = count / 2u; gap > 0u; gap /= 2u ) {
		for ( uint32_t i = gap; i < count; ++i ) {
			const SparkStageKvPoolSlot cur = slots[i];
			uint32_t j = i;
			while ( j >= gap && KvPoolSlotBefore(cur, slots[j - gap]) ) {
				slots[j] = slots[j - gap];
				j -= gap;
			}
			slots[j] = cur;
		}
	}
}

static uint32_t KvPoolSlotNeed(const SparkStageKvBinding *binding, uint32_t region,
	uint64_t local, uint64_t chunk)
{
	if ( binding->regions[region].layout == SPARK_STAGE_KV_REGION_PAGE_MAJOR )
		return (uint32_t)(local / binding->region_packed_page_bytes[region]) + 1u;
	uint64_t layer_page = binding->regions[region].layer_page_bytes,
		layer_span = binding->region_layer_stride_bytes[region], layer = local / layer_span;
	if ( local + chunk > (layer + 1u) * layer_span && layer + 1u < binding->regions[region].layer_count )
		return 1u;
	return (uint32_t)((local - layer * layer_span) / layer_page) + 1u;
}

static void KvBindLogCapacity(const SparkStageKvBinding *binding, const char *event)
{
	fprintf(stderr, "%s kv capacity pages=%u/%u tokens=%" PRIu64 " margin_bytes=%" PRIu64 " "
		"event=%s resident_tokens=%" PRIu64 " chunks=%u/%u\n",
		binding->module_tag, binding->arena.resident_block_capacity, binding->physical_page_count,
		(uint64_t)binding->physical_page_count * binding->block_token_count,
		binding->kv_margin_bytes, event,
		(uint64_t)binding->arena.resident_block_capacity * binding->block_token_count,
		binding->kv_pool.mapped_count, binding->kv_pool.chunk_capacity);
}

static uint32_t KvBindPoolPageLimit(const SparkStageKvBinding *binding, uint32_t chunks)
{
	if ( chunks >= binding->kv_pool.chunk_capacity )
		return binding->physical_page_count;
	uint32_t need = binding->kv_pool_chunk_need[chunks];
	return !need ? 0u : need - 1u;
}

static uint32_t KvBindPoolChunksFor(const SparkStageKvBinding *binding, uint32_t pages)
{
	uint32_t chunks = 0u;
	while ( chunks < binding->kv_pool.chunk_capacity && binding->kv_pool_chunk_need[chunks] <= pages )
		chunks++;
	return chunks;
}

static uint64_t KvBindRegionOffsets(const SparkStageKvBinding *binding, uint64_t lane_entries,
	uint64_t alignment, uint64_t region_offsets[SPARK_STAGE_KV_MAX_REGIONS],
	uint64_t spans[SPARK_STAGE_KV_MAX_REGIONS])
{
	uint64_t cursor = KvAlignTo(lane_entries * sizeof(uint32_t), alignment);
	for ( uint32_t region = 0u; region < binding->region_count; ++region ) {
		region_offsets[region] = cursor;
		spans[region] = KvAlignTo((uint64_t)binding->physical_page_count *
			binding->region_packed_page_bytes[region], alignment);
		cursor += spans[region];
	}
	return cursor;
}

uint32_t SparkStageKvPoolMinimumChunks(uint32_t minimum, uint32_t chunks, uint32_t device_properties)
{
	return (device_properties & SPARK_DEVICE_PROPERTY_NO_PAGE_FALLBACK) ? chunks : minimum;
}

static uint32_t KvPoolMinimum(uint32_t minimum, uint32_t chunks)
{
	const SparkDeviceProperties *props = SparkDeviceGetProperties();
	return SparkStageKvPoolMinimumChunks(minimum, chunks, props ? props->properties : 0u);
}

static uint32_t KvPoolTargetChunks(void)
{
	const SparkDeviceProperties *props = SparkDeviceGetProperties();
	uint32_t no_fb = props && (props->properties & SPARK_DEVICE_PROPERTY_NO_PAGE_FALLBACK);
	return no_fb ? SPARK_STAGE_KV_POOL_STATIC_TARGET_CHUNKS : SPARK_STAGE_KV_POOL_TARGET_CHUNKS;
}

static uint32_t KvSortPoolSlots(SparkStageKvBinding *binding, SparkStageKvPoolSlot *slots,
	uint32_t count, uint64_t *offsets)
{
	uint32_t minimum = 0u;
	KvOrderPoolSlots(slots, count);
	for ( uint32_t index = 0u; index < count; ++index ) {
		offsets[index] = slots[index].offset;
		binding->kv_pool_chunk_need[index] = slots[index].need;
		if ( slots[index].need <= binding->pages_per_sequence )
			minimum = index + 1u;
	}
	return KvPoolMinimum(minimum, count);
}

static void KvFillPlainSlots(const SparkStageKvBinding *binding, SparkStageKvPoolSlot *slots,
	uint32_t count, uint64_t chunk, const uint64_t region_offsets[SPARK_STAGE_KV_MAX_REGIONS])
{
	for ( uint32_t i = 0u; i < count; ++i ) {
		slots[i].offset = (uint64_t)i * chunk;
		for ( uint32_t r = 0u; slots[i].offset >= region_offsets[0] && r < binding->region_count; ++r ) {
			uint64_t span = (uint64_t)binding->physical_page_count * binding->region_packed_page_bytes[r];
			if ( slots[i].offset >= region_offsets[r] && slots[i].offset < region_offsets[r] + span )
				slots[i].need = KvPoolSlotNeed(binding, r, slots[i].offset - region_offsets[r], chunk);
		}
	}
}

static SparkStatus kv_pool_layout_init(SparkStageKvBinding *binding, uint64_t lane_entries,
	SparkWeightdKvPoolRequest *request, uint64_t region_offsets[SPARK_STAGE_KV_MAX_REGIONS],
	uint64_t **offsets_out)
{
	uint64_t granularity = 0u, spans[SPARK_STAGE_KV_MAX_REGIONS];
	SparkStatus status = SparkWeightdKvPoolGranularity(&granularity);
	if ( status )
		SPARK_RETURN(status);
	uint64_t raw = lane_entries * sizeof(uint32_t);
	for ( uint32_t r = 0u; r < binding->region_count; ++r )
		raw += (uint64_t)binding->physical_page_count * binding->region_packed_page_bytes[r];
	uint64_t target_chunks = KvPoolTargetChunks();
	uint64_t chunk = granularity * ((raw + granularity * target_chunks - 1u) / (granularity * target_chunks));
	if ( !chunk )
		chunk = granularity;
	uint64_t cursor = KvBindRegionOffsets(binding, lane_entries, chunk, region_offsets, spans);
	if ( cursor / chunk > SPARK_WEIGHTD_KV_POOL_CHUNKS_MAX ) {
		fprintf(stderr, "%s kv binding refused: the KV pool needs %" PRIu64 " chunks of %" PRIu64 " bytes, "
			"weightd carries %u\n", binding->module_tag, cursor / chunk, chunk, SPARK_WEIGHTD_KV_POOL_CHUNKS_MAX);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	uint32_t count = (uint32_t)(cursor / chunk);
	SparkStageKvPoolSlot *slots = calloc(count, sizeof(*slots));
	uint64_t *offsets = malloc((size_t)count * sizeof(uint64_t));
	binding->kv_pool_chunk_need = malloc((size_t)count * sizeof(uint32_t));
	if ( !slots || !offsets || !binding->kv_pool_chunk_need ) {
		free(slots);
		free(offsets);
		free(binding->kv_pool_chunk_need);
		binding->kv_pool_chunk_need = 0;
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	KvFillPlainSlots(binding, slots, count, chunk, region_offsets);
	uint32_t minimum = KvSortPoolSlots(binding, slots, count, offsets);
	free(slots);
	binding->kv_pool_minimum_chunks = minimum;
	request->device_bytes = (uint64_t)count * chunk;
	request->minimum_bytes = (uint64_t)minimum * chunk;
	request->chunk_bytes = chunk;
	*offsets_out = offsets;
	return SPARK_STATUS_OK;
}

static uint64_t KvGcd(uint64_t left, uint64_t right)
{
	while ( right ) {
		uint64_t rest = left % right;
		left = right;
		right = rest;
	}
	return left;
}

static uint64_t KvSharedAlignment(const SparkStageKvBinding *binding, uint64_t granularity)
{
	uint64_t alignment = 1u;
	for ( uint32_t region = 0u; region < binding->region_count; ++region ) {
		uint64_t bytes = binding->regions[region].layout == SPARK_STAGE_KV_REGION_PAGE_MAJOR
			? binding->region_packed_page_bytes[region] : binding->regions[region].layer_page_bytes;
		uint64_t need = granularity / KvGcd(granularity, bytes);
		alignment = alignment / KvGcd(alignment, need) * need;
		if ( alignment > SPARK_KV_SHARED_INDEX_SLOTS_MAX )
			return 0u;
	}
	return alignment;
}

static SparkStatus KvBindAttachShared(SparkStageKvBinding *binding, const SparkStageKvConfiguration *cfg)
{
	SparkWeightdKvSharedRequest request;
	SparkSha256Context context;
	uint64_t granularity = 0u;
	if ( binding->recurrent.lane_bytes ) {
		fprintf(stderr, "%s kv shared prefix off: recurrent state lives in this engine's state store\n",
			binding->module_tag);
		return SPARK_STATUS_OK;
	}
	SparkStatus status = SparkWeightdKvPoolGranularity(&granularity);
	if ( !status )
		status = KvBindLayout(binding, cfg);
	if ( status )
		SPARK_RETURN(status);
	uint64_t alignment = KvSharedAlignment(binding, granularity);
	if ( !alignment || alignment > binding->physical_page_count ) {
		fprintf(stderr, "%s kv shared prefix off: the %" PRIu64 "-byte mapping granularity aligns "
			"no window over %u pages\n", binding->module_tag, granularity, binding->physical_page_count);
		return SPARK_STATUS_OK;
	}
	memset(&request, 0, sizeof(request));
	SparkSha256Initialize(&context);
	KvDigestText(&context, "sparkpipe.kv-shared.v1");
	SparkSha256Update(&context, binding->layout_sha256, SPARK_SHA256_DIGEST_BYTES);
	SparkSha256Finalize(&context, request.key);
	memcpy(request.layout_sha256, binding->layout_sha256, sizeof(request.layout_sha256));
	request.chunk_bytes = granularity;
	request.page_bytes = binding->page_bytes;
	request.alignment_pages = (uint32_t)alignment;
	request.label = binding->module_tag;
	status = SparkWeightdKvSharedAttach(binding->weightd_socket_path, &request,
		SPARK_WEIGHTD_KV_POOL_ATTACH_TIMEOUT_NS, &binding->kv_shared);
	if ( status == SPARK_STATUS_UNSUPPORTED ) {
		fprintf(stderr, "%s kv shared prefix off: weightd has no shared window, so every prefix stays private\n",
			binding->module_tag);
		return SPARK_STATUS_OK;
	}
	if ( status ) {
		fprintf(stderr, "%s kv binding refused: weightd shared prefix attach status=%s\n",
			binding->module_tag, SparkStatusToString(status));
		SPARK_RETURN(status);
	}
	status = SparkKvSharedIndexAttach(&binding->shared_index, binding->kv_shared.metadata,
		binding->kv_shared.metadata_bytes, binding->kv_shared.holder, binding->page_bytes, binding->layout_sha256);
	if ( status || binding->kv_shared.slot_count % alignment ) {
		fprintf(stderr, "%s kv binding refused: the weightd shared index does not match this layout status=%s\n",
			binding->module_tag, SparkStatusToString(status));
		SparkWeightdKvSharedUnmap(&binding->kv_shared);
		SPARK_FAIL(!status ? SPARK_STATUS_SCHEMA_ERROR : status);
	}
	binding->shared_page_count = binding->kv_shared.slot_count;
	binding->shared_alignment_pages = (uint32_t)alignment;
	return SPARK_STATUS_OK;
}

static void KvBindWindowOffsets(const SparkStageKvBinding *binding,
	const uint64_t region_offsets[SPARK_STAGE_KV_MAX_REGIONS], uint64_t granularity, uint64_t *offsets)
{
	uint64_t count = 0u, total_pages = (uint64_t)binding->physical_page_count + binding->shared_page_count;
	for ( uint32_t region = 0u; region < binding->region_count; ++region ) {
		uint32_t page_maj = binding->regions[region].layout == SPARK_STAGE_KV_REGION_PAGE_MAJOR ? 1u : 0u,
			layers = page_maj ? 1u : binding->regions[region].layer_count;
		uint64_t bytes = page_maj
			? binding->region_packed_page_bytes[region] : binding->regions[region].layer_page_bytes;
		uint64_t span = (uint64_t)binding->shared_page_count * bytes;
		for ( uint32_t layer = 0u; layer < layers; ++layer ) {
			uint64_t start = region_offsets[region] + (uint64_t)layer * total_pages * bytes +
				(uint64_t)binding->physical_page_count * bytes;
			for ( uint64_t step = 0u; step < span; step += granularity )
				offsets[count++] = start + step;
		}
	}
}

static void KvFillWindowedSlots(const SparkStageKvBinding *binding,
	uint64_t region_offsets[SPARK_STAGE_KV_MAX_REGIONS], uint64_t table_span,
	uint64_t chunk, SparkStageKvPoolSlot *slots)
{
	uint32_t index = 0u;
	uint64_t total_pages = (uint64_t)binding->physical_page_count + binding->shared_page_count;
	for ( uint64_t step = 0u; step < table_span; step += chunk )
		slots[index++].offset = step;
	for ( uint32_t region = 0u; region < binding->region_count; ++region ) {
		uint32_t page_maj = binding->regions[region].layout == SPARK_STAGE_KV_REGION_PAGE_MAJOR ? 1u : 0u,
			layers = page_maj ? 1u : binding->regions[region].layer_count;
		uint64_t bytes = page_maj
			? binding->region_packed_page_bytes[region] : binding->regions[region].layer_page_bytes;
		uint64_t piece = (uint64_t)binding->physical_page_count * bytes;
		for ( uint32_t layer = 0u; layer < layers; ++layer ) {
			uint64_t start = (uint64_t)layer * total_pages * bytes;
			for ( uint64_t step = 0u; step < piece; step += chunk ) {
				slots[index].offset = region_offsets[region] + start + step;
				slots[index].need = KvPoolSlotNeed(binding, region, start + step, chunk);
				index++;
			}
		}
	}
}

static uint64_t KvPickWindowChunk(const SparkStageKvBinding *binding, uint64_t raw, uint64_t granularity)
{
	uint64_t chunk = granularity;
	while ( raw / (chunk * 2u) >= SPARK_STAGE_KV_POOL_TARGET_CHUNKS ) {
		uint64_t next_grp = (uint64_t)binding->shared_alignment_pages * (chunk * 2u / granularity);
		if ( (uint64_t)binding->physical_page_count / next_grp * next_grp < binding->pages_per_sequence )
			break;
		chunk *= 2u;
	}
	return chunk;
}

static SparkStatus kv_win_arrays_alloc(SparkStageKvBinding *binding, uint32_t count,
	SparkStageKvPoolSlot **slots_out, uint64_t **offsets_out)
{
	size_t n = count ? count : 1u, sn = binding->kv_shared.chunk_count ? binding->kv_shared.chunk_count : 1u;
	*slots_out = calloc(n, sizeof(**slots_out));
	*offsets_out = malloc(n * sizeof(uint64_t));
	binding->kv_pool_chunk_need = malloc(n * sizeof(uint32_t));
	binding->shared_chunk_offsets = malloc(sn * sizeof(uint64_t));
	if ( *slots_out && *offsets_out &&
		binding->kv_pool_chunk_need && binding->shared_chunk_offsets )
		return SPARK_STATUS_OK;
	free(*slots_out);
	free(*offsets_out);
	free(binding->kv_pool_chunk_need);
	free(binding->shared_chunk_offsets);
	binding->kv_pool_chunk_need = 0;
	binding->shared_chunk_offsets = 0;
	SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
}

static uint64_t KvPlaceWindowRegions(SparkStageKvBinding *binding, uint64_t table_span,
	uint64_t chunk, uint64_t region_offsets[SPARK_STAGE_KV_MAX_REGIONS], uint64_t *cursor_out)
{
	uint64_t cursor = table_span, count64 = table_span / chunk;
	for ( uint32_t r = 0u; r < binding->region_count; ++r ) {
		uint64_t tot = (uint64_t)binding->physical_page_count + binding->shared_page_count;
		if ( binding->regions[r].layout == SPARK_STAGE_KV_REGION_LAYER_MAJOR )
			binding->region_layer_stride_bytes[r] = tot * binding->regions[r].layer_page_bytes;
		region_offsets[r] = cursor;
		cursor += tot * binding->region_packed_page_bytes[r];
		if ( count64 <= SPARK_WEIGHTD_KV_POOL_CHUNKS_MAX )
			count64 += (uint64_t)binding->physical_page_count * binding->region_packed_page_bytes[r] / chunk;
	}
	*cursor_out = cursor;
	return count64;
}

static SparkStatus kv_win_layout_init(SparkStageKvBinding *binding, uint64_t lane_entries,
	SparkWeightdKvPoolRequest *request, uint64_t region_offsets[SPARK_STAGE_KV_MAX_REGIONS],
	uint64_t **offsets_out)
{
	uint64_t granularity = 0u;
	SparkStageKvPoolSlot *slots = 0;
	uint64_t *offsets = 0;
	SparkStatus status = SparkWeightdKvPoolGranularity(&granularity);
	if ( status )
		SPARK_RETURN(status);
	uint64_t raw = lane_entries * sizeof(uint32_t) + (uint64_t)binding->physical_page_count * binding->page_bytes;
	uint64_t chunk = KvPickWindowChunk(binding, raw, granularity);
	uint64_t group = (uint64_t)binding->shared_alignment_pages * (chunk / granularity);
	uint64_t pages = (uint64_t)binding->physical_page_count / group * group;
	if ( pages < binding->pages_per_sequence ) {
		fprintf(stderr, "%s kv binding refused: aligning the shared window to %" PRIu64 "-page groups "
			"leaves %" PRIu64 " private pages, one lane needs %u\n",
			binding->module_tag, group, pages, binding->pages_per_sequence);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	binding->shared_pages_given_up = binding->physical_page_count - (uint32_t)pages;
	binding->physical_page_count = (uint32_t)pages;
	uint64_t table_span = (lane_entries * sizeof(uint32_t) + chunk - 1u) / chunk * chunk;
	uint64_t cursor = 0u, count64 = KvPlaceWindowRegions(binding, table_span, chunk, region_offsets, &cursor);
	if ( count64 > SPARK_WEIGHTD_KV_POOL_CHUNKS_MAX ||
		(uint64_t)binding->shared_page_count * binding->page_bytes / granularity != binding->kv_shared.chunk_count ) {
		fprintf(stderr, "%s kv binding refused: the windowed KV pool needs %" PRIu64 " chunks of %" PRIu64 " "
			"bytes (weightd carries %u) and a %u-chunk window\n", binding->module_tag, count64, chunk,
			SPARK_WEIGHTD_KV_POOL_CHUNKS_MAX, binding->kv_shared.chunk_count);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	uint32_t count = (uint32_t)count64;
	if ( kv_win_arrays_alloc(binding, count, &slots, &offsets) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	KvFillWindowedSlots(binding, region_offsets, table_span, chunk, slots);
	uint32_t minimum = KvSortPoolSlots(binding, slots, count, offsets);
	free(slots);
	KvBindWindowOffsets(binding, region_offsets, granularity, binding->shared_chunk_offsets);
	binding->kv_pool_minimum_chunks = minimum;
	binding->kv_reservation_bytes = cursor;
	request->device_bytes = (uint64_t)count * chunk;
	request->minimum_bytes = (uint64_t)minimum * chunk;
	request->chunk_bytes = chunk;
	request->reservation_bytes = cursor;
	*offsets_out = offsets;
	return SPARK_STATUS_OK;
}

static SparkStatus KvBindPoolKey(const SparkStageKvConfiguration *cfg,
	uint8_t key[SPARK_WEIGHTD_KV_POOL_KEY_BYTES])
{
	char directory[PATH_MAX];
	SparkSha256Context context;
	if ( !realpath(cfg->snapshot_directory, directory) ) {
		fprintf(stderr, "%s kv binding refused: kv_snapshot_directory %s does not resolve\n",
			cfg->module_tag, cfg->snapshot_directory);
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	SparkSha256Initialize(&context);
	KvDigestText(&context, "sparkpipe.kv-pool.v1");
	KvDigestText(&context, cfg->module_tag);
	KvDigestText(&context, directory);
	SparkSha256Finalize(&context, key);
	return SPARK_STATUS_OK;
}

static void KvBindPlacePool(SparkStageKvBinding *binding,
	uint64_t region_offsets[SPARK_STAGE_KV_MAX_REGIONS])
{
	for ( uint32_t region = 0u; region < binding->region_count; ++region )
		binding->region_base[region] = (uint8_t *)(uintptr_t)(binding->pool.device + region_offsets[region]);
	binding->page_table = (uint32_t *)(uintptr_t)binding->pool.device;
}

static SparkStatus KvBindAllocPool(SparkStageKvBinding *binding, uint64_t lane_entries)
{
	const SparkDeviceProperties *properties = SparkDeviceGetProperties();
	uint64_t region_offsets[SPARK_STAGE_KV_MAX_REGIONS], spans[SPARK_STAGE_KV_MAX_REGIONS];
	if ( !properties || !properties->page_bytes ) {
		fprintf(stderr, "%s kv binding refused: the KV pool is a device buffer and the device API is not open\n",
			binding->module_tag);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	uint64_t bytes = KvBindRegionOffsets(binding, lane_entries,
		properties->page_bytes, region_offsets, spans);
	SparkStatus status = KvBindDeviceStatus(binding->module_tag,
		SparkDeviceAllocate(&binding->pool, SPARK_DEVICE_SPACE_DEVICE_PRIVATE, bytes, binding->module_tag),
		"kv_pool_allocate");
	if ( status )
		SPARK_RETURN(status);
	KvBindPlacePool(binding, region_offsets);
	binding->pool_mapped_bytes = binding->pool.bytes;
	fprintf(stderr, "%s kv pool device bytes=%" PRIu64 " pages=%u page_table_bytes=%" PRIu64 "\n",
		binding->module_tag, binding->pool.bytes, binding->physical_page_count,
		lane_entries * sizeof(uint32_t));
	return SPARK_STATUS_OK;
}

static void KvLogWeightdPool(const SparkStageKvBinding *binding, uint64_t attach_ms)
{
	fprintf(stderr, "%s kv pool weightd generation=%" PRIu64 " reattached=%u attach_ms=%" PRIu64 " "
		"chunks=%u/%u minimum_chunks=%u chunk_bytes=%" PRIu64 " pages=%u/%u kv_committed=%" PRIu64 " "
		"kv_reserve=%" PRIu64 " private_kv_bytes=0\n",
		binding->module_tag, binding->kv_pool.pool_generation, binding->kv_pool.reattached, attach_ms,
		binding->kv_pool.mapped_count, binding->kv_pool.chunk_capacity, binding->kv_pool_minimum_chunks,
		binding->kv_pool.chunk_bytes, KvBindPoolPageLimit(binding, binding->kv_pool.mapped_count),
		binding->physical_page_count, binding->kv_pool.kv_committed_bytes, binding->kv_pool.kv_reserve_bytes);
}

static SparkStatus KvMapWeightdPool(SparkStageKvBinding *binding, SparkWeightdKvPoolRequest *req,
	const uint64_t *offsets, uint64_t *attach_ms_out)
{
	uint64_t start_ns = SparkMonotonicNs();
	SparkStatus status = SparkWeightdKvPoolMap(binding->weightd_socket_path, req, offsets,
		SPARK_WEIGHTD_KV_POOL_ATTACH_TIMEOUT_NS, &binding->kv_pool);
	*attach_ms_out = (SparkMonotonicNs() - start_ns) / 1000000ull;
	if ( status )
		fprintf(stderr, "%s kv pool attach failed status=%s after %" PRIu64 " ms of a %" PRIu64 " ms deadline\n",
			binding->module_tag, SparkStatusToString(status), *attach_ms_out,
			(uint64_t)(SPARK_WEIGHTD_KV_POOL_ATTACH_TIMEOUT_NS / 1000000ull));
	if ( !status && binding->shared_page_count ) {
		status = SparkWeightdKvSharedMapChunks(&binding->kv_shared, binding->kv_reservation,
			binding->shared_chunk_offsets, SPARK_WEIGHTD_KV_POOL_ATTACH_TIMEOUT_NS);
		if ( status )
			fprintf(stderr, "%s kv binding refused: mapping the shared prefix window failed status=%s "
				"mapped=%u of %u chunks\n", binding->module_tag, SparkStatusToString(status),
				binding->kv_shared.mapped_count, binding->kv_shared.chunk_count);
	}
	return status;
}

static SparkStatus kv_pool_attach_init(SparkStageKvBinding *binding,
	const SparkStageKvConfiguration *cfg, uint64_t lane_entries)
{
	SparkWeightdKvPoolRequest request;
	uint64_t region_offsets[SPARK_STAGE_KV_MAX_REGIONS];
	uint64_t *offsets = 0;
	uint64_t attach_ms = 0u;
	memset(&request, 0, sizeof(request));
	SparkStatus status = KvBindPoolKey(cfg, request.key);
	if ( !status )
		status = binding->shared_page_count
			? kv_win_layout_init(binding, lane_entries, &request, region_offsets, &offsets)
			: kv_pool_layout_init(binding, lane_entries, &request, region_offsets, &offsets);
	if ( !status && binding->shared_page_count ) {
		status = SparkWeightdKvReserveAddress(binding->kv_reservation_bytes, &binding->kv_reservation);
		if ( status )
			fprintf(stderr, "%s kv binding refused: cannot reserve %" PRIu64 " bytes of address space "
				"for the windowed KV layout\n", binding->module_tag, binding->kv_reservation_bytes);
		request.device_base = binding->kv_reservation;
	}
	if ( status ) {
		free(offsets);
		SPARK_RETURN(status);
	}
	request.metadata_bytes = sizeof(SparkStageKvPoolSeal) +
		(uint64_t)binding->physical_page_count * sizeof(SparkKvPageCacheResidentRecord);
	request.label = binding->module_tag;
	status = KvMapWeightdPool(binding, &request, offsets, &attach_ms);
	free(offsets);
	if ( !status ) {
		uint64_t adopt_bytes = binding->kv_reservation
			? binding->kv_reservation_bytes : binding->kv_pool.device_bytes;
		status = KvBindDeviceStatus(binding->module_tag, SparkDeviceAdopt(&binding->pool,
			(SparkDeviceAddress)(uintptr_t)binding->kv_pool.device_base, 0, adopt_bytes,
			SPARK_DEVICE_SPACE_DEVICE_PRIVATE, binding->module_tag), "kv_pool_adopt");
	}
	if ( status )
		SPARK_RETURN(status);
	KvBindPlacePool(binding, region_offsets);
	binding->pool_mapped_bytes = (uint64_t)binding->kv_pool.mapped_count * binding->kv_pool.chunk_bytes;
	uint64_t total = 0u, available = 0u;
	binding->kv_margin_bytes = !SparkWeightdMemInfoRead(SPARK_WEIGHTD_MEMINFO_PATH, &total, &available)
		? SparkWeightdKvMemoryMargin(total) : UINT64_MAX;
	KvLogWeightdPool(binding, attach_ms);
	return SPARK_STATUS_OK;
}

static const char *KvBindSealRefusal(const SparkStageKvBinding *binding, const SparkStageKvPoolSeal *seal)
{
	if ( !binding->kv_pool.reattached )
		return "new_pool";
	if ( seal->magic != SPARK_STAGE_KV_POOL_SEAL_MAGIC ||
		seal->version != SPARK_STAGE_KV_POOL_SEAL_VERSION ||
		__atomic_load_n(&seal->sealed, __ATOMIC_ACQUIRE) != 1u )
		return "not_sealed";
	if ( seal->pool_generation != binding->kv_pool.pool_generation )
		return "pool_generation";
	if ( memcmp(seal->layout_sha256, binding->layout_sha256, SPARK_SHA256_DIGEST_BYTES) )
		return "layout";
	if ( seal->physical_page_count != binding->physical_page_count ||
		seal->page_bytes != binding->page_bytes || seal->record_count > binding->physical_page_count )
		return "geometry";
	return 0;
}

static SparkStatus KvBindAdoptPool(SparkStageKvBinding *binding)
{
	SparkStageKvPoolSeal *seal = (SparkStageKvPoolSeal *)binding->kv_pool.metadata;
	uint32_t records = 0u, adopted = 0u;
	SparkStatus status = SPARK_STATUS_OK;
	uint64_t min_meta = sizeof(*seal) +
		(uint64_t)binding->physical_page_count * sizeof(SparkKvPageCacheResidentRecord);
	if ( !seal || binding->kv_pool.metadata_bytes < min_meta ) {
		fprintf(stderr, "%s kv binding refused: the weightd pool carries no seal region\n", binding->module_tag);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	const char *refused = KvBindSealRefusal(binding, seal);
	if ( !refused ) {
		records = seal->record_count;
		status = SparkKvPageCacheAdoptResident(&binding->page_cache,
			(const SparkKvPageCacheResidentRecord *)(seal + 1), records, &adopted);
	}
	__atomic_store_n(&seal->sealed, 0u, __ATOMIC_RELEASE);
	seal->record_count = 0u;
	binding->kv_pool_seal_cleared = 1u;
	binding->kv_pool_adopted_pages = adopted;
	fprintf(stderr, "%s kv pool adopt reattached=%u records=%u adopted_pages=%u refused=%s status=%s\n",
		binding->module_tag, binding->kv_pool.reattached, records, adopted,
		refused ? refused : "none", SparkStatusToString(status));
	SPARK_RETURN(status);
}

static uint32_t KvEntryIsNonresident(const SparkStageKvBinding *binding, uint32_t logical_page)
{
	if ( logical_page >= binding->arena.logical_block_count )
		return 1u;
	const SparkKvCacheBlock *blk = &binding->arena.blocks[logical_page];
	if ( !(blk->flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) )
		return 1u;
	return blk->resident_slot_index == SPARK_KV_CACHE_NO_RESIDENT_SLOT ;
}

static void KvLogPoolSealed(const SparkStageKvBinding *binding, uint32_t count)
{
	uint32_t valid = 0u, private_entries = 0u, nonresident = 0u, shared = 0u;
	for ( uint32_t entry = 0u; entry < binding->page_cache.entry_capacity; ++entry ) {
		const SparkKvPageCacheEntry *cand = &binding->page_cache.entries[entry];
		if ( !(cand->flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) )
			continue;
		valid++;
		uint32_t lp = cand->logical_page_index;
		if ( (cand->flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_PRIVATE) )
			private_entries++;
		else if ( lp < binding->arena.logical_block_count &&
			(binding->arena.blocks[lp].flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) )
			shared++;
		else if ( KvEntryIsNonresident(binding, lp) )
			nonresident++;
	}
	fprintf(stderr, "%s kv pool sealed generation=%" PRIu64 " resident_pages=%u entries=%u window=%u "
		"private=%u nonresident=%u orphaned=%u\n", binding->module_tag,
		binding->kv_pool.pool_generation, count, valid, shared, private_entries,
		nonresident, valid - shared - private_entries - nonresident - count);
}

static void KvBindSealPool(SparkStageKvBinding *binding)
{
	SparkStageKvPoolSeal *seal = (SparkStageKvPoolSeal *)binding->kv_pool.metadata;
	uint32_t count = 0u;
	if ( !seal || !binding->mutex_initialized || !binding->kv_pool_seal_cleared )
		return;
	if ( SparkDeviceSynchronize(SPARK_DEVICE_WAIT_FOREVER) ) {
		fprintf(stderr, "%s kv pool not sealed: the device did not drain\n", binding->module_tag);
		return;
	}
	SparkStatus status = SparkKvPageCacheExportResident(&binding->page_cache,
		(SparkKvPageCacheResidentRecord *)(seal + 1), binding->physical_page_count, &count);
	if ( status ) {
		fprintf(stderr, "%s kv pool not sealed: export status=%s\n",
			binding->module_tag, SparkStatusToString(status));
		return;
	}
	seal->magic = SPARK_STAGE_KV_POOL_SEAL_MAGIC;
	seal->version = SPARK_STAGE_KV_POOL_SEAL_VERSION;
	seal->pool_generation = binding->kv_pool.pool_generation;
	memcpy(seal->layout_sha256, binding->layout_sha256, SPARK_SHA256_DIGEST_BYTES);
	seal->physical_page_count = binding->physical_page_count;
	seal->page_bytes = binding->page_bytes;
	seal->record_count = count;
	__atomic_store_n(&seal->sealed, 1u, __ATOMIC_RELEASE);
	binding->kv_pool_sealed_pages = count;
	KvLogPoolSealed(binding, count);
}

static SparkStatus kv_shared_cache_init(SparkStageKvBinding *binding)
{
	binding->shared_generations = calloc(binding->logical_page_count, sizeof(uint64_t));
	binding->shared_chain_slots = calloc(binding->pages_per_sequence, sizeof(uint32_t));
	binding->shared_chain_generations = calloc(binding->pages_per_sequence, sizeof(uint64_t));
	if ( !binding->shared_generations || !binding->shared_chain_slots ||
		!binding->shared_chain_generations )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SparkStatus status = SparkKvCacheArenaSetSharedWindow(&binding->arena,
		binding->physical_page_count, binding->shared_page_count);
	if ( !status )
		status = SparkKvPageCacheAttachShared(&binding->page_cache, &binding->shared_index,
			binding->shared_generations, binding->shared_chain_slots,
			binding->shared_chain_generations, binding->pages_per_sequence);
	if ( status )
		SPARK_RETURN(status);
	fprintf(stderr, "%s kv shared prefix window pages=%u base_page=%u holder=%u created=%u "
		"alignment_pages=%u private_pages_given_up=%u\n", binding->module_tag,
		binding->shared_page_count, binding->physical_page_count, binding->kv_shared.holder,
		binding->kv_shared.created, binding->shared_alignment_pages, binding->shared_pages_given_up);
	return SPARK_STATUS_OK;
}

static void KvBindPoolMark(SparkStageKvBinding *binding)
{
	binding->pool_pressure_mark = binding->arena.resident_capacity_stall_count +
		binding->arena.resident_evicted_block_count + binding->page_cache.evicted_entry_count;
}

static void KvBindPoolOutcome(SparkStageKvBinding *binding, const char *step, SparkStatus status)
{
	if ( (uint32_t)status != binding->pool_last_status && status )
		fprintf(stderr, "%s kv pool %s failed status=%s chunks=%u of %u\n",
			binding->module_tag, step, SparkStatusToString(status),
			binding->kv_pool.mapped_count, binding->kv_pool.chunk_capacity);
	binding->pool_last_status = (uint32_t)status;
}

static void KvBindPoolGrow(SparkStageKvBinding *binding)
{
	SparkWeightdKvPoolMapping *kp = &binding->kv_pool;
	SparkWeightdKvPoolState state;
	uint32_t before = kp->mapped_count, pages = binding->arena.resident_block_capacity;
	if ( binding->pool_growing )
		return;
	uint32_t target = before > kp->chunk_capacity / 2u
		? kp->chunk_capacity : 2u * before;
	binding->pool_growing = 1u;
	pthread_mutex_unlock(&binding->mutex);
	SparkStatus status = SparkWeightdKvPoolGrow(kp, target, &state,
		SPARK_WEIGHTD_KV_POOL_TIMEOUT_DEFAULT_NS);
	pthread_mutex_lock(&binding->mutex);
	binding->pool_growing = 0u;
	if ( binding->pool_wake_initialized )
		pthread_cond_broadcast(&binding->pool_wake);
	KvBindPoolOutcome(binding, "grow", status);
	uint32_t limit = KvBindPoolPageLimit(binding, kp->mapped_count);
	if ( limit > binding->arena.resident_block_capacity )
		binding->arena.resident_block_capacity = limit;
	binding->pool_mapped_bytes = (uint64_t)kp->mapped_count * kp->chunk_bytes;
	if ( !status )
		binding->kv_pool_wanted_chunks = state.wanted_chunks;
	if ( kp->mapped_count == before ) {
		if ( !binding->pool_grow_refused )
			KvBindLogCapacity(binding, "refused");
		binding->pool_grow_refused = 1u;
		return;
	}
	binding->pool_grow_refused = 0u;
	binding->pool_grow_count++;
	fprintf(stderr, "%s kv pool grew chunks=%u->%u of %u pages=%u->%u of %u wanted_chunks=%u "
		"kv_committed=%" PRIu64 " kv_reserve=%" PRIu64 "\n", binding->module_tag, before,
		kp->mapped_count, kp->chunk_capacity, pages,
		binding->arena.resident_block_capacity, binding->physical_page_count,
		binding->kv_pool_wanted_chunks, kp->kv_committed_bytes,
		kp->kv_reserve_bytes);
	KvBindLogCapacity(binding, "grew");
}

SparkStatus SparkStageKvBindingHoldPoolGrowth(SparkStageKvBinding *binding, uint32_t hold)
{
	if ( !binding || hold > 1u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	pthread_mutex_lock(&binding->mutex);
	binding->pool_growth_held = hold;
	while ( hold && binding->pool_growing && binding->pool_wake_initialized )
		pthread_cond_wait(&binding->pool_wake, &binding->mutex);
	uint32_t chunks = binding->kv_pool.mapped_count;
	pthread_mutex_unlock(&binding->mutex);
	if ( binding->kv_pool.client )
		fprintf(stderr, "%s kv pool growth %s at chunks=%u of %u\n", binding->module_tag,
			hold ? "held" : "released", chunks, binding->kv_pool.chunk_capacity);
	return SPARK_STATUS_OK;
}

static void KvBindPoolShrink(SparkStageKvBinding *binding, uint64_t reclaim_bytes)
{
	SparkWeightdKvPoolMapping *kp = &binding->kv_pool;
	SparkWeightdKvPoolState state;
	uint32_t before = kp->mapped_count, pages = binding->arena.resident_block_capacity,
		kept_pages = 0u, vacated = 0u;
	if ( binding->pool_growing )
		return;
	uint32_t give = (uint32_t)((reclaim_bytes + kp->chunk_bytes - 1u) / kp->chunk_bytes);
	if ( give > before - binding->kv_pool_minimum_chunks )
		give = before - binding->kv_pool_minimum_chunks;
	uint32_t target = before - give;
	SparkStatus status = SparkKvPageCacheVacateResident(&binding->page_cache,
		KvBindPoolPageLimit(binding, target), &kept_pages, &vacated);
	KvBindPoolMark(binding);
	binding->pool_vacated_pages += vacated;
	if ( status ) {
		KvBindPoolOutcome(binding, "vacate", status);
		return;
	}
	uint32_t kept = KvBindPoolChunksFor(binding, kept_pages);
	if ( kept < target )
		kept = target;
	if ( kept >= before )
		return;
	binding->arena.resident_block_capacity = KvBindPoolPageLimit(binding, kept);
	binding->arena.next_resident_slot_scan = 0u;
	binding->pool_growing = 1u;
	pthread_mutex_unlock(&binding->mutex);
	status = SparkDeviceSynchronize(SPARK_DEVICE_WAIT_FOREVER);
	if ( !status )
		status = SparkWeightdKvPoolShrink(kp, kept, &state,
			SPARK_WEIGHTD_KV_POOL_TIMEOUT_DEFAULT_NS);
	pthread_mutex_lock(&binding->mutex);
	binding->pool_growing = 0u;
	if ( binding->pool_wake_initialized )
		pthread_cond_broadcast(&binding->pool_wake);
	KvBindPoolOutcome(binding, "shrink", status);
	binding->arena.resident_block_capacity = KvBindPoolPageLimit(binding, kp->mapped_count);
	binding->pool_mapped_bytes = (uint64_t)kp->mapped_count * kp->chunk_bytes;
	if ( kp->mapped_count < before )
		binding->pool_shrink_count++;
	fprintf(stderr, "%s kv pool shrank chunks=%u->%u of %u pages=%u->%u vacated_pages=%u "
		"reclaim_wanted=%" PRIu64 " kv_committed=%" PRIu64 " status=%s\n", binding->module_tag,
		before, kp->mapped_count, kp->chunk_capacity, pages,
		binding->arena.resident_block_capacity, vacated, reclaim_bytes,
		kp->kv_committed_bytes, SparkStatusToString(status));
}

static void KvBindPoolTick(SparkStageKvBinding *binding)
{
	SparkWeightdKvPoolMapping *kp = &binding->kv_pool;
	SparkWeightdKvPoolState state;
	uint64_t pressure = binding->arena.resident_capacity_stall_count +
		binding->arena.resident_evicted_block_count + binding->page_cache.evicted_entry_count;
	SparkStatus status = SPARK_STATUS_OK;
	if ( binding->pool_growing )
		return;
	if ( pressure != binding->pool_pressure_mark ) {
		binding->pool_pressure_mark = pressure;
		binding->pool_idle_ticks = 0u;
		if ( kp->mapped_count < kp->chunk_capacity && !binding->pool_growth_held )
			KvBindPoolGrow(binding);
		return;
	}
	if ( binding->pool_idle_ticks < SPARK_STAGE_KV_POOL_IDLE_TICKS ) {
		binding->pool_idle_ticks++;
		return;
	}
	uint32_t wanted = binding->kv_pool_wanted_chunks, mapped = kp->mapped_count;
	binding->pool_growing = 1u;
	pthread_mutex_unlock(&binding->mutex);
	if ( wanted )
		status = SparkWeightdKvPoolGrow(kp, mapped, &state,
			SPARK_WEIGHTD_KV_POOL_TIMEOUT_DEFAULT_NS);
	if ( !status )
		status = SparkWeightdKvPoolStatus(kp, &state,
			SPARK_WEIGHTD_KV_POOL_TIMEOUT_DEFAULT_NS);
	pthread_mutex_lock(&binding->mutex);
	binding->pool_growing = 0u;
	if ( binding->pool_wake_initialized )
		pthread_cond_broadcast(&binding->pool_wake);
	KvBindPoolOutcome(binding, "status", status);
	if ( status || binding->pool_stop )
		return;
	binding->kv_pool_wanted_chunks = state.wanted_chunks;
	if ( state.reclaim_wanted_bytes && kp->mapped_count > binding->kv_pool_minimum_chunks )
		KvBindPoolShrink(binding, state.reclaim_wanted_bytes);
}

static void *KvBindPoolMain(void *context)
{
	SparkStageKvBinding *binding = (SparkStageKvBinding *)context;
	struct timespec wake;
	pthread_mutex_lock(&binding->mutex);
	KvBindPoolMark(binding);
	while ( !binding->pool_stop ) {
		KvBindDeadline(SPARK_STAGE_KV_POOL_TICK_NS, &wake);
		pthread_cond_timedwait(&binding->pool_wake, &binding->mutex, &wake);
		if ( !binding->pool_stop )
			KvBindPoolTick(binding);
	}
	pthread_mutex_unlock(&binding->mutex);
	return 0;
}

static SparkStatus KvBindStartPool(SparkStageKvBinding *binding)
{
	if ( KvCondInit(&binding->pool_wake) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	binding->pool_wake_initialized = 1u;
	if ( pthread_create(&binding->pool_thread, 0, KvBindPoolMain, binding) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	binding->pool_started = 1u;
	return SPARK_STATUS_OK;
}

#endif

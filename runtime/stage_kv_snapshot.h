#ifndef SPARKPIPE_STAGE_KV_SNAPSHOT_H
#define SPARKPIPE_STAGE_KV_SNAPSHOT_H

#include "stage_kv_copy.h"

static void KvHashLe(SparkSha256Context *context, uint64_t value, uint32_t width)
{
	uint8_t bytes[sizeof(uint64_t)];
	for ( uint32_t index = 0u; index < width; ++index )
		bytes[index] = (uint8_t)(value >> (8u * index));
	SparkSha256Update(context, bytes, width);
}

static void KvHashWord(SparkSha256Context *context, uint32_t value)
{
	KvHashLe(context, value, sizeof(uint32_t));
}

static void KvHashWide(SparkSha256Context *context, uint64_t value)
{
	KvHashLe(context, value, sizeof(uint64_t));
}

static void KvDigestText(SparkSha256Context *context, const char *text)
{
	const size_t length = strlen(text);
	KvHashWord(context, (uint32_t)length);
	SparkSha256Update(context, text, length);
}

static uint32_t KvDigestIsZero(const uint8_t digest[SPARK_SHA256_DIGEST_BYTES])
{
	uint8_t any = 0u;
	for ( uint32_t index = 0u; index < SPARK_SHA256_DIGEST_BYTES; ++index )
		any |= digest[index];
	return any == 0u ? 1u : 0u;
}

static const char *KvLayoutInvalidStrings(const SparkStageKvLayoutIdentity *id)
{
	if ( id->model_id == 0 || id->model_id[0] == '\0' )
		return "model_id";
	if ( id->model_revision == 0 || id->model_revision[0] == '\0' )
		return "model_revision";
	if ( KvDigestIsZero(id->pack_sha256) != 0u )
		return "pack_sha256";
	if ( KvDigestIsZero(id->contract_sha256) != 0u )
		return "contract_sha256";
	if ( KvDigestIsZero(id->driver_sha256) != 0u )
		return "driver_sha256";
	return 0;
}

static const char *KvLayoutInvalid(const SparkStageKvLayoutIdentity *identity)
{
	const char *bad_str = KvLayoutInvalidStrings(identity);
	if ( bad_str != 0 )
		return bad_str;
	if ( SparkWeightCodecIsKnown(identity->expert_codec) == 0u )
		return "expert_codec";
	if ( SparkWeightCodecIsKnown(identity->kv_codec) == 0u )
		return "kv_codec";
	if ( identity->context_shard.degree > 1u &&
		identity->context_shard.rank >= identity->context_shard.degree )
		return "context_shard";
	if ( identity->block_token_count == 0u )
		return "block_token_count";
	if ( identity->region_count == 0u || identity->region_count > SPARK_STAGE_KV_MAX_REGIONS )
		return "region_count";
	for ( uint32_t region = 0u; region < identity->region_count; ++region ) {
		if ( identity->regions[region].layer_count == 0u ||
			identity->regions[region].layer_page_bytes == 0u )
			return "region";
	}
	return identity->page_bytes == 0u ? "page_bytes" : 0;
}

SparkStatus SparkStageKvLayoutDigest(const SparkStageKvLayoutIdentity *identity,
	uint8_t layout_sha256[SPARK_SHA256_DIGEST_BYTES], const char **invalid_input)
{
	static const char tag[] = "sparkpipe-kv-layout-v1";
	SparkSha256Context context;
	if ( invalid_input != 0 )
		*invalid_input = 0;
	const char *invalid = identity == 0 || layout_sha256 == 0 ? "identity" : KvLayoutInvalid(identity);
	if ( invalid != 0 ) {
		if ( invalid_input != 0 )
			*invalid_input = invalid;
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const uint32_t sharded = identity->context_shard.degree > 1u ? 1u : 0u;
	SparkSha256Initialize(&context);
	SparkSha256Update(&context, tag, sizeof(tag) - 1u);
	KvDigestText(&context, identity->model_id);
	KvDigestText(&context, identity->model_revision);
	SparkSha256Update(&context, identity->pack_sha256, SPARK_SHA256_DIGEST_BYTES);
	SparkSha256Update(&context, identity->contract_sha256, SPARK_SHA256_DIGEST_BYTES);
	SparkSha256Update(&context, identity->driver_sha256, SPARK_SHA256_DIGEST_BYTES);
	KvHashWord(&context, identity->expert_codec);
	KvHashWord(&context, identity->kv_codec);
	KvHashWord(&context, sharded != 0u ? identity->context_shard.degree : 1u);
	KvHashWord(&context, sharded != 0u ? identity->context_shard.rank : 0u);
	KvHashWord(&context, sharded != 0u ? identity->context_shard.grain : 0u);
	KvHashWord(&context, identity->block_token_count);
	KvHashWord(&context, identity->region_count);
	for ( uint32_t region = 0u; region < identity->region_count; ++region ) {
		KvHashWord(&context, identity->regions[region].layout);
		KvHashWord(&context, identity->regions[region].layer_count);
		KvHashWide(&context, identity->regions[region].layer_page_bytes);
	}
	KvHashWide(&context, identity->page_bytes);
	KvHashWide(&context, identity->state_page_bytes);
	SparkSha256Finalize(&context, layout_sha256);
	return SPARK_STATUS_OK;
}

static SparkStatus KvBindLayout(SparkStageKvBinding *binding, const SparkStageKvConfiguration *cfg)
{
	SparkStageKvLayoutIdentity identity;
	const char *invalid = 0;
	memset(&identity, 0, sizeof(identity));
	SparkStatus status = SparkKvSnapshotBinaryDigest(cfg->driver_symbol, identity.driver_sha256,
		binding->driver_path, sizeof(binding->driver_path));
	if ( status != SPARK_STATUS_OK ) {
		fprintf(stderr, "%s kv binding refused: cannot hash the driver binary status=%s\n",
			binding->module_tag, SparkStatusToString(status));
		SPARK_RETURN(status);
	}
	const uint64_t state_bytes = binding->page_cache.state_store != 0
		? binding->page_cache.state_store->page_bytes : 0u;
	identity = (SparkStageKvLayoutIdentity){
		.model_id = cfg->model_id, .model_revision = cfg->model_revision,
		.expert_codec = cfg->expert_codec, .kv_codec = cfg->kv_codec,
		.context_shard = cfg->context_shard, .block_token_count = binding->block_token_count,
		.region_count = binding->region_count, .page_bytes = binding->page_bytes,
		.state_page_bytes = state_bytes
	};
	memset(identity.driver_sha256, 1, SPARK_SHA256_DIGEST_BYTES);
	memcpy(identity.pack_sha256, cfg->pack_sha256, SPARK_SHA256_DIGEST_BYTES);
	memcpy(identity.contract_sha256, cfg->contract_sha256, SPARK_SHA256_DIGEST_BYTES);
	memcpy(identity.regions, binding->regions, sizeof(identity.regions));
	status = SparkStageKvLayoutDigest(&identity, binding->layout_sha256, &invalid);
	if ( status != SPARK_STATUS_OK ) {
		fprintf(stderr, "%s kv binding refused: layout digest input %s is invalid\n",
			binding->module_tag, invalid != 0 ? invalid : "identity");
		SPARK_RETURN(status);
	}
	SparkSha256DigestToHex(binding->layout_sha256, binding->layout_hex);
	const uint64_t payload = state_bytes > binding->page_bytes
		? KvAlign(state_bytes) : KvAlign(binding->page_bytes);
	binding->snapshot_page_file_bytes = KvAlign(sizeof(SparkKvSnapshotFileHeader)) + payload;
	return SPARK_STATUS_OK;
}

static SparkStatus KvBindOpenStore(SparkStageKvBinding *binding, const SparkStageKvConfiguration *cfg)
{
	if ( binding->snapshot_page_file_bytes > binding->ledger.file->quota_bytes ) {
		fprintf(stderr, "%s kv binding refused: the node KV quota of %" PRIu64 " bytes (%s) "
			"cannot hold one %" PRIu64 "-byte page file\n", binding->module_tag,
			binding->ledger.file->quota_bytes, binding->ledger.path, binding->snapshot_page_file_bytes);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	const SparkStatus status = SparkKvSnapshotStoreOpen(&binding->snapshot_store, cfg->snapshot_directory,
		&binding->ledger, binding->snapshot_page_file_bytes * SPARK_STAGE_KV_SNAPSHOT_QUEUE_PAGES);
	if ( status != SPARK_STATUS_OK )
		memset(&binding->snapshot_store, 0, sizeof(binding->snapshot_store));
	if ( status == SPARK_STATUS_BUSY ) {
		fprintf(stderr, "%s kv binding refused: snapshot directory %s is locked by another engine\n",
			binding->module_tag, cfg->snapshot_directory);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( status != SPARK_STATUS_OK ) {
		fprintf(stderr, "%s kv binding refused: snapshot store %s open status=%s\n",
			binding->module_tag, cfg->snapshot_directory, SparkStatusToString(status));
		SPARK_RETURN(status);
	}
	return SPARK_STATUS_OK;
}

static void KvBindLogSnapshotOpen(SparkStageKvBinding *binding,
	const SparkStageKvConfiguration *cfg, uint64_t start_ns)
{
	uint64_t matching = 0u;
	uint64_t foreign = 0u;
	SparkKvLedgerUsage usage;
	memset(&usage, 0, sizeof(usage));
	(void)SparkKvSnapshotCountLayout(&binding->snapshot_store, binding->layout_sha256, &matching, &foreign);
	(void)SparkKvLedgerSample(&binding->ledger, &usage);
	fprintf(stderr, "%s kv node quota ledger=%s quota_bytes=%" PRIu64 " used_bytes=%" PRIu64 " "
		"snapshot_bytes=%" PRIu64 " snapshot_stores=%u backing_bytes=%" PRIu64 " backing_stores=%u\n",
		binding->module_tag, binding->ledger.path, usage.quota_bytes, usage.used_bytes,
		usage.snapshot_bytes, usage.snapshot_slots, usage.backing_bytes, usage.backing_slots);
	fprintf(stderr, "%s kv snapshot store directory=%s node_quota_bytes=%" PRIu64 " queue_bytes=%" PRIu64 " "
		"file_bytes=%" PRIu64 " used_bytes=%" PRIu64 " files=%" PRIu64 " matching_files=%" PRIu64 " "
		"foreign_layout_files=%" PRIu64 " orphans=%" PRIu64 " evicted_at_open=%" PRIu64 " "
		"removed_temporaries=%" PRIu64 " removed_legacy=%" PRIu64 " driver=%s identity_us=%" PRIu64 " layout=%s\n",
		binding->module_tag, cfg->snapshot_directory, binding->snapshot_store.quota_bytes,
		binding->snapshot_store.queue_maximum_bytes, binding->snapshot_page_file_bytes,
		binding->snapshot_store.used_bytes, binding->snapshot_store.file_count, matching, foreign,
		binding->snapshot_store.orphan_count, binding->snapshot_store.eviction_count,
		binding->snapshot_store.removed_temporary_count, binding->snapshot_store.removed_legacy_count,
		binding->driver_path, (SparkMonotonicNs() - start_ns) / 1000u, binding->layout_hex);
}

static SparkStatus KvBindAttachSnapshot(SparkStageKvBinding *binding,
	const SparkStageKvConfiguration *cfg, uint64_t start_ns)
{
	binding->snapshot_links = kv_bind_alloc_zero(binding->pages_per_sequence, sizeof(*binding->snapshot_links));
	binding->snapshot_pending = kv_bind_alloc_zero(binding->logical_page_count, sizeof(*binding->snapshot_pending));
	if ( binding->page_cache.state_store != 0 )
		binding->snapshot_state = kv_bind_alloc_bytes((size_t)binding->page_cache.state_store->page_bytes);
	binding->save_order = kv_bind_alloc_zero(binding->logical_page_count, sizeof(*binding->save_order));
	SparkStatus status = KvBindPin(binding, &binding->snapshot_page, binding->page_bytes);
	if ( status != SPARK_STATUS_OK ) {
		fprintf(stderr, "%s kv binding refused: cannot pin snapshot page status=%s\n",
			binding->module_tag, SparkStatusToString(status));
		SPARK_RETURN(status);
	}
	const uint32_t state_bad = binding->page_cache.state_store != 0 && binding->snapshot_state == 0 ? 1u : 0u;
	const void *const snap_ptrs[] = {
		binding->snapshot_links, binding->snapshot_pending, binding->save_order, binding->snapshot_page.host
	};
	if ( KvAllNonNull(snap_ptrs, 4u) == 0u || state_bad != 0u ) {
		fprintf(stderr, "%s kv binding refused: cannot allocate snapshot buffers\n", binding->module_tag);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	binding->snapshot = (SparkKvPageCacheSnapshot){
		.store = &binding->snapshot_store, .page_capacity = binding->pages_per_sequence,
		.links = binding->snapshot_links, .page = (uint8_t *)binding->snapshot_page.host,
		.state = binding->snapshot_state, .pending_terminals = binding->snapshot_pending,
		.pending_capacity = binding->logical_page_count
	};
	memcpy(binding->snapshot.layout_sha256, binding->layout_sha256, SPARK_SHA256_DIGEST_BYTES);
	status = SparkKvPageCacheAttachSnapshot(&binding->page_cache, &binding->snapshot);
	if ( status != SPARK_STATUS_OK ) {
		fprintf(stderr, "%s kv binding refused: snapshot attach status=%s\n",
			binding->module_tag, SparkStatusToString(status));
		SPARK_RETURN(status);
	}
	KvBindLogSnapshotOpen(binding, cfg, start_ns);
	return SPARK_STATUS_OK;
}

static SparkStatus KvBindOpenSnapshot(SparkStageKvBinding *binding, const SparkStageKvConfiguration *cfg)
{
	const uint64_t start_ns = SparkMonotonicNs();
	SparkStatus status = KvBindLayout(binding, cfg);
	if ( status == SPARK_STATUS_OK )
		status = KvBindOpenStore(binding, cfg);
	if ( status == SPARK_STATUS_OK )
		status = KvBindAttachSnapshot(binding, cfg, start_ns);
	SPARK_RETURN(status);
}

static const char *KvBindMissingIdentity(const SparkStageKvConfiguration *cfg)
{
	if ( cfg->model_id == 0 || cfg->model_id[0] == '\0' )
		return "model_id";
	if ( cfg->model_revision == 0 || cfg->model_revision[0] == '\0' )
		return "model_revision";
	if ( KvDigestIsZero(cfg->pack_sha256) != 0u )
		return "pack_sha256";
	if ( KvDigestIsZero(cfg->contract_sha256) != 0u )
		return "contract_sha256";
	if ( cfg->expert_codec == 0u )
		return "expert_codec";
	if ( cfg->kv_codec == 0u )
		return "kv_codec";
	return cfg->driver_symbol == 0 ? "driver_symbol" : 0;
}

static uint32_t KvBindStateTablesValid(const SparkStageKvBinding *b)
{
	const void *const ptrs[] = {
		b->lane_state_slots, b->lane_staged_in_map, b->lane_state_use_epoch, b->lane_state_in_use,
		b->state_staging, b->lane_state_flags, b->lane_staged_pages, b->lane_staged_generations,
		b->lane_staged_sequences, b->lane_held_digests, b->lane_held_pages, b->lane_held_generations
	};
	return KvAllNonNull(ptrs, 12u);
}

static void KvBindMapStagedArena(SparkStageKvBinding *binding)
{
	if ( binding->recurrent.lane_bytes < SPARK_STAGE_KV_STAGED_MAP_MIN_BYTES )
		return;
	const uint64_t stride = (binding->recurrent.lane_bytes + 4095u) & ~UINT64_C(4095);
	const uint64_t total = (uint64_t)binding->resident_sequence_capacity * stride;
	if ( total == 0u || total > SIZE_MAX )
		return;
	void *mapped = mmap(0, (size_t)total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if ( mapped == MAP_FAILED )
		return;
#if defined(MADV_HUGEPAGE)
	(void)madvise(mapped, (size_t)total, MADV_HUGEPAGE);
#endif
	binding->staged_map = (uint8_t *)mapped;
	binding->staged_map_bytes = total;
	binding->staged_slot_stride = stride;
}

static SparkStatus KvBindAllocStates(SparkStageKvBinding *binding)
{
	const uint32_t cap = binding->resident_sequence_capacity;
	binding->lane_state_slots = kv_bind_alloc_zero(cap, sizeof(*binding->lane_state_slots));
	binding->lane_staged_in_map = kv_bind_alloc_zero(cap, sizeof(*binding->lane_staged_in_map));
	binding->lane_state_use_epoch = kv_bind_alloc_zero(cap, sizeof(*binding->lane_state_use_epoch));
	binding->lane_state_in_use = kv_bind_alloc_zero(cap, sizeof(*binding->lane_state_in_use));
	binding->state_staging = kv_bind_alloc_bytes((size_t)binding->recurrent.lane_bytes);
	binding->lane_state_flags = kv_bind_alloc_zero(cap, sizeof(*binding->lane_state_flags));
	binding->lane_held_digests = kv_bind_alloc_zero(cap, SPARK_KV_PAGE_STORE_DIGEST_BYTES);
	binding->lane_held_pages = kv_bind_alloc_bytes((size_t)cap * sizeof(*binding->lane_held_pages));
	binding->lane_held_generations = kv_bind_alloc_zero(cap, sizeof(*binding->lane_held_generations));
	binding->lane_staged_pages = kv_bind_alloc_bytes((size_t)cap * sizeof(*binding->lane_staged_pages));
	binding->lane_staged_generations = kv_bind_alloc_zero(cap, sizeof(*binding->lane_staged_generations));
	binding->lane_staged_sequences = kv_bind_alloc_zero(cap, sizeof(*binding->lane_staged_sequences));
	if ( KvBindStateTablesValid(binding) == 0u )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	KvBindMapStagedArena(binding);
	memset(binding->lane_staged_pages, 0xff, (size_t)cap * sizeof(*binding->lane_staged_pages));
	memset(binding->lane_held_pages, 0xff, (size_t)cap * sizeof(*binding->lane_held_pages));
	return SPARK_STATUS_OK;
}

static SparkStatus KvBindAttachStates(SparkStageKvBinding *binding, const SparkStageKvConfiguration *cfg)
{
	SparkKvPageStoreConfiguration store = {
		.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION,
		.descriptor_bytes = SPARK_KV_PAGE_STORE_CONFIGURATION_BYTES,
		.flags = SPARK_KV_PAGE_STORE_FLAG_MEMORY, .logical_page_capacity = binding->logical_page_count,
		.transfer_capacity = 1u, .page_bytes = binding->recurrent.lane_bytes,
		.maximum_backing_bytes = (uint64_t)binding->state_slot_count * binding->recurrent.lane_bytes,
		.backing_path = "sparkpipe-kv-recurrent-state", .staging_address = binding->state_staging,
		.staging_bytes = binding->recurrent.lane_bytes
	};
	if ( cfg->recurrent.checkpoint_token_count == 0u ||
		cfg->recurrent.checkpoint_token_count % binding->block_token_count != 0u ) {
		fprintf(stderr, "%s kv binding refused: recurrent checkpoints need a checkpoint stride that is a "
			"whole number of %u-token pages, got %u, so long conversations would keep no resume point "
			"older than the newest %u\n", binding->module_tag, binding->block_token_count,
			cfg->recurrent.checkpoint_token_count, SPARK_KV_PAGE_CACHE_RECENT_STATES);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	SparkStatus status = SparkKvPageStoreInitialize(&binding->state_store, &store);
	if ( status == SPARK_STATUS_OK )
		status = SparkKvPageCacheAttachStateStore(&binding->page_cache, &binding->state_store,
			cfg->recurrent.checkpoint_token_count);
	fprintf(stderr, "%s kv binding recurrent lane_bytes=%" PRIu64 " state_slots=%u "
		"state_memory_bytes=%" PRIu64 " page_store_backing_bytes=%" PRIu64 " "
		"kept_states=newest %u plus every %u tokens status=%s\n", binding->module_tag,
		binding->recurrent.lane_bytes, binding->state_slot_count, store.maximum_backing_bytes,
		binding->page_store_backing_bytes, SPARK_KV_PAGE_CACHE_RECENT_STATES,
		cfg->recurrent.checkpoint_token_count, SparkStatusToString(status));
	SPARK_RETURN(status);
}

static void KvBindAttachWriteMeter(SparkStageKvBinding *binding)
{
	SparkKvWriteMeterInitialize(&binding->write_meter, binding->module_tag, SparkMonotonicNs());
	binding->page_store.write_meter = &binding->write_meter;
	if ( binding->state_store.abi_version == SPARK_KV_PAGE_STORE_ABI_VERSION )
		binding->state_store.write_meter = &binding->write_meter;
	binding->page_cache.write_meter = &binding->write_meter;
	fprintf(stderr, "%s kv write meter: every spill and snapshot write to disk is counted, recurrent states "
		"kept in memory are not; KV-WRITE-ALERT above %" PRIu64 " bytes in an hour\n",
		binding->module_tag, (uint64_t)SPARK_KV_WRITE_ALERT_BYTES_PER_WINDOW);
}

static SparkStatus KvBindAttachUnread(SparkStageKvBinding *binding)
{
	uint64_t pages = 0u;
	uint64_t capacity = 1u;
	if ( binding->ledger.file != 0 && binding->page_bytes != 0u )
		pages = binding->ledger.file->quota_bytes / binding->page_bytes;
	if ( pages > SPARK_STAGE_KV_UNREAD_LIMIT )
		pages = SPARK_STAGE_KV_UNREAD_LIMIT;
	if ( pages < binding->logical_page_count )
		pages = binding->logical_page_count;
	while ( capacity < pages )
		capacity <<= 1u;
	binding->unread = kv_bind_alloc_zero((size_t)capacity, sizeof(*binding->unread));
	if ( binding->unread == 0 ) {
		fprintf(stderr, "%s kv binding refused: cannot allocate %" PRIu64 " unread prefix fingerprints\n",
			binding->module_tag, capacity);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	const SparkStatus status = SparkKvPageCacheAttachUnread(&binding->page_cache,
		binding->unread, (uint32_t)capacity);
	if ( status == SPARK_STATUS_OK )
		fprintf(stderr, "%s kv binding unread prefixes: a page is written to disk once a later request "
			"has read it; %" PRIu64 " fingerprints of dropped pages\n", binding->module_tag, capacity);
	SPARK_RETURN(status);
}

static SparkStatus KvBindRefuse(const SparkStageKvConfiguration *cfg)
{
	if ( cfg->backing_directory == 0 || cfg->backing_directory[0] == '\0' ) {
		fprintf(stderr, "%s kv binding refused: the deployment names no kv_backing_directory\n", cfg->module_tag);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const char *missing = KvBindMissingIdentity(cfg);
	if ( missing != 0 ) {
		fprintf(stderr, "%s kv binding refused: layout identity input %s is missing\n", cfg->module_tag, missing);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( cfg->snapshot_directory == 0 || cfg->snapshot_directory[0] == '\0' ) {
		fprintf(stderr, "%s kv binding refused: the deployment names no kv_snapshot_directory\n", cfg->module_tag);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( cfg->ledger_path == 0 || cfg->ledger_path[0] != '/' ) {
		fprintf(stderr, "%s kv binding refused: no node KV ledger path, so its disk KV has no node quota\n",
			cfg->module_tag);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static uint64_t KvBindNoBytes(void *context)
{
	(void)context;
	return 0u;
}

static uint64_t KvBindNoOldest(void *context)
{
	(void)context;
	return SPARK_KV_LEDGER_NO_OLDEST;
}

static SparkStatus KvBindReserveBacking(SparkStageKvBinding *binding, const SparkStageKvConfiguration *cfg)
{
	SparkKvLedgerUsage usage;
	SparkStatus status = SparkKvLedgerJoin(&binding->ledger, SPARK_KV_LEDGER_KIND_BACKING,
		cfg->backing_directory, &binding->backing_slot);
	if ( status != SPARK_STATUS_OK ) {
		binding->backing_slot = SPARK_KV_LEDGER_NO_SLOT;
		fprintf(stderr, "%s kv binding refused: backing %s cannot join the node KV ledger %s, status=%s\n",
			binding->module_tag, cfg->backing_directory, binding->ledger.path, SparkStatusToString(status));
		SPARK_RETURN(status);
	}
	status = SparkKvLedgerMakeRoom(&binding->ledger, binding->backing_slot,
		binding->page_store_backing_bytes, SPARK_KV_SNAPSHOT_OPEN_WAIT_NS, 0,
		binding, KvBindNoBytes, KvBindNoOldest);
	memset(&usage, 0, sizeof(usage));
	(void)SparkKvLedgerSample(&binding->ledger, &usage);
	fprintf(stderr, "%s kv backing %s bytes=%" PRIu64 " pages=%" PRIu64 " node_quota=%" PRIu64 " "
		"node_used=%" PRIu64 " snapshot_bytes=%" PRIu64 " backing_bytes=%" PRIu64 " status=%s\n",
		binding->module_tag, cfg->backing_directory, binding->page_store_backing_bytes,
		binding->page_store_backing_bytes / binding->page_bytes, usage.quota_bytes,
		usage.used_bytes, usage.snapshot_bytes, usage.backing_bytes, SparkStatusToString(status));
	if ( status != SPARK_STATUS_OK )
		fprintf(stderr, "%s kv binding refused: the node KV quota cannot hold the %" PRIu64 "-byte backing; "
			"the snapshot stores holding the oldest files freed too little within %" PRIu64 " s\n",
			binding->module_tag, binding->page_store_backing_bytes,
			(uint64_t)(SPARK_KV_SNAPSHOT_OPEN_WAIT_NS / 1000000000u));
	SPARK_RETURN(status);
}

#endif

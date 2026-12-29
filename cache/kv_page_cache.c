#include "kv_page_cache_resident.h"

static uint32_t kvpc_lane_ids_eq(
    const SparkModelDriverCacheLane *left,
    const SparkModelDriverCacheLane *right)
{
	if (memcmp(&left->prefix_identity, &right->prefix_identity, sizeof(left->prefix_identity)) != 0 ||
	    memcmp(&left->publish_identity, &right->publish_identity, sizeof(left->publish_identity)) != 0) {
		return 0u;
	}
	if (left->block_identity_count == 0u) {
		return 1u;
	}
	if (left->block_identities == 0 || right->block_identities == 0) {
		return 0u;
	}
	return memcmp(
	           left->block_identities, right->block_identities,
	           (size_t)left->block_identity_count * sizeof(*left->block_identities)) == 0
	    ? 1u : 0u;
}

static uint32_t kvpc_lane_eq(
    const SparkModelDriverCacheLane *left,
    const SparkModelDriverCacheLane *right)
{
	if (left->sequence_id != right->sequence_id ||
	    left->sequence_position != right->sequence_position ||
	    left->request_generation != right->request_generation ||
	    left->step_generation != right->step_generation) {
		return 0u;
	}
	if (left->resident_sequence_slot != right->resident_sequence_slot ||
	    left->context_token_count != right->context_token_count ||
	    left->prefix_token_count != right->prefix_token_count) {
		return 0u;
	}
	if (left->publish_token_count != right->publish_token_count ||
	    left->flags != right->flags ||
	    left->block_identity_count != right->block_identity_count) {
		return 0u;
	}
	return kvpc_lane_ids_eq(left, right);
}

static uint32_t kvpc_tx_req_eq(
    const SparkModelDriverAdmissionRequest *saved,
    const SparkModelDriverAdmissionRequest *req)
{
	if (saved->program_id != req->program_id ||
	    saved->submission_id != req->submission_id ||
	    saved->control_generation != req->control_generation ||
	    saved->transaction_id != req->transaction_id) {
		return 0u;
	}
	if (saved->request_generation != req->request_generation ||
	    saved->step_generation != req->step_generation ||
	    saved->request_id != req->request_id) {
		return 0u;
	}
	if (saved->sequence_id != req->sequence_id ||
	    saved->sequence_position != req->sequence_position ||
	    saved->active_slot_count != req->active_slot_count) {
		return 0u;
	}
	if (saved->new_token_count != req->new_token_count ||
	    saved->priority != req->priority ||
	    saved->frame_flags != req->frame_flags ||
	    saved->cache_lane_count != req->cache_lane_count) {
		return 0u;
	}
	return memcmp(&saved->residency, &req->residency, sizeof(saved->residency)) == 0 ? 1u : 0u;
}

static uint32_t kvpc_tx_matches(
    const SparkKvLaneTransaction *owner,
    const SparkModelDriverAdmissionRequest *request,
    const SparkModelDriverCacheLane *lane)
{
	return (kvpc_tx_req_eq(&owner->request, request) != 0u &&
	        kvpc_lane_eq(&owner->lane, lane) != 0u) ? 1u : 0u;
}

static void kvpc_tx_next_epoch(SparkKvLaneTransactions *transactions)
{
	uint32_t index;
	transactions->validation_epoch++;
	if (transactions->validation_epoch == 0u) {
		for (index = 0u; index < transactions->cache->sequence_capacity; index++) {
			transactions->lanes[index].validation_epoch = 0u;
		}
		transactions->validation_epoch = 1u;
	}
}

static uint32_t kvpc_tx_handles_ok(const SparkKvLaneTransactions *tx)
{
	if (tx == 0 || kvpc_valid(tx->cache) == 0u || tx->lanes == 0) {
		return 0u;
	}
	return (tx->logical_pages != 0 && tx->physical_pages != 0 && tx->page_capacity != 0u)
	    ? 1u : 0u;
}

static SparkStatus kvpc_tx_validate(
    SparkKvLaneTransactions *transactions,
    const SparkModelDriverAdmissionRequest *request)
{
	uint32_t index;
	if (kvpc_tx_handles_ok(transactions) == 0u || request == 0 || request->program_id == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (request->cache_lane_count == 0u ||
	    request->cache_lane_count > transactions->cache->sequence_capacity ||
	    SparkModelDriverAdmissionRequestIsValid(request) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	kvpc_tx_next_epoch(transactions);
	for (index = 0u; index < request->cache_lane_count; index++) {
		uint32_t slot = request->cache_lanes[index].resident_sequence_slot;
		if (slot >= transactions->cache->sequence_capacity ||
		    transactions->lanes[slot].validation_epoch == transactions->validation_epoch) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		transactions->lanes[slot].validation_epoch = transactions->validation_epoch;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_tx_abort(
    SparkKvLaneTransactions *transactions,
    SparkKvLaneTransaction *owner)
{
	uint64_t offset = (uint64_t)owner->lane.resident_sequence_slot * transactions->page_capacity;
	SparkStatus status = SparkKvCacheArenaUnpinResidentTable(
	    transactions->cache->kv_cache_arena,
	    transactions->logical_pages + offset, owner->page_count);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	owner->page_count = 0u;
	status = SparkPcacheRollbackTx(transactions->cache, &owner->lane, owner->mutation_flags);
	if (status == SPARK_STATUS_OK) {
		owner->phase = SPARK_KV_LANE_TRANSACTION_EMPTY;
	}
	SPARK_RETURN(status);
}

static SparkStatus kvpc_tx_require(
    SparkKvLaneTransactions *transactions,
    const SparkModelDriverAdmissionRequest *request,
    uint32_t phase)
{
	uint32_t index;
	for (index = 0u; index < request->cache_lane_count; index++) {
		const SparkModelDriverCacheLane *lane = &request->cache_lanes[index];
		SparkKvLaneTransaction *owner = &transactions->lanes[lane->resident_sequence_slot];
		if (owner->phase != phase) {
#ifdef DEBUG
			fprintf(
			    stderr,
			    "ADMIT9-KVPHASE slot=%" PRIu32 " owner_phase=%" PRIu32
			    " want_phase=%" PRIu32 " owner_req=%" PRIu64 " owner_seq=%" PRIu64
			    " req=%" PRIu64 " seq=%" PRIu64 " pos=%" PRIu64 "\n",
			    lane->resident_sequence_slot, owner->phase, phase,
			    owner->request.request_id, owner->lane.sequence_id,
			    request->request_id, request->sequence_id, lane->sequence_position);
#endif
			SPARK_FAIL(owner->phase == SPARK_KV_LANE_TRANSACTION_EMPTY
			               ? SPARK_STATUS_VALIDATION_FAILED : SPARK_STATUS_BUSY);
		}
		if (kvpc_tx_matches(owner, request, lane) == 0u) {
#ifdef DEBUG
			fprintf(
			    stderr,
			    "ADMIT9-KVMATCH slot=%" PRIu32 " owner_req=%" PRIu64
			    " owner_sub=%" PRIu64 " owner_seq=%" PRIu64 " req=%" PRIu64
			    " sub=%" PRIu64 " seq=%" PRIu64 " phase=%" PRIu32 "\n",
			    lane->resident_sequence_slot, owner->request.request_id,
			    owner->request.submission_id, owner->request.sequence_id,
			    request->request_id, request->submission_id,
			    request->sequence_id, owner->phase);
#endif
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		}
	}
	return SPARK_STATUS_OK;
}

static uint32_t kvpc_tx_lane_needs_warm(
    const SparkKvPageCache *cache,
    const SparkModelDriverCacheLane *lane)
{
	if ((lane->flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX) == 0u ||
	    lane->prefix_token_count == 0u) {
		return 0u;
	}
	return cache->sequences[lane->resident_sequence_slot].sequence_id != lane->sequence_id
	    ? 1u : 0u;
}

static SparkStatus kvpc_tx_warm_shared(
    SparkKvPageCache *cache,
    const SparkModelDriverAdmissionRequest *request)
{
	uint32_t index;
	if (cache->shared_index == 0) {
		return SPARK_STATUS_OK;
	}
	for (index = 0u; index < request->cache_lane_count; index++) {
		const SparkModelDriverCacheLane *lane = &request->cache_lanes[index];
		SparkStatus status;
		if (kvpc_tx_lane_needs_warm(cache, lane) == 0u) {
			continue;
		}
		status = SparkPcacheImportShared(cache, &lane->prefix_identity, lane->prefix_token_count);
		if (status != SPARK_STATUS_OK && status != SPARK_STATUS_NOT_FOUND) {
			SPARK_RETURN(status);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_tx_warm_prefixes(
    SparkKvLaneTransactions *transactions,
    const SparkModelDriverAdmissionRequest *request)
{
	SparkKvPageCache *cache = transactions->cache;
	uint32_t index;
	SparkStatus status = kvpc_tx_warm_shared(cache, request);
	if (status != SPARK_STATUS_OK || cache->snapshot == 0 || transactions->restore_async != 0u) {
		return status;
	}
	for (index = 0u; index < request->cache_lane_count; index++) {
		const SparkModelDriverCacheLane *lane = &request->cache_lanes[index];
		if (kvpc_tx_lane_needs_warm(cache, lane) == 0u) {
			continue;
		}
		status = SparkPcacheRestorePrefix(cache, &lane->prefix_identity, lane->prefix_token_count);
		if (status != SPARK_STATUS_OK && status != SPARK_STATUS_NOT_FOUND) {
			SPARK_RETURN(status);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_tx_prep_one(
    SparkKvLaneTransactions *transactions,
    const SparkModelDriverAdmissionRequest *request,
    const SparkModelDriverCacheLane *lane)
{
	SparkKvLaneTransaction *owner = &transactions->lanes[lane->resident_sequence_slot];
	uint64_t offset = (uint64_t)lane->resident_sequence_slot * transactions->page_capacity;
	SparkStatus status;
	if (lane->block_identity_count > SPARK_KV_PAGE_CACHE_MAX_MUTABLE_PAGES - 1u ||
	    (lane->block_identity_count != 0u && lane->block_identities == 0)) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	SparkKvPageCachePinnedSpec spec = {
	    .lane = lane,
	    .logical_pages = transactions->logical_pages + offset,
	    .physical_pages = transactions->physical_pages + offset,
	    .page_capacity = transactions->page_capacity,
	    .reserved0 = 0u,
	    .page_count_out = &owner->page_count,
	    .mutation_flags_out = &owner->mutation_flags,
	};
	status = SparkPcacheBeginPinned(transactions->cache, &spec);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	owner->request = *request;
	owner->request.cache_lanes = 0;
	owner->lane = *lane;
	if (lane->block_identity_count != 0u) {
		memcpy(
		    owner->block_identities, lane->block_identities,
		    (size_t)lane->block_identity_count * sizeof(*lane->block_identities));
	}
	owner->lane.block_identities = lane->block_identity_count != 0u ? owner->block_identities : 0;
	owner->phase = SPARK_KV_LANE_TRANSACTION_PREPARED;
	owner->prepared_since_ns = SparkMonotonicNs();
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_tx_prep_lanes(
    SparkKvLaneTransactions *transactions,
    const SparkModelDriverAdmissionRequest *request)
{
	uint32_t index;
	uint32_t owned = 0u;
	SparkStatus status = SPARK_STATUS_OK;
	for (index = 0u; index < request->cache_lane_count; index++) {
		uint32_t slot = request->cache_lanes[index].resident_sequence_slot;
		if (transactions->lanes[slot].phase != SPARK_KV_LANE_TRANSACTION_EMPTY) {
			owned++;
		}
	}
	if (owned != 0u) {
		if (owned != request->cache_lane_count) {
			SPARK_FAIL(SPARK_STATUS_BUSY);
		}
		return kvpc_tx_require(transactions, request, SPARK_KV_LANE_TRANSACTION_PREPARED);
	}
	status = kvpc_tx_warm_prefixes(transactions, request);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	for (index = 0u; index < request->cache_lane_count; index++) {
		status = kvpc_tx_prep_one(transactions, request, &request->cache_lanes[index]);
		if (status != SPARK_STATUS_OK) {
			break;
		}
	}
	if (index == request->cache_lane_count) {
		return SPARK_STATUS_OK;
	}
	while (index != 0u) {
		uint32_t slot;
		SparkStatus rollback;
		index--;
		slot = request->cache_lanes[index].resident_sequence_slot;
		rollback = kvpc_tx_abort(transactions, &transactions->lanes[slot]);
		if (rollback != SPARK_STATUS_OK) {
			status = rollback;
		}
	}
	SPARK_RETURN(status);
}

static uint32_t kvpc_tx_slot_in_req(
    const SparkModelDriverAdmissionRequest *request,
    uint32_t slot)
{
	uint32_t index;
	for (index = 0u; index < request->cache_lane_count; index++) {
		if (request->cache_lanes[index].resident_sequence_slot == slot) {
			return 1u;
		}
	}
	return 0u;
}

static uint32_t kvpc_tx_new_can_wait(
    const SparkKvLaneTransactions *transactions,
    const SparkModelDriverAdmissionRequest *request)
{
	uint32_t slot;
	uint32_t index;
	for (index = 0u; index < request->cache_lane_count; index++) {
		uint32_t rslot = request->cache_lanes[index].resident_sequence_slot;
		if (transactions->cache->sequences[rslot].sequence_id ==
		    request->cache_lanes[index].sequence_id) {
			return 0u;
		}
	}
	for (slot = 0u; slot < transactions->cache->sequence_capacity; slot++) {
		if (transactions->cache->sequences[slot].sequence_id != 0u &&
		    kvpc_tx_slot_in_req(request, slot) == 0u) {
			return 1u;
		}
	}
	return 0u;
}

static SparkStatus kvpc_tx_prepare(
    SparkKvLaneTransactions *transactions,
    const SparkModelDriverAdmissionRequest *request)
{
	uint64_t full_before = transactions->cache->backing_full_count;
	uint64_t stalls_before = transactions->cache->kv_cache_arena->park_stall_count;
	SparkStatus status = kvpc_tx_prep_lanes(transactions, request);
	uint32_t full = (status == SPARK_STATUS_CAPACITY_EXCEEDED &&
	                 transactions->cache->backing_full_count != full_before) ? 1u : 0u;
	uint32_t stalled = (status == SPARK_STATUS_IO_ERROR &&
	                    transactions->cache->kv_cache_arena->park_stall_count != stalls_before)
	    ? 1u : 0u;
	if ((full == 0u && stalled == 0u) || kvpc_tx_new_can_wait(transactions, request) == 0u) {
		return status;
	}
	if (full != 0u) {
		transactions->cache->backing_full_queued_count++;
	} else {
		transactions->cache->park_stall_queued_count++;
	}
	return SPARK_STATUS_BUSY;
}

static SparkStatus kvpc_tx_release(
    SparkKvLaneTransactions *transactions,
    const SparkModelDriverAdmissionRequest *request)
{
	uint32_t index;
	for (index = 0u; index < request->cache_lane_count; index++) {
		const SparkModelDriverCacheLane *lane = &request->cache_lanes[index];
		uint64_t bound = transactions->cache->sequences[lane->resident_sequence_slot].sequence_id;
		if (transactions->lanes[lane->resident_sequence_slot].phase !=
		    SPARK_KV_LANE_TRANSACTION_EMPTY) {
			SPARK_FAIL(SPARK_STATUS_BUSY);
		}
		if (bound != lane->sequence_id && bound != 0u) {
			SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
		}
	}
	for (index = 0u; index < request->cache_lane_count; index++) {
		const SparkModelDriverCacheLane *lane = &request->cache_lanes[index];
		SparkStatus status;
		if (transactions->cache->sequences[lane->resident_sequence_slot].sequence_id == 0u) {
			continue;
		}
		kvpc_mark_save(transactions->cache, lane->resident_sequence_slot);
		status = SparkPcacheReleaseLane(
		    transactions->cache, lane->resident_sequence_slot, lane->sequence_id);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	return SPARK_STATUS_OK;
}

static uint32_t kvpc_tx_any_active(
    const SparkKvLaneTransactions *transactions,
    const SparkModelDriverAdmissionRequest *request)
{
	uint32_t index;
	for (index = 0u; index < request->cache_lane_count; index++) {
		uint32_t slot = request->cache_lanes[index].resident_sequence_slot;
		if (transactions->lanes[slot].phase != SPARK_KV_LANE_TRANSACTION_EMPTY) {
			return 1u;
		}
	}
	return 0u;
}

static SparkStatus kvpc_tx_apply_phase(
    SparkKvLaneTransactions *transactions,
    const SparkModelDriverAdmissionRequest *request)
{
	uint32_t index;
	SparkStatus result = SPARK_STATUS_OK;
	for (index = 0u; index < request->cache_lane_count; index++) {
		uint32_t slot = request->cache_lanes[index].resident_sequence_slot;
		SparkKvLaneTransaction *owner = &transactions->lanes[slot];
		if (request->admission_flags == SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) {
			SparkStatus status = kvpc_tx_abort(transactions, owner);
			if (result == SPARK_STATUS_OK) {
				result = status;
			}
		} else if (request->admission_flags == SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT) {
			owner->phase = SPARK_KV_LANE_TRANSACTION_COMMITTED;
		}
	}
	return result;
}

static SparkStatus kvpc_tx_commit_or_abort(
    SparkKvLaneTransactions *transactions,
    const SparkModelDriverAdmissionRequest *request)
{
	uint32_t phase = request->admission_flags == SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT
	    ? SPARK_KV_LANE_TRANSACTION_PREPARED
	    : SPARK_KV_LANE_TRANSACTION_COMMITTED;
	SparkStatus status;
	if (request->admission_flags == SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) {
		if (kvpc_tx_any_active(transactions, request) == 0u) {
			return SPARK_STATUS_OK;
		}
		phase = transactions->lanes[request->cache_lanes[0].resident_sequence_slot].phase;
	}
	if (phase != SPARK_KV_LANE_TRANSACTION_PREPARED &&
	    phase != SPARK_KV_LANE_TRANSACTION_COMMITTED) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	status = kvpc_tx_require(transactions, request, phase);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	return kvpc_tx_apply_phase(transactions, request);
}

SparkStatus SparkKvLaneTransactionsAdmit(
    SparkKvLaneTransactions *transactions,
    const SparkModelDriverAdmissionRequest *request)
{
	SparkStatus status = kvpc_tx_validate(transactions, request);
	if (status == SPARK_STATUS_OK && transactions->cache->device_copy.retire_copies != 0) {
		status = transactions->cache->device_copy.retire_copies(
		    transactions->cache->device_copy.context, 0u);
	}
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	transactions->cache->admission_priority = request->priority;
	transactions->cache->admission_deadline_ns = request->deadline_time_ns;
	if ((request->frame_flags & SPARK_MODEL_DRIVER_FRAME_FLAG_CACHE_RELEASE) != 0u) {
		return request->admission_flags == 0u
		    ? kvpc_tx_release(transactions, request)
		    : SPARK_STATUS_INVALID_ARGUMENT;
	}
	if (request->admission_flags == SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE) {
		return kvpc_tx_prepare(transactions, request);
	}
	return kvpc_tx_commit_or_abort(transactions, request);
}

SparkStatus SparkKvLaneTransactionsClaim(
    SparkKvLaneTransactions *transactions,
    const SparkModelDriverFrame *frame)
{
	SparkModelDriverAdmissionRequest request;
	uint32_t index;
	uint32_t slot;
	SparkStatus status;
	if (kvpc_tx_handles_ok(transactions) == 0u || frame == 0 ||
	    frame->cache_lanes == 0 || frame->cache_lane_count == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	slot = frame->cache_lanes[0].resident_sequence_slot;
	if (slot >= transactions->cache->sequence_capacity) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	request = transactions->lanes[slot].request;
	request.submission_id = frame->driver_dispatch_cookie1;
	request.control_generation = frame->driver_dispatch_generation;
	request.transaction_id = frame->driver_dispatch_cookie0;
	request.program_id = frame->program_id;
	request.request_id = frame->request_id;
	request.sequence_id = frame->sequence_id;
	request.sequence_position = frame->sequence_position;
	request.deadline_time_ns = frame->deadline_time_ns;
	request.active_slot_count = frame->active_slot_count;
	request.new_token_count = frame->new_token_count;
	request.priority = frame->priority;
	request.frame_flags = frame->flags & ~SPARK_MODEL_DRIVER_FRAME_FLAG_DRIVER_DISPATCH_SLOT_VALID;
	request.admission_flags = 0u;
	request.residency = frame->residency;
	request.cache_lanes = frame->cache_lanes;
	request.cache_lane_count = frame->cache_lane_count;
	status = kvpc_tx_validate(transactions, &request);
	if (status == SPARK_STATUS_OK) {
		status = kvpc_tx_require(transactions, &request, SPARK_KV_LANE_TRANSACTION_COMMITTED);
	}
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	for (index = 0u; index < frame->cache_lane_count; index++) {
		uint32_t rslot = frame->cache_lanes[index].resident_sequence_slot;
		transactions->lanes[rslot].phase = SPARK_KV_LANE_TRANSACTION_EXECUTING;
		transactions->lanes[rslot].executing_since_ns = SparkMonotonicNs();
	}
	return SPARK_STATUS_OK;
}

static SparkStatus kvpc_tx_complete_exec(
    SparkKvLaneTransactions *transactions,
    uint32_t resident_slot,
    SparkModelDriverCacheLane *lane,
    uint32_t extra_tokens,
    const uint64_t *kept_context)
{
	SparkKvLaneTransaction *owner = &transactions->lanes[resident_slot];
	SparkStatus status;
	if (extra_tokens > UINT32_MAX - lane->context_token_count) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	if (((lane->flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_VERIFY) != 0u) != (kept_context != 0)) {
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	lane->context_token_count += extra_tokens;
	transactions->cache->admission_priority = owner->request.priority;
	transactions->cache->admission_deadline_ns = owner->request.deadline_time_ns;
	status = kept_context != 0
	    ? SparkPcacheCompleteVerify(transactions->cache, lane, *kept_context)
	    : SparkPcacheCompleteLane(transactions->cache, lane);
	if (status == SPARK_STATUS_OK &&
	    (lane->flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH) != 0u) {
		kvpc_mark_save(transactions->cache, resident_slot);
	}
	return status;
}

static SparkStatus kvpc_tx_finish_one(
    SparkKvLaneTransactions *transactions,
    uint32_t resident_slot,
    SparkStatus execution_status,
    uint32_t extra_tokens,
    const uint64_t *kept_context)
{
	SparkKvLaneTransaction *owner;
	SparkModelDriverCacheLane lane;
	SparkStatus status;
	uint64_t offset;
	if (kvpc_tx_handles_ok(transactions) == 0u ||
	    resident_slot >= transactions->cache->sequence_capacity) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	owner = &transactions->lanes[resident_slot];
	if (owner->phase != SPARK_KV_LANE_TRANSACTION_EXECUTING) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	offset = (uint64_t)resident_slot * transactions->page_capacity;
	status = SparkKvCacheArenaUnpinResidentTable(
	    transactions->cache->kv_cache_arena,
	    transactions->logical_pages + offset, owner->page_count);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	owner->page_count = 0u;
	lane = owner->lane;
	status = execution_status;
	if (status == SPARK_STATUS_OK) {
		status = kvpc_tx_complete_exec(
		    transactions, resident_slot, &lane, extra_tokens, kept_context);
	}
	if (status != SPARK_STATUS_OK) {
		SparkStatus rel = SparkPcacheReleaseLane(
		    transactions->cache, resident_slot, lane.sequence_id);
		if (rel != SPARK_STATUS_OK) {
			return rel;
		}
	}
	owner->phase = SPARK_KV_LANE_TRANSACTION_EMPTY;
	SPARK_RETURN(status);
}

static SparkStatus kvpc_tx_discard_completed(
    SparkKvLaneTransactions *transactions,
    const uint32_t *resident_slots,
    uint32_t lane_count,
    SparkStatus failure)
{
	uint32_t index;
	for (index = 0u; index < lane_count; index++) {
		uint32_t slot = resident_slots[index];
		SparkKvLaneTransaction *owner = &transactions->lanes[slot];
		SparkStatus status;
		if (owner->phase != SPARK_KV_LANE_TRANSACTION_EMPTY ||
		    transactions->cache->sequences[slot].sequence_id == 0u) {
			continue;
		}
		status = SparkPcacheReleaseLane(transactions->cache, slot, owner->lane.sequence_id);
		if (status != SPARK_STATUS_OK) {
			owner->phase = SPARK_KV_LANE_TRANSACTION_EXECUTING;
			failure = status;
		}
	}
	return failure;
}

static SparkStatus kvpc_tx_validate_finish(
    SparkKvLaneTransactions *transactions,
    const uint32_t *resident_slots,
    uint32_t lane_count)
{
	const SparkModelDriverAdmissionRequest *request;
	uint32_t index;
	if (kvpc_tx_handles_ok(transactions) == 0u || resident_slots == 0 || lane_count == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (lane_count > transactions->cache->sequence_capacity ||
	    resident_slots[0] >= transactions->cache->sequence_capacity) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	request = &transactions->lanes[resident_slots[0]].request;
	if (request->cache_lane_count != lane_count) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	kvpc_tx_next_epoch(transactions);
	for (index = 0u; index < lane_count; index++) {
		uint32_t slot = resident_slots[index];
		if (slot >= transactions->cache->sequence_capacity ||
		    transactions->lanes[slot].phase != SPARK_KV_LANE_TRANSACTION_EXECUTING ||
		    transactions->lanes[slot].validation_epoch == transactions->validation_epoch) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		if (kvpc_tx_matches(
		        &transactions->lanes[slot], request, &transactions->lanes[slot].lane) == 0u) {
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		}
		transactions->lanes[slot].validation_epoch = transactions->validation_epoch;
	}
	return SPARK_STATUS_OK;
}

typedef struct KvPcFinishBatch {
	const uint32_t *resident_slots;
	uint32_t lane_count;
	SparkStatus execution_status;
	uint32_t extra_tokens;
	const uint64_t *kept_contexts;
} KvPcFinishBatch;

static SparkStatus kvpc_tx_finish_lanes(
    SparkKvLaneTransactions *transactions,
    const KvPcFinishBatch *batch)
{
	uint32_t index;
	SparkStatus result = batch->execution_status;
	SparkStatus status = kvpc_tx_validate_finish(
	    transactions, batch->resident_slots, batch->lane_count);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	for (index = 0u; index < batch->lane_count; index++) {
		const uint64_t *kept = batch->kept_contexts != 0 ? &batch->kept_contexts[index] : 0;
		status = kvpc_tx_finish_one(
		    transactions, batch->resident_slots[index],
		    batch->execution_status, batch->extra_tokens, kept);
		if (result == SPARK_STATUS_OK) {
			result = status;
		}
	}
	if (result != SPARK_STATUS_OK) {
		return kvpc_tx_discard_completed(
		    transactions, batch->resident_slots, batch->lane_count, result);
	}
	return result;
}

SparkStatus SparkKvLaneTransactionsFinish(
    SparkKvLaneTransactions *transactions,
    const uint32_t *resident_slots,
    uint32_t lane_count,
    SparkStatus execution_status,
    uint32_t extra_tokens)
{
	KvPcFinishBatch batch = {
	    .resident_slots = resident_slots,
	    .lane_count = lane_count,
	    .execution_status = execution_status,
	    .extra_tokens = extra_tokens,
	    .kept_contexts = 0,
	};
	return kvpc_tx_finish_lanes(transactions, &batch);
}

SparkStatus SparkLaneFinishVerify(
    SparkKvLaneTransactions *transactions,
    const uint32_t *resident_slots,
    uint32_t lane_count,
    SparkStatus execution_status,
    const uint64_t *kept_contexts)
{
	if (kept_contexts == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	KvPcFinishBatch batch = {
	    .resident_slots = resident_slots,
	    .lane_count = lane_count,
	    .execution_status = execution_status,
	    .extra_tokens = 0u,
	    .kept_contexts = kept_contexts,
	};
	return kvpc_tx_finish_lanes(transactions, &batch);
}

static SparkStatus kvpc_evict_unref_chains(SparkKvPageCache *cache)
{
	uint32_t index;
	for (index = 0u; index < cache->entry_capacity; index++) {
		uint32_t entry = index;
		while (entry != SPARK_KV_PAGE_CACHE_NO_INDEX &&
		       (cache->entries[entry].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) != 0u &&
		       cache->entries[entry].reference_count == 0u) {
			uint32_t parent = cache->entries[entry].parent_entry_index;
			SparkStatus status = kvpc_evict_entry(cache, entry);
			if (status != SPARK_STATUS_OK) {
				SPARK_RETURN(status);
			}
			entry = parent;
		}
	}
	for (index = 0u; index < cache->entry_capacity; index++) {
		if ((cache->entries[index].flags & SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID) != 0u) {
			SPARK_FAIL(SPARK_STATUS_BUSY);
		}
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkPcacheReleaseSeqs(SparkKvPageCache *cache)
{
	uint32_t slot;
	if (kvpc_valid(cache) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	for (slot = 0u; slot < cache->sequence_capacity; slot++) {
		if (cache->sequences[slot].sequence_id != 0u) {
			SparkStatus status = SparkPcacheReleaseLane(
			    cache, slot, cache->sequences[slot].sequence_id);
			if (status != SPARK_STATUS_OK) {
				SPARK_RETURN(status);
			}
		}
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkPcacheReleaseAll(SparkKvPageCache *cache)
{
	SparkStatus status = SparkPcacheReleaseSeqs(cache);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	return kvpc_evict_unref_chains(cache);
}

SparkStatus SparkKvLaneTransactionsReset(SparkKvLaneTransactions *transactions)
{
	SparkKvPageCache *cache;
	uint32_t slot;
	if (kvpc_tx_handles_ok(transactions) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	cache = transactions->cache;
	for (slot = 0u; slot < cache->sequence_capacity; slot++) {
		if (transactions->lanes[slot].phase >= SPARK_KV_LANE_TRANSACTION_EXECUTING) {
			SPARK_FAIL(SPARK_STATUS_BUSY);
		}
	}
	if (cache->snapshot != 0 && cache->snapshot->in_flight != 0u) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	for (slot = 0u; slot < cache->sequence_capacity; slot++) {
		if (transactions->lanes[slot].phase != SPARK_KV_LANE_TRANSACTION_EMPTY) {
			SparkStatus status = kvpc_tx_abort(transactions, &transactions->lanes[slot]);
			if (status != SPARK_STATUS_OK) {
				SPARK_RETURN(status);
			}
		}
	}
	if (cache->device_copy.retire_copies != 0) {
		SparkStatus status = cache->device_copy.retire_copies(
		    cache->device_copy.context, 1u);
		if (status != SPARK_STATUS_OK) {
			SPARK_RETURN(status);
		}
	}
	return SparkPcacheReleaseSeqs(cache);
}

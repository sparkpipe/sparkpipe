#ifndef SPARKPIPE_STAGE_KV_CAPTURE_H
#define SPARKPIPE_STAGE_KV_CAPTURE_H

#include "stage_kv_recurrent.h"

static uint32_t KvLaneKeepsState(uint32_t flags)
{
	uint32_t mask = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH |
		SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS;
	return (flags & mask) == SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH ;
}

static SparkStatus KvCollectWrites(SparkStageKvBinding *b, const uint32_t *slots,
	uint32_t lane_count, SparkStageKvStateJob *jobs, uint32_t *count_out)
{
	uint32_t count = 0u;
	*count_out = 0u;
	for ( uint32_t i = 0u; i < lane_count; ++i ) {
		uint32_t slot = slots[i];
		if ( slot >= b->resident_sequence_capacity )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		const SparkKvLaneTransaction *owner = &b->lanes[slot];
		if ( KvLaneKeepsState(owner->lane.flags) &&
			!(b->lane_state_flags[slot] & SPARK_STAGE_KV_LANE_STATE_CAPTURED) ) {
			fprintf(stderr, "%s kv binding refused: lane %u publishes without captured recurrent state\n",
				b->module_tag, slot);
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		}
		if ( (b->lane_state_flags[slot] & SPARK_STAGE_KV_LANE_STATE_RESTORE_READY) ) {
			fprintf(stderr, "%s kv binding refused: lane %u finished without applying its restored "
				"recurrent state\n", b->module_tag, slot);
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		}
		if ( !KvLaneKeepsState(owner->lane.flags) )
			continue;
		uint32_t page = KvTerminalMutablePage(&b->page_cache.sequences[slot]);
		if ( page >= b->logical_page_count )
			SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
		jobs[count++] = (SparkStageKvStateJob){ slot, page, b->blocks[page].generation, SPARK_STATUS_OK, 0u };
	}
	*count_out = count;
	return SPARK_STATUS_OK;
}

static SparkStatus KvWriteJobFrom(SparkStageKvBinding *b, const SparkStageKvStateJob *job,
	const uint8_t *source, uint32_t site, uint64_t *held)
{
	uint32_t demotions = 0u;
	SparkStatus st = KvStateWriteFrom(b, job, source);
	while ( st == SPARK_STATUS_CAPACITY_EXCEEDED ) {
		KvBindLock(b, held);
		SparkStatus demoted = SparkKvPageCacheDemoteState(&b->page_cache, 0, 0u);
		KvBindUnlock(b, site, *held);
		if ( demoted ) {
			fprintf(stderr, "%s kv binding state store full: page %u has no record slot after %u "
				"demotions, every other record is in use by a lane or a save status=%s\n",
				b->module_tag, job->page, demotions, SparkStatusToString(demoted));
			SPARK_RETURN(demoted);
		}
		demotions++;
		st = KvStateWriteFrom(b, job, source);
	}
	if ( st ) {
		fprintf(stderr, "%s kv binding state record write failed page=%u status=%u\n",
			b->module_tag, job->page, (uint32_t)st);
	} else {
		KvBindLock(b, held);
		SparkKvPageCacheSpillStates(&b->page_cache);
		KvTrimStateStore(b, KvStateKeepLimit(b));
		KvBindUnlock(b, site, *held);
	}
	SPARK_RETURN(st);
}

static uint32_t KvLaneStages(uint32_t flags)
{
	uint32_t staged = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH |
		SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STAGED;
	return (flags & staged) == staged ;
}

static void KvStageLanes(SparkStageKvBinding *b, const uint32_t *slots, uint32_t lane_count)
{
	for ( uint32_t i = 0u; i < lane_count; ++i ) {
		uint32_t slot = slots[i];
		if ( slot >= b->resident_sequence_capacity )
			continue;
		const SparkKvLaneTransaction *owner = &b->lanes[slot];
		if ( !(owner->lane.flags & SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH) )
			continue;
		b->lane_staged_pages[slot] = SPARK_KV_CACHE_NO_BLOCK;
		uint32_t page = KvTerminalMutablePage(&b->page_cache.sequences[slot]);
		if ( !KvLaneStages(owner->lane.flags) || page >= b->logical_page_count ) {
			KvReclaimStagedSlot(b, slot);
			continue;
		}
		b->lane_staged_pages[slot] = page;
		b->lane_staged_generations[slot] = b->blocks[page].generation;
		b->lane_staged_sequences[slot] = owner->lane.sequence_id;
	}
}

static uint32_t KvStagedEntryValid(const SparkStageKvBinding *b, uint32_t slot,
	uint32_t page, uint64_t seq_id)
{
	uint32_t req_flags = SPARK_KV_PAGE_CACHE_ENTRY_FLAG_VALID |
		SPARK_KV_PAGE_CACHE_ENTRY_FLAG_STATELESS;
	if ( page >= b->logical_page_count || b->lane_staged_sequences[slot] != seq_id )
		return 0u;
	uint32_t entry = b->page_cache.entry_indices_by_logical_page[page];
	if ( entry == SPARK_KV_PAGE_CACHE_NO_INDEX ||
		b->blocks[page].generation != b->lane_staged_generations[slot] )
		return 0u;
	return (b->page_cache.entries[entry].flags & req_flags) == req_flags ;
}

static uint32_t KvCommitOneStaged(SparkStageKvBinding *b, uint32_t slot, uint64_t seq_id, uint64_t *held)
{
	uint32_t page = b->lane_staged_pages[slot];
	b->lane_staged_pages[slot] = SPARK_KV_CACHE_NO_BLOCK;
	uint32_t in_map = b->lane_staged_in_map ? b->lane_staged_in_map[slot] : 0u;
	uint8_t *src = in_map
		? (b->staged_map + (uint64_t)slot * b->staged_slot_stride) : KvLaneState(b, slot);
	if ( !KvStagedEntryValid(b, slot, page, seq_id) || !src ) {
		KvReclaimStagedSlot(b, slot);
		atomic_fetch_add(&b->recurrent_staged_drops, 1u);
		return 1u;
	}
	const SparkStageKvStateJob job = { slot, page, b->lane_staged_generations[slot], SPARK_STATUS_OK, 0u };
	uint64_t reset = b->reset_generation;
	b->lane_state_in_use[slot]++;
	KvBindUnlock(b, SPARK_STAGE_KV_LOCK_SITE_ADMIT, *held);
	SparkStatus st = KvWriteJobFrom(b, &job, src, SPARK_STAGE_KV_LOCK_SITE_ADMIT, held);
	KvBindLock(b, held);
	b->lane_state_in_use[slot]--;
	KvReclaimStagedSlot(b, slot);
	if ( b->reset_generation != reset ) {
		KvLaneForgets(b, slot);
		fprintf(stderr, "%s kv binding staged checkpoint of lane %u raced a reset and is dropped\n",
			b->module_tag, slot);
		return 0u;
	}
	if ( !in_map )
		!st ? KvLaneHolds(b, &job) : KvLaneForgets(b, slot);
	if ( !st )
		st = b->blocks[page].generation == job.generation
			? SparkKvPageCachePromoteState(&b->page_cache, page) : SPARK_STATUS_NOT_FOUND;
	if ( !st ) {
		atomic_fetch_add(&b->recurrent_staged_commits, 1u);
	} else {
		atomic_fetch_add(&b->recurrent_staged_drops, 1u);
		fprintf(stderr, "%s kv binding staged checkpoint of lane %u page %u failed status=%u; "
			"the page stays stateless\n", b->module_tag, slot, page, (uint32_t)st);
	}
	return 1u;
}

static void KvCommitStaged(SparkStageKvBinding *b,
	const SparkModelDriverAdmissionRequest *req, uint64_t *held)
{
	for ( uint32_t i = 0u; i < req->cache_lane_count; ++i ) {
		uint32_t slot = req->cache_lanes[i].resident_sequence_slot;
		if ( slot >= b->resident_sequence_capacity ||
			b->lane_staged_pages[slot] == SPARK_KV_CACHE_NO_BLOCK )
			continue;
		if ( !KvCommitOneStaged(b, slot, req->cache_lanes[i].sequence_id, held) )
			return;
	}
}

typedef struct KvWriteBatchCtx {
	SparkStageKvStateJob *jobs;
	uint32_t count, site;
	uint64_t *held;
	uint32_t *raced;
} KvWriteBatchCtx;

static SparkStatus KvExecStateWrites(SparkStageKvBinding *b, const KvWriteBatchCtx *ctx)
{
	uint64_t reset = b->reset_generation;
	for ( uint32_t i = 0u; i < ctx->count; ++i )
		b->lane_state_in_use[ctx->jobs[i].slot]++;
	KvBindUnlock(b, ctx->site, *ctx->held);
	uint64_t start = SparkMonotonicNs();
	SparkStatus res = SPARK_STATUS_OK;
	uint32_t attempted = 0u;
	for ( uint32_t i = 0u; i < ctx->count && !res; ++i ) {
		res = KvWriteJobFrom(b, &ctx->jobs[i], KvLaneState(b, ctx->jobs[i].slot), ctx->site, ctx->held);
		ctx->jobs[i].status = res;
		attempted = i + 1u;
	}
	atomic_fetch_add(&b->recurrent_capture_ns, SparkMonotonicNs() - start);
	KvBindLock(b, ctx->held);
	for ( uint32_t i = 0u; i < ctx->count; ++i )
		b->lane_state_in_use[ctx->jobs[i].slot]--;
	if ( b->reset_generation != reset ) {
		for ( uint32_t i = 0u; i < ctx->count; ++i ) {
			KvReclaimStagedSlot(b, ctx->jobs[i].slot);
			KvLaneForgets(b, ctx->jobs[i].slot);
		}
		*ctx->raced = 1u;
		fprintf(stderr, "%s kv binding refused: state restore for request %s raced a reset\n",
			b->module_tag, "finish");
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	for ( uint32_t i = 0u; i < attempted; ++i )
		!ctx->jobs[i].status ? KvLaneHolds(b, &ctx->jobs[i]) : KvLaneForgets(b, ctx->jobs[i].slot);
	if ( !res ) {
		atomic_fetch_add(&b->recurrent_captures, ctx->count);
		atomic_fetch_add(&b->recurrent_capture_bytes, (uint64_t)ctx->count * b->recurrent.lane_bytes);
	}
	SPARK_RETURN(res);
}

typedef struct KvWriteStatesReq {
	const uint32_t *slots;
	uint32_t lane_count;
	SparkStatus status;
	uint32_t site;
	uint64_t *held;
	uint32_t *raced;
} KvWriteStatesReq;

static SparkStatus KvBindWriteStates(SparkStageKvBinding *b, const KvWriteStatesReq *req)
{
	*req->raced = 0u;
	if ( req->status || !b->recurrent.lane_bytes )
		return req->status;
	KvStageLanes(b, req->slots, req->lane_count);
	SparkStageKvStateJob stack_jobs[SPARK_STAGE_KV_RESTORE_SLOTS];
	if ( req->lane_count > SPARK_STAGE_KV_RESTORE_SLOTS &&
		(req->lane_count > b->resident_sequence_capacity || !b->write_jobs_scratch) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SparkStageKvStateJob *jobs = req->lane_count <= SPARK_STAGE_KV_RESTORE_SLOTS
		? stack_jobs : (SparkStageKvStateJob *)b->write_jobs_scratch;
	if ( req->lane_count )
		memset(jobs, 0, (size_t)req->lane_count * sizeof(*jobs));
	uint32_t count = 0u;
	SparkStatus res = KvCollectWrites(b, req->slots, req->lane_count, jobs, &count);
	if ( !res && count ) {
		const KvWriteBatchCtx ctx = { jobs, count, req->site, req->held, req->raced };
		res = KvExecStateWrites(b, &ctx);
	}
	SPARK_RETURN(res);
}

static void KvPersistCheckpoints(SparkStageKvBinding *b, const uint32_t *slots,
	uint32_t lane_count, SparkStatus status)
{
	if ( !b->recurrent.lane_bytes || status )
		return;
	for ( uint32_t i = 0u; i < lane_count; ++i ) {
		if ( slots[i] < b->resident_sequence_capacity &&
			(b->lane_state_flags[slots[i]] & SPARK_STAGE_KV_LANE_STATE_CAPTURED) )
			SparkKvPageCachePersistCheckpoint(&b->page_cache, slots[i]);
	}
}

typedef struct KvCapturePlan {
	uint8_t keeps[SPARK_STAGE_KV_RESTORE_SLOTS];
	uint32_t direct_slots[SPARK_STAGE_KV_RESTORE_SLOTS], bounce_slots[SPARK_STAGE_KV_RESTORE_SLOTS];
	SparkDeviceBuffer bounce_bufs[SPARK_STAGE_KV_STAGED_BOUNCE_SLOTS];
	uint32_t direct_count, bounce_count, direct_acquired, bounce_acquired, bounce_need;
	uint64_t reset;
} KvCapturePlan;

static void KvFinishBounceSlot(SparkStageKvBinding *b, uint32_t slot, uint32_t ok, uint32_t raced)
{
	if ( ok && !raced ) {
		KvLaneForgets(b, slot);
		b->lane_staged_in_map[slot] = 1u;
		return;
	}
	KvReclaimStagedSlot(b, slot);
	if ( raced )
		KvLaneForgets(b, slot);
}

static void KvFinishCaptureLocked(SparkStageKvBinding *b, const KvCapturePlan *p, SparkStatus *status)
{
	uint32_t raced = b->reset_generation != p->reset ? 1u : 0u;
	uint32_t ok = !*status ? 1u : 0u;
	if ( p->bounce_acquired ) {
		for ( uint32_t i = 0u; i < p->bounce_count; ++i )
			KvFinishBounceSlot(b, p->bounce_slots[i], ok, raced);
		KvReleaseStatesUse(b, p->bounce_slots, p->bounce_count);
	}
	if ( p->direct_acquired ) {
		for ( uint32_t i = 0u; raced && i < p->direct_count; ++i ) {
			b->lane_state_flags[p->direct_slots[i]] &= (uint8_t)~SPARK_STAGE_KV_LANE_STATE_CAPTURED;
			KvReclaimStagedSlot(b, p->direct_slots[i]);
			KvLaneForgets(b, p->direct_slots[i]);
		}
		KvReleaseStatesUse(b, p->direct_slots, p->direct_count);
	}
	if ( raced && ok )
		*status = SPARK_STATUS_VALIDATION_FAILED;
}

static SparkStatus KvClassifyCaptureLanes(const SparkStageKvBinding *b, const uint32_t *slots,
	uint32_t lane_count, const SparkDeviceQueue *queue, KvCapturePlan *p)
{
	for ( uint32_t i = 0u; i < lane_count; ++i ) {
		uint32_t slot = slots[i];
		if ( slot >= b->resident_sequence_capacity )
			return SPARK_STATUS_INVALID_ARGUMENT;
		if ( b->lanes[slot].phase != SPARK_KV_LANE_TRANSACTION_EXECUTING )
			continue;
		uint32_t flags = b->lanes[slot].lane.flags;
		if ( KvLaneKeepsState(flags) ) {
			p->keeps[p->direct_count] = 1u;
			p->direct_slots[p->direct_count++] = slot;
		} else if ( KvLaneStages(flags) ) {
			if ( b->lane_state_slots[slot].host || !b->staged_map || !queue ) {
				p->keeps[p->direct_count] = 0u;
				p->direct_slots[p->direct_count++] = slot;
			} else {
				p->bounce_slots[p->bounce_count++] = slot;
			}
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus KvCopyBounceChunks(SparkStageKvBinding *b, const KvCapturePlan *p,
	SparkDeviceQueue *queue)
{
	SparkStatus st = SPARK_STATUS_OK;
	for ( uint32_t base = 0u; base < p->bounce_count && !st; base += p->bounce_need ) {
		uint32_t rem = p->bounce_count - base, chunk = rem < p->bounce_need ? rem : p->bounce_need;
		for ( uint32_t k = 0u; k < chunk && !st; ++k ) {
			st = b->recurrent.copy(b->recurrent.context, SPARK_STAGE_KV_RECURRENT_TO_BUFFER,
				p->bounce_slots[base + k], (void *)(uintptr_t)p->bounce_bufs[k].device,
				b->recurrent.lane_bytes, queue);
		}
		if ( !st )
			st = KvBindDeviceStatus(b->module_tag,
				SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER), "kv_staged_bounce_wait");
		for ( uint32_t k = 0u; k < chunk && !st; ++k ) {
			uint8_t *dst = b->staged_map + (uint64_t)p->bounce_slots[base + k] * b->staged_slot_stride;
			KvParallelCopy(dst, (const uint8_t *)p->bounce_bufs[k].host, b->recurrent.lane_bytes);
		}
	}
	return st;
}

static SparkStatus KvAcquireCaptureBuffers(SparkStageKvBinding *b, KvCapturePlan *p, uint64_t *held)
{
	SparkStatus st = SPARK_STATUS_OK;
	if ( p->direct_count ) {
		st = KvAcquireLaneStates(b, p->direct_slots, p->direct_count,
			SPARK_STAGE_KV_LOCK_SITE_FINISH, held);
		p->direct_acquired = !st ? 1u : 0u;
	}
	if ( !st && p->bounce_count ) {
		KvTrimStateStore(b, KvStateKeepLimit(b));
		for ( uint32_t i = 0u; i < p->bounce_count; ++i )
			b->lane_state_in_use[p->bounce_slots[i]]++;
		p->bounce_acquired = 1u;
		p->bounce_need = p->bounce_count < SPARK_STAGE_KV_STAGED_BOUNCE_SLOTS
			? p->bounce_count : SPARK_STAGE_KV_STAGED_BOUNCE_SLOTS;
		st = KvAcquireStagedBounce(b, p->bounce_need,
			SPARK_STAGE_KV_LOCK_SITE_FINISH, held, p->bounce_bufs);
	}
	p->reset = b->reset_generation;
	for ( uint32_t i = 0u; !st && i < p->direct_count; ++i ) {
		if ( p->keeps[i] )
			b->lane_state_flags[p->direct_slots[i]] |= SPARK_STAGE_KV_LANE_STATE_CAPTURED;
		KvReclaimStagedSlot(b, p->direct_slots[i]);
		KvLaneForgets(b, p->direct_slots[i]);
	}
	return st;
}

SparkStatus SparkStageKvBindingRecurrentCapture(SparkStageKvBinding *b, const uint32_t *resident_slots,
	uint32_t lane_count, SparkDeviceQueue *queue)
{
	if ( !b || !resident_slots || !b->mutex_initialized )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( !b->recurrent.lane_bytes || !lane_count )
		return SPARK_STATUS_OK;
	if ( lane_count > SPARK_STAGE_KV_RESTORE_SLOTS )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	KvCapturePlan plan;
	memset(&plan, 0, sizeof(plan));
	uint64_t held = 0u;
	KvBindLock(b, &held);
	SparkStatus st = KvClassifyCaptureLanes(b, resident_slots, lane_count, queue, &plan);
	if ( !st )
		st = KvAcquireCaptureBuffers(b, &plan, &held);
	KvBindUnlock(b, SPARK_STAGE_KV_LOCK_SITE_FINISH, held);
	if ( !st && plan.direct_count )
		st = KvBindCopyLanes(b, SPARK_STAGE_KV_RECURRENT_TO_BUFFER,
			plan.direct_slots, plan.direct_count, queue);
	if ( !st && plan.bounce_count )
		st = KvCopyBounceChunks(b, &plan, queue);
	if ( plan.direct_acquired || plan.bounce_acquired ) {
		KvBindLock(b, &held);
		KvFinishCaptureLocked(b, &plan, &st);
		KvBindUnlock(b, SPARK_STAGE_KV_LOCK_SITE_FINISH, held);
	}
	SPARK_RETURN(st);
}

static void StageKvZeroStaging(SparkStageKvBinding *binding, const uint32_t *indices, uint32_t count)
{
	size_t stride = (size_t)binding->recurrent.lane_bytes;
	if ( !binding->lane_state_slots || !stride )
		return;
	for ( uint32_t lane = 0u; lane < count; ++lane ) {
		if ( indices[lane] < binding->resident_sequence_capacity &&
			binding->lane_state_slots[indices[lane]].host )
			memset(binding->lane_state_slots[indices[lane]].host, 0, stride);
	}
}

static SparkStatus KvBindPublishStates(SparkStageKvBinding *b, const uint32_t *indices,
	uint32_t lane_count, uint64_t *held)
{
	uint64_t reset = b->reset_generation;
	uint32_t raced = 0u;
	SparkStatus st = KvAcquireLaneStates(b, indices, lane_count,
		SPARK_STAGE_KV_LOCK_SITE_PUBLISH, held);
	if ( !st ) {
		if ( b->reset_generation == reset ) {
			for ( uint32_t i = 0u; i < lane_count; ++i ) {
				KvReclaimStagedSlot(b, indices[i]);
				KvLaneForgets(b, indices[i]);
			}
			KvBindUnlock(b, SPARK_STAGE_KV_LOCK_SITE_PUBLISH, *held);
			st = KvBindCopyLanes(b, SPARK_STAGE_KV_RECURRENT_TO_BUFFER, indices, lane_count, 0);
			KvBindLock(b, held);
		}
		KvReleaseStatesUse(b, indices, lane_count);
	}
	if ( b->reset_generation != reset ) {
		fprintf(stderr, "%s kv binding refused: state restore for request %s raced a reset\n",
			b->module_tag, "publish");
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	if ( !st ) {
		for ( uint32_t i = 0u; i < lane_count; ++i )
			b->lane_state_flags[indices[i]] |= SPARK_STAGE_KV_LANE_STATE_CAPTURED;
		const KvWriteStatesReq wreq = {
			indices, lane_count, SPARK_STATUS_OK, SPARK_STAGE_KV_LOCK_SITE_PUBLISH, held, &raced
		};
		st = KvBindWriteStates(b, &wreq);
	}
	SparkStatus res = !raced
		? SparkKvLaneTransactionsFinish(&b->transactions, indices, lane_count, st, 0u) : st;
	SparkStatus out = st ? st : res;
	if ( !raced )
		KvPersistCheckpoints(b, indices, lane_count, out);
	KvClearSlotStates(b, indices, lane_count,
		SPARK_STAGE_KV_LANE_STATE_CAPTURED | SPARK_STAGE_KV_LANE_STATE_RESTORE_READY);
	StageKvZeroStaging(b, indices, lane_count);
	SPARK_RETURN(out);
}

static uint32_t KvPublishLaneValid(const SparkStageKvBinding *b,
	const SparkModelDriverCacheLane *cl, uint32_t resident)
{
	uint32_t allowed = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS |
		SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STAGED;
	if ( (cl->flags & ~allowed) != SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH )
		return 0u;
	if ( !cl->publish_token_count || cl->sequence_position != cl->publish_token_count )
		return 0u;
	if ( cl->context_token_count != cl->publish_token_count )
		return 0u;
	if ( !atomic_load_explicit(&b->lane_bound[resident], memory_order_acquire) )
		return 0u;
	if ( atomic_load_explicit(&b->lane_sequence_ids[resident], memory_order_acquire) != cl->sequence_id )
		return 0u;
	return atomic_load_explicit(&b->lane_next_positions[resident], memory_order_acquire) ==
		cl->sequence_position ;
}

static SparkStatus KvBindPublishLanes(SparkStageKvBinding *b,
	const SparkModelDriverFrame *frame, const uint32_t *indices)
{
	SparkStatus st = SPARK_STATUS_OK;
	uint64_t held = 0u;
	if ( KvBindLock(b, &held) )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t i = 0u; i < frame->cache_lane_count && !st; ++i ) {
		if ( !KvPublishLaneValid(b, &frame->cache_lanes[i], indices[i]) )
			st = SPARK_STATUS_VALIDATION_FAILED;
	}
	if ( !st )
		st = SparkKvLaneTransactionsClaim(&b->transactions, frame);
	if ( !st && b->recurrent.lane_bytes )
		st = KvBindPublishStates(b, indices, frame->cache_lane_count, &held);
	else if ( !st )
		st = SparkKvLaneTransactionsFinish(&b->transactions, indices,
			frame->cache_lane_count, SPARK_STATUS_OK, 0u);
	KvBindWakeSaver(b);
	KvBindUnlock(b, SPARK_STAGE_KV_LOCK_SITE_PUBLISH, held);
	SPARK_RETURN(st);
}

static uint32_t KvPublishFrameValid(const SparkStageKvBinding *b,
	const SparkModelDriverFrame *frame, const atomic_uint *lane_states)
{
	uint32_t expected = SPARK_MODEL_DRIVER_FRAME_FLAG_CACHE_PUBLISH |
		SPARK_MODEL_DRIVER_FRAME_FLAG_DRIVER_DISPATCH_SLOT_VALID;
	if ( !b || !frame || !lane_states || !b->mutex_initialized )
		return 0u;
	if ( !frame->completion_function || frame->flags != expected )
		return 0u;
	if ( frame->new_token_count || frame->tokens_per_sequence )
		return 0u;
	if ( !frame->cache_lanes || !frame->cache_lane_count )
		return 0u;
	return frame->cache_lane_count == frame->active_slot_count &&
		frame->cache_lane_count <= b->resident_sequence_capacity ;
}

SparkStatus SparkStageKvBindingPublishFrame(SparkStageKvBinding *b,
	SparkModelDriverFrame *frame, atomic_uint *lane_states)
{
	if ( !KvPublishFrameValid(b, frame, lane_states) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( frame->driver_dispatch_slot != (uint32_t)(frame->request_id % b->pipeline_slot_count) )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	uint32_t indices[SPARK_STAGE_KV_MAX_CLAIM_SLOTS];
	if ( frame->cache_lane_count > SPARK_STAGE_KV_MAX_CLAIM_SLOTS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t i = 0u; i < frame->cache_lane_count; ++i )
		indices[i] = frame->cache_lanes[i].resident_sequence_slot;
	SparkStatus st = SparkStageModuleIndexSetClaim(lane_states, b->resident_sequence_capacity,
		indices, frame->cache_lane_count);
	if ( !st ) {
		st = KvBindPublishLanes(b, frame, indices);
		SparkStageModuleIndexSetRelease(lane_states, b->resident_sequence_capacity,
			indices, frame->cache_lane_count);
	}
	if ( st )
		SPARK_RETURN(st);
	SparkModelDriverCompletion comp = {
		.status = SPARK_STATUS_OK,
		.request_id = frame->request_id,
		.sequence_id = frame->sequence_id,
		.sequence_position = frame->sequence_position,
		.program_id = frame->program_id,
		.driver_dispatch_slot = frame->driver_dispatch_slot,
		.residency = frame->residency,
	};
	frame->completion_function(frame->completion_context, &comp);
	return SPARK_STATUS_OK;
}

#endif

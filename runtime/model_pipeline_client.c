#include "sparkpipe/spark_model_pipeline_client.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include <poll.h>
#include <pthread.h>
#include <stddef.h>
#include <inttypes.h>
#include <sys/mman.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "model_continuation_lease.h"
#include "spark_filesystem.h"
typedef struct SparkModelPipelineLeaseSlot {
	uint64_t request_id, request_generation, sequence_id;
	SparkModelContinuationLease lease;
	SparkModelServingLane lane;
} SparkModelPipelineLeaseSlot;
typedef struct SparkModelPipelineTransaction {
	uint32_t active, work_kind, flags, active_sequence_count, row_count, tokens_per_sequence;
	uint32_t result_reported, status, result_mask, prepared_mask, decision_expected_mask;
	uint32_t decision_result_mask, decision_kind, completion_mask, continued, lane_count;
	uint64_t submitted_time_ns, submission_id, request_id, sequence_id, sequence_position;
	uint64_t control_generation, transaction_id, dispatch_generation, request_generation;
	uint64_t step_generation;
	SparkModelDriverResidencyToken residency;
	SparkModelServingCompletion final_completion;
} SparkModelPipelineTransaction;
typedef struct SparkModelPipelineRankContext {
	struct SparkModelPipelineClient *pipeline;
	uint32_t stage_index, rank_index;
} SparkModelPipelineRankContext;
struct SparkModelPipelineClient {
	uint32_t rank_count, transaction_capacity, active_transaction_count, failed_status;
	uint32_t failed_stage_index, all_rank_mask, active_continue_lease_count;
	uint64_t lease_generation, last_submission_id, session_epoch, session_fingerprint;
	uint64_t submitted_count, continued_count, admitted_count, rejected_count, completed_count;
	SparkModelServingAdapterDynamicLibrary adapter_library;
	SparkModelServingRuntimeLimits runtime_limits;
	const SparkModelServingAdapterDescriptor *adapter_descriptor;
	SparkModelResidentSubmitResultFunction submit_result_function;
	void *submit_result_context;
	SparkModelServingCompletionFunction completion_function;
	void *completion_context;
	SparkModelPipelineStageCompletionFunction stage_completion_function;
	void *stage_completion_context;
	SparkModelResidentClient **clients;
	SparkModelPipelineRankContext *rank_contexts;
	SparkModelPipelineTransaction *transactions;
	SparkModelServingLane *transaction_lanes;
	SparkModelPipelineLeaseSlot *lease_slots;
	SparkModelServingCompletion delivery;
	size_t slab_bytes;
	uint8_t *message;
	uint32_t message_capacity;
};
static void MpcClearTx(SparkModelPipelineTransaction *transaction) {
	memset(transaction,0,offsetof(SparkModelPipelineTransaction,final_completion));
	SparkModelServingCompletionReset(&transaction->final_completion);
}
static SparkModelServingLane *MpcTxLanes(SparkModelPipelineClient *pipeline,
	SparkModelPipelineTransaction *transaction) {
	uint64_t index;
	index = (uint64_t)(transaction - pipeline->transactions) * pipeline->runtime_limits.max_active_sequence_count;
	return &pipeline->transaction_lanes[index];
}
static SparkModelPipelineTransaction *MpcFindTx(SparkModelPipelineClient *pipeline, uint64_t submission_id) {
	uint32_t index;
	for (index=0u; index<pipeline->transaction_capacity; index++)
		if ( pipeline->transactions[index].active &&
			pipeline->transactions[index].submission_id == submission_id )
			return &pipeline->transactions[index];
	return 0;
}
static SparkModelPipelineTransaction *MpcReserveTx(SparkModelPipelineClient *pl,
	const SparkModelServingSubmission *submission) {
	for ( uint32_t i = 0u; i < pl->transaction_capacity; i++ ) {
		SparkModelPipelineTransaction *transaction = &pl->transactions[i];
		if ( transaction->active ) continue;
		MpcClearTx(transaction);
		*transaction = (SparkModelPipelineTransaction){
			.active = 1u, .work_kind = submission->work_kind, .flags = submission->flags,
			.row_count = submission->row_count, .tokens_per_sequence = submission->tokens_per_sequence,
			.lane_count = submission->active_sequence_count, .status = SPARK_STATUS_OK,
			.submitted_time_ns = pl->stage_completion_function != 0 ? SparkMonotonicNs() : 0u,
			.submission_id = submission->submission_id, .request_id = submission->request_id,
			.sequence_id = submission->sequence_id, .sequence_position = submission->sequence_position,
			.control_generation = submission->control_generation, .transaction_id = submission->transaction_id,
			.dispatch_generation = submission->dispatch_generation,
				.request_generation = submission->request_generation,
			.step_generation = submission->step_generation, .residency = submission->residency,
		};
		transaction->active_sequence_count = submission->active_sequence_count;
		SparkModelServingCompletionReset(&transaction->final_completion);
		memcpy(MpcTxLanes(pl, transaction), submission->lanes,
			submission->active_sequence_count * sizeof(submission->lanes[0]));
		pl->active_transaction_count++;
		return transaction;
	}
	return 0;
}
static void MpcReleaseTx(SparkModelPipelineClient *pipeline, SparkModelPipelineTransaction *transaction) {
	MpcClearTx(transaction);
	pipeline->active_transaction_count--;
}
static void MpcNoteFail(SparkModelPipelineTransaction *transaction, SparkStatus status) {
	if ( transaction->status == SPARK_STATUS_OK ) {
		transaction->status = (uint32_t)status;
		fprintf(stderr, "pipeline transaction %" PRIu64 " first failed with status %u\n",
			(uint64_t)transaction->submission_id, (uint32_t)status);
	}
}
static void MpcSetFail(SparkModelPipelineClient *pipeline, SparkStatus status, uint32_t stage_index) {
	uint32_t rank,slot;
	if ( pipeline->failed_status != SPARK_STATUS_OK ) return;
	pipeline->failed_status = status;
	pipeline->failed_stage_index = stage_index;
	fprintf(stderr,"pipeline set-failure status=%u stage=%u\n", (uint32_t)status,(uint32_t)stage_index);
	for (rank=0u; rank<pipeline->rank_count; rank++)
		SparkModelResidentClientFailStop(pipeline->clients[rank]);
	for (slot=0u; slot<pipeline->runtime_limits.resident_sequence_capacity;
		slot++) {
		memset(&pipeline->lease_slots[slot],0, sizeof(pipeline->lease_slots[slot]));
	}
	pipeline->active_continue_lease_count = 0u;
}
static uint32_t MpcLeaseHit(const SparkModelPipelineClient *pipeline,
	const SparkModelServingLane *lane, uint64_t control_generation) {
	const SparkModelPipelineLeaseSlot *slot;
	SparkStatus status;
	if ( lane->resident_sequence_slot >= pipeline->runtime_limits.resident_sequence_capacity ) return 0u;
	slot = &pipeline->lease_slots[lane->resident_sequence_slot];
	if ( slot->request_id != lane->request_id || slot->request_generation != lane->request_generation ||
		slot->sequence_id != lane->sequence_id )
		return 0u;
	status = SparkModelContinuationLeaseValidate(&slot->lease,
		pipeline->lease_generation,control_generation,lane->sequence_position, lane->step_generation);
	return status == SPARK_STATUS_OK ? 1u : 0u;
}
static uint32_t MpcCanCont(const SparkModelPipelineClient *pipeline, const SparkModelServingSubmission *submission) {
	uint32_t lane;
	if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH ) return 0u;
	if ( (pipeline->adapter_descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE) == 0u )
		return 0u;
	for (lane=0u; lane<submission->active_sequence_count; lane++)
		if ( MpcLeaseHit(pipeline, &submission->lanes[lane],submission->control_generation) == 0u ) return 0u;
	return 1u;
}
static void MpcClearLease(SparkModelPipelineClient *pipeline, uint32_t resident_sequence_slot) {
	SparkModelPipelineLeaseSlot *slot;
	slot = &pipeline->lease_slots[resident_sequence_slot];
	if ( SparkModelContinuationLeaseIsActive(&slot->lease) != 0u ) pipeline->active_continue_lease_count--;
	memset(slot,0,sizeof(*slot));
}
static void MpcDropLeases(SparkModelPipelineClient *pipeline, SparkModelPipelineTransaction *transaction) {
	SparkModelServingLane *lanes = MpcTxLanes(pipeline,transaction);
	uint32_t lane;
	for (lane=0u; lane<transaction->lane_count; lane++)
		if ( lanes[lane].resident_sequence_slot < pipeline->runtime_limits.resident_sequence_capacity )
			MpcClearLease(pipeline,lanes[lane].resident_sequence_slot);
}
static SparkStatus MpcSaveOneLease(SparkModelPipelineClient *pl, SparkModelPipelineTransaction *tx, uint32_t i) {
	SparkModelServingLane *ln = &MpcTxLanes(pl, tx)[i];
	SparkModelPipelineLeaseSlot *sl = &pl->lease_slots[ln->resident_sequence_slot];
	uint64_t pos = ln->context_token_count;
	SparkStatus st = SPARK_STATUS_OK;
	if ( tx->work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE ) {
		MpcClearLease(pl, ln->resident_sequence_slot);
		return SPARK_STATUS_OK;
	}
	if ( SparkModelContinuationLeaseIsActive(&sl->lease) == 0u ) pl->active_continue_lease_count++;
	sl->request_id = ln->request_id;
	sl->request_generation = ln->request_generation;
	sl->sequence_id = ln->sequence_id;
	if ( (tx->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u )
		st = SparkModelContinuationLeaseVerifyPosition(ln->sequence_position,
			SparkModelServingCompletionKeptRows(&tx->final_completion, i), &pos);
	else if ( tx->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE ) {
		uint32_t n = tx->final_completion.tokens_per_sequence;
		st = SparkModelContinuationLeaseDecodePosition(ln->context_token_count, n ? n : tx->tokens_per_sequence, &pos);
	}
	if ( st == SPARK_STATUS_OK )
		st = SparkModelContinuationLeaseEstablish(&sl->lease, pl->lease_generation,
			tx->control_generation, pos, ln->step_generation);
	if ( st != SPARK_STATUS_OK ) SPARK_RETURN(st);
	sl->lane = *ln;
	return SPARK_STATUS_OK;
}
static SparkStatus MpcSaveLeases(SparkModelPipelineClient *pl, SparkModelPipelineTransaction *tx) {
	if ( (pl->adapter_descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE) == 0u )
		return SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < tx->lane_count; i++ ) {
		SparkStatus st = MpcSaveOneLease(pl, tx, i);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	return SPARK_STATUS_OK;
}
static uint32_t MpcTokOnly(const SparkModelPipelineClient *pl, const SparkModelServingSubmission *sub) {
	if ( sub->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE || sub->flags ||
		sub->lane_count != sub->active_sequence_count || sub->row_count != sub->lane_count )
		return 0u;
	if ( sub->cache_block_identity_count || sub->model_extension_bytes || sub->model_extension_kind )
		return 0u;
	for ( uint32_t i = 0u; i < sub->lane_count; i++ ) {
		const SparkModelServingLane *ln = &sub->lanes[i];
		SparkModelResidentIpcContinueToken tok;
		SparkModelServingLane exp;
		if ( sub->row_lane_indices[i] != i || sub->token_ids[i] != ln->input_token_id ||
			sub->row_positions[i] != ln->sequence_position || sub->row_sequence_ids[i] != ln->sequence_id )
			return 0u;
		SparkModelResidentIpcContinueTokenOf(ln, &tok);
		SparkModelResidentIpcContinuedLane(&pl->lease_slots[ln->resident_sequence_slot].lane, &tok,
			sub->step_generation, &exp);
		if ( memcmp(&exp, ln, sizeof(exp)) != 0 ) return 0u;
	}
	return 1u;
}
static uint32_t MpcUseSpans(const SparkModelServingSubmission *sub, uint32_t *out) {
	uint32_t full = 0u, span = 0u;
	if ( SparkModelResidentIpcRowsAreLaneSpans(sub) == 0u ) return 0u;
	if ( SparkModelResidentIpcCalculateSpanBytes(sub->lane_count, sub->row_count,
		sub->cache_block_identity_count, sub->model_extension_bytes, &span) != SPARK_STATUS_OK )
		return 0u;
	if ( SparkModelResidentIpcCalculateSubmitBytes(sub->lane_count, sub->row_count,
		sub->cache_block_identity_count, sub->model_extension_bytes, 0u, &full) != SPARK_STATUS_OK || span >= full )
		return 0u;
	*out = span;
	return 1u;
}
static void MpcEmitResult(SparkModelPipelineClient *pipeline, SparkModelPipelineTransaction *transaction) {
	if ( transaction->result_reported || transaction->result_mask != pipeline->all_rank_mask ) return;
	if ( !transaction->continued && (!transaction->decision_kind ||
		transaction->decision_result_mask != transaction->decision_expected_mask) )
		return;
	transaction->result_reported = 1u;
	if ( transaction->status == SPARK_STATUS_OK )
		pipeline->admitted_count++;
	else
		pipeline->rejected_count++;
	if ( pipeline->submit_result_function )
		pipeline->submit_result_function(pipeline->submit_result_context,transaction->submission_id,
			(SparkStatus)transaction->status);
}
static void MpcFillFail(SparkModelServingCompletion *c, const SparkModelPipelineTransaction *tx, uint32_t st) {
	SparkModelServingCompletionReset(c);
	*c = (SparkModelServingCompletion){
		.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION,
		.descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES,
		.status = st, .submission_id = tx->submission_id, .request_id = tx->request_id,
		.sequence_id = tx->sequence_id, .sequence_position = tx->sequence_position,
		.control_generation = tx->control_generation, .transaction_id = tx->transaction_id,
		.dispatch_generation = tx->dispatch_generation, .request_generation = tx->request_generation,
		.step_generation = tx->step_generation,
	};
}
static void MpcEmitDone(SparkModelPipelineClient *pl, SparkModelPipelineTransaction *tx) {
	SparkModelServingCompletion *c = &pl->delivery;
	if ( !tx->result_reported || tx->completion_mask != pl->all_rank_mask ) return;
	if ( tx->status == SPARK_STATUS_OK ) {
		SparkStatus ls = MpcSaveLeases(pl, tx);
		if ( ls != SPARK_STATUS_OK ) {
			MpcNoteFail(tx, ls);
			MpcSetFail(pl, ls, SPARK_MODEL_PIPELINE_CLIENT_INVALID_STAGE_INDEX);
		}
	}
	if ( tx->status == SPARK_STATUS_OK )
		SparkModelServingCompletionCopy(c, &tx->final_completion);
	else {
		MpcDropLeases(pl, tx);
		MpcFillFail(c, tx, tx->status);
	}
	pl->completed_count++;
	MpcReleaseTx(pl, tx);
	if ( pl->completion_function ) pl->completion_function(pl->completion_context, c);
}
static SparkStatus MpcCommitTx(SparkModelPipelineClient *pipeline, SparkModelPipelineTransaction *tx) {
	SparkStatus st = SPARK_STATUS_OK;
	uint32_t rank;
	for ( rank = 0u; st == SPARK_STATUS_OK && rank < pipeline->rank_count; rank++ )
		st = SparkModelResidentClientCanQueueDecision(pipeline->clients[rank],
			tx->submission_id, SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT);
	if ( st != SPARK_STATUS_OK ) {
		MpcNoteFail(tx, st);
		MpcSetFail(pipeline, st, rank - 1u);
		SPARK_RETURN(st);
	}
	tx->decision_kind = SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT;
	tx->decision_expected_mask = pipeline->all_rank_mask;
	for (rank=pipeline->rank_count; st == SPARK_STATUS_OK && rank != 0u; rank--)
		st = SparkModelResidentClientCommit(pipeline->clients[rank - 1u], tx->submission_id);
	if ( st != SPARK_STATUS_OK ) {
		MpcNoteFail(tx, st);
		MpcSetFail(pipeline, st, rank);
		SPARK_RETURN(st);
	}
	return SPARK_STATUS_OK;
}
static SparkStatus MpcAbortTx(SparkModelPipelineClient *pl, SparkModelPipelineTransaction *tx) {
	SparkStatus st = SPARK_STATUS_OK;
	uint32_t r;
	for ( r = 0u; st == SPARK_STATUS_OK && r < pl->rank_count; r++ )
		if ( (tx->prepared_mask & (UINT32_C(1) << r)) != 0u )
			st = SparkModelResidentClientCanQueueDecision(pl->clients[r],
				tx->submission_id, SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT);
	if ( st == SPARK_STATUS_OK ) {
		tx->decision_kind = SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT;
		tx->decision_expected_mask = tx->prepared_mask;
		for ( r = 0u; st == SPARK_STATUS_OK && r < pl->rank_count; r++ )
			if ( (tx->prepared_mask & (UINT32_C(1) << r)) != 0u )
				st = SparkModelResidentClientAbort(pl->clients[r], tx->submission_id);
	}
	if ( st != SPARK_STATUS_OK ) MpcSetFail(pl, st, r - 1u);
	return st;
}
static SparkStatus MpcAdmitTx(SparkModelPipelineClient *pl, SparkModelPipelineTransaction *tx) {
	if ( tx->result_mask != pl->all_rank_mask || tx->decision_kind ) return SPARK_STATUS_OK;
	if ( tx->continued ) {
		if ( tx->status != SPARK_STATUS_OK && tx->prepared_mask ) {
			MpcSetFail(pl, (SparkStatus)tx->status, SPARK_MODEL_PIPELINE_CLIENT_INVALID_STAGE_INDEX);
			SPARK_RETURN((SparkStatus)tx->status);
		}
		MpcEmitResult(pl, tx);
		if ( tx->status != SPARK_STATUS_OK ) tx->completion_mask = pl->all_rank_mask;
		MpcEmitDone(pl, tx);
		return SPARK_STATUS_OK;
	}
	SparkStatus st = tx->status == SPARK_STATUS_OK ? MpcCommitTx(pl, tx) : MpcAbortTx(pl, tx);
	if ( st != SPARK_STATUS_OK || tx->decision_expected_mask ) return st;
	MpcEmitResult(pl, tx);
	if ( tx->status != SPARK_STATUS_OK ) {
		tx->completion_mask = pl->all_rank_mask;
		MpcEmitDone(pl, tx);
	}
	return SPARK_STATUS_OK;
}
static void MpcOnDecision(void *result_context, uint64_t submission_id, uint32_t decision_kind, SparkStatus status) {
	SparkModelPipelineRankContext *context;
	SparkModelPipelineTransaction *transaction;
	uint32_t rank_mask;
	context = (SparkModelPipelineRankContext *)result_context;
	transaction = context != 0 ? MpcFindTx(context->pipeline,submission_id) : 0;
	rank_mask = context != 0 ? UINT32_C(1) << context->stage_index : 0u;
	if ( !transaction || decision_kind != transaction->decision_kind ||
		(transaction->decision_expected_mask & rank_mask) == 0u ||
			(transaction->decision_result_mask & rank_mask) != 0u ) {
		fprintf(stderr,"pipeline late/unknown decision dropped id=%" PRIu64 " stage=%u\n", (uint64_t)submission_id,
			context != 0 ? (uint32_t)context->stage_index : 999u);
		return;
	}
	transaction->decision_result_mask |= rank_mask;
	if ( status != SPARK_STATUS_OK ) {
		MpcNoteFail(transaction,status);
		MpcSetFail(context->pipeline,status,context->stage_index);
	}
	if ( transaction->decision_result_mask != transaction->decision_expected_mask ) return;
	MpcEmitResult(context->pipeline,transaction);
	if ( transaction->decision_kind == SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT )
		transaction->completion_mask = context->pipeline->all_rank_mask;
	MpcEmitDone(context->pipeline,transaction);
}
static void MpcOnResult(void *result_context, uint64_t submission_id, SparkStatus status) {
	SparkModelPipelineRankContext *context;
	SparkModelPipelineTransaction *transaction;
	uint32_t rank_mask;
	context = (SparkModelPipelineRankContext *)result_context;
	transaction = context != 0 ? MpcFindTx(context->pipeline,submission_id) : 0;
	rank_mask = context != 0 ? UINT32_C(1) << context->stage_index : 0u;
	if ( !transaction || (transaction->result_mask & rank_mask) != 0u ) {
		fprintf(stderr,"pipeline late/duplicate rank result dropped id=%" PRIu64 " stage=%u\n", (uint64_t)submission_id,
			context != 0 ? (uint32_t)context->stage_index : 999u);
		return;
	}
	transaction->result_mask |= rank_mask;
	if ( status == SPARK_STATUS_OK )
		transaction->prepared_mask |= rank_mask;
	else {
		fprintf(stderr,"RANK-RESULT-FAIL rank=%u id=%" PRIu64 " status=%u\n",
			context != 0 ? context->stage_index : 999u,
			(uint64_t)submission_id,(uint32_t)status);
		MpcNoteFail(transaction,status);
	}
	(void)MpcAdmitTx(context->pipeline,transaction);
}
static SparkStatus MpcCheckDone(const SparkModelPipelineClient *pipeline,
	const SparkModelPipelineTransaction *transaction, uint32_t stage_index,
		const SparkModelServingCompletion *completion) {
	SparkStatus status;
	uint32_t lane;
	status = SparkModelServingAdapterValidateStageCompletionPrevalidated(pipeline->adapter_descriptor,stage_index,
		transaction->work_kind,transaction->active_sequence_count,transaction->tokens_per_sequence,
			&transaction->residency,completion);
	if ( status != SPARK_STATUS_OK || (transaction->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) == 0u ||
		completion->status != SPARK_STATUS_OK ||
		(completion->completion_flags & SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS) == 0u )
		SPARK_RETURN(status);
	if ( completion->tokens_per_sequence != transaction->tokens_per_sequence ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	for (lane=0u; lane<transaction->active_sequence_count; lane++)
		if ( SparkModelServingCompletionKeptRows(completion,lane) == 0u ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}
static void MpcEmitStage(SparkModelPipelineRankContext *ctx, const SparkModelPipelineTransaction *tx,
	const SparkModelServingCompletion *c, SparkStatus st) {
	SparkModelPipelineClient *pl = ctx->pipeline;
	if ( !pl->stage_completion_function ) return;
	uint64_t now = SparkMonotonicNs();
	SparkModelPipelineStageCompletion sc = {
		.abi_version = SPARK_MODEL_PIPELINE_CLIENT_ABI_VERSION,
		.descriptor_bytes = SPARK_MODEL_PIPELINE_STAGE_COMPLETION_BYTES,
		.stage_index = ctx->stage_index, .work_kind = tx->work_kind,
		.active_sequence_count = tx->active_sequence_count, .row_count = tx->row_count,
		.status = (uint32_t)st, .submission_id = c->submission_id,
		.queue_delay_ns = c->queue_delay_ns, .service_time_ns = c->service_time_ns,
		.device_memcpy_bytes = c->device_memcpy_bytes, .host_staging_bytes = c->host_staging_bytes,
		.client_completion_time_ns = now,
	};
	if ( now ) sc.flags |= SPARK_MODEL_PIPELINE_STAGE_COMPLETION_FLAG_CLIENT_COMPLETION_TIME_VALID;
	if ( tx->submitted_time_ns && now >= tx->submitted_time_ns ) {
		sc.flags |= SPARK_MODEL_PIPELINE_STAGE_COMPLETION_FLAG_CLIENT_ELAPSED_VALID;
		sc.client_elapsed_ns = now - tx->submitted_time_ns;
	}
	pl->stage_completion_function(pl->stage_completion_context, &sc);
}
static uint32_t MpcCommitOk(const SparkModelPipelineClient *pl, const SparkModelPipelineTransaction *tx, uint32_t m) {
	if ( (tx->result_mask & m) == 0u || (tx->prepared_mask & m) == 0u ) return 0u;
	if ( tx->continued ) return 1u;
	return tx->decision_kind == SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT &&
		tx->decision_expected_mask == pl->all_rank_mask ? 1u : 0u;
}
static uint32_t MpcIdsMatch(const SparkModelPipelineTransaction *t, const SparkModelServingCompletion *c) {
	if ( c->request_id != t->request_id || c->sequence_id != t->sequence_id ||
		c->sequence_position != t->sequence_position )
		return 0u;
	if ( c->control_generation != t->control_generation || c->transaction_id != t->transaction_id ) return 0u;
	return c->dispatch_generation == t->dispatch_generation && c->request_generation == t->request_generation &&
		c->step_generation == t->step_generation ? 1u : 0u;
}
static SparkStatus MpcEvalStage(SparkModelPipelineRankContext *ctx, SparkModelPipelineTransaction *tx,
	const SparkModelServingCompletion *c) {
	SparkStatus st = (SparkStatus)c->status, vs;
	if ( MpcIdsMatch(tx, c) == 0u ) {
		MpcNoteFail(tx, SPARK_STATUS_SCHEMA_ERROR);
		MpcSetFail(ctx->pipeline, SPARK_STATUS_SCHEMA_ERROR, ctx->stage_index);
		st = SPARK_STATUS_SCHEMA_ERROR;
	}
	vs = MpcCheckDone(ctx->pipeline, tx, ctx->stage_index, c);
	if ( vs != SPARK_STATUS_OK ) {
		MpcNoteFail(tx, vs);
		MpcSetFail(ctx->pipeline, vs, ctx->stage_index);
		if ( st == SPARK_STATUS_OK ) st = vs;
	}
	if ( c->status != SPARK_STATUS_OK ) MpcNoteFail(tx, (SparkStatus)c->status);
	return st;
}
static void MpcOnDone(void *arg, const SparkModelServingCompletion *c) {
	SparkModelPipelineRankContext *ctx = (SparkModelPipelineRankContext *)arg;
	SparkModelPipelineTransaction *tx = (ctx && c) ? MpcFindTx(ctx->pipeline, c->submission_id) : 0;
	uint32_t m = ctx != 0 ? (UINT32_C(1) << ctx->stage_index) : 0u;
	if ( !tx || (tx->completion_mask & m) != 0u ) {
		fprintf(stderr, "pipeline late/duplicate completion dropped id=%" PRIu64 " stage=%u\n",
			c != 0 ? (uint64_t)c->submission_id : UINT64_C(0), ctx != 0 ? (uint32_t)ctx->stage_index : 999u);
		return;
	}
	if ( !ctx || MpcCommitOk(ctx->pipeline, tx, m) == 0u ) {
		if ( ctx ) MpcSetFail(ctx->pipeline, SPARK_STATUS_SCHEMA_ERROR, ctx->stage_index);
		return;
	}
	MpcEmitStage(ctx, tx, c, MpcEvalStage(ctx, tx, c));
	if ( ctx->stage_index == ctx->pipeline->rank_count - 1u )
		SparkModelServingCompletionCopy(&tx->final_completion, c);
	tx->completion_mask |= m;
	MpcEmitDone(ctx->pipeline, tx);
}
static SparkStatus MpcCheckCfg(const SparkModelPipelineClientConfiguration *configuration) {
	if ( !configuration ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( configuration->abi_version != SPARK_MODEL_PIPELINE_CLIENT_ABI_VERSION ||
		configuration->descriptor_bytes != SPARK_MODEL_PIPELINE_CLIENT_CONFIGURATION_BYTES )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	if ( !configuration->deployment || !configuration->runtime_root ||
		!configuration->connect_timeout_ms || !configuration->completion_function )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
#define MPC_A64(x) (((size_t)(x) + 63u) & ~(size_t)63u)
static size_t MpcSlabOffsets(uint32_t rc, uint32_t tc, const SparkModelServingRuntimeLimits *lim,
	uint32_t msg_cap, size_t off[6]) {
	off[0] = MPC_A64(sizeof(SparkModelPipelineClient));
	off[1] = off[0] + MPC_A64((size_t)rc * sizeof(SparkModelResidentClient *));
	off[2] = off[1] + MPC_A64((size_t)rc * sizeof(SparkModelPipelineRankContext));
	off[3] = off[2] + MPC_A64((size_t)tc * sizeof(SparkModelPipelineTransaction));
	off[4] = off[3] + MPC_A64((size_t)tc * lim->max_active_sequence_count * sizeof(SparkModelServingLane));
	off[5] = off[4] + MPC_A64((size_t)lim->resident_sequence_capacity * sizeof(SparkModelPipelineLeaseSlot));
	return off[5] + MPC_A64(msg_cap);
}
static void MpcFillSlab(const SparkModelPipelineClientConfiguration *cfg,
	SparkModelPipelineClient *pl, uint8_t *raw, const size_t off[6], uint32_t msg_cap) {
	pl->lease_generation = 1u;
	pl->session_epoch = SparkMonotonicNs() ^ ((uint64_t)(getpid() & 0xffffu) << 32) ^
		(uint64_t)(cfg->deployment->coordinator_rank_index + 1u);
	if ( !pl->session_epoch ) pl->session_epoch = 1u;
	pl->failed_stage_index = SPARK_MODEL_PIPELINE_CLIENT_INVALID_STAGE_INDEX;
	pl->all_rank_mask = (UINT32_C(1) << pl->rank_count) - 1u;
	pl->submit_result_function = cfg->submit_result_function;
	pl->submit_result_context = cfg->submit_result_context;
	pl->completion_function = cfg->completion_function;
	pl->completion_context = cfg->completion_context;
	pl->stage_completion_function = cfg->stage_completion_function;
	pl->stage_completion_context = cfg->stage_completion_context;
	pl->clients = (SparkModelResidentClient **)(void *)(raw + off[0]);
	pl->rank_contexts = (SparkModelPipelineRankContext *)(void *)(raw + off[1]);
	pl->transactions = (SparkModelPipelineTransaction *)(void *)(raw + off[2]);
	pl->transaction_lanes = (SparkModelServingLane *)(void *)(raw + off[3]);
	pl->lease_slots = (SparkModelPipelineLeaseSlot *)(void *)(raw + off[4]);
	pl->message = raw + off[5];
	pl->message_capacity = msg_cap;
}
static SparkStatus MpcInitSlab(const SparkModelPipelineClientConfiguration *configuration,
	SparkModelPipelineClient **out) {
	char path[SPARK_MODEL_RESIDENT_DEPLOYMENT_PATH_BYTES];
	SparkModelServingAdapterDynamicLibrary lib;
	SparkModelServingRuntimeLimits lim = configuration->deployment->runtime_limits;
	uint32_t msg_cap = 0u, rc = configuration->deployment->node_count, tc = lim.max_inflight_submission_count;
	size_t off[6], nb;
	uint8_t *raw;
	SparkModelPipelineClient *pl;
	memset(&lib, 0, sizeof(lib));
	SparkStatus st = SparkResolveRuntimePath(configuration->runtime_root,
		configuration->deployment->adapter_shared_object_path, path, sizeof(path));
	if ( st == SPARK_STATUS_OK ) st = SparkModelServingAdapterLoadInterfaceFromSharedObject(path, 0u, &lib);
	if ( st == SPARK_STATUS_OK )
		st = SparkModelResidentDeploymentValidateForAdapter(configuration->deployment,
			lib.adapter_interface.descriptor);
	if ( st == SPARK_STATUS_OK )
		st = SparkModelServingAdapterValidateRuntimeLimits(lib.adapter_interface.descriptor, &lim);
	if ( st == SPARK_STATUS_OK ) st = SparkModelResidentIpcCalculateSubmitCapacity(&lim, &msg_cap);
	if ( st != SPARK_STATUS_OK ) {
		SparkModelServingAdapterUnloadInterface(&lib);
		SPARK_RETURN(st);
	}
	nb = MpcSlabOffsets(rc, tc, &lim, msg_cap, off);
	raw = (uint8_t *)mmap(0, nb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if ( raw == (uint8_t *)MAP_FAILED ) {
		SparkModelServingAdapterUnloadInterface(&lib);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	pl = (SparkModelPipelineClient *)(void *)raw;
	pl->slab_bytes = nb;
	pl->rank_count = rc;
	pl->transaction_capacity = tc;
	pl->adapter_library = lib;
	pl->runtime_limits = lim;
	pl->adapter_descriptor = lib.adapter_interface.descriptor;
	MpcFillSlab(configuration, pl, raw, off, msg_cap);
	*out = pl;
	return SPARK_STATUS_OK;
}
static SparkStatus MpcOpenRank(const SparkModelPipelineClientConfiguration *cfg,
	SparkModelPipelineClient *pl, uint32_t stg) {
	const SparkModelResidentDeploymentNode *nd = SparkModelResidentDeploymentFindStage(cfg->deployment, stg);
	if ( !nd ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	pl->rank_contexts[stg] = (SparkModelPipelineRankContext){ pl, stg, nd->rank_index };
	SparkModelResidentClientConfiguration cc = {
		.abi_version = SPARK_MODEL_RESIDENT_CLIENT_ABI_VERSION,
		.descriptor_bytes = SPARK_MODEL_RESIDENT_CLIENT_CONFIGURATION_BYTES,
		.rank_index = nd->rank_index, .stage_index = nd->stage_index,
		.connect_timeout_ms = cfg->connect_timeout_ms, .session_epoch = pl->session_epoch,
		.runtime_limits = cfg->deployment->runtime_limits, .endpoint = nd->control_endpoint,
		.adapter_descriptor = pl->adapter_descriptor,
		.submit_result_function = MpcOnResult, .submit_result_context = &pl->rank_contexts[stg],
		.decision_result_function = MpcOnDecision, .decision_result_context = &pl->rank_contexts[stg],
		.completion_function = MpcOnDone, .completion_context = &pl->rank_contexts[stg],
	};
	return SparkModelResidentClientConnect(&cc, &pl->clients[stg]);
}
static void MpcSealEpoch(SparkModelPipelineClient *pipeline) {
	SparkModelResidentClientView view;
	uint64_t fingerprint = pipeline->session_epoch;
	uint32_t rank;
	for (rank=0u; rank<pipeline->rank_count; rank++) {
		if ( SparkModelResidentClientGetView(pipeline->clients[rank],&view) != SPARK_STATUS_OK || !view.connected )
			return;
		fingerprint += view.client_generation * (uint64_t)(rank + 1u);
	}
	pipeline->session_fingerprint = fingerprint;
}
typedef struct SparkModelPipelineConnectTask {
	const SparkModelPipelineClientConfiguration *configuration;
	SparkModelPipelineClient *pipeline;
	uint32_t stage;
	SparkStatus status;
} SparkModelPipelineConnectTask;
static void *MpcOpenWork(void *argument) {
	SparkModelPipelineConnectTask *task = (SparkModelPipelineConnectTask *)argument;
	task->status = MpcOpenRank(task->configuration,task->pipeline,task->stage);
	return 0;
}
static SparkStatus MpcOpenMany(const SparkModelPipelineClientConfiguration *cfg, SparkModelPipelineClient *pl) {
	SparkModelPipelineConnectTask t[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT];
	pthread_t th[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT];
	uint8_t ok[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT];
	SparkStatus st = SPARK_STATUS_OK;
	memset(t, 0, sizeof(t));
	memset(ok, 0, sizeof(ok));
	for ( uint32_t i = 0u; i < pl->rank_count; i++ ) {
		t[i] = (SparkModelPipelineConnectTask){ cfg, pl, i, SPARK_STATUS_OK };
		if ( pthread_create(&th[i], 0, MpcOpenWork, &t[i]) == 0 )
			ok[i] = 1u;
		else
			t[i].status = MpcOpenRank(cfg, pl, i);
	}
	for ( uint32_t i = 0u; i < pl->rank_count; i++ ) {
		if ( ok[i] ) (void)pthread_join(th[i], 0);
		if ( st == SPARK_STATUS_OK && t[i].status != SPARK_STATUS_OK ) st = t[i].status;
	}
	return st;
}
SparkStatus SparkPipeClientConnect(const SparkModelPipelineClientConfiguration *cfg, SparkModelPipelineClient **out) {
	SparkModelPipelineClient *pl = 0;
	if ( !out ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*out = 0;
	SparkStatus st = MpcCheckCfg(cfg);
	if ( st == SPARK_STATUS_OK ) st = MpcInitSlab(cfg, &pl);
	if ( st != SPARK_STATUS_OK ) SPARK_RETURN(st);
	if ( pl->rank_count > 1u )
		st = MpcOpenMany(cfg, pl);
	else if ( pl->rank_count == 1u )
		st = MpcOpenRank(cfg, pl, 0u);
	if ( st != SPARK_STATUS_OK ) {
		SparkPipeClientDestroy(pl);
		SPARK_RETURN(st);
	}
	MpcSealEpoch(pl);
	*out = pl;
	return SPARK_STATUS_OK;
}
void SparkPipeClientDestroy(SparkModelPipelineClient *pl) {
	if ( !pl ) return;
	size_t nb = pl->slab_bytes;
	if ( pl->clients )
		for ( uint32_t r = 0u; r < pl->rank_count; r++ )
			SparkModelResidentClientDestroy(pl->clients[r]);
	SparkModelServingAdapterUnloadInterface(&pl->adapter_library);
	(void)munmap(pl, nb);
}
static SparkStatus MpcPreflight(SparkModelPipelineClient *pipeline) {
	SparkModelResidentClientView view;
	SparkStatus status;
	uint32_t rank;
	for (rank=0u; rank<pipeline->rank_count; rank++) {
		status = SparkModelResidentClientGetView(pipeline->clients[rank],&view);
		if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
		if ( !view.connected ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		if ( view.queued_message_count >= view.queue_capacity || view.pending_submission_count >= view.queue_capacity )
			SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	return SPARK_STATUS_OK;
}
uint64_t SparkPipeClientCtrlGen(const SparkModelPipelineClient *pipeline) {
	SparkModelResidentClientView view;
	uint64_t generation;
	uint32_t rank;
	if ( !pipeline ) return 1u;
	generation = 1u;
	for (rank=0u; rank<pipeline->rank_count; rank++) {
		if ( SparkModelResidentClientGetView(pipeline->clients[rank],&view) != SPARK_STATUS_OK ) continue;
		if ( view.client_generation > generation ) generation = view.client_generation;
	}
	return generation;
}
uint32_t SparkPipeClientReady(const SparkModelPipelineClient *pipeline) {
	SparkModelResidentClientView view;
	uint32_t rank;
	if ( !pipeline || !pipeline->rank_count || pipeline->failed_status != SPARK_STATUS_OK ) return 0u;
	for (rank=0u; rank<pipeline->rank_count; rank++) {
		if ( SparkModelResidentClientGetView(pipeline->clients[rank],&view) != SPARK_STATUS_OK ||
			 !view.connected || !view.client_generation )
			return 0u;
	}
	return 1u;
}
uint64_t SparkPipeClientFingerprint(const SparkModelPipelineClient *pipeline) {
	return pipeline != 0 ? pipeline->session_fingerprint : 0u;
}
uint64_t SparkPipeClientFloor(const SparkModelPipelineClient *pipeline) {
	SparkModelResidentClientView view;
	uint64_t floor = 0u;
	uint32_t rank;
	if ( !pipeline ) return 0u;
	for (rank=0u; rank<pipeline->rank_count; rank++)
		if ( SparkModelResidentClientGetView(pipeline->clients[rank],&view) == SPARK_STATUS_OK &&
			view.submission_id_floor > floor )
			floor = view.submission_id_floor;
	return floor;
}
SparkStatus SparkPipeClientRecover(SparkModelPipelineClient *pipeline) {
	if ( !pipeline ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( SparkPipeClientReady(pipeline) != 0u ) return SPARK_STATUS_OK;
	if ( pipeline->failed_status == SPARK_STATUS_OK )
		MpcSetFail(pipeline,SPARK_STATUS_IO_ERROR, SPARK_MODEL_PIPELINE_CLIENT_INVALID_STAGE_INDEX);
	return SparkPipeClientProgress(pipeline,1u);
}
typedef struct {
	uint32_t continuation;
	uint32_t tokens_only;
	uint32_t spans;
	uint32_t message_bytes;
} sp_submit_plan_t;
static SparkStatus MpcCheckSub(SparkModelPipelineClient *pl, const SparkModelServingSubmission *sub) {
	SparkStatus st;
	if (!pl || !sub) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (pl->failed_status != SPARK_STATUS_OK) SPARK_RETURN((SparkStatus)pl->failed_status);
	st = SparkModelServingAdapterValidateRuntimeSubmissionPrevalidated(
		pl->adapter_descriptor, &pl->runtime_limits, sub);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (sub->submission_id <= pl->last_submission_id) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return MpcPreflight(pl);
}
static SparkStatus MpcSizeCont(
	SparkModelPipelineClient *pl, const SparkModelServingSubmission *sub, sp_submit_plan_t *plan) {
	SparkStatus st = SPARK_STATUS_OK;
	uint32_t rank;
	if (plan->tokens_only) {
		st = SparkModelResidentIpcCalculateTokenContinuationBytes(
			sub->lane_count, &plan->message_bytes);
	} else if (!plan->spans) {
		uint32_t tree_rows = (sub->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u
			? sub->row_count : 0u;
		st = SparkModelResidentIpcCalculateSubmitBytes(
			sub->lane_count, sub->row_count, sub->cache_block_identity_count,
			sub->model_extension_bytes, tree_rows, &plan->message_bytes);
	}
	for (rank = 0u; st == SPARK_STATUS_OK && rank < pl->rank_count; rank++) {
		st = SparkModelResidentClientCanQueueEncodedContinuation(
			pl->clients[rank], sub->submission_id, plan->message_bytes);
	}
	return st;
}
static SparkStatus MpcPackSub(
	SparkModelPipelineClient *pl, const SparkModelServingSubmission *sub, sp_submit_plan_t *plan) {
	if (plan->tokens_only) {
		return SparkModelResidentIpcEncodeTokenContinuation(
			sub, 1u, 1u, pl->message, pl->message_capacity, &plan->message_bytes);
	}
	if (plan->spans) {
		if (plan->continuation) {
			return SparkModelResidentIpcEncodeSpanContinuation(
				sub, 1u, 1u, pl->message, pl->message_capacity, &plan->message_bytes);
		}
		return SparkModelResidentIpcEncodeSpanPreparation(
			sub, 1u, pl->message, pl->message_capacity, &plan->message_bytes);
	}
	if (plan->continuation) {
		return SparkModelResidentIpcEncodeContinuation(
			sub, 1u, 1u, pl->message, pl->message_capacity, &plan->message_bytes);
	}
	return SparkModelResidentIpcEncodePreparation(
		sub, 1u, pl->message, pl->message_capacity, &plan->message_bytes);
}
static SparkStatus MpcQueueErr(
	SparkModelPipelineClient *pl, SparkModelPipelineTransaction *tx, uint32_t rank, SparkStatus st) {
	uint32_t r;
	MpcNoteFail(tx, st);
	if (st != SPARK_STATUS_BUSY) {
		MpcSetFail(pl, st, rank);
		MpcReleaseTx(pl, tx);
		SPARK_RETURN(st);
	}
	if (!rank) {
		MpcReleaseTx(pl, tx);
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if (tx->continued) {
		MpcSetFail(pl, st, rank);
		MpcReleaseTx(pl, tx);
		SPARK_RETURN(st);
	}
	for (r = rank; r < pl->rank_count; r++) {
		tx->result_mask |= UINT32_C(1) << r;
	}
	return MpcAdmitTx(pl, tx);
}
static SparkStatus MpcSendSub(
	SparkModelPipelineClient *pl, SparkModelPipelineTransaction *tx,
	const SparkModelServingSubmission *sub, SparkStatus st, uint32_t msg_bytes) {
	uint32_t rank;
	for (rank = 0u; rank < pl->rank_count; rank++) {
		if (st == SPARK_STATUS_OK) {
			st = SparkModelResidentClientQueueEncoded(
				pl->clients[rank], sub, pl->message, msg_bytes);
		}
		if (st != SPARK_STATUS_OK) return MpcQueueErr(pl, tx, rank, st);
	}
	return SPARK_STATUS_OK;
}
SparkStatus SparkPipeClientSubmit(SparkModelPipelineClient *pipeline, const SparkModelServingSubmission *submission) {
	SparkModelPipelineTransaction *tx;
	sp_submit_plan_t plan;
	SparkStatus st = MpcCheckSub(pipeline, submission);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	plan.continuation = MpcCanCont(pipeline, submission);
	plan.tokens_only = plan.continuation != 0u
		? MpcTokOnly(pipeline, submission) : 0u;
	plan.message_bytes = 0u;
	plan.spans = plan.tokens_only == 0u
		? MpcUseSpans(submission, &plan.message_bytes) : 0u;
	if (plan.continuation) st = MpcSizeCont(pipeline, submission, &plan);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	tx = MpcReserveTx(pipeline, submission);
	if (!tx) SPARK_FAIL(SPARK_STATUS_BUSY);
	tx->continued = plan.continuation;
	st = MpcPackSub(pipeline, submission, &plan);
	st = MpcSendSub(pipeline, tx, submission, st, plan.message_bytes);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	pipeline->last_submission_id = submission->submission_id;
	pipeline->submitted_count++;
	if (plan.continuation) pipeline->continued_count++;
	return SPARK_STATUS_OK;
}
static void MpcDrainFail(SparkModelPipelineClient *pl, SparkStatus st) {
	for ( uint32_t i = 0u; i < pl->transaction_capacity; i++ ) {
		SparkModelPipelineTransaction *tx = &pl->transactions[i];
		if ( !tx->active ) continue;
		uint64_t sid = tx->submission_id;
		uint32_t rep = tx->result_reported == 0u ? 1u : 0u;
		pl->rejected_count += rep;
		MpcFillFail(&pl->delivery, tx, (uint32_t)st);
		pl->completed_count++;
		MpcReleaseTx(pl, tx);
		if ( rep && pl->submit_result_function )
			pl->submit_result_function(pl->submit_result_context, sid, st);
		pl->completion_function(pl->completion_context, &pl->delivery);
	}
}
static uint32_t MpcPollMask(const SparkModelPipelineClient *pipeline) {
	struct pollfd descriptors[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT];
	SparkModelResidentClientPollDescriptor descriptor;
	uint32_t count = 0u,index,rank,readable = 0u;
	uint32_t ranks[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT];
	for (rank=0u; rank<pipeline->rank_count; rank++) {
		if ( SparkModelResidentClientNeedsProgress(pipeline->clients[rank]) != 0u ||
			SparkModelResidentClientGetPollDescriptor(pipeline->clients[rank],&descriptor) != SPARK_STATUS_OK ||
				descriptor.fd < 0 ) {
			readable |= UINT32_C(1) << rank;
			continue;
		}
		descriptors[count].fd = descriptor.fd;
		descriptors[count].events = POLLIN;
		descriptors[count].revents = 0;
		ranks[count++] = rank;
	}
	if ( count && poll(descriptors,count,0) < 0 ) return pipeline->all_rank_mask;
	for (index=0u; index<count; index++)
		if ( descriptors[index].revents )
			readable |= UINT32_C(1) << ranks[index];
	return readable;
}
static SparkStatus MpcStepRanks(SparkModelPipelineClient *pl, uint32_t lim, uint32_t rec, uint32_t *fail) {
	SparkStatus st = SPARK_STATUS_OK;
	uint32_t rd = MpcPollMask(pl);
	for ( uint32_t r = pl->rank_count; r != 0u; r-- ) {
		SparkStatus rs = SPARK_STATUS_OK;
		if ( (rd & (UINT32_C(1) << (r - 1u))) != 0u ||
			SparkModelResidentClientNeedsProgress(pl->clients[r - 1u]) != 0u )
			rs = SparkModelResidentClientProgress(pl->clients[r - 1u], lim);
		if ( rs != SPARK_STATUS_OK && st == SPARK_STATUS_OK ) {
			st = rs;
			*fail = r - 1u;
		}
		if ( !rec && (rs != SPARK_STATUS_OK || pl->failed_status != SPARK_STATUS_OK) ) {
			MpcSetFail(pl, rs, r - 1u);
			break;
		}
	}
	return st;
}
static void MpcSelfHeal(SparkModelPipelineClient *pl, SparkStatus st) {
	if ( pl->failed_status == SPARK_STATUS_OK || st != SPARK_STATUS_OK ) return;
	for ( uint32_t r = 0u; r < pl->rank_count; r++ ) {
		SparkModelResidentClientView v;
		if ( SparkModelResidentClientGetView(pl->clients[r], &v) != SPARK_STATUS_OK || !v.connected ) return;
	}
	fprintf(stderr, "pipeline SELF-HEAL: failed_status=%u cleared (all ranks reconnected)\n",
		(uint32_t)pl->failed_status);
	MpcSealEpoch(pl);
	pl->failed_status = SPARK_STATUS_OK;
	pl->failed_stage_index = SPARK_MODEL_PIPELINE_CLIENT_INVALID_STAGE_INDEX;
}
SparkStatus SparkPipeClientProgress(SparkModelPipelineClient *pl, uint32_t max_msgs) {
	uint32_t fail = SPARK_MODEL_PIPELINE_CLIENT_INVALID_STAGE_INDEX, rec;
	if ( !pl || !max_msgs ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	rec = pl->failed_status != SPARK_STATUS_OK ? 1u : 0u;
	if ( rec ) MpcDrainFail(pl, (SparkStatus)pl->failed_status);
	SparkStatus st = MpcStepRanks(pl, max_msgs, rec, &fail);
	if ( st != SPARK_STATUS_OK ) MpcSetFail(pl, st, fail);
	MpcSelfHeal(pl, st);
	if ( st != SPARK_STATUS_OK || pl->failed_status != SPARK_STATUS_OK ) {
		MpcSetFail(pl, st, fail);
		MpcDrainFail(pl, (SparkStatus)pl->failed_status);
		SPARK_RETURN((SparkStatus)pl->failed_status);
	}
	return SPARK_STATUS_OK;
}
uint64_t SparkPipeClientNextNs(const SparkModelPipelineClient *pipeline) {
	uint64_t deadline,candidate;
	uint32_t rank;
	if ( !pipeline ) return 0u;
	deadline = 0u;
	for (rank=0u; rank<pipeline->rank_count; rank++) {
		candidate = SparkModelResidentClientNextProgressNs(pipeline->clients[rank]);
		if ( candidate && (!deadline || candidate < deadline) ) deadline = candidate;
	}
	return deadline;
}
SparkStatus SparkPipeClientPollFds(const SparkModelPipelineClient *pipeline,
	SparkModelResidentClientPollDescriptor *descriptors, uint32_t descriptor_capacity, uint32_t *descriptor_count_out) {
	SparkStatus status;
	uint32_t rank;
	if ( !pipeline || !descriptors || !descriptor_count_out || descriptor_capacity < pipeline->rank_count )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SPARK_STATUS_OK;
	for (rank=0u; status==SPARK_STATUS_OK && rank<pipeline->rank_count; rank++)
		status = SparkModelResidentClientGetPollDescriptor(pipeline->clients[rank],&descriptors[rank]);
	*descriptor_count_out = status == SPARK_STATUS_OK ? pipeline->rank_count : 0u;
	SPARK_RETURN(status);
}
SparkStatus SparkPipeClientAskStatus(SparkModelPipelineClient *pipeline) {
	uint32_t rank;
	if ( !pipeline ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (rank=0u; rank<pipeline->rank_count; rank++)
		(void)SparkModelResidentClientRequestStatus(pipeline->clients[rank]);
	return SPARK_STATUS_OK;
}
typedef SparkStatus (*SparkPipelineCacheOp)(
	SparkModelResidentClient *client,
	const SparkModelServingCacheIdentity *identity,
	uint32_t token_count);
static SparkStatus MpcCacheOp(
	SparkModelPipelineClient *pipeline,
	const SparkModelServingCacheIdentity *identity,
	uint32_t token_count,
	SparkPipelineCacheOp op) {
	uint32_t sent = 0u;
	if ( !pipeline || !identity || !token_count ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t rank = 0u; rank < pipeline->rank_count; rank++ )
		sent += op(pipeline->clients[rank], identity, token_count) == SPARK_STATUS_OK ? 1u : 0u;
	if ( sent != pipeline->rank_count ) SPARK_FAIL(SPARK_STATUS_BUSY);
	return SPARK_STATUS_OK;
}
SparkStatus SparkPipeClientHint(
	SparkModelPipelineClient *pipeline,
	const SparkModelServingCacheIdentity *identity,
	uint32_t token_count) {
	return MpcCacheOp(pipeline, identity, token_count, SparkModelResidentClientCacheHint);
}
SparkStatus SparkPipeClientProbe(
	SparkModelPipelineClient *pipeline,
	const SparkModelServingCacheIdentity *identity,
	uint32_t token_count) {
	return MpcCacheOp(pipeline, identity, token_count, SparkModelResidentClientCacheProbe);
}
SparkStatus SparkPipeClientRankProbe(const SparkModelPipelineClient *pipeline,uint32_t rank_index,
	SparkModelResidentCacheProbeReport *report) {
	if ( !pipeline || !report ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( rank_index >= pipeline->rank_count ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	return SparkModelResidentClientGetCacheProbe(pipeline->clients[rank_index],report);
}
SparkStatus SparkPipeClientRankStatus(const SparkModelPipelineClient *pipeline,
	uint32_t rank_index, SparkModelResidentStatusReport *report) {
	if ( !pipeline || !report ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( rank_index >= pipeline->rank_count ) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	return SparkModelResidentClientGetStatus(pipeline->clients[rank_index],report);
}
SparkStatus SparkPipeClientViewGet(const SparkModelPipelineClient *pl, SparkModelPipelineClientView *v) {
	if ( !pl || !v ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*v = (SparkModelPipelineClientView){
		.abi_version = SPARK_MODEL_PIPELINE_CLIENT_ABI_VERSION,
		.descriptor_bytes = SPARK_MODEL_PIPELINE_CLIENT_VIEW_BYTES,
		.rank_count = pl->rank_count, .active_transaction_count = pl->active_transaction_count,
		.transaction_capacity = pl->transaction_capacity, .failed_status = pl->failed_status,
		.failed_stage_index = pl->failed_stage_index, .first_disconnected_rank = UINT32_MAX,
		.active_continue_lease_count = pl->active_continue_lease_count,
		.submitted_count = pl->submitted_count, .continued_count = pl->continued_count,
		.admitted_count = pl->admitted_count, .rejected_count = pl->rejected_count,
		.completed_count = pl->completed_count,
	};
	for ( uint32_t r = 0u; r < pl->rank_count; r++ ) {
		SparkModelResidentClientView cv;
		if ( SparkModelResidentClientGetView(pl->clients[r], &cv) == SPARK_STATUS_OK && cv.connected ) {
			v->connected_rank_count++;
			if ( !v->max_sequence_positions || cv.max_sequence_positions < v->max_sequence_positions )
				v->max_sequence_positions = cv.max_sequence_positions;
		} else if ( v->first_disconnected_rank == UINT32_MAX )
			v->first_disconnected_rank = pl->rank_contexts[r].rank_index;
	}
	if ( v->connected_rank_count != v->rank_count ) v->max_sequence_positions = 0u;
	return SPARK_STATUS_OK;
}
const SparkModelServingAdapterDescriptor *SparkPipeClientAdapter(const SparkModelPipelineClient *pipeline) {
	return pipeline != 0 ? pipeline->adapter_descriptor : 0;
}

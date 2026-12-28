#include "model_resident_client_core.h"

#ifndef SparkModelResidentClientCanQueueDecision
#error SparkModelResidentClientCanQueueDecision alias required
#endif

SparkStatus SparkModelResidentClientConnect(
	const SparkModelResidentClientConfiguration *cfg,
	SparkModelResidentClient **client_out)
{
	SparkModelResidentClient *c = 0;
	SparkStatus st;
	if (client_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*client_out = 0;
	st = smrc_validate_cfg(cfg);
	if (st == SPARK_STATUS_OK) {
		st = smrc_client_alloc(cfg, &c);
	}
	if (st == SPARK_STATUS_OK) {
		st = smrc_open_endpoint(c, &cfg->endpoint, cfg->connect_timeout_ms);
	}
	if (st == SPARK_STATUS_OK) {
		st = smrc_handshake(c, cfg);
	}
	if (st != SPARK_STATUS_OK) {
		SparkModelResidentClientDestroy(c);
		SPARK_RETURN(st);
	}
	c->connected = 1u;
	c->endpoint = cfg->endpoint;
	c->connect_timeout_ms = cfg->connect_timeout_ms;
	c->rank_index = cfg->rank_index;
	c->stage_index = cfg->stage_index;
	c->next_message_id = 2u;
	c->adapter_descriptor = cfg->adapter_descriptor;
	c->runtime_limits = cfg->runtime_limits;
	c->submit_result_function = cfg->submit_result_function;
	c->submit_result_context = cfg->submit_result_context;
	c->decision_result_function = cfg->decision_result_function;
	c->decision_result_context = cfg->decision_result_context;
	c->completion_function = cfg->completion_function;
	c->completion_context = cfg->completion_context;
	*client_out = c;
	return SPARK_STATUS_OK;
}

void SparkModelResidentClientDestroy(SparkModelResidentClient *client)
{
	smrc_client_free(client);
}

void SparkResidentClientFailStop(SparkModelResidentClient *client)
{
	if (client == 0 || client->connected == 0u) {
		return;
	}
	client->connected = 0u;
	client->status_outstanding = 0u;
	client->probe_outstanding = 0u;
	if (client->fd >= 0) {
		(void)shutdown(client->fd, SHUT_RDWR);
		close(client->fd);
		client->fd = -1;
	}
	memset(client->pending, 0, (size_t)client->queue_capacity * sizeof(client->pending[0]));
	client->pending_count = 0u;
	client->prepared_count = 0u;
	client->session_epoch += 1u;
	if (client->session_epoch == 0u) {
		client->session_epoch = 1u;
	}
	memset(client->outputs, 0, (size_t)client->queue_capacity * sizeof(client->outputs[0]));
	client->output_count = 0u;
	client->output_head = 0u;
	client->input_bytes = 0u;
	client->input_epoch++;
}

static const SparkModelResidentClientPending *smrc_find_pending_const(
	const SparkModelResidentClient *c, uint64_t submission_id)
{
	uint32_t idx;
	for (idx = 0u; idx < c->queue_capacity; idx++) {
		if (c->pending[idx].active != 0u &&
			c->pending[idx].submission_id == submission_id) {
			return &c->pending[idx];
		}
	}
	return 0;
}

static SparkModelResidentClientPending *smrc_find_pending(
	SparkModelResidentClient *c, uint64_t submission_id)
{
	return (SparkModelResidentClientPending *)smrc_find_pending_const(c, submission_id);
}

static SparkModelResidentClientPending *smrc_reserve_pending(
	SparkModelResidentClient *c,
	const SparkModelServingSubmission *sub,
	uint32_t requires_decision)
{
	SparkModelResidentClientPending *p;
	uint32_t idx;
	if (smrc_find_pending(c, sub->submission_id) != 0) {
		return 0;
	}
	for (idx = 0u; idx < c->queue_capacity; idx++) {
		p = &c->pending[idx];
		if (p->active == 0u) {
			memset(p, 0, sizeof(*p));
			p->active = 1u;
			p->requires_decision = requires_decision;
			p->work_kind = sub->work_kind;
			p->active_sequence_count = sub->active_sequence_count;
			p->tokens_per_sequence = sub->tokens_per_sequence;
			p->submission_id = sub->submission_id;
			p->request_id = sub->request_id;
			p->sequence_id = sub->sequence_id;
			p->sequence_position = sub->sequence_position;
			p->control_generation = sub->control_generation;
			p->transaction_id = sub->transaction_id;
			p->dispatch_generation = sub->dispatch_generation;
			p->request_generation = sub->request_generation;
			p->step_generation = sub->step_generation;
			p->residency = sub->residency;
			p->message_id = c->next_message_id++;
			c->pending_count++;
			return p;
		}
	}
	return 0;
}

static void smrc_release_pending(
	SparkModelResidentClient *c, SparkModelResidentClientPending *p)
{
	memset(p, 0, sizeof(*p));
	c->pending_count--;
}

static SparkStatus smrc_flush_out(SparkModelResidentClient *c)
{
	SparkModelResidentClientOutput *out;
	const uint8_t *msg;
	ssize_t n;
	while (c->output_count != 0u) {
		out = &c->outputs[c->output_head];
		msg = c->output_storage + ((uint64_t)c->output_head * c->output_message_capacity);
		n = SparkIoSend(c->fd, msg + out->sent_bytes, out->message_bytes - out->sent_bytes);
		if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
			return SPARK_STATUS_OK;
		}
		if (n <= 0) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		out->sent_bytes += (uint32_t)n;
		if (out->sent_bytes != out->message_bytes) {
			return SPARK_STATUS_OK;
		}
		c->output_head = (c->output_head + 1u) % c->queue_capacity;
		c->output_count--;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus smrc_reserve_out(
	SparkModelResidentClient *c,
	uint32_t min_bytes,
	uint8_t **msg_out,
	SparkModelResidentClientOutput **slot_out)
{
	uint32_t idx;
	if (c->output_count >= c->queue_capacity) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if (c->output_message_capacity < min_bytes) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	idx = (c->output_head + c->output_count) % c->queue_capacity;
	*slot_out = &c->outputs[idx];
	*msg_out = c->output_storage + ((uint64_t)idx * c->output_message_capacity);
	return SPARK_STATUS_OK;
}

static void smrc_commit_out(
	SparkModelResidentClient *c, SparkModelResidentClientOutput *slot, uint32_t bytes)
{
	slot->message_bytes = bytes;
	slot->sent_bytes = 0u;
	c->output_count++;
	(void)smrc_flush_out(c);
}

static SparkStatus smrc_encode_sub(
	SparkModelResidentClient *c,
	const SparkModelServingSubmission *sub,
	uint32_t kind,
	uint64_t msg_id,
	uint32_t *bytes_out)
{
	uint32_t idx = (c->output_head + c->output_count) % c->queue_capacity;
	uint8_t *dst = c->output_storage + ((uint64_t)idx * c->output_message_capacity);
	if (kind == SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE) {
		return SparkModelResidentIpcEncodePreparation(
			sub, msg_id, dst, c->output_message_capacity, bytes_out);
	}
	return SparkModelResidentIpcEncodeContinuation(
		sub, msg_id, c->client_generation, dst, c->output_message_capacity, bytes_out);
}

static SparkStatus smrc_preflight_sub(
	SparkModelResidentClient *c,
	const SparkModelServingSubmission *sub,
	const void *encoded,
	uint32_t encoded_bytes)
{
	SparkStatus st = smrc_ensure_connected(c);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	if (c->connected == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (encoded == 0) {
		st = SparkModelServingAdapterValidateRuntimeSubmissionPrevalidated(
			c->adapter_descriptor, &c->runtime_limits, sub);
		if (st != SPARK_STATUS_OK) {
			SPARK_RETURN(st);
		}
	}
	if (sub->submission_id <= c->last_submission_id) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (c->output_count >= c->queue_capacity || c->pending_count >= c->queue_capacity) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if (encoded != 0 && encoded_bytes > c->output_message_capacity) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus smrc_queue_sub(
	SparkModelResidentClient *c,
	const SparkModelServingSubmission *sub,
	uint32_t kind,
	const void *encoded,
	uint32_t encoded_bytes)
{
	SparkModelResidentClientPending *p;
	SparkModelResidentClientOutput *out;
	uint8_t *msg;
	uint32_t msg_bytes = 0u;
	uint32_t is_prep = SparkModelResidentIpcIsPreparationKind(kind);
	SparkStatus st = smrc_preflight_sub(c, sub, encoded, encoded_bytes);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	p = smrc_reserve_pending(c, sub, is_prep);
	if (p == 0) {
		SPARK_FAIL(SPARK_STATUS_DUPLICATE);
	}
	(void)smrc_reserve_out(c, 0u, &msg, &out);
	if (encoded != 0) {
		memcpy(msg, encoded, encoded_bytes);
		msg_bytes = encoded_bytes;
		st = SparkModelResidentIpcStampSubmission(
			msg, msg_bytes, p->message_id, is_prep == 0u ? c->client_generation : 0u);
	} else {
		st = smrc_encode_sub(c, sub, kind, p->message_id, &msg_bytes);
	}
	if (st != SPARK_STATUS_OK) {
		smrc_release_pending(c, p);
		SPARK_RETURN(st);
	}
	p->continued = is_prep == 0u ? 1u : 0u;
	c->submitted_count++;
	c->last_submission_id = sub->submission_id;
	smrc_commit_out(c, out, msg_bytes);
	return SPARK_STATUS_OK;
}

static SparkStatus smrc_submit_kind(
	SparkModelResidentClient *c,
	const SparkModelServingSubmission *submission,
	uint32_t kind)
{
	if (c == 0 || submission == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (submission->hidden_input_address != 0 || submission->hidden_input_bytes != 0u ||
		submission->hidden_output_address != 0 || submission->hidden_output_bytes != 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (submission->boundary_sideband_input_address != 0 ||
		submission->boundary_sideband_input_bytes != 0u ||
		submission->boundary_sideband_output_address != 0 ||
		submission->boundary_sideband_output_bytes != 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return smrc_queue_sub(c, submission, kind, 0, 0u);
}

SparkStatus SparkModelResidentClientPrepare(
	SparkModelResidentClient *client, const SparkModelServingSubmission *submission)
{
	return smrc_submit_kind(client, submission, SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE);
}

SparkStatus SparkResidentClientCanContinue(
	const SparkModelResidentClient *client, const SparkModelServingSubmission *sub)
{
	uint32_t msg_bytes = 0u;
	uint32_t tree_rows;
	SparkStatus st;
	if (client == 0 || client->connected == 0u || sub == 0 ||
		client->client_generation == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ((client->adapter_descriptor->capability_flags &
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE) == 0u) {
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	st = SparkModelServingAdapterValidateRuntimeSubmissionPrevalidated(
		client->adapter_descriptor, &client->runtime_limits, sub);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	if (sub->submission_id <= client->last_submission_id) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (client->output_count >= client->queue_capacity ||
		client->pending_count >= client->queue_capacity) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	tree_rows = (sub->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u
		? sub->row_count : 0u;
	st = SparkModelResidentIpcCalculateSubmitBytes(
		sub->lane_count, sub->row_count, sub->cache_block_identity_count,
		sub->model_extension_bytes, tree_rows, &msg_bytes);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	if (msg_bytes > client->output_message_capacity) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentClientContinue(
	SparkModelResidentClient *client, const SparkModelServingSubmission *submission)
{
	SparkStatus st = SparkResidentClientCanContinue(client, submission);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	return smrc_submit_kind(client, submission, SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE);
}

SparkStatus SparkResidentClientCanEncoded(
	const SparkModelResidentClient *client, uint64_t submission_id, uint32_t msg_bytes)
{
	if (client == 0 || client->connected == 0u || client->client_generation == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ((client->adapter_descriptor->capability_flags &
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE) == 0u) {
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	if (submission_id <= client->last_submission_id) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (client->output_count >= client->queue_capacity ||
		client->pending_count >= client->queue_capacity) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if (msg_bytes > client->output_message_capacity) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkResidentClientSendEncoded(
	SparkModelResidentClient *client,
	const SparkModelServingSubmission *sub,
	const void *msg,
	uint32_t msg_bytes)
{
	const SparkModelResidentIpcHeader *hdr = (const SparkModelResidentIpcHeader *)msg;
	if (client == 0 || sub == 0 || msg == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (msg_bytes < SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES ||
		SparkModelResidentIpcIsSubmissionKind(hdr->kind) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (SparkModelResidentIpcIsPreparationKind(hdr->kind) == 0u) {
		SparkStatus st = SparkResidentClientCanEncoded(client, sub->submission_id, msg_bytes);
		if (st != SPARK_STATUS_OK) {
			SPARK_RETURN(st);
		}
	}
	return smrc_queue_sub(client, sub, hdr->kind, msg, msg_bytes);
}

static void smrc_fill_decision_sub(
	SparkModelServingSubmission *sub, const SparkModelResidentClientPending *p)
{
	memset(sub, 0, sizeof(*sub));
	sub->submission_id = p->submission_id;
	sub->control_generation = p->control_generation;
	sub->transaction_id = p->transaction_id;
	sub->dispatch_generation = p->dispatch_generation;
}

SparkStatus SparkResidentClientCanDecide(
	const SparkModelResidentClient *client, uint64_t submission_id, uint32_t kind)
{
	const SparkModelResidentClientPending *p;
	SparkModelResidentIpcDecision dec;
	SparkModelServingSubmission sub;
	if (client == 0 || client->connected == 0u || submission_id == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (kind != SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT &&
		kind != SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	p = smrc_find_pending_const(client, submission_id);
	if (p == 0 || p->requires_decision == 0u || p->prepared == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (p->committed != 0u || p->decision_kind != 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (client->output_count >= client->queue_capacity) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if (client->output_message_capacity < SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	smrc_fill_decision_sub(&sub, p);
	return SparkModelResidentIpcInitializeDecision(&dec, client->next_message_id, kind, &sub);
}

static SparkStatus smrc_queue_decision(
	SparkModelResidentClient *c, SparkModelResidentClientPending *p, uint32_t kind)
{
	SparkModelResidentClientOutput *out;
	SparkModelServingSubmission sub;
	uint8_t *msg;
	SparkStatus st = SparkResidentClientCanDecide(c, p->submission_id, kind);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	st = smrc_reserve_out(c, SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES, &msg, &out);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	smrc_fill_decision_sub(&sub, p);
	st = SparkModelResidentIpcInitializeDecision(
		(SparkModelResidentIpcDecision *)msg, c->next_message_id, kind, &sub);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	p->decision_message_id = c->next_message_id++;
	p->decision_kind = kind;
	smrc_commit_out(c, out, SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES);
	return SPARK_STATUS_OK;
}

static SparkStatus smrc_decide(
	SparkModelResidentClient *c, uint64_t submission_id, uint32_t kind)
{
	SparkModelResidentClientPending *p;
	SparkStatus st;
	if (c == 0 || c->connected == 0u || submission_id == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	p = smrc_find_pending(c, submission_id);
	if (p == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	st = smrc_queue_decision(c, p, kind);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentClientCommit(
	SparkModelResidentClient *client, uint64_t submission_id)
{
	return smrc_decide(client, submission_id, SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT);
}

SparkStatus SparkModelResidentClientAbort(
	SparkModelResidentClient *client, uint64_t submission_id)
{
	return smrc_decide(client, submission_id, SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT);
}

static SparkStatus smrc_on_submit_result(
	SparkModelResidentClient *c,
	const SparkModelResidentIpcSubmitResult *res,
	uint32_t msg_bytes)
{
	SparkModelResidentClientPending *p;
	SparkStatus st = SparkModelResidentIpcValidateHeader(
		res != 0 ? &res->header : 0, msg_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_SUBMIT_RESULT,
		SPARK_MODEL_RESIDENT_IPC_SUBMIT_RESULT_BYTES);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	p = smrc_find_pending(c, res->submission_id);
	if (p == 0) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	st = SparkModelResidentIpcValidateSubmitResult(
		res, msg_bytes, p->message_id, p->submission_id);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	if (p->result_received != 0u) {
		SPARK_FAIL(SPARK_STATUS_DUPLICATE);
	}
	p->result_received = 1u;
	st = (SparkStatus)res->status;
	if (st == SPARK_STATUS_OK && p->requires_decision != 0u) {
		p->prepared = 1u;
		c->prepared_count++;
		c->prepared_total++;
	} else if (st == SPARK_STATUS_OK) {
		p->committed = 1u;
		c->admitted_count++;
		c->continued_total += p->continued != 0u ? 1u : 0u;
	} else {
		c->rejected_count++;
		smrc_release_pending(c, p);
	}
	if (c->submit_result_function != 0) {
		c->submit_result_function(c->submit_result_context, res->submission_id, st);
	}
	return SPARK_STATUS_OK;
}

static uint32_t smrc_completion_mismatch(
	const SparkModelResidentClientPending *p,
	const SparkModelServingCompletion *comp,
	uint64_t msg_id)
{
	if (msg_id != p->message_id || p->request_id != comp->request_id ||
		p->sequence_id != comp->sequence_id) {
		return 1u;
	}
	if (p->sequence_position != comp->sequence_position ||
		p->control_generation != comp->control_generation ||
		p->transaction_id != comp->transaction_id) {
		return 1u;
	}
	if (p->dispatch_generation != comp->dispatch_generation ||
		p->request_generation != comp->request_generation ||
		p->step_generation != comp->step_generation) {
		return 1u;
	}
	return 0u;
}

static SparkStatus smrc_on_completion(
	SparkModelResidentClient *c, const void *msg, uint32_t msg_bytes)
{
	SparkModelServingCompletion *comp = c->completion;
	SparkModelResidentClientPending *pending;
	uint64_t msg_id;
	SparkStatus st = SparkModelResidentIpcDecodeCompletionReplacing(msg, msg_bytes, comp);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	pending = smrc_find_pending(c, comp->submission_id);
	if (pending == 0 || pending->committed == 0u) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	st = SparkModelServingAdapterValidateStageCompletionPrevalidated(
		c->adapter_descriptor, c->stage_index, pending->work_kind,
		pending->active_sequence_count, pending->tokens_per_sequence,
		&pending->residency, comp);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	msg_id = ((const SparkModelResidentIpcHeader *)msg)->message_id;
	if (smrc_completion_mismatch(pending, comp, msg_id) != 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	c->completed_count++;
	smrc_release_pending(c, pending);
	c->completion_function(c->completion_context, comp);
	return SPARK_STATUS_OK;
}

static void smrc_apply_decision(
	SparkModelResidentClient *c,
	SparkModelResidentClientPending *p,
	uint32_t kind,
	SparkStatus st)
{
	c->prepared_count--;
	if (st == SPARK_STATUS_OK && kind == SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT) {
		p->prepared = 0u;
		p->committed = 1u;
		c->admitted_count++;
		return;
	}
	if (st == SPARK_STATUS_OK) {
		c->aborted_count++;
	} else {
		c->rejected_count++;
	}
	smrc_release_pending(c, p);
}

static SparkStatus smrc_on_decision_result(
	SparkModelResidentClient *c,
	const SparkModelResidentIpcDecisionResult *res,
	uint32_t msg_bytes)
{
	SparkModelResidentClientPending *p;
	SparkModelServingSubmission sub;
	SparkModelResidentDecisionResultFunction cb;
	void *cb_ctx;
	uint64_t sub_id;
	uint32_t kind;
	SparkStatus st;
	p = res != 0 ? smrc_find_pending(c, res->submission_id) : 0;
	if (p == 0 || p->prepared == 0u || p->decision_kind == 0u ||
		p->decision_result_received != 0u) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	smrc_fill_decision_sub(&sub, p);
	st = SparkModelResidentIpcValidateDecisionResult(
		res, msg_bytes, p->decision_message_id, p->decision_kind, &sub);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	p->decision_result_received = 1u;
	st = (SparkStatus)res->status;
	kind = p->decision_kind;
	sub_id = p->submission_id;
	cb = c->decision_result_function;
	cb_ctx = c->decision_result_context;
	smrc_apply_decision(c, p, kind, st);
	if (cb != 0) {
		cb(cb_ctx, sub_id, kind, st);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus smrc_on_status(
	SparkModelResidentClient *c,
	const SparkModelResidentIpcStatusReport *rep,
	uint32_t msg_bytes)
{
	SparkStatus st;
	if (c->status_outstanding == 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	st = SparkModelResidentIpcValidateStatusReport(
		rep, msg_bytes, c->status_message_id, c->rank_index, c->stage_index);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	c->status_report.generation++;
	c->status_report.received_ns = SparkMonotonicNs();
	c->status_report.client_generation = rep->client_generation;
	c->status_report.status = rep->status;
	c->status_report.rank_index = rep->rank_index;
	c->status_report.stage_index = rep->stage_index;
	c->status_report.residentd_pid = rep->residentd_pid;
	c->status_report.adapter_snapshot = rep->adapter_snapshot;
	c->status_outstanding = 0u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkResidentClientAskStatus(SparkModelResidentClient *client)
{
	SparkModelResidentClientOutput *out;
	uint8_t *msg;
	SparkStatus st;
	if (client == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (client->connected == 0u) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (client->status_outstanding != 0u) {
		SPARK_FAIL(SPARK_STATUS_DUPLICATE);
	}
	st = smrc_reserve_out(
		client, SPARK_MODEL_RESIDENT_IPC_STATUS_REQUEST_BYTES, &msg, &out);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	st = SparkModelResidentIpcInitializeStatusRequest(
		(SparkModelResidentIpcStatusRequest *)msg, client->next_message_id);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	client->status_message_id = client->next_message_id++;
	client->status_outstanding = 1u;
	smrc_commit_out(client, out, SPARK_MODEL_RESIDENT_IPC_STATUS_REQUEST_BYTES);
	return SPARK_STATUS_OK;
}

SparkStatus SparkResidentClientHintCache(
	SparkModelResidentClient *client,
	const SparkModelServingCacheIdentity *id,
	uint32_t token_count)
{
	SparkModelResidentClientOutput *out;
	uint8_t *msg;
	SparkStatus st;
	if (client == 0 || id == 0 || token_count == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (client->connected == 0u) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	st = smrc_reserve_out(client, SPARK_MODEL_RESIDENT_IPC_CACHE_HINT_BYTES, &msg, &out);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	st = SparkModelResidentIpcInitializeCacheHint(
		(SparkModelResidentIpcCacheHint *)msg, client->next_message_id, id, token_count);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	client->next_message_id++;
	smrc_commit_out(client, out, SPARK_MODEL_RESIDENT_IPC_CACHE_HINT_BYTES);
	return SPARK_STATUS_OK;
}

SparkStatus SparkResidentClientProbeCache(
	SparkModelResidentClient *client,
	const SparkModelServingCacheIdentity *id,
	uint32_t token_count)
{
	SparkModelResidentClientOutput *out;
	uint8_t *msg;
	SparkStatus st;
	if (client == 0 || id == 0 || token_count == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (client->connected == 0u) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (client->probe_outstanding != 0u) {
		SPARK_FAIL(SPARK_STATUS_DUPLICATE);
	}
	st = smrc_reserve_out(client, SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_BYTES, &msg, &out);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	st = SparkModelResidentIpcInitializeCacheProbe(
		(SparkModelResidentIpcCacheProbe *)msg, client->next_message_id, id, token_count);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	client->probe_message_id = client->next_message_id++;
	client->probe_outstanding = 1u;
	smrc_commit_out(client, out, SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_BYTES);
	return SPARK_STATUS_OK;
}

static SparkStatus smrc_on_cache_probe(
	SparkModelResidentClient *c,
	const SparkModelResidentIpcCacheProbeReport *rep,
	uint32_t msg_bytes)
{
	SparkStatus st;
	if (c->probe_outstanding == 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	st = SparkModelResidentIpcValidateCacheProbeReport(
		rep, msg_bytes, c->probe_message_id, c->rank_index);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	c->probe_report.generation++;
	c->probe_report.identity = rep->identity;
	c->probe_report.token_count = rep->token_count;
	c->probe_report.status = rep->status;
	c->probe_report.probe = rep->probe;
	c->probe_outstanding = 0u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkResidentClientProbeGet(
	const SparkModelResidentClient *client, SparkModelResidentCacheProbeReport *report)
{
	if (client == 0 || report == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*report = client->probe_report;
	return SPARK_STATUS_OK;
}

SparkStatus SparkResidentClientStatusGet(
	const SparkModelResidentClient *client, SparkModelResidentStatusReport *report)
{
	if (client == 0 || report == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*report = client->status_report;
	return SPARK_STATUS_OK;
}

static SparkStatus smrc_process_msg(
	SparkModelResidentClient *c, const void *msg, uint32_t msg_bytes)
{
	const SparkModelResidentIpcHeader *hdr = (const SparkModelResidentIpcHeader *)msg;
	if (hdr->kind == SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REPORT) {
		return smrc_on_status(c, (const SparkModelResidentIpcStatusReport *)msg, msg_bytes);
	}
	if (hdr->kind == SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE_REPORT) {
		return smrc_on_cache_probe(
			c, (const SparkModelResidentIpcCacheProbeReport *)msg, msg_bytes);
	}
	if (hdr->kind == SPARK_MODEL_RESIDENT_IPC_KIND_SUBMIT_RESULT) {
		return smrc_on_submit_result(
			c, (const SparkModelResidentIpcSubmitResult *)msg, msg_bytes);
	}
	if (hdr->kind == SPARK_MODEL_RESIDENT_IPC_KIND_COMPLETION) {
		return smrc_on_completion(c, msg, msg_bytes);
	}
	if (hdr->kind == SPARK_MODEL_RESIDENT_IPC_KIND_DECISION_RESULT) {
		return smrc_on_decision_result(
			c, (const SparkModelResidentIpcDecisionResult *)msg, msg_bytes);
	}
	SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
}

static uint32_t smrc_buffered_bytes(const SparkModelResidentClient *c)
{
	const SparkModelResidentIpcHeader *hdr = (const SparkModelResidentIpcHeader *)c->input;
	if (c->input_bytes < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES) {
		return 0u;
	}
	return hdr->message_bytes;
}

#include "model_resident_client_helpers.h"

static SparkStatus smrc_read_loop(SparkModelResidentClient *c, uint32_t max_msgs)
{
	uint32_t drained = 0u;
	uint32_t processed = 0u;
	while (processed < max_msgs) {
		uint32_t n = smrc_buffered_bytes(c);
		uint32_t done = 0u;
		SparkStatus st;
		if (smr_cli_bad_len(c, n) != 0u) {
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
		if (n == 0u || c->input_bytes < n) {
			st = smr_cli_recv(c, &drained, &done);
			if (st != SPARK_STATUS_OK || done != 0u) {
				return st;
			}
			continue;
		}
		st = smr_cli_handle(c, n, &drained);
		if (st != SPARK_STATUS_OK) {
			SPARK_RETURN(st);
		}
		processed++;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentClientProgress(
	SparkModelResidentClient *client, uint32_t maximum_message_count)
{
	SparkStatus st;
	if (client == 0 || maximum_message_count == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	st = smrc_ensure_connected(client);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	st = smrc_flush_out(client);
	if (st == SPARK_STATUS_OK) {
		st = smrc_read_loop(client, maximum_message_count);
		if (st != SPARK_STATUS_OK && st != SPARK_STATUS_IO_ERROR) {
			fprintf(stderr, "client_stream_rejected rank=%u status=%u\n",
				(uint32_t)client->rank_index, (uint32_t)st);
			SparkResidentClientFailStop(client);
			SPARK_RETURN(st);
		}
	}
	if (st == SPARK_STATUS_IO_ERROR) {
		fprintf(stderr, "client_connection_lost rank=%u\n", (uint32_t)client->rank_index);
		SparkResidentClientFailStop(client);
	}
	SPARK_RETURN(st);
}

uint64_t SparkResidentClientNextNs(const SparkModelResidentClient *client)
{
	uint32_t n;
	if (client == 0) {
		return 0u;
	}
	if (client->connected == 0u) {
		return client->reconnect_not_before_ns != 0u ? client->reconnect_not_before_ns : 1u;
	}
	if (client->input_bytes < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES) {
		return 0u;
	}
	n = smrc_buffered_bytes(client);
	if (n < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES || n > client->input_capacity) {
		return 1u;
	}
	return client->input_bytes >= n ? 1u : 0u;
}

uint32_t SparkResidentClientNeedsPoll(const SparkModelResidentClient *client)
{
	if (client == 0 || client->connected == 0u || client->output_count != 0u) {
		return 1u;
	}
	return SparkResidentClientNextNs(client) != 0u ? 1u : 0u;
}

SparkStatus SparkResidentClientPollFd(
	const SparkModelResidentClient *client,
	SparkModelResidentClientPollDescriptor *desc)
{
	if (client == 0 || desc == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(desc, 0, sizeof(*desc));
	desc->abi_version = SPARK_MODEL_RESIDENT_CLIENT_ABI_VERSION;
	desc->descriptor_bytes = SPARK_MODEL_RESIDENT_CLIENT_POLL_DESCRIPTOR_BYTES;
	if (client->connected == 0u) {
		desc->fd = -1;
		desc->events = 0u;
		return SPARK_STATUS_OK;
	}
	desc->fd = client->fd;
	desc->events = SPARK_MODEL_RESIDENT_CLIENT_POLL_READ;
	if (client->output_count != 0u) {
		desc->events |= SPARK_MODEL_RESIDENT_CLIENT_POLL_WRITE;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkResidentClientViewGet(
	const SparkModelResidentClient *client, SparkModelResidentClientView *view)
{
	if (client == 0 || view == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(view, 0, sizeof(*view));
	view->abi_version = SPARK_MODEL_RESIDENT_CLIENT_ABI_VERSION;
	view->descriptor_bytes = SPARK_MODEL_RESIDENT_CLIENT_VIEW_BYTES;
	view->connected = client->connected;
	view->queued_message_count = client->output_count;
	view->pending_submission_count = client->pending_count;
	view->queue_capacity = client->queue_capacity;
	view->max_active_sequence_count = client->runtime_limits.max_active_sequence_count;
	view->max_input_row_count = client->runtime_limits.max_input_row_count;
	view->resident_sequence_capacity = client->runtime_limits.resident_sequence_capacity;
	view->kv_logical_page_capacity = client->runtime_limits.kv_logical_page_capacity;
	view->kv_physical_page_capacity = client->runtime_limits.kv_physical_page_capacity;
	view->prepared_submission_count = client->prepared_count;
	view->max_sequence_positions = client->max_sequence_positions;
	view->client_generation = client->client_generation;
	view->submission_id_floor = client->submission_id_floor;
	view->submitted_count = client->submitted_count;
	view->prepared_count = client->prepared_total;
	view->continued_count = client->continued_total;
	view->admitted_count = client->admitted_count;
	view->rejected_count = client->rejected_count;
	view->aborted_count = client->aborted_count;
	view->completed_count = client->completed_count;
	return SPARK_STATUS_OK;
}

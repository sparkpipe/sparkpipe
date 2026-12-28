#include "model_resident_ipc_helpers.h"

_Static_assert(sizeof(SparkModelDriverKvStoreCounters) == 336u, "kv store counters ABI");
_Static_assert(sizeof(SparkModelResidentIpcStatusReport) ==
	56u + sizeof(SparkModelServingAdapterSnapshot), "status report ABI");
_Static_assert(sizeof(SparkModelResidentIpcCacheProbe) == 72u &&
	sizeof(SparkModelResidentIpcCacheProbeReport) == 96u, "cache probe ABI");

static SparkStatus IpcCopyIdent(
	char aid[SPARK_MODEL_RESIDENT_IPC_ID_BYTES], char mid[SPARK_MODEL_RESIDENT_IPC_ID_BYTES],
	char rev[SPARK_MODEL_RESIDENT_IPC_REVISION_BYTES], char sha[SPARK_MODEL_RESIDENT_IPC_SHA256_BYTES],
	const SparkModelServingAdapterDescriptor *d)
{
	SparkStatus st = smr_ipc_copy_text(aid, SPARK_MODEL_RESIDENT_IPC_ID_BYTES, d->adapter_id);
	if (!st)
		st = smr_ipc_copy_text(mid, SPARK_MODEL_RESIDENT_IPC_ID_BYTES, d->model_id);
	if (!st)
		st = smr_ipc_copy_text(rev, SPARK_MODEL_RESIDENT_IPC_REVISION_BYTES, d->model_revision);
	if (!st)
		st = smr_ipc_copy_text(sha, SPARK_MODEL_RESIDENT_IPC_SHA256_BYTES, d->artifact_sha256);
	return st;
}

static uint32_t IpcIdentMatches(
	const char aid[SPARK_MODEL_RESIDENT_IPC_ID_BYTES], const char mid[SPARK_MODEL_RESIDENT_IPC_ID_BYTES],
	const char rev[SPARK_MODEL_RESIDENT_IPC_REVISION_BYTES], const char sha[SPARK_MODEL_RESIDENT_IPC_SHA256_BYTES],
	const SparkModelServingAdapterDescriptor *d)
{
	if (!smr_ipc_text_eq(aid, SPARK_MODEL_RESIDENT_IPC_ID_BYTES, d->adapter_id))
		return 0u;
	if (!smr_ipc_text_eq(mid, SPARK_MODEL_RESIDENT_IPC_ID_BYTES, d->model_id))
		return 0u;
	if (!smr_ipc_text_eq(rev, SPARK_MODEL_RESIDENT_IPC_REVISION_BYTES, d->model_revision))
		return 0u;
	return smr_ipc_text_eq(sha, SPARK_MODEL_RESIDENT_IPC_SHA256_BYTES, d->artifact_sha256);
}

SparkStatus SparkIpcCheckHeader(
	const SparkModelResidentIpcHeader *hdr, uint32_t msg_bytes,
	uint32_t expected_kind, uint32_t expected_desc_bytes)
{
	if (!hdr || msg_bytes < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES ||
		msg_bytes > SPARK_MODEL_RESIDENT_IPC_MAX_MESSAGE_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (hdr->magic != SPARK_MODEL_RESIDENT_IPC_MAGIC ||
		hdr->abi_version != SPARK_MODEL_RESIDENT_IPC_ABI_VERSION ||
		hdr->descriptor_bytes != expected_desc_bytes)
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	if (hdr->kind != expected_kind || hdr->message_bytes != msg_bytes)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (hdr->reserved0 || !hdr->message_id)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

SparkStatus SparkIpcInitHello(const SparkIpcHelloReq *r)
{
	SparkStatus st = SparkModelServingAdapterValidateDescriptor(r->descriptor);
	if (!r->hello || !r->message_id || !r->session_epoch)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (st)
		SPARK_RETURN(st);
	memset(r->hello, 0, sizeof(*r->hello));
	smr_ipc_init_hdr(&r->hello->header, SPARK_MODEL_RESIDENT_IPC_KIND_HELLO,
		SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES, SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES, r->message_id);
	r->hello->rank_index = r->rank_index;
	r->hello->stage_index = r->stage_index;
	r->hello->session_epoch = r->session_epoch;
	SPARK_RETURN(IpcCopyIdent(r->hello->adapter_id, r->hello->model_id,
		r->hello->model_revision, r->hello->artifact_sha256, r->descriptor));
}

SparkStatus SparkIpcCheckHello(
	const SparkModelResidentIpcHello *h, uint32_t msg_bytes,
	uint32_t rank_index, uint32_t stage_index,
	const SparkModelServingAdapterDescriptor *d)
{
	SparkStatus st = SparkIpcCheckHeader(h ? &h->header : 0, msg_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_HELLO, SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES);
	if (!st)
		st = SparkModelServingAdapterValidateDescriptor(d);
	if (st)
		SPARK_RETURN(st);
	if (h->rank_index != rank_index || h->stage_index != stage_index)
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	if (!h->session_epoch || !IpcIdentMatches(h->adapter_id, h->model_id, h->model_revision, h->artifact_sha256, d))
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

static void IpcFillAckLimits(
	SparkModelResidentIpcHelloAck *ack, const SparkModelServingAdapterDescriptor *d,
	const SparkModelServingRuntimeLimits *lim, uint32_t stage_idx)
{
	ack->adapter_capability_flags = d->capability_flags;
	ack->max_inflight_submission_count = lim->max_inflight_submission_count;
	ack->max_active_sequence_count = lim->max_active_sequence_count;
	ack->max_input_row_count = lim->max_input_row_count;
	ack->resident_sequence_capacity = lim->resident_sequence_capacity;
	ack->kv_logical_page_capacity = lim->kv_logical_page_capacity;
	ack->kv_physical_page_capacity = lim->kv_physical_page_capacity;
	ack->output_vocabulary = lim->output_vocabulary;
	ack->boundary_format = d->boundary_format;
	ack->boundary_element_count = d->boundary_element_count;
	ack->boundary_element_bytes = d->boundary_element_bytes;
	ack->linear_weight_codec = d->linear_weight_codec;
	ack->expert_weight_codec = d->expert_weight_codec;
	ack->kv_cache_codec = d->kv_cache_codec;
	if (stage_idx) {
		ack->input_sideband_kind = d->boundary_sideband_kinds[stage_idx - 1u];
		ack->input_sideband_bytes_per_sequence = d->boundary_sideband_bytes_per_sequence[stage_idx - 1u];
	}
	if (stage_idx + 1u < d->stage_count) {
		ack->output_sideband_kind = d->boundary_sideband_kinds[stage_idx];
		ack->output_sideband_bytes_per_sequence = d->boundary_sideband_bytes_per_sequence[stage_idx];
	}
}

SparkStatus SparkIpcInitAck(const SparkIpcAckReq *r)
{
	SparkStatus st = SparkModelServingAdapterValidateRuntimeLimits(r->descriptor, r->runtime_limits);
	if (!r->ack || !r->message_id || !r->client_generation)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (st)
		SPARK_RETURN(st);
	if (r->rank_index >= r->descriptor->stage_count || r->stage_index >= r->descriptor->stage_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(r->ack, 0, sizeof(*r->ack));
	smr_ipc_init_hdr(&r->ack->header, SPARK_MODEL_RESIDENT_IPC_KIND_HELLO_ACK,
		SPARK_MODEL_RESIDENT_IPC_HELLO_ACK_BYTES, SPARK_MODEL_RESIDENT_IPC_HELLO_ACK_BYTES, r->message_id);
	r->ack->status = (uint32_t)r->status;
	r->ack->client_generation = r->client_generation;
	r->ack->session_epoch = r->session_epoch;
	r->ack->rank_index = r->rank_index;
	r->ack->stage_index = r->stage_index;
	r->ack->max_sequence_positions = r->max_sequence_positions;
	IpcFillAckLimits(r->ack, r->descriptor, r->runtime_limits, r->stage_index);
	SPARK_RETURN(IpcCopyIdent(r->ack->adapter_id, r->ack->model_id,
		r->ack->model_revision, r->ack->artifact_sha256, r->descriptor));
}

static uint32_t IpcAckLimitsEq(
	const SparkModelResidentIpcHelloAck *a, const SparkModelServingRuntimeLimits *lim)
{
	if (a->max_inflight_submission_count != lim->max_inflight_submission_count) return 0u;
	if (a->max_active_sequence_count != lim->max_active_sequence_count) return 0u;
	if (a->max_input_row_count != lim->max_input_row_count) return 0u;
	if (a->resident_sequence_capacity != lim->resident_sequence_capacity) return 0u;
	if (a->kv_logical_page_capacity != lim->kv_logical_page_capacity) return 0u;
	if (a->kv_physical_page_capacity != lim->kv_physical_page_capacity) return 0u;
	return a->output_vocabulary == lim->output_vocabulary;
}

static uint32_t IpcAckDescEq(
	const SparkModelResidentIpcHelloAck *a, const SparkModelServingAdapterDescriptor *d, uint32_t s)
{
	uint32_t ik = s ? d->boundary_sideband_kinds[s - 1u] : 0u;
	uint32_t ib = s ? d->boundary_sideband_bytes_per_sequence[s - 1u] : 0u;
	uint32_t ok = s + 1u < d->stage_count ? d->boundary_sideband_kinds[s] : 0u;
	uint32_t ob = s + 1u < d->stage_count ? d->boundary_sideband_bytes_per_sequence[s] : 0u;
	if (a->adapter_capability_flags != d->capability_flags || a->boundary_format != d->boundary_format)
		return 0u;
	if (a->boundary_element_count != d->boundary_element_count || a->boundary_element_bytes != d->boundary_element_bytes)
		return 0u;
	if (a->linear_weight_codec != d->linear_weight_codec || a->expert_weight_codec != d->expert_weight_codec)
		return 0u;
	if (a->kv_cache_codec != d->kv_cache_codec)
		return 0u;
	if (a->input_sideband_kind != ik || a->input_sideband_bytes_per_sequence != ib)
		return 0u;
	return a->output_sideband_kind == ok && a->output_sideband_bytes_per_sequence == ob;
}

SparkStatus SparkIpcCheckAck(const SparkIpcAckCheck *r)
{
	const SparkModelResidentIpcHelloAck *a = r->ack;
	SparkStatus st = SparkIpcCheckHeader(a ? &a->header : 0, r->message_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_HELLO_ACK, SPARK_MODEL_RESIDENT_IPC_HELLO_ACK_BYTES);
	if (!st)
		st = SparkModelServingAdapterValidateRuntimeLimits(r->descriptor, r->runtime_limits);
	if (st)
		SPARK_RETURN(st);
	if (r->rank_index >= r->descriptor->stage_count || r->stage_index >= r->descriptor->stage_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (a->status > SPARK_STATUS_MAXIMUM || !a->client_generation)
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	if (a->session_epoch != r->session_epoch || a->header.message_id != r->message_id)
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	if (a->rank_index != r->rank_index || a->stage_index != r->stage_index ||
		(a->status == 0 && !a->max_sequence_positions))
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	if (!IpcAckLimitsEq(a, r->runtime_limits) || !IpcAckDescEq(a, r->descriptor, r->stage_index) ||
		!IpcIdentMatches(a->adapter_id, a->model_id, a->model_revision, a->artifact_sha256, r->descriptor))
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

SparkStatus SparkIpcInitResult(
	SparkModelResidentIpcSubmitResult *res, uint64_t msg_id, uint64_t sub_id, SparkStatus status)
{
	if (!res || !msg_id)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!sub_id || status > SPARK_STATUS_MAXIMUM)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(res, 0, sizeof(*res));
	smr_ipc_init_hdr(&res->header, SPARK_MODEL_RESIDENT_IPC_KIND_SUBMIT_RESULT,
		SPARK_MODEL_RESIDENT_IPC_SUBMIT_RESULT_BYTES, SPARK_MODEL_RESIDENT_IPC_SUBMIT_RESULT_BYTES, msg_id);
	res->submission_id = sub_id;
	res->status = (uint32_t)status;
	return SPARK_STATUS_OK;
}

SparkStatus SparkIpcCheckResult(
	const SparkModelResidentIpcSubmitResult *res, uint32_t msg_bytes, uint64_t msg_id, uint64_t sub_id)
{
	SparkStatus st = SparkIpcCheckHeader(res ? &res->header : 0, msg_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_SUBMIT_RESULT, SPARK_MODEL_RESIDENT_IPC_SUBMIT_RESULT_BYTES);
	if (st)
		SPARK_RETURN(st);
	if (res->header.message_id != msg_id || res->submission_id != sub_id)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (res->status > SPARK_STATUS_MAXIMUM || res->reserved0)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

SparkStatus SparkIpcInitQuery(SparkModelResidentIpcStatusRequest *req, uint64_t msg_id)
{
	if (!req || !msg_id)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(req, 0, sizeof(*req));
	smr_ipc_init_hdr(&req->header, SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REQUEST,
		SPARK_MODEL_RESIDENT_IPC_STATUS_REQUEST_BYTES, SPARK_MODEL_RESIDENT_IPC_STATUS_REQUEST_BYTES, msg_id);
	return SPARK_STATUS_OK;
}

static SparkStatus IpcInitCacheMsg(
	SparkModelResidentIpcCacheProbe *p, uint32_t kind, uint64_t id,
	const SparkModelServingCacheIdentity *cid, uint32_t cnt)
{
	if (!p || !id || !cid)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!cnt)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*p = (SparkModelResidentIpcCacheProbe){0};
	smr_ipc_init_hdr(&p->header, kind, sizeof(*p), sizeof(*p), id);
	p->identity = *cid;
	p->token_count = cnt;
	return SPARK_STATUS_OK;
}

static SparkStatus IpcCheckCacheMsg(const void *msg, uint32_t bytes, uint32_t kind)
{
	const SparkModelResidentIpcCacheProbe *p = msg;
	SparkStatus st = SparkIpcCheckHeader(p ? &p->header : 0, bytes, kind, sizeof(*p));
	if (st)
		SPARK_RETURN(st);
	if (!p->token_count || p->reserved0)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

SparkStatus SparkIpcInitProbe(
	SparkModelResidentIpcCacheProbe *p, uint64_t id,
	const SparkModelServingCacheIdentity *cid, uint32_t cnt)
{
	return IpcInitCacheMsg(p, SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE, id, cid, cnt);
}

SparkStatus SparkIpcCheckProbe(const void *msg, uint32_t bytes)
{
	return IpcCheckCacheMsg(msg, bytes, SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE);
}

SparkStatus SparkIpcReplyProbe(
	SparkModelResidentIpcCacheProbeReport *rep, const SparkModelResidentIpcCacheProbe *req,
	SparkStatus status, uint32_t rank_idx, const SparkModelServingCacheProbe *probe)
{
	if (!rep || !req || !probe)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*rep = (SparkModelResidentIpcCacheProbeReport){0};
	smr_ipc_init_hdr(&rep->header, SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE_REPORT,
		sizeof(*rep), sizeof(*rep), req->header.message_id);
	rep->identity = req->identity;
	rep->token_count = req->token_count;
	rep->status = (uint32_t)status;
	rep->rank_index = rank_idx;
	rep->probe = *probe;
	return SPARK_STATUS_OK;
}

static uint32_t IpcProbeCountsOk(const SparkModelResidentIpcCacheProbeReport *r)
{
	if (r->probe.held_token_count > r->token_count || r->probe.resident_token_count > r->token_count)
		return 0u;
	if (r->probe.saved_token_count > r->token_count || r->probe.state_token_count > r->token_count)
		return 0u;
	return r->probe.read_token_count <= r->token_count;
}

SparkStatus SparkIpcCheckProbeReply(
	const SparkModelResidentIpcCacheProbeReport *rep, uint32_t bytes, uint64_t id, uint32_t rank)
{
	SparkStatus st = SparkIpcCheckHeader(rep ? &rep->header : 0, bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE_REPORT, sizeof(*rep));
	if (st)
		SPARK_RETURN(st);
	if (rep->header.message_id != id || rep->rank_index != rank)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (!rep->token_count || rep->status > SPARK_STATUS_MAXIMUM || !IpcProbeCountsOk(rep))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

SparkStatus SparkIpcInitHint(
	SparkModelResidentIpcCacheHint *h, uint64_t id,
	const SparkModelServingCacheIdentity *cid, uint32_t cnt)
{
	return IpcInitCacheMsg((SparkModelResidentIpcCacheProbe *)h,
		SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_HINT, id, cid, cnt);
}

SparkStatus SparkIpcCheckHint(const void *msg, uint32_t bytes)
{
	return IpcCheckCacheMsg(msg, bytes, SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_HINT);
}

SparkStatus SparkIpcInitReport(const SparkIpcReportReq *r)
{
	if (!r->report || !r->request || !r->adapter_snapshot)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!r->request->header.message_id || r->status > SPARK_STATUS_MAXIMUM)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(r->report, 0, sizeof(*r->report));
	smr_ipc_init_hdr(&r->report->header, SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REPORT,
		SPARK_MODEL_RESIDENT_IPC_STATUS_REPORT_BYTES,
		SPARK_MODEL_RESIDENT_IPC_STATUS_REPORT_BYTES, r->request->header.message_id);
	r->report->client_generation = r->client_generation;
	r->report->status = (uint32_t)r->status;
	r->report->rank_index = r->rank_index;
	r->report->stage_index = r->stage_index;
	r->report->residentd_pid = r->residentd_pid;
	r->report->adapter_snapshot = *r->adapter_snapshot;
	return SPARK_STATUS_OK;
}

SparkStatus SparkIpcCheckReport(
	const SparkModelResidentIpcStatusReport *rep, uint32_t msg_bytes,
	uint64_t msg_id, uint32_t rank_idx, uint32_t stage_idx)
{
	SparkStatus st = SparkIpcCheckHeader(rep ? &rep->header : 0, msg_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REPORT, SPARK_MODEL_RESIDENT_IPC_STATUS_REPORT_BYTES);
	if (st)
		SPARK_RETURN(st);
	if (rep->header.message_id != msg_id || rep->rank_index != rank_idx)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (rep->stage_index != stage_idx || rep->status > SPARK_STATUS_MAXIMUM)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (rep->status == 0u &&
		(rep->adapter_snapshot.abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		 rep->adapter_snapshot.descriptor_bytes != SPARK_MODEL_SERVING_ADAPTER_SNAPSHOT_BYTES))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

static uint32_t IpcDecisionKindOk(uint32_t k)
{
	return k == SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT || k == SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT;
}

SparkStatus SparkIpcInitDecision(
	SparkModelResidentIpcDecision *dec, uint64_t msg_id,
	uint32_t kind, const SparkModelServingSubmission *sub)
{
	if (!dec || !sub || !msg_id)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!IpcDecisionKindOk(kind) || !sub->submission_id || !sub->control_generation)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!sub->transaction_id || !sub->dispatch_generation)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(dec, 0, sizeof(*dec));
	smr_ipc_init_hdr(&dec->header, SPARK_MODEL_RESIDENT_IPC_KIND_DECISION,
		SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES, SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES, msg_id);
	dec->decision = kind;
	dec->submission_id = sub->submission_id;
	dec->control_generation = sub->control_generation;
	dec->transaction_id = sub->transaction_id;
	dec->dispatch_generation = sub->dispatch_generation;
	return SPARK_STATUS_OK;
}

SparkStatus SparkIpcCheckDecision(const SparkModelResidentIpcDecision *dec, uint32_t msg_bytes)
{
	SparkStatus st = SparkIpcCheckHeader(dec ? &dec->header : 0, msg_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_DECISION, SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES);
	if (st)
		SPARK_RETURN(st);
	if (!IpcDecisionKindOk(dec->decision) || dec->reserved0)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (!dec->submission_id || !dec->control_generation || !dec->transaction_id || !dec->dispatch_generation)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

SparkStatus SparkIpcReplyDecision(
	SparkModelResidentIpcDecisionResult *res, const SparkModelResidentIpcDecision *dec, SparkStatus status)
{
	SparkStatus st = SparkIpcCheckDecision(dec, SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES);
	if (st)
		SPARK_RETURN(st);
	if (!res || status > SPARK_STATUS_MAXIMUM)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(res, 0, sizeof(*res));
	smr_ipc_init_hdr(&res->header, SPARK_MODEL_RESIDENT_IPC_KIND_DECISION_RESULT,
		SPARK_MODEL_RESIDENT_IPC_DECISION_RESULT_BYTES,
		SPARK_MODEL_RESIDENT_IPC_DECISION_RESULT_BYTES, dec->header.message_id);
	res->decision = dec->decision;
	res->status = (uint32_t)status;
	res->submission_id = dec->submission_id;
	res->control_generation = dec->control_generation;
	res->transaction_id = dec->transaction_id;
	res->dispatch_generation = dec->dispatch_generation;
	return SPARK_STATUS_OK;
}

SparkStatus SparkIpcCheckReply(
	const SparkModelResidentIpcDecisionResult *res, uint32_t msg_bytes,
	uint64_t msg_id, uint32_t kind, const SparkModelServingSubmission *sub)
{
	SparkStatus st = SparkIpcCheckHeader(res ? &res->header : 0, msg_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_DECISION_RESULT, SPARK_MODEL_RESIDENT_IPC_DECISION_RESULT_BYTES);
	if (st)
		SPARK_RETURN(st);
	if (!sub || res->header.message_id != msg_id)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (res->decision != kind || res->status > SPARK_STATUS_MAXIMUM)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (res->submission_id != sub->submission_id || res->control_generation != sub->control_generation)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (res->transaction_id != sub->transaction_id || res->dispatch_generation != sub->dispatch_generation)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

static uint32_t IpcSubmitCountsOk(const SparkIpcBytesReq *r)
{
	if (!r->lane_count || r->lane_count > SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT)
		return 0u;
	if (r->row_count > SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT)
		return 0u;
	if (r->cache_block_identity_count > r->row_count ||
		r->cache_block_identity_count > SPARK_MODEL_SERVING_ADAPTER_MAX_CACHE_BLOCK_IDENTITY_COUNT)
		return 0u;
	if (r->model_extension_bytes > SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES)
		return 0u;
	return r->tree_row_count <= r->row_count &&
		r->tree_row_count <= SPARK_MODEL_SERVING_ADAPTER_MAX_TREE_ROW_COUNT;
}

SparkStatus SparkIpcSubmitBytes(const SparkIpcBytesReq *r)
{
	uint32_t total = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	SparkStatus st;
	if (!r->message_bytes_out || !IpcSubmitCountsOk(r))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	st = smr_ipc_add_bytes(&total, r->lane_count, SPARK_MODEL_SERVING_LANE_BYTES);
	if (!st) st = smr_ipc_add_bytes(&total, r->row_count, 8u);
	if (!st) st = smr_ipc_add_bytes(&total, r->row_count, 16u);
	if (!st) st = smr_ipc_add_bytes(&total, r->tree_row_count, 8u);
	if (!st)
		st = smr_ipc_add_bytes(&total, r->cache_block_identity_count, sizeof(SparkModelServingCacheIdentity));
	if (!st) st = smr_ipc_add_bytes(&total, r->model_extension_bytes, 1u);
	if (!st) *r->message_bytes_out = total;
	SPARK_RETURN(st);
}

SparkStatus SparkIpcSubmitCap(const SparkModelServingRuntimeLimits *lim, uint32_t *out)
{
	if (!lim || !out)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	uint32_t rows = lim->max_input_row_count;
	uint32_t ccap = rows < SPARK_MODEL_SERVING_ADAPTER_MAX_CACHE_BLOCK_IDENTITY_COUNT
		? rows : SPARK_MODEL_SERVING_ADAPTER_MAX_CACHE_BLOCK_IDENTITY_COUNT;
	uint32_t tcap = rows < SPARK_MODEL_SERVING_ADAPTER_MAX_TREE_ROW_COUNT
		? rows : SPARK_MODEL_SERVING_ADAPTER_MAX_TREE_ROW_COUNT;
	return SparkModelResidentIpcCalculateSubmitBytes(
		lim->max_active_sequence_count, rows, ccap,
		SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES, tcap, out);
}

uint32_t SparkIpcIsPrepare(uint32_t kind)
{
	return kind == SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE ||
		kind == SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE_SPANS;
}

uint32_t SparkIpcIsSubmit(uint32_t kind)
{
	if (SparkIpcIsPrepare(kind) || kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE)
		return 1u;
	return kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_TOKENS ||
		kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS;
}

SparkStatus SparkIpcStampSubmit(void *buf, uint32_t msg_bytes, uint64_t msg_id, uint64_t gen)
{
	SparkModelResidentIpcSubmit *w = buf;
	uint32_t has_gen = !!gen;
	if (!buf || msg_bytes < SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES || !msg_id)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (w->header.message_bytes != msg_bytes || !SparkIpcIsSubmit(w->header.kind) ||
		SparkIpcIsPrepare(w->header.kind) == has_gen)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	w->header.message_id = msg_id;
	w->client_generation = gen;
	return SPARK_STATUS_OK;
}

void SparkIpcTokenOf(const SparkModelServingLane *lane, SparkModelResidentIpcContinueToken *tok)
{
	*tok = (SparkModelResidentIpcContinueToken){
		lane->request_id, lane->request_generation, lane->sequence_id,
		lane->sequence_position, lane->resident_sequence_slot, lane->input_token_id
	};
}

void SparkIpcContinueLane(
	const SparkModelServingLane *prev, const SparkModelResidentIpcContinueToken *tok,
	uint64_t step_gen, SparkModelServingLane *lane)
{
	*lane = *prev;
	lane->request_id = tok->request_id;
	lane->request_generation = tok->request_generation;
	lane->sequence_id = tok->sequence_id;
	lane->sequence_position = tok->sequence_position;
	lane->resident_sequence_slot = tok->resident_sequence_slot;
	lane->input_token_id = tok->input_token_id;
	lane->step_generation = step_gen;
	lane->context_token_count = tok->sequence_position < UINT32_MAX
		? (uint32_t)(tok->sequence_position + 1u) : UINT32_MAX;
	lane->state_target_token_count = lane->context_token_count;
	lane->cache_block_identity_first = 0u;
	lane->cache_block_identity_count = 0u;
}

SparkStatus SparkIpcTokenBytes(uint32_t lane_count, uint32_t *out)
{
	uint32_t total = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	if (!out || !lane_count || lane_count > SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = smr_ipc_add_bytes(&total, lane_count, sizeof(SparkModelResidentIpcContinueToken));
	if (!st)
		*out = total;
	SPARK_RETURN(st);
}

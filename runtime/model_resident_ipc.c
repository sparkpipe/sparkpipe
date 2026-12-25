#include "model_resident_ipc_helpers.h"

_Static_assert(
	sizeof(SparkModelDriverKvStoreCounters) == 336u,
	"SparkModelDriverKvStoreCounters ABI layout");
_Static_assert(
	sizeof(SparkModelResidentIpcStatusReport) ==
		56u + sizeof(SparkModelServingAdapterSnapshot),
	"status report wire layout");
_Static_assert(
	sizeof(SparkModelResidentIpcCacheProbe) == 72u &&
		sizeof(SparkModelResidentIpcCacheProbeReport) == 96u,
	"cache probe wire layout");

static SparkStatus ipc_copy_desc_ids(
	char *aid, uint32_t aid_sz,
	char *mid, uint32_t mid_sz,
	const SparkModelServingAdapterDescriptor *d)
{
	SparkStatus st = smr_ipc_copy_text(aid, aid_sz, d->adapter_id);
	if (st == SPARK_STATUS_OK) {
		st = smr_ipc_copy_text(mid, mid_sz, d->model_id);
	}
	return st;
}

static SparkStatus ipc_copy_desc_rev(
	char *rev, uint32_t rev_sz,
	char *sha, uint32_t sha_sz,
	const SparkModelServingAdapterDescriptor *d)
{
	SparkStatus st = smr_ipc_copy_text(rev, rev_sz, d->model_revision);
	if (st == SPARK_STATUS_OK) {
		st = smr_ipc_copy_text(sha, sha_sz, d->artifact_sha256);
	}
	return st;
}

typedef struct IpcIdentView {
	const char *adapter_id;
	size_t adapter_cap;
	const char *model_id;
	size_t model_cap;
	const char *revision;
	size_t revision_cap;
	const char *sha256;
	size_t sha_cap;
} IpcIdentView;

static uint32_t ipc_ident_eq(
	const IpcIdentView *v,
	const SparkModelServingAdapterDescriptor *d)
{
	if (smr_ipc_text_eq(v->adapter_id, v->adapter_cap, d->adapter_id) == 0u) return 0u;
	if (smr_ipc_text_eq(v->model_id, v->model_cap, d->model_id) == 0u) return 0u;
	if (smr_ipc_text_eq(v->revision, v->revision_cap, d->model_revision) == 0u) return 0u;
	return smr_ipc_text_eq(v->sha256, v->sha_cap, d->artifact_sha256);
}

static uint32_t ipc_hello_texts_eq(
	const SparkModelResidentIpcHello *h,
	const SparkModelServingAdapterDescriptor *d)
{
	const IpcIdentView v = {
		h->adapter_id, sizeof(h->adapter_id), h->model_id, sizeof(h->model_id),
		h->model_revision, sizeof(h->model_revision), h->artifact_sha256, sizeof(h->artifact_sha256)
	};
	return ipc_ident_eq(&v, d);
}

static uint32_t ipc_ack_texts_eq(
	const SparkModelResidentIpcHelloAck *a,
	const SparkModelServingAdapterDescriptor *d)
{
	const IpcIdentView v = {
		a->adapter_id, sizeof(a->adapter_id), a->model_id, sizeof(a->model_id),
		a->model_revision, sizeof(a->model_revision), a->artifact_sha256, sizeof(a->artifact_sha256)
	};
	return ipc_ident_eq(&v, d);
}

SparkStatus SparkModelResidentIpcValidateHeader(
	const SparkModelResidentIpcHeader *hdr,
	uint32_t msg_bytes,
	uint32_t expected_kind,
	uint32_t expected_desc_bytes)
{
	if (hdr == 0 || msg_bytes < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES ||
		msg_bytes > SPARK_MODEL_RESIDENT_IPC_MAX_MESSAGE_BYTES) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (hdr->magic != SPARK_MODEL_RESIDENT_IPC_MAGIC ||
		hdr->abi_version != SPARK_MODEL_RESIDENT_IPC_ABI_VERSION ||
		hdr->descriptor_bytes != expected_desc_bytes) {
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	}
	if (hdr->kind != expected_kind || hdr->message_bytes != msg_bytes ||
		hdr->reserved0 != 0u || hdr->message_id == 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentIpcInitializeHello(
	SparkModelResidentIpcHello *hello,
	uint64_t message_id,
	uint32_t rank_index,
	uint32_t stage_index,
	uint64_t session_epoch,
	const SparkModelServingAdapterDescriptor *descriptor)
{
	SparkStatus st = SparkModelServingAdapterValidateDescriptor(descriptor);
	if (hello == 0 || message_id == 0u || session_epoch == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	memset(hello, 0, sizeof(*hello));
	smr_ipc_init_hdr(&hello->header, SPARK_MODEL_RESIDENT_IPC_KIND_HELLO,
		SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES, SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES, message_id);
	hello->rank_index = rank_index;
	hello->stage_index = stage_index;
	hello->session_epoch = session_epoch;
	st = ipc_copy_desc_ids(hello->adapter_id, sizeof(hello->adapter_id),
		hello->model_id, sizeof(hello->model_id), descriptor);
	if (st == SPARK_STATUS_OK) {
		st = ipc_copy_desc_rev(hello->model_revision, sizeof(hello->model_revision),
			hello->artifact_sha256, sizeof(hello->artifact_sha256), descriptor);
	}
	SPARK_RETURN(st);
}

SparkStatus SparkModelResidentIpcValidateHello(
	const SparkModelResidentIpcHello *hello,
	uint32_t message_bytes,
	uint32_t rank_index,
	uint32_t stage_index,
	const SparkModelServingAdapterDescriptor *descriptor)
{
	SparkStatus st = SparkModelResidentIpcValidateHeader(
		hello != 0 ? &hello->header : 0, message_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_HELLO, SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	st = SparkModelServingAdapterValidateDescriptor(descriptor);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (hello->rank_index != rank_index || hello->stage_index != stage_index ||
		hello->session_epoch == 0u || ipc_hello_texts_eq(hello, descriptor) == 0u) {
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static void ipc_fill_ack_limits(
	SparkModelResidentIpcHelloAck *ack,
	const SparkModelServingAdapterDescriptor *d,
	const SparkModelServingRuntimeLimits *lim,
	uint32_t stage_idx)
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
	if (stage_idx != 0u) {
		ack->input_sideband_kind = d->boundary_sideband_kinds[stage_idx - 1u];
		ack->input_sideband_bytes_per_sequence =
			d->boundary_sideband_bytes_per_sequence[stage_idx - 1u];
	}
	if (stage_idx + 1u < d->stage_count) {
		ack->output_sideband_kind = d->boundary_sideband_kinds[stage_idx];
		ack->output_sideband_bytes_per_sequence =
			d->boundary_sideband_bytes_per_sequence[stage_idx];
	}
}

SparkStatus SparkModelResidentIpcInitializeHelloAck(
	SparkModelResidentIpcHelloAck *ack,
	uint64_t message_id,
	SparkStatus status,
	uint32_t rank_index,
	uint32_t stage_index,
	uint64_t client_generation,
	uint64_t session_epoch,
	const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingRuntimeLimits *runtime_limits,
	uint32_t max_sequence_positions)
{
	SparkStatus st = SparkModelServingAdapterValidateRuntimeLimits(descriptor, runtime_limits);
	if (ack == 0 || message_id == 0u || client_generation == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (rank_index >= descriptor->stage_count || stage_index >= descriptor->stage_count) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(ack, 0, sizeof(*ack));
	smr_ipc_init_hdr(&ack->header, SPARK_MODEL_RESIDENT_IPC_KIND_HELLO_ACK,
		SPARK_MODEL_RESIDENT_IPC_HELLO_ACK_BYTES,
		SPARK_MODEL_RESIDENT_IPC_HELLO_ACK_BYTES, message_id);
	ack->status = (uint32_t)status;
	ack->client_generation = client_generation;
	ack->session_epoch = session_epoch;
	ack->rank_index = rank_index;
	ack->stage_index = stage_index;
	ack->max_sequence_positions = max_sequence_positions;
	ipc_fill_ack_limits(ack, descriptor, runtime_limits, stage_index);
	st = ipc_copy_desc_ids(ack->adapter_id, sizeof(ack->adapter_id),
		ack->model_id, sizeof(ack->model_id), descriptor);
	if (st == SPARK_STATUS_OK) {
		st = ipc_copy_desc_rev(ack->model_revision, sizeof(ack->model_revision),
			ack->artifact_sha256, sizeof(ack->artifact_sha256), descriptor);
	}
	SPARK_RETURN(st);
}

static uint32_t ipc_ack_limits_eq(
	const SparkModelResidentIpcHelloAck *a,
	const SparkModelServingRuntimeLimits *lim)
{
	if (a->max_inflight_submission_count != lim->max_inflight_submission_count) return 0u;
	if (a->max_active_sequence_count != lim->max_active_sequence_count) return 0u;
	if (a->max_input_row_count != lim->max_input_row_count) return 0u;
	if (a->resident_sequence_capacity != lim->resident_sequence_capacity) return 0u;
	if (a->kv_logical_page_capacity != lim->kv_logical_page_capacity) return 0u;
	if (a->kv_physical_page_capacity != lim->kv_physical_page_capacity) return 0u;
	return a->output_vocabulary == lim->output_vocabulary ? 1u : 0u;
}

static uint32_t ipc_ack_desc_eq(
	const SparkModelResidentIpcHelloAck *a,
	const SparkModelServingAdapterDescriptor *d,
	uint32_t stage_idx)
{
	uint32_t in_kind = stage_idx != 0u ? d->boundary_sideband_kinds[stage_idx - 1u] : 0u;
	uint32_t in_sz = stage_idx != 0u ?
		d->boundary_sideband_bytes_per_sequence[stage_idx - 1u] : 0u;
	uint32_t out_kind = stage_idx + 1u < d->stage_count ?
		d->boundary_sideband_kinds[stage_idx] : 0u;
	uint32_t out_sz = stage_idx + 1u < d->stage_count ?
		d->boundary_sideband_bytes_per_sequence[stage_idx] : 0u;
	if (a->adapter_capability_flags != d->capability_flags) return 0u;
	if (a->boundary_format != d->boundary_format) return 0u;
	if (a->boundary_element_count != d->boundary_element_count) return 0u;
	if (a->boundary_element_bytes != d->boundary_element_bytes) return 0u;
	if (a->linear_weight_codec != d->linear_weight_codec) return 0u;
	if (a->expert_weight_codec != d->expert_weight_codec) return 0u;
	if (a->kv_cache_codec != d->kv_cache_codec) return 0u;
	if (a->input_sideband_kind != in_kind || a->input_sideband_bytes_per_sequence != in_sz) {
		return 0u;
	}
	return (a->output_sideband_kind == out_kind &&
		a->output_sideband_bytes_per_sequence == out_sz) ? 1u : 0u;
}

SparkStatus SparkModelResidentIpcValidateHelloAck(
	const SparkModelResidentIpcHelloAck *ack,
	uint32_t message_bytes,
	uint64_t message_id,
	uint32_t rank_index,
	uint32_t stage_index,
	uint64_t session_epoch,
	const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingRuntimeLimits *runtime_limits)
{
	SparkStatus st = SparkModelResidentIpcValidateHeader(
		ack != 0 ? &ack->header : 0, message_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_HELLO_ACK, SPARK_MODEL_RESIDENT_IPC_HELLO_ACK_BYTES);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	st = SparkModelServingAdapterValidateRuntimeLimits(descriptor, runtime_limits);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (rank_index >= descriptor->stage_count || stage_index >= descriptor->stage_count) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (ack->status > SPARK_STATUS_MAXIMUM || ack->client_generation == 0u) {
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	if (ack->session_epoch != session_epoch || ack->header.message_id != message_id) {
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	if (ack->rank_index != rank_index || ack->stage_index != stage_index ||
		(ack->status == SPARK_STATUS_OK && ack->max_sequence_positions == 0u)) {
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	if (ipc_ack_limits_eq(ack, runtime_limits) == 0u ||
		ipc_ack_desc_eq(ack, descriptor, stage_index) == 0u ||
		ipc_ack_texts_eq(ack, descriptor) == 0u) {
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentIpcInitializeSubmitResult(
	SparkModelResidentIpcSubmitResult *result,
	uint64_t message_id,
	uint64_t submission_id,
	SparkStatus status)
{
	if (result == 0 || message_id == 0u || submission_id == 0u || status > SPARK_STATUS_MAXIMUM) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(result, 0, sizeof(*result));
	smr_ipc_init_hdr(&result->header, SPARK_MODEL_RESIDENT_IPC_KIND_SUBMIT_RESULT,
		SPARK_MODEL_RESIDENT_IPC_SUBMIT_RESULT_BYTES,
		SPARK_MODEL_RESIDENT_IPC_SUBMIT_RESULT_BYTES, message_id);
	result->submission_id = submission_id;
	result->status = (uint32_t)status;
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentIpcValidateSubmitResult(
	const SparkModelResidentIpcSubmitResult *result,
	uint32_t message_bytes,
	uint64_t message_id,
	uint64_t submission_id)
{
	SparkStatus st = SparkModelResidentIpcValidateHeader(
		result != 0 ? &result->header : 0, message_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_SUBMIT_RESULT,
		SPARK_MODEL_RESIDENT_IPC_SUBMIT_RESULT_BYTES);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (result->header.message_id != message_id || result->submission_id != submission_id) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (result->status > SPARK_STATUS_MAXIMUM || result->reserved0 != 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentIpcInitializeStatusRequest(
	SparkModelResidentIpcStatusRequest *request, uint64_t message_id)
{
	if (request == 0 || message_id == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(request, 0, sizeof(*request));
	smr_ipc_init_hdr(&request->header, SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REQUEST,
		SPARK_MODEL_RESIDENT_IPC_STATUS_REQUEST_BYTES,
		SPARK_MODEL_RESIDENT_IPC_STATUS_REQUEST_BYTES, message_id);
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentIpcInitializeCacheProbe(
	SparkModelResidentIpcCacheProbe *probe,
	uint64_t message_id,
	const SparkModelServingCacheIdentity *identity,
	uint32_t token_count)
{
	if (probe == 0 || message_id == 0u || identity == 0 || token_count == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(probe, 0, sizeof(*probe));
	smr_ipc_init_hdr(&probe->header, SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE,
		SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_BYTES,
		SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_BYTES, message_id);
	probe->identity = *identity;
	probe->token_count = token_count;
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentIpcValidateCacheProbe(const void *message, uint32_t message_bytes)
{
	const SparkModelResidentIpcCacheProbe *probe =
		(const SparkModelResidentIpcCacheProbe *)message;
	SparkStatus st = SparkModelResidentIpcValidateHeader(
		probe != 0 ? &probe->header : 0, message_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE, SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_BYTES);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (probe->token_count == 0u || probe->reserved0 != 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentIpcInitializeCacheProbeReport(
	SparkModelResidentIpcCacheProbeReport *report,
	const SparkModelResidentIpcCacheProbe *request,
	SparkStatus status,
	uint32_t rank_index,
	const SparkModelServingCacheProbe *probe)
{
	if (report == 0 || request == 0 || probe == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(report, 0, sizeof(*report));
	smr_ipc_init_hdr(&report->header, SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE_REPORT,
		SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_REPORT_BYTES,
		SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_REPORT_BYTES, request->header.message_id);
	report->identity = request->identity;
	report->token_count = request->token_count;
	report->status = (uint32_t)status;
	report->rank_index = rank_index;
	report->probe = *probe;
	return SPARK_STATUS_OK;
}

static uint32_t ipc_probe_counts_ok(const SparkModelResidentIpcCacheProbeReport *r)
{
	if (r->probe.held_token_count > r->token_count) return 0u;
	if (r->probe.resident_token_count > r->token_count) return 0u;
	if (r->probe.saved_token_count > r->token_count) return 0u;
	if (r->probe.state_token_count > r->token_count) return 0u;
	return r->probe.read_token_count <= r->token_count ? 1u : 0u;
}

SparkStatus SparkModelResidentIpcValidateCacheProbeReport(
	const SparkModelResidentIpcCacheProbeReport *report,
	uint32_t message_bytes,
	uint64_t message_id,
	uint32_t rank_index)
{
	SparkStatus st = SparkModelResidentIpcValidateHeader(
		report != 0 ? &report->header : 0, message_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE_REPORT,
		SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_REPORT_BYTES);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (report->header.message_id != message_id || report->rank_index != rank_index) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (report->token_count == 0u || report->status > (uint32_t)SPARK_STATUS_MAXIMUM) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (ipc_probe_counts_ok(report) == 0u) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentIpcInitializeCacheHint(
	SparkModelResidentIpcCacheHint *hint,
	uint64_t message_id,
	const SparkModelServingCacheIdentity *identity,
	uint32_t token_count)
{
	if (hint == 0 || message_id == 0u || identity == 0 || token_count == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(hint, 0, sizeof(*hint));
	smr_ipc_init_hdr(&hint->header, SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_HINT,
		SPARK_MODEL_RESIDENT_IPC_CACHE_HINT_BYTES,
		SPARK_MODEL_RESIDENT_IPC_CACHE_HINT_BYTES, message_id);
	hint->identity = *identity;
	hint->token_count = token_count;
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentIpcValidateCacheHint(const void *message, uint32_t message_bytes)
{
	const SparkModelResidentIpcCacheHint *hint = (const SparkModelResidentIpcCacheHint *)message;
	SparkStatus st = SparkModelResidentIpcValidateHeader(
		hint != 0 ? &hint->header : 0, message_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_HINT, SPARK_MODEL_RESIDENT_IPC_CACHE_HINT_BYTES);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (hint->token_count == 0u || hint->reserved0 != 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentIpcInitializeStatusReport(
	SparkModelResidentIpcStatusReport *report,
	const SparkModelResidentIpcStatusRequest *request,
	SparkStatus status,
	uint64_t client_generation,
	uint32_t rank_index,
	uint32_t stage_index,
	uint32_t residentd_pid,
	const SparkModelServingAdapterSnapshot *adapter_snapshot)
{
	if (report == 0 || request == 0 || request->header.message_id == 0u ||
		adapter_snapshot == 0 || status > SPARK_STATUS_MAXIMUM) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(report, 0, sizeof(*report));
	smr_ipc_init_hdr(&report->header, SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REPORT,
		SPARK_MODEL_RESIDENT_IPC_STATUS_REPORT_BYTES,
		SPARK_MODEL_RESIDENT_IPC_STATUS_REPORT_BYTES, request->header.message_id);
	report->client_generation = client_generation;
	report->status = (uint32_t)status;
	report->rank_index = rank_index;
	report->stage_index = stage_index;
	report->residentd_pid = residentd_pid;
	report->adapter_snapshot = *adapter_snapshot;
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentIpcValidateStatusReport(
	const SparkModelResidentIpcStatusReport *report,
	uint32_t message_bytes,
	uint64_t message_id,
	uint32_t rank_index,
	uint32_t stage_index)
{
	SparkStatus st = SparkModelResidentIpcValidateHeader(
		report != 0 ? &report->header : 0, message_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REPORT,
		SPARK_MODEL_RESIDENT_IPC_STATUS_REPORT_BYTES);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (report->header.message_id != message_id || report->rank_index != rank_index) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (report->stage_index != stage_index || report->status > SPARK_STATUS_MAXIMUM) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (report->status == (uint32_t)SPARK_STATUS_OK &&
		(report->adapter_snapshot.abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		 report->adapter_snapshot.descriptor_bytes !=
			 SPARK_MODEL_SERVING_ADAPTER_SNAPSHOT_BYTES)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static uint32_t ipc_decision_kind_ok(uint32_t k)
{
	return (k == SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT ||
		k == SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT) ? 1u : 0u;
}

SparkStatus SparkModelResidentIpcInitializeDecision(
	SparkModelResidentIpcDecision *decision,
	uint64_t message_id,
	uint32_t decision_kind,
	const SparkModelServingSubmission *submission)
{
	if (decision == 0 || submission == 0 || message_id == 0u ||
		ipc_decision_kind_ok(decision_kind) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (submission->submission_id == 0u || submission->control_generation == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (submission->transaction_id == 0u || submission->dispatch_generation == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(decision, 0, sizeof(*decision));
	smr_ipc_init_hdr(&decision->header, SPARK_MODEL_RESIDENT_IPC_KIND_DECISION,
		SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES,
		SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES, message_id);
	decision->decision = decision_kind;
	decision->submission_id = submission->submission_id;
	decision->control_generation = submission->control_generation;
	decision->transaction_id = submission->transaction_id;
	decision->dispatch_generation = submission->dispatch_generation;
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentIpcValidateDecision(
	const SparkModelResidentIpcDecision *decision, uint32_t message_bytes)
{
	SparkStatus st = SparkModelResidentIpcValidateHeader(
		decision != 0 ? &decision->header : 0, message_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_DECISION, SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (ipc_decision_kind_ok(decision->decision) == 0u || decision->reserved0 != 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (decision->submission_id == 0u || decision->control_generation == 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (decision->transaction_id == 0u || decision->dispatch_generation == 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentIpcInitializeDecisionResult(
	SparkModelResidentIpcDecisionResult *result,
	const SparkModelResidentIpcDecision *decision,
	SparkStatus status)
{
	SparkStatus st = SparkModelResidentIpcValidateDecision(
		decision, SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (result == 0 || status > SPARK_STATUS_MAXIMUM) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(result, 0, sizeof(*result));
	smr_ipc_init_hdr(&result->header, SPARK_MODEL_RESIDENT_IPC_KIND_DECISION_RESULT,
		SPARK_MODEL_RESIDENT_IPC_DECISION_RESULT_BYTES,
		SPARK_MODEL_RESIDENT_IPC_DECISION_RESULT_BYTES, decision->header.message_id);
	result->decision = decision->decision;
	result->status = (uint32_t)status;
	result->submission_id = decision->submission_id;
	result->control_generation = decision->control_generation;
	result->transaction_id = decision->transaction_id;
	result->dispatch_generation = decision->dispatch_generation;
	return SPARK_STATUS_OK;
}

SparkStatus SparkModelResidentIpcValidateDecisionResult(
	const SparkModelResidentIpcDecisionResult *result,
	uint32_t message_bytes,
	uint64_t message_id,
	uint32_t decision_kind,
	const SparkModelServingSubmission *submission)
{
	SparkStatus st = SparkModelResidentIpcValidateHeader(
		result != 0 ? &result->header : 0, message_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_DECISION_RESULT,
		SPARK_MODEL_RESIDENT_IPC_DECISION_RESULT_BYTES);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (submission == 0 || result->header.message_id != message_id ||
		result->decision != decision_kind || result->status > SPARK_STATUS_MAXIMUM) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (result->submission_id != submission->submission_id ||
		result->control_generation != submission->control_generation) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (result->transaction_id != submission->transaction_id ||
		result->dispatch_generation != submission->dispatch_generation) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static uint32_t ipc_submit_counts_ok(
	uint32_t lanes, uint32_t rows, uint32_t cache_cnt, uint32_t ext_sz, uint32_t tree_rows)
{
	if (lanes == 0u || lanes > SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT) return 0u;
	if (rows > SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT) return 0u;
	if (cache_cnt > rows ||
		cache_cnt > SPARK_MODEL_SERVING_ADAPTER_MAX_CACHE_BLOCK_IDENTITY_COUNT) {
		return 0u;
	}
	if (ext_sz > SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES) return 0u;
	return (tree_rows <= rows &&
		tree_rows <= SPARK_MODEL_SERVING_ADAPTER_MAX_TREE_ROW_COUNT) ? 1u : 0u;
}

SparkStatus SparkModelResidentIpcCalculateSubmitBytes(
	uint32_t lane_count,
	uint32_t row_count,
	uint32_t cache_block_identity_count,
	uint32_t model_extension_bytes,
	uint32_t tree_row_count,
	uint32_t *message_bytes_out)
{
	uint32_t total = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	SparkStatus st;
	if (message_bytes_out == 0 ||
		ipc_submit_counts_ok(lane_count, row_count, cache_block_identity_count,
			model_extension_bytes, tree_row_count) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	st = smr_ipc_add_bytes(&total, lane_count, SPARK_MODEL_SERVING_LANE_BYTES);
	if (st == SPARK_STATUS_OK) st = smr_ipc_add_bytes(&total, row_count, 8u);
	if (st == SPARK_STATUS_OK) st = smr_ipc_add_bytes(&total, row_count, 16u);
	if (st == SPARK_STATUS_OK) st = smr_ipc_add_bytes(&total, tree_row_count, 8u);
	if (st == SPARK_STATUS_OK) {
		st = smr_ipc_add_bytes(
			&total, cache_block_identity_count, sizeof(SparkModelServingCacheIdentity));
	}
	if (st == SPARK_STATUS_OK) st = smr_ipc_add_bytes(&total, model_extension_bytes, 1u);
	if (st == SPARK_STATUS_OK) *message_bytes_out = total;
	SPARK_RETURN(st);
}

SparkStatus SparkModelResidentIpcCalculateSubmitCapacity(
	const SparkModelServingRuntimeLimits *runtime_limits,
	uint32_t *message_bytes_out)
{
	uint32_t max_rows, cache_cap, tree_cap;
	if (runtime_limits == 0 || message_bytes_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	max_rows = runtime_limits->max_input_row_count;
	cache_cap = max_rows < SPARK_MODEL_SERVING_ADAPTER_MAX_CACHE_BLOCK_IDENTITY_COUNT ?
		max_rows : SPARK_MODEL_SERVING_ADAPTER_MAX_CACHE_BLOCK_IDENTITY_COUNT;
	tree_cap = max_rows < SPARK_MODEL_SERVING_ADAPTER_MAX_TREE_ROW_COUNT ?
		max_rows : SPARK_MODEL_SERVING_ADAPTER_MAX_TREE_ROW_COUNT;
	return SparkModelResidentIpcCalculateSubmitBytes(
		runtime_limits->max_active_sequence_count, max_rows, cache_cap,
		SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES, tree_cap, message_bytes_out);
}

uint32_t SparkModelResidentIpcIsPreparationKind(uint32_t kind)
{
	return (kind == SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE ||
		kind == SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE_SPANS) ? 1u : 0u;
}

uint32_t SparkModelResidentIpcIsSubmissionKind(uint32_t kind)
{
	if (SparkModelResidentIpcIsPreparationKind(kind) != 0u) return 1u;
	if (kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE) return 1u;
	return (kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_TOKENS ||
		kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS) ? 1u : 0u;
}

SparkStatus SparkModelResidentIpcStampSubmission(
	void *message_buffer,
	uint32_t message_bytes,
	uint64_t message_id,
	uint64_t client_generation)
{
	SparkModelResidentIpcSubmit *wire;
	uint32_t has_gen;
	if (message_buffer == 0 || message_bytes < SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES ||
		message_id == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	wire = (SparkModelResidentIpcSubmit *)message_buffer;
	has_gen = client_generation != 0u ? 1u : 0u;
	if (wire->header.message_bytes != message_bytes ||
		SparkModelResidentIpcIsSubmissionKind(wire->header.kind) == 0u ||
		SparkModelResidentIpcIsPreparationKind(wire->header.kind) == has_gen) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	wire->header.message_id = message_id;
	wire->client_generation = client_generation;
	return SPARK_STATUS_OK;
}

void SparkModelResidentIpcContinueTokenOf(
	const SparkModelServingLane *lane, SparkModelResidentIpcContinueToken *token)
{
	memset(token, 0, sizeof(*token));
	token->request_id = lane->request_id;
	token->request_generation = lane->request_generation;
	token->sequence_id = lane->sequence_id;
	token->sequence_position = lane->sequence_position;
	token->resident_sequence_slot = lane->resident_sequence_slot;
	token->input_token_id = lane->input_token_id;
}

void SparkModelResidentIpcContinuedLane(
	const SparkModelServingLane *previous,
	const SparkModelResidentIpcContinueToken *token,
	uint64_t step_generation,
	SparkModelServingLane *lane)
{
	*lane = *previous;
	lane->request_id = token->request_id;
	lane->request_generation = token->request_generation;
	lane->sequence_id = token->sequence_id;
	lane->sequence_position = token->sequence_position;
	lane->resident_sequence_slot = token->resident_sequence_slot;
	lane->input_token_id = token->input_token_id;
	lane->step_generation = step_generation;
	lane->context_token_count = (uint32_t)(token->sequence_position + 1u);
	lane->state_target_token_count = lane->context_token_count;
	lane->cache_block_identity_first = 0u;
	lane->cache_block_identity_count = 0u;
}

SparkStatus SparkModelResidentIpcCalculateTokenContinuationBytes(
	uint32_t lane_count, uint32_t *message_bytes_out)
{
	uint32_t total = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	SparkStatus st;
	if (message_bytes_out == 0 || lane_count == 0u ||
		lane_count > SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	st = smr_ipc_add_bytes(&total, lane_count, sizeof(SparkModelResidentIpcContinueToken));
	if (st == SPARK_STATUS_OK) *message_bytes_out = total;
	SPARK_RETURN(st);
}

SparkStatus SparkModelResidentIpcEncodeTokenContinuation(
	const SparkModelServingSubmission *submission,
	uint64_t message_id,
	uint64_t client_generation,
	void *message_buffer,
	uint32_t message_capacity,
	uint32_t *message_bytes_out)
{
	SmrIpcOutBuf dst = { message_buffer, message_capacity, message_bytes_out };
	return smr_ipc_encode_tok_cont(submission, message_id, client_generation, &dst);
}

SparkStatus SparkModelResidentIpcTokenContinuationTokens(
	const void *message_buffer,
	uint32_t message_bytes,
	const SparkModelResidentIpcContinueToken **tokens_out,
	uint32_t *token_count_out)
{
	SmrIpcMsgView msg = { message_buffer, message_bytes };
	return smr_ipc_get_cont_toks(&msg, tokens_out, token_count_out);
}

SparkStatus SparkModelResidentIpcExpandTokenContinuation(
	const void *message_buffer,
	uint32_t message_bytes,
	const SparkModelServingLane *previous_lanes,
	void *expanded_buffer,
	uint32_t expanded_capacity,
	uint32_t *expanded_bytes_out)
{
	SmrIpcMsgView msg = { message_buffer, message_bytes };
	SmrIpcOutBuf dst = { expanded_buffer, expanded_capacity, expanded_bytes_out };
	return smr_ipc_expand_tok_cont(&msg, previous_lanes, &dst);
}

SparkStatus SparkModelResidentIpcEncodePreparation(
	const SparkModelServingSubmission *submission,
	uint64_t message_id,
	void *message_buffer,
	uint32_t message_capacity,
	uint32_t *message_bytes_out)
{
	SmrIpcOutBuf dst = { message_buffer, message_capacity, message_bytes_out };
	return smr_ipc_encode_sub(
		submission, message_id, SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE, 0u, &dst);
}

SparkStatus SparkModelResidentIpcEncodeContinuation(
	const SparkModelServingSubmission *submission,
	uint64_t message_id,
	uint64_t client_generation,
	void *message_buffer,
	uint32_t message_capacity,
	uint32_t *message_bytes_out)
{
	SmrIpcOutBuf dst = { message_buffer, message_capacity, message_bytes_out };
	return smr_ipc_encode_sub(
		submission, message_id, SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE,
		client_generation, &dst);
}

uint32_t SparkModelResidentIpcRowsAreLaneSpans(const SparkModelServingSubmission *submission)
{
	return smr_ipc_rows_are_spans(submission);
}

SparkStatus SparkModelResidentIpcCalculateSpanBytes(
	uint32_t lane_count,
	uint32_t row_count,
	uint32_t cache_block_identity_count,
	uint32_t model_extension_bytes,
	uint32_t *message_bytes_out)
{
	return smr_ipc_calc_span_sz(
		lane_count, row_count, cache_block_identity_count,
		model_extension_bytes, message_bytes_out);
}

SparkStatus SparkModelResidentIpcEncodeSpanPreparation(
	const SparkModelServingSubmission *submission,
	uint64_t message_id,
	void *message_buffer,
	uint32_t message_capacity,
	uint32_t *message_bytes_out)
{
	SmrIpcOutBuf dst = { message_buffer, message_capacity, message_bytes_out };
	return smr_ipc_encode_span(
		submission, message_id, SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE_SPANS, 0u, &dst);
}

SparkStatus SparkModelResidentIpcEncodeSpanContinuation(
	const SparkModelServingSubmission *submission,
	uint64_t message_id,
	uint64_t client_generation,
	void *message_buffer,
	uint32_t message_capacity,
	uint32_t *message_bytes_out)
{
	SmrIpcOutBuf dst = { message_buffer, message_capacity, message_bytes_out };
	return smr_ipc_encode_span(
		submission, message_id, SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS,
		client_generation, &dst);
}

SparkStatus SparkModelResidentIpcExpandSpans(
	const void *message_buffer,
	uint32_t message_bytes,
	void *expanded_buffer,
	uint32_t expanded_capacity,
	uint32_t *expanded_bytes_out)
{
	SmrIpcMsgView msg = { message_buffer, message_bytes };
	SmrIpcOutBuf dst = { expanded_buffer, expanded_capacity, expanded_bytes_out };
	return smr_ipc_expand_spans(&msg, &dst);
}

SparkStatus SparkModelResidentIpcDecodeSubmission(
	const void *message_buffer,
	uint32_t message_bytes,
	SparkModelServingSubmission *submission_out)
{
	SmrIpcMsgView msg = { message_buffer, message_bytes };
	return smr_ipc_decode_sub(&msg, submission_out);
}

SparkStatus SparkModelResidentIpcCalculateCompletionBytes(
	uint32_t token_count,
	uint32_t model_extension_bytes,
	uint32_t logprob_entry_count,
	uint32_t *message_bytes_out)
{
	return smr_ipc_calc_comp_sz(
		token_count, model_extension_bytes, logprob_entry_count, message_bytes_out);
}

SparkStatus SparkModelResidentIpcEncodeCompletion(
	const SparkModelServingCompletion *completion,
	uint64_t message_id,
	void *message_buffer,
	uint32_t message_capacity,
	uint32_t *message_bytes_out)
{
	SmrIpcOutBuf dst = { message_buffer, message_capacity, message_bytes_out };
	return smr_ipc_encode_comp(completion, message_id, &dst);
}

SparkStatus SparkModelResidentIpcDecodeCompletion(
	const void *message_buffer,
	uint32_t message_bytes,
	SparkModelServingCompletion *completion_out)
{
	SmrIpcMsgView msg = { message_buffer, message_bytes };
	return smr_ipc_decode_comp(&msg, completion_out, 0u);
}

SparkStatus SparkModelResidentIpcDecodeCompletionReplacing(
	const void *message_buffer,
	uint32_t message_bytes,
	SparkModelServingCompletion *completion)
{
	SmrIpcMsgView msg = { message_buffer, message_bytes };
	return smr_ipc_decode_comp(&msg, completion, 1u);
}

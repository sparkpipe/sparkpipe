#include "sparkpipe/spark_model_resident_ipc.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include <string.h>
#include <time.h>
static uint64_t resident_ipc_deadline_remaining(uint64_t deadline_time_ns) {
	uint64_t now;
	if ( !deadline_time_ns ) return 0u;
	now = SparkMonotonicNs();
	return deadline_time_ns > now ? deadline_time_ns - now : 1u;
}
static SparkStatus resident_ipc_add_bytes(uint32_t *total, uint32_t count, uint32_t element_bytes) {
	uint64_t next;
	next = (uint64_t)*total + ((uint64_t)count * element_bytes);
	if ( next > SPARK_MODEL_RESIDENT_IPC_MAX_MESSAGE_BYTES ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	*total = (uint32_t)next;
	return SPARK_STATUS_OK;
}
static SparkStatus resident_ipc_copy_text(char *destination, uint32_t destination_bytes, const char *source) {
	uint32_t source_bytes;
	if ( !destination || !destination_bytes || !source ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	source_bytes = (uint32_t)strlen(source);
	if ( source_bytes + 1u > destination_bytes ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memcpy(destination,source,source_bytes + 1u);
	return SPARK_STATUS_OK;
}
static uint32_t resident_ipc_text_matches(const char *wire_text, uint32_t wire_bytes, const char *expected) {
	const void *terminator;
	if ( !wire_text || !expected ) return 0u;
	terminator = memchr(wire_text,'\0',wire_bytes);
	return terminator && strcmp(wire_text,expected) == 0 ;
}
_Static_assert(sizeof(SparkModelDriverKvStoreCounters) == 336u,
	"SparkModelDriverKvStoreCounters is embedded in the driver, adapter and resident IPC ABIs");
_Static_assert(sizeof(SparkModelResidentIpcStatusReport) == 56u + sizeof(SparkModelServingAdapterSnapshot),
	"status report wire layout");
_Static_assert(sizeof(SparkModelResidentIpcCacheProbe) == 72u &&
	sizeof(SparkModelResidentIpcCacheProbeReport) == 96u,"cache probe wire layout");
static void resident_ipc_initialize_header(SparkModelResidentIpcHeader *header,
	uint32_t kind, uint32_t descriptor_bytes, uint32_t message_bytes, uint64_t message_id) {
	memset(header,0,sizeof(*header));
	header->magic = SPARK_MODEL_RESIDENT_IPC_MAGIC;
	header->abi_version = SPARK_MODEL_RESIDENT_IPC_ABI_VERSION;
	header->kind = kind;
	header->descriptor_bytes = descriptor_bytes;
	header->message_bytes = message_bytes;
	header->message_id = message_id;
}
static uint32_t ipc_min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }
static SparkStatus ipc_copy_desc_texts(
	char *aid, char *mid, char *rev, char *sha, const SparkModelServingAdapterDescriptor *d) {
	SparkStatus st = resident_ipc_copy_text(aid, sizeof(((SparkModelResidentIpcHello *)0)->adapter_id), d->adapter_id);
	if (!st) st = resident_ipc_copy_text(mid, sizeof(((SparkModelResidentIpcHello *)0)->model_id), d->model_id);
	if (!st) st = resident_ipc_copy_text(rev, sizeof(((SparkModelResidentIpcHello *)0)->model_revision),
		d->model_revision);
	if (!st) st = resident_ipc_copy_text(sha, sizeof(((SparkModelResidentIpcHello *)0)->artifact_sha256),
		d->artifact_sha256);
	SPARK_RETURN(st);
}
static uint32_t ipc_match_desc_texts(const char *aid, const char *mid, const char *rev,
	const char *sha, const SparkModelServingAdapterDescriptor *d) {
	if (!resident_ipc_text_matches(aid, sizeof(((SparkModelResidentIpcHello *)0)->adapter_id), d->adapter_id)) return 0u;
	if (!resident_ipc_text_matches(mid, sizeof(((SparkModelResidentIpcHello *)0)->model_id), d->model_id)) return 0u;
	if (!resident_ipc_text_matches(rev, sizeof(((SparkModelResidentIpcHello *)0)->model_revision),
		d->model_revision)) return 0u;
	return resident_ipc_text_matches(sha, sizeof(((SparkModelResidentIpcHello *)0)->artifact_sha256), d->artifact_sha256);
}
#include "model_resident_ipc_helpers.h"
SparkStatus IpcIpcValidateHeader(const SparkModelResidentIpcHeader *header,
	uint32_t message_bytes, uint32_t expected_kind, uint32_t expected_descriptor_bytes) {
	if ( !header || message_bytes < SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES ||
		message_bytes > SPARK_MODEL_RESIDENT_IPC_MAX_MESSAGE_BYTES )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( header->magic != SPARK_MODEL_RESIDENT_IPC_MAGIC || header->abi_version != SPARK_MODEL_RESIDENT_IPC_ABI_VERSION ||
		header->descriptor_bytes != expected_descriptor_bytes )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	if ( header->kind != expected_kind || header->message_bytes != message_bytes || header->reserved0 ||
		!header->message_id )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}
SparkStatus IpcIpcInitializeHello(SparkModelResidentIpcHello *hello,
	uint64_t message_id, uint32_t rank_index, uint32_t stage_index, uint64_t session_epoch,
	const SparkModelServingAdapterDescriptor *descriptor) {
	SparkStatus status;
	status = SparkServingAdapterValidateDescriptor(descriptor);
	if ( !hello || !message_id || !session_epoch ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( status ) SPARK_RETURN(status);
	memset(hello,0,sizeof(*hello));
	resident_ipc_initialize_header(&hello->header,SPARK_MODEL_RESIDENT_IPC_KIND_HELLO,SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES,
		SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES,message_id);
	hello->rank_index = rank_index;
	hello->stage_index = stage_index;
	hello->session_epoch = session_epoch;
	return ipc_copy_desc_texts(hello->adapter_id, hello->model_id, hello->model_revision, hello->artifact_sha256,
		descriptor);
}
SparkStatus IpcIpcValidateHello(const SparkModelResidentIpcHello *hello,
	uint32_t message_bytes, uint32_t rank_index, uint32_t stage_index,
		const SparkModelServingAdapterDescriptor *descriptor)
{
	SparkStatus status;
	status = IpcIpcValidateHeader(hello ? &hello->header : 0,message_bytes,SPARK_MODEL_RESIDENT_IPC_KIND_HELLO,
		SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES);
	if ( status ) SPARK_RETURN(status);
	status = SparkServingAdapterValidateDescriptor(descriptor);
	if ( status ) SPARK_RETURN(status);
	if ( hello->rank_index != rank_index || hello->stage_index != stage_index || !hello->session_epoch ||
		resident_ipc_text_matches(hello->adapter_id,sizeof(hello->adapter_id),descriptor->adapter_id) == 0u ||
		resident_ipc_text_matches(hello->model_id,sizeof(hello->model_id),descriptor->model_id) == 0u ||
		resident_ipc_text_matches(hello->model_revision,sizeof(hello->model_revision),descriptor->model_revision) == 0u ||
		resident_ipc_text_matches(hello->artifact_sha256,sizeof(hello->artifact_sha256),descriptor->artifact_sha256) == 0u )
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}
SparkStatus IpcInitializeHelloAck(SparkModelResidentIpcHelloAck *ack,
	uint64_t message_id, SparkStatus status, uint32_t rank_index, uint32_t stage_index,
	uint64_t client_generation, uint64_t session_epoch,
	const SparkModelServingAdapterDescriptor *descriptor, const SparkModelServingRuntimeLimits *runtime_limits,
	uint32_t max_sequence_positions) {
	SparkStatus copy_status;
	copy_status = SparkModelServingAdapterValidateRuntimeLimits(descriptor,runtime_limits);
	if ( !ack || !message_id || !client_generation ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( copy_status ) SPARK_RETURN(copy_status);
	if ( rank_index >= descriptor->stage_count || stage_index >= descriptor->stage_count )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(ack,0,sizeof(*ack));
	resident_ipc_initialize_header(&ack->header,SPARK_MODEL_RESIDENT_IPC_KIND_HELLO_ACK,
		SPARK_MODEL_RESIDENT_IPC_HELLO_ACK_BYTES,SPARK_MODEL_RESIDENT_IPC_HELLO_ACK_BYTES,message_id);
	ack->status = (uint32_t)status;
	ack->client_generation = client_generation;
	ack->session_epoch = session_epoch;
	ack->rank_index = rank_index;
	ack->stage_index = stage_index;
	ack->adapter_capability_flags = descriptor->capability_flags;
	ack->max_inflight_submission_count = runtime_limits->max_inflight_submission_count;
	ack->max_active_sequence_count = runtime_limits->max_active_sequence_count;
	ack->max_input_row_count = runtime_limits->max_input_row_count;
	ack->resident_sequence_capacity = runtime_limits->resident_sequence_capacity;
	ack->kv_logical_page_capacity = runtime_limits->kv_logical_page_capacity;
	ack->kv_physical_page_capacity = runtime_limits->kv_physical_page_capacity;
	ack->output_vocabulary = runtime_limits->output_vocabulary;
	ack->boundary_format = descriptor->boundary_format;
	ack->boundary_element_count = descriptor->boundary_element_count;
	ack->boundary_element_bytes = descriptor->boundary_element_bytes;
	ack->linear_weight_codec = descriptor->linear_weight_codec;
	ack->expert_weight_codec = descriptor->expert_weight_codec;
	ack->kv_cache_codec = descriptor->kv_cache_codec;
	ack->max_sequence_positions = max_sequence_positions;
	if ( stage_index ) {
		ack->input_sideband_kind = descriptor->boundary_sideband_kinds[stage_index - 1u];
		ack->input_sideband_bytes_per_sequence = descriptor->boundary_sideband_bytes_per_sequence[stage_index - 1u];
	}
	if ( stage_index + 1u < descriptor->stage_count ) {
		ack->output_sideband_kind = descriptor->boundary_sideband_kinds[stage_index];
		ack->output_sideband_bytes_per_sequence = descriptor->boundary_sideband_bytes_per_sequence[stage_index];
	}
	return ipc_copy_desc_texts(ack->adapter_id, ack->model_id, ack->model_revision, ack->artifact_sha256, descriptor);
}
SparkStatus IpcValidateHelloAck(const SparkModelResidentIpcHelloAck *ack,
	uint32_t message_bytes, uint64_t message_id, uint32_t rank_index, uint32_t stage_index,
	uint64_t session_epoch, const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingRuntimeLimits *runtime_limits) {
	SparkStatus status = IpcIpcValidateHeader(ack ? &ack->header : 0, message_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_HELLO_ACK, SPARK_MODEL_RESIDENT_IPC_HELLO_ACK_BYTES);
	if (status) SPARK_RETURN(status);
	status = SparkModelServingAdapterValidateRuntimeLimits(descriptor, runtime_limits);
	if (status) SPARK_RETURN(status);
	if (rank_index >= descriptor->stage_count || stage_index >= descriptor->stage_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (ack->status > SPARK_STATUS_MAXIMUM || !ack->client_generation || ack->session_epoch != session_epoch)
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	if (ack->header.message_id != message_id || ack->rank_index != rank_index || ack->stage_index != stage_index)
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	if (!ack->status && !ack->max_sequence_positions) SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	if (!ipc_ack_matches_limits(ack, runtime_limits) || !ipc_ack_matches_desc(ack, descriptor, stage_index))
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}
SparkStatus IpcInitializeSubmitResult(SparkModelResidentIpcSubmitResult *result,
	uint64_t message_id, uint64_t submission_id, SparkStatus status) {
	if ( !result || !message_id || !submission_id || status > SPARK_STATUS_MAXIMUM )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(result,0,sizeof(*result));
	resident_ipc_initialize_header(&result->header,SPARK_MODEL_RESIDENT_IPC_KIND_SUBMIT_RESULT,
		SPARK_MODEL_RESIDENT_IPC_SUBMIT_RESULT_BYTES,SPARK_MODEL_RESIDENT_IPC_SUBMIT_RESULT_BYTES,message_id);
	result->submission_id = submission_id;
	result->status = (uint32_t)status;
	return SPARK_STATUS_OK;
}
SparkStatus IpcValidateSubmitResult(const SparkModelResidentIpcSubmitResult *result,
	uint32_t message_bytes, uint64_t message_id, uint64_t submission_id) {
	SparkStatus status;
	status = IpcIpcValidateHeader(result ? &result->header : 0,message_bytes,SPARK_MODEL_RESIDENT_IPC_KIND_SUBMIT_RESULT,
		SPARK_MODEL_RESIDENT_IPC_SUBMIT_RESULT_BYTES);
	if ( status ) SPARK_RETURN(status);
	if ( result->header.message_id != message_id || result->submission_id != submission_id ||
		result->status > SPARK_STATUS_MAXIMUM || result->reserved0 )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}
SparkStatus IpcInitializeStatusRequest(SparkModelResidentIpcStatusRequest *request, uint64_t message_id) {
	if ( !request || !message_id ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(request,0,sizeof(*request));
	resident_ipc_initialize_header(&request->header,SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REQUEST,
		SPARK_MODEL_RESIDENT_IPC_STATUS_REQUEST_BYTES,SPARK_MODEL_RESIDENT_IPC_STATUS_REQUEST_BYTES,message_id);
	return SPARK_STATUS_OK;
}
SparkStatus IpcInitializeCacheProbe(SparkModelResidentIpcCacheProbe *probe,
	uint64_t message_id, const SparkModelServingCacheIdentity *identity, uint32_t token_count) {
	if ( !probe || !message_id || !identity || !token_count ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(probe,0,sizeof(*probe));
	resident_ipc_initialize_header(&probe->header,SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE,
		SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_BYTES,SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_BYTES,message_id);
	probe->identity = *identity;
	probe->token_count = token_count;
	return SPARK_STATUS_OK;
}
SparkStatus IpcValidateCacheProbe(const void *message, uint32_t message_bytes) {
	const SparkModelResidentIpcCacheProbe *probe = (const SparkModelResidentIpcCacheProbe *)message;
	SparkStatus status;
	status = IpcIpcValidateHeader(probe ? &probe->header : 0,message_bytes,SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE,
		SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_BYTES);
	if ( status ) SPARK_RETURN(status);
	if ( !probe->token_count || probe->reserved0 ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}
SparkStatus IpcCacheProbeReport(SparkModelResidentIpcCacheProbeReport *report,
	const SparkModelResidentIpcCacheProbe *request, SparkStatus status,
	uint32_t rank_index, const SparkModelServingCacheProbe *probe) {
	if ( !report || !request || !probe ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(report,0,sizeof(*report));
	resident_ipc_initialize_header(&report->header,SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE_REPORT,
		SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_REPORT_BYTES,SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_REPORT_BYTES,
		request->header.message_id);
	report->identity = request->identity;
	report->token_count = request->token_count;
	report->status = (uint32_t)status;
	report->rank_index = rank_index;
	report->probe = *probe;
	return SPARK_STATUS_OK;
}
SparkStatus IpcValidateProbeReport(const SparkModelResidentIpcCacheProbeReport *report,
	uint32_t message_bytes, uint64_t message_id, uint32_t rank_index) {
	SparkStatus status;
	status = IpcIpcValidateHeader(report ? &report->header : 0,message_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE_REPORT,SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_REPORT_BYTES);
	if ( status ) SPARK_RETURN(status);
	if ( report->header.message_id != message_id || report->rank_index != rank_index || !report->token_count ||
		report->status > (uint32_t)SPARK_STATUS_MAXIMUM || report->probe.held_token_count > report->token_count ||
		report->probe.resident_token_count > report->token_count || report->probe.saved_token_count > report->token_count ||
		report->probe.state_token_count > report->token_count || report->probe.read_token_count > report->token_count )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}
SparkStatus IpcInitializeCacheHint(SparkModelResidentIpcCacheHint *hint,
	uint64_t message_id, const SparkModelServingCacheIdentity *identity, uint32_t token_count) {
	if ( !hint || !message_id || !identity || !token_count ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(hint,0,sizeof(*hint));
	resident_ipc_initialize_header(&hint->header,SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_HINT,
		SPARK_MODEL_RESIDENT_IPC_CACHE_HINT_BYTES,SPARK_MODEL_RESIDENT_IPC_CACHE_HINT_BYTES,message_id);
	hint->identity = *identity;
	hint->token_count = token_count;
	return SPARK_STATUS_OK;
}
SparkStatus IpcValidateCacheHint(const void *message, uint32_t message_bytes) {
	const SparkModelResidentIpcCacheHint *hint = (const SparkModelResidentIpcCacheHint *)message;
	SparkStatus status;
	status = IpcIpcValidateHeader(hint ? &hint->header : 0,message_bytes,SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_HINT,
		SPARK_MODEL_RESIDENT_IPC_CACHE_HINT_BYTES);
	if ( status ) SPARK_RETURN(status);
	if ( !hint->token_count || hint->reserved0 ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}
SparkStatus IpcInitializeStatusReport(SparkModelResidentIpcStatusReport *report,
	const SparkModelResidentIpcStatusRequest *request, SparkStatus status, uint64_t client_generation, uint32_t rank_index,
	uint32_t stage_index, uint32_t residentd_pid, const SparkModelServingAdapterSnapshot *adapter_snapshot) {
	if ( !report || !request || !request->header.message_id || !adapter_snapshot || status > SPARK_STATUS_MAXIMUM )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(report,0,sizeof(*report));
	resident_ipc_initialize_header(&report->header,SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REPORT,
		SPARK_MODEL_RESIDENT_IPC_STATUS_REPORT_BYTES,SPARK_MODEL_RESIDENT_IPC_STATUS_REPORT_BYTES,request->header.message_id);
	report->client_generation = client_generation;
	report->status = (uint32_t)status;
	report->rank_index = rank_index;
	report->stage_index = stage_index;
	report->residentd_pid = residentd_pid;
	report->adapter_snapshot = *adapter_snapshot;
	return SPARK_STATUS_OK;
}
SparkStatus IpcValidateStatusReport(const SparkModelResidentIpcStatusReport *report,
	uint32_t message_bytes, uint64_t message_id, uint32_t rank_index, uint32_t stage_index) {
	SparkStatus status;
	status = IpcIpcValidateHeader(report ? &report->header : 0,message_bytes,SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REPORT,
		SPARK_MODEL_RESIDENT_IPC_STATUS_REPORT_BYTES);
	if ( status ) SPARK_RETURN(status);
	if ( report->header.message_id != message_id || report->rank_index != rank_index ||
		report->stage_index != stage_index || report->status > SPARK_STATUS_MAXIMUM )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( report->status == (uint32_t)SPARK_STATUS_OK &&
		(report->adapter_snapshot.abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		report->adapter_snapshot.descriptor_bytes != SPARK_MODEL_SERVING_ADAPTER_SNAPSHOT_BYTES) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}
SparkStatus IpcIpcInitializeDecision(SparkModelResidentIpcDecision *decision,
	uint64_t message_id, uint32_t decision_kind, const SparkModelServingSubmission *submission) {
	if ( !decision || !submission || !message_id ||
		(decision_kind != SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT &&
		decision_kind != SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT) || !submission->submission_id ||
		!submission->control_generation || !submission->transaction_id || !submission->dispatch_generation )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(decision,0,sizeof(*decision));
	resident_ipc_initialize_header(&decision->header,SPARK_MODEL_RESIDENT_IPC_KIND_DECISION,
		SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES,SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES,message_id);
	decision->decision = decision_kind;
	decision->submission_id = submission->submission_id;
	decision->control_generation = submission->control_generation;
	decision->transaction_id = submission->transaction_id;
	decision->dispatch_generation = submission->dispatch_generation;
	return SPARK_STATUS_OK;
}
SparkStatus IpcIpcValidateDecision(const SparkModelResidentIpcDecision *decision, uint32_t message_bytes) {
	SparkStatus status;
	status = IpcIpcValidateHeader(decision ? &decision->header : 0,message_bytes,SPARK_MODEL_RESIDENT_IPC_KIND_DECISION,
		SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES);
	if ( status ) SPARK_RETURN(status);
	if ( (decision->decision != SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT &&
		decision->decision != SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT) || decision->reserved0 || !decision->submission_id ||
		!decision->control_generation || !decision->transaction_id || !decision->dispatch_generation )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}
SparkStatus SparkModelResidentIpcInitializeDecisionResult(SparkModelResidentIpcDecisionResult *result,
	const SparkModelResidentIpcDecision *decision, SparkStatus status) {
	SparkStatus validation_status;
	validation_status = IpcIpcValidateDecision(decision,SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES);
	if ( validation_status ) SPARK_RETURN(validation_status);
	if ( !result || status > SPARK_STATUS_MAXIMUM ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(result,0,sizeof(*result));
	resident_ipc_initialize_header(&result->header,SPARK_MODEL_RESIDENT_IPC_KIND_DECISION_RESULT,
		SPARK_MODEL_RESIDENT_IPC_DECISION_RESULT_BYTES,SPARK_MODEL_RESIDENT_IPC_DECISION_RESULT_BYTES,
		decision->header.message_id);
	result->decision = decision->decision;
	result->status = (uint32_t)status;
	result->submission_id = decision->submission_id;
	result->control_generation = decision->control_generation;
	result->transaction_id = decision->transaction_id;
	result->dispatch_generation = decision->dispatch_generation;
	return SPARK_STATUS_OK;
}
SparkStatus IpcValidateDecisionResult(const SparkModelResidentIpcDecisionResult *result,
	uint32_t message_bytes, uint64_t message_id, uint32_t decision_kind, const SparkModelServingSubmission *submission) {
	SparkStatus status;
	status = IpcIpcValidateHeader(result ? &result->header : 0,message_bytes,SPARK_MODEL_RESIDENT_IPC_KIND_DECISION_RESULT,
		SPARK_MODEL_RESIDENT_IPC_DECISION_RESULT_BYTES);
	if ( status ) SPARK_RETURN(status);
	if ( !submission || result->header.message_id != message_id || result->decision != decision_kind ||
		result->status > SPARK_STATUS_MAXIMUM || result->submission_id != submission->submission_id ||
		result->control_generation != submission->control_generation ||
		result->transaction_id != submission->transaction_id ||
		result->dispatch_generation != submission->dispatch_generation )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}
SparkStatus IpcIpcSubmitBytes(uint32_t lane_count, uint32_t row_count,
	uint32_t cache_block_identity_count, uint32_t model_extension_bytes, uint32_t tree_row_count,
	uint32_t *message_bytes_out) {
	uint32_t total = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	SparkStatus st;
	if (!message_bytes_out || !lane_count || lane_count > SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT ||
		row_count > SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (cache_block_identity_count > row_count ||
		cache_block_identity_count > SPARK_MODEL_SERVING_ADAPTER_MAX_CACHE_BLOCK_IDENTITY_COUNT ||
		model_extension_bytes > SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (tree_row_count > row_count || tree_row_count > SPARK_MODEL_SERVING_ADAPTER_MAX_TREE_ROW_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	st = resident_ipc_add_bytes(&total, lane_count, SPARK_MODEL_SERVING_LANE_BYTES);
	if (!st) st = resident_ipc_add_bytes(&total, row_count, 24u);
	if (!st) st = resident_ipc_add_bytes(&total, tree_row_count, 8u);
	if (!st) st = resident_ipc_add_bytes(&total, cache_block_identity_count, sizeof(SparkModelServingCacheIdentity));
	if (!st) st = resident_ipc_add_bytes(&total, model_extension_bytes, 1u);
	if (!st) *message_bytes_out = total;
	SPARK_RETURN(st);
}
SparkStatus IpcIpcSubmitCapacity(const SparkModelServingRuntimeLimits *rl, uint32_t *message_bytes_out) {
	uint32_t rows;
	if (!rl || !message_bytes_out) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	rows = rl->max_input_row_count;
	return IpcIpcSubmitBytes(rl->max_active_sequence_count, rows,
		ipc_min_u32(rows, SPARK_MODEL_SERVING_ADAPTER_MAX_CACHE_BLOCK_IDENTITY_COUNT),
		SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES,
		ipc_min_u32(rows, SPARK_MODEL_SERVING_ADAPTER_MAX_TREE_ROW_COUNT), message_bytes_out);
}
uint32_t IpcIsPreparationKind(uint32_t kind) {
	return kind == SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE || kind == SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE_SPANS ;
}
uint32_t IpcIsSubmissionKind(uint32_t kind) {
	return IpcIsPreparationKind(kind) || kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE ||
		kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_TOKENS ||
			kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS ;
}
SparkStatus IpcIpcStampSubmission(void *message_buffer, uint32_t message_bytes, uint64_t message_id,
	uint64_t client_generation) {
	SparkModelResidentIpcSubmit *wire;
	if ( !message_buffer || message_bytes < SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES || !message_id )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	wire = (SparkModelResidentIpcSubmit *)message_buffer;
	if ( wire->header.message_bytes != message_bytes || !IpcIsSubmissionKind(wire->header.kind) ||
		IpcIsPreparationKind(wire->header.kind) == (client_generation ) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	wire->header.message_id = message_id;
	wire->client_generation = client_generation;
	return SPARK_STATUS_OK;
}
static void ipc_copy_submission_scalars(SparkModelResidentIpcSubmit *wire,
	const SparkModelServingSubmission *submission) {
	wire->work_kind = submission->work_kind;
	wire->flags = submission->flags;
	wire->submission_id = submission->submission_id;
	wire->request_id = submission->request_id;
	wire->sequence_id = submission->sequence_id;
	wire->sequence_position = submission->sequence_position;
	wire->deadline_remaining_ns = resident_ipc_deadline_remaining(submission->deadline_time_ns);
	wire->control_generation = submission->control_generation;
	wire->transaction_id = submission->transaction_id;
	wire->dispatch_generation = submission->dispatch_generation;
	wire->request_generation = submission->request_generation;
	wire->step_generation = submission->step_generation;
	wire->priority = submission->priority;
	wire->active_sequence_count = submission->active_sequence_count;
	wire->new_token_count = submission->new_token_count;
	wire->lane_count = submission->lane_count;
	wire->row_count = submission->row_count;
	wire->token_count = submission->token_count;
	wire->tokens_per_sequence = submission->tokens_per_sequence;
	wire->model_extension_kind = submission->model_extension_kind;
	wire->model_extension_bytes = submission->model_extension_bytes;
	wire->cache_block_identity_count = submission->cache_block_identity_count;
	wire->residency = submission->residency;
	wire->tree_row_count = (submission->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) ? submission->row_count : 0u;
}
static uint32_t resident_ipc_prepare_submit(SparkModelResidentIpcSubmit *wire,
	const SparkModelServingSubmission *submission, uint32_t message_kind, uint32_t message_bytes, uint64_t message_id,
	uint64_t client_generation) {
	uint8_t *bytes = (uint8_t *)wire;
	uint32_t offset = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	memset(wire, 0, SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	resident_ipc_initialize_header(&wire->header, message_kind, SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES, message_bytes,
		message_id);
	ipc_copy_submission_scalars(wire, submission);
	wire->client_generation = client_generation;
	wire->lanes_offset = offset;
	memcpy(bytes + offset, submission->lanes, submission->lane_count * SPARK_MODEL_SERVING_LANE_BYTES);
	return offset + submission->lane_count * SPARK_MODEL_SERVING_LANE_BYTES;
}
static SparkStatus ipc_encode_submission_kind(const SparkModelServingSubmission *submission,
	uint64_t message_id, uint32_t message_kind, uint64_t client_generation, void *message_buffer,
	uint32_t message_capacity, uint32_t *message_bytes_out) {
	SparkModelResidentIpcSubmit *wire;
	uint32_t msg_bytes, off, tree_rows;
	SparkStatus st;
	if (!message_buffer || !message_bytes_out ||
		!smr_ipc_valid_sub(submission, message_id, message_kind, client_generation)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	tree_rows = (submission->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u ? submission->row_count : 0u;
	st = IpcIpcSubmitBytes(submission->lane_count, submission->row_count,
		submission->cache_block_identity_count, submission->model_extension_bytes, tree_rows, &msg_bytes);
	if (st) SPARK_RETURN(st);
	if (message_capacity < msg_bytes) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	wire = (SparkModelResidentIpcSubmit *)message_buffer;
	off = resident_ipc_prepare_submit(
		wire, submission, message_kind, msg_bytes, message_id, client_generation);
	smr_ipc_write_payload(wire, submission, (uint8_t *)message_buffer, off);
	*message_bytes_out = msg_bytes;
	return SPARK_STATUS_OK;
}
void IpcIpcContinueToken(const SparkModelServingLane *lane, SparkModelResidentIpcContinueToken *token) {
	memset(token,0,sizeof(*token));
	token->request_id = lane->request_id;
	token->request_generation = lane->request_generation;
	token->sequence_id = lane->sequence_id;
	token->sequence_position = lane->sequence_position;
	token->resident_sequence_slot = lane->resident_sequence_slot;
	token->input_token_id = lane->input_token_id;
}
void IpcIpcContinuedLane(const SparkModelServingLane *previous,
	const SparkModelResidentIpcContinueToken *token, uint64_t step_generation, SparkModelServingLane *lane) {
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
SparkStatus IpcTokenContinuationBytes(uint32_t lane_count, uint32_t *message_bytes_out) {
	uint32_t total = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	SparkStatus status;
	if ( !message_bytes_out || !lane_count || lane_count > SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = resident_ipc_add_bytes(&total,lane_count,sizeof(SparkModelResidentIpcContinueToken));
	if ( !status ) *message_bytes_out = total;
	SPARK_RETURN(status);
}
SparkStatus IpcEncodeTokenContinuation(const SparkModelServingSubmission *submission,
	uint64_t message_id, uint64_t client_generation, void *message_buffer, uint32_t message_capacity,
	uint32_t *message_bytes_out) {
	SparkModelResidentIpcSubmit *wire;
	SparkModelResidentIpcContinueToken *tokens;
	uint32_t lane,message_bytes,end;
	SparkStatus status;
	if (!submission || !message_id || !client_generation || !message_buffer) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!message_bytes_out || !submission->lanes || submission->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE ||
		submission->flags) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (submission->lane_count != submission->active_sequence_count || submission->row_count != submission->lane_count ||
		submission->token_count != submission->row_count || submission->new_token_count != submission->row_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (submission->cache_block_identity_count || submission->model_extension_bytes ||
		submission->model_extension_kind || !smr_ipc_no_dev(submission))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = IpcTokenContinuationBytes(submission->lane_count,&message_bytes);
	if ( status ) SPARK_RETURN(status);
	if ( message_capacity < message_bytes ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(message_buffer,0,SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	wire = (SparkModelResidentIpcSubmit *)message_buffer;
	resident_ipc_initialize_header(&wire->header,SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_TOKENS,
		SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES,message_bytes,message_id);
	ipc_copy_submission_scalars(wire,submission);
	wire->client_generation = client_generation;
	end = message_bytes;
	wire->lanes_offset = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	wire->token_ids_offset = end;
	wire->row_lane_indices_offset = end;
	wire->row_positions_offset = end;
	wire->row_sequence_ids_offset = end;
	wire->row_parent_rows_offset = end;
	wire->row_slots_offset = end;
	wire->cache_block_identities_offset = end;
	wire->model_extension_offset = end;
	tokens = (SparkModelResidentIpcContinueToken *)((uint8_t *)message_buffer + SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	for (lane=0u; lane<submission->lane_count; lane++)
		IpcIpcContinueToken(&submission->lanes[lane],&tokens[lane]);
	*message_bytes_out = message_bytes;
	return SPARK_STATUS_OK;
}
SparkStatus IpcTokenContinuationTokens(const void *message_buffer,
	uint32_t message_bytes, const SparkModelResidentIpcContinueToken **tokens_out, uint32_t *token_count_out) {
	const SparkModelResidentIpcSubmit *wire;
	uint32_t expected;
	SparkStatus status;
	if ( !message_buffer || !tokens_out || !token_count_out || message_bytes < SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	wire = (const SparkModelResidentIpcSubmit *)message_buffer;
	status = IpcIpcValidateHeader(&wire->header,message_bytes,SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_TOKENS,
		SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	if ( !status ) status = IpcTokenContinuationBytes(wire->lane_count,&expected);
	if ( status ) SPARK_RETURN(status);
	if (expected != message_bytes || wire->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE ||
		wire->flags || !wire->client_generation) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (wire->active_sequence_count != wire->lane_count || wire->row_count != wire->lane_count ||
		wire->token_count != wire->row_count || wire->new_token_count != wire->row_count)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (wire->cache_block_identity_count || wire->model_extension_bytes || wire->model_extension_kind ||
		wire->tree_row_count || wire->reserved) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (wire->lanes_offset != SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES || wire->token_ids_offset != message_bytes ||
		wire->row_lane_indices_offset != message_bytes || wire->row_positions_offset != message_bytes)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (wire->row_sequence_ids_offset != message_bytes || wire->row_parent_rows_offset != message_bytes ||
		wire->row_slots_offset != message_bytes || wire->cache_block_identities_offset != message_bytes ||
		wire->model_extension_offset != message_bytes) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	*tokens_out = (const SparkModelResidentIpcContinueToken *)
		((const uint8_t *)message_buffer + SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	*token_count_out = wire->lane_count;
	return SPARK_STATUS_OK;
}
SparkStatus IpcExpandTokenContinuation(const void *message_buffer,
	uint32_t message_bytes, const SparkModelServingLane *previous_lanes, void *expanded_buffer, uint32_t expanded_capacity,
	uint32_t *expanded_bytes_out) {
	const SparkModelResidentIpcContinueToken *tokens;
	const SparkModelResidentIpcSubmit *wire;
	SparkModelResidentIpcSubmit *expanded;
	SparkModelServingLane *lanes;
	uint32_t lane,token_count,expanded_bytes,offset,*token_ids,*row_lanes;
	uint64_t *row_positions,*row_sequences;
	uint8_t *bytes;
	SparkStatus status;
	if ( !previous_lanes || !expanded_buffer || !expanded_bytes_out ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = IpcTokenContinuationTokens(message_buffer,message_bytes,&tokens,&token_count);
	if ( !status ) status = IpcIpcSubmitBytes(token_count,token_count,0u,0u,0u,&expanded_bytes);
	if ( status ) SPARK_RETURN(status);
	if ( expanded_capacity < expanded_bytes ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	wire = (const SparkModelResidentIpcSubmit *)message_buffer;
	bytes = (uint8_t *)expanded_buffer;
	memset(expanded_buffer,0,expanded_bytes);
	memcpy(expanded_buffer,wire,SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	expanded = (SparkModelResidentIpcSubmit *)expanded_buffer;
	expanded->header.kind = SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE;
	expanded->header.message_bytes = expanded_bytes;
	offset = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	expanded->lanes_offset = offset;
	lanes = (SparkModelServingLane *)(bytes + offset);
	offset += token_count * SPARK_MODEL_SERVING_LANE_BYTES;
	expanded->token_ids_offset = offset;
	token_ids = (uint32_t *)(bytes + offset);
	offset += token_count * 4u;
	expanded->row_lane_indices_offset = offset;
	row_lanes = (uint32_t *)(bytes + offset);
	offset += token_count * 4u;
	expanded->row_positions_offset = offset;
	row_positions = (uint64_t *)(bytes + offset);
	offset += token_count * 8u;
	expanded->row_sequence_ids_offset = offset;
	row_sequences = (uint64_t *)(bytes + offset);
	offset += token_count * 8u;
	expanded->row_parent_rows_offset = offset;
	expanded->row_slots_offset = offset;
	expanded->cache_block_identities_offset = offset;
	expanded->model_extension_offset = offset;
	for (lane=0u; lane<token_count; lane++) {
		IpcIpcContinuedLane(&previous_lanes[lane],&tokens[lane],wire->step_generation,&lanes[lane]);
		token_ids[lane] = tokens[lane].input_token_id;
		row_lanes[lane] = lane;
		row_positions[lane] = tokens[lane].sequence_position;
		row_sequences[lane] = tokens[lane].sequence_id;
	}
	*expanded_bytes_out = expanded_bytes;
	return SPARK_STATUS_OK;
}
SparkStatus SparkModelResidentIpcEncodePreparation(const SparkModelServingSubmission *submission,
	uint64_t message_id, void *message_buffer, uint32_t message_capacity, uint32_t *message_bytes_out) {
	return ipc_encode_submission_kind(submission,message_id,SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE,0u,message_buffer,
		message_capacity,message_bytes_out);
}
SparkStatus IpcIpcEncodeContinuation(const SparkModelServingSubmission *submission,
	uint64_t message_id, uint64_t client_generation, void *message_buffer, uint32_t message_capacity,
	uint32_t *message_bytes_out) {
	return ipc_encode_submission_kind(submission,message_id,
		SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE,client_generation,message_buffer, message_capacity,message_bytes_out);
}
static uint32_t resident_ipc_lane_spans(const SparkModelServingSubmission *submission, uint32_t *lane_rows) {
	const SparkModelServingLane *lane;
	uint32_t first,index,row;
	if ( !submission || !submission->lanes || (submission->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u ||
		submission->row_parent_rows || submission->row_slots ||
		(submission->row_count && (!submission->row_lane_indices || !submission->row_positions ||
			!submission->row_sequence_ids)) )
		return 0u;
	row = 0u;
	for (index=0u; index<submission->lane_count; index++) {
		lane = &submission->lanes[index];
		first = row;
		while ( row < submission->row_count && submission->row_lane_indices[row] == index ) {
			if ( submission->row_positions[row] != lane->sequence_position + (row - first) ||
				submission->row_sequence_ids[row] != lane->sequence_id )
				return 0u;
			row++;
		}
		if ( lane_rows ) lane_rows[index] = row - first;
	}
	return row == submission->row_count ;
}
uint32_t IpcAreLaneSpans(const SparkModelServingSubmission *submission) {
	return resident_ipc_lane_spans(submission,0);
}
SparkStatus IpcIpcSpanBytes(uint32_t lane_count, uint32_t row_count,
	uint32_t cache_block_identity_count, uint32_t model_extension_bytes, uint32_t *message_bytes_out) {
	uint32_t total;
	SparkStatus st;
	if (!message_bytes_out) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	st = IpcIpcSubmitBytes(lane_count, row_count, cache_block_identity_count, model_extension_bytes, 0u, &total);
	if (st) SPARK_RETURN(st);
	total = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	st = resident_ipc_add_bytes(&total, lane_count, SPARK_MODEL_SERVING_LANE_BYTES + 4u);
	if (!st) st = resident_ipc_add_bytes(&total, cache_block_identity_count, sizeof(SparkModelServingCacheIdentity));
	if (!st) st = resident_ipc_add_bytes(&total, row_count, 4u);
	if (!st) st = resident_ipc_add_bytes(&total, model_extension_bytes, 1u);
	if (!st) *message_bytes_out = total;
	SPARK_RETURN(st);
}
static SparkStatus ipc_encode_span_kind(const SparkModelServingSubmission *s, uint64_t message_id,
	uint32_t message_kind, uint64_t client_generation, void *message_buffer,
	uint32_t message_capacity, uint32_t *message_bytes_out) {
	SparkModelResidentIpcSubmit *wire = (SparkModelResidentIpcSubmit *)message_buffer;
	uint8_t *bytes = (uint8_t *)message_buffer;
	uint32_t message_bytes, off;
	SparkStatus st;
	if (!s || !message_id || !message_buffer || !message_bytes_out) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!s->lanes || !smr_ipc_no_dev(s) ||
		(message_kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS) != (client_generation != 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((s->row_count && !s->token_ids) || (s->model_extension_bytes && !s->model_extension) ||
		(!s->cache_block_identity_count) != (!s->cache_block_identities))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	st = IpcIpcSpanBytes(s->lane_count, s->row_count, s->cache_block_identity_count,
		s->model_extension_bytes, &message_bytes);
	if (st) SPARK_RETURN(st);
	if (message_capacity < message_bytes) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	off = resident_ipc_prepare_submit(wire, s, message_kind, message_bytes, message_id, client_generation);
	wire->cache_block_identities_offset = off;
	smr_ipc_copy(bytes, &off, s->cache_block_identities,
		s->cache_block_identity_count * (uint32_t)sizeof(SparkModelServingCacheIdentity));
	wire->row_lane_indices_offset = off;
	if (!resident_ipc_lane_spans(s, (uint32_t *)(bytes + off))) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	off += s->lane_count * 4u;
	wire->token_ids_offset = off;
	smr_ipc_copy(bytes, &off, s->token_ids, s->row_count * (uint32_t)sizeof(uint32_t));
	wire->row_positions_offset = off;
	wire->row_sequence_ids_offset = off;
	wire->row_parent_rows_offset = off;
	wire->row_slots_offset = off;
	wire->model_extension_offset = off;
	smr_ipc_copy(bytes, &off, s->model_extension, s->model_extension_bytes);
	*message_bytes_out = message_bytes;
	return SPARK_STATUS_OK;
}
SparkStatus IpcEncodeSpanPreparation(const SparkModelServingSubmission *submission,
	uint64_t message_id, void *message_buffer, uint32_t message_capacity, uint32_t *message_bytes_out) {
	return ipc_encode_span_kind(submission,message_id,SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE_SPANS,0u,message_buffer,
		message_capacity,message_bytes_out);
}
SparkStatus IpcEncodeSpanContinuation(const SparkModelServingSubmission *submission,
	uint64_t message_id, uint64_t client_generation, void *message_buffer, uint32_t message_capacity,
	uint32_t *message_bytes_out) {
	return ipc_encode_span_kind(submission,message_id,SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS,client_generation,
		message_buffer,message_capacity,message_bytes_out);
}
static SparkStatus ipc_validate_span_layout(const SparkModelResidentIpcSubmit *wire,
	uint32_t message_bytes, uint32_t *expanded_bytes_out) {
	const uint32_t *lane_rows;
	uint64_t rows;
	uint32_t identities_offset,lane,lane_rows_offset,span_bytes,token_ids_offset;
	SparkStatus status;
	status = IpcIpcValidateHeader(&wire->header,message_bytes,wire->header.kind,SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	if ( !status )
		status = IpcIpcSpanBytes(wire->lane_count,wire->row_count,wire->cache_block_identity_count,
			wire->model_extension_bytes,&span_bytes);
	if ( !status )
		status = IpcIpcSubmitBytes(wire->lane_count,wire->row_count,wire->cache_block_identity_count,
			wire->model_extension_bytes,0u,expanded_bytes_out);
	if ( status ) SPARK_RETURN(status);
	identities_offset = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES + wire->lane_count * SPARK_MODEL_SERVING_LANE_BYTES;
	lane_rows_offset = identities_offset +
		wire->cache_block_identity_count * (uint32_t)sizeof(SparkModelServingCacheIdentity);
	token_ids_offset = lane_rows_offset + wire->lane_count * 4u;
	if (span_bytes != message_bytes || wire->token_count != wire->row_count || wire->reserved ||
		wire->tree_row_count) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ((wire->header.kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS) != (wire->client_generation != 0u) ||
		(wire->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u ||
		wire->lanes_offset != SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (wire->cache_block_identities_offset != identities_offset ||
		wire->row_lane_indices_offset != lane_rows_offset || wire->token_ids_offset != token_ids_offset ||
		wire->model_extension_offset != token_ids_offset + wire->row_count * 4u)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (wire->row_positions_offset != message_bytes || wire->row_sequence_ids_offset != message_bytes ||
		wire->row_parent_rows_offset != message_bytes || wire->row_slots_offset != message_bytes)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	lane_rows = (const uint32_t *)((const uint8_t *)wire + lane_rows_offset);
	rows = 0u;
	for (lane=0u; lane<wire->lane_count; lane++)
		rows += lane_rows[lane];
	if ( rows != wire->row_count ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}
SparkStatus IpcIpcExpandSpans(const void *message_buffer, uint32_t message_bytes, void *expanded_buffer,
	uint32_t expanded_capacity, uint32_t *expanded_bytes_out) {
	const SparkModelResidentIpcSubmit *wire = (const SparkModelResidentIpcSubmit *)message_buffer;
	const uint8_t *source = (const uint8_t *)message_buffer;
	SparkModelResidentIpcSubmit *exp = (SparkModelResidentIpcSubmit *)expanded_buffer;
	uint8_t *bytes = (uint8_t *)expanded_buffer;
	uint32_t expanded_bytes, offset;
	SparkStatus status;
	if (!message_buffer || !expanded_buffer || !expanded_bytes_out ||
		message_bytes < SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (wire->header.kind != SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE_SPANS &&
		wire->header.kind != SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	status = ipc_validate_span_layout(wire, message_bytes, &expanded_bytes);
	if (status) SPARK_RETURN(status);
	if (expanded_capacity < expanded_bytes) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memcpy(bytes, wire, SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	exp->header.kind = wire->header.kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS
		? SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE : SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE;
	exp->header.message_bytes = expanded_bytes;
	offset = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	exp->lanes_offset = offset;
	memcpy(bytes + offset, source + wire->lanes_offset, wire->lane_count * SPARK_MODEL_SERVING_LANE_BYTES);
	offset += wire->lane_count * SPARK_MODEL_SERVING_LANE_BYTES;
	exp->token_ids_offset = offset;
	memcpy(bytes + offset, source + wire->token_ids_offset, wire->row_count * sizeof(uint32_t));
	offset += wire->row_count * 4u;
	exp->row_lane_indices_offset = offset;
	offset += wire->row_count * 4u;
	exp->row_positions_offset = offset;
	offset += wire->row_count * 8u;
	exp->row_sequence_ids_offset = offset;
	offset += wire->row_count * 8u;
	exp->row_parent_rows_offset = offset;
	exp->row_slots_offset = offset;
	exp->cache_block_identities_offset = offset;
	memcpy(bytes + offset, source + wire->cache_block_identities_offset,
		wire->cache_block_identity_count * sizeof(SparkModelServingCacheIdentity));
	offset += wire->cache_block_identity_count * (uint32_t)sizeof(SparkModelServingCacheIdentity);
	exp->model_extension_offset = offset;
	memcpy(bytes + offset, source + wire->model_extension_offset, wire->model_extension_bytes);
	ipc_fill_expanded_span_rows((const SparkModelServingLane *)(bytes + exp->lanes_offset),
		(const uint32_t *)(source + wire->row_lane_indices_offset), wire->lane_count, bytes, exp);
	*expanded_bytes_out = expanded_bytes;
	return SPARK_STATUS_OK;
}
static SparkStatus ipc_validate_submit_layout(const SparkModelResidentIpcSubmit *wire,
	uint32_t message_bytes) {
	uint32_t expected,offset;
	SparkStatus status;
	status = IpcIpcSubmitBytes(wire->lane_count,wire->row_count,wire->cache_block_identity_count,
		wire->model_extension_bytes,wire->tree_row_count,&expected);
	if ( status ) SPARK_RETURN(status);
	if ( expected != message_bytes || wire->token_count != wire->row_count ||
		((wire->header.kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE) != (wire->client_generation != 0u)) ||
		wire->reserved || (wire->tree_row_count != 0u) != ((wire->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u) ||
			(wire->tree_row_count && wire->tree_row_count != wire->row_count) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	offset = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	if ( wire->lanes_offset != offset ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	offset += wire->lane_count * SPARK_MODEL_SERVING_LANE_BYTES;
	if ( wire->token_ids_offset != offset ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	offset += wire->row_count * sizeof(uint32_t);
	if ( wire->row_lane_indices_offset != offset ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	offset += wire->row_count * sizeof(uint32_t);
	if ( wire->row_positions_offset != offset ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	offset += wire->row_count * sizeof(uint64_t);
	if ( wire->row_sequence_ids_offset != offset ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	offset += wire->row_count * sizeof(uint64_t);
	if ( wire->row_parent_rows_offset != offset ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	offset += wire->tree_row_count * sizeof(uint32_t);
	if ( wire->row_slots_offset != offset ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	offset += wire->tree_row_count * sizeof(uint32_t);
	if ( wire->cache_block_identities_offset != offset ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	offset += wire->cache_block_identity_count * sizeof(SparkModelServingCacheIdentity);
	if ( wire->model_extension_offset != offset ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}
SparkStatus SparkModelIpcDecodeSubmission(const void *message_buffer,
	uint32_t message_bytes, SparkModelServingSubmission *submission_out) {
	const SparkModelResidentIpcSubmit *wire;
	SparkStatus status;
	if (!message_buffer || !submission_out || message_bytes < SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	wire = (const SparkModelResidentIpcSubmit *)message_buffer;
	if (wire->header.kind != SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE &&
		wire->header.kind != SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	status = IpcIpcValidateHeader(&wire->header, message_bytes,
		wire->header.kind, SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	if (!status) status = ipc_validate_submit_layout(wire, message_bytes);
	if (status) SPARK_RETURN(status);
	ipc_decode_submission_fields(submission_out, wire, (const uint8_t *)message_buffer);
	return SPARK_STATUS_OK;
}
static uint32_t resident_ipc_logprobs_offset(uint32_t token_count,uint32_t model_extension_bytes) {
	uint32_t offset = SPARK_MODEL_RESIDENT_IPC_COMPLETION_BYTES + token_count * 4u + model_extension_bytes;
	return (offset + 3u) & ~3u;
}
SparkStatus IpcIpcCompletionBytes(uint32_t token_count,
	uint32_t model_extension_bytes, uint32_t logprob_entry_count, uint32_t *message_bytes_out) {
	uint32_t total;
	SparkStatus status;
	if ( !message_bytes_out || token_count > SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT ||
		model_extension_bytes > SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES ||
		logprob_entry_count > SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	total = resident_ipc_logprobs_offset(token_count,model_extension_bytes);
	status = resident_ipc_add_bytes(&total,logprob_entry_count,sizeof(SparkSamplingLogprob));
	if ( !status ) *message_bytes_out = total;
	SPARK_RETURN(status);
}
static uint32_t resident_ipc_logprobs_valid(uint32_t token_count,uint32_t stride,uint32_t entries) {
	return stride <= SPARK_SAMPLING_MAX_LOGPROBS && entries <= SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES &&
		(uint64_t)token_count * stride == entries ;
}
SparkStatus IpcIpcEncodeCompletion(const SparkModelServingCompletion *completion,
	uint64_t message_id, void *message_buffer, uint32_t message_capacity, uint32_t *message_bytes_out) {
	SparkModelResidentIpcCompletion *wire;
	uint8_t *bytes = (uint8_t *)message_buffer;
	uint32_t message_bytes, ext_end;
	SparkStatus status;
	if (!completion || !message_id || !message_buffer || !message_bytes_out) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (completion->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		completion->descriptor_bytes != SPARK_MODEL_SERVING_COMPLETION_BYTES ||
		!resident_ipc_logprobs_valid(completion->token_count, completion->logprob_stride,
			completion->logprob_entry_count))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = IpcIpcCompletionBytes(completion->token_count, completion->model_extension_bytes,
		completion->logprob_entry_count, &message_bytes);
	if (status) SPARK_RETURN(status);
	if (message_capacity < message_bytes) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(message_buffer, 0, SPARK_MODEL_RESIDENT_IPC_COMPLETION_BYTES);
	wire = (SparkModelResidentIpcCompletion *)message_buffer;
	resident_ipc_initialize_header(&wire->header, SPARK_MODEL_RESIDENT_IPC_KIND_COMPLETION,
		SPARK_MODEL_RESIDENT_IPC_COMPLETION_BYTES, message_bytes, message_id);
	ipc_fill_completion_wire(wire, completion);
	memcpy(bytes + wire->token_ids_offset, completion->token_ids, completion->token_count * sizeof(uint32_t));
	if (completion->model_extension_bytes)
		memcpy(bytes + wire->model_extension_offset, completion->model_extension, completion->model_extension_bytes);
	ext_end = wire->model_extension_offset + completion->model_extension_bytes;
	if (wire->logprobs_offset > ext_end) memset(bytes + ext_end, 0, wire->logprobs_offset - ext_end);
	if (completion->logprob_entry_count)
		memcpy(bytes + wire->logprobs_offset, completion->logprobs,
			(size_t)completion->logprob_entry_count * sizeof(SparkSamplingLogprob));
	*message_bytes_out = message_bytes;
	return SPARK_STATUS_OK;
}
static SparkStatus resident_ipc_check_completion(const void *message_buffer, uint32_t message_bytes) {
	const SparkModelResidentIpcCompletion *wire;
	uint32_t expected;
	SparkStatus status;
	if ( !message_buffer || message_bytes < SPARK_MODEL_RESIDENT_IPC_COMPLETION_BYTES )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	wire = (const SparkModelResidentIpcCompletion *)message_buffer;
	status = IpcIpcValidateHeader(&wire->header,message_bytes,SPARK_MODEL_RESIDENT_IPC_KIND_COMPLETION,
		SPARK_MODEL_RESIDENT_IPC_COMPLETION_BYTES);
	if ( status ) SPARK_RETURN(status);
	if ( !resident_ipc_logprobs_valid(wire->token_count,wire->logprob_stride,wire->logprob_entry_count) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	status = IpcIpcCompletionBytes(wire->token_count,wire->model_extension_bytes,wire->logprob_entry_count,&expected);
	if ( status ) SPARK_RETURN(status);
	if ( expected != message_bytes || wire->token_ids_offset != SPARK_MODEL_RESIDENT_IPC_COMPLETION_BYTES ||
		wire->model_extension_offset != wire->token_ids_offset + (wire->token_count * sizeof(uint32_t)) ||
		wire->logprobs_offset != resident_ipc_logprobs_offset(wire->token_count,wire->model_extension_bytes) ||
			wire->reserved )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}
static void resident_ipc_fill_completion(const void *message_buffer, SparkModelServingCompletion *completion_out) {
	const SparkModelResidentIpcCompletion *wire = (const SparkModelResidentIpcCompletion *)message_buffer;
	const uint8_t *bytes = (const uint8_t *)message_buffer;
	completion_out->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	completion_out->descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES;
	completion_out->status = wire->status;
	completion_out->completion_flags = wire->completion_flags;
	completion_out->submission_id = wire->submission_id;
	completion_out->request_id = wire->request_id;
	completion_out->sequence_id = wire->sequence_id;
	completion_out->sequence_position = wire->sequence_position;
	completion_out->control_generation = wire->control_generation;
	completion_out->transaction_id = wire->transaction_id;
	completion_out->dispatch_generation = wire->dispatch_generation;
	completion_out->request_generation = wire->request_generation;
	completion_out->step_generation = wire->step_generation;
	completion_out->residency = wire->residency;
	completion_out->accepted_token_count = wire->accepted_token_count;
	completion_out->token_count = wire->token_count;
	completion_out->tokens_per_sequence = wire->tokens_per_sequence;
	completion_out->model_extension_kind = wire->model_extension_kind;
	completion_out->model_extension_bytes = wire->model_extension_bytes;
	completion_out->queue_delay_ns = wire->queue_delay_ns;
	completion_out->service_time_ns = wire->service_time_ns;
	completion_out->device_memcpy_bytes = wire->device_memcpy_bytes;
	completion_out->host_staging_bytes = wire->host_staging_bytes;
	memcpy(completion_out->token_ids,bytes + wire->token_ids_offset,wire->token_count * sizeof(uint32_t));
	memcpy(completion_out->model_extension,bytes + wire->model_extension_offset,wire->model_extension_bytes);
	completion_out->logprob_stride = wire->logprob_stride;
	completion_out->logprob_entry_count = wire->logprob_entry_count;
	if ( wire->logprob_entry_count )
		memcpy(completion_out->logprobs,bytes + wire->logprobs_offset,
			(size_t)wire->logprob_entry_count * sizeof(SparkSamplingLogprob));
}
SparkStatus SparkModelIpcDecodeCompletion(const void *message_buffer,
	uint32_t message_bytes, SparkModelServingCompletion *completion_out) {
	SparkStatus status;
	if ( !completion_out ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = resident_ipc_check_completion(message_buffer,message_bytes);
	if ( status ) SPARK_RETURN(status);
	memset(completion_out,0,sizeof(*completion_out));
	resident_ipc_fill_completion(message_buffer,completion_out);
	return SPARK_STATUS_OK;
}
SparkStatus IpcIpcCompletionReplacing(const void *message_buffer,
	uint32_t message_bytes, SparkModelServingCompletion *completion) {
	SparkStatus status;
	if ( !completion ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = resident_ipc_check_completion(message_buffer,message_bytes);
	if ( status ) SPARK_RETURN(status);
	SparkModelServingCompletionReset(completion);
	resident_ipc_fill_completion(message_buffer,completion);
	return SPARK_STATUS_OK;
}

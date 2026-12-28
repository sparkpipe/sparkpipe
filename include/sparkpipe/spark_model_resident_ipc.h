#pragma once

#include <stdint.h>

#include "sparkpipe/spark_model_serving_adapter.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_MODEL_RESIDENT_IPC_ABI_VERSION 30u
#define SPARK_MODEL_RESIDENT_IPC_MAGIC UINT32_C(0x52444D53)
#define SPARK_MODEL_RESIDENT_IPC_MAX_MESSAGE_BYTES UINT32_C(2097152)
#define SPARK_MODEL_RESIDENT_IPC_ID_BYTES 128u
#define SPARK_MODEL_RESIDENT_IPC_REVISION_BYTES 128u
#define SPARK_MODEL_RESIDENT_IPC_SHA256_BYTES 65u

#define SPARK_MODEL_RESIDENT_IPC_KIND_HELLO 1u
#define SPARK_MODEL_RESIDENT_IPC_KIND_HELLO_ACK 2u
#define SPARK_MODEL_RESIDENT_IPC_KIND_SUBMIT_RESULT 4u
#define SPARK_MODEL_RESIDENT_IPC_KIND_COMPLETION 5u
#define SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE 6u
#define SPARK_MODEL_RESIDENT_IPC_KIND_DECISION 7u
#define SPARK_MODEL_RESIDENT_IPC_KIND_DECISION_RESULT 8u
#define SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE 9u
#define SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REQUEST 10u
#define SPARK_MODEL_RESIDENT_IPC_KIND_STATUS_REPORT 11u
#define SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_HINT 12u
#define SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_TOKENS 13u
#define SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE_SPANS 14u
#define SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS 15u
#define SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE 16u
#define SPARK_MODEL_RESIDENT_IPC_KIND_CACHE_PROBE_REPORT 17u

#define SPARK_MODEL_RESIDENT_IPC_DECISION_COMMIT 1u
#define SPARK_MODEL_RESIDENT_IPC_DECISION_ABORT 2u

typedef struct SparkModelResidentIpcHeader {
	uint32_t magic;
	uint32_t abi_version;
	uint32_t kind;
	uint32_t descriptor_bytes;
	uint32_t message_bytes;
	uint32_t reserved0;
	uint64_t message_id;
} SparkModelResidentIpcHeader;

typedef struct SparkModelResidentIpcHello {
	SparkModelResidentIpcHeader header;
	uint32_t rank_index;
	uint32_t stage_index;
	char adapter_id[SPARK_MODEL_RESIDENT_IPC_ID_BYTES];
	char model_id[SPARK_MODEL_RESIDENT_IPC_ID_BYTES];
	char model_revision[SPARK_MODEL_RESIDENT_IPC_REVISION_BYTES];
	char artifact_sha256[SPARK_MODEL_RESIDENT_IPC_SHA256_BYTES];
	uint64_t session_epoch;
} SparkModelResidentIpcHello;

typedef struct SparkModelResidentIpcHelloAck {
	SparkModelResidentIpcHeader header;
	uint64_t client_generation;
	uint32_t status;
	uint32_t rank_index;
	uint32_t stage_index;
	uint32_t adapter_capability_flags;
	uint32_t max_inflight_submission_count;
	uint32_t max_active_sequence_count;
	uint32_t max_input_row_count;
	uint32_t resident_sequence_capacity;
	uint32_t kv_logical_page_capacity;
	uint32_t kv_physical_page_capacity;
	uint32_t boundary_format;
	uint32_t boundary_element_count;
	uint32_t boundary_element_bytes;
	uint32_t linear_weight_codec;
	uint32_t expert_weight_codec;
	uint32_t kv_cache_codec;
	uint32_t input_sideband_kind;
	uint32_t input_sideband_bytes_per_sequence;
	uint32_t output_sideband_kind;
	uint32_t output_sideband_bytes_per_sequence;
	uint32_t max_sequence_positions;
	uint32_t output_vocabulary;
	char adapter_id[SPARK_MODEL_RESIDENT_IPC_ID_BYTES];
	char model_id[SPARK_MODEL_RESIDENT_IPC_ID_BYTES];
	char model_revision[SPARK_MODEL_RESIDENT_IPC_REVISION_BYTES];
	char artifact_sha256[SPARK_MODEL_RESIDENT_IPC_SHA256_BYTES];
	uint64_t session_epoch;
	uint64_t submission_id_floor;
} SparkModelResidentIpcHelloAck;

typedef struct SparkModelResidentIpcSubmit {
	SparkModelResidentIpcHeader header;
	uint32_t work_kind;
	uint32_t flags;
	uint64_t submission_id;
	uint64_t request_id;
	uint64_t sequence_id;
	uint64_t sequence_position;
	uint64_t deadline_remaining_ns;
	uint64_t client_generation;
	uint64_t control_generation;
	uint64_t transaction_id;
	uint64_t dispatch_generation;
	uint64_t request_generation;
	uint64_t step_generation;
	uint32_t priority;
	uint32_t active_sequence_count;
	uint32_t new_token_count;
	uint32_t lane_count;
	uint32_t row_count;
	uint32_t token_count;
	uint32_t tokens_per_sequence;
	uint32_t model_extension_kind;
	uint32_t model_extension_bytes;
	SparkModelDriverResidencyToken residency;
	uint32_t lanes_offset;
	uint32_t token_ids_offset;
	uint32_t row_lane_indices_offset;
	uint32_t row_positions_offset;
	uint32_t row_sequence_ids_offset;
	uint32_t cache_block_identity_count;
	uint32_t cache_block_identities_offset;
	uint32_t model_extension_offset;
	uint32_t tree_row_count;
	uint32_t row_parent_rows_offset;
	uint32_t row_slots_offset;
	uint32_t reserved;
} SparkModelResidentIpcSubmit;

typedef struct SparkModelResidentIpcContinueToken {
	uint64_t request_id;
	uint64_t request_generation;
	uint64_t sequence_id;
	uint64_t sequence_position;
	uint32_t resident_sequence_slot;
	uint32_t input_token_id;
} SparkModelResidentIpcContinueToken;

typedef struct SparkModelResidentIpcSubmitResult {
	SparkModelResidentIpcHeader header;
	uint64_t submission_id;
	uint32_t status;
	uint32_t reserved0;
} SparkModelResidentIpcSubmitResult;

typedef struct SparkModelResidentIpcStatusRequest {
	SparkModelResidentIpcHeader header;
} SparkModelResidentIpcStatusRequest;

typedef struct SparkModelResidentIpcCacheHint {
	SparkModelResidentIpcHeader header;
	SparkModelServingCacheIdentity identity;
	uint32_t token_count;
	uint32_t reserved0;
} SparkModelResidentIpcCacheHint;

typedef struct SparkModelResidentIpcCacheProbe {
	SparkModelResidentIpcHeader header;
	SparkModelServingCacheIdentity identity;
	uint32_t token_count;
	uint32_t reserved0;
} SparkModelResidentIpcCacheProbe;

typedef struct SparkModelResidentIpcCacheProbeReport {
	SparkModelResidentIpcHeader header;
	SparkModelServingCacheIdentity identity;
	uint32_t token_count;
	uint32_t status;
	uint32_t rank_index;
	SparkModelServingCacheProbe probe;
} SparkModelResidentIpcCacheProbeReport;

typedef struct SparkModelResidentIpcStatusReport {
	SparkModelResidentIpcHeader header;
	uint64_t client_generation;
	uint32_t status;
	uint32_t rank_index;
	uint32_t stage_index;
	uint32_t residentd_pid;
	SparkModelServingAdapterSnapshot adapter_snapshot;
} SparkModelResidentIpcStatusReport;

#define SPARK_MODEL_RESIDENT_IPC_STATUS_REQUEST_BYTES ((uint32_t)sizeof(SparkModelResidentIpcStatusRequest))
#define SPARK_MODEL_RESIDENT_IPC_CACHE_HINT_BYTES ((uint32_t)sizeof(SparkModelResidentIpcCacheHint))
#define SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_BYTES ((uint32_t)sizeof(SparkModelResidentIpcCacheProbe))
#define SPARK_MODEL_RESIDENT_IPC_CACHE_PROBE_REPORT_BYTES ((uint32_t)sizeof(SparkModelResidentIpcCacheProbeReport))
#define SPARK_MODEL_RESIDENT_IPC_STATUS_REPORT_BYTES ((uint32_t)sizeof(SparkModelResidentIpcStatusReport))

typedef struct SparkModelResidentIpcDecision {
	SparkModelResidentIpcHeader header;
	uint32_t decision;
	uint32_t reserved0;
	uint64_t submission_id;
	uint64_t control_generation;
	uint64_t transaction_id;
	uint64_t dispatch_generation;
} SparkModelResidentIpcDecision;

typedef struct SparkModelResidentIpcDecisionResult {
	SparkModelResidentIpcHeader header;
	uint32_t decision;
	uint32_t status;
	uint64_t submission_id;
	uint64_t control_generation;
	uint64_t transaction_id;
	uint64_t dispatch_generation;
} SparkModelResidentIpcDecisionResult;

typedef struct SparkModelResidentIpcCompletion {
	SparkModelResidentIpcHeader header;
	uint32_t status;
	uint32_t completion_flags;
	uint64_t submission_id;
	uint64_t request_id;
	uint64_t sequence_id;
	uint64_t sequence_position;
	uint64_t control_generation;
	uint64_t transaction_id;
	uint64_t dispatch_generation;
	uint64_t request_generation;
	uint64_t step_generation;
	SparkModelDriverResidencyToken residency;
	uint32_t accepted_token_count;
	uint32_t token_count;
	uint32_t tokens_per_sequence;
	uint32_t model_extension_kind;
	uint32_t model_extension_bytes;
	uint32_t token_ids_offset;
	uint32_t model_extension_offset;
	uint32_t logprob_stride;
	uint32_t logprob_entry_count;
	uint32_t logprobs_offset;
	uint32_t reserved;
	uint64_t queue_delay_ns;
	uint64_t service_time_ns;
	uint64_t device_memcpy_bytes;
	uint64_t host_staging_bytes;
} SparkModelResidentIpcCompletion;

#define SPARK_MODEL_RESIDENT_IPC_HEADER_BYTES \
	((uint32_t)sizeof(SparkModelResidentIpcHeader))
#define SPARK_MODEL_RESIDENT_IPC_HELLO_BYTES \
	((uint32_t)sizeof(SparkModelResidentIpcHello))
#define SPARK_MODEL_RESIDENT_IPC_HELLO_ACK_BYTES \
	((uint32_t)sizeof(SparkModelResidentIpcHelloAck))
#define SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES \
	((uint32_t)sizeof(SparkModelResidentIpcSubmit))
#define SPARK_MODEL_RESIDENT_IPC_SUBMIT_RESULT_BYTES \
	((uint32_t)sizeof(SparkModelResidentIpcSubmitResult))
#define SPARK_MODEL_RESIDENT_IPC_DECISION_BYTES \
	((uint32_t)sizeof(SparkModelResidentIpcDecision))
#define SPARK_MODEL_RESIDENT_IPC_DECISION_RESULT_BYTES \
	((uint32_t)sizeof(SparkModelResidentIpcDecisionResult))
#define SPARK_MODEL_RESIDENT_IPC_COMPLETION_BYTES \
	((uint32_t)sizeof(SparkModelResidentIpcCompletion))

typedef struct SparkIpcOutBuffer {
	void *buf;
	uint32_t cap, *out_bytes;
} SparkIpcOutBuffer;

typedef struct SparkIpcMsgView {
	const void *buf;
	uint32_t bytes;
} SparkIpcMsgView;

typedef struct SparkIpcHelloReq {
	SparkModelResidentIpcHello *hello;
	uint64_t message_id;
	uint32_t rank_index, stage_index;
	uint64_t session_epoch;
	const SparkModelServingAdapterDescriptor *descriptor;
} SparkIpcHelloReq;

typedef struct SparkIpcAckReq {
	SparkModelResidentIpcHelloAck *ack;
	uint64_t message_id;
	SparkStatus status;
	uint32_t rank_index, stage_index;
	uint64_t client_generation, session_epoch;
	const SparkModelServingAdapterDescriptor *descriptor;
	const SparkModelServingRuntimeLimits *runtime_limits;
	uint32_t max_sequence_positions;
} SparkIpcAckReq;

typedef struct SparkIpcAckCheck {
	const SparkModelResidentIpcHelloAck *ack;
	uint32_t message_bytes;
	uint64_t message_id;
	uint32_t rank_index, stage_index;
	uint64_t session_epoch;
	const SparkModelServingAdapterDescriptor *descriptor;
	const SparkModelServingRuntimeLimits *runtime_limits;
} SparkIpcAckCheck;

typedef struct SparkIpcReportReq {
	SparkModelResidentIpcStatusReport *report;
	const SparkModelResidentIpcStatusRequest *request;
	SparkStatus status;
	uint64_t client_generation;
	uint32_t rank_index, stage_index, residentd_pid;
	const SparkModelServingAdapterSnapshot *adapter_snapshot;
} SparkIpcReportReq;

typedef struct SparkIpcBytesReq {
	uint32_t lane_count, row_count, cache_block_identity_count;
	uint32_t model_extension_bytes, tree_row_count, *message_bytes_out;
} SparkIpcBytesReq;

SparkStatus SparkIpcCheckHeader(const SparkModelResidentIpcHeader *, uint32_t, uint32_t, uint32_t);
SparkStatus SparkIpcInitHello(const SparkIpcHelloReq *);
SparkStatus SparkIpcCheckHello(const SparkModelResidentIpcHello *, uint32_t, uint32_t, uint32_t,
	const SparkModelServingAdapterDescriptor *);
SparkStatus SparkIpcInitAck(const SparkIpcAckReq *);
SparkStatus SparkIpcCheckAck(const SparkIpcAckCheck *);
SparkStatus SparkIpcInitResult(SparkModelResidentIpcSubmitResult *, uint64_t, uint64_t, SparkStatus);
SparkStatus SparkIpcCheckResult(const SparkModelResidentIpcSubmitResult *, uint32_t, uint64_t, uint64_t);
SparkStatus SparkIpcInitQuery(SparkModelResidentIpcStatusRequest *, uint64_t);
SparkStatus SparkIpcInitProbe(SparkModelResidentIpcCacheProbe *, uint64_t,
	const SparkModelServingCacheIdentity *, uint32_t);
SparkStatus SparkIpcCheckProbe(const void *, uint32_t);
SparkStatus SparkIpcReplyProbe(SparkModelResidentIpcCacheProbeReport *,
	const SparkModelResidentIpcCacheProbe *, SparkStatus, uint32_t, const SparkModelServingCacheProbe *);
SparkStatus SparkIpcCheckProbeReply(const SparkModelResidentIpcCacheProbeReport *, uint32_t, uint64_t, uint32_t);
SparkStatus SparkIpcInitHint(SparkModelResidentIpcCacheHint *, uint64_t,
	const SparkModelServingCacheIdentity *, uint32_t);
SparkStatus SparkIpcCheckHint(const void *, uint32_t);
SparkStatus SparkIpcInitReport(const SparkIpcReportReq *);
SparkStatus SparkIpcCheckReport(const SparkModelResidentIpcStatusReport *, uint32_t, uint64_t, uint32_t, uint32_t);
SparkStatus SparkIpcInitDecision(SparkModelResidentIpcDecision *, uint64_t, uint32_t,
	const SparkModelServingSubmission *);
SparkStatus SparkIpcCheckDecision(const SparkModelResidentIpcDecision *, uint32_t);
SparkStatus SparkIpcReplyDecision(SparkModelResidentIpcDecisionResult *,
	const SparkModelResidentIpcDecision *, SparkStatus);
SparkStatus SparkIpcCheckReply(const SparkModelResidentIpcDecisionResult *, uint32_t, uint64_t, uint32_t,
	const SparkModelServingSubmission *);
SparkStatus SparkIpcSubmitBytes(const SparkIpcBytesReq *);
SparkStatus SparkIpcSubmitCap(const SparkModelServingRuntimeLimits *, uint32_t *);
SparkStatus SparkIpcStampSubmit(void *, uint32_t, uint64_t, uint64_t);
void SparkIpcTokenOf(const SparkModelServingLane *, SparkModelResidentIpcContinueToken *);
void SparkIpcContinueLane(const SparkModelServingLane *, const SparkModelResidentIpcContinueToken *,
	uint64_t, SparkModelServingLane *);
SparkStatus SparkIpcTokenBytes(uint32_t, uint32_t *);
uint32_t SparkIpcIsSubmit(uint32_t);
uint32_t SparkIpcIsPrepare(uint32_t);

SparkStatus smr_ipc_encode_sub(const SparkModelServingSubmission *, uint64_t, uint32_t, uint64_t,
	const SparkIpcOutBuffer *);
SparkStatus smr_ipc_encode_tok_cont(const SparkModelServingSubmission *, uint64_t, uint64_t,
	const SparkIpcOutBuffer *);
SparkStatus smr_ipc_get_cont_toks(const SparkIpcMsgView *, const SparkModelResidentIpcContinueToken **, uint32_t *);
SparkStatus smr_ipc_expand_tok_cont(const SparkIpcMsgView *, const SparkModelServingLane *,
	const SparkIpcOutBuffer *);
uint32_t smr_ipc_rows_are_spans(const SparkModelServingSubmission *);
SparkStatus smr_ipc_calc_span_sz(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t *);
SparkStatus smr_ipc_encode_span(const SparkModelServingSubmission *, uint64_t, uint32_t, uint64_t,
	const SparkIpcOutBuffer *);
SparkStatus smr_ipc_expand_spans(const SparkIpcMsgView *, const SparkIpcOutBuffer *);
SparkStatus smr_ipc_decode_sub(const SparkIpcMsgView *, SparkModelServingSubmission *);
SparkStatus smr_ipc_calc_comp_sz(uint32_t, uint32_t, uint32_t, uint32_t *);
SparkStatus smr_ipc_encode_comp(const SparkModelServingCompletion *, uint64_t, const SparkIpcOutBuffer *);
SparkStatus smr_ipc_decode_comp(const SparkIpcMsgView *, SparkModelServingCompletion *, uint32_t);

#define SparkModelResidentIpcValidateHeader SparkIpcCheckHeader
#define SparkModelResidentIpcInitializeHello(...) SparkIpcInitHello(&(SparkIpcHelloReq){__VA_ARGS__})
#define SparkModelResidentIpcValidateHello SparkIpcCheckHello
#define SparkModelResidentIpcInitializeHelloAck(...) SparkIpcInitAck(&(SparkIpcAckReq){__VA_ARGS__})
#define SparkModelResidentIpcValidateHelloAck(...) SparkIpcCheckAck(&(SparkIpcAckCheck){__VA_ARGS__})
#define SparkModelResidentIpcInitializeSubmitResult SparkIpcInitResult
#define SparkModelResidentIpcValidateSubmitResult SparkIpcCheckResult
#define SparkModelResidentIpcInitializeStatusRequest SparkIpcInitQuery
#define SparkModelResidentIpcInitializeCacheProbe SparkIpcInitProbe
#define SparkModelResidentIpcValidateCacheProbe SparkIpcCheckProbe
#define SparkModelResidentIpcInitializeCacheProbeReport SparkIpcReplyProbe
#define SparkModelResidentIpcValidateCacheProbeReport SparkIpcCheckProbeReply
#define SparkModelResidentIpcInitializeCacheHint SparkIpcInitHint
#define SparkModelResidentIpcValidateCacheHint SparkIpcCheckHint
#define SparkModelResidentIpcInitializeStatusReport(...) SparkIpcInitReport(&(SparkIpcReportReq){__VA_ARGS__})
#define SparkModelResidentIpcValidateStatusReport SparkIpcCheckReport
#define SparkModelResidentIpcInitializeDecision SparkIpcInitDecision
#define SparkModelResidentIpcValidateDecision SparkIpcCheckDecision
#define SparkModelResidentIpcInitializeDecisionResult SparkIpcReplyDecision
#define SparkModelResidentIpcValidateDecisionResult SparkIpcCheckReply
#define SparkModelResidentIpcCalculateSubmitBytes(...) SparkIpcSubmitBytes(&(SparkIpcBytesReq){__VA_ARGS__})
#define SparkModelResidentIpcCalculateSubmitCapacity SparkIpcSubmitCap
#define SparkModelResidentIpcStampSubmission SparkIpcStampSubmit
#define SparkModelResidentIpcEncodePreparation(s, id, b, c, o) \
	smr_ipc_encode_sub((s), (id), SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE, 0u, &(SparkIpcOutBuffer){(b), (c), (o)})
#define SparkModelResidentIpcEncodeContinuation(s, id, g, b, c, o) \
	smr_ipc_encode_sub((s), (id), SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE, (g), &(SparkIpcOutBuffer){(b), (c), (o)})
#define SparkModelResidentIpcContinueTokenOf SparkIpcTokenOf
#define SparkModelResidentIpcContinuedLane SparkIpcContinueLane
#define SparkModelResidentIpcCalculateTokenContinuationBytes SparkIpcTokenBytes
#define SparkModelResidentIpcEncodeTokenContinuation(s, id, g, b, c, o) \
	smr_ipc_encode_tok_cont((s), (id), (g), &(SparkIpcOutBuffer){(b), (c), (o)})
#define SparkModelResidentIpcTokenContinuationTokens(b, n, t, c) \
	smr_ipc_get_cont_toks(&(SparkIpcMsgView){(b), (n)}, (t), (c))
#define SparkModelResidentIpcExpandTokenContinuation(b, n, p, eb, ec, eo) \
	smr_ipc_expand_tok_cont(&(SparkIpcMsgView){(b), (n)}, (p), &(SparkIpcOutBuffer){(eb), (ec), (eo)})
#define SparkModelResidentIpcIsSubmissionKind SparkIpcIsSubmit
#define SparkModelResidentIpcIsPreparationKind SparkIpcIsPrepare
#define SparkModelResidentIpcRowsAreLaneSpans smr_ipc_rows_are_spans
#define SparkModelResidentIpcCalculateSpanBytes smr_ipc_calc_span_sz
#define SparkModelResidentIpcEncodeSpanPreparation(s, id, b, c, o) \
	smr_ipc_encode_span((s), (id), SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE_SPANS, 0u, &(SparkIpcOutBuffer){(b), (c), (o)})
#define SparkModelResidentIpcEncodeSpanContinuation(s, id, g, b, c, o) \
	smr_ipc_encode_span((s), (id), SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS, (g), &(SparkIpcOutBuffer){(b), (c), (o)})
#define SparkModelResidentIpcExpandSpans(b, n, eb, ec, eo) \
	smr_ipc_expand_spans(&(SparkIpcMsgView){(b), (n)}, &(SparkIpcOutBuffer){(eb), (ec), (eo)})
#define SparkModelResidentIpcDecodeSubmission(b, n, o) \
	smr_ipc_decode_sub(&(SparkIpcMsgView){(b), (n)}, (o))
#define SparkModelResidentIpcCalculateCompletionBytes smr_ipc_calc_comp_sz
#define SparkModelResidentIpcEncodeCompletion(cp, id, b, c, o) \
	smr_ipc_encode_comp((cp), (id), &(SparkIpcOutBuffer){(b), (c), (o)})
#define SparkModelResidentIpcDecodeCompletion(b, n, o) \
	smr_ipc_decode_comp(&(SparkIpcMsgView){(b), (n)}, (o), 0u)
#define SparkModelResidentIpcDecodeCompletionReplacing(b, n, o) \
	smr_ipc_decode_comp(&(SparkIpcMsgView){(b), (n)}, (o), 1u)

#ifdef __cplusplus
}
#endif

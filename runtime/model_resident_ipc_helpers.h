#ifndef MODEL_RESIDENT_IPC_HELPERS_H
#define MODEL_RESIDENT_IPC_HELPERS_H

#include "sparkpipe/spark_model_resident_ipc.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include <string.h>

static inline uint64_t smr_ipc_deadline_rem(uint64_t deadline_ns)
{
	uint64_t now;
	if (deadline_ns == 0u) return 0u;
	now = SparkMonotonicNs();
	return deadline_ns > now ? deadline_ns - now : 1u;
}

static inline SparkStatus smr_ipc_add_bytes(
	uint32_t *total, uint32_t count, uint32_t elem_bytes)
{
	uint64_t next = (uint64_t)*total + ((uint64_t)count * elem_bytes);
	if (next > SPARK_MODEL_RESIDENT_IPC_MAX_MESSAGE_BYTES) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	*total = (uint32_t)next;
	return SPARK_STATUS_OK;
}

static inline SparkStatus smr_ipc_copy_text(
	char *dst, uint32_t dst_bytes, const char *src)
{
	uint32_t n;
	if (dst == 0 || dst_bytes == 0u || src == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	n = (uint32_t)strlen(src);
	if (n + 1u > dst_bytes) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memcpy(dst, src, n + 1u);
	return SPARK_STATUS_OK;
}

static inline uint32_t smr_ipc_text_eq(
	const char *wire, uint32_t wire_bytes, const char *expected)
{
	if (wire == 0 || expected == 0) return 0u;
	if (memchr(wire, '\0', wire_bytes) == 0) return 0u;
	return strcmp(wire, expected) == 0 ? 1u : 0u;
}

static inline void smr_ipc_init_hdr(
	SparkModelResidentIpcHeader *hdr,
	uint32_t kind,
	uint32_t desc_bytes,
	uint32_t msg_bytes,
	uint64_t msg_id)
{
	memset(hdr, 0, sizeof(*hdr));
	hdr->magic = SPARK_MODEL_RESIDENT_IPC_MAGIC;
	hdr->abi_version = SPARK_MODEL_RESIDENT_IPC_ABI_VERSION;
	hdr->kind = kind;
	hdr->descriptor_bytes = desc_bytes;
	hdr->message_bytes = msg_bytes;
	hdr->message_id = msg_id;
}

static inline uint32_t smr_ipc_no_dev(const SparkModelServingSubmission *s)
{
	if (s->hidden_input_address != 0 || s->hidden_input_bytes != 0u) return 0u;
	if (s->boundary_sideband_input_address != 0) return 0u;
	if (s->boundary_sideband_input_bytes != 0u) return 0u;
	if (s->hidden_output_address != 0 || s->hidden_output_bytes != 0u) return 0u;
	if (s->boundary_sideband_output_address != 0) return 0u;
	return s->boundary_sideband_output_bytes == 0u ? 1u : 0u;
}

static inline uint32_t smr_ipc_arrays_ok(const SparkModelServingSubmission *s)
{
	uint32_t tree = (s->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u ? 1u : 0u;
	if (s->row_count != 0u) {
		if (s->token_ids == 0 || s->row_lane_indices == 0) return 0u;
		if (s->row_positions == 0 || s->row_sequence_ids == 0) return 0u;
	}
	if (s->model_extension_bytes != 0u && s->model_extension == 0) return 0u;
	if ((s->cache_block_identity_count != 0u) != (s->cache_block_identities != 0)) return 0u;
	if ((tree != 0u) != (s->row_parent_rows != 0)) return 0u;
	return (tree != 0u) == (s->row_slots != 0) ? 1u : 0u;
}

static inline uint32_t smr_ipc_valid_sub(
	const SparkModelServingSubmission *s, uint64_t id, uint32_t kind, uint64_t gen)
{
	uint32_t ok_kind;
	if (s == 0 || id == 0u || s->lanes == 0) return 0u;
	ok_kind = (kind == SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE ||
		kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE) ? 1u : 0u;
	if (ok_kind == 0u) return 0u;
	if ((kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE) != (gen != 0u)) return 0u;
	if (smr_ipc_no_dev(s) == 0u) return 0u;
	return smr_ipc_arrays_ok(s);
}

static inline uint32_t smr_ipc_copy_slice(
	uint8_t *b, uint32_t *off, const void *src, uint32_t sz)
{
	uint32_t start = *off;
	if (sz != 0u) memcpy(b + start, src, sz);
	*off = start + sz;
	return start;
}

static inline void smr_ipc_copy_sub_scalars(
	SparkModelResidentIpcSubmit *w, const SparkModelServingSubmission *s)
{
	w->work_kind = s->work_kind;
	w->flags = s->flags;
	w->submission_id = s->submission_id;
	w->request_id = s->request_id;
	w->sequence_id = s->sequence_id;
	w->sequence_position = s->sequence_position;
	w->deadline_remaining_ns = smr_ipc_deadline_rem(s->deadline_time_ns);
	w->control_generation = s->control_generation;
	w->transaction_id = s->transaction_id;
	w->dispatch_generation = s->dispatch_generation;
	w->request_generation = s->request_generation;
	w->step_generation = s->step_generation;
	w->priority = s->priority;
	w->active_sequence_count = s->active_sequence_count;
	w->new_token_count = s->new_token_count;
	w->lane_count = s->lane_count;
	w->row_count = s->row_count;
	w->token_count = s->token_count;
	w->tokens_per_sequence = s->tokens_per_sequence;
	w->model_extension_kind = s->model_extension_kind;
	w->model_extension_bytes = s->model_extension_bytes;
	w->cache_block_identity_count = s->cache_block_identity_count;
	w->residency = s->residency;
	w->tree_row_count =
		(s->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u ? s->row_count : 0u;
}


typedef struct SmrIpcOutBuf {
	void *buf;
	uint32_t cap;
	uint32_t *out_bytes;
} SmrIpcOutBuf;

typedef struct SmrIpcMsgView {
	const void *buf;
	uint32_t bytes;
} SmrIpcMsgView;

SparkStatus smr_ipc_encode_sub(
	const SparkModelServingSubmission *s, uint64_t msg_id, uint32_t kind, uint64_t gen, const SmrIpcOutBuf *dst);
SparkStatus smr_ipc_encode_tok_cont(
	const SparkModelServingSubmission *s, uint64_t msg_id, uint64_t gen, const SmrIpcOutBuf *dst);
SparkStatus smr_ipc_get_cont_toks(
	const SmrIpcMsgView *msg, const SparkModelResidentIpcContinueToken **toks_out, uint32_t *cnt_out);
SparkStatus smr_ipc_expand_tok_cont(
	const SmrIpcMsgView *msg, const SparkModelServingLane *prev, const SmrIpcOutBuf *dst);
uint32_t smr_ipc_rows_are_spans(const SparkModelServingSubmission *s);
SparkStatus smr_ipc_calc_span_sz(
	uint32_t lanes, uint32_t rows, uint32_t cache_cnt, uint32_t ext_sz, uint32_t *out_sz);
SparkStatus smr_ipc_encode_span(
	const SparkModelServingSubmission *s, uint64_t msg_id, uint32_t kind, uint64_t gen, const SmrIpcOutBuf *dst);
SparkStatus smr_ipc_expand_spans(const SmrIpcMsgView *msg, const SmrIpcOutBuf *dst);
SparkStatus smr_ipc_decode_sub(const SmrIpcMsgView *msg, SparkModelServingSubmission *out);
SparkStatus smr_ipc_calc_comp_sz(
	uint32_t tok_cnt, uint32_t ext_sz, uint32_t lp_cnt, uint32_t *out_sz);
SparkStatus smr_ipc_encode_comp(
	const SparkModelServingCompletion *c, uint64_t msg_id, const SmrIpcOutBuf *dst);
SparkStatus smr_ipc_decode_comp(
	const SmrIpcMsgView *msg, SparkModelServingCompletion *out, uint32_t replace_mode);

#endif

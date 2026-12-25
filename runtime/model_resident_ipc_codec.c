#include "model_resident_ipc_helpers.h"

static uint32_t ipc_prep_sub_hdr(
	SparkModelResidentIpcSubmit *w,
	const SparkModelServingSubmission *s,
	uint32_t kind,
	uint32_t msg_bytes,
	uint64_t msg_id)
{
	uint8_t *bytes = (uint8_t *)w;
	uint32_t off = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	memset(w, 0, SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	smr_ipc_init_hdr(&w->header, kind, SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES, msg_bytes, msg_id);
	smr_ipc_copy_sub_scalars(w, s);
	w->lanes_offset = off;
	memcpy(bytes + off, s->lanes, s->lane_count * SPARK_MODEL_SERVING_LANE_BYTES);
	return off + s->lane_count * SPARK_MODEL_SERVING_LANE_BYTES;
}

static void ipc_write_sub_arrays(
	SparkModelResidentIpcSubmit *w,
	const SparkModelServingSubmission *s,
	uint8_t *b,
	uint32_t off)
{
	uint32_t r32 = s->row_count * (uint32_t)sizeof(uint32_t);
	uint32_t r64 = s->row_count * (uint32_t)sizeof(uint64_t);
	uint32_t t32 = w->tree_row_count * (uint32_t)sizeof(uint32_t);
	uint32_t csz = s->cache_block_identity_count * (uint32_t)sizeof(SparkModelServingCacheIdentity);
	w->token_ids_offset = smr_ipc_copy_slice(b, &off, s->token_ids, r32);
	w->row_lane_indices_offset = smr_ipc_copy_slice(b, &off, s->row_lane_indices, r32);
	w->row_positions_offset = smr_ipc_copy_slice(b, &off, s->row_positions, r64);
	w->row_sequence_ids_offset = smr_ipc_copy_slice(b, &off, s->row_sequence_ids, r64);
	w->row_parent_rows_offset = smr_ipc_copy_slice(b, &off, s->row_parent_rows, t32);
	w->row_slots_offset = smr_ipc_copy_slice(b, &off, s->row_slots, t32);
	w->cache_block_identities_offset = smr_ipc_copy_slice(b, &off, s->cache_block_identities, csz);
	w->model_extension_offset =
		smr_ipc_copy_slice(b, &off, s->model_extension, s->model_extension_bytes);
}

SparkStatus smr_ipc_encode_sub(
	const SparkModelServingSubmission *s,
	uint64_t msg_id,
	uint32_t kind,
	uint64_t gen,
	const SmrIpcOutBuf *dst)
{
	SparkModelResidentIpcSubmit *w;
	uint32_t msg_bytes, off, tree_rows;
	SparkStatus st;
	if (dst->buf == 0 || dst->out_bytes == 0 ||
		smr_ipc_valid_sub(s, msg_id, kind, gen) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	tree_rows =
		(s->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u ? s->row_count : 0u;
	st = SparkModelResidentIpcCalculateSubmitBytes(
		s->lane_count, s->row_count, s->cache_block_identity_count,
		s->model_extension_bytes, tree_rows, &msg_bytes);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (dst->cap < msg_bytes) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	w = (SparkModelResidentIpcSubmit *)dst->buf;
	off = ipc_prep_sub_hdr(w, s, kind, msg_bytes, msg_id);
	w->client_generation = gen;
	ipc_write_sub_arrays(w, s, (uint8_t *)dst->buf, off);
	*dst->out_bytes = msg_bytes;
	return SPARK_STATUS_OK;
}

static uint32_t ipc_tok_sub_ok(const SparkModelServingSubmission *s)
{
	if (s == 0 || s->lanes == 0 || smr_ipc_no_dev(s) == 0u) return 0u;
	if (s->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE || s->flags != 0u) return 0u;
	if (s->lane_count != s->active_sequence_count || s->row_count != s->lane_count) return 0u;
	if (s->token_count != s->row_count || s->new_token_count != s->row_count) return 0u;
	if (s->cache_block_identity_count != 0u || s->model_extension_bytes != 0u) return 0u;
	return s->model_extension_kind == 0u ? 1u : 0u;
}

static void ipc_empty_tail_offs(SparkModelResidentIpcSubmit *w, uint32_t end_off)
{
	w->token_ids_offset = end_off;
	w->row_lane_indices_offset = end_off;
	w->row_positions_offset = end_off;
	w->row_sequence_ids_offset = end_off;
	w->row_parent_rows_offset = end_off;
	w->row_slots_offset = end_off;
	w->cache_block_identities_offset = end_off;
	w->model_extension_offset = end_off;
}

SparkStatus smr_ipc_encode_tok_cont(
	const SparkModelServingSubmission *s,
	uint64_t msg_id,
	uint64_t gen,
	const SmrIpcOutBuf *dst)
{
	SparkModelResidentIpcSubmit *w;
	SparkModelResidentIpcContinueToken *toks;
	uint32_t i, msg_bytes;
	SparkStatus st;
	if (msg_id == 0u || gen == 0u || dst->buf == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (dst->out_bytes == 0 || ipc_tok_sub_ok(s) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	st = SparkModelResidentIpcCalculateTokenContinuationBytes(s->lane_count, &msg_bytes);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (dst->cap < msg_bytes) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(dst->buf, 0, SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	w = (SparkModelResidentIpcSubmit *)dst->buf;
	smr_ipc_init_hdr(&w->header, SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_TOKENS,
		SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES, msg_bytes, msg_id);
	smr_ipc_copy_sub_scalars(w, s);
	w->client_generation = gen;
	w->lanes_offset = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	ipc_empty_tail_offs(w, msg_bytes);
	toks = (SparkModelResidentIpcContinueToken *)
		((uint8_t *)dst->buf + SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	for (i = 0u; i < s->lane_count; i++) {
		SparkModelResidentIpcContinueTokenOf(&s->lanes[i], &toks[i]);
	}
	*dst->out_bytes = msg_bytes;
	return SPARK_STATUS_OK;
}

static uint32_t ipc_tok_wire_offs_ok(
	const SparkModelResidentIpcSubmit *w, uint32_t msg_bytes)
{
	if (w->lanes_offset != SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES) return 0u;
	if (w->token_ids_offset != msg_bytes || w->row_lane_indices_offset != msg_bytes) return 0u;
	if (w->row_positions_offset != msg_bytes || w->row_sequence_ids_offset != msg_bytes) return 0u;
	if (w->row_parent_rows_offset != msg_bytes || w->row_slots_offset != msg_bytes) return 0u;
	return (w->cache_block_identities_offset == msg_bytes &&
		w->model_extension_offset == msg_bytes) ? 1u : 0u;
}

static uint32_t ipc_tok_wire_ok(
	const SparkModelResidentIpcSubmit *w, uint32_t msg_bytes)
{
	if (w->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE || w->flags != 0u) return 0u;
	if (w->client_generation == 0u || w->active_sequence_count != w->lane_count) return 0u;
	if (w->row_count != w->lane_count || w->token_count != w->row_count) return 0u;
	if (w->new_token_count != w->row_count || w->cache_block_identity_count != 0u) return 0u;
	if (w->model_extension_bytes != 0u || w->model_extension_kind != 0u) return 0u;
	if (w->tree_row_count != 0u || w->reserved != 0u) return 0u;
	return ipc_tok_wire_offs_ok(w, msg_bytes);
}

SparkStatus smr_ipc_get_cont_toks(
	const SmrIpcMsgView *msg,
	const SparkModelResidentIpcContinueToken **toks_out,
	uint32_t *cnt_out)
{
	const SparkModelResidentIpcSubmit *w;
	uint32_t expected;
	SparkStatus st;
	if (msg->buf == 0 || toks_out == 0 || cnt_out == 0 ||
		msg->bytes < SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	w = (const SparkModelResidentIpcSubmit *)msg->buf;
	st = SparkModelResidentIpcValidateHeader(&w->header, msg->bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_TOKENS, SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	if (st == SPARK_STATUS_OK) {
		st = SparkModelResidentIpcCalculateTokenContinuationBytes(w->lane_count, &expected);
	}
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (expected != msg->bytes || ipc_tok_wire_ok(w, msg->bytes) == 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	*toks_out = (const SparkModelResidentIpcContinueToken *)
		((const uint8_t *)msg->buf + SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	*cnt_out = w->lane_count;
	return SPARK_STATUS_OK;
}

static void ipc_fill_exp_toks(
	SparkModelResidentIpcSubmit *exp,
	uint8_t *bytes,
	const SparkModelServingLane *prev,
	const SparkModelResidentIpcContinueToken *toks,
	uint32_t n)
{
	uint32_t off = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	SparkModelServingLane *lanes = (SparkModelServingLane *)(bytes + off);
	uint32_t *tids, *rlanes, i;
	uint64_t *rpos, *rseq;
	exp->lanes_offset = off;
	off += n * SPARK_MODEL_SERVING_LANE_BYTES;
	exp->token_ids_offset = off;
	tids = (uint32_t *)(bytes + off);
	off += n * (uint32_t)sizeof(uint32_t);
	exp->row_lane_indices_offset = off;
	rlanes = (uint32_t *)(bytes + off);
	off += n * (uint32_t)sizeof(uint32_t);
	exp->row_positions_offset = off;
	rpos = (uint64_t *)(bytes + off);
	off += n * (uint32_t)sizeof(uint64_t);
	exp->row_sequence_ids_offset = off;
	rseq = (uint64_t *)(bytes + off);
	off += n * (uint32_t)sizeof(uint64_t);
	ipc_empty_tail_offs(exp, off);
	exp->token_ids_offset = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES +
		n * SPARK_MODEL_SERVING_LANE_BYTES;
	exp->row_lane_indices_offset = exp->token_ids_offset + n * (uint32_t)sizeof(uint32_t);
	exp->row_positions_offset = exp->row_lane_indices_offset + n * (uint32_t)sizeof(uint32_t);
	exp->row_sequence_ids_offset = exp->row_positions_offset + n * (uint32_t)sizeof(uint64_t);
	for (i = 0u; i < n; i++) {
		SparkModelResidentIpcContinuedLane(&prev[i], &toks[i], exp->step_generation, &lanes[i]);
		tids[i] = toks[i].input_token_id;
		rlanes[i] = i;
		rpos[i] = toks[i].sequence_position;
		rseq[i] = toks[i].sequence_id;
	}
}

SparkStatus smr_ipc_expand_tok_cont(
	const SmrIpcMsgView *msg,
	const SparkModelServingLane *prev,
	const SmrIpcOutBuf *dst)
{
	const SparkModelResidentIpcContinueToken *toks;
	SparkModelResidentIpcSubmit *exp;
	uint32_t n, exp_bytes;
	SparkStatus st;
	if (prev == 0 || dst->buf == 0 || dst->out_bytes == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	st = smr_ipc_get_cont_toks(msg, &toks, &n);
	if (st == SPARK_STATUS_OK) {
		st = SparkModelResidentIpcCalculateSubmitBytes(n, n, 0u, 0u, 0u, &exp_bytes);
	}
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (dst->cap < exp_bytes) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(dst->buf, 0, exp_bytes);
	memcpy(dst->buf, msg->buf, SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	exp = (SparkModelResidentIpcSubmit *)dst->buf;
	exp->header.kind = SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE;
	exp->header.message_bytes = exp_bytes;
	ipc_fill_exp_toks(exp, (uint8_t *)dst->buf, prev, toks, n);
	*dst->out_bytes = exp_bytes;
	return SPARK_STATUS_OK;
}

static uint32_t ipc_spans_precheck(const SparkModelServingSubmission *s)
{
	if (s == 0 || s->lanes == 0) return 0u;
	if ((s->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u) return 0u;
	if (s->row_parent_rows != 0 || s->row_slots != 0) return 0u;
	if (s->row_count == 0u) return 1u;
	if (s->row_lane_indices == 0 || s->row_positions == 0) return 0u;
	return s->row_sequence_ids != 0 ? 1u : 0u;
}

static uint32_t ipc_scan_one_span(
	const SparkModelServingSubmission *s, uint32_t idx, uint32_t *row_io)
{
	const SparkModelServingLane *ln = &s->lanes[idx];
	uint32_t first = *row_io;
	uint32_t r = first;
	while (r < s->row_count && s->row_lane_indices[r] == idx) {
		if (s->row_positions[r] != ln->sequence_position + (r - first)) return UINT32_MAX;
		if (s->row_sequence_ids[r] != ln->sequence_id) return UINT32_MAX;
		r++;
	}
	*row_io = r;
	return r - first;
}

static uint32_t ipc_lane_spans(const SparkModelServingSubmission *s, uint32_t *lane_rows)
{
	uint32_t idx, row = 0u;
	if (ipc_spans_precheck(s) == 0u) return 0u;
	for (idx = 0u; idx < s->lane_count; idx++) {
		uint32_t cnt = ipc_scan_one_span(s, idx, &row);
		if (cnt == UINT32_MAX) return 0u;
		if (lane_rows != 0) lane_rows[idx] = cnt;
	}
	return row == s->row_count ? 1u : 0u;
}

uint32_t smr_ipc_rows_are_spans(const SparkModelServingSubmission *s)
{
	return ipc_lane_spans(s, 0);
}

SparkStatus smr_ipc_calc_span_sz(
	uint32_t lanes, uint32_t rows, uint32_t cache_cnt, uint32_t ext_sz, uint32_t *out_sz)
{
	uint32_t total;
	SparkStatus st;
	if (out_sz == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	st = SparkModelResidentIpcCalculateSubmitBytes(lanes, rows, cache_cnt, ext_sz, 0u, &total);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	total = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	st = smr_ipc_add_bytes(&total, lanes, SPARK_MODEL_SERVING_LANE_BYTES);
	if (st == SPARK_STATUS_OK) {
		st = smr_ipc_add_bytes(&total, cache_cnt, sizeof(SparkModelServingCacheIdentity));
	}
	if (st == SPARK_STATUS_OK) st = smr_ipc_add_bytes(&total, lanes, sizeof(uint32_t));
	if (st == SPARK_STATUS_OK) st = smr_ipc_add_bytes(&total, rows, sizeof(uint32_t));
	if (st == SPARK_STATUS_OK) st = smr_ipc_add_bytes(&total, ext_sz, 1u);
	if (st == SPARK_STATUS_OK) *out_sz = total;
	SPARK_RETURN(st);
}

static uint32_t ipc_span_sub_ok(
	const SparkModelServingSubmission *s, uint64_t msg_id, uint32_t kind, uint64_t gen)
{
	if (s == 0 || msg_id == 0u || s->lanes == 0 || smr_ipc_no_dev(s) == 0u) return 0u;
	if ((kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS) != (gen != 0u)) return 0u;
	if (s->row_count != 0u && s->token_ids == 0) return 0u;
	if (s->model_extension_bytes != 0u && s->model_extension == 0) return 0u;
	return (s->cache_block_identity_count != 0u) == (s->cache_block_identities != 0) ? 1u : 0u;
}

SparkStatus smr_ipc_encode_span(
	const SparkModelServingSubmission *s,
	uint64_t msg_id,
	uint32_t kind,
	uint64_t gen,
	const SmrIpcOutBuf *dst)
{
	SparkModelResidentIpcSubmit *w;
	uint8_t *b;
	uint32_t msg_bytes, off, csz;
	SparkStatus st;
	if (dst->buf == 0 || dst->out_bytes == 0 ||
		ipc_span_sub_ok(s, msg_id, kind, gen) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	st = smr_ipc_calc_span_sz(s->lane_count, s->row_count,
		s->cache_block_identity_count, s->model_extension_bytes, &msg_bytes);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (dst->cap < msg_bytes) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	w = (SparkModelResidentIpcSubmit *)dst->buf;
	b = (uint8_t *)dst->buf;
	off = ipc_prep_sub_hdr(w, s, kind, msg_bytes, msg_id);
	w->client_generation = gen;
	csz = s->cache_block_identity_count * (uint32_t)sizeof(SparkModelServingCacheIdentity);
	w->cache_block_identities_offset = smr_ipc_copy_slice(b, &off, s->cache_block_identities, csz);
	w->row_lane_indices_offset = off;
	if (ipc_lane_spans(s, (uint32_t *)(b + off)) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	off += s->lane_count * (uint32_t)sizeof(uint32_t);
	w->token_ids_offset =
		smr_ipc_copy_slice(b, &off, s->token_ids, s->row_count * (uint32_t)sizeof(uint32_t));
	w->model_extension_offset =
		smr_ipc_copy_slice(b, &off, s->model_extension, s->model_extension_bytes);
	w->row_positions_offset = msg_bytes;
	w->row_sequence_ids_offset = msg_bytes;
	w->row_parent_rows_offset = msg_bytes;
	w->row_slots_offset = msg_bytes;
	*dst->out_bytes = msg_bytes;
	return SPARK_STATUS_OK;
}

static uint32_t ipc_span_offs_ok(
	const SparkModelResidentIpcSubmit *w, uint32_t msg_bytes)
{
	uint32_t id_off =
		SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES + w->lane_count * SPARK_MODEL_SERVING_LANE_BYTES;
	uint32_t lr_off =
		id_off + w->cache_block_identity_count * (uint32_t)sizeof(SparkModelServingCacheIdentity);
	uint32_t tid_off = lr_off + w->lane_count * (uint32_t)sizeof(uint32_t);
	uint32_t ext_off = tid_off + w->row_count * (uint32_t)sizeof(uint32_t);
	if (w->lanes_offset != SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES) return 0u;
	if (w->cache_block_identities_offset != id_off || w->row_lane_indices_offset != lr_off) {
		return 0u;
	}
	if (w->token_ids_offset != tid_off || w->model_extension_offset != ext_off) return 0u;
	if (w->row_positions_offset != msg_bytes || w->row_sequence_ids_offset != msg_bytes) return 0u;
	return (w->row_parent_rows_offset == msg_bytes && w->row_slots_offset == msg_bytes) ? 1u : 0u;
}

static uint32_t ipc_span_flags_ok(const SparkModelResidentIpcSubmit *w)
{
	uint32_t is_cont = w->header.kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS ? 1u : 0u;
	uint32_t has_gen = w->client_generation != 0u ? 1u : 0u;
	if (w->token_count != w->row_count || w->reserved != 0u) return 0u;
	if (w->tree_row_count != 0u || (w->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u) {
		return 0u;
	}
	return is_cont == has_gen ? 1u : 0u;
}

static SparkStatus ipc_check_span_layout(
	const SparkModelResidentIpcSubmit *w, uint32_t msg_bytes, uint32_t *exp_bytes_out)
{
	const uint32_t *lane_rows;
	uint64_t rows = 0u;
	uint32_t span_bytes, i;
	SparkStatus st = SparkModelResidentIpcValidateHeader(
		&w->header, msg_bytes, w->header.kind, SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	if (st == SPARK_STATUS_OK) {
		st = smr_ipc_calc_span_sz(w->lane_count, w->row_count,
			w->cache_block_identity_count, w->model_extension_bytes, &span_bytes);
	}
	if (st == SPARK_STATUS_OK) {
		st = SparkModelResidentIpcCalculateSubmitBytes(w->lane_count, w->row_count,
			w->cache_block_identity_count, w->model_extension_bytes, 0u, exp_bytes_out);
	}
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (span_bytes != msg_bytes || ipc_span_flags_ok(w) == 0u ||
		ipc_span_offs_ok(w, msg_bytes) == 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	lane_rows = (const uint32_t *)((const uint8_t *)w + w->row_lane_indices_offset);
	for (i = 0u; i < w->lane_count; i++) rows += lane_rows[i];
	if (rows != w->row_count) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

static void ipc_fill_span_lane_rows(
	const SparkModelServingLane *lanes,
	const uint32_t *lane_rows,
	uint32_t lane_cnt,
	uint8_t *dst,
	const SparkModelResidentIpcSubmit *exp)
{
	uint32_t *rlanes = (uint32_t *)(dst + exp->row_lane_indices_offset);
	uint64_t *rpos = (uint64_t *)(dst + exp->row_positions_offset);
	uint64_t *rseq = (uint64_t *)(dst + exp->row_sequence_ids_offset);
	uint32_t row = 0u, ln, step;
	for (ln = 0u; ln < lane_cnt; ln++) {
		for (step = 0u; step < lane_rows[ln]; step++, row++) {
			rlanes[row] = ln;
			rpos[row] = lanes[ln].sequence_position + step;
			rseq[row] = lanes[ln].sequence_id;
		}
	}
}

static void ipc_expand_span_payload(
	const SparkModelResidentIpcSubmit *w,
	const uint8_t *src,
	SparkModelResidentIpcSubmit *exp,
	uint8_t *dst)
{
	uint32_t off = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	const SparkModelServingLane *lanes;
	const uint32_t *lane_rows = (const uint32_t *)(src + w->row_lane_indices_offset);
	exp->lanes_offset = smr_ipc_copy_slice(
		dst, &off, src + w->lanes_offset, w->lane_count * SPARK_MODEL_SERVING_LANE_BYTES);
	lanes = (const SparkModelServingLane *)(dst + exp->lanes_offset);
	exp->token_ids_offset = smr_ipc_copy_slice(
		dst, &off, src + w->token_ids_offset, w->row_count * (uint32_t)sizeof(uint32_t));
	exp->row_lane_indices_offset = off;
	off += w->row_count * (uint32_t)sizeof(uint32_t);
	exp->row_positions_offset = off;
	off += w->row_count * (uint32_t)sizeof(uint64_t);
	exp->row_sequence_ids_offset = off;
	off += w->row_count * (uint32_t)sizeof(uint64_t);
	exp->row_parent_rows_offset = off;
	exp->row_slots_offset = off;
	exp->cache_block_identities_offset = smr_ipc_copy_slice(
		dst, &off, src + w->cache_block_identities_offset,
		w->cache_block_identity_count * (uint32_t)sizeof(SparkModelServingCacheIdentity));
	exp->model_extension_offset = smr_ipc_copy_slice(
		dst, &off, src + w->model_extension_offset, w->model_extension_bytes);
	ipc_fill_span_lane_rows(lanes, lane_rows, w->lane_count, dst, exp);
}

SparkStatus smr_ipc_expand_spans(const SmrIpcMsgView *msg, const SmrIpcOutBuf *dst)
{
	const SparkModelResidentIpcSubmit *w;
	SparkModelResidentIpcSubmit *exp;
	uint32_t exp_bytes;
	SparkStatus st;
	if (msg->buf == 0 || dst->buf == 0 || dst->out_bytes == 0 ||
		msg->bytes < SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	w = (const SparkModelResidentIpcSubmit *)msg->buf;
	if (w->header.kind != SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE_SPANS &&
		w->header.kind != SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	st = ipc_check_span_layout(w, msg->bytes, &exp_bytes);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (dst->cap < exp_bytes) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memcpy(dst->buf, w, SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	exp = (SparkModelResidentIpcSubmit *)dst->buf;
	exp->header.kind = w->header.kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE_SPANS ?
		SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE : SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE;
	exp->header.message_bytes = exp_bytes;
	ipc_expand_span_payload(w, (const uint8_t *)msg->buf, exp, (uint8_t *)dst->buf);
	*dst->out_bytes = exp_bytes;
	return SPARK_STATUS_OK;
}

static uint32_t ipc_sub_offs_ok(const SparkModelResidentIpcSubmit *w)
{
	uint32_t off = SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES;
	if (w->lanes_offset != off) return 0u;
	off += w->lane_count * SPARK_MODEL_SERVING_LANE_BYTES;
	if (w->token_ids_offset != off) return 0u;
	off += w->row_count * (uint32_t)sizeof(uint32_t);
	if (w->row_lane_indices_offset != off) return 0u;
	off += w->row_count * (uint32_t)sizeof(uint32_t);
	if (w->row_positions_offset != off) return 0u;
	off += w->row_count * (uint32_t)sizeof(uint64_t);
	if (w->row_sequence_ids_offset != off) return 0u;
	off += w->row_count * (uint32_t)sizeof(uint64_t);
	if (w->row_parent_rows_offset != off) return 0u;
	off += w->tree_row_count * (uint32_t)sizeof(uint32_t);
	if (w->row_slots_offset != off) return 0u;
	off += w->tree_row_count * (uint32_t)sizeof(uint32_t);
	if (w->cache_block_identities_offset != off) return 0u;
	off += w->cache_block_identity_count * (uint32_t)sizeof(SparkModelServingCacheIdentity);
	return w->model_extension_offset == off ? 1u : 0u;
}

static SparkStatus ipc_check_sub_layout(
	const SparkModelResidentIpcSubmit *w, uint32_t msg_bytes)
{
	uint32_t expected, is_tree;
	SparkStatus st = SparkModelResidentIpcCalculateSubmitBytes(
		w->lane_count, w->row_count, w->cache_block_identity_count,
		w->model_extension_bytes, w->tree_row_count, &expected);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	is_tree = (w->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u ? 1u : 0u;
	if (expected != msg_bytes || w->token_count != w->row_count || w->reserved != 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (((w->header.kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE) !=
		 (w->client_generation != 0u)) || ((w->tree_row_count != 0u) != (is_tree != 0u))) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if ((w->tree_row_count != 0u && w->tree_row_count != w->row_count) ||
		ipc_sub_offs_ok(w) == 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static void ipc_fill_decoded_sub(
	SparkModelServingSubmission *out,
	const SparkModelResidentIpcSubmit *w,
	const uint8_t *b)
{
	memset(out, 0, sizeof(*out));
	out->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	out->descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	out->work_kind = w->work_kind;
	out->flags = w->flags;
	out->submission_id = w->submission_id;
	out->request_id = w->request_id;
	out->sequence_id = w->sequence_id;
	out->sequence_position = w->sequence_position;
	out->deadline_time_ns =
		w->deadline_remaining_ns != 0u ? SparkMonotonicNs() + w->deadline_remaining_ns : 0u;
	out->control_generation = w->control_generation;
	out->transaction_id = w->transaction_id;
	out->dispatch_generation = w->dispatch_generation;
	out->request_generation = w->request_generation;
	out->step_generation = w->step_generation;
	out->priority = w->priority;
	out->active_sequence_count = w->active_sequence_count;
	out->new_token_count = w->new_token_count;
	out->lane_count = w->lane_count;
	out->row_count = w->row_count;
	out->token_count = w->token_count;
	out->tokens_per_sequence = w->tokens_per_sequence;
	out->model_extension_kind = w->model_extension_kind;
	out->model_extension_bytes = w->model_extension_bytes;
	out->cache_block_identity_count = w->cache_block_identity_count;
	out->residency = w->residency;
	out->lanes = (const SparkModelServingLane *)(b + w->lanes_offset);
	out->token_ids = (const uint32_t *)(b + w->token_ids_offset);
	out->row_lane_indices = (const uint32_t *)(b + w->row_lane_indices_offset);
	out->row_positions = (const uint64_t *)(b + w->row_positions_offset);
	out->row_sequence_ids = (const uint64_t *)(b + w->row_sequence_ids_offset);
	out->row_parent_rows =
		w->tree_row_count != 0u ? (const uint32_t *)(b + w->row_parent_rows_offset) : 0;
	out->row_slots =
		w->tree_row_count != 0u ? (const uint32_t *)(b + w->row_slots_offset) : 0;
	out->cache_block_identities = w->cache_block_identity_count != 0u ?
		(const SparkModelServingCacheIdentity *)(b + w->cache_block_identities_offset) : 0;
	out->model_extension = w->model_extension_bytes != 0u ? b + w->model_extension_offset : 0;
}

SparkStatus smr_ipc_decode_sub(const SmrIpcMsgView *msg, SparkModelServingSubmission *out)
{
	const SparkModelResidentIpcSubmit *w;
	SparkStatus st;
	if (msg->buf == 0 || out == 0 || msg->bytes < SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	w = (const SparkModelResidentIpcSubmit *)msg->buf;
	if (w->header.kind != SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE &&
		w->header.kind != SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	st = SparkModelResidentIpcValidateHeader(
		&w->header, msg->bytes, w->header.kind, SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	if (st == SPARK_STATUS_OK) st = ipc_check_sub_layout(w, msg->bytes);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	ipc_fill_decoded_sub(out, w, (const uint8_t *)msg->buf);
	return SPARK_STATUS_OK;
}

static uint32_t ipc_lp_off(uint32_t tok_cnt, uint32_t ext_bytes)
{
	uint32_t off = SPARK_MODEL_RESIDENT_IPC_COMPLETION_BYTES +
		tok_cnt * (uint32_t)sizeof(uint32_t) + ext_bytes;
	return (off + 3u) & ~3u;
}

static uint32_t ipc_lp_ok(uint32_t tok_cnt, uint32_t stride, uint32_t entries)
{
	if (stride > SPARK_SAMPLING_MAX_LOGPROBS) return 0u;
	if (entries > SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES) return 0u;
	return (uint64_t)tok_cnt * stride == entries ? 1u : 0u;
}

SparkStatus smr_ipc_calc_comp_sz(
	uint32_t tok_cnt, uint32_t ext_sz, uint32_t lp_cnt, uint32_t *out_sz)
{
	uint32_t total;
	SparkStatus st;
	if (out_sz == 0 || tok_cnt > SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (ext_sz > SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES ||
		lp_cnt > SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	total = ipc_lp_off(tok_cnt, ext_sz);
	st = smr_ipc_add_bytes(&total, lp_cnt, sizeof(SparkSamplingLogprob));
	if (st == SPARK_STATUS_OK) *out_sz = total;
	SPARK_RETURN(st);
}

static void ipc_fill_comp_wire(
	SparkModelResidentIpcCompletion *w, const SparkModelServingCompletion *c)
{
	w->status = c->status;
	w->completion_flags = c->completion_flags;
	w->submission_id = c->submission_id;
	w->request_id = c->request_id;
	w->sequence_id = c->sequence_id;
	w->sequence_position = c->sequence_position;
	w->control_generation = c->control_generation;
	w->transaction_id = c->transaction_id;
	w->dispatch_generation = c->dispatch_generation;
	w->request_generation = c->request_generation;
	w->step_generation = c->step_generation;
	w->residency = c->residency;
	w->accepted_token_count = c->accepted_token_count;
	w->token_count = c->token_count;
	w->tokens_per_sequence = c->tokens_per_sequence;
	w->model_extension_kind = c->model_extension_kind;
	w->model_extension_bytes = c->model_extension_bytes;
	w->token_ids_offset = SPARK_MODEL_RESIDENT_IPC_COMPLETION_BYTES;
	w->model_extension_offset =
		w->token_ids_offset + (c->token_count * (uint32_t)sizeof(uint32_t));
	w->logprob_stride = c->logprob_stride;
	w->logprob_entry_count = c->logprob_entry_count;
	w->logprobs_offset = ipc_lp_off(c->token_count, c->model_extension_bytes);
	w->queue_delay_ns = c->queue_delay_ns;
	w->service_time_ns = c->service_time_ns;
	w->device_memcpy_bytes = c->device_memcpy_bytes;
	w->host_staging_bytes = c->host_staging_bytes;
}

static void ipc_copy_comp_payload(
	uint8_t *b,
	const SparkModelResidentIpcCompletion *w,
	const SparkModelServingCompletion *c)
{
	uint32_t ext_end = w->model_extension_offset + c->model_extension_bytes;
	if (c->token_count != 0u) {
		memcpy(b + w->token_ids_offset, c->token_ids, c->token_count * sizeof(uint32_t));
	}
	if (c->model_extension_bytes != 0u) {
		memcpy(b + w->model_extension_offset, c->model_extension, c->model_extension_bytes);
	}
	if (w->logprobs_offset > ext_end) {
		memset(b + ext_end, 0, w->logprobs_offset - ext_end);
	}
	if (c->logprob_entry_count != 0u) {
		memcpy(b + w->logprobs_offset, c->logprobs,
			(size_t)c->logprob_entry_count * sizeof(SparkSamplingLogprob));
	}
}

SparkStatus smr_ipc_encode_comp(
	const SparkModelServingCompletion *c, uint64_t msg_id, const SmrIpcOutBuf *dst)
{
	SparkModelResidentIpcCompletion *w;
	uint32_t msg_bytes;
	SparkStatus st;
	if (c == 0 || msg_id == 0u || dst->buf == 0 || dst->out_bytes == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (c->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		c->descriptor_bytes != SPARK_MODEL_SERVING_COMPLETION_BYTES ||
		ipc_lp_ok(c->token_count, c->logprob_stride, c->logprob_entry_count) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	st = smr_ipc_calc_comp_sz(
		c->token_count, c->model_extension_bytes, c->logprob_entry_count, &msg_bytes);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (dst->cap < msg_bytes) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(dst->buf, 0, SPARK_MODEL_RESIDENT_IPC_COMPLETION_BYTES);
	w = (SparkModelResidentIpcCompletion *)dst->buf;
	smr_ipc_init_hdr(&w->header, SPARK_MODEL_RESIDENT_IPC_KIND_COMPLETION,
		SPARK_MODEL_RESIDENT_IPC_COMPLETION_BYTES, msg_bytes, msg_id);
	ipc_fill_comp_wire(w, c);
	ipc_copy_comp_payload((uint8_t *)dst->buf, w, c);
	*dst->out_bytes = msg_bytes;
	return SPARK_STATUS_OK;
}

static SparkStatus ipc_check_comp(const void *buf, uint32_t msg_bytes)
{
	const SparkModelResidentIpcCompletion *w;
	uint32_t expected, ext_off;
	SparkStatus st;
	if (buf == 0 || msg_bytes < SPARK_MODEL_RESIDENT_IPC_COMPLETION_BYTES) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	w = (const SparkModelResidentIpcCompletion *)buf;
	st = SparkModelResidentIpcValidateHeader(&w->header, msg_bytes,
		SPARK_MODEL_RESIDENT_IPC_KIND_COMPLETION, SPARK_MODEL_RESIDENT_IPC_COMPLETION_BYTES);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (ipc_lp_ok(w->token_count, w->logprob_stride, w->logprob_entry_count) == 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	st = smr_ipc_calc_comp_sz(
		w->token_count, w->model_extension_bytes, w->logprob_entry_count, &expected);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	ext_off = w->token_ids_offset + (w->token_count * (uint32_t)sizeof(uint32_t));
	if (expected != msg_bytes ||
		w->token_ids_offset != SPARK_MODEL_RESIDENT_IPC_COMPLETION_BYTES) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (w->model_extension_offset != ext_off ||
		w->logprobs_offset != ipc_lp_off(w->token_count, w->model_extension_bytes) ||
		w->reserved != 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static void ipc_fill_comp_out(const void *buf, SparkModelServingCompletion *out)
{
	const SparkModelResidentIpcCompletion *w = (const SparkModelResidentIpcCompletion *)buf;
	const uint8_t *b = (const uint8_t *)buf;
	out->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	out->descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES;
	out->status = w->status;
	out->completion_flags = w->completion_flags;
	out->submission_id = w->submission_id;
	out->request_id = w->request_id;
	out->sequence_id = w->sequence_id;
	out->sequence_position = w->sequence_position;
	out->control_generation = w->control_generation;
	out->transaction_id = w->transaction_id;
	out->dispatch_generation = w->dispatch_generation;
	out->request_generation = w->request_generation;
	out->step_generation = w->step_generation;
	out->residency = w->residency;
	out->accepted_token_count = w->accepted_token_count;
	out->token_count = w->token_count;
	out->tokens_per_sequence = w->tokens_per_sequence;
	out->model_extension_kind = w->model_extension_kind;
	out->model_extension_bytes = w->model_extension_bytes;
	out->queue_delay_ns = w->queue_delay_ns;
	out->service_time_ns = w->service_time_ns;
	out->device_memcpy_bytes = w->device_memcpy_bytes;
	out->host_staging_bytes = w->host_staging_bytes;
	if (w->token_count != 0u) {
		memcpy(out->token_ids, b + w->token_ids_offset, w->token_count * sizeof(uint32_t));
	}
	if (w->model_extension_bytes != 0u) {
		memcpy(out->model_extension, b + w->model_extension_offset, w->model_extension_bytes);
	}
	out->logprob_stride = w->logprob_stride;
	out->logprob_entry_count = w->logprob_entry_count;
	if (w->logprob_entry_count != 0u) {
		memcpy(out->logprobs, b + w->logprobs_offset,
			(size_t)w->logprob_entry_count * sizeof(SparkSamplingLogprob));
	}
}

SparkStatus smr_ipc_decode_comp(
	const SmrIpcMsgView *msg, SparkModelServingCompletion *out, uint32_t replace_mode)
{
	SparkStatus st;
	if (out == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	st = ipc_check_comp(msg->buf, msg->bytes);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (replace_mode != 0u) {
		SparkModelServingCompletionReset(out);
	} else {
		memset(out, 0, sizeof(*out));
	}
	ipc_fill_comp_out(msg->buf, out);
	return SPARK_STATUS_OK;
}

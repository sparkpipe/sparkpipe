#ifndef MODEL_RESIDENT_IPC_HELPERS_H
#define MODEL_RESIDENT_IPC_HELPERS_H
static uint32_t smr_ipc_no_dev(const SparkModelServingSubmission *s) {
	if (s->hidden_input_address != 0 || s->hidden_input_bytes != 0u) return 0u;
	if (s->boundary_sideband_input_address != 0 || s->boundary_sideband_input_bytes != 0u) return 0u;
	if (s->hidden_output_address != 0 || s->hidden_output_bytes != 0u) return 0u;
	if (s->boundary_sideband_output_address != 0 || s->boundary_sideband_output_bytes != 0u) return 0u;
	return 1u;
}
static uint32_t smr_ipc_arrays_ok(const SparkModelServingSubmission *s) {
	uint32_t is_tree = (s->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u ? 1u : 0u;
	if (s->row_count != 0u) {
		if (s->token_ids == 0 || s->row_lane_indices == 0) return 0u;
		if (s->row_positions == 0 || s->row_sequence_ids == 0) return 0u;
	}
	if (s->model_extension_bytes != 0u && s->model_extension == 0) return 0u;
	if ((s->cache_block_identity_count != 0u) != (s->cache_block_identities != 0)) return 0u;
	if ((is_tree != 0u) != (s->row_parent_rows != 0)) return 0u;
	return (is_tree != 0u) == (s->row_slots != 0) ? 1u : 0u;
}
static uint32_t smr_ipc_valid_sub(
	const SparkModelServingSubmission *s, uint64_t id, uint32_t kind, uint64_t gen) {
	if (s == 0 || id == 0u || s->lanes == 0) return 0u;
	if (kind != SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE && kind != SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE) return 0u;
	if ((kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE) != (gen != 0u)) return 0u;
	if (smr_ipc_no_dev(s) == 0u) return 0u;
	return smr_ipc_arrays_ok(s);
}
static uint32_t smr_ipc_copy(uint8_t *b, uint32_t *off, const void *src, uint32_t sz) {
	uint32_t start = *off;
	if (sz != 0u) memcpy(b + start, src, sz);
	*off = start + sz;
	return start;
}
static void smr_ipc_write_payload(
	SparkModelResidentIpcSubmit *w, const SparkModelServingSubmission *s, uint8_t *b, uint32_t off) {
	uint32_t r32 = s->row_count * (uint32_t)sizeof(uint32_t);
	uint32_t r64 = s->row_count * (uint32_t)sizeof(uint64_t);
	uint32_t t32 = w->tree_row_count * (uint32_t)sizeof(uint32_t);
	uint32_t csz = s->cache_block_identity_count * (uint32_t)sizeof(SparkModelServingCacheIdentity);
	w->token_ids_offset = smr_ipc_copy(b, &off, s->token_ids, r32);
	w->row_lane_indices_offset = smr_ipc_copy(b, &off, s->row_lane_indices, r32);
	w->row_positions_offset = smr_ipc_copy(b, &off, s->row_positions, r64);
	w->row_sequence_ids_offset = smr_ipc_copy(b, &off, s->row_sequence_ids, r64);
	w->row_parent_rows_offset = smr_ipc_copy(b, &off, s->row_parent_rows, t32);
	w->row_slots_offset = smr_ipc_copy(b, &off, s->row_slots, t32);
	w->cache_block_identities_offset = smr_ipc_copy(b, &off, s->cache_block_identities, csz);
	w->model_extension_offset = smr_ipc_copy(b, &off, s->model_extension, s->model_extension_bytes);
}
static uint32_t ipc_ack_matches_limits(
	const SparkModelResidentIpcHelloAck *a, const SparkModelServingRuntimeLimits *r) {
	if (a->max_inflight_submission_count != r->max_inflight_submission_count) return 0u;
	if (a->max_active_sequence_count != r->max_active_sequence_count) return 0u;
	if (a->max_input_row_count != r->max_input_row_count) return 0u;
	if (a->resident_sequence_capacity != r->resident_sequence_capacity) return 0u;
	if (a->kv_logical_page_capacity != r->kv_logical_page_capacity) return 0u;
	if (a->kv_physical_page_capacity != r->kv_physical_page_capacity) return 0u;
	return a->output_vocabulary == r->output_vocabulary;
}
static uint32_t ipc_ack_matches_desc(
	const SparkModelResidentIpcHelloAck *a, const SparkModelServingAdapterDescriptor *d, uint32_t stage) {
	uint32_t in_kind = stage ? d->boundary_sideband_kinds[stage - 1u] : 0u;
	uint32_t in_bytes = stage ? d->boundary_sideband_bytes_per_sequence[stage - 1u] : 0u;
	uint32_t out_kind = stage + 1u < d->stage_count ? d->boundary_sideband_kinds[stage] : 0u;
	uint32_t out_bytes = stage + 1u < d->stage_count ? d->boundary_sideband_bytes_per_sequence[stage] : 0u;
	if (a->adapter_capability_flags != d->capability_flags || a->boundary_format != d->boundary_format) return 0u;
	if (a->boundary_element_count != d->boundary_element_count) return 0u;
	if (a->boundary_element_bytes != d->boundary_element_bytes) return 0u;
	if (a->linear_weight_codec != d->linear_weight_codec || a->expert_weight_codec != d->expert_weight_codec)
		return 0u;
	if (a->kv_cache_codec != d->kv_cache_codec) return 0u;
	if (a->input_sideband_kind != in_kind || a->input_sideband_bytes_per_sequence != in_bytes) return 0u;
	if (a->output_sideband_kind != out_kind || a->output_sideband_bytes_per_sequence != out_bytes) return 0u;
	return ipc_match_desc_texts(a->adapter_id, a->model_id, a->model_revision, a->artifact_sha256, d);
}
static void ipc_fill_expanded_span_rows(const SparkModelServingLane *lanes,
	const uint32_t *lane_rows, uint32_t lane_count, uint8_t *bytes, const SparkModelResidentIpcSubmit *exp) {
	uint32_t *row_lanes = (uint32_t *)(bytes + exp->row_lane_indices_offset);
	uint64_t *row_pos = (uint64_t *)(bytes + exp->row_positions_offset);
	uint64_t *row_seq = (uint64_t *)(bytes + exp->row_sequence_ids_offset);
	uint32_t lane, step, row = 0u;
	for (lane = 0u; lane < lane_count; lane++) {
		for (step = 0u; step < lane_rows[lane]; step++) {
			row_lanes[row] = lane;
			row_pos[row] = lanes[lane].sequence_position + (uint64_t)step;
			row_seq[row] = lanes[lane].sequence_id;
			row++;
		}
	}
}
static void ipc_decode_submission_fields(SparkModelServingSubmission *out,
	const SparkModelResidentIpcSubmit *w, const uint8_t *b) {
	memset(out, 0, sizeof(*out));
	out->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	out->descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	out->work_kind = w->work_kind;
	out->flags = w->flags;
	out->submission_id = w->submission_id;
	out->request_id = w->request_id;
	out->sequence_id = w->sequence_id;
	out->sequence_position = w->sequence_position;
	out->deadline_time_ns = w->deadline_remaining_ns ? SparkMonotonicNs() + w->deadline_remaining_ns : 0u;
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
	out->row_parent_rows = w->tree_row_count ? (const uint32_t *)(b + w->row_parent_rows_offset) : 0;
	out->row_slots = w->tree_row_count ? (const uint32_t *)(b + w->row_slots_offset) : 0;
	out->cache_block_identities = w->cache_block_identity_count
		? (const SparkModelServingCacheIdentity *)(b + w->cache_block_identities_offset) : 0;
	out->model_extension = w->model_extension_bytes ? b + w->model_extension_offset : 0;
}
static void ipc_fill_completion_wire(SparkModelResidentIpcCompletion *w,
	const SparkModelServingCompletion *c) {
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
	w->model_extension_offset = w->token_ids_offset + (c->token_count * 4u);
	w->logprob_stride = c->logprob_stride;
	w->logprob_entry_count = c->logprob_entry_count;
	w->logprobs_offset = ((w->model_extension_offset + c->model_extension_bytes + 7u) & ~7u);
	w->queue_delay_ns = c->queue_delay_ns;
	w->service_time_ns = c->service_time_ns;
	w->device_memcpy_bytes = c->device_memcpy_bytes;
	w->host_staging_bytes = c->host_staging_bytes;
}
#endif

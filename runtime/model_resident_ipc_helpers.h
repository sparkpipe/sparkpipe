#ifndef MODEL_RESIDENT_IPC_HELPERS_H
#define MODEL_RESIDENT_IPC_HELPERS_H

static uint32_t smr_ipc_no_dev(const SparkModelServingSubmission *s)
{
	if (s->hidden_input_address != 0 || s->hidden_input_bytes != 0u) return 0u;
	if (s->boundary_sideband_input_address != 0 || s->boundary_sideband_input_bytes != 0u) return 0u;
	if (s->hidden_output_address != 0 || s->hidden_output_bytes != 0u) return 0u;
	if (s->boundary_sideband_output_address != 0 || s->boundary_sideband_output_bytes != 0u) return 0u;
	return 1u;
}

static uint32_t smr_ipc_arrays_ok(const SparkModelServingSubmission *s)
{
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
	const SparkModelServingSubmission *s, uint64_t id, uint32_t kind, uint64_t gen)
{
	if (s == 0 || id == 0u || s->lanes == 0) return 0u;
	if (kind != SPARK_MODEL_RESIDENT_IPC_KIND_PREPARE && kind != SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE) return 0u;
	if ((kind == SPARK_MODEL_RESIDENT_IPC_KIND_CONTINUE) != (gen != 0u)) return 0u;
	if (smr_ipc_no_dev(s) == 0u) return 0u;
	return smr_ipc_arrays_ok(s);
}

static uint32_t smr_ipc_copy(uint8_t *b, uint32_t *off, const void *src, uint32_t sz)
{
	uint32_t start = *off;
	if (sz != 0u) memcpy(b + start, src, sz);
	*off = start + sz;
	return start;
}

static void smr_ipc_write_payload(
	SparkModelResidentIpcSubmit *w, const SparkModelServingSubmission *s, uint8_t *b, uint32_t off)
{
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

#endif

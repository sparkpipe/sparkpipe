#include "model_serving_adapter_checks.h"

#include <dlfcn.h>
#include <stddef.h>

_Static_assert(sizeof(SparkModelServingCacheIdentity) ==
	sizeof(SparkModelDriverCacheIdentity), "cache identity ABI mismatch");

static const SparkServingDescCheck g_smsa_desc_checks[] = {
	smsa_chk_abi, smsa_chk_caps, smsa_chk_hybrid, smsa_chk_boundary,
	smsa_chk_capacity, smsa_chk_spec, smsa_chk_chain, smsa_chk_cache_blk,
	smsa_chk_identity, smsa_chk_stage_tot, smsa_chk_req_cache,
};

SparkStatus SparkServingValDesc(const SparkModelServingAdapterDescriptor *descriptor)
{
	uint32_t i;
	uint32_t n = (uint32_t)(sizeof(g_smsa_desc_checks) / sizeof(g_smsa_desc_checks[0]));
	if (descriptor == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (i = 0u; i < n; i++) {
		SparkStatus st = g_smsa_desc_checks[i](descriptor);
		if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_chk_limit_bounds(
	const SparkModelServingAdapterDescriptor *d, const SparkModelServingRuntimeLimits *rl)
{
	if (rl->max_inflight_submission_count == 0u ||
		rl->max_inflight_submission_count > d->max_inflight_submission_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (rl->max_active_sequence_count == 0u ||
		rl->max_active_sequence_count > d->max_active_sequence_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (rl->max_input_row_count < rl->max_active_sequence_count ||
		rl->max_input_row_count > d->max_input_row_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (rl->resident_sequence_capacity < rl->max_active_sequence_count ||
		rl->resident_sequence_capacity > d->max_resident_sequence_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

SparkStatus SparkServingValLimits(
	const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingRuntimeLimits *runtime_limits)
{
	uint32_t i;
	SparkStatus st = SparkServingValDesc(descriptor);
	if (st != SPARK_STATUS_OK) return st;
	if (runtime_limits == 0) return SPARK_STATUS_INVALID_ARGUMENT;
	if (runtime_limits->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		runtime_limits->descriptor_bytes != SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES)
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	st = smsa_chk_limit_bounds(descriptor, runtime_limits);
	if (st != SPARK_STATUS_OK) return st;
	if (runtime_limits->kv_physical_page_capacity < runtime_limits->max_active_sequence_count ||
		runtime_limits->kv_logical_page_capacity < runtime_limits->resident_sequence_capacity)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (runtime_limits->kv_physical_page_capacity > runtime_limits->kv_logical_page_capacity ||
		runtime_limits->output_vocabulary == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (i = 0u; i < 3u; i++) {
		if (runtime_limits->reserved[i] != 0u) SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_missing_op(const SparkModelServingAdapterDescriptor *d, const char *op)
{
	fprintf(stderr, "serving adapter %s: missing required operation %s\n", d->adapter_id, op);
	SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

static SparkStatus smsa_chk_iface_ops(const SparkModelServingAdapterInterface *ai)
{
	const SparkModelServingAdapterDescriptor *d = ai->descriptor;
	if (ai->initialize == 0) return smsa_missing_op(d, "initialize");
	if (ai->destroy == 0) return smsa_missing_op(d, "destroy");
	if (ai->validate_submission == 0) return smsa_missing_op(d, "validate_submission");
	if (ai->submit == 0) return smsa_missing_op(d, "submit");
	if (ai->prefetch == 0) return smsa_missing_op(d, "prefetch");
	if (ai->resolve_prefetch == 0) return smsa_missing_op(d, "resolve_prefetch");
	if (ai->progress == 0) return smsa_missing_op(d, "progress");
	if (ai->quiesce == 0) return smsa_missing_op(d, "quiesce");
	if (ai->snapshot == 0) return smsa_missing_op(d, "snapshot");
	if (ai->reset == 0) return smsa_missing_op(d, "reset");
	return SPARK_STATUS_OK;
}

SparkStatus SparkServingValIface(
	const SparkModelServingAdapterInterface *adapter_interface, uint32_t required_capability_flags)
{
	SparkStatus st;
	if (adapter_interface == 0 ||
		(required_capability_flags & ~SPARK_MODEL_SERVING_ADAPTER_KNOWN_CAPABILITIES) != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (adapter_interface->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		adapter_interface->interface_bytes != SPARK_MODEL_SERVING_ADAPTER_INTERFACE_BYTES)
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	st = SparkServingValDesc(adapter_interface->descriptor);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if ((adapter_interface->descriptor->capability_flags & required_capability_flags) !=
		required_capability_flags)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return smsa_chk_iface_ops(adapter_interface);
}

static SparkStatus smsa_chk_last_hdr(const SparkModelServingSubmission *sub, const uint32_t *last_rows)
{
	if (sub == 0 || last_rows == 0 || sub->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		sub->descriptor_bytes != SPARK_MODEL_SERVING_SUBMISSION_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->work_kind != SPARK_MODEL_SERVING_WORK_KIND_PREFILL &&
		sub->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->active_sequence_count == 0u ||
		sub->active_sequence_count > SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->lane_count < sub->active_sequence_count ||
		sub->lane_count > SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->row_count < sub->active_sequence_count ||
		sub->row_count > SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->lanes == 0 || sub->row_lane_indices == 0 || sub->row_positions == 0 || sub->row_sequence_ids == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_init_last_lanes(const SparkModelServingSubmission *sub, uint32_t *last_rows)
{
	uint32_t lane;
	for (lane = 0u; lane < sub->lane_count; lane++) {
		uint32_t flg = sub->lanes[lane].flags;
		if ((flg & ~SPARK_MODEL_SERVING_LANE_KNOWN_FLAGS) != 0u ||
			(lane >= sub->active_sequence_count && flg != 0u))
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if (lane >= sub->active_sequence_count) continue;
		if (sub->lanes[lane].sequence_id == 0u || sub->lanes[lane].context_token_count == 0u)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		last_rows[lane] = UINT32_MAX;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_step_last_row(
	const SparkModelServingSubmission *sub, uint32_t row,
	uint8_t *seen, uint64_t *last_pos, uint32_t *last_rows)
{
	uint32_t lane = sub->row_lane_indices[row];
	if (lane >= sub->active_sequence_count || sub->row_sequence_ids[row] != sub->lanes[lane].sequence_id)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (seen[lane] == 0u && sub->row_positions[row] != sub->lanes[lane].sequence_position)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (seen[lane] != 0u &&
		(last_pos[lane] == UINT64_MAX || sub->row_positions[row] != last_pos[lane] + 1u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	seen[lane] = 1u;
	last_pos[lane] = sub->row_positions[row];
	last_rows[lane] = row;
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_find_last_rows(const SparkModelServingSubmission *sub, uint32_t *last_rows)
{
	uint8_t seen[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	uint64_t last_pos[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	uint32_t lane;
	uint32_t row;
	SparkStatus st = smsa_chk_last_hdr(sub, last_rows);
	if (st == SPARK_STATUS_OK) st = smsa_init_last_lanes(sub, last_rows);
	if (st != SPARK_STATUS_OK) return st;
	memset(seen, 0, sizeof(seen));
	for (row = 0u; row < sub->row_count; row++) {
		st = smsa_step_last_row(sub, row, seen, last_pos, last_rows);
		if (st != SPARK_STATUS_OK) return st;
	}
	for (lane = 0u; lane < sub->active_sequence_count; lane++) {
		if (seen[lane] == 0u || last_pos[lane] == UINT64_MAX ||
			last_pos[lane] + 1u != sub->lanes[lane].context_token_count)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static uint32_t smsa_fill_emit_rows(
	const SparkModelServingSubmission *sub, const uint32_t *last_rows,
	uint32_t *emit_rows, uint32_t *emit_lanes)
{
	uint32_t row;
	uint32_t count = 0u;
	for (row = 0u; row < sub->row_count; row++) {
		uint32_t lane = sub->row_lane_indices[row];
		if (last_rows[lane] == row &&
			(sub->lanes[lane].flags & SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN) != 0u) {
			emit_rows[count] = row;
			emit_lanes[count] = lane;
			count++;
		}
	}
	return count;
}

SparkStatus SparkServingSelectRows(
	const SparkModelServingSubmission *submission, uint32_t *emit_row_indices,
	uint32_t *emit_lane_indices, uint32_t emit_capacity, uint32_t *emit_count_out)
{
	uint32_t last_rows[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	uint32_t count = 0u;
	uint32_t lane;
	SparkStatus st;
	if (emit_count_out == 0 || ((emit_row_indices == 0) != (emit_lane_indices == 0)) ||
		(emit_row_indices == 0 && emit_capacity != 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*emit_count_out = 0u;
	st = smsa_find_last_rows(submission, last_rows);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	for (lane = 0u; lane < submission->active_sequence_count; lane++) {
		if ((submission->lanes[lane].flags & SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN) != 0u) count++;
	}
	if (emit_row_indices != 0) {
		if (count > emit_capacity) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		count = smsa_fill_emit_rows(submission, last_rows, emit_row_indices, emit_lane_indices);
	}
	*emit_count_out = count;
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_chk_lane_samp(
	const SparkModelServingAdapterDescriptor *d, const SparkModelServingSubmission *sub,
	uint32_t lane, uint32_t *stride_io)
{
	const SparkRowSampling *r = &sub->lanes[lane].sampling;
	if (SparkSamplingRuleValid(r) == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (SparkSamplingRuleNeedsDistribution(r) != 0u &&
		(lane >= sub->active_sequence_count || SparkModelServingWorkKindUsesRows(sub->work_kind) == 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (r->inverse_temperature != 0.0f &&
		(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING) == 0u)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if (SparkSamplingRuleTruncates(r) != 0u &&
		(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING_TRUNCATION) == 0u)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if (r->logprobs != 0u && (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_LOGPROBS) == 0u)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if (r->logprobs > *stride_io) *stride_io = r->logprobs;
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_val_sampling(
	const SparkModelServingAdapterDescriptor *d, const SparkModelServingSubmission *sub)
{
	uint32_t lane;
	uint32_t stride = 0u;
	uint64_t tps;
	for (lane = 0u; lane < sub->lane_count; lane++) {
		SparkStatus st = smsa_chk_lane_samp(d, sub, lane, &stride);
		if (st != SPARK_STATUS_OK) return st;
	}
	tps = sub->tokens_per_sequence > 1u ? sub->tokens_per_sequence : 1u;
	if (stride != 0u &&
		(uint64_t)sub->active_sequence_count * tps * stride > SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_val_tree_rows(
	const SparkModelServingAdapterDescriptor *d, const SparkModelServingSubmission *sub)
{
	SparkSpeculationTreeLayout layout;
	uint32_t row;
	if (sub->active_sequence_count != 1u || sub->row_count == 0u ||
		sub->row_count > SPARK_MODEL_SERVING_ADAPTER_MAX_TREE_ROW_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->tokens_per_sequence != sub->row_count || sub->row_parent_rows == 0 || sub->row_slots == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->lanes[0].sequence_position > UINT32_MAX / 2u ||
		sub->token_ids[0] != sub->lanes[0].input_token_id)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (row = 0u; row < sub->row_count; row++) {
		if (sub->row_lane_indices[row] != 0u || sub->token_ids[row] == SPARK_MODEL_SERVING_NO_TOKEN)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (SparkSpeculationTreeLayoutBuild(sub->row_parent_rows, sub->token_ids, sub->row_count,
			(uint32_t)sub->lanes[0].sequence_position, d->tree_slot_grain, &layout) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (SparkSpeculationTreeLayoutMatches(&layout, sub->row_positions, sub->row_slots, sub->row_count) !=
			SPARK_STATUS_OK || sub->lanes[0].context_token_count != layout.context)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (SparkModelServingVerifyPublishLane(sub) != UINT32_MAX)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_chk_vfy_row(
	const SparkModelServingSubmission *sub, uint32_t row, uint32_t *counts)
{
	uint32_t lane = sub->row_lane_indices[row];
	if (lane >= sub->active_sequence_count || counts[lane] >= sub->tokens_per_sequence)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->row_positions[row] != sub->lanes[lane].sequence_position + counts[lane] ||
		sub->token_ids[row] == SPARK_MODEL_SERVING_NO_TOKEN)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (counts[lane] == 0u && sub->token_ids[row] != sub->lanes[lane].input_token_id)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	counts[lane]++;
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_val_verify_rows(const SparkModelServingSubmission *sub)
{
	uint32_t counts[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	uint32_t lane;
	uint32_t row;
	uint32_t pub_lane;
	memset(counts, 0, sizeof(counts));
	for (lane = 0u; lane < sub->active_sequence_count && lane < sub->row_count; lane++) {
		if (sub->row_lane_indices[lane] != lane) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	for (row = 0u; row < sub->row_count; row++) {
		SparkStatus st = smsa_chk_vfy_row(sub, row, counts);
		if (st != SPARK_STATUS_OK) return st;
	}
	for (lane = 0u; lane < sub->active_sequence_count; lane++) {
		if (counts[lane] == 0u ||
			sub->lanes[lane].context_token_count != sub->lanes[lane].sequence_position + counts[lane])
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	pub_lane = SparkModelServingVerifyPublishLane(sub);
	if (pub_lane != UINT32_MAX) {
		fprintf(stderr,
			"serving adapter: verify submission %llu refused: lane %u publishes cache blocks, and a verify "
			"frame's rows past the accepted ones are not part of the sequence\n",
			(unsigned long long)sub->submission_id, pub_lane);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_val_verify_flg(
	const SparkModelServingAdapterDescriptor *d, const SparkModelServingSubmission *sub,
	uint32_t *verify_out, uint32_t *tree_out)
{
	uint32_t verify = (sub->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u;
	uint32_t tree = (sub->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u;
	*verify_out = verify;
	*tree_out = tree;
	if (verify != 0u) {
		if (sub->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ((d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY) == 0u ||
			sub->tokens_per_sequence > d->max_speculative_token_count + 1u)
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		if (sub->row_count > d->max_verify_row_count)
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if ((tree != 0u && verify == 0u) || (tree != 0u) != (sub->row_parent_rows != 0) ||
		(tree != 0u) != (sub->row_slots != 0))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (tree != 0u && (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_TREE_VERIFY) == 0u)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_chk_sub_tps(
	const SparkModelServingAdapterDescriptor *d, const SparkModelServingSubmission *sub, uint32_t verify)
{
	uint32_t max_tps;
	if (SparkModelServingWorkKindUsesRows(sub->work_kind) == 0u) {
		if (sub->tokens_per_sequence != 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		return SPARK_STATUS_OK;
	}
	max_tps = verify != 0u
		? SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE
		: SPARK_MODEL_SERVING_ADAPTER_MAX_TOKENS_PER_SEQUENCE;
	if (sub->tokens_per_sequence == 0u || sub->tokens_per_sequence > max_tps)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && sub->tokens_per_sequence != 1u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (verify == 0u && sub->tokens_per_sequence > 1u &&
		(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_RESIDENT_DECODE_CHAIN) == 0u)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_chk_sub_io(
	const SparkModelServingAdapterDescriptor *d, const SparkModelServingSubmission *sub, uint32_t verify)
{
	uint64_t total_out = (uint64_t)sub->active_sequence_count * sub->tokens_per_sequence;
	uint32_t out_cap = verify != 0u
		? SparkModelServingAdapterCompletionTokenCapacity(d) : d->max_output_token_count;
	SparkStatus st = smsa_chk_sub_tps(d, sub, verify);
	if (st != SPARK_STATUS_OK) return st;
	if (total_out > out_cap) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ((sub->hidden_input_address != 0) != (sub->hidden_input_bytes != 0u) ||
		(sub->boundary_sideband_input_address != 0) != (sub->boundary_sideband_input_bytes != 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((sub->hidden_output_address != 0) != (sub->hidden_output_bytes != 0u) ||
		(sub->boundary_sideband_output_address != 0) != (sub->boundary_sideband_output_bytes != 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_chk_sub_ids(const SparkModelServingSubmission *sub)
{
	if ((sub->flags & ~SPARK_MODEL_SERVING_SUBMISSION_KNOWN_FLAGS) != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->submission_id == 0u || sub->control_generation == 0u || sub->transaction_id == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->dispatch_generation == 0u || sub->request_generation == 0u || sub->step_generation == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->work_kind < SPARK_MODEL_SERVING_WORK_KIND_PREFILL ||
		sub->work_kind > SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_chk_sub_hdr(
	const SparkModelServingAdapterDescriptor *d, const SparkModelServingSubmission *sub)
{
	SparkStatus st;
	if (sub == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		sub->descriptor_bytes != SPARK_MODEL_SERVING_SUBMISSION_BYTES)
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	st = smsa_chk_sub_ids(sub);
	if (st != SPARK_STATUS_OK) return st;
	if (sub->lane_count == 0u || sub->lane_count > d->max_active_sequence_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->active_sequence_count == 0u || sub->active_sequence_count > sub->lane_count || sub->lanes == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH &&
		(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH) == 0u)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if (sub->model_extension_bytes > SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES ||
		(sub->model_extension_bytes != 0u) != (sub->model_extension != 0) ||
		(sub->model_extension_bytes != 0u) != (sub->model_extension_kind != 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_chk_norow_sub(
	const SparkModelServingAdapterDescriptor *d, const SparkModelServingSubmission *sub)
{
	if (sub->row_count != 0u || sub->token_count != 0u || sub->new_token_count != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->hidden_input_address != 0 || sub->boundary_sideband_input_address != 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->hidden_output_address != 0 || sub->boundary_sideband_output_address != 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return smsa_val_rows(sub, 0u, d->max_resident_sequence_count, d->cache_block_token_count);
}

static SparkStatus smsa_chk_sub_rows(
	const SparkModelServingAdapterDescriptor *d, const SparkModelServingSubmission *sub,
	uint32_t verify, uint32_t tree)
{
	SparkStatus st;
	if (SparkModelServingWorkKindUsesRows(sub->work_kind) == 0u)
		return smsa_chk_norow_sub(d, sub);
	if (sub->row_count == 0u || sub->token_count != sub->row_count || sub->new_token_count != sub->row_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->token_count > d->max_input_row_count || sub->token_ids == 0 || sub->row_lane_indices == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->row_positions == 0 || sub->row_sequence_ids == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (verify != 0u) {
		st = tree != 0u ? smsa_val_tree_rows(d, sub) : smsa_val_verify_rows(sub);
		if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	}
	return smsa_val_rows(sub, 1u, d->max_resident_sequence_count, d->cache_block_token_count);
}

static SparkStatus smsa_val_sub_shape(
	const SparkModelServingAdapterDescriptor *d, const SparkModelServingSubmission *sub)
{
	uint32_t verify = 0u;
	uint32_t tree = 0u;
	SparkStatus st = smsa_chk_sub_hdr(d, sub);
	if (st == SPARK_STATUS_OK) st = smsa_val_verify_flg(d, sub, &verify, &tree);
	if (st == SPARK_STATUS_OK) st = smsa_val_sampling(d, sub);
	if (st == SPARK_STATUS_OK) st = smsa_chk_sub_io(d, sub, verify);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	return smsa_chk_sub_rows(d, sub, verify, tree);
}

SparkStatus SparkServingValSub(
	const SparkModelServingAdapterDescriptor *descriptor, const SparkModelServingSubmission *submission)
{
	SparkStatus st = SparkServingValDesc(descriptor);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	return smsa_val_sub_shape(descriptor, submission);
}

static SparkStatus smsa_val_run_cap(
	const SparkModelServingRuntimeLimits *rl, const SparkModelServingSubmission *sub)
{
	uint32_t lane;
	if (sub->lane_count > rl->max_active_sequence_count || sub->row_count > rl->max_input_row_count)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for (lane = 0u; lane < sub->active_sequence_count; lane++) {
		if (sub->lanes[lane].resident_sequence_slot >= rl->resident_sequence_capacity)
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkServingValRunSub(
	const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingRuntimeLimits *runtime_limits,
	const SparkModelServingSubmission *submission)
{
	SparkStatus st = SparkServingValLimits(descriptor, runtime_limits);
	if (st == SPARK_STATUS_OK) st = smsa_val_sub_shape(descriptor, submission);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	return smsa_val_run_cap(runtime_limits, submission);
}

SparkStatus SparkServingValPreSub(
	const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingRuntimeLimits *runtime_limits,
	const SparkModelServingSubmission *submission)
{
	SparkStatus st;
	if (descriptor == 0 || runtime_limits == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	st = smsa_val_sub_shape(descriptor, submission);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	return smsa_val_run_cap(runtime_limits, submission);
}

SparkStatus SparkServingPrepSub(
	const SparkModelServingAdapterInterface *adapter_interface,
	void *adapter_state, const SparkModelServingSubmission *submission)
{
	SparkStatus st;
	if (adapter_interface == 0 || adapter_interface->descriptor == 0 ||
		adapter_interface->validate_submission == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (adapter_state == 0 || submission == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	st = adapter_interface->validate_submission(adapter_state, submission);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (adapter_interface->prefetch == 0) SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	return adapter_interface->prefetch(adapter_state, submission, 1u);
}

SparkStatus SparkServingResolvePrefetch(
	const SparkModelServingAdapterInterface *adapter_interface,
	void *adapter_state, const SparkModelServingSubmission *submission, uint32_t resolution)
{
	SparkStatus st;
	if (adapter_interface == 0 || adapter_interface->descriptor == 0 || adapter_state == 0 || submission == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (resolution != SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT &&
		resolution != SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (adapter_interface->resolve_prefetch == 0) SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	st = adapter_interface->resolve_prefetch(adapter_state, submission, resolution);
	if (st == SPARK_STATUS_BUSY || st == SPARK_STATUS_PENDING)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SPARK_RETURN(st);
}

static void smsa_fill_drv_lane(
	const SparkModelServingSubmission *submission,
	const SparkModelServingLane *source, SparkModelDriverCacheLane *destination)
{
	memset(destination, 0, sizeof(*destination));
	destination->sequence_id = source->sequence_id;
	destination->sequence_position = source->sequence_position;
	destination->request_generation = source->request_generation;
	destination->step_generation = source->step_generation;
	destination->resident_sequence_slot = source->resident_sequence_slot;
	destination->context_token_count = source->context_token_count;
	if (submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE) {
		destination->flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_RELEASE;
		return;
	}
	destination->prefix_token_count = source->cache_prefix_token_count;
	destination->publish_token_count = source->cache_publish_token_count;
	memcpy(&destination->prefix_identity, &source->cache_prefix_identity, sizeof(destination->prefix_identity));
	memcpy(&destination->publish_identity, &source->cache_publish_identity, sizeof(destination->publish_identity));
	destination->block_identity_count = source->cache_block_identity_count;
	if (source->cache_block_identity_count != 0u) {
		destination->block_identities = (const SparkModelDriverCacheIdentity *)(const void *)(
			submission->cache_block_identities + source->cache_block_identity_first);
	}
	if ((source->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX) != 0u)
		destination->flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX;
	if ((source->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u)
		destination->flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH;
	if ((source->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS) != 0u)
		destination->flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS;
	if ((source->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED) != 0u)
		destination->flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STAGED;
	if ((submission->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u)
		destination->flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_VERIFY;
}

SparkStatus SparkServingBuildLanes(
	const SparkModelServingSubmission *submission, SparkModelDriverCacheLane *cache_lanes,
	uint32_t cache_lane_capacity, uint32_t *cache_lane_count_out)
{
	uint32_t lane;
	if (cache_lane_count_out == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*cache_lane_count_out = 0u;
	if (submission == 0 || cache_lanes == 0 ||
		submission->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		submission->descriptor_bytes != SPARK_MODEL_SERVING_SUBMISSION_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (submission->active_sequence_count == 0u || submission->active_sequence_count > cache_lane_capacity ||
		submission->lanes == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (lane = 0u; lane < submission->active_sequence_count; lane++) {
		smsa_fill_drv_lane(submission, &submission->lanes[lane], &cache_lanes[lane]);
		if (SparkModelDriverCacheLaneIsValid(&cache_lanes[lane]) == 0u)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*cache_lane_count_out = submission->active_sequence_count;
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_chk_comp_hdr(
	const SparkModelServingAdapterDescriptor *d, const SparkModelServingCompletion *c)
{
	if (c == 0) return SPARK_STATUS_INVALID_ARGUMENT;
	if (c->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		c->descriptor_bytes != SPARK_MODEL_SERVING_COMPLETION_BYTES)
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	if (c->submission_id == 0u || c->control_generation == 0u || c->transaction_id == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (c->dispatch_generation == 0u || c->request_generation == 0u || c->step_generation == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (c->status > SPARK_STATUS_MAXIMUM ||
		(c->completion_flags & ~SPARK_MODEL_SERVING_COMPLETION_KNOWN_FLAGS) != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (c->token_count > SparkModelServingAdapterCompletionTokenCapacity(d) ||
		c->tokens_per_sequence > SparkModelServingAdapterTokensPerSequenceLimit(d) ||
		c->model_extension_bytes > SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_chk_comp_pay(
	const SparkModelServingAdapterDescriptor *d, const SparkModelServingCompletion *c)
{
	uint32_t has_tok = (c->completion_flags & SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS) != 0u;
	uint32_t has_ext = (c->completion_flags & SPARK_MODEL_SERVING_COMPLETION_FLAG_MODEL_EXTENSION) != 0u;
	if (has_tok != (c->token_count != 0u) || has_tok != (c->tokens_per_sequence != 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (c->tokens_per_sequence != 0u && c->token_count % c->tokens_per_sequence != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (has_ext != (c->model_extension_bytes != 0u) ||
		(c->model_extension_bytes == 0u && c->model_extension_kind != 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (c->logprob_stride > SPARK_SAMPLING_MAX_LOGPROBS ||
		c->logprob_entry_count > SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES ||
		c->logprob_entry_count != c->token_count * c->logprob_stride)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (c->logprob_stride != 0u && (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_LOGPROBS) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus smsa_val_comp_shape(
	const SparkModelServingAdapterDescriptor *d, const SparkModelServingCompletion *c)
{
	SparkStatus st = smsa_chk_comp_hdr(d, c);
	if (st == SPARK_STATUS_OK) st = smsa_chk_comp_pay(d, c);
	if (st != SPARK_STATUS_OK) return st;
	if (c->status != SPARK_STATUS_OK &&
		(c->completion_flags != 0u || c->accepted_token_count != 0u || c->logprob_stride != 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

SparkStatus SparkServingValComp(
	const SparkModelServingAdapterDescriptor *descriptor, const SparkModelServingCompletion *completion)
{
	SparkStatus st = SparkServingValDesc(descriptor);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	return smsa_val_comp_shape(descriptor, completion);
}

static SparkStatus smsa_val_res_shape(
	const SparkModelServingAdapterDescriptor *d,
	const SparkModelDriverResidencyToken *res, const SparkModelServingCompletion *c)
{
	SparkStatus st = smsa_val_comp_shape(d, c);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	if (res == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return memcmp(res, &c->residency, sizeof(*res)) == 0 ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
}

SparkStatus SparkServingValResidency(
	const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelDriverResidencyToken *expected_residency,
	const SparkModelServingCompletion *completion)
{
	SparkStatus st = SparkServingValDesc(descriptor);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	return smsa_val_res_shape(descriptor, expected_residency, completion);
}

static SparkStatus smsa_chk_stage_args(const SparkServingStageCheck *chk)
{
	const SparkModelServingAdapterDescriptor *d = chk->descriptor;
	if (chk->stage_index >= d->stage_count ||
		chk->work_kind < SPARK_MODEL_SERVING_WORK_KIND_PREFILL ||
		chk->work_kind > SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (chk->active_sequence_count == 0u || chk->active_sequence_count > d->max_active_sequence_count ||
		chk->tokens_per_sequence > SparkModelServingAdapterTokensPerSequenceLimit(d))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (SparkModelServingWorkKindUsesRows(chk->work_kind) != 0u && chk->tokens_per_sequence == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (chk->work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH &&
		(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH) == 0u)
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	return SPARK_STATUS_OK;
}

static uint32_t smsa_stage_can_emit(const SparkModelServingAdapterDescriptor *d, uint32_t stage_index)
{
	uint32_t par = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT) != 0u;
	uint32_t hyb = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u;
	if (stage_index == d->stage_count - 1u) return 1u;
	if (par == 0u) return 0u;
	if (hyb != 0u && stage_index < d->stage_count - d->parallel_group_size) return 0u;
	return 1u;
}

static SparkStatus smsa_chk_stage_toks(const SparkServingStageCheck *chk)
{
	const SparkModelServingAdapterDescriptor *d = chk->descriptor;
	const SparkModelServingCompletion *completion = chk->completion;
	uint32_t active_sequence_count = chk->active_sequence_count;
	uint32_t has_tok = (completion->completion_flags & SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS) != 0u;
	if (has_tok == 0u || completion->tokens_per_sequence < 1u) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (completion->tokens_per_sequence > chk->tokens_per_sequence + d->max_speculative_token_count)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (active_sequence_count > UINT32_MAX / completion->tokens_per_sequence)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (completion->token_count == active_sequence_count * completion->tokens_per_sequence)
		return SPARK_STATUS_OK;
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static SparkStatus smsa_chk_stage_out(const SparkServingStageCheck *chk)
{
	const SparkModelServingAdapterDescriptor *d = chk->descriptor;
	const SparkModelServingCompletion *c = chk->completion;
	uint32_t no_tok = (c->completion_flags & SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS) == 0u &&
		c->tokens_per_sequence == 0u;
	if (c->status != SPARK_STATUS_OK) return SPARK_STATUS_OK;
	if (SparkModelServingWorkKindUsesRows(chk->work_kind) == 0u) {
		if (no_tok != 0u && chk->tokens_per_sequence == 0u && c->accepted_token_count == 0u)
			return SPARK_STATUS_OK;
		return SPARK_STATUS_SCHEMA_ERROR;
	}
	if (smsa_stage_can_emit(d, chk->stage_index) == 0u)
		return no_tok != 0u ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
	if (chk->stage_index != d->stage_count - 1u && no_tok != 0u) return SPARK_STATUS_OK;
	return smsa_chk_stage_toks(chk);
}

SparkStatus SparkServingValStage(const SparkServingStageCheck *chk, uint32_t prevalidated)
{
	SparkStatus st;
	if (chk == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (prevalidated != 0u) {
		if (chk->descriptor == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	} else {
		st = SparkServingValDesc(chk->descriptor);
		if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	}
	st = smsa_val_res_shape(chk->descriptor, chk->expected_residency, chk->completion);
	if (st == SPARK_STATUS_OK) st = smsa_chk_stage_args(chk);
	if (st != SPARK_STATUS_OK) SPARK_RETURN(st);
	return smsa_chk_stage_out(chk);
}

static uint32_t smsa_comp_bound(uint32_t count, uint32_t cap)
{
	return count < cap ? count : cap;
}

void SparkServingCompReset(SparkModelServingCompletion *c)
{
	uint32_t tok_n = smsa_comp_bound(c->token_count, SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT);
	uint32_t lp_n = smsa_comp_bound(c->logprob_entry_count, SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES);
	uint32_t ext_n = smsa_comp_bound(c->model_extension_bytes, SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES);
	memset(c->token_ids, 0, (size_t)tok_n * sizeof(c->token_ids[0]));
	memset(c->logprobs, 0, (size_t)lp_n * sizeof(c->logprobs[0]));
	memset(c->model_extension, 0, ext_n);
	memset(c, 0, offsetof(SparkModelServingCompletion, token_ids));
	c->logprob_stride = 0u;
	c->logprob_entry_count = 0u;
	c->model_extension_kind = 0u;
	c->model_extension_bytes = 0u;
	memset(&c->queue_delay_ns, 0, sizeof(*c) - offsetof(SparkModelServingCompletion, queue_delay_ns));
}

void SparkServingCompCopy(SparkModelServingCompletion *dst, const SparkModelServingCompletion *src)
{
	uint32_t tok_n;
	uint32_t lp_n;
	uint32_t ext_n;
	if (dst == src) return;
	SparkServingCompReset(dst);
	tok_n = smsa_comp_bound(src->token_count, SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT);
	lp_n = smsa_comp_bound(src->logprob_entry_count, SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES);
	ext_n = smsa_comp_bound(src->model_extension_bytes, SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES);
	memcpy(dst, src, offsetof(SparkModelServingCompletion, token_ids));
	memcpy(dst->token_ids, src->token_ids, (size_t)tok_n * sizeof(src->token_ids[0]));
	dst->logprob_stride = src->logprob_stride;
	dst->logprob_entry_count = src->logprob_entry_count;
	memcpy(dst->logprobs, src->logprobs, (size_t)lp_n * sizeof(src->logprobs[0]));
	dst->model_extension_kind = src->model_extension_kind;
	dst->model_extension_bytes = src->model_extension_bytes;
	memcpy(dst->model_extension, src->model_extension, ext_n);
	memcpy(&dst->queue_delay_ns, &src->queue_delay_ns,
		sizeof(*src) - offsetof(SparkModelServingCompletion, queue_delay_ns));
}

SparkStatus SparkServingLoadIface(
	const char *shared_object_path, uint32_t required_capability_flags,
	SparkModelServingAdapterDynamicLibrary *library)
{
	SparkModelServingAdapterGetInterfaceFunction get_iface;
	const SparkModelServingAdapterInterface *ai;
	void *dl;
	SparkStatus st;
	if (shared_object_path == 0 || library == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(library, 0, sizeof(*library));
	dl = dlopen(shared_object_path, RTLD_NOW | RTLD_LOCAL);
	if (dl == 0) {
		const char *r = dlerror();
		fprintf(stderr, "model serving adapter: cannot load %s: %s\n",
			shared_object_path, r != 0 ? r : "no reason given");
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	get_iface = (SparkModelServingAdapterGetInterfaceFunction)dlsym(
		dl, SPARK_MODEL_SERVING_ADAPTER_INTERFACE_SYMBOL);
	if (get_iface == 0) {
		const char *r = dlerror();
		fprintf(stderr, "model serving adapter: %s has no %s: %s\n",
			shared_object_path, SPARK_MODEL_SERVING_ADAPTER_INTERFACE_SYMBOL, r != 0 ? r : "no reason given");
		dlclose(dl);
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	ai = get_iface();
	st = SparkServingValIface(ai, required_capability_flags);
	if (st != SPARK_STATUS_OK) {
		dlclose(dl);
		SPARK_RETURN(st);
	}
	library->dynamic_library = dl;
	library->adapter_interface = *ai;
	return SPARK_STATUS_OK;
}

void SparkServingUnloadIface(SparkModelServingAdapterDynamicLibrary *library)
{
	if (library == 0) return;
	if (library->dynamic_library != 0) dlclose(library->dynamic_library);
	memset(library, 0, sizeof(*library));
}

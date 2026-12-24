#include "sparkpipe/spark_model_serving_adapter.h"
#include "sparkpipe/spark_speculation_tree_frame.h"

#include <dlfcn.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_model_driver_support.h"

_Static_assert(sizeof(SparkModelServingCacheIdentity) ==
	sizeof(SparkModelDriverCacheIdentity),"cache identity ABI mismatch");

static uint32_t adapter_text_is_present(const char *text) {
	return(text != 0 && text[0] != '\0');
}

static uint32_t sha_256_is_valid(const char *sha256) {
	uint32_t index;
	if ( sha256 == 0 ) return(0u);
	for (index=0u; index<SPARK_MODEL_SERVING_ADAPTER_ARTIFACT_SHA256_LENGTH; index++)
		if ( !((sha256[index] >= '0' && sha256[index] <= '9') || (sha256[index] >= 'a' && sha256[index] <= 'f')) ) return(0u);
	return(sha256[SPARK_MODEL_SERVING_ADAPTER_ARTIFACT_SHA256_LENGTH] == '\0');
}

typedef SparkStatus (*SparkModelServingAdapterDescriptorCheck)(const SparkModelServingAdapterDescriptor *descriptor);

static SparkStatus SparkDescriptorCheckAbi(const SparkModelServingAdapterDescriptor *descriptor) {
    if ( descriptor->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION || descriptor->descriptor_bytes !=
        SPARK_MODEL_SERVING_ADAPTER_DESCRIPTOR_BYTES )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	return(SPARK_STATUS_OK);
}

static uint32_t in_range(uint32_t v, uint32_t lo, uint32_t hi) {
	return v >= lo && v <= hi;
}
static SparkStatus capability_and_count_fields(const SparkModelServingAdapterDescriptor *d) {
	if ((d->capability_flags & ~SPARK_MODEL_SERVING_ADAPTER_KNOWN_CAPABILITIES) != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!in_range(d->stage_count, 1u, SPARK_MODEL_SERVING_ADAPTER_MAX_STAGE_COUNT) ||
		!in_range(d->layer_count, 1u, SPARK_MODEL_SERVING_ADAPTER_MAX_LAYER_COUNT))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
static SparkStatus parallel_transport_hybrid_pairing(const SparkModelServingAdapterDescriptor *d) {
	uint32_t both = SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HIDDEN_TRANSPORT;
	uint32_t has_both = (d->capability_flags & both) == both;
	uint32_t has_hybrid = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u;
	if (has_both != has_hybrid) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
static SparkStatus boundary_and_codec_fields(const SparkModelServingAdapterDescriptor *d) {
	if (d->boundary_format != SPARK_MODEL_SERVING_BOUNDARY_FORMAT_BF16 || !d->boundary_element_count ||
		d->boundary_element_bytes != sizeof(uint16_t)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!SparkWeightCodecIsKnown(d->linear_weight_codec) || !SparkWeightCodecIsKnown(d->expert_weight_codec) ||
		!SparkWeightCodecIsKnown(d->kv_cache_codec)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
static SparkStatus SparkDescriptorCheckCapacityFields(const SparkModelServingAdapterDescriptor *d) {
	if (!in_range(d->max_inflight_submission_count, 1u, SPARK_MODEL_SERVING_ADAPTER_MAX_INFLIGHT_SUBMISSION_COUNT) ||
		!in_range(d->max_active_sequence_count, 1u, SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT) ||
		!in_range(d->max_output_token_count, 1u, SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!in_range(d->max_input_row_count, d->max_active_sequence_count, SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT) ||
		!in_range(d->max_resident_sequence_count, d->max_active_sequence_count,
			SPARK_MODEL_SERVING_ADAPTER_MAX_RESIDENT_SEQUENCE_COUNT))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
static SparkStatus SparkDescriptorCheckSpeculationPairing(const SparkModelServingAdapterDescriptor *d) {
	uint32_t spec = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATION) != 0u;
	uint32_t ver = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY) != 0u;
	uint32_t tree = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_TREE_VERIFY) != 0u;
	if (spec != (d->max_speculative_token_count != 0u)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (ver && (!spec || d->max_speculative_token_count + 1u > SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (ver && !in_range(d->max_verify_row_count, d->max_speculative_token_count + 1u, d->max_input_row_count))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!ver && d->max_verify_row_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (tree != (d->tree_slot_grain != 0u) || (tree && !ver)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
static SparkStatus check_decode_chain_requirements(const SparkModelServingAdapterDescriptor *d) {
	if ((d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_RESIDENT_DECODE_CHAIN) &&
		(!(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE) ||
			d->max_output_token_count < 2u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (d->minimum_efficient_submission_row_count > d->max_input_row_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
static SparkStatus check_cache_block_fields(const SparkModelServingAdapterDescriptor *d) {
	uint32_t hybrid = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u;
	if (d->cache_block_token_count > SPARK_MODEL_SERVING_ADAPTER_MAX_CACHE_BLOCK_TOKEN_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!hybrid && d->parallel_group_size) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (hybrid && (!in_range(d->parallel_group_size, 2u, d->stage_count) || d->stage_count % d->parallel_group_size))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!d->cache_block_token_count) {
		fprintf(stderr, "serving adapter: required cache_block_token_count is zero\n");
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (d->cache_checkpoint_token_count % d->cache_block_token_count) {
		fprintf(stderr, "serving adapter: cache_checkpoint_token_count %u is not a whole number of %u-token blocks\n",
			d->cache_checkpoint_token_count, d->cache_block_token_count);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}
static SparkStatus SparkDescriptorCheckIdentityFields(const SparkModelServingAdapterDescriptor *d) {
	if (!adapter_text_is_present(d->adapter_id) || !adapter_text_is_present(d->model_id) ||
		!adapter_text_is_present(d->model_revision)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!adapter_text_is_present(d->driver_program_name) || !sha_256_is_valid(d->artifact_sha256))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static SparkStatus check_hybrid_stage_layers(const SparkModelServingAdapterDescriptor *d) {
	uint32_t groups = d->stage_count / d->parallel_group_size, total = 0u;
	for (uint32_t g = 0u; g < groups; g++) {
		uint32_t base = g * d->parallel_group_size, gl = d->stage_layer_counts[base];
		for (uint32_t i = 1u; i < d->parallel_group_size; i++)
			if (d->stage_layer_counts[base + i] != gl) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		total += gl;
	}
	return total == d->layer_count ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
}

static SparkStatus check_fanout_layers(const SparkModelServingAdapterDescriptor *d) {
	if (!(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (uint32_t i = 0u; i < d->stage_count; i++)
		if (d->stage_layer_counts[i] != d->layer_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
static SparkStatus check_stage_layer_totals(const SparkModelServingAdapterDescriptor *d) {
	uint32_t i, total = 0u;
	for (i = 0u; i < d->stage_count; i++) {
		uint32_t k = d->boundary_sideband_kinds[i], b = d->boundary_sideband_bytes_per_sequence[i];
		if (!d->stage_layer_counts[i]) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if (i + 1u < d->stage_count && ((k != 0u) != (b != 0u))) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if (i + 1u == d->stage_count && (k || b)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		total += d->stage_layer_counts[i];
	}
	for (; i < SPARK_MODEL_SERVING_ADAPTER_MAX_STAGE_COUNT; i++)
		if (d->stage_layer_counts[i] || d->boundary_sideband_kinds[i] || d->boundary_sideband_bytes_per_sequence[i])
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) return check_hybrid_stage_layers(d);
	return total == d->layer_count ? SPARK_STATUS_OK : check_fanout_layers(d);
}
static SparkStatus check_required_cache_operations(const SparkModelServingAdapterDescriptor *descriptor) {
	if (!(descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PREFIX_REUSE)) {
		fprintf(stderr, "serving adapter %s refused: it does not restore cached prompt prefixes; "
			"prefix reuse is required (I23)\n", descriptor->adapter_id);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	if (!(descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH)) {
		fprintf(stderr, "serving adapter %s refused: it cannot serve publish-only frames, so decode "
			"checkpoints and the final partial block of a reply are never published; "
			"cache publication is required (I23)\n", descriptor->adapter_id);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	return SPARK_STATUS_OK;
}
static const SparkModelServingAdapterDescriptorCheck SPARK_MODEL_SERVING_ADAPTER_DESCRIPTOR_CHECKS[] = {
	SparkDescriptorCheckAbi, capability_and_count_fields, parallel_transport_hybrid_pairing, boundary_and_codec_fields,
	SparkDescriptorCheckCapacityFields, SparkDescriptorCheckSpeculationPairing,
	check_decode_chain_requirements, check_cache_block_fields,
	SparkDescriptorCheckIdentityFields, check_stage_layer_totals, check_required_cache_operations,
};
SparkStatus SparkServingAdapterValidateDescriptor(const SparkModelServingAdapterDescriptor *descriptor) {
	uint32_t index;
	if ( descriptor == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    for (index=0u; index<sizeof(SPARK_MODEL_SERVING_ADAPTER_DESCRIPTOR_CHECKS)/sizeof(
        SPARK_MODEL_SERVING_ADAPTER_DESCRIPTOR_CHECKS[0]); index++) {
		SparkStatus status = SPARK_MODEL_SERVING_ADAPTER_DESCRIPTOR_CHECKS[index](descriptor);
		if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	}
	return(SPARK_STATUS_OK);
}
SparkStatus SparkModelServingAdapterValidateRuntimeLimits(const SparkModelServingAdapterDescriptor *d,
	const SparkModelServingRuntimeLimits *r) {
	SparkStatus status = SparkServingAdapterValidateDescriptor(d);
	if (status != SPARK_STATUS_OK || !r) return status != SPARK_STATUS_OK ? status : SPARK_STATUS_INVALID_ARGUMENT;
	if (r->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		r->descriptor_bytes != SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES) SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	if (!in_range(r->max_inflight_submission_count, 1u, d->max_inflight_submission_count) ||
		!in_range(r->max_active_sequence_count, 1u, d->max_active_sequence_count))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!in_range(r->max_input_row_count, r->max_active_sequence_count, d->max_input_row_count) ||
		!in_range(r->resident_sequence_capacity, r->max_active_sequence_count, d->max_resident_sequence_count))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (r->kv_physical_page_capacity < r->max_active_sequence_count ||
		r->kv_logical_page_capacity < r->resident_sequence_capacity) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (r->kv_physical_page_capacity > r->kv_logical_page_capacity || !r->output_vocabulary)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (uint32_t i = 0u; i < 3u; i++)
		if (r->reserved[i]) SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	return SPARK_STATUS_OK;
}

static SparkStatus serving_adapter_missing_operation(const SparkModelServingAdapterDescriptor *descriptor,
	const char *operation) {
	fprintf(stderr,"serving adapter %s: missing required operation %s\n",descriptor->adapter_id,operation);
	SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

SparkStatus SparkModelServingAdapterValidateInterface(const SparkModelServingAdapterInterface *adapter_interface,
	uint32_t required_capability_flags) {
	SparkStatus status;
	if ( adapter_interface == 0 || (required_capability_flags & ~SPARK_MODEL_SERVING_ADAPTER_KNOWN_CAPABILITIES) != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if ( adapter_interface->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
        adapter_interface->interface_bytes != SPARK_MODEL_SERVING_ADAPTER_INTERFACE_BYTES )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	status = SparkServingAdapterValidateDescriptor(adapter_interface->descriptor);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	if ( (adapter_interface->descriptor->capability_flags & required_capability_flags) != required_capability_flags )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
#define SPARK_REQUIRE_SERVING_OPERATION(member) \
	if ( adapter_interface->member == 0 ) \
		return(serving_adapter_missing_operation(adapter_interface->descriptor,#member));
	SPARK_REQUIRE_SERVING_OPERATION(initialize)
	SPARK_REQUIRE_SERVING_OPERATION(destroy)
	SPARK_REQUIRE_SERVING_OPERATION(validate_submission)
	SPARK_REQUIRE_SERVING_OPERATION(submit)
	SPARK_REQUIRE_SERVING_OPERATION(prefetch)
	SPARK_REQUIRE_SERVING_OPERATION(resolve_prefetch)
	SPARK_REQUIRE_SERVING_OPERATION(progress)
	SPARK_REQUIRE_SERVING_OPERATION(quiesce)
	SPARK_REQUIRE_SERVING_OPERATION(snapshot)
	SPARK_REQUIRE_SERVING_OPERATION(reset)
#undef SPARK_REQUIRE_SERVING_OPERATION
	return(SPARK_STATUS_OK);
}

static uint32_t adapter_lane_block_identities(const SparkModelServingLane *lane,
	uint32_t cache_block_token_count, uint32_t verify) {
	if ( cache_block_token_count == 0u || lane->context_token_count <= lane->sequence_position ) return(0u);
	if ( verify != 0u && (lane->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) == 0u )
        return(lane->context_token_count / cache_block_token_count -
            (uint32_t)(lane->sequence_position / cache_block_token_count));
	if ( (lane->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) == 0u ) return(0u);
    return((lane->context_token_count - 1u) / cache_block_token_count -
        (uint32_t)(lane->sequence_position / cache_block_token_count));
}

static uint32_t smsa_sha_nonzero(const SparkModelServingCacheIdentity *id) {
    uint32_t i;
    uint32_t acc = 0u;
    for (i = 0u; i < sizeof(id->sha256); i++) {
        acc |= id->sha256[i];
    }
    return acc != 0u ? 1u : 0u;
}

static SparkStatus smsa_check_inactive_lane(const SparkModelServingLane *ln) {
    uint64_t nz = ln->request_id | ln->request_generation | ln->step_generation | ln->sequence_id |
        ln->sequence_position | ln->context_token_count | ln->input_token_id | ln->flags |
        ln->cache_prefix_token_count | ln->cache_publish_token_count |
        ln->cache_block_identity_first | ln->cache_block_identity_count;
    if (nz || ln->resident_sequence_slot != SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (smsa_sha_nonzero(&ln->cache_prefix_identity) || smsa_sha_nonzero(&ln->cache_publish_identity))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return SPARK_STATUS_OK;
}
static SparkStatus check_publish_work(const SparkModelServingSubmission *sub, const SparkModelServingLane *ln) {
    uint32_t allowed = SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS | SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED;
    if (sub->work_kind != SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH) return SPARK_STATUS_OK;
    if ((ln->flags & ~allowed) != SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH ||
        ln->cache_publish_token_count != ln->context_token_count || ln->sequence_position != ln->context_token_count)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return SPARK_STATUS_OK;
}
static SparkStatus check_pub_bounds(const SparkModelServingSubmission *sub, const SparkModelServingLane *ln,
    uint32_t block_tokens) {
    if (ln->cache_publish_token_count && (!block_tokens ||
        ln->cache_publish_token_count <= ln->cache_prefix_token_count ||
        ln->cache_publish_token_count > ln->context_token_count)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return check_publish_work(sub, ln);
}
static SparkStatus smsa_check_lane_cache(const SparkModelServingSubmission *sub, const SparkModelServingLane *ln,
    uint32_t block_tokens, uint32_t *identities_io) {
    uint32_t pfx = (ln->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX) != 0u;
    uint32_t pub = (ln->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u;
    uint32_t stless = (ln->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS) != 0u;
    uint32_t staged = (ln->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED) != 0u;
    uint32_t verify = (sub->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u;
    if (pfx != (ln->cache_prefix_token_count != 0u) || pfx != smsa_sha_nonzero(&ln->cache_prefix_identity))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (ln->cache_prefix_token_count && (!block_tokens || ln->cache_prefix_token_count > ln->sequence_position))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (pub != (ln->cache_publish_token_count != 0u) || pub != smsa_sha_nonzero(&ln->cache_publish_identity))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if ((stless && !pub) || (staged && !stless)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (check_pub_bounds(sub, ln, block_tokens)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (ln->cache_block_identity_first != *identities_io ||
        ln->cache_block_identity_count != adapter_lane_block_identities(ln, block_tokens, verify))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *identities_io += ln->cache_block_identity_count;
    return SPARK_STATUS_OK;
}

static SparkStatus smsa_check_lane_flags(const SparkModelServingSubmission *sub, uint32_t lane) {
    uint32_t flags = sub->lanes[lane].flags;
    if ((flags & ~SPARK_MODEL_SERVING_LANE_KNOWN_FLAGS) != 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE && flags != 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE && lane < sub->active_sequence_count &&
        (flags & SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN) == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus smsa_check_row_refs(const SparkModelServingSubmission *sub, uint32_t require_live_rows) {
    uint64_t seen[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT / 64u + 1u];
    uint32_t row;
    uint32_t lane;
    memset(seen, 0, sizeof(seen));
    for (row = 0u; row < sub->row_count; row++) {
        lane = sub->row_lane_indices[row];
        if (lane >= sub->active_sequence_count || sub->row_sequence_ids[row] != sub->lanes[lane].sequence_id) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
        seen[lane / 64u] |= UINT64_C(1) << (lane % 64u);
    }
    if (require_live_rows != 0u) {
        for (lane = 0u; lane < sub->active_sequence_count; lane++) {
            if ((seen[lane / 64u] & (UINT64_C(1) << (lane % 64u))) == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus check_active_slot(const SparkModelServingLane *ln, uint32_t cap, uint64_t *seen_slots) {
    uint32_t slot = ln->resident_sequence_slot;
    if (!ln->request_id || !ln->request_generation || !ln->step_generation || !ln->sequence_id)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (slot >= cap || (seen_slots[slot / 64u] & (UINT64_C(1) << (slot % 64u))))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    seen_slots[slot / 64u] |= UINT64_C(1) << (slot % 64u);
    return SPARK_STATUS_OK;
}
static SparkStatus serving_adapter_validate_rows(const SparkModelServingSubmission *submission,
    uint32_t require_live_rows, uint32_t resident_sequence_capacity, uint32_t cache_block_token_count) {
    uint64_t seen_slots[SPARK_MODEL_SERVING_ADAPTER_MAX_RESIDENT_SEQUENCE_COUNT / 64u + 1u];
    uint32_t lane, identities = 0u, cap = resident_sequence_capacity;
    if (cap > SPARK_MODEL_SERVING_ADAPTER_MAX_RESIDENT_SEQUENCE_COUNT)
        cap = SPARK_MODEL_SERVING_ADAPTER_MAX_RESIDENT_SEQUENCE_COUNT;
    memset(seen_slots, 0, ((size_t)(cap + 63u) / 64u) * sizeof(seen_slots[0]));
    for (lane = 0u; lane < submission->lane_count; lane++) {
        const SparkModelServingLane *ln = &submission->lanes[lane];
        SparkStatus st = smsa_check_lane_flags(submission, lane);
        if (st) return st;
        if (lane >= submission->active_sequence_count) {
            if (smsa_check_inactive_lane(ln)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
            continue;
        }
        if (check_active_slot(ln, cap, seen_slots)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        st = smsa_check_lane_cache(submission, ln, cache_block_token_count, &identities);
        if (st) return st;
    }
    if (identities != submission->cache_block_identity_count ||
        (identities != 0u) != (submission->cache_block_identities != 0)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return smsa_check_row_refs(submission, require_live_rows);
}
static uint32_t last_rows_header_valid(const SparkModelServingSubmission *s, const uint32_t *last_rows) {
	if (!s || !last_rows || s->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		s->descriptor_bytes != SPARK_MODEL_SERVING_SUBMISSION_BYTES) return 0u;
	if (s->work_kind != SPARK_MODEL_SERVING_WORK_KIND_PREFILL && s->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE)
		return 0u;
	if (!in_range(s->active_sequence_count, 1u, SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT) ||
		!in_range(s->lane_count, s->active_sequence_count, SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT))
		return 0u;
	if (!in_range(s->row_count, s->active_sequence_count, SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT)) return 0u;
	return s->lanes && s->row_lane_indices && s->row_positions && s->row_sequence_ids ? 1u : 0u;
}
static SparkStatus init_last_rows(const SparkModelServingSubmission *s, uint32_t *last_rows) {
	for (uint32_t lane = 0u; lane < s->lane_count; lane++) {
		if (s->lanes[lane].flags & ~SPARK_MODEL_SERVING_LANE_KNOWN_FLAGS) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if (lane >= s->active_sequence_count) {
			if (s->lanes[lane].flags) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
			continue;
		}
		if (!s->lanes[lane].sequence_id || !s->lanes[lane].context_token_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		last_rows[lane] = UINT32_MAX;
	}
	return SPARK_STATUS_OK;
}
static SparkStatus check_last_end(const SparkModelServingSubmission *s, const uint8_t *seen, const uint64_t *last_pos) {
	for (uint32_t lane = 0u; lane < s->active_sequence_count; lane++)
		if (!seen[lane] || last_pos[lane] == UINT64_MAX || last_pos[lane] + 1u != s->lanes[lane].context_token_count)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
static SparkStatus adapter_find_last_rows(const SparkModelServingSubmission *s, uint32_t *last_rows) {
	uint8_t seen[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	uint64_t last_pos[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	if (!last_rows_header_valid(s, last_rows) || init_last_rows(s, last_rows)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(seen, 0, sizeof(seen));
	for (uint32_t row = 0u; row < s->row_count; row++) {
		uint32_t lane = s->row_lane_indices[row];
		uint64_t pos = s->row_positions[row];
		if (lane >= s->active_sequence_count || s->row_sequence_ids[row] != s->lanes[lane].sequence_id)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if (!seen[lane] && pos != s->lanes[lane].sequence_position) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if (seen[lane] && (last_pos[lane] == UINT64_MAX || pos != last_pos[lane] + 1u))
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		seen[lane] = 1u;
		last_pos[lane] = pos;
		last_rows[lane] = row;
	}
	return check_last_end(s, seen, last_pos);
}

SparkStatus SparkModelSelectEmitRows(const SparkModelServingSubmission *submission,
	uint32_t *emit_row_indices, uint32_t *emit_lane_indices, uint32_t emit_capacity, uint32_t *emit_count_out) {
	uint32_t last_rows[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	uint32_t count,lane,row;
	SparkStatus status;
    if ( emit_count_out == 0 || ((emit_row_indices == 0) != (emit_lane_indices == 0)) || (emit_row_indices == 0 &&
        emit_capacity != 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*emit_count_out = 0u;
	status = adapter_find_last_rows(submission,last_rows);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	count = 0u;
	for (lane=0u; lane<submission->active_sequence_count; lane++)
		count += (submission->lanes[lane].flags & SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN) != 0u ? 1u : 0u;
	if ( emit_row_indices != 0 && count > emit_capacity ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( emit_row_indices != 0 ) {
		count = 0u;
		for (row=0u; row<submission->row_count; row++) {
			lane = submission->row_lane_indices[row];
			if ( last_rows[lane] == row && (submission->lanes[lane].flags & SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN) != 0u ) {
				emit_row_indices[count] = row;
				emit_lane_indices[count] = lane;
				count++;
			}
		}
	}
	*emit_count_out = count;
	return(SPARK_STATUS_OK);
}

static SparkStatus check_lane_sampling(const SparkModelServingAdapterDescriptor *d,
	const SparkModelServingSubmission *s, uint32_t lane, uint32_t *stride) {
	const SparkRowSampling *r = &s->lanes[lane].sampling;
	if (!SparkSamplingRuleValid(r)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (SparkSamplingRuleNeedsDistribution(r) &&
		(lane >= s->active_sequence_count || !SparkModelServingWorkKindUsesRows(s->work_kind)))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (r->inverse_temperature != 0.0f && !(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING))
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if (SparkSamplingRuleTruncates(r) &&
		!(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING_TRUNCATION))
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if (r->logprobs && !(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_LOGPROBS))
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if (r->logprobs > *stride) *stride = r->logprobs;
	return SPARK_STATUS_OK;
}
static SparkStatus serving_adapter_validate_sampling(const SparkModelServingAdapterDescriptor *d,
	const SparkModelServingSubmission *s) {
	uint32_t lane, stride = 0u, tps = s->tokens_per_sequence > 1u ? s->tokens_per_sequence : 1u;
	for (lane = 0u; lane < s->lane_count; lane++) {
		SparkStatus st = check_lane_sampling(d, s, lane, &stride);
		if (st) SPARK_RETURN(st);
	}
	if (stride && (uint64_t)s->active_sequence_count * tps * stride > SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}
static SparkStatus adapter_validate_tree_rows(const SparkModelServingAdapterDescriptor *d,
	const SparkModelServingSubmission *s) {
	SparkSpeculationTreeLayout layout;
	if (s->active_sequence_count != 1u || !in_range(s->row_count, 1u, SPARK_MODEL_SERVING_ADAPTER_MAX_TREE_ROW_COUNT) ||
		s->tokens_per_sequence != s->row_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!s->row_parent_rows || !s->row_slots || s->lanes[0].sequence_position > UINT32_MAX / 2u ||
		s->token_ids[0] != s->lanes[0].input_token_id) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (uint32_t row = 0u; row < s->row_count; row++)
		if (s->row_lane_indices[row] || s->token_ids[row] == SPARK_MODEL_SERVING_NO_TOKEN)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (SparkSpeculationTreeLayoutBuild(s->row_parent_rows, s->token_ids, s->row_count,
		(uint32_t)s->lanes[0].sequence_position, d->tree_slot_grain, &layout) ||
		SparkSpeculationTreeLayoutMatches(&layout, s->row_positions, s->row_slots, s->row_count) ||
		s->lanes[0].context_token_count != layout.context) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (SparkModelServingVerifyPublishLane(s) != UINT32_MAX) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
static SparkStatus adapter_validate_verify_rows(const SparkModelServingSubmission *s) {
	uint32_t counts[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	uint32_t lane, row;
	memset(counts, 0, sizeof(counts));
	for (lane = 0u; lane < s->active_sequence_count && lane < s->row_count; lane++)
		if (s->row_lane_indices[lane] != lane) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (row = 0u; row < s->row_count; row++) {
		lane = s->row_lane_indices[row];
		if (lane >= s->active_sequence_count || counts[lane] >= s->tokens_per_sequence ||
			s->row_positions[row] != s->lanes[lane].sequence_position + counts[lane])
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ((!counts[lane] && s->token_ids[row] != s->lanes[lane].input_token_id) ||
			s->token_ids[row] == SPARK_MODEL_SERVING_NO_TOKEN) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		counts[lane]++;
	}
	for (lane = 0u; lane < s->active_sequence_count; lane++)
		if (!counts[lane] || s->lanes[lane].context_token_count != s->lanes[lane].sequence_position + counts[lane])
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (SparkModelServingVerifyPublishLane(s) != UINT32_MAX) {
		fprintf(stderr, "serving adapter: verify submission %llu refused: lane %u publishes cache blocks, "
			"and a verify frame's rows past the accepted ones are not part of the sequence\n",
			(uint64_t)s->submission_id, SparkModelServingVerifyPublishLane(s));
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}
static SparkStatus adapter_validate_verify_flags(const SparkModelServingAdapterDescriptor *d,
	const SparkModelServingSubmission *s, uint32_t *verify_out, uint32_t *tree_out) {
	const uint32_t verify = (s->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u;
	const uint32_t tree = (s->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u;
	*verify_out = verify;
	*tree_out = tree;
	if (verify && s->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (verify && (!(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY) ||
		s->tokens_per_sequence > d->max_speculative_token_count + 1u)) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if (verify && s->row_count > d->max_verify_row_count) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ((tree && !verify) || tree != (s->row_parent_rows != 0) || tree != (s->row_slots != 0))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (tree && !(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_TREE_VERIFY))
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	return SPARK_STATUS_OK;
}
static SparkStatus check_io_pairs(const SparkModelServingSubmission *s) {
	if ((s->hidden_input_address != 0) != (s->hidden_input_bytes != 0u) ||
		(s->boundary_sideband_input_address != 0) != (s->boundary_sideband_input_bytes != 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ((s->hidden_output_address != 0) != (s->hidden_output_bytes != 0u) ||
		(s->boundary_sideband_output_address != 0) != (s->boundary_sideband_output_bytes != 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
static SparkStatus sub_tokens_and_io(const SparkModelServingAdapterDescriptor *d,
	const SparkModelServingSubmission *s, uint32_t verify) {
	uint32_t out_cap = verify ? SparkModelServingAdapterCompletionTokenCapacity(d) : d->max_output_token_count;
	uint32_t max_tps = verify ? SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE
		: SPARK_MODEL_SERVING_ADAPTER_MAX_TOKENS_PER_SEQUENCE;
	uint32_t total_out = 0u;
	if (!SparkModelServingWorkKindUsesRows(s->work_kind)) {
		if (s->tokens_per_sequence) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		return check_io_pairs(s);
	}
	if (!in_range(s->tokens_per_sequence, 1u, max_tps)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (s->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL && s->tokens_per_sequence != 1u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!verify && s->tokens_per_sequence > 1u &&
		!(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_RESIDENT_DECODE_CHAIN))
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	total_out = s->active_sequence_count <= UINT32_MAX / s->tokens_per_sequence
		? s->active_sequence_count * s->tokens_per_sequence : UINT32_MAX;
	if (total_out > out_cap) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return check_io_pairs(s);
}
static SparkStatus validate_submission_header(const SparkModelServingAdapterDescriptor *d,
	const SparkModelServingSubmission *s) {
	if (!s) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (s->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		s->descriptor_bytes != SPARK_MODEL_SERVING_SUBMISSION_BYTES) SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	if ((s->flags & ~SPARK_MODEL_SERVING_SUBMISSION_KNOWN_FLAGS) || !s->submission_id ||
		!s->control_generation || !s->transaction_id) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!s->dispatch_generation || !s->request_generation || !s->step_generation)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!in_range(s->work_kind, SPARK_MODEL_SERVING_WORK_KIND_PREFILL, SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!in_range(s->lane_count, 1u, d->max_active_sequence_count) ||
		!in_range(s->active_sequence_count, 1u, s->lane_count) || !s->lanes) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (s->work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH &&
		!(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH))
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	return SPARK_STATUS_OK;
}
static SparkStatus check_no_rows(const SparkModelServingSubmission *s) {
	if (s->row_count || s->token_count || s->new_token_count || s->hidden_input_address)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (s->boundary_sideband_input_address || s->hidden_output_address || s->boundary_sideband_output_address)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
static SparkStatus check_row_arrays(const SparkModelServingAdapterDescriptor *d, const SparkModelServingSubmission *s) {
	if (!s->row_count || s->token_count != s->row_count || s->new_token_count != s->row_count ||
		s->token_count > d->max_input_row_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!s->token_ids || !s->row_lane_indices || !s->row_positions || !s->row_sequence_ids)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
static SparkStatus adapter_validate_submission_shape(const SparkModelServingAdapterDescriptor *d,
	const SparkModelServingSubmission *s) {
	uint32_t verify, tree;
	SparkStatus st = validate_submission_header(d, s);
	if (!st) st = adapter_validate_verify_flags(d, s, &verify, &tree);
	if (st) SPARK_RETURN(st);
	if (s->model_extension_bytes > SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES ||
		(s->model_extension_bytes != 0u) != (s->model_extension != 0) ||
		(s->model_extension_bytes != 0u) != (s->model_extension_kind != 0u)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	st = serving_adapter_validate_sampling(d, s);
	if (!st) st = sub_tokens_and_io(d, s, verify);
	if (st) SPARK_RETURN(st);
	if (!SparkModelServingWorkKindUsesRows(s->work_kind)) {
		if (check_no_rows(s)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		return serving_adapter_validate_rows(s, 0u, d->max_resident_sequence_count, d->cache_block_token_count);
	}
	if (check_row_arrays(d, s)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (verify) st = tree ? adapter_validate_tree_rows(d, s) : adapter_validate_verify_rows(s);
	if (st) SPARK_RETURN(st);
	return serving_adapter_validate_rows(s, 1u, d->max_resident_sequence_count, d->cache_block_token_count);
}

SparkStatus SparkServingAdapterValidateSubmission(const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingSubmission *submission) {
	SparkStatus status = SparkServingAdapterValidateDescriptor(descriptor);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	return(adapter_validate_submission_shape(descriptor,submission));
}

static SparkStatus adapter_validate_runtime_capacity(const SparkModelServingRuntimeLimits *runtime_limits,
	const SparkModelServingSubmission *submission) {
	uint32_t lane;
    if ( submission->lane_count > runtime_limits->max_active_sequence_count ||
        submission->row_count > runtime_limits->max_input_row_count )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for (lane=0u; lane<submission->active_sequence_count; lane++)
		if ( submission->lanes[lane].resident_sequence_slot >= runtime_limits->resident_sequence_capacity )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkModelServingAdapterValidateRuntimeSubmission(const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingRuntimeLimits *runtime_limits, const SparkModelServingSubmission *submission) {
	SparkStatus status = SparkModelServingAdapterValidateRuntimeLimits(descriptor,runtime_limits);
	if ( status == SPARK_STATUS_OK ) status = adapter_validate_submission_shape(descriptor,submission);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	return(adapter_validate_runtime_capacity(runtime_limits,submission));
}

SparkStatus SparkModelRuntimeSubmissionPrevalidated(
	const SparkModelServingAdapterDescriptor *descriptor, const SparkModelServingRuntimeLimits *runtime_limits,
	const SparkModelServingSubmission *submission) {
	SparkStatus status;
	if ( descriptor == 0 || runtime_limits == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = adapter_validate_submission_shape(descriptor,submission);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	return(adapter_validate_runtime_capacity(runtime_limits,submission));
}

SparkStatus SparkModelServingAdapterPrepareSubmission(const SparkModelServingAdapterInterface *ai,
	void *adapter_state, const SparkModelServingSubmission *submission) {
	SparkStatus status;
	if (!ai || !ai->descriptor || !ai->validate_submission) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!adapter_state || !submission) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = ai->validate_submission(adapter_state, submission);
	if (status) SPARK_RETURN(status);
	if (!ai->prefetch) SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	return ai->prefetch(adapter_state, submission, 1u);
}
SparkStatus SparkModelServingAdapterResolvePrefetch(const SparkModelServingAdapterInterface *ai,
	void *adapter_state, const SparkModelServingSubmission *submission, uint32_t resolution) {
	SparkStatus status;
	if (!ai || !ai->descriptor || !adapter_state || !submission) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (resolution != SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT &&
		resolution != SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!ai->resolve_prefetch) SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	status = ai->resolve_prefetch(adapter_state, submission, resolution);
	if (status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SPARK_RETURN(status);
}
static void fill_cache_lane(const SparkModelServingSubmission *s, const SparkModelServingLane *src,
	SparkModelDriverCacheLane *dst) {
	uint32_t f = 0u;
	memset(dst, 0, sizeof(*dst));
	dst->sequence_id = src->sequence_id;
	dst->sequence_position = src->sequence_position;
	dst->request_generation = src->request_generation;
	dst->step_generation = src->step_generation;
	dst->resident_sequence_slot = src->resident_sequence_slot;
	dst->context_token_count = src->context_token_count;
	if (s->work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE) {
		dst->flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_RELEASE;
		return;
	}
	dst->prefix_token_count = src->cache_prefix_token_count;
	dst->publish_token_count = src->cache_publish_token_count;
	memcpy(&dst->prefix_identity, &src->cache_prefix_identity, sizeof(dst->prefix_identity));
	memcpy(&dst->publish_identity, &src->cache_publish_identity, sizeof(dst->publish_identity));
	dst->block_identity_count = src->cache_block_identity_count;
	dst->block_identities = src->cache_block_identity_count ? (const SparkModelDriverCacheIdentity *)
		(const void *)(s->cache_block_identities + src->cache_block_identity_first) : 0;
	if (src->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX) f |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX;
	if (src->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) f |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH;
	if (src->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS) f |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS;
	if (src->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED) f |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STAGED;
	if (s->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) f |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_VERIFY;
	dst->flags = f;
}
SparkStatus SparkModelDriverCacheLanes(const SparkModelServingSubmission *s,
	SparkModelDriverCacheLane *cache_lanes, uint32_t cache_lane_capacity, uint32_t *cache_lane_count_out) {
	if (!cache_lane_count_out) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*cache_lane_count_out = 0u;
	if (!s || !cache_lanes || !s->lanes) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (s->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		s->descriptor_bytes != SPARK_MODEL_SERVING_SUBMISSION_BYTES ||
		!in_range(s->active_sequence_count, 1u, cache_lane_capacity)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (uint32_t lane = 0u; lane < s->active_sequence_count; lane++) {
		fill_cache_lane(s, &s->lanes[lane], &cache_lanes[lane]);
		if (!SparkModelDriverCacheLaneIsValid(&cache_lanes[lane])) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*cache_lane_count_out = s->active_sequence_count;
	return SPARK_STATUS_OK;
}
static SparkStatus check_completion_hdr(const SparkModelServingAdapterDescriptor *d,
	const SparkModelServingCompletion *c) {
	if (!c) return SPARK_STATUS_INVALID_ARGUMENT;
	if (c->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		c->descriptor_bytes != SPARK_MODEL_SERVING_COMPLETION_BYTES) SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	if (!c->submission_id || !c->control_generation || !c->transaction_id) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!c->dispatch_generation || !c->request_generation || !c->step_generation)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (c->status > SPARK_STATUS_MAXIMUM || (c->completion_flags & ~SPARK_MODEL_SERVING_COMPLETION_KNOWN_FLAGS))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (c->token_count > SparkModelServingAdapterCompletionTokenCapacity(d) ||
		c->tokens_per_sequence > SparkModelServingAdapterTokensPerSequenceLimit(d) ||
		c->model_extension_bytes > SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
static SparkStatus adapter_validate_completion_shape(const SparkModelServingAdapterDescriptor *d,
	const SparkModelServingCompletion *c) {
	uint32_t has_tok, has_ext;
	SparkStatus st = check_completion_hdr(d, c);
	if (st) SPARK_RETURN(st);
	has_tok = (c->completion_flags & SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS) != 0u;
	has_ext = (c->completion_flags & SPARK_MODEL_SERVING_COMPLETION_FLAG_MODEL_EXTENSION) != 0u;
	if (has_tok != (c->token_count != 0u) || has_tok != (c->tokens_per_sequence != 0u) ||
		(c->tokens_per_sequence && c->token_count % c->tokens_per_sequence)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (has_ext != (c->model_extension_bytes != 0u) || (!c->model_extension_bytes && c->model_extension_kind))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (c->logprob_stride > SPARK_SAMPLING_MAX_LOGPROBS ||
		c->logprob_entry_count > SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES ||
		c->logprob_entry_count != c->token_count * c->logprob_stride) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (c->logprob_stride && !(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_LOGPROBS))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (c->status && (c->completion_flags || c->accepted_token_count || c->logprob_stride))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}
SparkStatus SparkServingAdapterValidateCompletion(const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingCompletion *completion) {
	SparkStatus status = SparkServingAdapterValidateDescriptor(descriptor);
	if (status) SPARK_RETURN(status);
	return adapter_validate_completion_shape(descriptor, completion);
}
static SparkStatus adapter_validate_residency_shape(const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelDriverResidencyToken *expected_residency, const SparkModelServingCompletion *completion) {
	SparkStatus status = adapter_validate_completion_shape(descriptor, completion);
	if (status) SPARK_RETURN(status);
	if (!expected_residency) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return !memcmp(expected_residency, &completion->residency, sizeof(*expected_residency))
		? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
}
SparkStatus SparkModelValidateCompletionResidency(const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelDriverResidencyToken *expected_residency, const SparkModelServingCompletion *completion) {
	SparkStatus status = SparkServingAdapterValidateDescriptor(descriptor);
	if (status) SPARK_RETURN(status);
	return adapter_validate_residency_shape(descriptor, expected_residency, completion);
}
static SparkStatus check_stage_tokens(const SparkModelServingAdapterDescriptor *d, uint32_t stage_index,
	uint32_t active_seq, uint32_t tps, const SparkModelServingCompletion *c) {
	uint32_t final_stage = d->stage_count - 1u;
	uint32_t has_tok = (c->completion_flags & SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS) != 0u;
	uint32_t parallel = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT) != 0u;
	uint32_t hybrid = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u;
	if (stage_index != final_stage && (!parallel || (hybrid && stage_index < d->stage_count - d->parallel_group_size)))
		return !has_tok && !c->tokens_per_sequence ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
	if (stage_index != final_stage && !has_tok && !c->tokens_per_sequence) return SPARK_STATUS_OK;
	if (!has_tok || !in_range(c->tokens_per_sequence, 1u, tps + d->max_speculative_token_count))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (active_seq <= UINT32_MAX / c->tokens_per_sequence && c->token_count == active_seq * c->tokens_per_sequence)
		return SPARK_STATUS_OK;
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}
static SparkStatus validate_stage_completion_shape(
	const SparkModelServingAdapterDescriptor *d, uint32_t stage_index,
	uint32_t work_kind, uint32_t active_sequence_count,
	uint32_t tokens_per_sequence, const SparkModelDriverResidencyToken *expected_residency,
	const SparkModelServingCompletion *c) {
	SparkStatus st = adapter_validate_residency_shape(d, expected_residency, c);
	if (st) SPARK_RETURN(st);
	if (stage_index >= d->stage_count ||
		!in_range(work_kind, SPARK_MODEL_SERVING_WORK_KIND_PREFILL, SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH) ||
		!in_range(active_sequence_count, 1u, d->max_active_sequence_count)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (tokens_per_sequence > SparkModelServingAdapterTokensPerSequenceLimit(d) ||
		(SparkModelServingWorkKindUsesRows(work_kind) && !tokens_per_sequence)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH &&
		!(d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH))
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if (c->status) return SPARK_STATUS_OK;
	if (!SparkModelServingWorkKindUsesRows(work_kind)) {
		uint32_t has_tok = (c->completion_flags & SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS) != 0u;
		return !has_tok && !tokens_per_sequence && !c->accepted_token_count && !c->tokens_per_sequence
			? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
	}
	return check_stage_tokens(d, stage_index, active_sequence_count, tokens_per_sequence, c);
}

SparkStatus SparkModelServingAdapterValidateStageCompletion(const SparkModelServingAdapterDescriptor *descriptor,
	uint32_t stage_index, uint32_t work_kind, uint32_t active_sequence_count, uint32_t tokens_per_sequence,
	const SparkModelDriverResidencyToken *expected_residency, const SparkModelServingCompletion *completion) {
	SparkStatus status = SparkServingAdapterValidateDescriptor(descriptor);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
    return(validate_stage_completion_shape(descriptor,stage_index,work_kind,active_sequence_count,
        tokens_per_sequence,expected_residency,completion));
}

SparkStatus SparkModelStageCompletionPrevalidated(
	const SparkModelServingAdapterDescriptor *descriptor, uint32_t stage_index,
	uint32_t work_kind, uint32_t active_sequence_count,
	uint32_t tokens_per_sequence, const SparkModelDriverResidencyToken *expected_residency,
	const SparkModelServingCompletion *completion) {
	if ( descriptor == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return(validate_stage_completion_shape(descriptor,stage_index,work_kind,active_sequence_count,
        tokens_per_sequence,expected_residency,completion));
}

static uint32_t SparkModelServingCompletionBound(uint32_t count,uint32_t capacity) {
	return(count < capacity ? count : capacity);
}

void SparkModelServingCompletionReset(SparkModelServingCompletion *completion) {
    memset(completion->token_ids,0,(size_t)SparkModelServingCompletionBound(completion->token_count,
        SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT) * sizeof(completion->token_ids[0]));
    memset(completion->logprobs,0,(size_t)SparkModelServingCompletionBound(completion->logprob_entry_count,
        SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES) * sizeof(completion->logprobs[0]));
    memset(completion->model_extension,0,SparkModelServingCompletionBound(completion->model_extension_bytes,
        SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES));
	memset(completion,0,offsetof(SparkModelServingCompletion,token_ids));
	completion->logprob_stride = 0u;
	completion->logprob_entry_count = 0u;
	completion->model_extension_kind = 0u;
	completion->model_extension_bytes = 0u;
	memset(&completion->queue_delay_ns,0,sizeof(*completion) - offsetof(SparkModelServingCompletion,queue_delay_ns));
}

void SparkModelServingCompletionCopy(SparkModelServingCompletion *destination,
    const SparkModelServingCompletion *source) {
	if ( destination == source ) return;
	SparkModelServingCompletionReset(destination);
	memcpy(destination,source,offsetof(SparkModelServingCompletion,token_ids));
    memcpy(destination->token_ids,source->token_ids,(size_t)SparkModelServingCompletionBound(source->token_count,
        SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT) * sizeof(source->token_ids[0]));
	destination->logprob_stride = source->logprob_stride;
	destination->logprob_entry_count = source->logprob_entry_count;
    memcpy(destination->logprobs,source->logprobs,(size_t)SparkModelServingCompletionBound(source->logprob_entry_count,
        SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES) * sizeof(source->logprobs[0]));
	destination->model_extension_kind = source->model_extension_kind;
	destination->model_extension_bytes = source->model_extension_bytes;
    memcpy(destination->model_extension,source->model_extension,
        SparkModelServingCompletionBound(source->model_extension_bytes,
        SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES));
    memcpy(&destination->queue_delay_ns,&source->queue_delay_ns,sizeof(*source) - offsetof(SparkModelServingCompletion,
        queue_delay_ns));
}

SparkStatus SparkModelFromSharedObject(const char *shared_object_path,
	uint32_t required_capability_flags, SparkModelServingAdapterDynamicLibrary *library) {
	SparkModelServingAdapterGetInterfaceFunction get_interface;
	const SparkModelServingAdapterInterface *adapter_interface;
	void *dynamic_library;
	SparkStatus status;
	if ( shared_object_path == 0 || library == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(library,0,sizeof(*library));
	dynamic_library = dlopen(shared_object_path,RTLD_NOW | RTLD_LOCAL);
	if ( dynamic_library == 0 ) {
		const char *reason = dlerror();
        fprintf(stderr,"model serving adapter: cannot load %s: %s\n",shared_object_path,
            reason != 0 ? reason : "no reason given");
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
    get_interface = (SparkModelServingAdapterGetInterfaceFunction)dlsym(dynamic_library,
        SPARK_MODEL_SERVING_ADAPTER_INTERFACE_SYMBOL);
	if ( get_interface == 0 ) {
		const char *reason = dlerror();
        fprintf(stderr,"model serving adapter: %s has no %s: %s\n",shared_object_path,
            SPARK_MODEL_SERVING_ADAPTER_INTERFACE_SYMBOL, reason != 0 ? reason : "no reason given");
		dlclose(dynamic_library);
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	adapter_interface = get_interface();
	status = SparkModelServingAdapterValidateInterface(adapter_interface,required_capability_flags);
	if ( status != SPARK_STATUS_OK ) {
		dlclose(dynamic_library);
		SPARK_RETURN(status);
	}
	library->dynamic_library = dynamic_library;
	library->adapter_interface = *adapter_interface;
	return(SPARK_STATUS_OK);
}

void SparkModelServingAdapterUnloadInterface(SparkModelServingAdapterDynamicLibrary *library) {
	if ( library == 0 ) return;
	if ( library->dynamic_library != 0 ) dlclose(library->dynamic_library);
	memset(library,0,sizeof(*library));
}

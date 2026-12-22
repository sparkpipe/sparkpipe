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

static uint32_t SparkModelServingAdapterTextIsPresent(const char *text)
{
	return(text != 0 && text[0] != '\0');
}

static uint32_t SparkModelServingAdapterSha256IsValid(const char *sha256)
{
	uint32_t index;
	if ( sha256 == 0 ) return(0u);
	for (index=0u; index<SPARK_MODEL_SERVING_ADAPTER_ARTIFACT_SHA256_LENGTH; index++)
		if ( !((sha256[index] >= '0' && sha256[index] <= '9') || (sha256[index] >= 'a' && sha256[index] <= 'f')) )
			return(0u);
	return(sha256[SPARK_MODEL_SERVING_ADAPTER_ARTIFACT_SHA256_LENGTH] == '\0');
}

typedef SparkStatus (*SparkModelServingAdapterDescriptorCheck)(const SparkModelServingAdapterDescriptor *descriptor);

static SparkStatus SparkDescriptorCheckAbi(const SparkModelServingAdapterDescriptor *descriptor)
{
    if ( descriptor->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION || descriptor->descriptor_bytes !=
        SPARK_MODEL_SERVING_ADAPTER_DESCRIPTOR_BYTES )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkDescriptorCheckCapabilityAndCountFields(const SparkModelServingAdapterDescriptor *descriptor)
{
    if ( (descriptor->capability_flags & ~SPARK_MODEL_SERVING_ADAPTER_KNOWN_CAPABILITIES) != 0u ||
        descriptor->stage_count == 0u || descriptor->stage_count > SPARK_MODEL_SERVING_ADAPTER_MAX_STAGE_COUNT ||
        descriptor->layer_count == 0u || descriptor->layer_count > SPARK_MODEL_SERVING_ADAPTER_MAX_LAYER_COUNT )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkDescriptorCheckParallelTransportHybridPairing(
    const SparkModelServingAdapterDescriptor *descriptor)
{
	uint32_t transport_set;
	transport_set = descriptor->capability_flags & (SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT |
		 SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HIDDEN_TRANSPORT);
	if ( transport_set == (SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT |
			 SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HIDDEN_TRANSPORT) && (descriptor->capability_flags &
		 SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u &&
		transport_set != (SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT |
			 SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HIDDEN_TRANSPORT) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkDescriptorCheckBoundaryAndCodecFields(const SparkModelServingAdapterDescriptor *descriptor)
{
    if ( descriptor->boundary_format != SPARK_MODEL_SERVING_BOUNDARY_FORMAT_BF16 ||
        descriptor->boundary_element_count == 0u || descriptor->boundary_element_bytes != sizeof(uint16_t) ||
        SparkWeightCodecIsKnown(descriptor->linear_weight_codec) == 0u ||
        SparkWeightCodecIsKnown(descriptor->expert_weight_codec) == 0u ||
        SparkWeightCodecIsKnown(descriptor->kv_cache_codec) == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkDescriptorCheckCapacityFields(const SparkModelServingAdapterDescriptor *descriptor)
{
    if ( descriptor->max_inflight_submission_count == 0u ||
        descriptor->max_inflight_submission_count > SPARK_MODEL_SERVING_ADAPTER_MAX_INFLIGHT_SUBMISSION_COUNT ||
        descriptor->max_active_sequence_count == 0u ||
        descriptor->max_active_sequence_count > SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT ||
        descriptor->max_input_row_count < descriptor->max_active_sequence_count ||
        descriptor->max_input_row_count > SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT ||
        descriptor->max_resident_sequence_count < descriptor->max_active_sequence_count ||
        descriptor->max_resident_sequence_count > SPARK_MODEL_SERVING_ADAPTER_MAX_RESIDENT_SEQUENCE_COUNT ||
        descriptor->max_output_token_count == 0u ||
        descriptor->max_output_token_count > SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkDescriptorCheckSpeculationPairing(const SparkModelServingAdapterDescriptor *descriptor)
{
    if ( ((descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATION) != 0u) !=
        (descriptor->max_speculative_token_count != 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY) != 0u &&
		((descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATION) == 0u ||
		 descriptor->max_speculative_token_count + 1u > SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE ||
		 descriptor->max_verify_row_count < descriptor->max_speculative_token_count + 1u ||
		 descriptor->max_verify_row_count > descriptor->max_input_row_count) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if ( (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY) == 0u &&
        descriptor->max_verify_row_count != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if ( ((descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_TREE_VERIFY) != 0u) !=
        (descriptor->tree_slot_grain != 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_TREE_VERIFY) != 0u &&
		(descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY) == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkDescriptorCheckDecodeChainRequirements(const SparkModelServingAdapterDescriptor *descriptor)
{
	if ( (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_RESIDENT_DECODE_CHAIN) != 0u &&
		(descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE) == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_RESIDENT_DECODE_CHAIN) != 0u &&
		descriptor->max_output_token_count < 2u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( descriptor->minimum_efficient_submission_row_count > descriptor->max_input_row_count )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkDescriptorCheckCacheBlockFields(const SparkModelServingAdapterDescriptor *descriptor)
{
	uint32_t hybrid;
	hybrid = (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u ? 1u : 0u;
	if ( descriptor->cache_block_token_count > SPARK_MODEL_SERVING_ADAPTER_MAX_CACHE_BLOCK_TOKEN_COUNT ||
		(hybrid == 0u && descriptor->parallel_group_size != 0u) || (hybrid != 0u && (descriptor->parallel_group_size < 2u ||
		 descriptor->parallel_group_size > descriptor->stage_count ||
		 descriptor->stage_count % descriptor->parallel_group_size != 0u)) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( descriptor->cache_block_token_count == 0u ) {
		fprintf(stderr,"serving adapter: required cache_block_token_count is zero\n");
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( descriptor->cache_checkpoint_token_count % descriptor->cache_block_token_count != 0u ) {
		fprintf(stderr,"serving adapter: cache_checkpoint_token_count %u is not a whole number of %u-token blocks\n",
			descriptor->cache_checkpoint_token_count,descriptor->cache_block_token_count);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkDescriptorCheckIdentityFields(const SparkModelServingAdapterDescriptor *descriptor)
{
    if ( SparkModelServingAdapterTextIsPresent(descriptor->adapter_id) == 0u ||
        SparkModelServingAdapterTextIsPresent(descriptor->model_id) == 0u ||
        SparkModelServingAdapterTextIsPresent(descriptor->model_revision) == 0u ||
        SparkModelServingAdapterTextIsPresent(descriptor->driver_program_name) == 0u ||
        SparkModelServingAdapterSha256IsValid(descriptor->artifact_sha256) == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkDescriptorCheckStageLayerTotals(const SparkModelServingAdapterDescriptor *descriptor)
{
	uint32_t group,group_count,hybrid,index,parallel,total;
	hybrid = (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u ? 1u : 0u;
	parallel = (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT) != 0u ? 1u : 0u;
	total = 0u;
	for (index=0u; index<descriptor->stage_count; index++) {
		if ( descriptor->stage_layer_counts[index] == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        if ( index + 1u < descriptor->stage_count && ((descriptor->boundary_sideband_kinds[index] != 0u) !=
            (descriptor->boundary_sideband_bytes_per_sequence[index] != 0u)) )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        if ( index + 1u == descriptor->stage_count && (descriptor->boundary_sideband_kinds[index] != 0u ||
            descriptor->boundary_sideband_bytes_per_sequence[index] != 0u) )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		total += descriptor->stage_layer_counts[index];
	}
	for (; index<SPARK_MODEL_SERVING_ADAPTER_MAX_STAGE_COUNT; index++)
        if ( descriptor->stage_layer_counts[index] != 0u || descriptor->boundary_sideband_kinds[index] != 0u ||
            descriptor->boundary_sideband_bytes_per_sequence[index] != 0u )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( hybrid != 0u ) {
		group_count = descriptor->stage_count / descriptor->parallel_group_size;
		total = 0u;
		for (group=0u; group<group_count; group++) {
			uint32_t group_layer_count;
			group_layer_count = descriptor->stage_layer_counts[
				group * descriptor->parallel_group_size];
			for (index=1u; index<descriptor->parallel_group_size; index++)
				if ( descriptor->stage_layer_counts[
					group * descriptor->parallel_group_size + index] != group_layer_count )
					SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
			total += group_layer_count;
		}
		return(total == descriptor->layer_count ? SPARK_STATUS_OK :
			SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( total == descriptor->layer_count ) return(SPARK_STATUS_OK);
	if ( parallel != 0u ) {
		for (index=0u; index<descriptor->stage_count; index++)
			if ( descriptor->stage_layer_counts[index] != descriptor->layer_count )
				SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		return(SPARK_STATUS_OK);
	}
	SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

static SparkStatus SparkDescriptorCheckRequiredCacheOperations(const SparkModelServingAdapterDescriptor *descriptor)
{
	if ( (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PREFIX_REUSE) == 0u ) {
        fprintf(stderr,
            "serving adapter %s refused: it does not restore cached prompt prefixes; prefix reuse is required (I23)\n",
            descriptor->adapter_id);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	if ( (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH) == 0u ) {
        fprintf(stderr,
            "serving adapter %s refused: it cannot serve publish-only frames, so decode checkpoints and the final partial block of a reply are never published; cache publication is required (I23)\n",descriptor->adapter_id);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	return(SPARK_STATUS_OK);
}

static const SparkModelServingAdapterDescriptorCheck SPARK_MODEL_SERVING_ADAPTER_DESCRIPTOR_CHECKS[] = {
	SparkDescriptorCheckAbi, SparkDescriptorCheckCapabilityAndCountFields,
	SparkDescriptorCheckParallelTransportHybridPairing, SparkDescriptorCheckBoundaryAndCodecFields,
	SparkDescriptorCheckCapacityFields, SparkDescriptorCheckSpeculationPairing,
	SparkDescriptorCheckDecodeChainRequirements, SparkDescriptorCheckCacheBlockFields,
	SparkDescriptorCheckIdentityFields, SparkDescriptorCheckStageLayerTotals, SparkDescriptorCheckRequiredCacheOperations,
};

SparkStatus SparkModelServingAdapterValidateDescriptor(const SparkModelServingAdapterDescriptor *descriptor)
{
	uint32_t index;
	if ( descriptor == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    for (index=0u; index<sizeof(SPARK_MODEL_SERVING_ADAPTER_DESCRIPTOR_CHECKS)/sizeof(
        SPARK_MODEL_SERVING_ADAPTER_DESCRIPTOR_CHECKS[0]); index++) {
		SparkStatus status = SPARK_MODEL_SERVING_ADAPTER_DESCRIPTOR_CHECKS[index](descriptor);
		if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	}
	return(SPARK_STATUS_OK);
}

SparkStatus SparkModelServingAdapterValidateRuntimeLimits(const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingRuntimeLimits *runtime_limits)
{
	SparkStatus status;
	uint32_t index;
	status = SparkModelServingAdapterValidateDescriptor(descriptor);
	if ( status != SPARK_STATUS_OK || runtime_limits == 0 )
		return(status != SPARK_STATUS_OK ? status : SPARK_STATUS_INVALID_ARGUMENT);
    if ( runtime_limits->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION || runtime_limits->descriptor_bytes !=
        SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    if ( runtime_limits->max_inflight_submission_count == 0u ||
        runtime_limits->max_inflight_submission_count > descriptor->max_inflight_submission_count ||
        runtime_limits->max_active_sequence_count == 0u ||
        runtime_limits->max_active_sequence_count > descriptor->max_active_sequence_count ||
        runtime_limits->max_input_row_count < runtime_limits->max_active_sequence_count ||
        runtime_limits->max_input_row_count > descriptor->max_input_row_count ||
        runtime_limits->resident_sequence_capacity < runtime_limits->max_active_sequence_count ||
        runtime_limits->resident_sequence_capacity > descriptor->max_resident_sequence_count )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( runtime_limits->kv_physical_page_capacity <
		 runtime_limits->max_active_sequence_count || runtime_limits->kv_logical_page_capacity <
		 runtime_limits->resident_sequence_capacity || runtime_limits->kv_physical_page_capacity >
		 runtime_limits->kv_logical_page_capacity || runtime_limits->output_vocabulary == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (index=0u; index<3u; index++)
		if ( runtime_limits->reserved[index] != 0u ) SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelServingAdapterMissingOperation(const SparkModelServingAdapterDescriptor *descriptor,
	const char *operation)
{
	fprintf(stderr,"serving adapter %s: missing required operation %s\n",descriptor->adapter_id,operation);
	SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

SparkStatus SparkModelServingAdapterValidateInterface(const SparkModelServingAdapterInterface *adapter_interface,
	uint32_t required_capability_flags)
{
	SparkStatus status;
	if ( adapter_interface == 0 || (required_capability_flags & ~SPARK_MODEL_SERVING_ADAPTER_KNOWN_CAPABILITIES) != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if ( adapter_interface->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
        adapter_interface->interface_bytes != SPARK_MODEL_SERVING_ADAPTER_INTERFACE_BYTES )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	status = SparkModelServingAdapterValidateDescriptor(adapter_interface->descriptor);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	if ( (adapter_interface->descriptor->capability_flags & required_capability_flags) != required_capability_flags )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
#define SPARK_REQUIRE_SERVING_OPERATION(member) \
	if ( adapter_interface->member == 0 ) \
		return(SparkModelServingAdapterMissingOperation(adapter_interface->descriptor,#member));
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

static uint32_t SparkModelServingAdapterLaneBlockIdentities(const SparkModelServingLane *lane,
	uint32_t cache_block_token_count, uint32_t verify)
{
	if ( cache_block_token_count == 0u || lane->context_token_count <= lane->sequence_position ) return(0u);
	if ( verify != 0u && (lane->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) == 0u )
        return(lane->context_token_count / cache_block_token_count -
            (uint32_t)(lane->sequence_position / cache_block_token_count));
	if ( (lane->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) == 0u ) return(0u);
    return((lane->context_token_count - 1u) / cache_block_token_count -
        (uint32_t)(lane->sequence_position / cache_block_token_count));
}

static uint32_t smsa_sha_nonzero(const SparkModelServingCacheIdentity *id)
{
    uint32_t i;
    uint32_t acc = 0u;
    for (i = 0u; i < sizeof(id->sha256); i++) {
        acc |= id->sha256[i];
    }
    return acc != 0u ? 1u : 0u;
}

static SparkStatus smsa_check_inactive_lane(const SparkModelServingLane *ln)
{
    SparkModelServingCacheIdentity zero_id;
    memset(&zero_id, 0, sizeof(zero_id));
    if (ln->request_id != 0u || ln->request_generation != 0u ||
        ln->step_generation != 0u || ln->sequence_id != 0u ||
        ln->sequence_position != 0u ||
        ln->resident_sequence_slot != SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT ||
        ln->context_token_count != 0u || ln->input_token_id != 0u ||
        ln->flags != 0u || ln->cache_prefix_token_count != 0u ||
        ln->cache_publish_token_count != 0u ||
        ln->cache_block_identity_first != 0u ||
        ln->cache_block_identity_count != 0u ||
        memcmp(&ln->cache_prefix_identity, &zero_id, sizeof(zero_id)) != 0 ||
        memcmp(&ln->cache_publish_identity, &zero_id, sizeof(zero_id)) != 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus smsa_check_lane_cache(
    const SparkModelServingSubmission *sub,
    const SparkModelServingLane *ln,
    uint32_t block_tokens,
    uint32_t *identities_io)
{
    uint32_t has_pfx_flag = (ln->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX) != 0u;
    uint32_t has_pub_flag = (ln->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u;
    uint32_t pfx_id = smsa_sha_nonzero(&ln->cache_prefix_identity);
    uint32_t pub_id = smsa_sha_nonzero(&ln->cache_publish_identity);
    uint32_t verify = (sub->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u;
    uint32_t expected_blocks;
    if (has_pfx_flag != (ln->cache_prefix_token_count != 0u) || has_pfx_flag != pfx_id) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ln->cache_prefix_token_count != 0u &&
        (block_tokens == 0u || ln->cache_prefix_token_count > ln->sequence_position)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (has_pub_flag != (ln->cache_publish_token_count != 0u) || has_pub_flag != pub_id) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (((ln->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS) != 0u && !has_pub_flag) ||
        ((ln->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED) != 0u &&
         (ln->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS) == 0u)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ln->cache_publish_token_count != 0u &&
        (block_tokens == 0u ||
         ln->cache_publish_token_count <= ln->cache_prefix_token_count ||
         ln->cache_publish_token_count > ln->context_token_count)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH) {
        uint32_t allowed = SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS |
            SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED;
        if ((ln->flags & ~allowed) != SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH ||
            ln->cache_publish_token_count != ln->context_token_count ||
            ln->sequence_position != ln->context_token_count) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
    }
    expected_blocks = SparkModelServingAdapterLaneBlockIdentities(ln, block_tokens, verify);
    if (ln->cache_block_identity_first != *identities_io ||
        ln->cache_block_identity_count != expected_blocks) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *identities_io += ln->cache_block_identity_count;
    return SPARK_STATUS_OK;
}

static SparkStatus smsa_check_lane_flags(
    const SparkModelServingSubmission *sub,
    uint32_t lane)
{
    uint32_t flags = sub->lanes[lane].flags;
    if ((flags & ~SPARK_MODEL_SERVING_LANE_KNOWN_FLAGS) != 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE && flags != 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE &&
        lane < sub->active_sequence_count &&
        (flags & SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN) == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus smsa_check_row_refs(
    const SparkModelServingSubmission *sub,
    uint32_t require_live_rows)
{
    uint64_t seen[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT / 64u + 1u];
    uint32_t row;
    uint32_t lane;
    memset(seen, 0, sizeof(seen));
    for (row = 0u; row < sub->row_count; row++) {
        lane = sub->row_lane_indices[row];
        if (lane >= sub->active_sequence_count ||
            sub->row_sequence_ids[row] != sub->lanes[lane].sequence_id) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
        seen[lane / 64u] |= UINT64_C(1) << (lane % 64u);
    }
    if (require_live_rows != 0u) {
        for (lane = 0u; lane < sub->active_sequence_count; lane++) {
            if ((seen[lane / 64u] & (UINT64_C(1) << (lane % 64u))) == 0u) {
                SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
            }
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus SparkModelServingAdapterValidateRows(
    const SparkModelServingSubmission *submission,
    uint32_t require_live_rows,
    uint32_t resident_sequence_capacity,
    uint32_t cache_block_token_count)
{
    uint64_t seen_slots[SPARK_MODEL_SERVING_ADAPTER_MAX_RESIDENT_SEQUENCE_COUNT / 64u + 1u];
    uint32_t lane;
    uint32_t identities = 0u;
    uint32_t cap = resident_sequence_capacity;
    if (cap > SPARK_MODEL_SERVING_ADAPTER_MAX_RESIDENT_SEQUENCE_COUNT) {
        cap = SPARK_MODEL_SERVING_ADAPTER_MAX_RESIDENT_SEQUENCE_COUNT;
    }
    memset(seen_slots, 0, ((size_t)(cap + 63u) / 64u) * sizeof(seen_slots[0]));
    for (lane = 0u; lane < submission->lane_count; lane++) {
        const SparkModelServingLane *ln = &submission->lanes[lane];
        uint32_t slot;
        SparkStatus st = smsa_check_lane_flags(submission, lane);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
        if (lane >= submission->active_sequence_count) {
            st = smsa_check_inactive_lane(ln);
            if (st != SPARK_STATUS_OK) {
                return st;
            }
            continue;
        }
        slot = ln->resident_sequence_slot;
        if (ln->request_id == 0u || ln->request_generation == 0u ||
            ln->step_generation == 0u || ln->sequence_id == 0u || slot >= cap ||
            (seen_slots[slot / 64u] & (UINT64_C(1) << (slot % 64u))) != 0u) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
        st = smsa_check_lane_cache(submission, ln, cache_block_token_count, &identities);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
        seen_slots[slot / 64u] |= UINT64_C(1) << (slot % 64u);
    }
    if (identities != submission->cache_block_identity_count ||
        (identities != 0u) != (submission->cache_block_identities != 0)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return smsa_check_row_refs(submission, require_live_rows);
}

static SparkStatus SparkModelServingAdapterFindLastRows(const SparkModelServingSubmission *submission,
    uint32_t *last_rows)
{
	uint8_t seen[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	uint64_t last_positions[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	uint32_t lane,row;
    if ( submission == 0 || last_rows == 0 || submission->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
        submission->descriptor_bytes != SPARK_MODEL_SERVING_SUBMISSION_BYTES || (submission->work_kind !=
        SPARK_MODEL_SERVING_WORK_KIND_PREFILL && submission->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE) ||
        submission->active_sequence_count == 0u ||
        submission->active_sequence_count > SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT ||
        submission->lane_count < submission->active_sequence_count ||
        submission->lane_count > SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT ||
        submission->row_count < submission->active_sequence_count ||
        submission->row_count > SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT || submission->lanes == 0 ||
        submission->row_lane_indices == 0 || submission->row_positions == 0 || submission->row_sequence_ids == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(seen,0,sizeof(seen));
	for (lane=0u; lane<submission->lane_count; lane++) {
		if ( (submission->lanes[lane].flags & ~SPARK_MODEL_SERVING_LANE_KNOWN_FLAGS) != 0u ||
			(lane >= submission->active_sequence_count && submission->lanes[lane].flags != 0u) )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ( lane >= submission->active_sequence_count ) continue;
		if ( submission->lanes[lane].sequence_id == 0u || submission->lanes[lane].context_token_count == 0u )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		last_rows[lane] = UINT32_MAX;
	}
	for (row=0u; row<submission->row_count; row++) {
		lane = submission->row_lane_indices[row];
        if ( lane >= submission->active_sequence_count || submission->row_sequence_ids[row] !=
            submission->lanes[lane].sequence_id )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ( seen[lane] == 0u && submission->row_positions[row] != submission->lanes[lane].sequence_position )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        if ( seen[lane] != 0u && (last_positions[lane] == UINT64_MAX || submission->row_positions[row] !=
            last_positions[lane] + 1u) )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		seen[lane] = 1u;
		last_positions[lane] = submission->row_positions[row];
		last_rows[lane] = row;
	}
	for (lane=0u; lane<submission->active_sequence_count; lane++)
        if ( seen[lane] == 0u || last_positions[lane] == UINT64_MAX || last_positions[lane] + 1u !=
            submission->lanes[lane].context_token_count )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkModelServingAdapterSelectEmitRows(const SparkModelServingSubmission *submission,
	uint32_t *emit_row_indices, uint32_t *emit_lane_indices, uint32_t emit_capacity, uint32_t *emit_count_out)
{
	uint32_t last_rows[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	uint32_t count,lane,row;
	SparkStatus status;
    if ( emit_count_out == 0 || ((emit_row_indices == 0) != (emit_lane_indices == 0)) || (emit_row_indices == 0 &&
        emit_capacity != 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*emit_count_out = 0u;
	status = SparkModelServingAdapterFindLastRows(submission,last_rows);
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

static SparkStatus SparkModelServingAdapterValidateSampling(const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingSubmission *submission)
{
	const SparkRowSampling *rule;
	uint32_t lane,stride = 0u;
	for (lane=0u; lane<submission->lane_count; lane++) {
		rule = &submission->lanes[lane].sampling;
		if ( SparkSamplingRuleValid(rule) == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        if ( SparkSamplingRuleNeedsDistribution(rule) != 0u && (lane >= submission->active_sequence_count ||
            SparkModelServingWorkKindUsesRows(submission->work_kind) == 0u) )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        if ( rule->inverse_temperature != 0.0f && (descriptor->capability_flags &
            SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING) == 0u )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
        if ( SparkSamplingRuleTruncates(rule) != 0u && (descriptor->capability_flags &
            SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING_TRUNCATION) == 0u )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		if ( rule->logprobs != 0u && (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_LOGPROBS) == 0u )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		stride = rule->logprobs > stride ? rule->logprobs : stride;
	}
    if ( stride != 0u && (uint64_t)submission->active_sequence_count * (submission->tokens_per_sequence > 1u ?
        submission->tokens_per_sequence : 1u) * stride > SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelServingAdapterValidateTreeRows(const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingSubmission *submission)
{
	SparkSpeculationTreeLayout layout;
	uint32_t row;
    if ( submission->active_sequence_count != 1u || submission->row_count == 0u ||
        submission->row_count > SPARK_MODEL_SERVING_ADAPTER_MAX_TREE_ROW_COUNT ||
        submission->tokens_per_sequence != submission->row_count || submission->row_parent_rows == 0 ||
            submission->row_slots == 0 ||
        submission->lanes[0].sequence_position > UINT32_MAX / 2u || submission->token_ids[0] !=
            submission->lanes[0].input_token_id )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (row=0u; row<submission->row_count; row++)
		if ( submission->row_lane_indices[row] != 0u || submission->token_ids[row] == SPARK_MODEL_SERVING_NO_TOKEN )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if ( SparkSpeculationTreeLayoutBuild(submission->row_parent_rows,submission->token_ids,submission->row_count,
        (uint32_t)submission->lanes[0].sequence_position,
			descriptor->tree_slot_grain,&layout) != SPARK_STATUS_OK ||
        SparkSpeculationTreeLayoutMatches(&layout,submission->row_positions,submission->row_slots,
            submission->row_count) != SPARK_STATUS_OK ||
		submission->lanes[0].context_token_count != layout.context )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( SparkModelServingVerifyPublishLane(submission) != UINT32_MAX )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelServingAdapterValidateVerifyRows(const SparkModelServingSubmission *submission)
{
	uint32_t counts[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT];
	uint32_t lane,row;
	memset(counts,0,sizeof(counts));
	for (lane=0u; lane<submission->active_sequence_count && lane<submission->row_count; lane++)
		if ( submission->row_lane_indices[lane] != lane ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (row=0u; row<submission->row_count; row++) {
		lane = submission->row_lane_indices[row];
		if ( lane >= submission->active_sequence_count || counts[lane] >= submission->tokens_per_sequence ||
			submission->row_positions[row] != submission->lanes[lane].sequence_position + counts[lane] ||
			(counts[lane] == 0u && submission->token_ids[row] != submission->lanes[lane].input_token_id) ||
			submission->token_ids[row] == SPARK_MODEL_SERVING_NO_TOKEN )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		counts[lane]++;
	}
	for (lane=0u; lane<submission->active_sequence_count; lane++)
        if ( counts[lane] == 0u || submission->lanes[lane].context_token_count !=
            submission->lanes[lane].sequence_position + counts[lane] )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( SparkModelServingVerifyPublishLane(submission) != UINT32_MAX ) {
        fprintf(stderr,
            "serving adapter: verify submission %llu refused: lane %u publishes cache blocks, and a verify frame's rows past the accepted ones are not part of the sequence\n",
			(unsigned long long)submission->submission_id,SparkModelServingVerifyPublishLane(submission));
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelServingAdapterValidateVerifyFlags(const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingSubmission *submission, uint32_t *verify_out, uint32_t *tree_out)
{
	const uint32_t verify = (submission->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u ? 1u : 0u;
	const uint32_t tree = (submission->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_TREE) != 0u ? 1u : 0u;
	*verify_out = verify;
	*tree_out = tree;
	if ( verify != 0u && submission->work_kind != SPARK_MODEL_SERVING_WORK_KIND_DECODE )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if ( verify != 0u && ((descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY) ==
        0u ||
		submission->tokens_per_sequence > descriptor->max_speculative_token_count + 1u) )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( verify != 0u && submission->row_count > descriptor->max_verify_row_count )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    if ( (tree != 0u && verify == 0u) || (tree != 0u) != (submission->row_parent_rows != 0) || (tree != 0u) !=
        (submission->row_slots != 0) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( tree != 0u && (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_TREE_VERIFY) == 0u )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	return(SPARK_STATUS_OK);
}

static SparkStatus smsa_check_sub_tokens_and_io(
    const SparkModelServingAdapterDescriptor *desc,
    const SparkModelServingSubmission *sub,
    uint32_t verify)
{
    uint32_t uses_rows = SparkModelServingWorkKindUsesRows(sub->work_kind);
    uint32_t total_out = 0u;
    uint32_t out_cap = verify != 0u
        ? SparkModelServingAdapterCompletionTokenCapacity(desc)
        : desc->max_output_token_count;
    if (uses_rows == 0u) {
        if (sub->tokens_per_sequence != 0u) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
    } else {
        uint32_t max_tps = verify != 0u
            ? SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE
            : SPARK_MODEL_SERVING_ADAPTER_MAX_TOKENS_PER_SEQUENCE;
        if (sub->tokens_per_sequence == 0u || sub->tokens_per_sequence > max_tps) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
        if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL &&
            sub->tokens_per_sequence != 1u) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
        if (verify == 0u && sub->tokens_per_sequence > 1u &&
            (desc->capability_flags &
             SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_RESIDENT_DECODE_CHAIN) == 0u) {
            SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
        }
    }
    if (sub->tokens_per_sequence != 0u) {
        total_out = sub->active_sequence_count <= UINT32_MAX / sub->tokens_per_sequence
            ? sub->active_sequence_count * sub->tokens_per_sequence : UINT32_MAX;
    }
    if (total_out > out_cap) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if ((sub->hidden_input_address != 0) != (sub->hidden_input_bytes != 0u) ||
        (sub->boundary_sideband_input_address != 0) !=
            (sub->boundary_sideband_input_bytes != 0u) ||
        (sub->hidden_output_address != 0) != (sub->hidden_output_bytes != 0u) ||
        (sub->boundary_sideband_output_address != 0) !=
            (sub->boundary_sideband_output_bytes != 0u)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus SparkModelServingAdapterValidateSubmissionShape(const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingSubmission *submission)
{
	uint32_t verify,tree;
	SparkStatus status;
	if ( submission == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if ( submission->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION || submission->descriptor_bytes !=
        SPARK_MODEL_SERVING_SUBMISSION_BYTES )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    if ( (submission->flags & ~SPARK_MODEL_SERVING_SUBMISSION_KNOWN_FLAGS) != 0u || submission->submission_id == 0u ||
        submission->control_generation == 0u || submission->transaction_id == 0u || submission->dispatch_generation ==
        0u || submission->request_generation == 0u || submission->step_generation == 0u ||
        submission->work_kind < SPARK_MODEL_SERVING_WORK_KIND_PREFILL ||
        submission->work_kind > SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH || submission->lane_count == 0u ||
        submission->lane_count > descriptor->max_active_sequence_count || submission->active_sequence_count == 0u ||
        submission->active_sequence_count > submission->lane_count || submission->lanes == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH &&
		(descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH) == 0u )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	status = SparkModelServingAdapterValidateVerifyFlags(descriptor,submission,&verify,&tree);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
    if ( submission->model_extension_bytes > SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES ||
        (submission->model_extension_bytes != 0u) != (submission->model_extension != 0) ||
        (submission->model_extension_bytes != 0u) != (submission->model_extension_kind != 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkModelServingAdapterValidateSampling(descriptor,submission);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	status = smsa_check_sub_tokens_and_io(descriptor, submission, verify);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if ( SparkModelServingWorkKindUsesRows(submission->work_kind) == 0u ) {
        if ( submission->row_count != 0u || submission->token_count != 0u || submission->new_token_count != 0u ||
            submission->hidden_input_address != 0 || submission->boundary_sideband_input_address != 0 ||
            submission->hidden_output_address != 0 || submission->boundary_sideband_output_address != 0 )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        return(SparkModelServingAdapterValidateRows(submission,0u,descriptor->max_resident_sequence_count,
            descriptor->cache_block_token_count));
	}
    if ( submission->row_count == 0u || submission->token_count != submission->row_count ||
        submission->new_token_count != submission->row_count ||
        submission->token_count > descriptor->max_input_row_count || submission->token_ids == 0 ||
        submission->row_lane_indices == 0 || submission->row_positions == 0 || submission->row_sequence_ids == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( verify != 0u ) {
        status = tree != 0u ? SparkModelServingAdapterValidateTreeRows(descriptor,
            submission) : SparkModelServingAdapterValidateVerifyRows(submission);
		if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	}
    return(SparkModelServingAdapterValidateRows(submission,1u,descriptor->max_resident_sequence_count,
        descriptor->cache_block_token_count));
}

SparkStatus SparkModelServingAdapterValidateSubmission(const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingSubmission *submission)
{
	SparkStatus status;
	status = SparkModelServingAdapterValidateDescriptor(descriptor);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	return(SparkModelServingAdapterValidateSubmissionShape(descriptor,submission));
}

static SparkStatus SparkModelServingAdapterValidateRuntimeCapacity(const SparkModelServingRuntimeLimits *runtime_limits,
	const SparkModelServingSubmission *submission)
{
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
	const SparkModelServingRuntimeLimits *runtime_limits, const SparkModelServingSubmission *submission)
{
	SparkStatus status;
	status = SparkModelServingAdapterValidateRuntimeLimits(descriptor,runtime_limits);
	if ( status == SPARK_STATUS_OK )
		status = SparkModelServingAdapterValidateSubmissionShape(descriptor,submission);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	return(SparkModelServingAdapterValidateRuntimeCapacity(runtime_limits,submission));
}

SparkStatus SparkModelServingAdapterValidateRuntimeSubmissionPrevalidated(
	const SparkModelServingAdapterDescriptor *descriptor, const SparkModelServingRuntimeLimits *runtime_limits,
	const SparkModelServingSubmission *submission)
{
	SparkStatus status;
	if ( descriptor == 0 || runtime_limits == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkModelServingAdapterValidateSubmissionShape(descriptor,submission);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	return(SparkModelServingAdapterValidateRuntimeCapacity(runtime_limits,submission));
}

SparkStatus SparkModelServingAdapterPrepareSubmission(const SparkModelServingAdapterInterface *adapter_interface,
	void *adapter_state, const SparkModelServingSubmission *submission)
{
	SparkStatus status;
    if ( adapter_interface == 0 || adapter_interface->descriptor == 0 || adapter_interface->validate_submission == 0 ||
        adapter_state == 0 || submission == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = adapter_interface->validate_submission(adapter_state,submission);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	if ( adapter_interface->prefetch == 0 ) SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	return(adapter_interface->prefetch(adapter_state,submission,1u));
}

SparkStatus SparkModelServingAdapterResolvePrefetch(const SparkModelServingAdapterInterface *adapter_interface,
	void *adapter_state, const SparkModelServingSubmission *submission, uint32_t resolution)
{
	SparkStatus status;
	if ( adapter_interface == 0 || adapter_interface->descriptor == 0 || adapter_state == 0 || submission == 0 ||
		(resolution != SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_COMMIT &&
		 resolution != SPARK_MODEL_SERVING_PREFETCH_RESOLUTION_ABORT) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( adapter_interface->resolve_prefetch == 0 ) SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	status = adapter_interface->resolve_prefetch(adapter_state,submission, resolution);
	if ( status == SPARK_STATUS_BUSY || status == SPARK_STATUS_PENDING )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SPARK_RETURN(status);
}

SparkStatus SparkModelServingAdapterBuildDriverCacheLanes(const SparkModelServingSubmission *submission,
	SparkModelDriverCacheLane *cache_lanes, uint32_t cache_lane_capacity, uint32_t *cache_lane_count_out)
{
	SparkModelDriverCacheLane *destination;
	const SparkModelServingLane *source;
	uint32_t lane;
	if ( cache_lane_count_out == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*cache_lane_count_out = 0u;
	if ( submission == 0 || cache_lanes == 0 || submission->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		submission->descriptor_bytes != SPARK_MODEL_SERVING_SUBMISSION_BYTES || submission->active_sequence_count == 0u ||
		submission->active_sequence_count > cache_lane_capacity || submission->lanes == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (lane=0u; lane<submission->active_sequence_count; lane++) {
		source = &submission->lanes[lane];
		destination = &cache_lanes[lane];
		memset(destination,0,sizeof(*destination));
		destination->sequence_id = source->sequence_id;
		destination->sequence_position = source->sequence_position;
		destination->request_generation = source->request_generation;
		destination->step_generation = source->step_generation;
		destination->resident_sequence_slot = source->resident_sequence_slot;
		destination->context_token_count = source->context_token_count;
		if ( submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE )
			destination->flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_RELEASE;
		else {
			destination->prefix_token_count = source->cache_prefix_token_count;
			destination->publish_token_count = source->cache_publish_token_count;
			memcpy(&destination->prefix_identity,&source->cache_prefix_identity,sizeof(destination->prefix_identity));
			memcpy(&destination->publish_identity,&source->cache_publish_identity,sizeof(destination->publish_identity));
			destination->block_identity_count = source->cache_block_identity_count;
			destination->block_identities = source->cache_block_identity_count != 0u ?
                (const SparkModelDriverCacheIdentity *)(const void *)(submission->cache_block_identities +
                    source->cache_block_identity_first) : 0;
			if ( (source->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX) != 0u )
				destination->flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX;
			if ( (source->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u )
				destination->flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH;
			if ( (source->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS) != 0u )
				destination->flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS;
			if ( (source->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED) != 0u )
				destination->flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STAGED;
			if ( (submission->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u )
				destination->flags |= SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_VERIFY;
		}
		if ( SparkModelDriverCacheLaneIsValid(destination) == 0u )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*cache_lane_count_out = submission->active_sequence_count;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkModelServingAdapterValidateCompletionShape(const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingCompletion *completion)
{
	uint32_t has_tokens,has_extension;
	if ( completion == 0 ) return(SPARK_STATUS_INVALID_ARGUMENT);
    if ( completion->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION || completion->descriptor_bytes !=
        SPARK_MODEL_SERVING_COMPLETION_BYTES )
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    if ( completion->submission_id == 0u || completion->control_generation == 0u || completion->transaction_id == 0u ||
        completion->dispatch_generation == 0u || completion->request_generation == 0u || completion->step_generation ==
        0u || completion->status > SPARK_STATUS_MAXIMUM || (completion->completion_flags &
        ~SPARK_MODEL_SERVING_COMPLETION_KNOWN_FLAGS) != 0u ||
        completion->token_count > SparkModelServingAdapterCompletionTokenCapacity(descriptor) ||
        completion->tokens_per_sequence > SparkModelServingAdapterTokensPerSequenceLimit(descriptor) ||
        completion->model_extension_bytes > SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	has_tokens = (completion->completion_flags & SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS) != 0u;
	has_extension = (completion->completion_flags & SPARK_MODEL_SERVING_COMPLETION_FLAG_MODEL_EXTENSION) != 0u;
    if ( has_tokens != (completion->token_count != 0u) || has_tokens != (completion->tokens_per_sequence != 0u) ||
        (completion->tokens_per_sequence != 0u && completion->token_count % completion->tokens_per_sequence != 0u) ||
        has_extension != (completion->model_extension_bytes != 0u) || (completion->model_extension_bytes == 0u &&
        completion->model_extension_kind != 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if ( completion->logprob_stride > SPARK_SAMPLING_MAX_LOGPROBS ||
        completion->logprob_entry_count > SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES ||
		completion->logprob_entry_count != completion->token_count * completion->logprob_stride ||
        (completion->logprob_stride != 0u && (descriptor->capability_flags &
            SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_LOGPROBS) == 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if ( completion->status != SPARK_STATUS_OK && (completion->completion_flags != 0u ||
        completion->accepted_token_count != 0u || completion->logprob_stride != 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkModelServingAdapterValidateCompletion(const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelServingCompletion *completion)
{
	SparkStatus status;
	status = SparkModelServingAdapterValidateDescriptor(descriptor);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	return(SparkModelServingAdapterValidateCompletionShape(descriptor,completion));
}

static SparkStatus SparkModelServingAdapterValidateResidencyShape(const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelDriverResidencyToken *expected_residency, const SparkModelServingCompletion *completion)
{
	SparkStatus status;
	status = SparkModelServingAdapterValidateCompletionShape(descriptor,completion);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	if ( expected_residency == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return(memcmp(expected_residency,&completion->residency,
        sizeof(*expected_residency)) == 0 ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR);
}

SparkStatus SparkModelServingAdapterValidateCompletionResidency(const SparkModelServingAdapterDescriptor *descriptor,
	const SparkModelDriverResidencyToken *expected_residency, const SparkModelServingCompletion *completion)
{
	SparkStatus status;
	status = SparkModelServingAdapterValidateDescriptor(descriptor);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
	return(SparkModelServingAdapterValidateResidencyShape(descriptor,expected_residency,completion));
}

static SparkStatus SparkModelServingAdapterValidateStageCompletionShape(
	const SparkModelServingAdapterDescriptor *descriptor, uint32_t stage_index,
	uint32_t work_kind, uint32_t active_sequence_count,
	uint32_t tokens_per_sequence, const SparkModelDriverResidencyToken *expected_residency,
	const SparkModelServingCompletion *completion)
{
	SparkStatus status;
	uint32_t final_stage,has_tokens,parallel,hybrid;
	status = SparkModelServingAdapterValidateResidencyShape(descriptor,expected_residency,completion);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
    if ( stage_index >= descriptor->stage_count || work_kind < SPARK_MODEL_SERVING_WORK_KIND_PREFILL ||
        work_kind > SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH || active_sequence_count == 0u ||
        active_sequence_count > descriptor->max_active_sequence_count ||
        tokens_per_sequence > SparkModelServingAdapterTokensPerSequenceLimit(descriptor) ||
        (SparkModelServingWorkKindUsesRows(work_kind) != 0u && tokens_per_sequence == 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( work_kind == SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH &&
		(descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH) == 0u )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	has_tokens = (completion->completion_flags & SPARK_MODEL_SERVING_COMPLETION_FLAG_TOKEN_IDS) != 0u;
	if ( completion->status != SPARK_STATUS_OK ) return(SPARK_STATUS_OK);
	if ( SparkModelServingWorkKindUsesRows(work_kind) == 0u )
        return(has_tokens == 0u && tokens_per_sequence == 0u && completion->accepted_token_count == 0u &&
            completion->tokens_per_sequence == 0u ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR);
	final_stage = descriptor->stage_count - 1u;
	parallel = (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT) != 0u ? 1u : 0u;
	hybrid = (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u ? 1u : 0u;
	if ( stage_index != final_stage && (parallel == 0u ||
		(hybrid != 0u && stage_index < descriptor->stage_count - descriptor->parallel_group_size)) )
		return(has_tokens == 0u && completion->tokens_per_sequence == 0u ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR);
	if ( stage_index != final_stage && has_tokens == 0u && completion->tokens_per_sequence == 0u )
		return(SPARK_STATUS_OK);
	if ( has_tokens != 0u && completion->tokens_per_sequence >= 1u &&
		completion->tokens_per_sequence <= tokens_per_sequence + descriptor->max_speculative_token_count &&
		active_sequence_count <= UINT32_MAX / completion->tokens_per_sequence &&
		completion->token_count == active_sequence_count * completion->tokens_per_sequence )
		return(SPARK_STATUS_OK);
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

SparkStatus SparkModelServingAdapterValidateStageCompletion(const SparkModelServingAdapterDescriptor *descriptor,
	uint32_t stage_index, uint32_t work_kind, uint32_t active_sequence_count, uint32_t tokens_per_sequence,
	const SparkModelDriverResidencyToken *expected_residency, const SparkModelServingCompletion *completion)
{
	SparkStatus status;
	status = SparkModelServingAdapterValidateDescriptor(descriptor);
	if ( status != SPARK_STATUS_OK ) SPARK_RETURN(status);
    return(SparkModelServingAdapterValidateStageCompletionShape(descriptor,stage_index,work_kind,active_sequence_count,
        tokens_per_sequence,expected_residency,completion));
}

SparkStatus SparkModelServingAdapterValidateStageCompletionPrevalidated(
	const SparkModelServingAdapterDescriptor *descriptor, uint32_t stage_index,
	uint32_t work_kind, uint32_t active_sequence_count,
	uint32_t tokens_per_sequence, const SparkModelDriverResidencyToken *expected_residency,
	const SparkModelServingCompletion *completion)
{
	if ( descriptor == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return(SparkModelServingAdapterValidateStageCompletionShape(descriptor,stage_index,work_kind,active_sequence_count,
        tokens_per_sequence,expected_residency,completion));
}

static uint32_t SparkModelServingCompletionBound(uint32_t count,uint32_t capacity)
{
	return(count < capacity ? count : capacity);
}

void SparkModelServingCompletionReset(SparkModelServingCompletion *completion)
{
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
    const SparkModelServingCompletion *source)
{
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

SparkStatus SparkModelServingAdapterLoadInterfaceFromSharedObject(const char *shared_object_path,
	uint32_t required_capability_flags, SparkModelServingAdapterDynamicLibrary *library)
{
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
            SPARK_MODEL_SERVING_ADAPTER_INTERFACE_SYMBOL,
			reason != 0 ? reason : "no reason given");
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

void SparkModelServingAdapterUnloadInterface(SparkModelServingAdapterDynamicLibrary *library)
{
	if ( library == 0 ) return;
	if ( library->dynamic_library != 0 )
		dlclose(library->dynamic_library);
	memset(library,0,sizeof(*library));
}

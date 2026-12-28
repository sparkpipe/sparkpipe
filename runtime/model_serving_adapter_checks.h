#pragma once

#include "sparkpipe/spark_model_serving_adapter.h"
#include "sparkpipe/spark_speculation_tree_frame.h"

#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_model_driver_support.h"

typedef SparkStatus (*SparkServingDescCheck)(const SparkModelServingAdapterDescriptor *d);

static inline uint32_t smsa_has_text(const char *t)
{
	return t != 0 && t[0] != '\0';
}

static inline uint32_t smsa_hex_char(char c)
{
	if (c >= '0' && c <= '9') return 1u;
	return (c >= 'a' && c <= 'f') ? 1u : 0u;
}

static inline uint32_t smsa_valid_sha(const char *sha)
{
	uint32_t i;
	if (sha == 0) return 0u;
	for (i = 0u; i < SPARK_MODEL_SERVING_ADAPTER_ARTIFACT_SHA256_LENGTH; i++) {
		if (smsa_hex_char(sha[i]) == 0u) return 0u;
	}
	return sha[SPARK_MODEL_SERVING_ADAPTER_ARTIFACT_SHA256_LENGTH] == '\0';
}

static inline SparkStatus smsa_chk_abi(const SparkModelServingAdapterDescriptor *d)
{
	if (d->abi_version != SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION ||
		d->descriptor_bytes != SPARK_MODEL_SERVING_ADAPTER_DESCRIPTOR_BYTES)
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_caps(const SparkModelServingAdapterDescriptor *d)
{
	if ((d->capability_flags & ~SPARK_MODEL_SERVING_ADAPTER_KNOWN_CAPABILITIES) != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (d->stage_count == 0u || d->stage_count > SPARK_MODEL_SERVING_ADAPTER_MAX_STAGE_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (d->layer_count == 0u || d->layer_count > SPARK_MODEL_SERVING_ADAPTER_MAX_LAYER_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_hybrid(const SparkModelServingAdapterDescriptor *d)
{
	uint32_t pair = SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HIDDEN_TRANSPORT;
	uint32_t tset = d->capability_flags & pair;
	uint32_t hyb = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u;
	if ((tset == pair && hyb == 0u) || (hyb != 0u && tset != pair))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_boundary(const SparkModelServingAdapterDescriptor *d)
{
	if (d->boundary_format != SPARK_MODEL_SERVING_BOUNDARY_FORMAT_BF16 ||
		d->boundary_element_count == 0u || d->boundary_element_bytes != sizeof(uint16_t))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (SparkWeightCodecIsKnown(d->linear_weight_codec) == 0u ||
		SparkWeightCodecIsKnown(d->expert_weight_codec) == 0u ||
		SparkWeightCodecIsKnown(d->kv_cache_codec) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_capacity(const SparkModelServingAdapterDescriptor *d)
{
	if (d->max_inflight_submission_count == 0u ||
		d->max_inflight_submission_count > SPARK_MODEL_SERVING_ADAPTER_MAX_INFLIGHT_SUBMISSION_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (d->max_active_sequence_count == 0u ||
		d->max_active_sequence_count > SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (d->max_input_row_count < d->max_active_sequence_count ||
		d->max_input_row_count > SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (d->max_resident_sequence_count < d->max_active_sequence_count ||
		d->max_resident_sequence_count > SPARK_MODEL_SERVING_ADAPTER_MAX_RESIDENT_SEQUENCE_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (d->max_output_token_count == 0u ||
		d->max_output_token_count > SPARK_MODEL_SERVING_ADAPTER_MAX_OUTPUT_TOKEN_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_spec(const SparkModelServingAdapterDescriptor *d)
{
	uint32_t spec = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATION) != 0u;
	uint32_t sver = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SPECULATIVE_VERIFY) != 0u;
	uint32_t tree = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_TREE_VERIFY) != 0u;
	if (spec != (d->max_speculative_token_count != 0u)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sver != 0u) {
		uint32_t min_v = d->max_speculative_token_count + 1u;
		if (spec == 0u || min_v > SPARK_MODEL_SERVING_ADAPTER_MAX_VERIFY_TOKENS_PER_SEQUENCE)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if (d->max_verify_row_count < min_v || d->max_verify_row_count > d->max_input_row_count)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	} else if (d->max_verify_row_count != 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (tree != (d->tree_slot_grain != 0u) || (tree != 0u && sver == 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_chain(const SparkModelServingAdapterDescriptor *d)
{
	uint32_t chain = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_RESIDENT_DECODE_CHAIN) != 0u;
	uint32_t lease = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CONTINUE_LEASE) != 0u;
	if (chain != 0u && (lease == 0u || d->max_output_token_count < 2u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (d->minimum_efficient_submission_row_count > d->max_input_row_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_cache_blk(const SparkModelServingAdapterDescriptor *d)
{
	uint32_t hyb = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u;
	uint32_t pgs = d->parallel_group_size;
	if (d->cache_block_token_count > SPARK_MODEL_SERVING_ADAPTER_MAX_CACHE_BLOCK_TOKEN_COUNT)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (hyb == 0u && pgs != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (hyb != 0u && (pgs < 2u || pgs > d->stage_count))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (hyb != 0u && d->stage_count % pgs != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (d->cache_block_token_count == 0u) {
		fprintf(stderr, "serving adapter: required cache_block_token_count is zero\n");
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (d->cache_checkpoint_token_count % d->cache_block_token_count != 0u) {
		fprintf(stderr, "serving adapter: cache_checkpoint_token_count %u is not a whole number of %u-token blocks\n",
			d->cache_checkpoint_token_count, d->cache_block_token_count);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_identity(const SparkModelServingAdapterDescriptor *d)
{
	if (smsa_has_text(d->adapter_id) == 0u || smsa_has_text(d->model_id) == 0u ||
		smsa_has_text(d->model_revision) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (smsa_has_text(d->driver_program_name) == 0u || smsa_valid_sha(d->artifact_sha256) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_stage_arr(const SparkModelServingAdapterDescriptor *d, uint32_t *tot_out)
{
	uint32_t i;
	uint32_t tot = 0u;
	for (i = 0u; i < d->stage_count; i++) {
		uint32_t k = d->boundary_sideband_kinds[i] != 0u;
		uint32_t b = d->boundary_sideband_bytes_per_sequence[i] != 0u;
		if (d->stage_layer_counts[i] == 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if (i + 1u < d->stage_count && k != b) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if (i + 1u == d->stage_count && (k != 0u || b != 0u)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		tot += d->stage_layer_counts[i];
	}
	for (; i < SPARK_MODEL_SERVING_ADAPTER_MAX_STAGE_COUNT; i++) {
		if (d->stage_layer_counts[i] != 0u || d->boundary_sideband_kinds[i] != 0u ||
			d->boundary_sideband_bytes_per_sequence[i] != 0u)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*tot_out = tot;
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_hybrid_tot(const SparkModelServingAdapterDescriptor *d)
{
	uint32_t g;
	uint32_t i;
	uint32_t pgs = d->parallel_group_size;
	uint32_t gcnt = d->stage_count / pgs;
	uint32_t tot = 0u;
	for (g = 0u; g < gcnt; g++) {
		uint32_t base = g * pgs;
		uint32_t gl = d->stage_layer_counts[base];
		for (i = 1u; i < pgs; i++) {
			if (d->stage_layer_counts[base + i] != gl) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		tot += gl;
	}
	return tot == d->layer_count ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
}

static inline SparkStatus smsa_chk_stage_tot(const SparkModelServingAdapterDescriptor *d)
{
	uint32_t i;
	uint32_t tot = 0u;
	SparkStatus st = smsa_chk_stage_arr(d, &tot);
	if (st != SPARK_STATUS_OK) return st;
	if ((d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u)
		return smsa_chk_hybrid_tot(d);
	if (tot == d->layer_count) return SPARK_STATUS_OK;
	if ((d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (i = 0u; i < d->stage_count; i++) {
		if (d->stage_layer_counts[i] != d->layer_count) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_req_cache(const SparkModelServingAdapterDescriptor *d)
{
	if ((d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PREFIX_REUSE) == 0u) {
		fprintf(stderr,
			"serving adapter %s refused: it does not restore cached prompt prefixes; prefix reuse is required (I23)\n",
			d->adapter_id);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	if ((d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_CACHE_PUBLISH) == 0u) {
		fprintf(stderr,
			"serving adapter %s refused: it cannot serve publish-only frames, so decode checkpoints and the "
			"final partial block of a reply are never published; cache publication is required (I23)\n",
			d->adapter_id);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	return SPARK_STATUS_OK;
}

static inline uint32_t smsa_lane_blocks(const SparkModelServingLane *ln, uint32_t blk_tok, uint32_t verify)
{
	uint32_t pub = (ln->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u;
	uint32_t base;
	if (blk_tok == 0u || ln->context_token_count <= ln->sequence_position) return 0u;
	base = (uint32_t)(ln->sequence_position / blk_tok);
	if (verify != 0u && pub == 0u) return ln->context_token_count / blk_tok - base;
	if (pub == 0u) return 0u;
	return (ln->context_token_count - 1u) / blk_tok - base;
}

static inline uint32_t smsa_sha_nonzero(const SparkModelServingCacheIdentity *id)
{
	uint32_t i;
	uint32_t acc = 0u;
	for (i = 0u; i < sizeof(id->sha256); i++) acc |= id->sha256[i];
	return acc != 0u ? 1u : 0u;
}

static inline SparkStatus smsa_chk_idle_lane(const SparkModelServingLane *ln)
{
	if (ln->request_id != 0u || ln->request_generation != 0u || ln->step_generation != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (ln->sequence_id != 0u || ln->sequence_position != 0u || ln->context_token_count != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (ln->resident_sequence_slot != SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT ||
		ln->input_token_id != 0u || ln->flags != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (ln->cache_prefix_token_count != 0u || ln->cache_publish_token_count != 0u ||
		ln->cache_block_identity_first != 0u || ln->cache_block_identity_count != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (smsa_sha_nonzero(&ln->cache_prefix_identity) != 0u ||
		smsa_sha_nonzero(&ln->cache_publish_identity) != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_pub_kind(
	const SparkModelServingSubmission *sub, const SparkModelServingLane *ln)
{
	uint32_t allow;
	if (sub->work_kind != SPARK_MODEL_SERVING_WORK_KIND_CACHE_PUBLISH) return SPARK_STATUS_OK;
	allow = SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS |
		SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED;
	if ((ln->flags & ~allow) != SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (ln->cache_publish_token_count != ln->context_token_count ||
		ln->sequence_position != ln->context_token_count)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_pub_bounds(
	const SparkModelServingSubmission *sub, const SparkModelServingLane *ln, uint32_t blk_tok)
{
	uint32_t pub = (ln->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u;
	uint32_t sl = (ln->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STATELESS) != 0u;
	uint32_t stg = (ln->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_STAGED) != 0u;
	if ((sl != 0u && pub == 0u) || (stg != 0u && sl == 0u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (ln->cache_publish_token_count != 0u &&
		(blk_tok == 0u || ln->cache_publish_token_count <= ln->cache_prefix_token_count ||
		 ln->cache_publish_token_count > ln->context_token_count))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return smsa_chk_pub_kind(sub, ln);
}

static inline SparkStatus smsa_chk_lane_cache(
	const SparkModelServingSubmission *sub, const SparkModelServingLane *ln,
	uint32_t blk_tok, uint32_t *ids_io)
{
	uint32_t pfx = (ln->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PREFIX) != 0u;
	uint32_t pub = (ln->flags & SPARK_MODEL_SERVING_LANE_FLAG_CACHE_PUBLISH) != 0u;
	uint32_t verify = (sub->flags & SPARK_MODEL_SERVING_SUBMISSION_FLAG_VERIFY) != 0u;
	uint32_t exp_blk;
	SparkStatus st;
	if (pfx != (ln->cache_prefix_token_count != 0u) || pfx != smsa_sha_nonzero(&ln->cache_prefix_identity))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (ln->cache_prefix_token_count != 0u &&
		(blk_tok == 0u || ln->cache_prefix_token_count > ln->sequence_position))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (pub != (ln->cache_publish_token_count != 0u) || pub != smsa_sha_nonzero(&ln->cache_publish_identity))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	st = smsa_chk_pub_bounds(sub, ln, blk_tok);
	if (st != SPARK_STATUS_OK) return st;
	exp_blk = smsa_lane_blocks(ln, blk_tok, verify);
	if (ln->cache_block_identity_first != *ids_io || ln->cache_block_identity_count != exp_blk)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*ids_io += ln->cache_block_identity_count;
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_lane_flags(const SparkModelServingSubmission *sub, uint32_t lane)
{
	uint32_t flg = sub->lanes[lane].flags;
	if ((flg & ~SPARK_MODEL_SERVING_LANE_KNOWN_FLAGS) != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE && flg != 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (sub->work_kind == SPARK_MODEL_SERVING_WORK_KIND_DECODE && lane < sub->active_sequence_count &&
		(flg & SPARK_MODEL_SERVING_LANE_FLAG_OUTPUT_TOKEN) == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_row_refs(const SparkModelServingSubmission *sub, uint32_t req_live)
{
	uint64_t seen[SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT / 64u + 1u];
	uint32_t row;
	uint32_t lane;
	memset(seen, 0, sizeof(seen));
	for (row = 0u; row < sub->row_count; row++) {
		lane = sub->row_lane_indices[row];
		if (lane >= sub->active_sequence_count || sub->row_sequence_ids[row] != sub->lanes[lane].sequence_id)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		seen[lane / 64u] |= UINT64_C(1) << (lane % 64u);
	}
	if (req_live == 0u) return SPARK_STATUS_OK;
	for (lane = 0u; lane < sub->active_sequence_count; lane++) {
		if ((seen[lane / 64u] & (UINT64_C(1) << (lane % 64u))) == 0u)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_active_lane(
	const SparkModelServingLane *ln, uint32_t cap, uint64_t *seen_slots)
{
	uint32_t slot = ln->resident_sequence_slot;
	uint64_t mask;
	if (ln->request_id == 0u || ln->request_generation == 0u || ln->step_generation == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (ln->sequence_id == 0u || slot >= cap)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	mask = UINT64_C(1) << (slot % 64u);
	if ((seen_slots[slot / 64u] & mask) != 0u) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	seen_slots[slot / 64u] |= mask;
	return SPARK_STATUS_OK;
}

static inline SparkStatus smsa_chk_one_lane(
	const SparkModelServingSubmission *sub, uint32_t lane, uint32_t cap, uint64_t *seen_slots)
{
	const SparkModelServingLane *ln = &sub->lanes[lane];
	SparkStatus st = smsa_chk_lane_flags(sub, lane);
	if (st != SPARK_STATUS_OK) return st;
	if (lane >= sub->active_sequence_count) return smsa_chk_idle_lane(ln);
	return smsa_chk_active_lane(ln, cap, seen_slots);
}

static inline SparkStatus smsa_val_rows(
	const SparkModelServingSubmission *sub, uint32_t req_live, uint32_t res_cap, uint32_t blk_tok)
{
	uint64_t seen_slots[SPARK_MODEL_SERVING_ADAPTER_MAX_RESIDENT_SEQUENCE_COUNT / 64u + 1u];
	uint32_t lane;
	uint32_t ids = 0u;
	uint32_t cap = res_cap > SPARK_MODEL_SERVING_ADAPTER_MAX_RESIDENT_SEQUENCE_COUNT
		? SPARK_MODEL_SERVING_ADAPTER_MAX_RESIDENT_SEQUENCE_COUNT : res_cap;
	memset(seen_slots, 0, ((size_t)(cap + 63u) / 64u) * sizeof(seen_slots[0]));
	for (lane = 0u; lane < sub->lane_count; lane++) {
		SparkStatus st = smsa_chk_one_lane(sub, lane, cap, seen_slots);
		if (st == SPARK_STATUS_OK && lane < sub->active_sequence_count)
			st = smsa_chk_lane_cache(sub, &sub->lanes[lane], blk_tok, &ids);
		if (st != SPARK_STATUS_OK) return st;
	}
	if (ids != sub->cache_block_identity_count || (ids != 0u) != (sub->cache_block_identities != 0))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return smsa_chk_row_refs(sub, req_live);
}

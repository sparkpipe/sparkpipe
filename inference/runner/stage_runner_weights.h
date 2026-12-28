#pragma once

#include <fcntl.h>
#include "sparkpipe/spark_sha256.h"
#include "inference/runner/stage_runner_graph.h"

static SparkStatus SparkStageRunnerReleaseLease(SparkStageRunnerState *state)
{
	if ( state->lease_sets == 0 )
		return SPARK_STATUS_OK;
	SparkWeightdMap *map = state->lazy_pack != 0 ? state->lazy_pack->map : 0;
	const SparkStatus status = SparkWeightdLeaseSetsReleaseAll(
		state->lease_sets, map, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
	if ( status == SPARK_STATUS_OK )
		state->lease_address = 0;
	return status;
}

static SparkStatus StageRunnerLeaseTensorBase(
	SparkStageRunnerState *state, uint32_t layer, SparkWeightdExpertKey *keys, uint32_t *count)
{
	if ( state->geometry.lease_tensor_base == 0u || (*count != 0u && keys[0].expert == 0u) )
		return SPARK_STATUS_OK;
	if ( *count >= state->geometry.experts + 1u )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memmove(&keys[1], &keys[0], (size_t)*count * sizeof(keys[0]));
	keys[0].layer = layer;
	keys[0].expert = 0u;
	(*count)++;
	return SPARK_STATUS_OK;
}

static void StageRunnerLeaseTiming(
	SparkStageRunnerState *state, uint64_t started, uint64_t waited, uint32_t ahead)
{
	if ( state->layer_marks == 0u )
		return;
	state->lease_ns += SparkMonotonicNs() - started;
	state->lease_wait_ns += waited;
	state->lease_calls++;
	state->lease_ahead_layers += ahead;
}

static SparkStatus StageRunnerLeaseRecord(void *context, SparkWeightdMap *map, uint64_t identifier)
{
	return SparkWeightdMapRecordCompletion(
		map, identifier, ((SparkStageRunnerState *)context)->stream);
}

static SparkStatus StageRunnerLeaseAheadGate(SparkStageRunnerState *state)
{
	const uint32_t routes = STAGE_RUNNER_LEASE_AHEAD_ROUTES * state->geometry.experts;
	uint64_t widest = 0u;
	uint64_t pool_chunks = 0u;
	const SparkStatus status = SparkWeightdLeaseSetsFit(
		&state->lazy_pack->manifest, &state->lazy_pack->attached,
		state->geometry.total_layers, STAGE_RUNNER_LEASE_SETS, &widest, &pool_chunks);
	if ( status != SPARK_STATUS_OK )
		return status;
	state->lease_ahead = widest <= pool_chunks ? 1u : 0u;
	if ( pool_chunks == UINT64_MAX )
	{
		fprintf(stderr,
			"STAGE-LEASE-AHEAD on: a wave with at least %u routes leases each layer's experts"
			" before its router; two layers hold %" PRIu64 " chunks of a whole-arena pool\n",
			routes, widest);
	}
	else
	{
		const char *mode = state->lease_ahead != 0u ? "on" : "off";
		const char *why = state->lease_ahead != 0u
			? "leases each layer's experts before its router"
			: "leases routed experts after the router because two whole layers do not fit the pool";
		fprintf(stderr,
			"STAGE-LEASE-AHEAD %s: a wave with at least %u routes %s; two layers hold %" PRIu64
			" chunks, the pool %" PRIu64 "\n",
			mode, routes, why, widest, pool_chunks);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus sr_init_lease_buffers(SparkStageRunnerState *state)
{
	const size_t cap = (size_t)state->geometry.experts + 1u;
	if ( state->lease_keys == 0 )
		state->lease_keys = (SparkWeightdExpertKey *)sr_alloc_zero(cap, sizeof(SparkWeightdExpertKey));
	if ( state->group_offset_host == 0 )
		state->group_offset_host = (uint32_t *)sr_alloc_zero(cap, sizeof(uint32_t));
	if ( state->lease_keys == 0 || state->group_offset_host == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerCreateLeases(SparkStageRunnerState *state)
{
	if ( state->geometry.experts == 0u )
		return SPARK_STATUS_OK;
	if ( state->geometry.expert_w1_offset == 0 ||
			state->geometry.expert_w2_offset == 0 || state->lazy_pack == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus status = SparkWeightdLeaseSetsCreate(
		STAGE_RUNNER_LEASE_SETS, state->geometry.experts + 1u,
		StageRunnerLeaseRecord, state, &state->lease_sets);
	if ( status != SPARK_STATUS_OK )
		return status;
	status = sr_init_lease_buffers(state);
	if ( status != SPARK_STATUS_OK )
		return status;
	return StageRunnerLeaseAheadGate(state);
}

static SparkStatus StageRunnerDropLeases(SparkStageRunnerState *state)
{
	if ( state->lease_sets != 0 )
	{
		SparkStatus status = SparkStageRunnerReleaseLease(state);
		if ( status == SPARK_STATUS_OK )
			status = SparkWeightdLeaseSetsDestroy(state->lease_sets);
		if ( status != SPARK_STATUS_OK )
			SPARK_FAIL(status);
		state->lease_sets = 0;
	}
	state->lease_address = 0;
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerManifestCheck(const SparkWeightdManifest *manifest, void *context)
{
	SparkStageRunnerState *state = (SparkStageRunnerState *)context;
	return state->model_interface->manifest_check != 0
		? state->model_interface->manifest_check(state->model, manifest)
		: SPARK_STATUS_OK;
}

static SparkStatus StageRunnerSlicePack(
	const SparkWeightdLazyPack *pack, uint64_t offset, uint64_t bytes, const uint16_t **out)
{
	const void *slice = 0;
	if ( pack == 0 || bytes == 0u ||
			SparkWeightdLazyPackSlice(pack, offset, bytes, &slice) != SPARK_STATUS_OK || slice == 0 )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	*out = (const uint16_t *)slice;
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerAttachRequest(
	const SparkStageRunnerState *state, SparkWeightdLazyAttachRequest *request)
{
	memset(request, 0, sizeof(*request));
	const uint32_t sha_bad = strlen(state->weights.pack_sha256) != SPARK_STAGE_RUNNER_DIGEST_HEX
		|| !SparkSha256HexIsValid(state->weights.pack_sha256);
	const uint32_t path_bad = state->rank_pack_path == 0
		|| strlen(state->rank_pack_path) >= sizeof(request->pack_path);
	const uint32_t sock_bad = state->weights.socket_path == 0
		|| state->weights.socket_path[0] == '\0' || state->weights.read_only > 1u;
	if ( sha_bad != 0u || path_bad != 0u || sock_bad != 0u )
	{
		fprintf(stderr, "sparkpipe_stage_runner: weightd attach needs the pack digest and the weightd socket\n");
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memcpy(request->identity.pack_sha256, state->weights.pack_sha256, SPARK_STAGE_RUNNER_DIGEST_HEX);
	snprintf(request->identity.model, sizeof(request->identity.model),
		"%s", state->model_interface->weightd_model);
	snprintf(request->identity.revision, sizeof(request->identity.revision),
		"%s", state->model_interface->weightd_revision);
	request->identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
	request->identity.arena_bytes = state->geometry.pack_bytes;
	request->identity.topology = state->tp_degree;
	memcpy(request->pack_path, state->rank_pack_path, strlen(state->rank_pack_path) + 1u);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerOpenPack(
	SparkStageRunnerState *state, uint64_t cap, SparkWeightdLazyPack **pack_out)
{
	SparkWeightdLazyAttachRequest request;
	SparkWeightdLazyPackOptions options;
	*pack_out = 0;
	SparkStatus status = StageRunnerAttachRequest(state, &request);
	if ( status != SPARK_STATUS_OK )
		return status;
	memset(&options, 0, sizeof(options));
	options.expert_pool_cap_bytes = cap;
	options.timeout_nanoseconds = SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS;
	options.read_only = state->weights.read_only;
	options.manifest_check = StageRunnerManifestCheck;
	options.manifest_check_context = state;
	status = SparkWeightdLazyPackCreate(state->weights.socket_path, &request, &options, pack_out);
	if ( status != SPARK_STATUS_OK )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: lazy startup failed status=%" PRId32 " (fail-closed, no eager fallback)\n",
			(int32_t)status);
	}
	return status;
}

static SparkStatus StageRunnerAttachPack(SparkStageRunnerState *state, uint64_t cap)
{
	SparkStatus status = StageRunnerOpenPack(state, cap, &state->lazy_pack);
	if ( status == SPARK_STATUS_OK )
		state->active_pool_cap_bytes = cap;
	return status;
}

static SparkStatus StageRunnerAttachWeights(
	SparkStageRunnerState *state, const SparkStageRunnerConfiguration *configuration)
{
	state->weights = configuration->weights;
	state->rank_pack_path = configuration->rank_pack_path;
	state->pass_pool_cap_bytes = configuration->streamed_prefill.expert_pool_cap_bytes;
	state->kv_pool_hold = configuration->kv_pool_hold;
	state->kv_pool_context = configuration->kv_pool_context;
	if ( state->pass_pool_cap_bytes != 0u && state->weights.expert_pool_cap_bytes != 0u )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: a lane that switches to a %" PRIu64
			"-byte expert pool for its streamed prefills starts with the whole arena, not a %" PRIu64
			"-byte cap\n",
			state->pass_pool_cap_bytes, state->weights.expert_pool_cap_bytes);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return StageRunnerAttachPack(state, state->weights.expert_pool_cap_bytes);
}

static SparkStatus StageRunnerSliceTargetHead(
	const SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkWeightdLazyPack *pack, StageRunnerHeadSlices *slices)
{
	memset(slices, 0, sizeof(*slices));
	if ( runner->owns_embedding != 0u &&
			StageRunnerSlicePack(pack, state->geometry.embed_offset,
				state->geometry.embed_bytes, &slices->embed_weight) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( runner->owns_final_head == 0u )
		return SPARK_STATUS_OK;
	if ( state->geometry.head_prenormed == 0u &&
			StageRunnerSlicePack(pack, state->geometry.head_norm_offset,
				state->geometry.head_norm_bytes, &slices->head_norm_weight) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( StageRunnerSlicePack(pack, state->geometry.head_offset,
			state->geometry.head_bytes, &slices->head_weight) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerSliceHead(SparkStageRunnerState *state, const SparkStageRunner *runner)
{
	StageRunnerHeadSlices slices;
	const SparkStatus st = StageRunnerSliceTargetHead(state, runner, state->lazy_pack, &slices);
	if ( st != SPARK_STATUS_OK )
		return st;
	state->embed_weight = slices.embed_weight;
	state->head_norm_weight = slices.head_norm_weight;
	state->head_weight = slices.head_weight;
	return SPARK_STATUS_OK;
}

static void StageRunnerScrubWeights(SparkStageRunnerState *state)
{
	state->lazy_pack = 0;
	state->resident = 0u;
	state->resident_base = 0;
	state->lease_address = 0;
	state->embed_weight = 0;
	state->head_norm_weight = 0;
	state->head_weight = 0;
}

static SparkStatus StageRunnerReclaimPack(SparkStageRunnerState *state)
{
	char digest[SPARK_STAGE_RUNNER_DIGEST_HEX + 1u];
	SparkWeightdReclaimResult result;
	SparkWeightdClient *client = 0;
	SparkStatus status = SparkWeightdClientConnect(state->weights.socket_path, &client, 0);
	memcpy(digest, state->weights.pack_sha256, sizeof(digest));
	digest[SPARK_STAGE_RUNNER_DIGEST_HEX] = '\0';
	memset(&result, 0, sizeof(result));
	if ( status == SPARK_STATUS_OK )
	{
		status = SparkWeightdClientReclaimPack(
			client, digest, &result, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
	}
	if ( client != 0 )
		SparkWeightdClientClose(client);
	if ( status == SPARK_STATUS_OK && result.status != SPARK_STATUS_OK )
		status = result.status;
	if ( status == SPARK_STATUS_OK && result.busy_arena_count != 0u )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: weightd reclaimed %u arenas of the lane's pack and %u stay busy;"
			" a pool switch needs the lane's own arena cold\n",
			result.reclaimed_arena_count, result.busy_arena_count);
		status = SPARK_STATUS_BUSY;
	}
	if ( status != SPARK_STATUS_OK )
		SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

static SparkStatus SrWarmArenaGroups(
	SparkWeightdClient *client, uint64_t generation, const SparkWeightdManifest *manifest)
{
	SparkWeightdExpertKey keys[SPARK_WEIGHTD_LEASE_GROUPS_MAX];
	SparkWeightdWorkingSetResult result;
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t first = 0u, index = 0u, count = 0u;
			status == SPARK_STATUS_OK && first < manifest->group_count; first = index )
	{
		const uint32_t layer = manifest->groups[first].layer;
		for ( index = first, count = 0u;
				index < manifest->group_count && count < SPARK_WEIGHTD_LEASE_GROUPS_MAX &&
				manifest->groups[index].layer == layer;
				index++, count++ )
		{
			keys[count].layer = manifest->groups[index].layer;
			keys[count].expert = manifest->groups[index].expert;
		}
		memset(&result, 0, sizeof(result));
		status = SparkWeightdClientAcquire(
			client, generation, keys, count, &result, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
		if ( status == SPARK_STATUS_OK && result.status == SPARK_STATUS_OK )
		{
			status = SparkWeightdClientRelease(
				client, generation, result.lease_identifier, &result,
				SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
		}
		if ( status == SPARK_STATUS_OK && result.status != SPARK_STATUS_OK )
			status = result.status;
	}
	return status;
}

static SparkStatus StageRunnerWarmTargetPack(
	const SparkStageRunnerState *state, const SparkWeightdLazyPack *pack)
{
	SparkWeightdLazyAttachRequest request;
	SparkWeightdLazyAttachResult attached;
	SparkWeightdClient *client = 0;
	SparkStatus status = StageRunnerAttachRequest(state, &request);
	request.expert_pool_bytes = pack->pool.request_bytes;
	memset(&attached, 0, sizeof(attached));
	attached.pool_fd = -1;
	if ( status == SPARK_STATUS_OK )
		status = SparkWeightdClientConnect(state->weights.socket_path, &client, 0);
	if ( status == SPARK_STATUS_OK )
	{
		status = SparkWeightdClientAttachLazyShared(
			client, &request, &attached, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
	}
	if ( status == SPARK_STATUS_OK && attached.status != SPARK_STATUS_OK )
		status = attached.status;
	if ( status == SPARK_STATUS_OK )
		status = SrWarmArenaGroups(client, attached.arena_generation, &pack->manifest);
	if ( attached.pool_fd >= 0 )
		(void)close(attached.pool_fd);
	if ( attached.mesh_mapping != 0 )
		(void)munmap(attached.mesh_mapping, (size_t)attached.mesh_send_buffer_bytes);
	if ( client != 0 )
		SparkWeightdClientClose(client);
	if ( status != SPARK_STATUS_OK )
		SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

static SparkStatus SrExchangeSwitchTokens(
	SparkStageRunnerState *state, const uint64_t *token, uint64_t *gathered)
{
	const uint64_t row_bytes = STAGE_RUNNER_SWITCH_TOKEN_WORDS * sizeof(uint64_t);
	uint32_t previous = 0u;
	uint32_t restored = 0u;
	uint64_t *dst_ring = state->switch_tokens + STAGE_RUNNER_SWITCH_TOKEN_WORDS;
	if ( SparkGpuMemcpyAsync(
			state->switch_tokens, token, (size_t)row_bytes,
			SPARK_GPU_COPY_HOST_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemsetAsync(
				dst_ring, 0, (size_t)(row_bytes * state->tp_degree), state->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	SparkStatus status = SparkTpDeviceCollectiveSetOperationTimeout(
		&state->device_collective, STAGE_RUNNER_SWITCH_RENDEZVOUS_MILLI, &previous);
	if ( status != SPARK_STATUS_OK )
		SPARK_FAIL(status);
	status = StageRunnerMeshRound(
		state, 0u, state->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		SPARK_STAGE_RUNNER_ROUND_ALL, 1u, (uint32_t)(row_bytes / sizeof(uint16_t)),
		state->switch_tokens, dst_ring);
	if ( status == SPARK_STATUS_OK &&
			(SparkGpuMemcpyAsync(
				gathered, dst_ring, (size_t)(row_bytes * state->tp_degree),
				SPARK_GPU_COPY_DEVICE_TO_HOST, state->stream) != SPARK_GPU_SUCCESS ||
			 SparkGpuStreamSynchronize(state->stream) != SPARK_GPU_SUCCESS) )
		status = SPARK_STATUS_IO_ERROR;
	if ( SparkTpDeviceCollectiveSetOperationTimeout(
			&state->device_collective, previous, &restored) != SPARK_STATUS_OK &&
			status == SPARK_STATUS_OK )
		status = SPARK_STATUS_INTERNAL_ERROR;
	return status;
}

static SparkStatus StageRunnerSwitchRendezvous(SparkStageRunnerState *state, const char *mode)
{
	const uint64_t began = SparkMonotonicNs();
	const uint64_t row_bytes = STAGE_RUNNER_SWITCH_TOKEN_WORDS * sizeof(uint64_t);
	uint64_t token[STAGE_RUNNER_SWITCH_TOKEN_WORDS];
	uint64_t gathered[SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE * STAGE_RUNNER_SWITCH_TOKEN_WORDS];
	uint32_t late = UINT32_MAX;
	if ( state->device_collective_created == 0 || state->tp_degree <= 1u )
		return SPARK_STATUS_OK;
	if ( state->tp_degree > SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( state->switch_tokens == 0 &&
			SparkGpuMalloc((void **)&state->switch_tokens,
				(size_t)(row_bytes * (1u + state->tp_degree))) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(token, 0, sizeof(token));
	token[0] = ++state->switch_count;
	token[1] = state->tp_rank;
	const SparkStatus status = SrExchangeSwitchTokens(state, token, gathered);
	if ( status != SPARK_STATUS_OK )
		SPARK_FAIL(status);
	for ( uint32_t rank = 0u; rank < state->tp_degree && late == UINT32_MAX; rank++ )
	{
		if ( gathered[rank * STAGE_RUNNER_SWITCH_TOKEN_WORDS] != token[0] ||
				gathered[rank * STAGE_RUNNER_SWITCH_TOKEN_WORDS + 1u] != rank )
			late = rank;
	}
	if ( late != UINT32_MAX )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: rank %u did not reach weight switch %" PRIu64
			" within %u s, so the ranks cannot start their next collective work together\n",
			late, token[0], STAGE_RUNNER_SWITCH_RENDEZVOUS_MILLI / 1000u);
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	}
	fprintf(stderr, "STAGE-WEIGHTS %s rendezvous %" PRIu64 " waited %.1f s\n",
		mode, token[0], (double)(SparkMonotonicNs() - began) / 1e9);
	return SPARK_STATUS_OK;
}

static uint32_t SrSamePackDigest(const SparkWeightdLazyPack *pack, const char *hex_sha256)
{
	char existing[SPARK_SHA256_HEX_BYTES];
	for ( uint32_t i = 0u; i < SPARK_SHA256_DIGEST_BYTES; ++i )
		(void)snprintf(existing + 2u * i, 3u, "%02x", pack->pack_sha256[i]);
	return memcmp(existing, hex_sha256, SPARK_STAGE_RUNNER_DIGEST_HEX) == 0 ? 1u : 0u;
}

static SparkStatus SrPreflightPackSwitch(
	SparkStageRunnerState *state, const SparkWeightdLazyAttachRequest *req)
{
	char manifest_path[SPARK_WEIGHTD_PATH_BYTES + 16u];
	SparkWeightdManifest manifest;
	SparkWeightdClient *client = 0;
	const int32_t fd = open(req->pack_path, O_RDONLY | O_CLOEXEC);
	if ( fd < 0 )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	(void)close(fd);
	memset(&manifest, 0, sizeof(manifest));
	(void)snprintf(manifest_path, sizeof(manifest_path), "%s.experts", req->pack_path);
	SparkStatus status = SparkWeightdManifestLoad(
		manifest_path, req->identity.arena_bytes, &manifest);
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerManifestCheck(&manifest, state);
	SparkWeightdManifestDestroy(&manifest);
	if ( status != SPARK_STATUS_OK )
		return status;
	status = SparkWeightdClientConnect(state->weights.socket_path, &client, 0);
	if ( client != 0 )
		SparkWeightdClientClose(client);
	return status;
}

static SparkStatus SrStageReplacementPack(
	SparkStageRunnerState *state, const SparkStageRunner *runner, uint64_t cap,
	SparkWeightdLazyPack **next_out, StageRunnerHeadSlices *slices_out)
{
	SparkWeightdLazyPack *next = 0;
	SparkStatus status = StageRunnerOpenPack(state, cap, &next);
	if ( status == SPARK_STATUS_OK && cap == 0u )
		status = StageRunnerWarmTargetPack(state, next);
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerSliceTargetHead(state, runner, next, slices_out);
	if ( status != SPARK_STATUS_OK )
	{
		if ( next != 0 )
		{
			(void)SparkWeightdLazyPackDetach(next, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
			(void)SparkWeightdLazyPackDestroy(next);
		}
		*next_out = 0;
		return status;
	}
	*next_out = next;
	return SPARK_STATUS_OK;
}

static SparkStatus SrActivateStagedPack(
	SparkStageRunnerState *state, SparkWeightdLazyPack *next,
	const StageRunnerHeadSlices *slices, uint64_t cap)
{
	state->lazy_pack = next;
	state->active_pool_cap_bytes = cap;
	state->resident = 0u;
	state->resident_base = 0;
	state->embed_weight = slices->embed_weight;
	state->head_norm_weight = slices->head_norm_weight;
	state->head_weight = slices->head_weight;
	SparkStatus status = state->model_interface->rebind != 0
		? state->model_interface->rebind(state->model, next) : SPARK_STATUS_OK;
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerCreateLeases(state);
	if ( status == SPARK_STATUS_OK && cap == 0u )
	{
		status = StageRunnerCheckResident(state);
		if ( status == SPARK_STATUS_OK && state->resident == 0u && state->geometry.experts != 0u )
		{
			fprintf(stderr,
				"sparkpipe_stage_runner: the whole arena is attached and warmed"
				" but weightd does not report every expert group present\n");
			status = SPARK_STATUS_VALIDATION_FAILED;
		}
	}
	return status;
}

static void SrDiscardActivePack(SparkStageRunnerState *state)
{
	(void)StageRunnerDropLeases(state);
	if ( state->lazy_pack != 0 )
	{
		(void)SparkWeightdLazyPackDetach(state->lazy_pack, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
		(void)SparkWeightdLazyPackDestroy(state->lazy_pack);
	}
	StageRunnerScrubWeights(state);
}

static SparkStatus SrDetachOldPack(SparkStageRunnerState *state, SparkWeightdLazyPack *old_pack)
{
	SparkStatus status = StageRunnerDropLeases(state);
	if ( status == SPARK_STATUS_OK && state->mesh_mapping == 0 )
	{
		status = SparkWeightdLazyPackTakeMeshMapping(
			old_pack, &state->mesh_mapping, &state->mesh_mapping_bytes);
	}
	StageRunnerScrubWeights(state);
	if ( status == SPARK_STATUS_OK )
		status = SparkWeightdLazyPackUnmap(old_pack);
	if ( status == SPARK_STATUS_OK )
		status = SparkWeightdLazyPackDetach(old_pack, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
	return status;
}

static void SrRecoverOrFenceWeights(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	uint64_t old_cap, SparkStatus failure_status)
{
	SparkWeightdLazyPack *restored = 0;
	StageRunnerHeadSlices restored_slices;
	SrDiscardActivePack(state);
	(void)StageRunnerReclaimPack(state);
	if ( SrStageReplacementPack(state, runner, old_cap, &restored, &restored_slices) == SPARK_STATUS_OK &&
			SrActivateStagedPack(state, restored, &restored_slices, old_cap) == SPARK_STATUS_OK )
		return;
	if ( restored != 0 && state->lazy_pack != restored )
	{
		(void)SparkWeightdLazyPackDetach(restored, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
		(void)SparkWeightdLazyPackDestroy(restored);
	}
	SrDiscardActivePack(state);
	if ( state->streamed_failure == SPARK_STATUS_OK )
		state->streamed_failure = failure_status;
}

static SparkStatus SrSwapStagedPack(
	SparkStageRunnerState *state, const SparkStageRunner *runner, uint64_t cap,
	SparkWeightdLazyPack **next_out, StageRunnerHeadSlices *slices_out)
{
	SparkWeightdLazyPack *old_pack = state->lazy_pack;
	SparkStatus status = SrStageReplacementPack(state, runner, cap, next_out, slices_out);
	if ( status != SPARK_STATUS_OK )
		SPARK_FAIL(status);
	StageRunnerGraphDrop(state);
	status = SrDetachOldPack(state, old_pack);
	if ( status == SPARK_STATUS_OK )
		status = SparkWeightdLazyPackDestroy(old_pack);
	if ( status != SPARK_STATUS_OK )
	{
		(void)SparkWeightdLazyPackDetach(*next_out, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
		(void)SparkWeightdLazyPackDestroy(*next_out);
		*next_out = 0;
		state->streamed_failure = status;
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus SrResizeSamePack(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkWeightdLazyAttachRequest *req, uint64_t cap,
	SparkWeightdLazyPack **next_out)
{
	StageRunnerHeadSlices slices;
	SparkWeightdLazyPack *old_pack = state->lazy_pack;
	const uint64_t old_cap = state->active_pool_cap_bytes;
	SparkStatus status = SrPreflightPackSwitch(state, req);
	if ( status != SPARK_STATUS_OK )
		SPARK_FAIL(status);
	StageRunnerGraphDrop(state);
	status = SrDetachOldPack(state, old_pack);
	if ( status == SPARK_STATUS_OK )
		status = StageRunnerReclaimPack(state);
	if ( status == SPARK_STATUS_OK )
		status = SrStageReplacementPack(state, runner, cap, next_out, &slices);
	(void)SparkWeightdLazyPackDestroy(old_pack);
	if ( status == SPARK_STATUS_OK )
		status = SrActivateStagedPack(state, *next_out, &slices, cap);
	if ( status != SPARK_STATUS_OK )
	{
		*next_out = 0;
		SrRecoverOrFenceWeights(state, runner, old_cap, status);
		SPARK_FAIL(status);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerSwitchWeights(
	SparkStageRunnerState *state, const SparkStageRunner *runner, uint64_t cap)
{
	const uint64_t began = SparkMonotonicNs();
	SparkWeightdLazyAttachRequest req;
	SparkWeightdLazyPack *next_pack = 0;
	StageRunnerHeadSlices next_slices;
	if ( state->lazy_pack == 0 ||
			SparkGpuStreamSynchronize(state->stream) != SPARK_GPU_SUCCESS ||
			SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	SparkStatus status = StageRunnerAttachRequest(state, &req);
	if ( status != SPARK_STATUS_OK )
		return status;
	const uint64_t old_cap = state->active_pool_cap_bytes;
	const uint32_t needs_reclaim =
		(SrSamePackDigest(state->lazy_pack, req.identity.pack_sha256) != 0u && cap != old_cap) ? 1u : 0u;
	if ( needs_reclaim == 0u )
	{
		status = SrSwapStagedPack(state, runner, cap, &next_pack, &next_slices);
		if ( status != SPARK_STATUS_OK )
			return status;
		status = SrActivateStagedPack(state, next_pack, &next_slices, cap);
	}
	else
	{
		status = SrResizeSamePack(state, runner, &req, cap, &next_pack);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	if ( status != SPARK_STATUS_OK )
	{
		SrRecoverOrFenceWeights(state, runner, old_cap, status);
		SPARK_FAIL(status);
	}
	fprintf(stderr, "STAGE-WEIGHTS %s in %.1f s\n",
		cap != 0u ? "pass pool" : "whole arena", (double)(SparkMonotonicNs() - began) / 1e9);
	status = StageRunnerSwitchRendezvous(state, cap != 0u ? "pass pool" : "whole arena");
	if ( status != SPARK_STATUS_OK && state->streamed_failure == SPARK_STATUS_OK )
		state->streamed_failure = status;
	return status;
}

static SparkStatus SrValidateDeferArgs(
	const SparkStageRunner *runner, const SparkStageRunnerState *state,
	const SparkStageRunnerDispatch *dispatch)
{
	const uint32_t model_bad = (state->model_interface->streamed_prefill == 0 ||
		runner->owns_embedding == 0u) ? 1u : 0u;
	const uint32_t ptrs_bad = (dispatch->token_ids == 0 || dispatch->host_positions == 0 ||
		dispatch->host_sequence_of_row == 0) ? 1u : 0u;
	const uint32_t mask = SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL | SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY;
	const uint32_t shape_bad = (dispatch->active_sequence_count != 1u ||
		(dispatch->flags & mask) != SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL ||
		dispatch->chain_steps > 1u) ? 1u : 0u;
	if ( model_bad != 0u || ptrs_bad != 0u || shape_bad != 0u )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: deferred prefill refused: the model has no streamed prefill"
			" or the wave is not one sequence's prefill (flags=0x%x sequences=%u)\n",
			dispatch->flags, dispatch->active_sequence_count);
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerDefer(
	SparkStageRunner *runner, SparkStageRunnerState *state,
	const SparkStageRunnerDispatch *dispatch, uint32_t rows)
{
	const SparkStatus check = SrValidateDeferArgs(runner, state, dispatch);
	if ( check != SPARK_STATUS_OK )
		return check;
	if ( state->deferred_active == 0u )
	{
		state->deferred_active = 1u;
		state->deferred_flags = dispatch->flags;
		state->deferred_first = dispatch->host_positions[0];
		state->deferred_count = 0u;
		state->deferred_slot = dispatch->host_sequence_of_row[0];
	}
	if ( dispatch->host_sequence_of_row[0] != state->deferred_slot )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: deferred prefill refused: slot %u arrived"
			" while slot %u holds %u deferred tokens\n",
			dispatch->host_sequence_of_row[0], state->deferred_slot, state->deferred_count);
		return SPARK_STATUS_BUSY;
	}
	if ( state->deferred_tokens == 0 ||
			(uint64_t)state->deferred_count + rows > state->deferred_capacity )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: deferred prefill refused: %u + %u tokens exceed capacity %u\n",
			state->deferred_count, rows, state->deferred_capacity);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for ( uint32_t row = 0u; row < rows; ++row )
	{
		const uint32_t expect = state->deferred_first + state->deferred_count + row;
		if ( dispatch->host_positions[row] != expect ||
				dispatch->host_sequence_of_row[row] != state->deferred_slot )
		{
			fprintf(stderr,
				"sparkpipe_stage_runner: deferred prefill refused: row %u is position %u,"
				" the deferred run continues at %u\n",
				row, dispatch->host_positions[row], expect);
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
	}
	memcpy(state->deferred_tokens + state->deferred_count,
		dispatch->token_ids, (size_t)rows * sizeof(uint32_t));
	state->deferred_count += rows;
	return SPARK_STATUS_OK;
}

static SparkStatus SrExecDeferredStream(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerStreamedPrefill *request)
{
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t held = 0u;
	if ( state->pass_pool_cap_bytes != 0u && state->kv_pool_hold != 0 )
	{
		status = state->kv_pool_hold(state->kv_pool_context, 1u);
		held = status == SPARK_STATUS_OK ? 1u : 0u;
	}
	if ( status == SPARK_STATUS_OK && state->pass_pool_cap_bytes != 0u )
		status = StageRunnerSwitchWeights(state, runner, state->pass_pool_cap_bytes);
	if ( status == SPARK_STATUS_OK )
		status = state->model_interface->streamed_prefill(state->model, request, &state->services);
	if ( status == SPARK_STATUS_OK && state->pass_pool_cap_bytes != 0u )
		status = StageRunnerSwitchWeights(state, runner, state->weights.expert_pool_cap_bytes);
	if ( held != 0u )
	{
		const SparkStatus rel = state->kv_pool_hold(state->kv_pool_context, 0u);
		if ( status == SPARK_STATUS_OK )
			status = rel;
	}
	return status;
}

static SparkStatus StageRunnerRunDeferred(
	SparkStageRunnerState *state, const SparkStageRunner *runner,
	const SparkStageRunnerDispatch *dispatch)
{
	SparkStageRunnerStreamedPrefill request;
	if ( state->deferred_active == 0u )
		return SPARK_STATUS_OK;
	const uint32_t expect_pos = state->deferred_first + state->deferred_count;
	if ( dispatch->host_positions == 0 || dispatch->host_sequence_of_row == 0 ||
			dispatch->host_sequence_of_row[0] != state->deferred_slot ||
			dispatch->host_positions[0] != expect_pos )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: submit refused: slot %u holds %u deferred prefill tokens"
			" from position %u and this wave does not continue it\n",
			state->deferred_slot, state->deferred_count, state->deferred_first);
		return SPARK_STATUS_BUSY;
	}
	memset(&request, 0, sizeof(request));
	request.sequence_id = dispatch->sequence_id;
	request.first_position = state->deferred_first;
	request.token_count = state->deferred_count;
	request.token_ids = state->deferred_tokens;
	request.sequence_slot = state->deferred_slot;
	request.state_target = state->deferred_slot;
	request.multiprocessors = state->multiprocessors;
	request.route_fault = state->route_fault;
	state->sum_flags = state->deferred_flags;
	const SparkStatus status = SrExecDeferredStream(state, runner, &request);
	state->sum_flags = 0u;
	StageRunnerSumReport(state, state->deferred_flags, state->deferred_count);
	state->deferred_active = 0u;
	state->deferred_count = 0u;
	if ( status != SPARK_STATUS_OK )
	{
		fprintf(stderr,
			"sparkpipe_stage_runner: streamed prefill of %u tokens for sequence %" PRIu64
			" failed status=%" PRId32 "; the request fails, no wave fallback\n",
			request.token_count, request.sequence_id, (int32_t)status);
		state->streamed_failure = status;
	}
	return status;
}

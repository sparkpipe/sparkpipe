#ifndef SPARKPIPE_STAGE_SERVING_CONFIG_H
#define SPARKPIPE_STAGE_SERVING_CONFIG_H

#include "stage_serving_taps.h"

typedef struct StageServingJsonScope {
	const SparkStageServingState *state;
	SparkJsonDocument *doc;
	int32_t object;
	const char *where;
} StageServingJsonScope;

static uint32_t StageServingWeightdRefused(const SparkStageServingState *state, const char *section)
{
	if ( StageServingOwnPack(state->implementation_flags) == 0u )
		return 0u;
	fprintf(stderr, "%s adapter: %s needs weightd, and this runner maps its own pack\n",
		state->model->module_tag, section);
	return 1u;
}

static SparkStatus StageServingCheckOwnPack(const SparkStageServingState *state)
{
	if ( StageServingOwnPack(state->runner.flags) == StageServingOwnPack(state->implementation_flags) )
		return SPARK_STATUS_OK;
	fprintf(stderr, "%s adapter: the runner's own-pack flag %u disagrees with its implementation's %u\n",
		state->model->module_tag, StageServingOwnPack(state->runner.flags),
		StageServingOwnPack(state->implementation_flags));
	SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}

static SparkStatus StageServingU32Field(const StageServingJsonScope *sc, const char *name, uint32_t *value)
{
	const int32_t token = SparkJsonFindObjectMember(sc->doc, sc->object, name);
	if ( token >= 0 && SparkJsonGetUInt32(sc->doc, token, value) == SPARK_STATUS_OK )
		return SPARK_STATUS_OK;
	fprintf(stderr, "%s adapter: %s needs \"%s\", an unsigned 32-bit integer\n",
		sc->state->model->module_tag, sc->where, name);
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static SparkStatus StageServingOptU32(const StageServingJsonScope *sc, const char *name,
	uint32_t absent, uint32_t *value)
{
	if ( SparkJsonFindObjectMember(sc->doc, sc->object, name) >= 0 )
		return StageServingU32Field(sc, name, value);
	*value = absent;
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingWeightdHandoff(SparkStageServingState *state)
{
	SparkStageRunnerConfiguration *config = &state->runner_config;
	const char *sock = getenv(SPARK_WEIGHTD_ATTACH_ENV_SOCKET);
	const char *digest = getenv(SPARK_WEIGHTD_ATTACH_ENV_SHA256);
	const int32_t no_sock = sock == 0 || sock[0] == '\0' ? 1 : 0;
	if ( no_sock != 0 || digest == 0 || strlen(digest) != SPARK_STAGE_RUNNER_DIGEST_HEX ) {
		fprintf(stderr, "%s adapter: residentd hands the adapter the weightd socket in %s and "
			"the pack digest in %s, and this process has %s\n",
			state->model->module_tag, SPARK_WEIGHTD_ATTACH_ENV_SOCKET,
			SPARK_WEIGHTD_ATTACH_ENV_SHA256, no_sock != 0 ? "no socket" : "no 64-digit digest");
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	state->weightd_socket_path = stage_serving_alloc_dup(sock);
	if ( state->weightd_socket_path == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	config->weights.socket_path = state->weightd_socket_path;
	memcpy(config->weights.pack_sha256, digest, SPARK_STAGE_RUNNER_DIGEST_HEX + 1u);
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingParseWeights(SparkStageServingState *state, SparkJsonDocument *doc, int32_t root)
{
	SparkStageRunnerWeights *weights = &state->runner_config.weights;
	const int32_t cap = SparkJsonFindObjectMember(doc, root, "expert_pool_cap_bytes");
	const int32_t share = SparkJsonFindObjectMember(doc, root, "weights_share");
	weights->expert_pool_cap_bytes = 0u;
	weights->read_only = 0u;
	if ( cap >= 0 && StageServingWeightdRefused(state, "expert_pool_cap_bytes") != 0u )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( share >= 0 && StageServingWeightdRefused(state, "weights_share") != 0u )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( cap >= 0 && (SparkJsonGetUInt64(doc, cap, &weights->expert_pool_cap_bytes) != SPARK_STATUS_OK ||
		weights->expert_pool_cap_bytes == 0u) ) {
		fprintf(stderr, "%s adapter: expert_pool_cap_bytes is the lane's explicit expert pool cap, "
			"a positive byte count; leave it out to size the pool from the pack\n",
			state->model->module_tag);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if ( share >= 0 && !SparkJsonStringEquals(doc, share, "readonly") ) {
		fprintf(stderr, "%s adapter: weights_share names \"readonly\", which maps an arena another "
			"lane already holds; leave it out for the lane's own attach\n",
			state->model->module_tag);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	weights->read_only = share >= 0 ? 1u : 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingKnownMembers(const StageServingJsonScope *sc, const char *const *names, uint32_t count)
{
	int32_t unknown = -1;
	char *key = 0;
	if ( SparkJsonValidateObjectMembersKnown(sc->doc, sc->object, names, count, &unknown) == SPARK_STATUS_OK )
		return SPARK_STATUS_OK;
	if ( unknown >= 0 )
		(void)SparkJsonCopyString(sc->doc, unknown, &key);
	fprintf(stderr, "%s adapter: %s has the unknown member \"%s\"; a stage config carries only "
		"the members this adapter reads\n", sc->state->model->module_tag, sc->where, key != 0 ? key : "?");
	stage_serving_free_ptr(key);
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static SparkStatus StageServingCopyMember(SparkJsonDocument *doc, int32_t object, const char *name, char **out)
{
	const int32_t token = SparkJsonFindObjectMember(doc, object, name);
	if ( token < 0 )
		return SPARK_STATUS_OK;
	return SparkJsonCopyString(doc, token, out) == SPARK_STATUS_OK
		? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
}

static SparkStatus StageServingStreamedU32(const StageServingJsonScope *sc,
	SparkStageRunnerStreamedPrefillConfig *st)
{
	if ( StageServingU32Field(sc, "node_rows", &st->node_rows) != SPARK_STATUS_OK ||
		StageServingU32Field(sc, "gid_index", &st->gid_index) != SPARK_STATUS_OK ||
		StageServingU32Field(sc, "pair_gid_index", &st->pair_gid_index) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( StageServingU32Field(sc, "traffic_class", &st->traffic_class) != SPARK_STATUS_OK ||
		StageServingU32Field(sc, "dense_buffers", &st->dense_buffers) != SPARK_STATUS_OK ||
		StageServingU32Field(sc, "expert_slots", &st->expert_slots) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return StageServingOptU32(sc, "index_fp8", 0u, &st->index_fp8);
}

static SparkStatus StageServingParseStreamed(SparkStageServingState *state, SparkJsonDocument *doc, int32_t object)
{
	static const char *const members[] = {
		"partner_pack", "fabric_device", "pair_device", "node_rows", "gid_index",
		"pair_gid_index", "traffic_class", "dense_buffers", "expert_slots",
		"index_fp8", "expert_pool_cap_bytes"
	};
	const StageServingJsonScope sc = { state, doc, object, "streamed_prefill" };
	SparkStageRunnerStreamedPrefillConfig *st = &state->runner_config.streamed_prefill;
	const int32_t cap = SparkJsonFindObjectMember(doc, object, "expert_pool_cap_bytes");
	if ( !SparkJsonTokenIsType(doc, object, SPARK_JSON_TOKEN_OBJECT) ||
		StageServingKnownMembers(&sc, members, sizeof(members) / sizeof(members[0])) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( StageServingCopyMember(doc, object, "partner_pack", &state->streamed_partner_pack) != SPARK_STATUS_OK ||
		StageServingCopyMember(doc, object, "fabric_device", &state->streamed_fabric_device) != SPARK_STATUS_OK ||
		StageServingCopyMember(doc, object, "pair_device", &state->streamed_pair_device) != SPARK_STATUS_OK ||
		StageServingStreamedU32(&sc, st) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	st->partner_pack_path = state->streamed_partner_pack;
	st->fabric_device = state->streamed_fabric_device;
	st->pair_device = state->streamed_pair_device;
	if ( st->node_rows == 0u || st->partner_pack_path == 0 || st->fabric_device == 0 || st->pair_device == 0 ) {
		fprintf(stderr, "%s adapter: streamed_prefill needs node_rows, partner_pack, fabric_device and pair_device\n",
			state->model->module_tag);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if ( st->index_fp8 > 1u ) {
		fprintf(stderr, "%s adapter: streamed_prefill.index_fp8 is 0 (BF16 index keys and queries) "
			"or 1 (FP8 as the publisher's engine)\n", state->model->module_tag);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	st->expert_pool_cap_bytes = 0u;
	if ( cap >= 0 && (SparkJsonGetUInt64(doc, cap, &st->expert_pool_cap_bytes) != SPARK_STATUS_OK ||
		st->expert_pool_cap_bytes == 0u) ) {
		fprintf(stderr, "%s adapter: streamed_prefill.expert_pool_cap_bytes is the expert pool the lane "
			"switches to for a streamed prefill, a positive byte count; leave it out to keep one pool\n",
			state->model->module_tag);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingLoadMeshRanks(SparkStageServingState *state, SparkJsonDocument *doc, int32_t dev)
{
	const int32_t ranks = SparkJsonFindObjectMember(doc, dev, "mesh_ranks");
	const uint32_t count = ranks >= 0 && SparkJsonTokenIsType(doc, ranks, SPARK_JSON_TOKEN_ARRAY)
		? SparkJsonGetArrayElementCount(doc, ranks) : 0u;
	uint32_t seen = 0u;
	if ( count != state->runner_config.tp_degree ) {
		fprintf(stderr, "%s adapter: device_collective.mesh_ranks lists the physical mesh rank "
			"of each of the %u TP ranks\n", state->model->module_tag, state->runner_config.tp_degree);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	for ( uint32_t index = 0u; index < count; ++index ) {
		const int32_t cell = SparkJsonGetArrayElement(doc, ranks, index);
		uint32_t value = 0u;
		if ( cell < 0 || SparkJsonGetUInt32(doc, cell, &value) != SPARK_STATUS_OK ||
			value >= SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE || (seen & (1u << value)) != 0u ) {
			fprintf(stderr, "%s adapter: device_collective.mesh_ranks names distinct physical ranks below %u\n",
				state->model->module_tag, SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE);
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
		seen |= 1u << value;
		state->device_config.mesh_ranks[index] = value;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingLoadDevWait(const SparkStageServingState *state, SparkJsonDocument *doc,
	int32_t dev, SparkTpDeviceCollectiveConfig *config)
{
	const int32_t token = SparkJsonFindObjectMember(doc, dev, "wait_mode");
	if ( token < 0 ) {
		fprintf(stderr, "%s adapter: device_collective.wait_mode is required and names \"hardware\" "
			"or \"spin\"; a rank never picks a wait regime by default\n", state->model->module_tag);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if ( SparkJsonStringEquals(doc, token, "hardware") ) {
		config->wait_mode = SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE;
		return SPARK_STATUS_OK;
	}
	if ( SparkJsonStringEquals(doc, token, "spin") ) {
		config->wait_mode = SPARK_TP_DEVICE_COLLECTIVE_WAIT_SPIN;
		return SPARK_STATUS_OK;
	}
	fprintf(stderr, "%s adapter: device_collective.wait_mode names \"hardware\" or \"spin\"\n",
		state->model->module_tag);
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static SparkStatus StageServingLoadCollective(SparkStageServingState *state, SparkJsonDocument *doc, int32_t dev)
{
	static const char *const members[] = {
		"wait_mode", "connect_timeout_milli", "operation_timeout_milli", "mesh_lane", "mesh_ranks"
	};
	const StageServingJsonScope sc = { state, doc, dev, "device_collective" };
	SparkTpDeviceCollectiveConfig *config = &state->device_config;
	SparkStatus status;
	if ( !SparkJsonTokenIsType(doc, dev, SPARK_JSON_TOKEN_OBJECT) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	status = StageServingKnownMembers(&sc, members, sizeof(members) / sizeof(members[0]));
	if ( status != SPARK_STATUS_OK )
		return status;
	*config = (SparkTpDeviceCollectiveConfig){
		.abi_version = SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION,
		.backend_kind = SPARK_TP_DEVICE_COLLECTIVE_BACKEND_HIDDEN_TRANSPORT,
		.operation_kind = SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16,
		.credit_count = 8u, .local_hidden_dimension = StageServingDescriptor.boundary_element_count,
		.max_active_sequence_count = state->model->collective_sequences(
			state->runner_config.max_input_row_count, state->runner_config.tp_degree)
	};
	status = StageServingLoadDevWait(state, doc, dev, config);
	if ( status == SPARK_STATUS_OK )
		status = StageServingU32Field(&sc, "connect_timeout_milli", &config->connect_timeout_milli);
	if ( status == SPARK_STATUS_OK )
		status = StageServingU32Field(&sc, "operation_timeout_milli", &config->operation_timeout_milli);
	if ( status == SPARK_STATUS_OK )
		status = StageServingU32Field(&sc, "mesh_lane", &config->mesh_lane);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( config->connect_timeout_milli == 0u || config->operation_timeout_milli == 0u ||
		config->mesh_lane >= SPARK_WEIGHTD_MESH_MAX_LANES ) {
		fprintf(stderr, "%s adapter: device_collective needs positive timeouts and a mesh_lane below %u\n",
			state->model->module_tag, SPARK_WEIGHTD_MESH_MAX_LANES);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	status = StageServingLoadMeshRanks(state, doc, dev);
	if ( status != SPARK_STATUS_OK )
		return status;
	state->device_collective_present = 1;
	return SPARK_STATUS_OK;
}

static int32_t StageServingParseTapItem(char *cursor, SparkStageRunnerTapEntry *entry, char **end_out)
{
	static const char tap_final[] = "final";
	const size_t flen = sizeof(tap_final) - 1u;
	char *end = cursor;
	if ( strncmp(cursor, tap_final, flen) == 0 && (cursor[flen] == ',' || cursor[flen] == '\0') ) {
		entry->form = SPARK_STAGE_RUNNER_TAP_FORM_FINAL;
		entry->layer = 0u;
		*end_out = cursor + flen;
		return 0;
	}
	if ( cursor[0] != 'o' || cursor[1] < '0' || cursor[1] > '9' )
		return -1;
	errno = 0;
	const uint64_t layer = (uint64_t)strtoull(cursor + 1, &end, 10);
	if ( errno != 0 || layer > UINT16_MAX || (*end != ',' && *end != '\0') )
		return -1;
	entry->form = SPARK_STAGE_RUNNER_TAP_FORM_OUTPUT;
	entry->layer = (uint16_t)layer;
	*end_out = end;
	return 0;
}

static SparkStatus StageServingParseTapList(SparkStageServingState *state, char *entries)
{
	char *cursor = entries;
	char *end = entries;
	while ( *cursor != '\0' && state->tap_count < SPARK_STAGE_RUNNER_TAP_MAX_ENTRIES ) {
		if ( StageServingParseTapItem(cursor, &state->tap_entries[state->tap_count], &end) != 0 )
			break;
		state->tap_count++;
		cursor = *end == ',' ? end + 1 : end;
	}
	if ( *cursor == '\0' && state->tap_count != 0u )
		return SPARK_STATUS_OK;
	fprintf(stderr, "%s adapter: taps entries \"%s\" are not a list of o<layer> and final\n",
		state->model->module_tag, entries);
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static int32_t StageServingLoadTapDest(SparkStageServingState *state, SparkJsonDocument *doc,
	int32_t taps, int32_t file, int32_t stream)
{
	if ( (file >= 0) == (stream >= 0) )
		return -1;
	if ( file >= 0 ) {
		if ( StageServingCopyMember(doc, taps, "file", &state->tap_file) != SPARK_STATUS_OK )
			return -1;
		return state->tap_file != 0 ? 0 : -1;
	}
	if ( StageServingCopyMember(doc, taps, "stream", &state->tap_stream) != SPARK_STATUS_OK )
		return -1;
	return state->tap_stream != 0 ? 0 : -1;
}

static SparkStatus StageServingParseTaps(SparkStageServingState *state, SparkJsonDocument *doc, int32_t taps)
{
	static const char *const members[] = { "entries", "file", "stream", "rank", "window", "file_max_bytes" };
	const StageServingJsonScope sc = { state, doc, taps, "taps" };
	char *entries = 0;
	int32_t token = SparkJsonFindObjectMember(doc, taps, "entries");
	const int32_t file = SparkJsonFindObjectMember(doc, taps, "file");
	const int32_t stream = SparkJsonFindObjectMember(doc, taps, "stream");
	SparkStatus status;
	if ( !SparkJsonTokenIsType(doc, taps, SPARK_JSON_TOKEN_OBJECT) ||
		StageServingKnownMembers(&sc, members, sizeof(members) / sizeof(members[0])) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( token < 0 || SparkJsonCopyString(doc, token, &entries) != SPARK_STATUS_OK ||
		StageServingLoadTapDest(state, doc, taps, file, stream) != 0 ) {
		stage_serving_free_ptr(entries);
		fprintf(stderr, "%s adapter: taps need \"entries\" and exactly one of \"file\" and \"stream\"\n",
			state->model->module_tag);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	token = SparkJsonFindObjectMember(doc, taps, "file_max_bytes");
	if ( StageServingU32Field(&sc, "rank", &state->tap_rank) != SPARK_STATUS_OK ||
		StageServingOptU32(&sc, "window", 0u, &state->tap_window) != SPARK_STATUS_OK ) {
		stage_serving_free_ptr(entries);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if ( file >= 0 && (token < 0 || SparkJsonGetUInt64(doc, token, &state->tap_file_max_bytes) != SPARK_STATUS_OK ||
		state->tap_file_max_bytes == 0u) ) {
		stage_serving_free_ptr(entries);
		fprintf(stderr, "%s adapter: a tap file needs a positive \"file_max_bytes\"\n", state->model->module_tag);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if ( stream >= 0 && token >= 0 ) {
		stage_serving_free_ptr(entries);
		fprintf(stderr, "%s adapter: a tap stream has no \"file_max_bytes\"\n", state->model->module_tag);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	status = StageServingParseTapList(state, entries);
	stage_serving_free_ptr(entries);
	return status;
}

static SparkStatus StageServingParseTopology(SparkStageServingState *state,
	const SparkModelServingAdapterConfiguration *cfg, const StageServingJsonScope *sc)
{
	const SparkModelServingAdapterDescriptor *desc = &StageServingDescriptor;
	SparkStageRunnerConfiguration *rc = &state->runner_config;
	uint32_t world_size = 0u;
	uint32_t tp_rank = 0u;
	uint32_t hidden = 0u;
	int32_t token;
	SparkStatus status = StageServingU32Field(sc, "hidden", &hidden);
	if ( status == SPARK_STATUS_OK )
		status = StageServingU32Field(sc, "tp_degree", &rc->tp_degree);
	if ( status == SPARK_STATUS_OK )
		status = StageServingU32Field(sc, "world_size", &world_size);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( hidden != desc->boundary_element_count || rc->tp_degree != state->model->tp_degree ||
		world_size != desc->stage_count || world_size % rc->tp_degree != 0u ) {
		fprintf(stderr, "%s adapter: the stage config names hidden %u, tp_degree %u and world_size %u; "
			"this model is hidden %u at tp_degree %u over %u ranks\n",
			state->model->module_tag, hidden, rc->tp_degree, world_size,
			desc->boundary_element_count, state->model->tp_degree, desc->stage_count);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	rc->stage_index = cfg->stage_index / rc->tp_degree;
	rc->stage_count = world_size / rc->tp_degree;
	rc->tp_rank = cfg->stage_index % rc->tp_degree;
	token = SparkJsonFindObjectMember(sc->doc, sc->object, "tp_rank");
	if ( token < 0 || SparkJsonGetUInt32(sc->doc, token, &tp_rank) != SPARK_STATUS_OK || tp_rank != rc->tp_rank ) {
		fprintf(stderr, "%s adapter: tp_rank must name %u, the rank this config is loaded on "
			"(deployment rank %u at tp_degree %u)\n",
			state->model->module_tag, rc->tp_rank, cfg->stage_index, rc->tp_degree);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingParseLimits(SparkStageServingState *state, const StageServingJsonScope *sc)
{
	SparkStageRunnerConfiguration *rc = &state->runner_config;
	SparkStatus status = StageServingU32Field(sc, "max_sequences", &rc->max_active_sequence_count);
	if ( status == SPARK_STATUS_OK )
		status = StageServingU32Field(sc, "max_rows", &rc->max_input_row_count);
	if ( status == SPARK_STATUS_OK )
		status = StageServingOptU32(sc, "max_shared_rows", rc->max_input_row_count, &rc->max_shared_row_count);
	if ( status == SPARK_STATUS_OK )
		status = StageServingU32Field(sc, "resident_capacity", &rc->resident_sequence_capacity);
	if ( status == SPARK_STATUS_OK )
		status = StageServingU32Field(sc, "kv_pages", &rc->kv_pages_per_sequence);
	if ( status == SPARK_STATUS_OK )
		status = StageServingParseWeights(state, sc->doc, sc->object);
	rc->kv_page_bytes = 0u;
	return status;
}

static SparkStatus StageServingParseExtras(SparkStageServingState *state, SparkJsonDocument *doc, int32_t root)
{
	int32_t token = SparkJsonFindObjectMember(doc, root, "taps");
	if ( token >= 0 && StageServingParseTaps(state, doc, token) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = SparkJsonFindObjectMember(doc, root, "streamed_prefill");
	if ( token >= 0 ) {
		if ( StageServingWeightdRefused(state, "streamed_prefill") != 0u )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		if ( StageServingParseStreamed(state, doc, token) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	token = SparkJsonFindObjectMember(doc, root, "device_collective");
	if ( token >= 0 ) {
		if ( StageServingWeightdRefused(state, "device_collective") != 0u )
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		return StageServingLoadCollective(state, doc, token);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingParse(SparkStageServingState *state,
	const SparkModelServingAdapterConfiguration *configuration, SparkJsonDocument *doc, int32_t root)
{
	static const char *const members[] = {
		"stage_pack_path", "stray_working_set_path", "state_budget_bytes", "state_memory_bytes",
		"hidden", "tp_degree", "tp_rank", "world_size", "max_sequences", "max_rows",
		"max_shared_rows", "resident_capacity", "kv_pages", "taps", "streamed_prefill",
		"device_collective", "expert_pool_cap_bytes", "weights_share"
	};
	const StageServingJsonScope sc = { state, doc, root, "the stage config" };
	SparkStageRunnerConfiguration *config = &state->runner_config;
	int32_t token;
	SparkStatus status;
	if ( !SparkJsonTokenIsType(doc, root, SPARK_JSON_TOKEN_OBJECT) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	status = StageServingKnownMembers(&sc, members, sizeof(members) / sizeof(members[0]));
	if ( status != SPARK_STATUS_OK )
		return status;
	token = SparkJsonFindObjectMember(doc, root, "stage_pack_path");
	if ( token < 0 || SparkJsonCopyString(doc, token, &state->pack_path) != SPARK_STATUS_OK ||
		StageServingCopyMember(doc, root, "stray_working_set_path", &state->stray_working_set_path) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	token = SparkJsonFindObjectMember(doc, root, "state_budget_bytes");
	if ( token < 0 || SparkJsonGetUInt64(doc, token, &config->state_budget_bytes) != SPARK_STATUS_OK ||
		config->state_budget_bytes == 0u ) {
		fprintf(stderr, "%s adapter: state_budget_bytes must name the rank's state budget\n",
			state->model->module_tag);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	token = SparkJsonFindObjectMember(doc, root, "state_memory_bytes");
	if ( token >= 0 && (SparkJsonGetUInt64(doc, token, &state->state_memory_bytes) != SPARK_STATUS_OK ||
		state->state_memory_bytes == 0u) ) {
		fprintf(stderr, "%s adapter: state_memory_bytes must be a positive byte count\n",
			state->model->module_tag);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	status = StageServingParseTopology(state, configuration, &sc);
	if ( status == SPARK_STATUS_OK )
		status = StageServingParseLimits(state, &sc);
	if ( status != SPARK_STATUS_OK )
		return status;
	return StageServingParseExtras(state, doc, root);
}

static SparkStatus StageServingAcquireLane(SparkStageServingState *state)
{
	SparkTpDeviceCollectiveConfig *config = &state->device_config;
	SparkWeightdMeshTopology mesh_topology;
	uint32_t resolved_lane = SPARK_WEIGHTD_LANE_NONE;
	const uint64_t timeout_ns = (uint64_t)config->connect_timeout_milli * 1000000ull;
	if ( SparkTpDeviceCollectiveMeshTopology(config->tp_rank, config->tp_degree,
		config->mesh_ranks, &mesh_topology) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( SparkWeightdClientConnect(state->weightd_socket_path, &state->lane_client, 0) != SPARK_STATUS_OK ) {
		fprintf(stderr, "%s adapter: cannot reach weightd at %s to acquire mesh lane %u\n",
			state->model->module_tag, state->weightd_socket_path, config->mesh_lane);
		state->lane_client = 0;
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ( SparkWeightdClientLaneAcquire(state->lane_client, config->mesh_lane, &mesh_topology,
		&resolved_lane, timeout_ns) != SPARK_STATUS_OK || resolved_lane != config->mesh_lane ) {
		fprintf(stderr, "%s adapter: weightd did not grant mesh lane %u\n",
			state->model->module_tag, config->mesh_lane);
		(void)SparkWeightdClientClose(state->lane_client);
		state->lane_client = 0;
		SPARK_FAIL(SPARK_STATUS_NO_LANE);
	}
	fprintf(stderr, "%s adapter: mesh lane %u acquired\n", state->model->module_tag, config->mesh_lane);
	config->mesh_lane_client = state->lane_client;
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingLoadConfiguration(SparkStageServingState *state,
	const SparkModelServingAdapterConfiguration *configuration)
{
	SparkStageRunnerConfiguration *config = &state->runner_config;
	SparkJsonDocument doc;
	SparkStatus status;
	memset(&doc, 0, sizeof(doc));
	*config = (SparkStageRunnerConfiguration){
		.abi_version = SPARK_STAGE_RUNNER_ABI_VERSION,
		.descriptor_bytes = (uint32_t)sizeof(*config)
	};
	if ( StageServingOwnPack(state->implementation_flags) == 0u ) {
		status = StageServingWeightdHandoff(state);
		if ( status != SPARK_STATUS_OK )
			return status;
	}
	status = SparkJsonLoadFile(configuration->adapter_configuration_path, &doc);
	if ( status != SPARK_STATUS_OK )
		return status;
	status = StageServingParse(state, configuration, &doc, SparkJsonGetRootToken(&doc));
	SparkJsonDocumentDestroy(&doc);
	if ( status != SPARK_STATUS_OK )
		return status;
	config->rank_pack_path = state->pack_path;
	config->linear_weight_codec = StageServingDescriptor.linear_weight_codec;
	config->expert_weight_codec = StageServingDescriptor.expert_weight_codec;
	config->stray_working_set_path = state->stray_working_set_path;
	config->execution_stream = configuration->execution_stream;
	config->multiprocessors = SPARK_STAGE_SERVING_MULTIPROCESSORS;
	if ( config->tp_degree > 1u && state->device_collective_present == 0 ) {
		fprintf(stderr, "%s adapter: tp_degree %u needs a device_collective\n",
			state->model->module_tag, config->tp_degree);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if ( state->device_collective_present == 0 )
		return SPARK_STATUS_OK;
	state->device_config.tp_degree = config->tp_degree;
	state->device_config.tp_rank = config->tp_rank;
	state->device_config.weightd_socket_path = state->weightd_socket_path;
	state->device_config.registration_cuda_stream = configuration->execution_stream;
	status = StageServingAcquireLane(state);
	if ( status != SPARK_STATUS_OK )
		return status;
	config->device_collective = &state->device_config;
	return SPARK_STATUS_OK;
}

#endif

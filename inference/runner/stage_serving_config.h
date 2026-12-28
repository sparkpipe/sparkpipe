#ifndef SPARKPIPE_STAGE_SERVING_CONFIG_H
#define SPARKPIPE_STAGE_SERVING_CONFIG_H

#include "stage_serving_taps.h"

typedef struct StageServingJsonScope {
	const SparkStageServingState *state;
	SparkJsonDocument *doc;
	int32_t object;
	const char *where;
} StageServingJsonScope;

static uint32_t StageServingWeightdRefused(const SparkStageServingState *s, const char *sec)
{
	if (!StageServingOwnPack(s->implementation_flags))
		return 0u;
	fprintf(stderr, "%s adapter: %s needs weightd\n", s->model->module_tag, sec);
	return 1u;
}

static SparkStatus StageServingCheckOwnPack(const SparkStageServingState *s)
{
	if (StageServingOwnPack(s->runner.flags) == StageServingOwnPack(s->implementation_flags))
		return SPARK_STATUS_OK;
	ServingLog(s, "runner own-pack flag mismatch");
	SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
}

static SparkStatus StageServingU32Field(const StageServingJsonScope *sc, const char *name, uint32_t *val)
{
	int32_t tok = SparkJsonFindObjectMember(sc->doc, sc->object, name);
	if (tok >= 0 && !SparkJsonGetUInt32(sc->doc, tok, val))
		return SPARK_STATUS_OK;
	fprintf(stderr, "%s adapter: %s needs u32 \"%s\"\n", sc->state->model->module_tag, sc->where, name);
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static SparkStatus StageServingOptU32(const StageServingJsonScope *sc, const char *name,
	uint32_t absent, uint32_t *val)
{
	if (SparkJsonFindObjectMember(sc->doc, sc->object, name) >= 0)
		return StageServingU32Field(sc, name, val);
	*val = absent;
	return SPARK_STATUS_OK;
}

static SparkStatus stage_serving_weightd_handoff_init(SparkStageServingState *s)
{
	const char *sock = getenv(SPARK_WEIGHTD_ATTACH_ENV_SOCKET);
	const char *dig = getenv(SPARK_WEIGHTD_ATTACH_ENV_SHA256);
	if (!sock || !sock[0] || !dig || strlen(dig) != SPARK_STAGE_RUNNER_DIGEST_HEX) {
		ServingLog(s, "missing weightd socket or 64-hex pack digest");
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	s->weightd_socket_path = strdup(sock);
	if (!s->weightd_socket_path)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->runner_config.weights.socket_path = s->weightd_socket_path;
	memcpy(s->runner_config.weights.pack_sha256, dig, SPARK_STAGE_RUNNER_DIGEST_HEX + 1u);
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingParseWeights(SparkStageServingState *s, SparkJsonDocument *doc, int32_t root)
{
	SparkStageRunnerWeights *w = &s->runner_config.weights;
	int32_t cap = SparkJsonFindObjectMember(doc, root, "expert_pool_cap_bytes");
	int32_t share = SparkJsonFindObjectMember(doc, root, "weights_share");
	w->expert_pool_cap_bytes = 0u;
	w->read_only = 0u;
	if ((cap >= 0 && StageServingWeightdRefused(s, "expert_pool_cap_bytes")) ||
		(share >= 0 && StageServingWeightdRefused(s, "weights_share")))
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if (cap >= 0 && (SparkJsonGetUInt64(doc, cap, &w->expert_pool_cap_bytes) || !w->expert_pool_cap_bytes))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (share >= 0 && !SparkJsonStringEquals(doc, share, "readonly"))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	w->read_only = share >= 0 ? 1u : 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingKnownMembers(const StageServingJsonScope *sc, const char *const *names, uint32_t count)
{
	int32_t unk = -1;
	char key[128];
	uint32_t klen = 0u;
	const char *label = "?";
	if (!SparkJsonValidateObjectMembersKnown(sc->doc, sc->object, names, count, &unk))
		return SPARK_STATUS_OK;
	if (unk >= 0 && !SparkJsonDecodeToBuffer(sc->doc, unk, key, sizeof(key), &klen) && strlen(key) == klen)
		label = key;
	fprintf(stderr, "%s adapter: %s unknown member \"%s\"\n", sc->state->model->module_tag, sc->where, label);
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static SparkStatus StageServingCopyMember(SparkJsonDocument *doc, int32_t obj, const char *name, char **out)
{
	int32_t tok = SparkJsonFindObjectMember(doc, obj, name);
	if (tok < 0)
		return SPARK_STATUS_OK;
	return !SparkJsonCopyString(doc, tok, out) ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
}

static SparkStatus StageServingStreamedU32(const StageServingJsonScope *sc,
	SparkStageRunnerStreamedPrefillConfig *st)
{
	if (StageServingU32Field(sc, "node_rows", &st->node_rows) ||
		StageServingU32Field(sc, "gid_index", &st->gid_index) ||
		StageServingU32Field(sc, "pair_gid_index", &st->pair_gid_index))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (StageServingU32Field(sc, "traffic_class", &st->traffic_class) ||
		StageServingU32Field(sc, "dense_buffers", &st->dense_buffers) ||
		StageServingU32Field(sc, "expert_slots", &st->expert_slots))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return StageServingOptU32(sc, "index_fp8", 0u, &st->index_fp8);
}

static SparkStatus StageServingParseStreamed(SparkStageServingState *s, SparkJsonDocument *doc, int32_t obj)
{
	static const char *const members[] = {
		"partner_pack", "fabric_device", "pair_device", "node_rows", "gid_index",
		"pair_gid_index", "traffic_class", "dense_buffers", "expert_slots",
		"index_fp8", "expert_pool_cap_bytes"
	};
	StageServingJsonScope sc = { s, doc, obj, "streamed_prefill" };
	SparkStageRunnerStreamedPrefillConfig *st = &s->runner_config.streamed_prefill;
	int32_t cap = SparkJsonFindObjectMember(doc, obj, "expert_pool_cap_bytes");
	if (!SparkJsonTokenIsType(doc, obj, SPARK_JSON_TOKEN_OBJECT) || StageServingKnownMembers(&sc, members, 11u))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (StageServingCopyMember(doc, obj, "partner_pack", &s->streamed_partner_pack) ||
		StageServingCopyMember(doc, obj, "fabric_device", &s->streamed_fabric_device) ||
		StageServingCopyMember(doc, obj, "pair_device", &s->streamed_pair_device) ||
		StageServingStreamedU32(&sc, st))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	st->partner_pack_path = s->streamed_partner_pack;
	st->fabric_device = s->streamed_fabric_device;
	st->pair_device = s->streamed_pair_device;
	if (!st->node_rows || !st->partner_pack_path || !st->fabric_device)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (!st->pair_device || st->index_fp8 > 1u)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	st->expert_pool_cap_bytes = 0u;
	if (cap >= 0 && (SparkJsonGetUInt64(doc, cap, &st->expert_pool_cap_bytes) || !st->expert_pool_cap_bytes))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingLoadMeshRanks(SparkStageServingState *s, SparkJsonDocument *doc, int32_t dev)
{
	int32_t ranks = SparkJsonFindObjectMember(doc, dev, "mesh_ranks");
	uint32_t cnt = (ranks >= 0 && SparkJsonTokenIsType(doc, ranks, SPARK_JSON_TOKEN_ARRAY))
		? SparkJsonGetArrayElementCount(doc, ranks) : 0u;
	uint32_t seen = 0u;
	if (cnt != s->runner_config.tp_degree)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	for (uint32_t i = 0u; i < cnt; ++i) {
		int32_t cell = SparkJsonGetArrayElement(doc, ranks, i);
		uint32_t val = 0u;
		if (cell < 0 || SparkJsonGetUInt32(doc, cell, &val) ||
			val >= SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE || (seen & (1u << val)))
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		seen |= 1u << val;
		s->device_config.mesh_ranks[i] = val;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingLoadDevWait(SparkJsonDocument *doc, int32_t dev, SparkTpDeviceCollectiveConfig *cfg)
{
	int32_t tok = SparkJsonFindObjectMember(doc, dev, "wait_mode");
	if (tok >= 0 && SparkJsonStringEquals(doc, tok, "hardware")) {
		cfg->wait_mode = SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE;
		return SPARK_STATUS_OK;
	}
	if (tok >= 0 && SparkJsonStringEquals(doc, tok, "spin")) {
		cfg->wait_mode = SPARK_TP_DEVICE_COLLECTIVE_WAIT_SPIN;
		return SPARK_STATUS_OK;
	}
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static SparkStatus StageServingLoadCollective(SparkStageServingState *s, SparkJsonDocument *doc, int32_t dev)
{
	static const char *const members[] = {
		"wait_mode", "connect_timeout_milli", "operation_timeout_milli", "mesh_lane", "mesh_ranks"
	};
	StageServingJsonScope sc = { s, doc, dev, "device_collective" };
	SparkTpDeviceCollectiveConfig *cfg = &s->device_config;
	if (!SparkJsonTokenIsType(doc, dev, SPARK_JSON_TOKEN_OBJECT) || StageServingKnownMembers(&sc, members, 5u))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	*cfg = (SparkTpDeviceCollectiveConfig){
		.abi_version = SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION,
		.backend_kind = SPARK_TP_DEVICE_COLLECTIVE_BACKEND_HIDDEN_TRANSPORT,
		.operation_kind = SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16,
		.credit_count = 8u, .local_hidden_dimension = StageServingDescriptor.boundary_element_count,
		.max_active_sequence_count = s->model->collective_sequences(
			s->runner_config.max_input_row_count, s->runner_config.tp_degree)
	};
	if (StageServingLoadDevWait(doc, dev, cfg) ||
		StageServingU32Field(&sc, "connect_timeout_milli", &cfg->connect_timeout_milli) ||
		StageServingU32Field(&sc, "operation_timeout_milli", &cfg->operation_timeout_milli) ||
		StageServingU32Field(&sc, "mesh_lane", &cfg->mesh_lane))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (!cfg->connect_timeout_milli || !cfg->operation_timeout_milli ||
		cfg->mesh_lane >= SPARK_WEIGHTD_MESH_MAX_LANES || StageServingLoadMeshRanks(s, doc, dev))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	s->device_collective_present = 1;
	return SPARK_STATUS_OK;
}

static int32_t StageServingParseTapItem(char *cur, SparkStageRunnerTapEntry *ent, char **end_out)
{
	char *end = cur;
	if (!strncmp(cur, "final", sizeof("final") - 1u) && (cur[5] == ',' || !cur[5])) {
		ent->form = SPARK_STAGE_RUNNER_TAP_FORM_FINAL;
		ent->layer = 0u;
		*end_out = cur + 5;
		return 0;
	}
	if (cur[0] != 'o' || cur[1] < '0' || cur[1] > '9')
		return -1;
	errno = 0;
	uint64_t layer = strtoull(cur + 1, &end, 10);
	if (errno || layer > UINT16_MAX || (*end != ',' && *end))
		return -1;
	ent->form = SPARK_STAGE_RUNNER_TAP_FORM_OUTPUT;
	ent->layer = (uint16_t)layer;
	*end_out = end;
	return 0;
}

static SparkStatus StageServingParseTapList(SparkStageServingState *s, char *entries)
{
	char *cur = entries, *end = entries;
	while (*cur && s->tap_count < SPARK_STAGE_RUNNER_TAP_MAX_ENTRIES) {
		if (StageServingParseTapItem(cur, &s->tap_entries[s->tap_count], &end))
			break;
		s->tap_count++;
		cur = *end == ',' ? end + 1 : end;
	}
	if (!*cur && s->tap_count)
		return SPARK_STATUS_OK;
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static int32_t StageServingLoadTapDest(SparkStageServingState *s, SparkJsonDocument *doc,
	int32_t taps, int32_t file, int32_t stream)
{
	if ((file >= 0) == (stream >= 0))
		return -1;
	if (file >= 0)
		return (!StageServingCopyMember(doc, taps, "file", &s->tap_file) && s->tap_file) ? 0 : -1;
	return (!StageServingCopyMember(doc, taps, "stream", &s->tap_stream) && s->tap_stream) ? 0 : -1;
}

static SparkStatus StageServingParseTaps(SparkStageServingState *s, SparkJsonDocument *doc, int32_t taps)
{
	static const char *const members[] = { "entries", "file", "stream", "rank", "window", "file_max_bytes" };
	StageServingJsonScope sc = { s, doc, taps, "taps" };
	char entries[1024];
	uint32_t elen = 0u;
	int32_t tok = SparkJsonFindObjectMember(doc, taps, "entries");
	int32_t file = SparkJsonFindObjectMember(doc, taps, "file");
	int32_t stream = SparkJsonFindObjectMember(doc, taps, "stream");
	if (!SparkJsonTokenIsType(doc, taps, SPARK_JSON_TOKEN_OBJECT) || StageServingKnownMembers(&sc, members, 6u))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (tok < 0 || SparkJsonDecodeToBuffer(doc, tok, entries, sizeof(entries), &elen) || strlen(entries) != elen)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (StageServingLoadTapDest(s, doc, taps, file, stream))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	tok = SparkJsonFindObjectMember(doc, taps, "file_max_bytes");
	uint32_t bad = (StageServingU32Field(&sc, "rank", &s->tap_rank) ||
		StageServingOptU32(&sc, "window", 0u, &s->tap_window)) ? 1u : 0u;
	if (file >= 0 && (tok < 0 || SparkJsonGetUInt64(doc, tok, &s->tap_file_max_bytes) || !s->tap_file_max_bytes))
		bad = 1u;
	if (stream >= 0 && tok >= 0)
		bad = 1u;
	if (bad || StageServingParseTapList(s, entries))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingParseTopology(SparkStageServingState *s,
	const SparkModelServingAdapterConfiguration *cfg, const StageServingJsonScope *sc)
{
	const SparkModelServingAdapterDescriptor *desc = &StageServingDescriptor;
	SparkStageRunnerConfiguration *rc = &s->runner_config;
	uint32_t ws = 0u, rank = 0u, hid = 0u;
	if (StageServingU32Field(sc, "hidden", &hid) ||
		StageServingU32Field(sc, "tp_degree", &rc->tp_degree) ||
		StageServingU32Field(sc, "world_size", &ws))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (hid != desc->boundary_element_count || rc->tp_degree != s->model->tp_degree ||
		ws != desc->stage_count || ws % rc->tp_degree)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	rc->stage_index = cfg->stage_index / rc->tp_degree;
	rc->stage_count = ws / rc->tp_degree;
	rc->tp_rank = cfg->stage_index % rc->tp_degree;
	int32_t tok = SparkJsonFindObjectMember(sc->doc, sc->object, "tp_rank");
	if (tok < 0 || SparkJsonGetUInt32(sc->doc, tok, &rank) || rank != rc->tp_rank)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingParseLimits(SparkStageServingState *s, const StageServingJsonScope *sc)
{
	SparkStageRunnerConfiguration *rc = &s->runner_config;
	rc->kv_page_bytes = 0u;
	if (StageServingU32Field(sc, "max_sequences", &rc->max_active_sequence_count) ||
		StageServingU32Field(sc, "max_rows", &rc->max_input_row_count) ||
		StageServingOptU32(sc, "max_shared_rows", rc->max_input_row_count, &rc->max_shared_row_count))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (StageServingU32Field(sc, "resident_capacity", &rc->resident_sequence_capacity) ||
		StageServingU32Field(sc, "kv_pages", &rc->kv_pages_per_sequence))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return StageServingParseWeights(s, sc->doc, sc->object);
}

static SparkStatus StageServingParseExtras(SparkStageServingState *s, SparkJsonDocument *doc, int32_t root)
{
	int32_t tok = SparkJsonFindObjectMember(doc, root, "taps");
	if (tok >= 0 && StageServingParseTaps(s, doc, tok))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	tok = SparkJsonFindObjectMember(doc, root, "streamed_prefill");
	if (tok >= 0) {
		if (StageServingWeightdRefused(s, "streamed_prefill"))
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		if (StageServingParseStreamed(s, doc, tok))
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	tok = SparkJsonFindObjectMember(doc, root, "device_collective");
	if (tok >= 0) {
		if (StageServingWeightdRefused(s, "device_collective"))
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		return StageServingLoadCollective(s, doc, tok);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingParse(SparkStageServingState *s,
	const SparkModelServingAdapterConfiguration *cfg, SparkJsonDocument *doc, int32_t root)
{
	static const char *const members[] = {
		"stage_pack_path", "stray_working_set_path", "state_budget_bytes", "state_memory_bytes",
		"hidden", "tp_degree", "tp_rank", "world_size", "max_sequences", "max_rows",
		"max_shared_rows", "resident_capacity", "kv_pages", "taps", "streamed_prefill",
		"device_collective", "expert_pool_cap_bytes", "weights_share"
	};
	StageServingJsonScope sc = { s, doc, root, "stage config" };
	if (!SparkJsonTokenIsType(doc, root, SPARK_JSON_TOKEN_OBJECT) || StageServingKnownMembers(&sc, members, 18u))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	int32_t tok = SparkJsonFindObjectMember(doc, root, "stage_pack_path");
	if (tok < 0 || SparkJsonCopyString(doc, tok, &s->pack_path) ||
		StageServingCopyMember(doc, root, "stray_working_set_path", &s->stray_working_set_path))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	tok = SparkJsonFindObjectMember(doc, root, "state_budget_bytes");
	if (tok < 0 || SparkJsonGetUInt64(doc, tok, &s->runner_config.state_budget_bytes) ||
		!s->runner_config.state_budget_bytes)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	tok = SparkJsonFindObjectMember(doc, root, "state_memory_bytes");
	if (tok >= 0 && (SparkJsonGetUInt64(doc, tok, &s->state_memory_bytes) || !s->state_memory_bytes))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (StageServingParseTopology(s, cfg, &sc) || StageServingParseLimits(s, &sc))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return StageServingParseExtras(s, doc, root);
}

static SparkStatus StageServingAcquireLane(SparkStageServingState *s)
{
	SparkTpDeviceCollectiveConfig *cfg = &s->device_config;
	SparkWeightdMeshTopology topo;
	uint32_t lane = SPARK_WEIGHTD_LANE_NONE;
	uint64_t t_ns = (uint64_t)cfg->connect_timeout_milli * 1000000ull;
	if (SparkTpDeviceCollectiveMeshTopology(cfg->tp_rank, cfg->tp_degree, cfg->mesh_ranks, &topo))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (SparkWeightdClientConnect(s->weightd_socket_path, &s->lane_client, 0)) {
		s->lane_client = 0;
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (SparkWeightdClientLaneAcquire(s->lane_client, cfg->mesh_lane, &topo, &lane, t_ns) || lane != cfg->mesh_lane) {
		SparkWeightdClientClose(s->lane_client);
		s->lane_client = 0;
		SPARK_FAIL(SPARK_STATUS_NO_LANE);
	}
	cfg->mesh_lane_client = s->lane_client;
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingLoadConfiguration(SparkStageServingState *s,
	const SparkModelServingAdapterConfiguration *cfg)
{
	SparkStageRunnerConfiguration *rc = &s->runner_config;
	SparkJsonDocument doc;
	SparkStatus st;
	memset(&doc, 0, sizeof(doc));
	*rc = (SparkStageRunnerConfiguration){
		.abi_version = SPARK_STAGE_RUNNER_ABI_VERSION, .descriptor_bytes = sizeof(*rc)
	};
	if (!StageServingOwnPack(s->implementation_flags)) {
		st = stage_serving_weightd_handoff_init(s);
		if (st)
			return st;
	}
	st = SparkJsonLoadFile(cfg->adapter_configuration_path, &doc);
	if (st)
		return st;
	st = StageServingParse(s, cfg, &doc, SparkJsonGetRootToken(&doc));
	SparkJsonDocumentDestroy(&doc);
	if (st)
		return st;
	rc->rank_pack_path = s->pack_path;
	rc->linear_weight_codec = StageServingDescriptor.linear_weight_codec;
	rc->expert_weight_codec = StageServingDescriptor.expert_weight_codec;
	rc->stray_working_set_path = s->stray_working_set_path;
	rc->execution_stream = cfg->execution_stream;
	rc->multiprocessors = SPARK_STAGE_SERVING_MULTIPROCESSORS;
	if (rc->tp_degree > 1u && !s->device_collective_present)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (!s->device_collective_present)
		return SPARK_STATUS_OK;
	s->device_config.tp_degree = rc->tp_degree;
	s->device_config.tp_rank = rc->tp_rank;
	s->device_config.weightd_socket_path = s->weightd_socket_path;
	s->device_config.registration_cuda_stream = cfg->execution_stream;
	st = StageServingAcquireLane(s);
	if (!st)
		rc->device_collective = &s->device_config;
	return st;
}

#endif

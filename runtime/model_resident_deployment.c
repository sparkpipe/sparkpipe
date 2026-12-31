#include "model_resident_deployment_parse.h"

static SparkStatus mrd_parse_opt_limit(
	const SparkJsonDocument *doc,
	int32_t obj,
	const char *key,
	uint32_t min_val,
	uint32_t *out)
{
	SparkStatus st;
	*out = 0u;
	if (mrd_find_key(doc, obj, key) < 0)
		return SPARK_STATUS_OK;
	st = mrd_read_u32(doc, obj, key, out);
	if (st != SPARK_STATUS_OK)
		return st;
	if (*out < min_val)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_parse_runtime(
	const SparkJsonDocument *doc,
	int32_t obj,
	SparkModelResidentDeployment *dep)
{
	SparkModelServingRuntimeLimits *lim = &dep->runtime_limits;
	SparkStatus st;
	const MrdU32Field req_tbl[] = {
		{"max_inflight_submissions", &lim->max_inflight_submission_count},
		{"max_active_sequences", &lim->max_active_sequence_count},
		{"max_input_rows", &lim->max_input_row_count},
		{"resident_sequence_capacity", &lim->resident_sequence_capacity},
		{"kv_logical_page_capacity", &lim->kv_logical_page_capacity},
		{"kv_physical_page_capacity", &lim->kv_physical_page_capacity},
		{"output_vocabulary", &lim->output_vocabulary}
	};
	memset(lim, 0, sizeof(*lim));
	lim->abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	lim->descriptor_bytes = SPARK_MODEL_SERVING_RUNTIME_LIMITS_BYTES;
	st = mrd_check_keys(doc, obj, MrdRuntimeMembers, 10u, MRD_RUNTIME_REQUIRED_COUNT);
	if (st == SPARK_STATUS_OK)
		st = mrd_parse_opt_limit(doc, obj, "max_sequence_positions", 2u, &dep->max_sequence_positions);
	if (st == SPARK_STATUS_OK)
		st = mrd_parse_opt_limit(doc, obj, "max_shared_input_rows", 1u, &dep->max_shared_input_row_count);
	dep->streamed_prefill_min_tokens = 0u;
	if (st == SPARK_STATUS_OK && mrd_find_key(doc, obj, "streamed_prefill_min_tokens") >= 0) {
		st = mrd_read_u32(doc, obj, "streamed_prefill_min_tokens", &dep->streamed_prefill_min_tokens);
		if (st == SPARK_STATUS_OK && dep->streamed_prefill_min_tokens == 1u)
			st = SPARK_STATUS_SCHEMA_ERROR;
	}
	if (st == SPARK_STATUS_OK)
		st = mrd_read_u32_table(doc, obj, req_tbl, 7u);
	if (st == SPARK_STATUS_OK && lim->output_vocabulary == 0u)
		st = SPARK_STATUS_SCHEMA_ERROR;
	SPARK_RETURN(st);
}

static SparkStatus mrd_parse_adapter(MrdCtx *ctx, int32_t root, SparkModelResidentDeployment *dep)
{
	int32_t obj;
	SparkStatus st = mrd_get_obj(ctx->doc, root, "adapter", &obj);
	if (st == SPARK_STATUS_OK)
		st = SparkJsonValidateObjectMembersExact(ctx->doc, obj, MrdAdapterMembers, 1u);
	if (st != SPARK_STATUS_OK)
		return st;
	return mrd_copy_member_str(ctx, obj, "shared_object_path", &dep->adapter_shared_object_path);
}

static SparkStatus mrd_parse_driver(MrdCtx *ctx, int32_t root, SparkModelResidentDeployment *dep)
{
	int32_t obj;
	SparkStatus st = mrd_get_obj(ctx->doc, root, "driver", &obj);
	if (st == SPARK_STATUS_OK)
		st = SparkJsonValidateObjectMembersExact(ctx->doc, obj, MrdDriverMembers, 2u);
	if (st == SPARK_STATUS_OK)
		st = mrd_copy_member_str(ctx, obj, "shared_object_path", &dep->driver_shared_object_path);
	if (st != SPARK_STATUS_OK)
		return st;
	return mrd_copy_member_str(ctx, obj, "program_name", &dep->driver_program_name);
}

static SparkStatus mrd_parse_transport(MrdCtx *ctx, int32_t root, SparkModelResidentDeployment *dep)
{
	int32_t obj;
	SparkStatus st = mrd_get_obj(ctx->doc, root, "transport", &obj);
	if (st == SPARK_STATUS_OK)
		st = SparkJsonValidateObjectMembersExact(ctx->doc, obj, MrdTransportMembers, 3u);
	if (st == SPARK_STATUS_OK)
		st = mrd_copy_member_str(ctx, obj, "shared_object_path", &dep->transport_shared_object_path);
	if (st == SPARK_STATUS_OK)
		st = mrd_copy_member_str(ctx, obj, "mode", &dep->transport_mode);
	if (st != SPARK_STATUS_OK)
		return st;
	return mrd_read_u32(ctx->doc, obj, "control_port_base", &dep->transport_control_port_base);
}

static SparkStatus mrd_parse_eos(const SparkJsonDocument *doc, int32_t root, SparkModelResidentDeployment *dep)
{
	int32_t arr = mrd_find_key(doc, root, "eos_token_ids");
	int32_t elem;
	uint32_t cnt;
	if (arr < 0)
		return SPARK_STATUS_OK;
	if (!SparkJsonTokenIsType(doc, arr, SPARK_JSON_TOKEN_ARRAY))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	cnt = SparkJsonGetArrayElementCount(doc, arr);
	if (cnt == 0u || cnt > SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_EOS_TOKEN_COUNT)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	dep->eos_token_count = cnt;
	elem = SparkJsonGetArrayElementFirst(doc, arr);
	for (uint32_t idx = 0u; idx < cnt; idx++) {
		SparkStatus st = SparkJsonGetUInt32(doc, elem, &dep->eos_token_ids[idx]);
		if (st != SPARK_STATUS_OK)
			SPARK_RETURN(st);
		for (uint32_t prev = 0u; prev < idx; prev++) {
			if (dep->eos_token_ids[idx] == dep->eos_token_ids[prev])
				SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
		elem = SparkJsonGetArrayElementNext(doc, arr, elem);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_parse_tok_prefix(
	const SparkJsonDocument *doc,
	int32_t prefix_tok,
	SparkModelResidentDeployment *dep)
{
	int32_t elem;
	uint32_t cnt;
	if (!SparkJsonTokenIsType(doc, prefix_tok, SPARK_JSON_TOKEN_ARRAY))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	cnt = SparkJsonGetArrayElementCount(doc, prefix_tok);
	if (cnt == 0u || cnt > SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_TEXT_PROMPT_PREFIX_COUNT)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	dep->tokenizer_text_prompt_prefix_count = cnt;
	elem = SparkJsonGetArrayElementFirst(doc, prefix_tok);
	for (uint32_t idx = 0u; idx < cnt; idx++) {
		SparkStatus st = SparkJsonGetUInt32(doc, elem, &dep->tokenizer_text_prompt_prefix_ids[idx]);
		if (st != SPARK_STATUS_OK)
			SPARK_RETURN(st);
		if (dep->tokenizer_text_prompt_prefix_ids[idx] >= dep->tokenizer_vocabulary_size)
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		elem = SparkJsonGetArrayElementNext(doc, prefix_tok, elem);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_parse_tokenizer(MrdCtx *ctx, int32_t root, SparkModelResidentDeployment *dep)
{
	const char *members[4];
	int32_t obj = mrd_find_key(ctx->doc, root, "tokenizer");
	int32_t pfx;
	SparkStatus st;
	if (obj < 0) {
		dep->tokenizer_asset_path = 0;
		return SPARK_STATUS_OK;
	}
	if (!SparkJsonTokenIsType(ctx->doc, obj, SPARK_JSON_TOKEN_OBJECT))
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	members[0] = MrdTokenizerMembers[0];
	members[1] = MrdTokenizerMembers[1];
	members[2] = MrdTokenizerMembers[2];
	members[3] = "text_prompt_prefix_token_ids";
	pfx = mrd_find_key(ctx->doc, obj, "text_prompt_prefix_token_ids");
	st = SparkJsonValidateObjectMembersExact(ctx->doc, obj, members, pfx >= 0 ? 4u : 3u);
	if (st != SPARK_STATUS_OK)
		SPARK_RETURN(st);
	st = mrd_copy_member_str(ctx, obj, "path", &dep->tokenizer_asset_path);
	if (st == SPARK_STATUS_OK)
		st = mrd_read_u32(ctx->doc, obj, "vocabulary_size", &dep->tokenizer_vocabulary_size);
	if (st == SPARK_STATUS_OK)
		st = mrd_copy_member_str(ctx, obj, "sha256", &dep->tokenizer_asset_sha256);
	if (st == SPARK_STATUS_OK &&
		(dep->tokenizer_vocabulary_size == 0u || !SparkSha256HexIsValid(dep->tokenizer_asset_sha256))) {
		st = SPARK_STATUS_SCHEMA_ERROR;
	}
	dep->tokenizer_text_prompt_prefix_count = 0u;
	if (st == SPARK_STATUS_OK && pfx >= 0) {
		st = mrd_parse_tok_prefix(ctx->doc, pfx, dep);
	}
	SPARK_RETURN(st);
}

static SparkStatus mrd_check_chat_keys(const SparkJsonDocument *doc, int32_t obj, uint32_t *suffixed)
{
	static const char *const opt[] = {
		"assistant_suffix", "control_markers", "plain_prefix", "system_suffix",
		"system_suffix_thinking", "user_suffix", "system_turn_suffix", "observation_suffix"
	};
	const uint32_t opt_cnt = 8u;
	const uint32_t total_cap = (uint32_t)(sizeof(MrdChatMembers) / sizeof(MrdChatMembers[0]));
	const char *members[20];
	uint32_t cnt = 0u;
	for (uint32_t idx = 0u; idx < total_cap - opt_cnt; idx++) {
		members[cnt++] = MrdChatMembers[idx];
	}
	for (uint32_t idx = 0u; idx < opt_cnt; idx++) {
		if (mrd_find_key(doc, obj, opt[idx]) >= 0) {
			members[cnt++] = opt[idx];
		}
	}
	*suffixed = mrd_find_key(doc, obj, "assistant_suffix") >= 0 ? 1u : 0u;
	return SparkJsonValidateObjectMembersExact(doc, obj, members, cnt);
}

static SparkStatus mrd_parse_marker_arr(
	MrdCtx *ctx,
	int32_t arr_tok,
	char **dst_arr,
	uint32_t *cnt_out)
{
	uint32_t cnt;
	if (!SparkJsonTokenIsType(ctx->doc, arr_tok, SPARK_JSON_TOKEN_ARRAY)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	cnt = SparkJsonGetArrayElementCount(ctx->doc, arr_tok);
	if (cnt == 0u || cnt > SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	*cnt_out = cnt;
	for (uint32_t idx = 0u; idx < cnt; idx++) {
		int32_t elem = SparkJsonGetArrayElement(ctx->doc, arr_tok, idx);
		SparkStatus st = mrd_alloc_token_str(ctx, elem, &dst_arr[idx]);
		if (st != SPARK_STATUS_OK) {
			SPARK_RETURN(st);
		}
		if (dst_arr[idx][0] == '\0') {
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_verify_chat_rules(const SparkModelResidentChatTemplate *chat)
{
	if (chat->user[0] == '\0' || chat->assistant[0] == '\0' || chat->generation[0] == '\0') {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if ((chat->system == 0) != (chat->system_thinking == 0) ||
		(chat->assistant_thinking == 0) != (chat->generation_thinking == 0)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (chat->generation_thinking == 0 && chat->thinking_prefix[0] != '\0') {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (chat->system == 0 &&
		(chat->system_suffix != 0 || chat->system_suffix_thinking != 0 || chat->system_turn_suffix != 0)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (chat->observation == 0 && chat->observation_suffix != 0) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (chat->generation_thinking == 0 && chat->system_suffix_thinking != 0) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_read_chat_fields(
	MrdCtx *ctx,
	int32_t obj,
	SparkModelResidentChatTemplate *chat)
{
	const MrdStrField chat_tbl[] = {
		{"prefix", &chat->prefix, 1u},
		{"thinking_prefix", &chat->thinking_prefix, 1u},
		{"plain_prefix", &chat->plain_prefix, 3u},
		{"system_suffix", &chat->system_suffix, 3u},
		{"system_suffix_thinking", &chat->system_suffix_thinking, 3u},
		{"user_suffix", &chat->user_suffix, 3u},
		{"system_turn_suffix", &chat->system_turn_suffix, 3u},
		{"observation_suffix", &chat->observation_suffix, 3u},
		{"system", &chat->system, 2u},
		{"system_thinking", &chat->system_thinking, 2u},
		{"user", &chat->user, 1u},
		{"observation", &chat->observation, 2u},
		{"assistant", &chat->assistant, 1u},
		{"assistant_thinking", &chat->assistant_thinking, 2u},
		{"turn_suffix", &chat->turn_suffix, 1u},
		{"generation", &chat->generation, 1u},
		{"generation_thinking", &chat->generation_thinking, 2u}
	};
	return mrd_read_str_table(ctx, obj, chat_tbl, sizeof(chat_tbl) / sizeof(chat_tbl[0]));
}

static SparkStatus mrd_parse_chat(MrdCtx *ctx, int32_t root, SparkModelResidentDeployment *dep)
{
	SparkModelResidentChatTemplate *chat = &dep->chat_template;
	int32_t obj = mrd_find_key(ctx->doc, root, "chat_template");
	int32_t stop_tok;
	int32_t ctrl_tok;
	uint32_t suffixed = 0u;
	SparkStatus st;
	if (obj < 0) {
		return SPARK_STATUS_OK;
	}
	if (!SparkJsonTokenIsType(ctx->doc, obj, SPARK_JSON_TOKEN_OBJECT)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	st = mrd_check_chat_keys(ctx->doc, obj, &suffixed);
	if (st == SPARK_STATUS_OK && suffixed != 0u) {
		st = mrd_copy_member_str(ctx, obj, "assistant_suffix", &chat->assistant_suffix);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_read_chat_fields(ctx, obj, chat);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_verify_chat_rules(chat);
	}
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	stop_tok = mrd_find_key(ctx->doc, obj, "stop_markers");
	st = mrd_parse_marker_arr(ctx, stop_tok, chat->stop_markers, &chat->stop_marker_count);
	ctrl_tok = mrd_find_key(ctx->doc, obj, "control_markers");
	if (st == SPARK_STATUS_OK && ctrl_tok >= 0) {
		st = mrd_parse_marker_arr(ctx, ctrl_tok, chat->control_markers, &chat->control_marker_count);
	}
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	chat->declared = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_parse_weightd(MrdCtx *ctx, int32_t root, SparkModelResidentDeployment *dep)
{
	static const char *const members[] = { "socket_path" };
	int32_t obj = mrd_find_key(ctx->doc, root, "weightd");
	SparkStatus st;
	if (obj < 0) {
		dep->weightd_socket_path = 0;
		return SPARK_STATUS_OK;
	}
	if (!SparkJsonTokenIsType(ctx->doc, obj, SPARK_JSON_TOKEN_OBJECT)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	st = SparkJsonValidateObjectMembersExact(ctx->doc, obj, members, 1u);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	return mrd_copy_member_str(ctx, obj, "socket_path", &dep->weightd_socket_path);
}

static SparkStatus mrd_verify_draft_bounds(
	const SparkModelResidentDraftServer *srv,
	const char *target)
{
	size_t tlen = target != 0 ? strlen(target) : 0u;
	if (srv->host == 0 || srv->host[0] == '\0' || srv->port == 0u || srv->port > 65535u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (tlen == 0u || tlen >= sizeof(srv->target_model)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (srv->depth == 0u || srv->depth > SPARK_MODEL_RESIDENT_DRAFT_MAX_DEPTH) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (srv->wait_ms == 0u || srv->wait_ms > SPARK_MODEL_RESIDENT_DRAFT_MAX_WAIT_MS) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (!(srv->min_confidence >= 0.0f && srv->min_confidence < 1.0f)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_parse_draft_floats(
	const SparkJsonDocument *doc,
	int32_t obj,
	SparkModelResidentDraftServer *srv)
{
	int32_t tok = mrd_find_key(doc, obj, "min_confidence");
	if (tok < 0 || SparkJsonGetFloat(doc, tok, &srv->min_confidence) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	tok = mrd_find_key(doc, obj, "draft_rate_floor");
	if (tok >= 0) {
		if (SparkJsonGetFloat(doc, tok, &srv->draft_rate_floor) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
		if (!(srv->draft_rate_floor > 0.0f && srv->draft_rate_floor <= 1.0f)) {
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_parse_draft(MrdCtx *ctx, int32_t root, SparkModelResidentDeployment *dep)
{
	static const char *const members[] = {
		"host", "port", "target_model", "depth", "wait_ms", "min_confidence", "draft_rate_floor"
	};
	SparkModelResidentDraftServer *srv = &dep->draft_server;
	char *target = 0;
	int32_t obj = mrd_find_key(ctx->doc, root, "draft_server");
	SparkStatus st;
	const MrdU32Field u32_tbl[] = {
		{"port", &srv->port},
		{"depth", &srv->depth},
		{"wait_ms", &srv->wait_ms}
	};
	if (obj < 0) {
		return SPARK_STATUS_OK;
	}
	if (!SparkJsonTokenIsType(ctx->doc, obj, SPARK_JSON_TOKEN_OBJECT)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	st = SparkJsonValidateObjectMembersKnown(ctx->doc, obj, members, 7u, 0);
	if (st == SPARK_STATUS_OK) {
		st = mrd_copy_member_str(ctx, obj, "host", &srv->host);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_copy_member_str(ctx, obj, "target_model", &target);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_read_u32_table(ctx->doc, obj, u32_tbl, 3u);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_parse_draft_floats(ctx->doc, obj, srv);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_verify_draft_bounds(srv, target);
	}
	if (st == SPARK_STATUS_OK) {
		memcpy(srv->target_model, target, strlen(target) + 1u);
	}
	SPARK_RETURN(st);
}

static SparkStatus mrd_parse_node_list(MrdCtx *ctx, int32_t root, SparkModelResidentDeployment *dep)
{
	int32_t arr = mrd_find_key(ctx->doc, root, "nodes");
	uint32_t cnt;
	if (!SparkJsonTokenIsType(ctx->doc, arr, SPARK_JSON_TOKEN_ARRAY)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	cnt = SparkJsonGetArrayElementCount(ctx->doc, arr);
	if (cnt == 0u || cnt > SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	dep->node_count = cnt;
	for (uint32_t idx = 0u; idx < cnt; idx++) {
		int32_t obj = SparkJsonGetArrayElement(ctx->doc, arr, idx);
		SparkStatus st = mrd_parse_rank_item(ctx, obj, &dep->nodes[idx]);
		if (st != SPARK_STATUS_OK) {
			SPARK_RETURN(st);
		}
	}
	return SPARK_STATUS_OK;
}

static uint32_t mrd_has_text(const char *text)
{
	return text != 0 && text[0] != '\0' ? 1u : 0u;
}

static uint32_t mrd_endpoints_eq(
	const SparkModelResidentEndpoint *left,
	const SparkModelResidentEndpoint *right)
{
	if (left->kind != right->kind) {
		return 0u;
	}
	if (left->kind == SPARK_MODEL_RESIDENT_ENDPOINT_KIND_UNIX) {
		return strcmp(left->unix_socket_path, right->unix_socket_path) == 0 ? 1u : 0u;
	}
	return left->tcp_port == right->tcp_port && strcmp(left->tcp_host, right->tcp_host) == 0 ? 1u : 0u;
}

static uint32_t mrd_is_wildcard(const char *host)
{
	if (strcmp(host, "0.0.0.0") == 0 || strcmp(host, "::") == 0 || strcmp(host, "*") == 0) {
		return 1u;
	}
	return 0u;
}

static SparkStatus mrd_verify_paths(const SparkModelResidentDeployment *dep)
{
	if (!SparkPathIsNormalized(dep->adapter_shared_object_path, false) ||
		!SparkPathIsNormalized(dep->driver_shared_object_path, false) ||
		!SparkPathIsNormalized(dep->transport_shared_object_path, false)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (mrd_has_text(dep->driver_program_name) == 0u || mrd_has_text(dep->transport_mode) == 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (dep->tokenizer_asset_path != 0 && !SparkPathIsNormalized(dep->tokenizer_asset_path, false)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (dep->tokenizer_vocabulary_size != 0u &&
		dep->runtime_limits.output_vocabulary != dep->tokenizer_vocabulary_size) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_verify_kv_limits(const SparkModelResidentDeployment *dep)
{
	const SparkModelServingRuntimeLimits *lim = &dep->runtime_limits;
	if ((lim->kv_logical_page_capacity == 0u) != (lim->kv_physical_page_capacity == 0u)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (lim->kv_physical_page_capacity == 0u) {
		return SPARK_STATUS_OK;
	}
	if (lim->kv_physical_page_capacity < lim->max_active_sequence_count ||
		lim->kv_logical_page_capacity < lim->resident_sequence_capacity ||
		lim->kv_physical_page_capacity > lim->kv_logical_page_capacity) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_verify_limits(const SparkModelResidentDeployment *deployment)
{
	const SparkModelServingRuntimeLimits *lim = &deployment->runtime_limits;
	SparkStatus st;
	if (lim->max_inflight_submission_count == 0u ||
		lim->max_inflight_submission_count > SPARK_MODEL_SERVING_ADAPTER_MAX_INFLIGHT_SUBMISSION_COUNT) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (lim->max_active_sequence_count == 0u ||
		lim->max_active_sequence_count > SPARK_MODEL_SERVING_ADAPTER_MAX_ACTIVE_SEQUENCE_COUNT) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (lim->max_input_row_count < lim->max_active_sequence_count ||
		lim->max_input_row_count > SPARK_MODEL_SERVING_ADAPTER_MAX_INPUT_ROW_COUNT) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (lim->resident_sequence_capacity < lim->max_active_sequence_count ||
		lim->resident_sequence_capacity > SPARK_MODEL_SERVING_ADAPTER_MAX_RESIDENT_SEQUENCE_COUNT) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (deployment->max_shared_input_row_count > lim->max_input_row_count) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	st = mrd_verify_kv_limits(deployment);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	if (deployment->max_sequence_positions == 1u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (strcmp(deployment->transport_mode,"host-rdma") != 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (deployment->transport_control_port_base == 0u ||
		deployment->transport_control_port_base > UINT16_MAX - (deployment->node_count - 1u)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_verify_node_paths(const SparkModelResidentDeploymentNode *node)
{
	if (!SparkPathIsNormalized(node->runtime_root, true) ||
		!SparkPathIsNormalized(node->adapter_configuration_path, false)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (mrd_has_text(node->node_target) == 0u || mrd_has_text(node->transport_host) == 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (node->kv_backing_directory == 0 || !SparkPathIsNormalized(node->kv_backing_directory, true)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (node->kv_partition == 0 || !SparkPathIsNormalized(node->kv_partition, true)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (node->kv_snapshot_directory != 0 && !SparkPathIsNormalized(node->kv_snapshot_directory, true)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (SparkModelResidentEndpointValidate(&node->control_endpoint) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_verify_node_uniq(const SparkModelResidentDeployment *dep, uint32_t idx)
{
	const SparkModelResidentDeploymentNode *node = &dep->nodes[idx];
	for (uint32_t prev = 0u; prev < idx; prev++) {
		const SparkModelResidentDeploymentNode *other = &dep->nodes[prev];
		if (strcmp(node->transport_host, other->transport_host) == 0) {
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
		if (mrd_endpoints_eq(&node->control_endpoint, &other->control_endpoint) != 0u) {
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_verify_rank_slot(
	const SparkModelResidentDeployment *dep,
	uint32_t idx,
	uint8_t *ranks,
	uint8_t *stages)
{
	const SparkModelResidentDeploymentNode *node = &dep->nodes[idx];
	SparkStatus st;
	if (node->rank_index >= dep->node_count || node->stage_index >= dep->node_count) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (ranks[node->rank_index] != 0u || stages[node->stage_index] != 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	st = mrd_verify_node_paths(node);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	if (mrd_is_wildcard(node->transport_host) != 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (node->control_endpoint.kind == SPARK_MODEL_RESIDENT_ENDPOINT_KIND_TCP &&
		mrd_is_wildcard(node->control_endpoint.tcp_host) != 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	st = mrd_verify_node_uniq(dep, idx);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	ranks[node->rank_index] = 1u;
	stages[node->stage_index] = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_verify_layout(const SparkModelResidentDeployment *dep)
{
	uint8_t ranks[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT];
	uint8_t stages[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT];
	SparkStatus st;
	if (dep == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (dep->abi_version != SPARK_MODEL_RESIDENT_DEPLOYMENT_ABI_VERSION ||
		dep->descriptor_bytes != SPARK_MODEL_RESIDENT_DEPLOYMENT_BYTES) {
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	}
	if (dep->schema_version != SPARK_MODEL_RESIDENT_DEPLOYMENT_SCHEMA_VERSION ||
		dep->node_count == 0u ||
		dep->node_count > SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (dep->coordinator_rank_index >= dep->node_count) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	st = mrd_verify_paths(dep);
	if (st == SPARK_STATUS_OK) {
		st = mrd_verify_limits(dep);
	}
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	memset(ranks, 0, sizeof(ranks));
	memset(stages, 0, sizeof(stages));
	for (uint32_t idx = 0u; idx < dep->node_count; idx++) {
		st = mrd_verify_rank_slot(dep, idx, ranks, stages);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus mrd_load_sections(MrdCtx *ctx, int32_t root, SparkModelResidentDeployment *dep)
{
	int32_t rt_obj = -1;
	SparkStatus st = mrd_parse_adapter(ctx, root, dep);
	if (st == SPARK_STATUS_OK) {
		st = mrd_parse_driver(ctx, root, dep);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_parse_transport(ctx, root, dep);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_parse_tokenizer(ctx, root, dep);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_parse_eos(ctx->doc, root, dep);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_parse_weightd(ctx, root, dep);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_parse_draft(ctx, root, dep);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_parse_chat(ctx, root, dep);
	}
	if (st == SPARK_STATUS_OK && mrd_find_key(ctx->doc, root, "request_inflight_budget_ms") >= 0) {
		st = mrd_read_u32(ctx->doc, root, "request_inflight_budget_ms", &dep->request_inflight_budget_ms);
		if (st == SPARK_STATUS_OK && dep->request_inflight_budget_ms < 1000u) {
			st = SPARK_STATUS_SCHEMA_ERROR;
		}
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_get_obj(ctx->doc, root, "runtime_limits", &rt_obj);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_parse_runtime(ctx->doc, rt_obj, dep);
	}
	if (st == SPARK_STATUS_OK) {
		st = mrd_parse_node_list(ctx, root, dep);
	}
	return st;
}

void SparkResidentDeployReset(SparkModelResidentDeployment *deployment)
{
	if (deployment == 0) {
		return;
	}
	memset(deployment, 0, sizeof(*deployment));
	deployment->abi_version = SPARK_MODEL_RESIDENT_DEPLOYMENT_ABI_VERSION;
	deployment->descriptor_bytes = SPARK_MODEL_RESIDENT_DEPLOYMENT_BYTES;
}

void SparkResidentDeployDestroy(SparkModelResidentDeployment *deployment)
{
	if (deployment == 0) {
		return;
	}
	if (deployment->string_arena != 0 && deployment->string_arena_bytes != 0u) {
		munmap(deployment->string_arena, deployment->string_arena_bytes);
	}
	SparkResidentDeployReset(deployment);
}

static SparkStatus mrd_parse_root_doc(MrdCtx *ctx, SparkModelResidentDeployment *dep)
{
	int32_t root = SparkJsonGetRootToken(ctx->doc);
	SparkStatus st;
	if (!SparkJsonTokenIsType(ctx->doc, root, SPARK_JSON_TOKEN_OBJECT))
		return SPARK_STATUS_SCHEMA_ERROR;
	st = mrd_check_keys(ctx->doc, root, MrdRootMembers, 13u, MRD_ROOT_REQUIRED_COUNT);
	if (st == SPARK_STATUS_OK)
		st = mrd_read_u32(ctx->doc, root, "schema_version", &dep->schema_version);
	if (st == SPARK_STATUS_OK &&
		dep->schema_version != SPARK_MODEL_RESIDENT_DEPLOYMENT_SCHEMA_VERSION)
		st = SPARK_STATUS_SCHEMA_ERROR;
	if (st == SPARK_STATUS_OK)
		st = mrd_read_u32(ctx->doc, root, "coordinator_rank_index", &dep->coordinator_rank_index);
	if (st == SPARK_STATUS_OK)
		st = mrd_load_sections(ctx, root, dep);
	if (st == SPARK_STATUS_OK)
		st = mrd_verify_layout(dep);
	return st;
}

SparkStatus SparkResidentDeployLoad(const char *path, SparkModelResidentDeployment *deployment)
{
	SparkJsonDocument doc;
	MrdCtx ctx;
	SparkStatus st;
	if (path == 0 || path[0] == '\0' || deployment == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkResidentDeployReset(deployment);
	SparkJsonDocumentReset(&doc);
	memset(&ctx, 0, sizeof(ctx));
	st = SparkJsonLoadFile(path, &doc);
	if (st == SPARK_STATUS_OK && doc.text_bytes > SIZE_MAX - 4096u)
		st = SPARK_STATUS_CAPACITY_EXCEEDED;
	if (st == SPARK_STATUS_OK)
		st = mrd_arena_open(&ctx.arena, doc.text_bytes + 4096u);
	if (st == SPARK_STATUS_OK) {
		ctx.doc = &doc;
		deployment->string_arena = ctx.arena.base;
		deployment->string_arena_bytes = ctx.arena.cap;
		st = mrd_parse_root_doc(&ctx, deployment);
	}
	SparkJsonDocumentDestroy(&doc);
	if (st != SPARK_STATUS_OK)
		SparkResidentDeployDestroy(deployment);
	SPARK_RETURN(st);
}

SparkStatus SparkResidentDeployCheckAdapter(
	const SparkModelResidentDeployment *deployment,
	const SparkModelServingAdapterDescriptor *descriptor)
{
	SparkStatus st;
	if (deployment == 0 || descriptor == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	st = mrd_verify_layout(deployment);
	if (st == SPARK_STATUS_OK) {
		st = SparkModelServingAdapterValidateRuntimeLimits(descriptor, &deployment->runtime_limits);
	}
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	if (deployment->node_count != descriptor->stage_count ||
		strcmp(deployment->driver_program_name, descriptor->driver_program_name) != 0) {
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static const SparkModelResidentDeploymentNode *ResidentDeployFindByU32(
	const SparkModelResidentDeployment *deployment,
	size_t field_offset,
	uint32_t target)
{
	if (deployment == 0 || deployment->node_count > SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT) {
		return 0;
	}
	for (uint32_t idx = 0u; idx < deployment->node_count; idx++) {
		uint32_t val = 0u;
		memcpy(&val, (const uint8_t *)&deployment->nodes[idx] + field_offset, sizeof(val));
		if (val == target) {
			return &deployment->nodes[idx];
		}
	}
	return 0;
}

const SparkModelResidentDeploymentNode *SparkResidentDeployFindRank(
	const SparkModelResidentDeployment *deployment,
	uint32_t rank_index)
{
	return ResidentDeployFindByU32(
		deployment, offsetof(SparkModelResidentDeploymentNode, rank_index), rank_index);
}

const SparkModelResidentDeploymentNode *SparkResidentDeployFindStage(
	const SparkModelResidentDeployment *deployment,
	uint32_t stage_index)
{
	return ResidentDeployFindByU32(
		deployment, offsetof(SparkModelResidentDeploymentNode, stage_index), stage_index);
}

SparkStatus SparkResidentDeployResolvePath(
	const SparkModelResidentDeploymentNode *node,
	const char *relative_path,
	char *resolved_path,
	uint32_t resolved_path_bytes)
{
	if (node == 0 || resolved_path == 0 || resolved_path_bytes == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SparkResolveRuntimePath(node->runtime_root, relative_path, resolved_path, resolved_path_bytes);
}

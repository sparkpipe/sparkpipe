#include "chat_template_tools.h"
#include "sparkpipe/spark_error_site.h"

static SparkChatTemplateOutcome ChatRoleHeader(const ChatRenderCtx *ctx, int32_t role,
	uint32_t leading, const char **header)
{
	*header = 0;
	if (role < 0 || !SparkJsonTokenIsType(ctx->doc, role, SPARK_JSON_TOKEN_STRING))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	if (SparkJsonStringEquals(ctx->doc, role, "user"))
		*header = ctx->tpl->user;
	else if (SparkJsonStringEquals(ctx->doc, role, "assistant"))
		*header = ctx->thinking ? ctx->tpl->assistant_thinking : ctx->tpl->assistant;
	else if (SparkJsonStringEquals(ctx->doc, role, "system"))
		*header = (ctx->thinking && leading != 0u) ? ctx->tpl->system_thinking : ctx->tpl->system;
	else if (SparkJsonStringEquals(ctx->doc, role, "observation"))
		*header = ctx->tpl->observation;
	return *header != 0 ? SPARK_CHAT_TEMPLATE_RENDERED : SPARK_CHAT_TEMPLATE_ROLE_UNSUPPORTED;
}

static const char *ChatRoleSuffix(const SparkModelResidentChatTemplate *tpl,
	const SparkJsonDocument *doc, int32_t role)
{
	const char *suffix = 0;
	if (role < 0)
		return "";
	if (SparkJsonStringEquals(doc, role, "assistant"))
		suffix = tpl->assistant_suffix;
	else if (SparkJsonStringEquals(doc, role, "user"))
		suffix = tpl->user_suffix;
	else if (SparkJsonStringEquals(doc, role, "system"))
		suffix = tpl->system_turn_suffix;
	else if (SparkJsonStringEquals(doc, role, "observation"))
		suffix = tpl->observation_suffix;
	return suffix != 0 ? suffix : "";
}

static const char *ChatSystemSuffix(const SparkModelResidentChatTemplate *tpl,
	bool thinking, bool leading_system)
{
	const char *suffix = thinking ? tpl->system_suffix_thinking : tpl->system_suffix;
	return (leading_system && suffix != 0) ? suffix : "";
}

static uint32_t ChatHasLeadingSystem(const SparkJsonDocument *doc, int32_t messages)
{
	int32_t first = SparkJsonGetArrayElement(doc, messages, 0u);
	int32_t role;
	if (first < 0 || !SparkJsonTokenIsType(doc, first, SPARK_JSON_TOKEN_OBJECT))
		return 0u;
	role = SparkJsonFindObjectMember(doc, first, "role");
	if (role < 0 || !SparkJsonTokenIsType(doc, role, SPARK_JSON_TOKEN_STRING))
		return 0u;
	return SparkJsonStringEquals(doc, role, "system") ? 1u : 0u;
}

static SparkChatTemplateOutcome ChatPrepareContext(const SparkModelResidentChatTemplate *tpl,
	const SparkJsonDocument *doc, int32_t root, bool thinking, ChatRenderCtx *ctx)
{
	int32_t messages = SparkJsonFindObjectMember(doc, root, "messages");
	uint32_t count;
	SparkChatTemplateOutcome tool_out;
	if (messages < 0)
		return SPARK_CHAT_TEMPLATE_NOT_CHAT;
	if (tpl == 0 || tpl->declared == 0u)
		return SPARK_CHAT_TEMPLATE_MISSING;
	if (!SparkJsonTokenIsType(doc, messages, SPARK_JSON_TOKEN_ARRAY))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	count = SparkJsonGetArrayElementCount(doc, messages);
	if (count == 0u)
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	if (thinking && tpl->generation_thinking == 0)
		return SPARK_CHAT_TEMPLATE_THINKING_UNSUPPORTED;
	tool_out = chat_inspect_tools(doc, root, messages, count, &ctx->tools);
	if (tool_out != SPARK_CHAT_TEMPLATE_RENDERED)
		return tool_out;
	ctx->tpl = tpl;
	ctx->doc = doc;
	ctx->messages = messages;
	ctx->message_count = count;
	ctx->leading_system = ChatHasLeadingSystem(doc, messages);
	ctx->thinking = thinking;
	ctx->tail_offset = 0u;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static SparkChatTemplateOutcome chat_render_tools_lead_alloc(
	ChatRenderCtx *ctx, SparkChatTemplateText *rendered)
{
	const char *sys_hdr = ctx->thinking && ctx->tpl->system_thinking != 0
		? ctx->tpl->system_thinking : ctx->tpl->system;
	const char *sys_turn_sfx = ctx->tpl->system_turn_suffix != 0
		? ctx->tpl->system_turn_suffix : "";
	SparkChatTemplateOutcome out;
	if (sys_hdr == 0)
		return SPARK_CHAT_TEMPLATE_ROLE_UNSUPPORTED;
	if (!chat_append_cstr(rendered, sys_hdr) || !chat_append_tools_preamble(ctx, rendered))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	out = chat_push_sys_body_alloc(ctx, rendered);
	if (out != SPARK_CHAT_TEMPLATE_RENDERED)
		return out;
	if (!chat_append_cstr(rendered, ChatSystemSuffix(ctx->tpl, ctx->thinking, true)) ||
		!chat_append_cstr(rendered, sys_turn_sfx) ||
		!chat_append_cstr(rendered, ctx->tpl->turn_suffix))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static SparkChatTemplateOutcome chat_init_rendered_alloc(
	ChatRenderCtx *ctx, SparkChatTemplateText *rendered)
{
	const char *extra;
	if (!chat_buf_init_alloc(rendered, 4096u) || !chat_append_cstr(rendered, ctx->tpl->prefix))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	if (ctx->tools.inject_tools != 0u)
		return chat_render_tools_lead_alloc(ctx, rendered);
	if (ctx->leading_system != 0u)
		return SPARK_CHAT_TEMPLATE_RENDERED;
	extra = ctx->thinking ? ctx->tpl->thinking_prefix : ctx->tpl->plain_prefix;
	return chat_append_cstr(rendered, extra)
		? SPARK_CHAT_TEMPLATE_RENDERED : SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
}

static SparkChatTemplateOutcome chat_copy_turn_text_alloc(
	const SparkJsonDocument *doc, int32_t entry, int32_t allow_null, char **piece, uint32_t *bytes)
{
	int32_t content = SparkJsonFindObjectMember(doc, entry, "content");
	*piece = 0;
	*bytes = 0u;
	if (allow_null != 0 && (content < 0 || chat_tok_is_null(doc, content)))
		return SPARK_CHAT_TEMPLATE_RENDERED;
	if (content < 0 || !SparkJsonTokenIsType(doc, content, SPARK_JSON_TOKEN_STRING) ||
		SparkJsonCopyStringBytes(doc, content, piece, bytes) != SPARK_STATUS_OK)
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static int32_t chat_find_turn_calls(const ChatRenderCtx *ctx, int32_t entry, int32_t role)
{
	int32_t tc;
	if (ctx->tools.tool_mode == 0u || !SparkJsonStringEquals(ctx->doc, role, "assistant"))
		return -1;
	tc = SparkJsonFindObjectMember(ctx->doc, entry, "tool_calls");
	if (tc < 0 || !SparkJsonTokenIsType(ctx->doc, tc, SPARK_JSON_TOKEN_ARRAY))
		return -1;
	return SparkJsonGetArrayElementCount(ctx->doc, tc) > 0u ? tc : -1;
}

static SparkChatTemplateOutcome chat_finish_turn(
	ChatRenderCtx *ctx, SparkChatTemplateText *rendered, int32_t role, uint32_t index)
{
	bool lead_sys = (index == 0u && ctx->leading_system != 0u);
	if (index + 1u == ctx->message_count)
		ctx->tail_offset = rendered->length;
	if (!chat_append_cstr(rendered, ChatSystemSuffix(ctx->tpl, ctx->thinking, lead_sys)) ||
		!chat_append_cstr(rendered, ChatRoleSuffix(ctx->tpl, ctx->doc, role)) ||
		!chat_append_cstr(rendered, ctx->tpl->turn_suffix))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static SparkChatTemplateOutcome chat_render_turn_alloc(
	ChatRenderCtx *ctx, SparkChatTemplateText *rendered, uint32_t index)
{
	int32_t entry = SparkJsonGetArrayElement(ctx->doc, ctx->messages, index);
	int32_t role;
	int32_t tc_arr;
	const char *header = 0;
	char *piece = 0;
	uint32_t piece_bytes = 0u;
	SparkChatTemplateOutcome out;
	if (entry < 0 || !SparkJsonTokenIsType(ctx->doc, entry, SPARK_JSON_TOKEN_OBJECT))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	role = SparkJsonFindObjectMember(ctx->doc, entry, "role");
	if (ctx->tools.tool_mode != 0u && role >= 0 && SparkJsonStringEquals(ctx->doc, role, "tool"))
		return chat_render_tool_turn_alloc(ctx, rendered, entry, index);
	out = ChatRoleHeader(ctx, role, index == 0u ? 1u : 0u, &header);
	if (out != SPARK_CHAT_TEMPLATE_RENDERED)
		return out;
	tc_arr = chat_find_turn_calls(ctx, entry, role);
	out = chat_copy_turn_text_alloc(ctx->doc, entry, tc_arr >= 0 ? 1 : 0, &piece, &piece_bytes);
	if (out != SPARK_CHAT_TEMPLATE_RENDERED)
		return out;
	if (!chat_append_cstr(rendered, header) || !chat_append_bytes(rendered, piece, piece_bytes))
		out = SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	chat_str_free(piece);
	if (out == SPARK_CHAT_TEMPLATE_RENDERED && tc_arr >= 0)
		out = chat_push_calls_alloc(ctx->doc, tc_arr, piece_bytes, rendered);
	return out == SPARK_CHAT_TEMPLATE_RENDERED
		? chat_finish_turn(ctx, rendered, role, index) : out;
}

static SparkChatTemplateOutcome chat_render_ctx_alloc(
	ChatRenderCtx *ctx, SparkChatTemplateText *rendered)
{
	SparkChatTemplateOutcome outcome = chat_init_rendered_alloc(ctx, rendered);
	uint32_t idx = (ctx->tools.inject_tools != 0u && ctx->leading_system != 0u) ? 1u : 0u;
	const char *gen = ctx->thinking ? ctx->tpl->generation_thinking : ctx->tpl->generation;
	for (; outcome == SPARK_CHAT_TEMPLATE_RENDERED && idx < ctx->message_count; idx++)
		outcome = chat_render_turn_alloc(ctx, rendered, idx);
	if (outcome == SPARK_CHAT_TEMPLATE_RENDERED && !chat_append_cstr(rendered, gen))
		outcome = SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	if (outcome != SPARK_CHAT_TEMPLATE_RENDERED || rendered->length > UINT32_MAX) {
		chat_buf_free(rendered);
		return outcome != SPARK_CHAT_TEMPLATE_RENDERED ? outcome : SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	}
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

SparkChatTemplateOutcome SparkChatTemplateRenderWithSuffix(
	const SparkModelResidentChatTemplate *chat_template,
	const SparkJsonDocument *document, int32_t root, bool thinking, char **text,
	uint32_t *text_bytes, uint32_t *suffix_offset)
{
	ChatRenderCtx ctx;
	SparkChatTemplateText rendered = {0, 0u, 0u};
	SparkChatTemplateOutcome outcome;
	if (document == 0 || root < 0 || text == 0 || text_bytes == 0)
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	*text = 0;
	*text_bytes = 0u;
	if (suffix_offset != 0)
		*suffix_offset = 0u;
	outcome = ChatPrepareContext(chat_template, document, root, thinking, &ctx);
	if (outcome == SPARK_CHAT_TEMPLATE_RENDERED)
		outcome = chat_render_ctx_alloc(&ctx, &rendered);
	if (outcome != SPARK_CHAT_TEMPLATE_RENDERED)
		return outcome;
	*text = rendered.bytes;
	*text_bytes = (uint32_t)rendered.length;
	if (suffix_offset != 0)
		*suffix_offset = (uint32_t)ctx.tail_offset;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

SparkChatTemplateOutcome SparkChatTemplateRender(
	const SparkModelResidentChatTemplate *chat_template,
	const SparkJsonDocument *document, int32_t root, bool thinking, char **text, uint32_t *text_bytes)
{
	return SparkChatTemplateRenderWithSuffix(chat_template, document, root, thinking, text, text_bytes, 0);
}

const char *SparkChatTemplateOutcomeCode(SparkChatTemplateOutcome outcome)
{
	switch (outcome) {
	case SPARK_CHAT_TEMPLATE_RENDERED:
		return "rendered";
	case SPARK_CHAT_TEMPLATE_NOT_CHAT:
		return "not_chat";
	case SPARK_CHAT_TEMPLATE_MISSING:
		return "chat_template_missing";
	case SPARK_CHAT_TEMPLATE_INVALID_MESSAGES:
		return "invalid_messages";
	case SPARK_CHAT_TEMPLATE_ROLE_UNSUPPORTED:
		return "role_unsupported";
	case SPARK_CHAT_TEMPLATE_THINKING_UNSUPPORTED:
		return "thinking_unsupported";
	case SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY:
		return "oom";
	}
	return "invalid_messages";
}

const char *SparkChatTemplateOutcomeMessage(SparkChatTemplateOutcome outcome)
{
	switch (outcome) {
	case SPARK_CHAT_TEMPLATE_MISSING:
		return "this deployment declares no chat_template; send prompt or prompt_token_ids";
	case SPARK_CHAT_TEMPLATE_INVALID_MESSAGES:
		return "messages must be a non-empty array of objects with string role and content";
	case SPARK_CHAT_TEMPLATE_ROLE_UNSUPPORTED:
		return "a message role is not declared by this deployment's chat_template";
	case SPARK_CHAT_TEMPLATE_THINKING_UNSUPPORTED:
		return "this deployment's chat_template declares no thinking generation";
	case SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY:
		return "out of memory rendering the chat prompt";
	case SPARK_CHAT_TEMPLATE_RENDERED:
	case SPARK_CHAT_TEMPLATE_NOT_CHAT:
		break;
	}
	return "chat prompt rendered";
}

static uint32_t ChatControlMarker(const SparkModelResidentChatTemplate *tpl, const char *marker)
{
	uint32_t limit = tpl->control_marker_count;
	uint32_t index;
	if (limit > SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS)
		limit = SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS;
	for (index = 0u; index < limit; index++) {
		if (tpl->control_markers[index] != 0 && strcmp(tpl->control_markers[index], marker) == 0)
			return 1u;
	}
	return 0u;
}

static int32_t ChatTokenMatches(const SparkModelResidentChatTemplate *tpl,
	const SparkTokenizerSpecialToken *tok, const char *marker, size_t marker_bytes)
{
	if (tok->text == 0 || tok->text_bytes != marker_bytes)
		return 0;
	if (tok->is_special == 0u && ChatControlMarker(tpl, marker) == 0u)
		return 0;
	return memcmp(tok->text, marker, marker_bytes) == 0 ? 1 : 0;
}

static int32_t ChatStopsValid(const SparkModelResidentChatTemplate *tpl,
	const uint32_t *stop_ids, const uint32_t *stop_count, const char **unresolved_marker)
{
	if (tpl == 0 || stop_ids == 0 || stop_count == 0 || unresolved_marker == 0)
		return 0;
	if (tpl->declared == 0u)
		return 0;
	return tpl->stop_marker_count <= SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS &&
		tpl->control_marker_count <= SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS;
}

SparkStatus SparkChatTemplateResolveStops(const SparkModelResidentChatTemplate *chat_template,
	const SparkTokenizerSpecialToken *special_tokens, uint32_t special_token_count,
	uint32_t *stop_ids, uint32_t *stop_count, const char **unresolved_marker)
{
	uint32_t m_idx;
	if (!ChatStopsValid(chat_template, stop_ids, stop_count, unresolved_marker))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*stop_count = 0u;
	*unresolved_marker = 0;
	for (m_idx = 0u; m_idx < chat_template->stop_marker_count; m_idx++) {
		const char *marker = chat_template->stop_markers[m_idx];
		size_t marker_bytes;
		uint32_t matches = 0u;
		uint32_t t_idx;
		if (marker == 0)
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		marker_bytes = strlen(marker);
		for (t_idx = 0u; special_tokens != 0 && t_idx < special_token_count; t_idx++) {
			if (ChatTokenMatches(chat_template, &special_tokens[t_idx], marker, marker_bytes)) {
				stop_ids[m_idx] = special_tokens[t_idx].token_id;
				matches++;
			}
		}
		if (matches != 1u) {
			*unresolved_marker = marker;
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
	}
	*stop_count = chat_template->stop_marker_count;
	return SPARK_STATUS_OK;
}

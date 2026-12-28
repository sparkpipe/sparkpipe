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
		*header = (ctx->thinking && leading) ? ctx->tpl->system_thinking : ctx->tpl->system;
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
	int32_t role = (first >= 0 && SparkJsonTokenIsType(doc, first, SPARK_JSON_TOKEN_OBJECT))
		? SparkJsonFindObjectMember(doc, first, "role") : -1;
	return (role >= 0 && SparkJsonStringEquals(doc, role, "system")) ? 1u : 0u;
}

static SparkChatTemplateOutcome ChatPrepareContext(const SparkModelResidentChatTemplate *tpl,
	const SparkJsonDocument *doc, int32_t root, bool thinking, ChatRenderCtx *ctx)
{
	int32_t messages = SparkJsonFindObjectMember(doc, root, "messages");
	uint32_t count;
	SparkChatTemplateOutcome tool_out;
	if (messages < 0)
		return SPARK_CHAT_TEMPLATE_NOT_CHAT;
	if (!tpl || !tpl->declared)
		return SPARK_CHAT_TEMPLATE_MISSING;
	if (!SparkJsonTokenIsType(doc, messages, SPARK_JSON_TOKEN_ARRAY))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	count = SparkJsonGetArrayElementCount(doc, messages);
	if (!count)
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	if (thinking && !tpl->generation_thinking)
		return SPARK_CHAT_TEMPLATE_THINKING_UNSUPPORTED;
	tool_out = chat_inspect_tools(doc, root, messages, count, &ctx->tools);
	if (tool_out)
		return tool_out;
	*ctx = (ChatRenderCtx){tpl, doc, messages, count, ChatHasLeadingSystem(doc, messages), thinking, 0u, ctx->tools};
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static SparkChatTemplateOutcome ChatRenderToolsLead(ChatRenderCtx *ctx, SparkChatTemplateText *rendered)
{
	const char *sys_hdr = ctx->thinking && ctx->tpl->system_thinking
		? ctx->tpl->system_thinking : ctx->tpl->system;
	const char *sys_turn_sfx = ctx->tpl->system_turn_suffix ? ctx->tpl->system_turn_suffix : "";
	if (!sys_hdr)
		return SPARK_CHAT_TEMPLATE_ROLE_UNSUPPORTED;
	if (!chat_append_cstr(rendered, sys_hdr))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	SparkChatTemplateOutcome out = chat_append_tools_preamble(ctx, rendered);
	if (!out)
		out = chat_push_sys_body(ctx, rendered);
	if (out)
		return out;
	if (!chat_append_cstr(rendered, ChatSystemSuffix(ctx->tpl, ctx->thinking, true)) ||
		!chat_append_cstr(rendered, sys_turn_sfx) ||
		!chat_append_cstr(rendered, ctx->tpl->turn_suffix))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static int32_t ChatShouldAppendExtra(const ChatRenderCtx *ctx, const char *extra)
{
	if (!extra || !extra[0] || ctx->leading_system)
		return 0;
	if (!ctx->tools.inject_tools)
		return 1;
	if (ctx->tpl->prefix && !strcmp(extra, ctx->tpl->prefix))
		return 0;
	if (ctx->thinking && ctx->tpl->system_thinking && !strcmp(extra, ctx->tpl->system_thinking))
		return 0;
	return 1;
}

static SparkChatTemplateOutcome ChatStartPrompt(
	ChatRenderCtx *ctx, SparkChatTemplateText *rendered, char *arena, uint32_t cap)
{
	const char *extra = ctx->thinking ? ctx->tpl->thinking_prefix : ctx->tpl->plain_prefix;
	if (!chat_buf_prepare(rendered, arena, cap) || !chat_append_cstr(rendered, ctx->tpl->prefix))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	if (ctx->tools.inject_tools) {
		SparkChatTemplateOutcome out = ChatRenderToolsLead(ctx, rendered);
		if (out)
			return out;
	}
	if (!ChatShouldAppendExtra(ctx, extra))
		return SPARK_CHAT_TEMPLATE_RENDERED;
	return chat_append_cstr(rendered, extra)
		? SPARK_CHAT_TEMPLATE_RENDERED : SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
}

static int32_t ChatFindTurnCalls(const ChatRenderCtx *ctx, int32_t entry, int32_t role)
{
	if (!ctx->tools.tool_mode || !SparkJsonStringEquals(ctx->doc, role, "assistant"))
		return -1;
	int32_t tc = SparkJsonFindObjectMember(ctx->doc, entry, "tool_calls");
	if (tc < 0 || !SparkJsonTokenIsType(ctx->doc, tc, SPARK_JSON_TOKEN_ARRAY))
		return -1;
	return SparkJsonGetArrayElementCount(ctx->doc, tc) > 0u ? tc : -1;
}

static SparkChatTemplateOutcome ChatFinishTurn(
	ChatRenderCtx *ctx, SparkChatTemplateText *rendered, int32_t role, uint32_t index)
{
	bool lead_sys = (!index && ctx->leading_system);
	if (index + 1u == ctx->message_count)
		ctx->tail_offset = rendered->length;
	if (!chat_append_cstr(rendered, ChatSystemSuffix(ctx->tpl, ctx->thinking, lead_sys)) ||
		!chat_append_cstr(rendered, ChatRoleSuffix(ctx->tpl, ctx->doc, role)) ||
		!chat_append_cstr(rendered, ctx->tpl->turn_suffix))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static SparkChatTemplateOutcome ChatRenderTurn(
	ChatRenderCtx *ctx, SparkChatTemplateText *rendered, uint32_t index)
{
	int32_t entry = SparkJsonGetArrayElement(ctx->doc, ctx->messages, index);
	const char *header = 0;
	uint32_t piece_bytes = 0u;
	if (entry < 0 || !SparkJsonTokenIsType(ctx->doc, entry, SPARK_JSON_TOKEN_OBJECT))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	int32_t role = SparkJsonFindObjectMember(ctx->doc, entry, "role");
	if (ctx->tools.tool_mode && role >= 0 && SparkJsonStringEquals(ctx->doc, role, "tool"))
		return chat_render_tool_turn(ctx, rendered, entry, index);
	SparkChatTemplateOutcome out = ChatRoleHeader(ctx, role, !index ? 1u : 0u, &header);
	if (out)
		return out;
	int32_t tc_arr = ChatFindTurnCalls(ctx, entry, role);
	int32_t content = SparkJsonFindObjectMember(ctx->doc, entry, "content");
	if (!chat_append_cstr(rendered, header))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	if (SparkJsonStringEquals(ctx->doc, role, "observation"))
		out = (content >= 0 && SparkJsonTokenIsType(ctx->doc, (uint32_t)content, SPARK_JSON_TOKEN_STRING))
			? chat_push_safe_val(ctx->tpl, rendered, ctx->doc, content)
			: SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	else if (!(tc_arr >= 0 && (content < 0 || chat_tok_is_null(ctx->doc, content))))
		out = chat_push_decoded(rendered, ctx->doc, content, &piece_bytes);
	if (!out && tc_arr >= 0)
		out = chat_push_calls(ctx, tc_arr, piece_bytes, rendered);
	return !out ? ChatFinishTurn(ctx, rendered, role, index) : out;
}

static SparkChatTemplateOutcome ChatRenderAll(
	ChatRenderCtx *ctx, SparkChatTemplateText *rendered, char *arena, uint32_t cap)
{
	SparkChatTemplateOutcome out = ChatStartPrompt(ctx, rendered, arena, cap);
	uint32_t idx = (ctx->tools.inject_tools && ctx->leading_system) ? 1u : 0u;
	const char *gen = ctx->thinking ? ctx->tpl->generation_thinking : ctx->tpl->generation;
	for (; !out && idx < ctx->message_count; idx++)
		out = ChatRenderTurn(ctx, rendered, idx);
	if (!out && !chat_append_cstr(rendered, gen))
		out = SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	if (out || rendered->length > UINT32_MAX) {
		chat_buf_free(rendered);
		return out ? out : SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	}
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

SparkChatTemplateOutcome SparkChatRenderEx(const SparkChatRenderReq *req)
{
	ChatRenderCtx ctx;
	SparkChatTemplateText rendered = {0, 0u, 0u};
	if (!req || !req->document || req->root < 0)
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	if (!req->text_bytes || (!req->text && !req->arena_buffer))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	if (req->text)
		*req->text = 0;
	*req->text_bytes = 0u;
	if (req->suffix_offset)
		*req->suffix_offset = 0u;
	SparkChatTemplateOutcome out = ChatPrepareContext(
		req->chat_template, req->document, req->root, req->thinking, &ctx);
	if (!out)
		out = ChatRenderAll(&ctx, &rendered, req->arena_buffer, req->arena_capacity);
	if (out)
		return out;
	if (req->text)
		*req->text = rendered.bytes;
	*req->text_bytes = (uint32_t)rendered.length;
	if (req->suffix_offset)
		*req->suffix_offset = (uint32_t)ctx.tail_offset;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

const char *SparkChatTemplateOutcomeCode(SparkChatTemplateOutcome outcome)
{
	switch (outcome) {
	case SPARK_CHAT_TEMPLATE_RENDERED: return "rendered";
	case SPARK_CHAT_TEMPLATE_NOT_CHAT: return "not_chat";
	case SPARK_CHAT_TEMPLATE_MISSING: return "chat_template_missing";
	case SPARK_CHAT_TEMPLATE_INVALID_MESSAGES: return "invalid_messages";
	case SPARK_CHAT_TEMPLATE_ROLE_UNSUPPORTED: return "role_unsupported";
	case SPARK_CHAT_TEMPLATE_THINKING_UNSUPPORTED: return "thinking_unsupported";
	case SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY: return "oom";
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
	uint32_t lim = tpl->control_marker_count < SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS
		? tpl->control_marker_count : SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS;
	for (uint32_t i = 0u; i < lim; i++) {
		if (tpl->control_markers[i] && !strcmp(tpl->control_markers[i], marker))
			return 1u;
	}
	return 0u;
}

static int32_t ChatTokenMatches(const SparkModelResidentChatTemplate *tpl,
	const SparkTokenizerSpecialToken *tok, const char *marker, size_t marker_bytes)
{
	if (!tok->text || tok->text_bytes != marker_bytes)
		return 0;
	if (!tok->is_special && !ChatControlMarker(tpl, marker))
		return 0;
	return !memcmp(tok->text, marker, marker_bytes) ? 1 : 0;
}

static int32_t ChatStopsValid(const SparkChatStopsReq *req)
{
	if (!req || !req->chat_template || !req->stop_ids)
		return 0;
	if (!req->stop_count || !req->unresolved_marker || !req->chat_template->declared)
		return 0;
	return req->chat_template->stop_marker_count <= SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS &&
		req->chat_template->control_marker_count <= SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS;
}

SparkStatus SparkChatResolveStops(const SparkChatStopsReq *req)
{
	if (!ChatStopsValid(req))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*req->stop_count = 0u;
	*req->unresolved_marker = 0;
	for (uint32_t m = 0u; m < req->chat_template->stop_marker_count; m++) {
		const char *marker = req->chat_template->stop_markers[m];
		if (!marker)
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		size_t mlen = strlen(marker);
		uint32_t matches = 0u;
		for (uint32_t t = 0u; req->special_tokens && t < req->special_token_count; t++) {
			if (ChatTokenMatches(req->chat_template, &req->special_tokens[t], marker, mlen)) {
				req->stop_ids[m] = req->special_tokens[t].token_id;
				matches++;
			}
		}
		if (matches != 1u) {
			*req->unresolved_marker = marker;
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
	}
	*req->stop_count = req->chat_template->stop_marker_count;
	return SPARK_STATUS_OK;
}

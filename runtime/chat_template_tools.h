#ifndef SPARKPIPE_CHAT_TEMPLATE_TOOLS_H
#define SPARKPIPE_CHAT_TEMPLATE_TOOLS_H

#include "runtime/json_obj_iter.h"
#include "sparkpipe/spark_chat_template.h"

#include <stdint.h>
#include <string.h>

#define CHAT_TOOL_CHOICE_AUTO 0u
#define CHAT_TOOL_CHOICE_NONE 1u
#define CHAT_TOOL_CHOICE_REQ 2u
#define CHAT_TOOL_CHOICE_FUNC 3u
#define CHAT_ARGS_RAW_CAP 16384u
#define CHAT_ARGS_TOK_CAP 1024u

typedef SparkDynText SparkChatTemplateText;

typedef struct ChatToolSpec {
	int32_t tools_tok;
	uint32_t tools_count;
	uint32_t choice_mode;
	int32_t forced_name_tok;
	uint32_t tool_mode;
	uint32_t inject_tools;
} ChatToolSpec;

typedef struct ChatRenderCtx {
	const SparkModelResidentChatTemplate *tpl;
	const SparkJsonDocument *doc;
	int32_t messages;
	uint32_t message_count;
	uint32_t leading_system;
	bool thinking;
	size_t tail_offset;
	ChatToolSpec tools;
} ChatRenderCtx;

#define chat_buf_free spark_dyn_text_free
#define chat_append_bytes spark_dyn_text_push_bytes
#define chat_append_cstr spark_dyn_text_push_cstr
#define chat_tok_is_null spark_json_tok_is_null

static int32_t chat_buf_prepare(SparkChatTemplateText *text, char *arena, uint32_t cap)
{
	*text = (SparkChatTemplateText){
		arena, 0u, arena != 0 ? ((size_t)cap | SPARK_DYN_TEXT_FIXED_BIT) : 0u
	};
	if (!arena && !spark_dyn_text_grow_alloc(text, 4096u))
		return 0;
	if ((text->capacity & ~SPARK_DYN_TEXT_FIXED_BIT) == 0u)
		return 0;
	text->bytes[0] = '\0';
	return 1;
}

static SparkChatTemplateOutcome chat_push_decoded(
	SparkChatTemplateText *out, const SparkJsonDocument *doc, int32_t tok, uint32_t *len_out)
{
	uint32_t cap;
	uint32_t n = 0u;
	if (tok < 0 || !SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_STRING))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	cap = (uint32_t)(doc->tokens[tok].end - doc->tokens[tok].start) + 1u;
	if (!spark_dyn_text_grow_alloc(out, out->length + cap))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	if (SparkJsonDecodeToBuffer(doc, tok, out->bytes + out->length, cap, &n))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	out->length += n;
	out->bytes[out->length] = '\0';
	if (len_out)
		*len_out = n;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static uint32_t chat_tag_ident_clean(const char *s, uint32_t n)
{
	if (!n)
		return 0u;
	for (uint32_t i = 0u; i < n; i++) {
		char c = s[i];
		if (c == '<' || c == '>' || c == '\0')
			return 0u;
		if (c == '\r' || c == '\n')
			return 0u;
	}
	return 1u;
}

static uint32_t chat_has_sub(const char *s, uint32_t n, const char *needle)
{
	size_t m = needle ? strlen(needle) : 0u;
	return (m && n >= m && memmem(s, n, needle, m) != 0) ? 1u : 0u;
}

static uint32_t chat_has_marker_list(
	const char *s, uint32_t n, const char *const *list, uint32_t count)
{
	uint32_t lim = count < SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS
		? count : SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS;
	for (uint32_t i = 0u; i < lim; i++) {
		if (chat_has_sub(s, n, list[i]))
			return 1u;
	}
	return 0u;
}

static uint32_t chat_val_has_breakout(
	const SparkModelResidentChatTemplate *tpl, const char *s, uint32_t n)
{
	static const char *const tags[] = {
		"</parameter>", "</function>", "</tool_call>", "<tool_call>",
		"<tool_response>", "</tool_response>", "<think>", "</think>"
	};
	for (uint32_t t = 0u; t < 8u; t++) {
		if (chat_has_sub(s, n, tags[t]))
			return 1u;
	}
	if (!tpl)
		return 0u;
	if (chat_has_marker_list(s, n, (const char *const *)tpl->stop_markers, tpl->stop_marker_count))
		return 1u;
	return chat_has_marker_list(s, n, (const char *const *)tpl->control_markers, tpl->control_marker_count);
}

static SparkChatTemplateOutcome chat_push_safe_ident(
	SparkChatTemplateText *out, const SparkJsonDocument *doc, int32_t tok)
{
	size_t base = out->length;
	uint32_t len = 0u;
	SparkChatTemplateOutcome st = chat_push_decoded(out, doc, tok, &len);
	if (st)
		return st;
	if (chat_tag_ident_clean(out->bytes + base, len))
		return SPARK_CHAT_TEMPLATE_RENDERED;
	out->length = base;
	out->bytes[base] = '\0';
	return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
}

static uint32_t chat_messages_have_calls(const SparkJsonDocument *doc, int32_t messages, uint32_t count)
{
	for (uint32_t i = 0u; i < count; i++) {
		int32_t entry = SparkJsonGetArrayElement(doc, messages, i);
		int32_t tc = (entry >= 0 && SparkJsonTokenIsType(doc, entry, SPARK_JSON_TOKEN_OBJECT))
			? SparkJsonFindObjectMember(doc, entry, "tool_calls") : -1;
		if (tc >= 0 && SparkJsonTokenIsType(doc, tc, SPARK_JSON_TOKEN_ARRAY))
			return 1u;
	}
	return 0u;
}

static SparkChatTemplateOutcome chat_parse_choice_str(
	const SparkJsonDocument *doc, int32_t tc, ChatToolSpec *spec)
{
	if (SparkJsonStringEquals(doc, tc, "auto"))
		return SPARK_CHAT_TEMPLATE_RENDERED;
	if (SparkJsonStringEquals(doc, tc, "none")) {
		spec->choice_mode = CHAT_TOOL_CHOICE_NONE;
		return SPARK_CHAT_TEMPLATE_RENDERED;
	}
	if (SparkJsonStringEquals(doc, tc, "required") || SparkJsonStringEquals(doc, tc, "any")) {
		spec->choice_mode = CHAT_TOOL_CHOICE_REQ;
		return SPARK_CHAT_TEMPLATE_RENDERED;
	}
	return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
}

static SparkChatTemplateOutcome chat_parse_tool_choice(
	const SparkJsonDocument *doc, int32_t root, ChatToolSpec *spec)
{
	int32_t tc = SparkJsonFindObjectMember(doc, root, "tool_choice");
	int32_t fn;
	int32_t nm;
	spec->choice_mode = CHAT_TOOL_CHOICE_AUTO;
	spec->forced_name_tok = -1;
	if (tc < 0 || chat_tok_is_null(doc, tc))
		return SPARK_CHAT_TEMPLATE_RENDERED;
	if (SparkJsonTokenIsType(doc, tc, SPARK_JSON_TOKEN_STRING))
		return chat_parse_choice_str(doc, tc, spec);
	if (!SparkJsonTokenIsType(doc, tc, SPARK_JSON_TOKEN_OBJECT))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	fn = SparkJsonFindObjectMember(doc, tc, "function");
	nm = fn >= 0 && SparkJsonTokenIsType(doc, fn, SPARK_JSON_TOKEN_OBJECT)
		? SparkJsonFindObjectMember(doc, fn, "name")
		: SparkJsonFindObjectMember(doc, tc, "name");
	if (nm < 0 || !SparkJsonTokenIsType(doc, nm, SPARK_JSON_TOKEN_STRING))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	spec->choice_mode = CHAT_TOOL_CHOICE_FUNC;
	spec->forced_name_tok = nm;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static SparkChatTemplateOutcome chat_inspect_tools(
	const SparkJsonDocument *doc, int32_t root, int32_t messages, uint32_t msg_count, ChatToolSpec *spec)
{
	int32_t tools_tok = SparkJsonFindObjectMember(doc, root, "tools");
	uint32_t hist = chat_messages_have_calls(doc, messages, msg_count);
	SparkChatTemplateOutcome out;
	memset(spec, 0, sizeof(*spec));
	spec->tools_tok = -1;
	out = chat_parse_tool_choice(doc, root, spec);
	if (out)
		return out;
	if (tools_tok >= 0 && !chat_tok_is_null(doc, tools_tok)) {
		if (!SparkJsonTokenIsType(doc, tools_tok, SPARK_JSON_TOKEN_ARRAY))
			return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
		uint32_t n = SparkJsonGetArrayElementCount(doc, tools_tok);
		for (uint32_t i = 0u; i < n; i++) {
			int32_t el = SparkJsonGetArrayElement(doc, tools_tok, i);
			if (el < 0 || !SparkJsonTokenIsType(doc, el, SPARK_JSON_TOKEN_OBJECT))
				return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
		}
		spec->tools_tok = tools_tok;
		spec->tools_count = n;
	}
	spec->tool_mode = (spec->tools_tok >= 0 || hist) ? 1u : 0u;
	spec->inject_tools = (spec->tools_count > 0u && spec->choice_mode != CHAT_TOOL_CHOICE_NONE) ? 1u : 0u;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static SparkChatTemplateOutcome chat_append_choice_rule(
	const ChatRenderCtx *ctx, SparkChatTemplateText *out)
{
	if (ctx->tools.choice_mode == CHAT_TOOL_CHOICE_REQ &&
		!chat_append_cstr(out, "\n- You MUST call at least one function using <tool_call>"))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	if (ctx->tools.choice_mode != CHAT_TOOL_CHOICE_FUNC)
		return SPARK_CHAT_TEMPLATE_RENDERED;
	if (!chat_append_cstr(out, "\n- You MUST call function "))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	SparkChatTemplateOutcome st = chat_push_safe_ident(out, ctx->doc, ctx->tools.forced_name_tok);
	if (st)
		return st;
	return chat_append_cstr(out, " using <tool_call>")
		? SPARK_CHAT_TEMPLATE_RENDERED : SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
}

static SparkChatTemplateOutcome chat_append_tools_preamble(
	const ChatRenderCtx *ctx, SparkChatTemplateText *out)
{
	static const char head[] = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
	static const char body[] =
		"\n</tools>\n\nIf you choose to call a function ONLY reply in the following format "
		"with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n"
		"<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>\n\n"
		"<IMPORTANT>\nReminder:\n"
		"- Function calls MUST follow the specified format: an inner <function=...></function> "
		"block must be nested within <tool_call></tool_call> XML tags\n"
		"- Required parameters MUST be specified\n"
		"- You may provide optional reasoning for your function call in natural language "
		"BEFORE the function call, but NOT after\n"
		"- If there is no function call available, answer the question like normal with your "
		"current knowledge and do not tell the user about function calls";
	if (!chat_append_cstr(out, head))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	for (uint32_t i = 0; i < ctx->tools.tools_count; i++) {
		int32_t el = SparkJsonGetArrayElement(ctx->doc, ctx->tools.tools_tok, i);
		const SparkJsonToken *t = &ctx->doc->tokens[el];
		if (!chat_append_cstr(out, "\n") ||
			!chat_append_bytes(out, ctx->doc->text + t->start, (size_t)(t->end - t->start)))
			return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	}
	if (!chat_append_cstr(out, body))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	SparkChatTemplateOutcome st = chat_append_choice_rule(ctx, out);
	if (st)
		return st;
	return chat_append_cstr(out, "\n</IMPORTANT>")
		? SPARK_CHAT_TEMPLATE_RENDERED : SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
}

static SparkChatTemplateOutcome chat_push_sys_body(ChatRenderCtx *ctx, SparkChatTemplateText *out)
{
	int32_t first;
	int32_t content;
	uint32_t len = 0u;
	if (!ctx->leading_system)
		return SPARK_CHAT_TEMPLATE_RENDERED;
	first = SparkJsonGetArrayElement(ctx->doc, ctx->messages, 0u);
	content = first >= 0 ? SparkJsonFindObjectMember(ctx->doc, first, "content") : -1;
	if (content < 0 || !SparkJsonTokenIsType(ctx->doc, content, SPARK_JSON_TOKEN_STRING))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	if (ctx->doc->tokens[content].end > ctx->doc->tokens[content].start) {
		size_t base = out->length;
		if (!chat_append_cstr(out, "\n\n"))
			return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
		SparkChatTemplateOutcome st = chat_push_decoded(out, ctx->doc, content, &len);
		if (st)
			return st;
		if (!len) {
			out->length = base;
			out->bytes[base] = '\0';
		}
	}
	if (ctx->message_count == 1u)
		ctx->tail_offset = out->length;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static SparkChatTemplateOutcome chat_push_safe_val(
	const SparkModelResidentChatTemplate *tpl, SparkChatTemplateText *out,
	const SparkJsonDocument *adoc, int32_t val_tok)
{
	if (val_tok < 0 || (uint32_t)val_tok >= adoc->token_count)
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	const SparkJsonToken *vt = &adoc->tokens[val_tok];
	size_t base = out->length;
	uint32_t n = 0u;
	if (vt->type == SPARK_JSON_TOKEN_STRING) {
		SparkChatTemplateOutcome st = chat_push_decoded(out, adoc, val_tok, &n);
		if (st)
			return st;
	} else {
		n = (uint32_t)(vt->end - vt->start);
		if (!chat_append_bytes(out, adoc->text + vt->start, n))
			return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	}
	if (!chat_val_has_breakout(tpl, out->bytes + base, n))
		return SPARK_CHAT_TEMPLATE_RENDERED;
	out->length = base;
	out->bytes[base] = '\0';
	return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
}

static SparkChatTemplateOutcome chat_push_arg_obj(
	const SparkModelResidentChatTemplate *tpl, SparkChatTemplateText *out,
	const SparkJsonDocument *adoc, int32_t obj_tok)
{
	int32_t key_tok = adoc->tokens[obj_tok].child_count >= 2u ? obj_tok + 1 : -1;
	while (key_tok >= 0) {
		int32_t val_tok = key_tok + 1;
		if (val_tok >= (int32_t)adoc->token_count)
			return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
		if (!chat_append_cstr(out, "<parameter="))
			return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
		SparkChatTemplateOutcome st = chat_push_safe_ident(out, adoc, key_tok);
		if (!st)
			st = chat_append_cstr(out, ">\n")
				? chat_push_safe_val(tpl, out, adoc, val_tok) : SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
		if (st)
			return st;
		if (!chat_append_cstr(out, "\n</parameter>\n"))
			return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
		key_tok = spark_json_next_obj_key(adoc, obj_tok, val_tok);
	}
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static SparkChatTemplateOutcome chat_push_call_args(
	const SparkModelResidentChatTemplate *tpl, SparkChatTemplateText *out,
	const SparkJsonDocument *doc, int32_t args_tok)
{
	char raw[CHAT_ARGS_RAW_CAP];
	SparkJsonToken toks[CHAT_ARGS_TOK_CAP];
	SparkJsonDocument adoc;
	uint32_t raw_len = 0u;
	if (args_tok < 0 || chat_tok_is_null(doc, args_tok))
		return SPARK_CHAT_TEMPLATE_RENDERED;
	if (SparkJsonTokenIsType(doc, args_tok, SPARK_JSON_TOKEN_OBJECT))
		return chat_push_arg_obj(tpl, out, doc, args_tok);
	if (!SparkJsonTokenIsType(doc, args_tok, SPARK_JSON_TOKEN_STRING) ||
		SparkJsonDecodeToBuffer(doc, args_tok, raw, sizeof(raw), &raw_len))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	if (!raw_len)
		return SPARK_CHAT_TEMPLATE_RENDERED;
	if (SparkJsonParseInArena(raw, raw_len, toks, CHAT_ARGS_TOK_CAP, &adoc))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	int32_t aroot = SparkJsonGetRootToken(&adoc);
	if (aroot < 0 || !SparkJsonTokenIsType(&adoc, aroot, SPARK_JSON_TOKEN_OBJECT))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	return chat_push_arg_obj(tpl, out, &adoc, aroot);
}

static SparkChatTemplateOutcome chat_push_one_call(
	const ChatRenderCtx *ctx, int32_t item, const char *open_tag, SparkChatTemplateText *out)
{
	if (item < 0 || !SparkJsonTokenIsType(ctx->doc, item, SPARK_JSON_TOKEN_OBJECT))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	int32_t fn = SparkJsonFindObjectMember(ctx->doc, item, "function");
	if (fn >= 0 && !SparkJsonTokenIsType(ctx->doc, fn, SPARK_JSON_TOKEN_OBJECT))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	int32_t tgt = fn >= 0 ? fn : item;
	int32_t nm = SparkJsonFindObjectMember(ctx->doc, tgt, "name");
	int32_t args = SparkJsonFindObjectMember(ctx->doc, tgt, "arguments");
	if (!chat_append_cstr(out, open_tag))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	SparkChatTemplateOutcome st = chat_push_safe_ident(out, ctx->doc, nm);
	if (!st)
		st = chat_append_cstr(out, ">\n")
			? chat_push_call_args(ctx->tpl, out, ctx->doc, args) : SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	if (st)
		return st;
	return chat_append_cstr(out, "</function>\n</tool_call>")
		? SPARK_CHAT_TEMPLATE_RENDERED : SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
}

static SparkChatTemplateOutcome chat_push_calls(
	const ChatRenderCtx *ctx, int32_t tc_arr, uint32_t has_text, SparkChatTemplateText *out)
{
	uint32_t n = SparkJsonGetArrayElementCount(ctx->doc, tc_arr);
	for (uint32_t i = 0u; i < n; i++) {
		const char *tag = i ? "\n<tool_call>\n<function="
			: (has_text ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=");
		SparkChatTemplateOutcome st = chat_push_one_call(
			ctx, SparkJsonGetArrayElement(ctx->doc, tc_arr, i), tag, out);
		if (st)
			return st;
	}
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static uint32_t chat_msg_is_tool(const SparkJsonDocument *doc, int32_t messages, uint32_t idx, uint32_t count)
{
	if (idx >= count)
		return 0u;
	int32_t entry = SparkJsonGetArrayElement(doc, messages, idx);
	int32_t role = (entry >= 0 && SparkJsonTokenIsType(doc, entry, SPARK_JSON_TOKEN_OBJECT))
		? SparkJsonFindObjectMember(doc, entry, "role") : -1;
	return (role >= 0 && SparkJsonStringEquals(doc, role, "tool")) ? 1u : 0u;
}

static SparkChatTemplateOutcome chat_render_obs_turn(
	ChatRenderCtx *ctx, SparkChatTemplateText *out, int32_t content, uint32_t idx)
{
	const char *osfx = ctx->tpl->observation_suffix ? ctx->tpl->observation_suffix : "";
	if (!chat_append_cstr(out, ctx->tpl->observation))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	SparkChatTemplateOutcome st = chat_push_safe_val(ctx->tpl, out, ctx->doc, content);
	if (st)
		return st;
	if (idx + 1u == ctx->message_count)
		ctx->tail_offset = out->length;
	return (chat_append_cstr(out, osfx) && chat_append_cstr(out, ctx->tpl->turn_suffix))
		? SPARK_CHAT_TEMPLATE_RENDERED : SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
}

static SparkChatTemplateOutcome chat_render_user_tool_turn(
	ChatRenderCtx *ctx, SparkChatTemplateText *out, int32_t content, uint32_t idx)
{
	uint32_t prev_t = idx > 0u ? chat_msg_is_tool(ctx->doc, ctx->messages, idx - 1u, ctx->message_count) : 0u;
	uint32_t next_t = chat_msg_is_tool(ctx->doc, ctx->messages, idx + 1u, ctx->message_count);
	const char *usfx = ctx->tpl->user_suffix ? ctx->tpl->user_suffix : "";
	int32_t ok = prev_t
		? chat_append_cstr(out, "\n<tool_response>\n")
		: (chat_append_cstr(out, ctx->tpl->user) && chat_append_cstr(out, "<tool_response>\n"));
	if (!ok)
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	SparkChatTemplateOutcome st = chat_push_safe_val(ctx->tpl, out, ctx->doc, content);
	if (st)
		return st;
	if (!chat_append_cstr(out, "\n</tool_response>"))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	if (idx + 1u == ctx->message_count)
		ctx->tail_offset = out->length;
	if (!next_t && (!chat_append_cstr(out, usfx) || !chat_append_cstr(out, ctx->tpl->turn_suffix)))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static SparkChatTemplateOutcome chat_render_tool_turn(
	ChatRenderCtx *ctx, SparkChatTemplateText *out, int32_t entry, uint32_t idx)
{
	int32_t content = SparkJsonFindObjectMember(ctx->doc, entry, "content");
	if (content < 0 || !SparkJsonTokenIsType(ctx->doc, content, SPARK_JSON_TOKEN_STRING))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	if (ctx->tpl->observation)
		return chat_render_obs_turn(ctx, out, content, idx);
	if (ctx->tpl->user)
		return chat_render_user_tool_turn(ctx, out, content, idx);
	return SPARK_CHAT_TEMPLATE_ROLE_UNSUPPORTED;
}

#endif

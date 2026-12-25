#ifndef SPARKPIPE_CHAT_TEMPLATE_TOOLS_H
#define SPARKPIPE_CHAT_TEMPLATE_TOOLS_H

#include "runtime/json_obj_iter.h"
#include "sparkpipe/spark_chat_template.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CHAT_TOOL_CHOICE_AUTO 0u
#define CHAT_TOOL_CHOICE_NONE 1u
#define CHAT_TOOL_CHOICE_REQ 2u
#define CHAT_TOOL_CHOICE_FUNC 3u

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

static void chat_str_free(char *ptr)
{
	free(ptr);
}

#define chat_buf_free spark_dyn_text_free

static int32_t chat_buf_init_alloc(SparkChatTemplateText *text, size_t initial_cap)
{
	text->bytes = 0;
	text->length = 0u;
	text->capacity = 0u;
	if (!spark_dyn_text_grow_alloc(text, initial_cap))
		return 0;
	text->bytes[0] = '\0';
	return 1;
}

#define chat_append_bytes spark_dyn_text_push_bytes

#define chat_append_cstr spark_dyn_text_push_cstr

#define chat_tok_is_null spark_json_tok_is_null

static uint32_t chat_messages_have_calls(const SparkJsonDocument *doc, int32_t messages, uint32_t count)
{
	uint32_t i;
	for (i = 0u; i < count; i++) {
		int32_t entry = SparkJsonGetArrayElement(doc, messages, i);
		int32_t tc;
		if (entry < 0 || !SparkJsonTokenIsType(doc, entry, SPARK_JSON_TOKEN_OBJECT))
			continue;
		tc = SparkJsonFindObjectMember(doc, entry, "tool_calls");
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
	if (out != SPARK_CHAT_TEMPLATE_RENDERED)
		return out;
	if (tools_tok >= 0 && !chat_tok_is_null(doc, tools_tok)) {
		uint32_t n;
		uint32_t i;
		if (!SparkJsonTokenIsType(doc, tools_tok, SPARK_JSON_TOKEN_ARRAY))
			return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
		n = SparkJsonGetArrayElementCount(doc, tools_tok);
		for (i = 0u; i < n; i++) {
			int32_t el = SparkJsonGetArrayElement(doc, tools_tok, i);
			if (el < 0 || !SparkJsonTokenIsType(doc, el, SPARK_JSON_TOKEN_OBJECT))
				return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
		}
		spec->tools_tok = tools_tok;
		spec->tools_count = n;
	}
	spec->tool_mode = (spec->tools_tok >= 0 || hist != 0u) ? 1u : 0u;
	spec->inject_tools = (spec->tools_count > 0u && spec->choice_mode != CHAT_TOOL_CHOICE_NONE) ? 1u : 0u;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static int32_t chat_push_json_str_alloc(
	SparkChatTemplateText *out, const SparkJsonDocument *doc, int32_t tok)
{
	char *val = 0;
	uint32_t len = 0u;
	int32_t ok;
	if (SparkJsonCopyStringBytes(doc, tok, &val, &len) != SPARK_STATUS_OK)
		return 0;
	ok = chat_append_bytes(out, val, len);
	chat_str_free(val);
	return ok;
}

static int32_t chat_append_tools_preamble(const ChatRenderCtx *ctx, SparkChatTemplateText *out)
{
	static const char head[] =
		"# Tools\n\nYou have access to the following functions:\n\n<tools>";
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
	uint32_t i;
	if (!chat_append_cstr(out, head))
		return 0;
	for (i = 0u; i < ctx->tools.tools_count; i++) {
		int32_t el = SparkJsonGetArrayElement(ctx->doc, ctx->tools.tools_tok, i);
		const SparkJsonToken *t = &ctx->doc->tokens[el];
		if (!chat_append_cstr(out, "\n") ||
			!chat_append_bytes(out, ctx->doc->text + t->start, (size_t)(t->end - t->start)))
			return 0;
	}
	if (!chat_append_cstr(out, body))
		return 0;
	if (ctx->tools.choice_mode == CHAT_TOOL_CHOICE_REQ &&
		!chat_append_cstr(out, "\n- You MUST call at least one function using <tool_call>"))
		return 0;
	if (ctx->tools.choice_mode == CHAT_TOOL_CHOICE_FUNC) {
		if (!chat_append_cstr(out, "\n- You MUST call function ") ||
			!chat_push_json_str_alloc(out, ctx->doc, ctx->tools.forced_name_tok) ||
			!chat_append_cstr(out, " using <tool_call>"))
			return 0;
	}
	return chat_append_cstr(out, "\n</IMPORTANT>");
}

static SparkChatTemplateOutcome chat_push_sys_body_alloc(
	ChatRenderCtx *ctx, SparkChatTemplateText *out)
{
	int32_t first;
	int32_t content;
	char *piece = 0;
	uint32_t piece_bytes = 0u;
	int32_t ok = 1;
	if (ctx->leading_system == 0u)
		return SPARK_CHAT_TEMPLATE_RENDERED;
	first = SparkJsonGetArrayElement(ctx->doc, ctx->messages, 0u);
	content = first >= 0 ? SparkJsonFindObjectMember(ctx->doc, first, "content") : -1;
	if (content < 0 || !SparkJsonTokenIsType(ctx->doc, content, SPARK_JSON_TOKEN_STRING) ||
		SparkJsonCopyStringBytes(ctx->doc, content, &piece, &piece_bytes) != SPARK_STATUS_OK)
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	if (piece_bytes > 0u)
		ok = chat_append_cstr(out, "\n\n") && chat_append_bytes(out, piece, piece_bytes);
	chat_str_free(piece);
	if (!ok)
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	if (ctx->message_count == 1u)
		ctx->tail_offset = out->length;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static int32_t chat_push_arg_pair_alloc(
	SparkChatTemplateText *out, const SparkJsonDocument *adoc, int32_t key_tok, int32_t val_tok)
{
	const SparkJsonToken *vt = &adoc->tokens[val_tok];
	if (!chat_append_cstr(out, "<parameter=") ||
		!chat_push_json_str_alloc(out, adoc, key_tok) ||
		!chat_append_cstr(out, ">\n"))
		return 0;
	if (vt->type == SPARK_JSON_TOKEN_STRING) {
		if (!chat_push_json_str_alloc(out, adoc, val_tok))
			return 0;
	} else if (!chat_append_bytes(out, adoc->text + vt->start, (size_t)(vt->end - vt->start))) {
		return 0;
	}
	return chat_append_cstr(out, "\n</parameter>\n");
}

static int32_t chat_push_arg_obj_alloc(
	SparkChatTemplateText *out, const SparkJsonDocument *adoc, int32_t obj_tok)
{
	int32_t key_tok = adoc->tokens[obj_tok].child_count >= 2u ? obj_tok + 1 : -1;
	while (key_tok >= 0) {
		int32_t val_tok = key_tok + 1;
		if (val_tok >= (int32_t)adoc->token_count)
			return 0;
		if (!chat_push_arg_pair_alloc(out, adoc, key_tok, val_tok))
			return 0;
		key_tok = spark_json_next_obj_key(adoc, obj_tok, val_tok);
	}
	return 1;
}

static int32_t chat_push_call_args_alloc(
	SparkChatTemplateText *out, const SparkJsonDocument *doc, int32_t args_tok)
{
	SparkJsonDocument adoc;
	char *raw = 0;
	uint32_t raw_len = 0u;
	int32_t ok = 1;
	int32_t aroot;
	if (args_tok < 0 || chat_tok_is_null(doc, args_tok))
		return 1;
	if (SparkJsonTokenIsType(doc, args_tok, SPARK_JSON_TOKEN_OBJECT))
		return chat_push_arg_obj_alloc(out, doc, args_tok);
	if (!SparkJsonTokenIsType(doc, args_tok, SPARK_JSON_TOKEN_STRING) ||
		SparkJsonCopyStringBytes(doc, args_tok, &raw, &raw_len) != SPARK_STATUS_OK)
		return 0;
	memset(&adoc, 0, sizeof(adoc));
	if (raw_len > 0u && SparkJsonParseText(raw, raw_len, &adoc) == SPARK_STATUS_OK) {
		aroot = SparkJsonGetRootToken(&adoc);
		if (aroot >= 0 && SparkJsonTokenIsType(&adoc, aroot, SPARK_JSON_TOKEN_OBJECT))
			ok = chat_push_arg_obj_alloc(out, &adoc, aroot);
	}
	SparkJsonDocumentDestroy(&adoc);
	chat_str_free(raw);
	return ok;
}

static const char *chat_call_open_tag(uint32_t index, uint32_t has_text)
{
	if (index != 0u)
		return "\n<tool_call>\n<function=";
	return has_text != 0u ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=";
}

static SparkChatTemplateOutcome chat_push_one_call_alloc(
	const SparkJsonDocument *doc, int32_t item, const char *open_tag, SparkChatTemplateText *out)
{
	int32_t fn;
	int32_t nm;
	int32_t args;
	if (item < 0 || !SparkJsonTokenIsType(doc, item, SPARK_JSON_TOKEN_OBJECT))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	fn = SparkJsonFindObjectMember(doc, item, "function");
	if (fn >= 0 && !SparkJsonTokenIsType(doc, fn, SPARK_JSON_TOKEN_OBJECT))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	nm = SparkJsonFindObjectMember(doc, fn >= 0 ? fn : item, "name");
	args = SparkJsonFindObjectMember(doc, fn >= 0 ? fn : item, "arguments");
	if (nm < 0 || !SparkJsonTokenIsType(doc, nm, SPARK_JSON_TOKEN_STRING))
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	if (!chat_append_cstr(out, open_tag) || !chat_push_json_str_alloc(out, doc, nm))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	if (!chat_append_cstr(out, ">\n") || !chat_push_call_args_alloc(out, doc, args))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	return chat_append_cstr(out, "</function>\n</tool_call>")
		? SPARK_CHAT_TEMPLATE_RENDERED : SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
}

static SparkChatTemplateOutcome chat_push_calls_alloc(
	const SparkJsonDocument *doc, int32_t tc_arr, uint32_t has_text, SparkChatTemplateText *out)
{
	uint32_t n = SparkJsonGetArrayElementCount(doc, tc_arr);
	uint32_t i;
	for (i = 0u; i < n; i++) {
		SparkChatTemplateOutcome st = chat_push_one_call_alloc(
			doc, SparkJsonGetArrayElement(doc, tc_arr, i), chat_call_open_tag(i, has_text), out);
		if (st != SPARK_CHAT_TEMPLATE_RENDERED)
			return st;
	}
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static uint32_t chat_msg_is_tool(const SparkJsonDocument *doc, int32_t messages, uint32_t idx, uint32_t count)
{
	int32_t entry;
	int32_t role;
	if (idx >= count)
		return 0u;
	entry = SparkJsonGetArrayElement(doc, messages, idx);
	if (entry < 0 || !SparkJsonTokenIsType(doc, entry, SPARK_JSON_TOKEN_OBJECT))
		return 0u;
	role = SparkJsonFindObjectMember(doc, entry, "role");
	return (role >= 0 && SparkJsonStringEquals(doc, role, "tool")) ? 1u : 0u;
}

static SparkChatTemplateOutcome chat_emit_obs_turn(
	ChatRenderCtx *ctx, SparkChatTemplateText *out, const char *piece, uint32_t bytes, uint32_t idx)
{
	const char *osfx = ctx->tpl->observation_suffix != 0 ? ctx->tpl->observation_suffix : "";
	if (!chat_append_cstr(out, ctx->tpl->observation) || !chat_append_bytes(out, piece, bytes))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	if (idx + 1u == ctx->message_count)
		ctx->tail_offset = out->length;
	if (!chat_append_cstr(out, osfx) || !chat_append_cstr(out, ctx->tpl->turn_suffix))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static SparkChatTemplateOutcome chat_emit_user_tool_turn(
	ChatRenderCtx *ctx, SparkChatTemplateText *out, const char *piece, uint32_t bytes, uint32_t idx)
{
	uint32_t prev_t = idx > 0u ? chat_msg_is_tool(ctx->doc, ctx->messages, idx - 1u, ctx->message_count) : 0u;
	uint32_t next_t = chat_msg_is_tool(ctx->doc, ctx->messages, idx + 1u, ctx->message_count);
	const char *usfx = ctx->tpl->user_suffix != 0 ? ctx->tpl->user_suffix : "";
	int32_t ok = prev_t != 0u
		? chat_append_cstr(out, "\n<tool_response>\n")
		: (chat_append_cstr(out, ctx->tpl->user) && chat_append_cstr(out, "<tool_response>\n"));
	if (!ok || !chat_append_bytes(out, piece, bytes) || !chat_append_cstr(out, "\n</tool_response>"))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	if (idx + 1u == ctx->message_count)
		ctx->tail_offset = out->length;
	if (next_t == 0u && (!chat_append_cstr(out, usfx) || !chat_append_cstr(out, ctx->tpl->turn_suffix)))
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static SparkChatTemplateOutcome chat_render_tool_turn_alloc(
	ChatRenderCtx *ctx, SparkChatTemplateText *out, int32_t entry, uint32_t idx)
{
	int32_t content = SparkJsonFindObjectMember(ctx->doc, entry, "content");
	char *piece = 0;
	uint32_t piece_bytes = 0u;
	SparkChatTemplateOutcome res;
	if (content < 0 || !SparkJsonTokenIsType(ctx->doc, content, SPARK_JSON_TOKEN_STRING) ||
		SparkJsonCopyStringBytes(ctx->doc, content, &piece, &piece_bytes) != SPARK_STATUS_OK)
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	if (ctx->tpl->observation != 0)
		res = chat_emit_obs_turn(ctx, out, piece, piece_bytes, idx);
	else if (ctx->tpl->user != 0)
		res = chat_emit_user_tool_turn(ctx, out, piece, piece_bytes, idx);
	else
		res = SPARK_CHAT_TEMPLATE_ROLE_UNSUPPORTED;
	chat_str_free(piece);
	return res;
}

#endif

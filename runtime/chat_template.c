#include "sparkpipe/spark_chat_template.h"
#include "sparkpipe/spark_error_site.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct SparkChatTemplateText {
	char *bytes;
	size_t length;
	size_t capacity;
} SparkChatTemplateText;

typedef struct ChatRenderCtx {
	const SparkModelResidentChatTemplate *tpl;
	const SparkJsonDocument *doc;
	int32_t messages;
	uint32_t message_count;
	uint32_t leading_system;
	bool thinking;
	size_t tail_offset;
} ChatRenderCtx;

static int32_t ChatAppendBytes(SparkChatTemplateText *text, const char *piece, size_t piece_bytes)
{
	if (piece == 0) {
		return 1;
	}
	if (piece_bytes > SIZE_MAX - 1u || text->length > SIZE_MAX - 1u - piece_bytes) {
		return 0;
	}
	size_t needed = text->length + piece_bytes + 1u;
	if (needed > text->capacity) {
		size_t capacity = text->capacity != 0u ? text->capacity : 4096u;
		while (needed > capacity) {
			capacity = capacity <= SIZE_MAX / 2u ? capacity * 2u : needed;
		}
		char *grown = (char *)realloc(text->bytes, capacity);
		if (grown == 0) {
			return 0;
		}
		text->bytes = grown;
		text->capacity = capacity;
	}
	if (piece_bytes != 0u) {
		memcpy(text->bytes + text->length, piece, piece_bytes);
	}
	text->length += piece_bytes;
	text->bytes[text->length] = '\0';
	return 1;
}

static int32_t ChatAppend(SparkChatTemplateText *text, const char *piece)
{
	return piece == 0 ? 1 : ChatAppendBytes(text, piece, strlen(piece));
}

static SparkChatTemplateOutcome ChatRoleHeader(const ChatRenderCtx *ctx, int32_t role,
	uint32_t leading, const char **header)
{
	*header = 0;
	if (role < 0 || !SparkJsonTokenIsType(ctx->doc, role, SPARK_JSON_TOKEN_STRING)) {
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	}
	if (SparkJsonStringEquals(ctx->doc, role, "user")) {
		*header = ctx->tpl->user;
	} else if (SparkJsonStringEquals(ctx->doc, role, "assistant")) {
		*header = ctx->thinking ? ctx->tpl->assistant_thinking : ctx->tpl->assistant;
	} else if (SparkJsonStringEquals(ctx->doc, role, "system")) {
		*header = (ctx->thinking && leading != 0u) ? ctx->tpl->system_thinking : ctx->tpl->system;
	} else if (SparkJsonStringEquals(ctx->doc, role, "observation")) {
		*header = ctx->tpl->observation;
	}
	return *header != 0 ? SPARK_CHAT_TEMPLATE_RENDERED : SPARK_CHAT_TEMPLATE_ROLE_UNSUPPORTED;
}

static const char *ChatRoleSuffix(const SparkModelResidentChatTemplate *tpl,
	const SparkJsonDocument *doc, int32_t role)
{
	const char *suffix = 0;
	if (role < 0) {
		return "";
	}
	if (SparkJsonStringEquals(doc, role, "assistant")) {
		suffix = tpl->assistant_suffix;
	} else if (SparkJsonStringEquals(doc, role, "user")) {
		suffix = tpl->user_suffix;
	} else if (SparkJsonStringEquals(doc, role, "system")) {
		suffix = tpl->system_turn_suffix;
	} else if (SparkJsonStringEquals(doc, role, "observation")) {
		suffix = tpl->observation_suffix;
	}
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
	if (first < 0 || !SparkJsonTokenIsType(doc, first, SPARK_JSON_TOKEN_OBJECT)) {
		return 0u;
	}
	int32_t role = SparkJsonFindObjectMember(doc, first, "role");
	if (role < 0 || !SparkJsonTokenIsType(doc, role, SPARK_JSON_TOKEN_STRING)) {
		return 0u;
	}
	return SparkJsonStringEquals(doc, role, "system") ? 1u : 0u;
}

static SparkChatTemplateOutcome ChatPrepareContext(const SparkModelResidentChatTemplate *tpl,
	const SparkJsonDocument *doc, int32_t root, bool thinking, ChatRenderCtx *ctx)
{
	int32_t messages = SparkJsonFindObjectMember(doc, root, "messages");
	if (messages < 0) {
		return SPARK_CHAT_TEMPLATE_NOT_CHAT;
	}
	if (tpl == 0 || tpl->declared == 0u) {
		return SPARK_CHAT_TEMPLATE_MISSING;
	}
	if (!SparkJsonTokenIsType(doc, messages, SPARK_JSON_TOKEN_ARRAY)) {
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	}
	uint32_t count = SparkJsonGetArrayElementCount(doc, messages);
	if (count == 0u) {
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	}
	if (thinking && tpl->generation_thinking == 0) {
		return SPARK_CHAT_TEMPLATE_THINKING_UNSUPPORTED;
	}
	ctx->tpl = tpl;
	ctx->doc = doc;
	ctx->messages = messages;
	ctx->message_count = count;
	ctx->leading_system = ChatHasLeadingSystem(doc, messages);
	ctx->thinking = thinking;
	ctx->tail_offset = 0u;
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

static int32_t ChatInitRendered(const ChatRenderCtx *ctx, SparkChatTemplateText *rendered)
{
	rendered->capacity = 4096u;
	rendered->length = 0u;
	rendered->bytes = (char *)malloc(rendered->capacity);
	if (rendered->bytes == 0 || !ChatAppend(rendered, ctx->tpl->prefix)) {
		return 0;
	}
	if (ctx->leading_system != 0u) {
		return 1;
	}
	const char *extra = ctx->thinking ? ctx->tpl->thinking_prefix : ctx->tpl->plain_prefix;
	return ChatAppend(rendered, extra);
}

static SparkChatTemplateOutcome ChatRenderTurn(ChatRenderCtx *ctx, SparkChatTemplateText *rendered,
	uint32_t index)
{
	int32_t entry = SparkJsonGetArrayElement(ctx->doc, ctx->messages, index);
	if (entry < 0 || !SparkJsonTokenIsType(ctx->doc, entry, SPARK_JSON_TOKEN_OBJECT)) {
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	}
	int32_t role = SparkJsonFindObjectMember(ctx->doc, entry, "role");
	const char *header = 0;
	SparkChatTemplateOutcome out = ChatRoleHeader(ctx, role, index == 0u ? 1u : 0u, &header);
	if (out != SPARK_CHAT_TEMPLATE_RENDERED) {
		return out;
	}
	int32_t content = SparkJsonFindObjectMember(ctx->doc, entry, "content");
	char *piece = 0;
	uint32_t piece_bytes = 0u;
	if (content < 0 || !SparkJsonTokenIsType(ctx->doc, content, SPARK_JSON_TOKEN_STRING) ||
		SparkJsonCopyStringBytes(ctx->doc, content, &piece, &piece_bytes) != SPARK_STATUS_OK) {
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	}
	int32_t ok = ChatAppend(rendered, header) && ChatAppendBytes(rendered, piece, piece_bytes);
	free(piece);
	if (!ok) {
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	}
	if (index + 1u == ctx->message_count) {
		ctx->tail_offset = rendered->length;
	}
	bool lead_sys = (index == 0u && ctx->leading_system != 0u);
	if (!ChatAppend(rendered, ChatSystemSuffix(ctx->tpl, ctx->thinking, lead_sys)) ||
		!ChatAppend(rendered, ChatRoleSuffix(ctx->tpl, ctx->doc, role)) ||
		!ChatAppend(rendered, ctx->tpl->turn_suffix)) {
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	}
	return SPARK_CHAT_TEMPLATE_RENDERED;
}

SparkChatTemplateOutcome SparkChatTemplateRenderWithSuffix(
	const SparkModelResidentChatTemplate *chat_template,
	const SparkJsonDocument *document, int32_t root, bool thinking, char **text,
	uint32_t *text_bytes, uint32_t *suffix_offset)
{
	if (document == 0 || root < 0 || text == 0 || text_bytes == 0) {
		return SPARK_CHAT_TEMPLATE_INVALID_MESSAGES;
	}
	*text = 0;
	*text_bytes = 0u;
	if (suffix_offset != 0) {
		*suffix_offset = 0u;
	}
	ChatRenderCtx ctx;
	SparkChatTemplateOutcome outcome = ChatPrepareContext(chat_template, document, root, thinking, &ctx);
	if (outcome != SPARK_CHAT_TEMPLATE_RENDERED) {
		return outcome;
	}
	SparkChatTemplateText rendered;
	if (!ChatInitRendered(&ctx, &rendered)) {
		free(rendered.bytes);
		return SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	}
	for (uint32_t idx = 0u; outcome == SPARK_CHAT_TEMPLATE_RENDERED && idx < ctx.message_count; idx++) {
		outcome = ChatRenderTurn(&ctx, &rendered, idx);
	}
	const char *gen = thinking ? chat_template->generation_thinking : chat_template->generation;
	if (outcome == SPARK_CHAT_TEMPLATE_RENDERED && !ChatAppend(&rendered, gen)) {
		outcome = SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	}
	if (outcome != SPARK_CHAT_TEMPLATE_RENDERED || rendered.length > UINT32_MAX) {
		free(rendered.bytes);
		return outcome != SPARK_CHAT_TEMPLATE_RENDERED ? outcome : SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY;
	}
	*text = rendered.bytes;
	*text_bytes = (uint32_t)rendered.length;
	if (suffix_offset != 0) {
		*suffix_offset = (uint32_t)ctx.tail_offset;
	}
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
	if (limit > SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS) {
		limit = SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS;
	}
	for (uint32_t index = 0u; index < limit; index++) {
		if (tpl->control_markers[index] != 0 && strcmp(tpl->control_markers[index], marker) == 0) {
			return 1u;
		}
	}
	return 0u;
}

static int32_t ChatTokenMatches(const SparkModelResidentChatTemplate *tpl,
	const SparkTokenizerSpecialToken *tok, const char *marker, size_t marker_bytes)
{
	if (tok->text == 0 || tok->text_bytes != marker_bytes) {
		return 0;
	}
	if (tok->is_special == 0u && ChatControlMarker(tpl, marker) == 0u) {
		return 0;
	}
	return memcmp(tok->text, marker, marker_bytes) == 0 ? 1 : 0;
}

static int32_t ChatStopsValid(const SparkModelResidentChatTemplate *tpl,
	const uint32_t *stop_ids, const uint32_t *stop_count, const char **unresolved_marker)
{
	if (tpl == 0 || stop_ids == 0 || stop_count == 0 || unresolved_marker == 0) {
		return 0;
	}
	if (tpl->declared == 0u) {
		return 0;
	}
	return tpl->stop_marker_count <= SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS &&
		tpl->control_marker_count <= SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS;
}

SparkStatus SparkChatTemplateResolveStops(const SparkModelResidentChatTemplate *chat_template,
	const SparkTokenizerSpecialToken *special_tokens, uint32_t special_token_count,
	uint32_t *stop_ids, uint32_t *stop_count, const char **unresolved_marker)
{
	if (!ChatStopsValid(chat_template, stop_ids, stop_count, unresolved_marker)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*stop_count = 0u;
	*unresolved_marker = 0;
	for (uint32_t m_idx = 0u; m_idx < chat_template->stop_marker_count; m_idx++) {
		const char *marker = chat_template->stop_markers[m_idx];
		if (marker == 0) {
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
		size_t marker_bytes = strlen(marker);
		uint32_t matches = 0u;
		for (uint32_t t_idx = 0u; special_tokens != 0 && t_idx < special_token_count; t_idx++) {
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

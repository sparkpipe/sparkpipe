#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_model_resident_deployment.h"
#include "sparkpipe/spark_status.h"
#include "sparkpipe/spark_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum SparkChatTemplateOutcome {
	SPARK_CHAT_TEMPLATE_RENDERED = 0, SPARK_CHAT_TEMPLATE_NOT_CHAT = 1,
	SPARK_CHAT_TEMPLATE_MISSING = 2, SPARK_CHAT_TEMPLATE_INVALID_MESSAGES = 3,
	SPARK_CHAT_TEMPLATE_ROLE_UNSUPPORTED = 4, SPARK_CHAT_TEMPLATE_THINKING_UNSUPPORTED = 5,
	SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY = 6
} SparkChatTemplateOutcome;

typedef struct SparkChatRenderReq {
	const SparkModelResidentChatTemplate *chat_template;
	const SparkJsonDocument *document;
	int32_t root;
	bool thinking;
	char **text;
	uint32_t *text_bytes, *suffix_offset;
	char *arena_buffer;
	uint32_t arena_capacity;
} SparkChatRenderReq;

typedef struct SparkChatStopsReq {
	const SparkModelResidentChatTemplate *chat_template;
	const SparkTokenizerSpecialToken *special_tokens;
	uint32_t special_token_count, *stop_ids, *stop_count;
	const char **unresolved_marker;
} SparkChatStopsReq;

SparkChatTemplateOutcome SparkChatRenderEx(const SparkChatRenderReq *);
const char *SparkChatTemplateOutcomeCode(SparkChatTemplateOutcome);
const char *SparkChatTemplateOutcomeMessage(SparkChatTemplateOutcome);
SparkStatus SparkChatResolveStops(const SparkChatStopsReq *);

#define SparkChatTemplateRenderInArena(t, d, r, k, b, c, n, s) \
	SparkChatRenderEx(&(SparkChatRenderReq){(t), (d), (r), (k), 0, (n), (s), (b), (c)})
#define SparkChatTemplateRenderWithSuffix(t, d, r, k, x, n, s) \
	SparkChatRenderEx(&(SparkChatRenderReq){(t), (d), (r), (k), (x), (n), (s), 0, 0u})
#define SparkChatTemplateRender(t, d, r, k, x, n) \
	SparkChatRenderEx(&(SparkChatRenderReq){(t), (d), (r), (k), (x), (n), 0, 0, 0u})
#define SparkChatTemplateResolveStops(t, p, c, i, n, u) \
	SparkChatResolveStops(&(SparkChatStopsReq){(t), (p), (c), (i), (n), (u)})

#ifdef __cplusplus
}
#endif

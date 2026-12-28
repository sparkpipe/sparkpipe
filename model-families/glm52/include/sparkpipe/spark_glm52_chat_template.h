#pragma once

#include <stdint.h>

#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_GLM52_CHAT_TEMPLATE_FLAG_ADD_GENERATION_PROMPT 0x00000001u
#define SPARK_GLM52_CHAT_TEMPLATE_FLAG_ENABLE_THINKING 0x00000002u
#define SPARK_GLM52_CHAT_TEMPLATE_KNOWN_FLAGS \
	(SPARK_GLM52_CHAT_TEMPLATE_FLAG_ADD_GENERATION_PROMPT | \
	 SPARK_GLM52_CHAT_TEMPLATE_FLAG_ENABLE_THINKING)

typedef enum SparkGlm52ChatTemplateRole
{
	SPARK_GLM52_CHAT_TEMPLATE_ROLE_SYSTEM = 0,
	SPARK_GLM52_CHAT_TEMPLATE_ROLE_USER,
	SPARK_GLM52_CHAT_TEMPLATE_ROLE_ASSISTANT,
	SPARK_GLM52_CHAT_TEMPLATE_ROLE_TOOL
} SparkGlm52ChatTemplateRole;

typedef struct SparkGlm52ChatTemplateWriter
{
	char *text;
	uint32_t text_capacity;
	uint32_t text_bytes;
} SparkGlm52ChatTemplateWriter;

typedef struct SparkGlmChatSimpleReq
{
	const char *prompt;
	uint32_t prompt_bytes;
	const char *system_prompt;
	uint32_t system_prompt_bytes;
	const char *reasoning_effort;
	uint32_t flags;
} SparkGlmChatSimpleReq;

SparkStatus SparkGlmChatInitWriter(
	SparkGlm52ChatTemplateWriter *writer,
	char *text,
	uint32_t text_capacity,
	uint32_t text_bytes);

SparkStatus SparkGlmChatAppend(
	SparkGlm52ChatTemplateWriter *writer,
	const char *text,
	uint32_t text_bytes);

SparkStatus SparkGlmChatBegin(
	SparkGlm52ChatTemplateWriter *writer,
	const char *reasoning_effort,
	uint32_t flags);

SparkStatus SparkGlmChatBeginMsg(
	SparkGlm52ChatTemplateWriter *writer,
	SparkGlm52ChatTemplateRole role);

SparkStatus SparkGlmChatEndMsg(
	SparkGlm52ChatTemplateWriter *writer,
	SparkGlm52ChatTemplateRole role);

SparkStatus SparkGlmChatFinish(
	SparkGlm52ChatTemplateWriter *writer,
	uint32_t flags);

SparkStatus SparkGlmChatRenderSimple(
	SparkGlm52ChatTemplateWriter *writer,
	SparkGlmChatSimpleReq req);

#define SparkGlm52ChatTemplateInitializeWriter SparkGlmChatInitWriter
#define SparkGlm52ChatTemplateAppend SparkGlmChatAppend
#define SparkGlm52ChatTemplateBegin SparkGlmChatBegin
#define SparkGlm52ChatTemplateBeginMessage SparkGlmChatBeginMsg
#define SparkGlm52ChatTemplateEndMessage SparkGlmChatEndMsg
#define SparkGlm52ChatTemplateFinish SparkGlmChatFinish
#ifdef __cplusplus
#define SparkGlm52ChatTemplateRenderSimple(wr, pr, pb, sp, sb, re, fl) \
	SparkGlmChatRenderSimple((wr), SparkGlmChatSimpleReq{(pr), (pb), (sp), (sb), (re), (fl)})
#else
#define SparkGlm52ChatTemplateRenderSimple(wr, pr, pb, sp, sb, re, fl) \
	SparkGlmChatRenderSimple((wr), (SparkGlmChatSimpleReq){(pr), (pb), (sp), (sb), (re), (fl)})
#endif

#ifdef __cplusplus
}
#endif

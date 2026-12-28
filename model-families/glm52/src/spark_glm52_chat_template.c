#include "sparkpipe/spark_glm52_chat_template.h"
#include "sparkpipe/spark_error_site.h"

#include <string.h>

static const char kGlmChatPrefix[] = "[gMASK]<sop>";
static const char kGlmChatReasoning[] = "<|system|>Reasoning Effort: ";
static const char kGlmChatSystem[] = "<|system|>";
static const char kGlmChatUser[] = "<|user|>";
static const char kGlmChatAssistant[] = "<|assistant|>";
static const char kGlmChatObservation[] = "<|observation|>";
static const char kGlmChatThink[] = "<think>";
static const char kGlmChatEmptyThink[] = "<think></think>";
static const char kGlmChatToolResp[] = "<tool_response>";
static const char kGlmChatToolEnd[] = "</tool_response>";
static const char kGlmChatEffortHigh[] = "High";
static const char kGlmChatEffortMax[] = "Max";

static SparkStatus SparkGlmChatLiteral(SparkGlm52ChatTemplateWriter *writer, const char *text)
{
	return SparkGlmChatAppend(writer, text, (uint32_t)strlen(text));
}

SparkStatus SparkGlmChatInitWriter(SparkGlm52ChatTemplateWriter *writer, char *text,
	uint32_t text_capacity, uint32_t text_bytes)
{
	if ( writer == 0 || text_bytes > text_capacity )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( text != 0 && text_bytes >= text_capacity )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( text == 0 && text_bytes != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	writer->text = text;
	writer->text_capacity = text_capacity;
	writer->text_bytes = text_bytes;
	if ( text != 0 )
		text[text_bytes] = '\0';
	return SPARK_STATUS_OK;
}

SparkStatus SparkGlmChatAppend(SparkGlm52ChatTemplateWriter *writer, const char *text, uint32_t text_bytes)
{
	uint32_t next_bytes;
	if ( writer == 0 || (text == 0 && text_bytes != 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( text_bytes > (UINT32_MAX - writer->text_bytes) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	next_bytes = writer->text_bytes + text_bytes;
	if ( next_bytes > writer->text_capacity || (writer->text != 0 && next_bytes >= writer->text_capacity) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( writer->text != 0 && text_bytes != 0u )
		memcpy(writer->text + writer->text_bytes, text, text_bytes);
	writer->text_bytes = next_bytes;
	if ( writer->text != 0 )
		writer->text[next_bytes] = '\0';
	return SPARK_STATUS_OK;
}

SparkStatus SparkGlmChatBegin(SparkGlm52ChatTemplateWriter *writer, const char *reasoning_effort,
	uint32_t flags)
{
	SparkStatus status;
	if ( writer == 0 || (flags & ~SPARK_GLM52_CHAT_TEMPLATE_KNOWN_FLAGS) != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( reasoning_effort != 0 &&
		(strcmp(reasoning_effort, "high") == 0 || strcmp(reasoning_effort, "High") == 0) )
		reasoning_effort = kGlmChatEffortHigh;
	else
		reasoning_effort = kGlmChatEffortMax;
	status = SparkGlmChatLiteral(writer, kGlmChatPrefix);
	if ( status != SPARK_STATUS_OK || (flags & SPARK_GLM52_CHAT_TEMPLATE_FLAG_ENABLE_THINKING) == 0u )
		return status;
	status = SparkGlmChatLiteral(writer, kGlmChatReasoning);
	if ( status != SPARK_STATUS_OK )
		return status;
	return SparkGlmChatLiteral(writer, reasoning_effort);
}

SparkStatus SparkGlmChatBeginMsg(SparkGlm52ChatTemplateWriter *writer, SparkGlm52ChatTemplateRole role)
{
	SparkStatus status;
	if ( role == SPARK_GLM52_CHAT_TEMPLATE_ROLE_SYSTEM )
		return SparkGlmChatLiteral(writer, kGlmChatSystem);
	if ( role == SPARK_GLM52_CHAT_TEMPLATE_ROLE_USER )
		return SparkGlmChatLiteral(writer, kGlmChatUser);
	if ( role == SPARK_GLM52_CHAT_TEMPLATE_ROLE_ASSISTANT )
	{
		status = SparkGlmChatLiteral(writer, kGlmChatAssistant);
		if ( status != SPARK_STATUS_OK )
			return status;
		return SparkGlmChatLiteral(writer, kGlmChatEmptyThink);
	}
	if ( role != SPARK_GLM52_CHAT_TEMPLATE_ROLE_TOOL )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkGlmChatLiteral(writer, kGlmChatObservation);
	if ( status != SPARK_STATUS_OK )
		return status;
	return SparkGlmChatLiteral(writer, kGlmChatToolResp);
}

SparkStatus SparkGlmChatEndMsg(SparkGlm52ChatTemplateWriter *writer, SparkGlm52ChatTemplateRole role)
{
	if ( writer == 0 || role < SPARK_GLM52_CHAT_TEMPLATE_ROLE_SYSTEM || role > SPARK_GLM52_CHAT_TEMPLATE_ROLE_TOOL )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( role != SPARK_GLM52_CHAT_TEMPLATE_ROLE_TOOL )
		return SPARK_STATUS_OK;
	return SparkGlmChatLiteral(writer, kGlmChatToolEnd);
}

SparkStatus SparkGlmChatFinish(SparkGlm52ChatTemplateWriter *writer, uint32_t flags)
{
	SparkStatus status;
	if ( writer == 0 || (flags & ~SPARK_GLM52_CHAT_TEMPLATE_KNOWN_FLAGS) != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (flags & SPARK_GLM52_CHAT_TEMPLATE_FLAG_ADD_GENERATION_PROMPT) == 0u )
		return SPARK_STATUS_OK;
	status = SparkGlmChatLiteral(writer, kGlmChatAssistant);
	if ( status != SPARK_STATUS_OK )
		return status;
	return SparkGlmChatLiteral(writer,
		(flags & SPARK_GLM52_CHAT_TEMPLATE_FLAG_ENABLE_THINKING) != 0u ? kGlmChatThink : kGlmChatEmptyThink);
}

SparkStatus SparkGlmChatRenderSimple(SparkGlm52ChatTemplateWriter *writer, SparkGlmChatSimpleReq req)
{
	SparkStatus status;
	if ( writer == 0 || req.prompt == 0 || (req.system_prompt == 0 && req.system_prompt_bytes != 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = SparkGlmChatBegin(writer, req.reasoning_effort, req.flags);
	if ( status == SPARK_STATUS_OK && req.system_prompt_bytes != 0u )
	{
		status = SparkGlmChatBeginMsg(writer, SPARK_GLM52_CHAT_TEMPLATE_ROLE_SYSTEM);
		if ( status == SPARK_STATUS_OK )
			status = SparkGlmChatAppend(writer, req.system_prompt, req.system_prompt_bytes);
	}
	if ( status == SPARK_STATUS_OK )
		status = SparkGlmChatBeginMsg(writer, SPARK_GLM52_CHAT_TEMPLATE_ROLE_USER);
	if ( status == SPARK_STATUS_OK )
		status = SparkGlmChatAppend(writer, req.prompt, req.prompt_bytes);
	return status == SPARK_STATUS_OK ? SparkGlmChatFinish(writer, req.flags) : status;
}

#include "sparkpipe/spark_chat_template.h"
#include "sparkpipe/spark_json.h"

#include <assert.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../node/model_api_types.h"
static int32_t send_all(int32_t fd, const char *data, size_t len)
{
	(void)fd;
	(void)data;
	(void)len;
	return 1;
}
static void send_response(int32_t fd, int32_t code, const char *body)
{
	(void)fd;
	(void)code;
	(void)body;
}
static void api_await(int32_t fd, ApiRequest *req, uint32_t sent, uint32_t mode)
{
	(void)fd;
	(void)req;
	(void)sent;
	(void)mode;
}
static void api_abandon(ApiRequest *req, uint32_t status, uint32_t deadline_expired)
{
	(void)req;
	(void)status;
	(void)deadline_expired;
}
static int32_t api_failure(const ApiRequest *req, char *body, size_t capacity)
{
	(void)req;
	(void)snprintf(body, capacity, "{\"error\":\"stub\"}");
	return 500;
}
static const char *api_finish_reason(const ApiRequest *req)
{
	return req->tool_called != 0u ? "tool_calls" : "stop";
}
static uint32_t api_utf8_complete(const char *text, uint32_t length)
{
	(void)text;
	return length;
}
typedef struct ApiStream {
	char *pending;
	char *piece;
	char *escaped;
	char *event;
	uint32_t piece_capacity;
	uint32_t sent_tokens;
	uint32_t cached_tokens;
	uint32_t matched_tokens;
	uint64_t restore_wait_ns;
	uint64_t background_wait_ns;
} ApiStream;
typedef struct ApiUsageCounts {
	uint32_t prompt;
	uint32_t output;
	uint32_t cached;
	uint32_t matched;
	uint64_t restore_wait_ns;
	uint64_t background_wait_ns;
} ApiUsageCounts;
static void api_usage_counts_json(char *buf, size_t cap, const ApiUsageCounts *u)
{
	(void)snprintf(buf, cap, ",\"usage\":{\"prompt_tokens\":%u}", u->prompt);
}
static void api_usage_json(char *buf, size_t cap, const ApiRequest *req)
{
	(void)snprintf(buf, cap, ",\"usage\":{\"prompt_tokens\":%u}", req->prompt_count);
}
static int32_t api_stream_open(int32_t fd, ApiStream *stream, const ApiRequest *req)
{
	(void)fd;
	(void)req;
	memset(stream, 0, sizeof(*stream));
	return 1;
}
static uint32_t api_stream_take(ApiRequest *req, ApiStream *stream, uint32_t *tokens)
{
	(void)req;
	(void)stream;
	(void)tokens;
	return 0u;
}
#define MODEL_API_TOK_CACHE_H
#include "../node/model_api_tools.h"

static SparkModelResidentChatTemplate make_dsv41_tpl(void)
{
	SparkModelResidentChatTemplate t;
	memset(&t, 0, sizeof(t));
	t.declared = 1u;
	t.prefix = "<\xef\xbd\x9c" "begin\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>";
	t.thinking_prefix = "<\xef\xbd\x9c" "begin\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>";
	t.system = "<\xef\xbd\x9c" "System\xef\xbd\x9c>";
	t.system_thinking = "<\xef\xbd\x9c" "System\xef\xbd\x9c>Reasoning Effort: 75\n\n";
	t.user = "<\xef\xbd\x9c" "User\xef\xbd\x9c>";
	t.observation = 0;
	t.assistant = "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c></think>";
	t.assistant_thinking = "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c></think>";
	t.assistant_suffix = "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>";
	t.turn_suffix = "";
	t.generation = "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c></think>";
	t.generation_thinking = "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c><think>";
	return t;
}

static void test_template_tools_and_orphan_role(void)
{
	SparkModelResidentChatTemplate tpl = make_dsv41_tpl();
	SparkJsonDocument doc;
	char *rendered = 0;
	uint32_t bytes = 0u;
	static const char orphan_tool[] =
		"{\"messages\":[{\"role\":\"tool\",\"content\":\"42\"}],\"max_tokens\":2}";
	static const char req_with_tools[] =
		"{\"messages\":[{\"role\":\"user\",\"content\":\"What is the temp in pod_1_2?\"}],"
		"\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_pod_temp\","
		"\"description\":\"Read pod temp\",\"parameters\":{\"type\":\"object\","
		"\"properties\":{\"pod\":{\"type\":\"string\"},\"unit\":{\"type\":\"string\"}},"
		"\"required\":[\"pod\"]}}}],\"tool_choice\":\"auto\"}";
	static const char req_multi_turn[] =
		"{\"messages\":["
		"{\"role\":\"system\",\"content\":\"Be concise.\"},"
		"{\"role\":\"user\",\"content\":\"Check pod_1_2\"},"
		"{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_1\","
		"\"type\":\"function\",\"function\":{\"name\":\"get_pod_temp\","
		"\"arguments\":\"{\\\"pod\\\":\\\"pod_1_2\\\",\\\"count\\\":3}\"}}]},"
		"{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"{\\\"temp_c\\\":24.5}\"}"
		"],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_pod_temp\","
		"\"parameters\":{\"type\":\"object\",\"properties\":{\"pod\":{\"type\":\"string\"},"
		"\"count\":{\"type\":\"integer\"}}}}}]}";

	memset(&doc, 0, sizeof(doc));
	assert(SparkJsonParseText(orphan_tool, strlen(orphan_tool), &doc) == SPARK_STATUS_OK);
	assert(SparkChatTemplateRender(&tpl, &doc, SparkJsonGetRootToken(&doc), false,
		&rendered, &bytes) == SPARK_CHAT_TEMPLATE_ROLE_UNSUPPORTED);
	SparkJsonDocumentDestroy(&doc);

	assert(SparkJsonParseText(req_with_tools, strlen(req_with_tools), &doc) == SPARK_STATUS_OK);
	assert(SparkChatTemplateRender(&tpl, &doc, SparkJsonGetRootToken(&doc), false,
		&rendered, &bytes) == SPARK_CHAT_TEMPLATE_RENDERED);
	assert(rendered != 0 && bytes == strlen(rendered));
	assert(strstr(rendered, "<\xef\xbd\x9c" "System\xef\xbd\x9c># Tools\n") != 0);
	assert(strstr(rendered, "<tools>\n{\"type\":\"function\"") != 0);
	assert(strstr(rendered, "\"required\":[\"pod\"]") != 0);
	assert(strstr(rendered, "<\xef\xbd\x9c" "User\xef\xbd\x9c>What is the temp in pod_1_2?") != 0);
	free(rendered);
	SparkJsonDocumentDestroy(&doc);

	rendered = 0;
	assert(SparkJsonParseText(req_multi_turn, strlen(req_multi_turn), &doc) == SPARK_STATUS_OK);
	assert(SparkChatTemplateRender(&tpl, &doc, SparkJsonGetRootToken(&doc), false,
		&rendered, &bytes) == SPARK_CHAT_TEMPLATE_RENDERED);
	assert(strstr(rendered, "</IMPORTANT>\n\nBe concise.<\xef\xbd\x9c" "User\xef\xbd\x9c>") != 0);
	assert(strstr(rendered, "<tool_call>\n<function=get_pod_temp>\n"
		"<parameter=pod>\npod_1_2\n</parameter>\n"
		"<parameter=count>\n3\n</parameter>\n</function>\n</tool_call>") != 0);
	assert(strstr(rendered, "<\xef\xbd\x9c" "User\xef\xbd\x9c><tool_response>\n"
		"{\"temp_c\":24.5}\n</tool_response><\xef\xbd\x9c" "Assistant\xef\xbd\x9c></think>") != 0);
	free(rendered);
	SparkJsonDocumentDestroy(&doc);
}

static void test_parser_all_formats_and_coercion(void)
{
	static const char schema_json[] =
		"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
		"\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_pod_temp\","
		"\"parameters\":{\"type\":\"object\",\"properties\":{"
		"\"pod\":{\"type\":\"string\"},\"unit\":{\"type\":\"string\"},"
		"\"retries\":{\"type\":\"integer\"},\"ratio\":{\"type\":\"number\"},"
		"\"verbose\":{\"type\":\"boolean\"},\"tags\":{\"type\":\"array\"}}}}}]}";
	SparkJsonDocument doc;
	ApiToolSchema *schema;
	ApiParsedTools pt;
	char *msg = 0;

	memset(&doc, 0, sizeof(doc));
	assert(SparkJsonParseText(schema_json, strlen(schema_json), &doc) == SPARK_STATUS_OK);
	schema = api_tool_schema_parse_alloc(&doc, SparkJsonGetRootToken(&doc));
	assert(schema != 0 && schema->parse_enabled == 1u && schema->func_count == 1u);
	SparkJsonDocumentDestroy(&doc);

	{
		static const char xml_out[] =
			"\n\n<tool_call>\n<function=get_pod_temp>\n"
			"<parameter=pod>\npod_1_2\n</parameter>\n"
			"<parameter=retries>\n3\n</parameter>\n"
			"<parameter=ratio>\n0.75\n</parameter>\n"
			"<parameter=verbose>\ntrue\n</parameter>\n"
			"<parameter=tags>\n[\"hot\",\"gpu3\"]\n</parameter>\n"
			"</function>\n</tool_call>";
		assert(api_tool_parse_alloc(schema, xml_out, (uint32_t)strlen(xml_out), &pt) == 1);
		assert(pt.call_count == 1u && pt.prefix_bytes == 0u);
		assert(strcmp(pt.calls[0].name, "get_pod_temp") == 0);
		assert(strcmp(pt.calls[0].args_json,
			"{\"pod\":\"pod_1_2\",\"retries\":3,\"ratio\":0.75,"
			"\"verbose\":true,\"tags\":[\"hot\",\"gpu3\"]}") == 0);
		assert(api_build_tool_msg_alloc(100001u, xml_out, &pt, &msg) == 1);
		assert(strstr(msg, "\"content\":null,\"tool_calls\":[{\"id\":\"call_100001_0\"") != 0);
		free(msg);
		api_parsed_tools_free(&pt);
	}

	{
		static const char bare_out[] =
			"Checking sensor now.\n<function=call get_pod_temp>\n"
			"<parameter=pod>pod_1_2</parameter>\n<parameter=unit>celsius</parameter>\n</function>";
		assert(api_tool_parse_alloc(schema, bare_out, (uint32_t)strlen(bare_out), &pt) == 1);
		assert(pt.call_count == 1u && pt.prefix_bytes == strlen("Checking sensor now."));
		assert(strcmp(pt.calls[0].name, "get_pod_temp") == 0);
		assert(strcmp(pt.calls[0].args_json, "{\"pod\":\"pod_1_2\",\"unit\":\"celsius\"}") == 0);
		api_parsed_tools_free(&pt);
	}

	{
		static const char json_out[] =
			"<tool_call>\n{\"name\":\"get_pod_temp\",\"arguments\":{\"pod\":\"pod_9\"}}\n</tool_call>";
		assert(api_tool_parse_alloc(schema, json_out, (uint32_t)strlen(json_out), &pt) == 1);
		assert(pt.call_count == 1u && strcmp(pt.calls[0].name, "get_pod_temp") == 0);
		assert(strcmp(pt.calls[0].args_json, "{\"pod\":\"pod_9\"}") == 0);
		api_parsed_tools_free(&pt);
	}

	{
		static const char dsml_out[] =
			"<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "function_calls>\n"
			"<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "invoke name=\"get_pod_temp\">\n"
			"<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "parameter name=\"pod\" string=\"true\">pod_1_2"
			"</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "parameter>\n"
			"<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "parameter name=\"retries\" string=\"false\">2"
			"</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "parameter>\n"
			"</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "invoke>\n"
			"</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "function_calls>";
		assert(api_tool_parse_alloc(schema, dsml_out, (uint32_t)strlen(dsml_out), &pt) == 1);
		assert(pt.call_count == 1u && pt.prefix_bytes == 0u);
		assert(strcmp(pt.calls[0].name, "get_pod_temp") == 0);
		assert(strcmp(pt.calls[0].args_json, "{\"pod\":\"pod_1_2\",\"retries\":2}") == 0);
		api_parsed_tools_free(&pt);
	}

	{
		static const char dsml_spaced_out[] =
			"Checking pods.\n\n"
			"<\xef\xbd\x9c" "DSML\xef\xbd\x9c" " calls>\n"
			"<\xef\xbd\x9c" "DSML\xef\xbd\x9c" " invoke name=\"get_pod_temp\">\n"
			"<\xef\xbd\x9c" "DSML\xef\xbd\x9c" " parameter name=\"pod\" string=\"true\">pod_1_2"
			"</\xef\xbd\x9c" "DSML\xef\xbd\x9c" " parameter>\n"
			"</\xef\xbd\x9c" "DSML\xef\xbd\x9c" " invoke>\n"
			"<\xef\xbd\x9c" "DSML\xef\xbd\x9c" " invoke name=\"get_pod_temp\">\n"
			"<\xef\xbd\x9c" "DSML\xef\xbd\x9c" " parameter name=\"pod\">\npod_1_3\n</parameter>\n"
			"</invoke>\n"
			"</\xef\xbd\x9c" "DSML\xef\xbd\x9c" " calls>";
		ApiDynBuf sse_chunk = {0, 0u, 0u};
		assert(api_tool_parse_alloc(schema, dsml_spaced_out, (uint32_t)strlen(dsml_spaced_out), &pt) == 1);
		assert(pt.call_count == 2u && pt.prefix_bytes == strlen("Checking pods."));
		assert(strcmp(pt.calls[0].args_json, "{\"pod\":\"pod_1_2\"}") == 0);
		assert(strcmp(pt.calls[1].args_json, "{\"pod\":\"pod_1_3\"}") == 0);
		assert(api_append_one_tool_call(&sse_chunk, 77u, 1u, &pt.calls[1], 1) == 1);
		assert(sse_chunk.bytes != 0 && sse_chunk.bytes[0] == '{');
		api_dyn_buf_free(&sse_chunk);
		api_parsed_tools_free(&pt);
	}

	free(schema);
}

static void touch_types_globals(void)
{
	(void)S;
	(void)Sidecar;
	(void)HaveSidecar;
	(void)HaveQuantArm;
	(void)ApiOutputVocabulary;
	(void)TextPromptPrefixCount;
	(void)ChatStopTokenCount;
	(void)QuantArm;
	(void)ChatTemplate;
	(void)TextPromptPrefix;
	(void)ChatStopTokens;
	(void)ApiBootTag;
	(void)ApiBootId;
	(void)ApiBinarySha256;
	(void)Probe;
	(void)ApiSessionsAccepted;
	(void)ApiActiveConnections;
	(void)api_stop_requested;
	(void)api_worker_started;
	(void)api_stream_with_tools_alloc;
}

static void test_sd15_long_param_no_truncation_collision(void)
{
	static const char schema_json[] =
		"{\"messages\":[{\"role\":\"user\",\"content\":\"run\"}],"
		"\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"audit_long_ident_tool_operation_handler_v1\","
		"\"parameters\":{\"type\":\"object\",\"properties\":{"
		"\"enterprise_customer_account_billing_reconciliation_override_threshold_alpha\":{\"type\":\"integer\"},"
		"\"enterprise_customer_account_billing_reconciliation_override_threshold_bravo\":{\"type\":\"boolean\"},"
		"\""
		"pppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppp"
		"pppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppp"
		"pppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppp"
		"ppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppp"
		"\":{\"type\":\"integer\"},"
		"\""
		"pppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppp"
		"pppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppp"
		"pppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppp"
		"ppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppp_overflow"
		"\":{\"type\":\"boolean\"}"
		"}}}}]}";
	static const char call_out[] =
		"<tool_call>\n<function=audit_long_ident_tool_operation_handler_v1>\n"
		"<parameter=enterprise_customer_account_billing_reconciliation_override_threshold_alpha>42</parameter>\n"
		"<parameter=enterprise_customer_account_billing_reconciliation_override_threshold_bravo>true</parameter>\n"
		"</function>\n</tool_call>";
	SparkJsonDocument doc;
	ApiToolSchema *schema;
	ApiParsedTools pt;
	memset(&doc, 0, sizeof(doc));
	assert(SparkJsonParseText(schema_json, strlen(schema_json), &doc) == SPARK_STATUS_OK);
	schema = api_tool_schema_parse_alloc(&doc, SparkJsonGetRootToken(&doc));
	assert(schema != 0 && schema->func_count == 1u && schema->funcs[0].param_count == 3u);
	SparkJsonDocumentDestroy(&doc);
	assert(api_tool_parse_alloc(schema, call_out, (uint32_t)strlen(call_out), &pt) == 1);
	assert(strcmp(pt.calls[0].args_json,
		"{\"enterprise_customer_account_billing_reconciliation_override_threshold_alpha\":42,"
		"\"enterprise_customer_account_billing_reconciliation_override_threshold_bravo\":true}") == 0);
	api_parsed_tools_free(&pt);
	free(schema);
}

int main(void)
{
	touch_types_globals();
	test_template_tools_and_orphan_role();
	test_parser_all_formats_and_coercion();
	test_sd15_long_param_no_truncation_collision();
	printf("test_model_api_tools: PASS\n");
	return 0;
}

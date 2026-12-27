#ifndef SPARKPIPE_JSON_PARSE_H
#define SPARKPIPE_JSON_PARSE_H

#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_error_site.h"
#include "spark_filesystem.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define SPARK_JSON_MAX_NESTING_DEPTH 256u
#define SPARK_JSON_SEEN_WORDS 32u
#define SPARK_JSON_SEEN_BITS (SPARK_JSON_SEEN_WORDS * 64u)

static const char SparkJsonTrue[] = "true";
static const char SparkJsonFalse[] = "false";
static const char SparkJsonNull[] = "null";

typedef struct SparkJsonParser {
	const char *text;
	size_t text_bytes;
	size_t position;
	SparkJsonToken *tokens;
	uint32_t token_count;
	uint32_t token_capacity;
} SparkJsonParser;

static void *json_alloc_bytes(size_t bytes)
{
	return malloc(bytes);
}

static void json_free_bytes(void *ptr)
{
	free(ptr);
}

static uint32_t JsonIsSpace(char ch)
{
	if ( ch == ' ' || ch == '\t' )
		return 1u;
	return ch == '\r' || ch == '\n' ? 1u : 0u;
}

static void JsonSkipSpace(SparkJsonParser *parser)
{
	while ( parser->position < parser->text_bytes &&
		JsonIsSpace(parser->text[parser->position]) != 0u )
		parser->position += 1u;
}

static SparkStatus JsonPushToken(SparkJsonParser *p, SparkJsonTokenType type,
	int32_t start, int32_t parent, int32_t *token_index)
{
	if ( p->tokens != 0 && p->token_count >= p->token_capacity )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( p->token_count == UINT32_MAX )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	const uint32_t idx = p->token_count++;
	*token_index = (int32_t)idx;
	if ( p->tokens != 0 ) {
		p->tokens[idx] = (SparkJsonToken){ type, start, -1, parent, 0u };
		if ( parent >= 0 )
			p->tokens[parent].child_count += 1u;
	}
	return SPARK_STATUS_OK;
}

static void JsonFinishToken(SparkJsonParser *p, int32_t token_index, int32_t end_pos)
{
	if ( p->tokens != 0 && token_index >= 0 )
		p->tokens[token_index].end = end_pos;
}

static uint32_t JsonIsHex(char ch)
{
	if ( ch >= '0' && ch <= '9' )
		return 1u;
	if ( ch >= 'a' && ch <= 'f' )
		return 1u;
	return ch >= 'A' && ch <= 'F' ? 1u : 0u;
}

static SparkStatus JsonScanEscape(SparkJsonParser *p)
{
	p->position += 1u;
	if ( p->position >= p->text_bytes )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	const char ch = p->text[p->position];
	if ( ch == 'u' ) {
		if ( p->position + 4u >= p->text_bytes )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		for ( uint32_t i = 1u; i <= 4u; ++i ) {
			if ( JsonIsHex(p->text[p->position + i]) == 0u )
				SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		p->position += 4u;
		return SPARK_STATUS_OK;
	}
	if ( strchr("\"\\/bfnrt", ch) == 0 )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus JsonParseString(SparkJsonParser *p, int32_t parent, int32_t *token_index)
{
	if ( p->position >= p->text_bytes || p->text[p->position] != '"' )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	p->position += 1u;
	const size_t start = p->position;
	while ( p->position < p->text_bytes ) {
		const char ch = p->text[p->position];
		if ( ch == '"' ) {
			const SparkStatus st = JsonPushToken(p, SPARK_JSON_TOKEN_STRING,
				(int32_t)start, parent, token_index);
			if ( st != SPARK_STATUS_OK )
				return st;
			JsonFinishToken(p, *token_index, (int32_t)p->position);
			p->position += 1u;
			return SPARK_STATUS_OK;
		}
		if ( (uint8_t)ch < 0x20u )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( ch == '\\' ) {
			const SparkStatus esc = JsonScanEscape(p);
			if ( esc != SPARK_STATUS_OK )
				return esc;
		}
		p->position += 1u;
	}
	SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
}

static uint32_t JsonIsDelim(char ch)
{
	if ( JsonIsSpace(ch) != 0u )
		return 1u;
	return ch == ',' || ch == ']' || ch == '}' ? 1u : 0u;
}

static size_t JsonConsumeDigits(const char *text, size_t len, size_t pos)
{
	while ( pos < len && text[pos] >= '0' && text[pos] <= '9' )
		pos += 1u;
	return pos;
}

static uint32_t JsonValidNumberTail(const char *text, size_t len, size_t pos)
{
	if ( pos < len && text[pos] == '.' ) {
		pos += 1u;
		const size_t next = JsonConsumeDigits(text, len, pos);
		if ( next == pos )
			return 0u;
		pos = next;
	}
	if ( pos < len && (text[pos] == 'e' || text[pos] == 'E') ) {
		pos += 1u;
		if ( pos < len && (text[pos] == '+' || text[pos] == '-') )
			pos += 1u;
		const size_t next = JsonConsumeDigits(text, len, pos);
		if ( next == pos )
			return 0u;
		pos = next;
	}
	return pos == len ? 1u : 0u;
}

static uint32_t JsonValidNumber(const char *text, size_t len)
{
	if ( text == 0 || len == 0u )
		return 0u;
	size_t pos = text[0] == '-' ? 1u : 0u;
	if ( pos == len )
		return 0u;
	if ( text[pos] == '0' ) {
		pos += 1u;
	} else if ( text[pos] >= '1' && text[pos] <= '9' ) {
		pos = JsonConsumeDigits(text, len, pos);
	} else {
		return 0u;
	}
	return JsonValidNumberTail(text, len, pos);
}

static uint32_t JsonMatchesKeyword(const char *s, size_t len)
{
	if ( len == 4u && memcmp(s, SparkJsonTrue, len) == 0 )
		return 1u;
	if ( len == 5u && memcmp(s, SparkJsonFalse, len) == 0 )
		return 1u;
	return len == 4u && memcmp(s, SparkJsonNull, len) == 0 ? 1u : 0u;
}

static SparkStatus JsonParsePrimitive(SparkJsonParser *p, int32_t parent, int32_t *token_index)
{
	const size_t start = p->position;
	while ( p->position < p->text_bytes && JsonIsDelim(p->text[p->position]) == 0u )
		p->position += 1u;
	const size_t len = p->position - start;
	if ( len == 0u )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( JsonMatchesKeyword(p->text + start, len) == 0u &&
		JsonValidNumber(p->text + start, len) == 0u )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	const SparkStatus st = JsonPushToken(p, SPARK_JSON_TOKEN_PRIMITIVE,
		(int32_t)start, parent, token_index);
	if ( st == SPARK_STATUS_OK )
		JsonFinishToken(p, *token_index, (int32_t)p->position);
	return st;
}

static SparkStatus JsonParseValue(SparkJsonParser *p, int32_t parent,
	uint32_t depth, int32_t *token_index);

static SparkStatus JsonParseObjectPair(SparkJsonParser *p, int32_t obj_idx, uint32_t depth)
{
	int32_t key_idx = -1;
	int32_t val_idx = -1;
	if ( p->text[p->position] != '"' )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	SparkStatus st = JsonParseString(p, obj_idx, &key_idx);
	if ( st != SPARK_STATUS_OK )
		return st;
	JsonSkipSpace(p);
	if ( p->position >= p->text_bytes || p->text[p->position] != ':' )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	p->position += 1u;
	JsonSkipSpace(p);
	st = JsonParseValue(p, obj_idx, depth + 1u, &val_idx);
	if ( st == SPARK_STATUS_OK )
		JsonSkipSpace(p);
	return st;
}

static SparkStatus JsonParseObject(SparkJsonParser *p, int32_t parent,
	uint32_t depth, int32_t *token_index)
{
	if ( depth > SPARK_JSON_MAX_NESTING_DEPTH )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	int32_t obj_idx = -1;
	SparkStatus st = JsonPushToken(p, SPARK_JSON_TOKEN_OBJECT,
		(int32_t)p->position, parent, &obj_idx);
	if ( st != SPARK_STATUS_OK )
		return st;
	p->position += 1u;
	JsonSkipSpace(p);
	if ( p->position < p->text_bytes && p->text[p->position] == '}' ) {
		p->position += 1u;
		JsonFinishToken(p, obj_idx, (int32_t)p->position);
		*token_index = obj_idx;
		return SPARK_STATUS_OK;
	}
	while ( p->position < p->text_bytes ) {
		st = JsonParseObjectPair(p, obj_idx, depth);
		if ( st != SPARK_STATUS_OK )
			return st;
		if ( p->position >= p->text_bytes )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( p->text[p->position] == '}' ) {
			p->position += 1u;
			JsonFinishToken(p, obj_idx, (int32_t)p->position);
			*token_index = obj_idx;
			return SPARK_STATUS_OK;
		}
		if ( p->text[p->position] != ',' )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		p->position += 1u;
		JsonSkipSpace(p);
	}
	SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
}

static SparkStatus JsonParseArray(SparkJsonParser *p, int32_t parent,
	uint32_t depth, int32_t *token_index)
{
	if ( depth > SPARK_JSON_MAX_NESTING_DEPTH )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	int32_t arr_idx = -1;
	SparkStatus st = JsonPushToken(p, SPARK_JSON_TOKEN_ARRAY,
		(int32_t)p->position, parent, &arr_idx);
	if ( st != SPARK_STATUS_OK )
		return st;
	p->position += 1u;
	JsonSkipSpace(p);
	if ( p->position < p->text_bytes && p->text[p->position] == ']' ) {
		p->position += 1u;
		JsonFinishToken(p, arr_idx, (int32_t)p->position);
		*token_index = arr_idx;
		return SPARK_STATUS_OK;
	}
	while ( p->position < p->text_bytes ) {
		int32_t val_idx = -1;
		st = JsonParseValue(p, arr_idx, depth + 1u, &val_idx);
		if ( st != SPARK_STATUS_OK )
			return st;
		JsonSkipSpace(p);
		if ( p->position >= p->text_bytes )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		if ( p->text[p->position] == ']' ) {
			p->position += 1u;
			JsonFinishToken(p, arr_idx, (int32_t)p->position);
			*token_index = arr_idx;
			return SPARK_STATUS_OK;
		}
		if ( p->text[p->position] != ',' )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		p->position += 1u;
		JsonSkipSpace(p);
	}
	SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
}

static SparkStatus JsonParseValue(SparkJsonParser *p, int32_t parent,
	uint32_t depth, int32_t *token_index)
{
	if ( p->position >= p->text_bytes )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	const char ch = p->text[p->position];
	if ( ch == '{' )
		return JsonParseObject(p, parent, depth, token_index);
	if ( ch == '[' )
		return JsonParseArray(p, parent, depth, token_index);
	if ( ch == '"' )
		return JsonParseString(p, parent, token_index);
	return JsonParsePrimitive(p, parent, token_index);
}

static SparkStatus JsonRunParser(const char *text, size_t text_bytes,
	SparkJsonToken *arena, uint32_t capacity, uint32_t *count_out)
{
	SparkJsonParser parser = { text, text_bytes, 0u, arena, 0u, capacity };
	int32_t root = -1;
	JsonSkipSpace(&parser);
	SparkStatus st = JsonParseValue(&parser, -1, 0u, &root);
	if ( st == SPARK_STATUS_OK ) {
		JsonSkipSpace(&parser);
		if ( parser.position != parser.text_bytes || root != 0 )
			st = SPARK_STATUS_PARSE_ERROR;
	}
	if ( st != SPARK_STATUS_OK )
		return st;
	*count_out = parser.token_count;
	return SPARK_STATUS_OK;
}

#endif

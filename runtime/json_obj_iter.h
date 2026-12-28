#ifndef SPARKPIPE_JSON_OBJ_ITER_H
#define SPARKPIPE_JSON_OBJ_ITER_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_json.h"

#define SPARK_DYN_TEXT_FIXED_BIT (SIZE_MAX ^ (SIZE_MAX >> 1))

typedef struct SparkDynText {
	char *bytes;
	size_t length, capacity;
} SparkDynText;

static inline void spark_dyn_text_free(SparkDynText *t)
{
	if ((t->capacity & SPARK_DYN_TEXT_FIXED_BIT) == 0u)
		free(t->bytes);
	t->bytes = 0;
	t->length = 0u;
	t->capacity = 0u;
}

static inline int32_t spark_dyn_text_grow_alloc(SparkDynText *t, size_t needed)
{
	const size_t cur = t->capacity & ~SPARK_DYN_TEXT_FIXED_BIT;
	size_t cap = cur != 0u ? cur : 256u;
	char *grown;
	if (needed <= cur)
		return 1;
	if ((t->capacity & SPARK_DYN_TEXT_FIXED_BIT) != 0u)
		return 0;
	while (needed > cap)
		cap = cap <= (SIZE_MAX >> 2) ? cap * 2u : needed;
	grown = (char *)realloc(t->bytes, cap);
	if (!grown)
		return 0;
	t->bytes = grown;
	t->capacity = cap;
	return 1;
}

static inline int32_t spark_dyn_text_push_bytes(SparkDynText *t, const char *s, size_t n)
{
	if (!s)
		return 1;
	if (n > SIZE_MAX - 1u || t->length > SIZE_MAX - 1u - n)
		return 0;
	if (!spark_dyn_text_grow_alloc(t, t->length + n + 1u))
		return 0;
	if (n)
		memcpy(t->bytes + t->length, s, n);
	t->length += n;
	t->bytes[t->length] = '\0';
	return 1;
}

static inline int32_t spark_dyn_text_push_cstr(SparkDynText *t, const char *s)
{
	return !s ? 1 : spark_dyn_text_push_bytes(t, s, strlen(s));
}

static inline int32_t spark_json_next_obj_key(
	const SparkJsonDocument *doc, int32_t obj_tok, int32_t after_val)
{
	uint32_t limit, idx;
	if (!doc || obj_tok < 0 || after_val < obj_tok)
		return -1;
	if ((uint32_t)obj_tok >= doc->token_count || (uint32_t)after_val >= doc->token_count)
		return -1;
	limit = doc->tokens[obj_tok].next_sibling;
	if (limit > doc->token_count)
		limit = doc->token_count;
	idx = after_val == obj_tok ? (uint32_t)obj_tok + 1u : doc->tokens[after_val].next_sibling;
	return (idx < limit && doc->tokens[idx].parent == obj_tok) ? (int32_t)idx : -1;
}

static inline int32_t spark_json_tok_is_null(const SparkJsonDocument *doc, int32_t tok)
{
	size_t n = sizeof("null") - 1u;
	if (tok < 0 || !SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_PRIMITIVE))
		return 0;
	return ((size_t)(doc->tokens[tok].end - doc->tokens[tok].start) == n &&
		strncmp(doc->text + doc->tokens[tok].start, "null", n) == 0) ? 1 : 0;
}

#endif

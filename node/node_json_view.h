#ifndef SPARKPIPE_NODE_JSON_VIEW_H
#define SPARKPIPE_NODE_JSON_VIEW_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_json.h"

static inline int32_t node_json_hex_val(char ch)
{
	if (ch >= '0' && ch <= '9')
		return (int32_t)(ch - '0');
	if (ch >= 'a' && ch <= 'f')
		return (int32_t)(ch - 'a') + 10;
	if (ch >= 'A' && ch <= 'F')
		return (int32_t)(ch - 'A') + 10;
	return -1;
}

static inline int32_t node_json_read_u16(const char *src, size_t avail, uint32_t *out)
{
	uint32_t acc = 0u;
	uint32_t idx;
	if (avail < 4u)
		return 0;
	for (idx = 0u; idx < 4u; idx++) {
		int32_t digit = node_json_hex_val(src[idx]);
		if (digit < 0)
			return 0;
		acc = (acc << 4u) | (uint32_t)digit;
	}
	*out = acc;
	return 1;
}

static inline size_t node_json_encode_utf8(uint32_t cp, char *dst, size_t rem)
{
	if (cp <= 0x7fu && rem >= 1u) {
		dst[0] = (char)cp;
		return 1u;
	}
	if (cp <= 0x7ffu && rem >= 2u) {
		dst[0] = (char)(0xc0u | (cp >> 6u));
		dst[1] = (char)(0x80u | (cp & 0x3fu));
		return 2u;
	}
	if (cp <= 0xffffu && rem >= 3u) {
		dst[0] = (char)(0xe0u | (cp >> 12u));
		dst[1] = (char)(0x80u | ((cp >> 6u) & 0x3fu));
		dst[2] = (char)(0x80u | (cp & 0x3fu));
		return 3u;
	}
	if (cp <= 0x10ffffu && rem >= 4u) {
		dst[0] = (char)(0xf0u | (cp >> 18u));
		dst[1] = (char)(0x80u | ((cp >> 12u) & 0x3fu));
		dst[2] = (char)(0x80u | ((cp >> 6u) & 0x3fu));
		dst[3] = (char)(0x80u | (cp & 0x3fu));
		return 4u;
	}
	return 0u;
}

static inline int32_t node_json_unescape_u(
	const char *src, size_t len, size_t *pos, char *dst, size_t rem_cap)
{
	uint32_t hi = 0u;
	uint32_t lo = 0u;
	uint32_t cp;
	size_t w;
	if (!node_json_read_u16(src + *pos, len - *pos, &hi))
		return -1;
	*pos += 4u;
	cp = hi;
	if (hi >= 0xd800u && hi <= 0xdbffu) {
		if (len - *pos < 6u || src[*pos] != '\\' || src[*pos + 1u] != 'u')
			return -1;
		if (!node_json_read_u16(src + *pos + 2u, len - *pos - 2u, &lo))
			return -1;
		if (lo < 0xdc00u || lo > 0xdfffu)
			return -1;
		*pos += 6u;
		cp = 0x10000u + (((hi - 0xd800u) << 10u) | (lo - 0xdc00u));
	} else if (hi >= 0xdc00u && hi <= 0xdfffu) {
		return -1;
	}
	w = node_json_encode_utf8(cp, dst, rem_cap);
	return w != 0u ? (int32_t)w : -1;
}

static inline int32_t node_json_simple_esc(char esc)
{
	switch (esc) {
	case '"':
	case '\\':
	case '/':
		return (int32_t)(uint8_t)esc;
	case 'b':
		return '\b';
	case 'f':
		return '\f';
	case 'n':
		return '\n';
	case 'r':
		return '\r';
	case 't':
		return '\t';
	default:
		return -1;
	}
}

static inline int32_t node_json_step_char(
	const char *src, size_t raw_len, size_t *pos, char *dst, size_t rem)
{
	char ch = src[(*pos)++];
	int32_t mapped;
	if (ch != '\\') {
		if (rem < 1u)
			return -1;
		dst[0] = ch;
		return 1;
	}
	if (*pos >= raw_len)
		return -1;
	ch = src[(*pos)++];
	if (ch == 'u')
		return node_json_unescape_u(src, raw_len, pos, dst, rem);
	mapped = node_json_simple_esc(ch);
	if (mapped < 0 || rem < 1u)
		return -1;
	dst[0] = (char)mapped;
	return 1;
}

static inline SparkStatus node_json_decode_bytes(
	const SparkJsonDocument *doc, int32_t tok, char *dst, size_t cap, uint32_t *out_len)
{
	const char *src;
	size_t raw_len;
	size_t pos = 0u;
	size_t out = 0u;
	if (!SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_STRING) || dst == 0 || cap == 0u)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	src = doc->text + doc->tokens[tok].start;
	raw_len = (size_t)(doc->tokens[tok].end - doc->tokens[tok].start);
	while (pos < raw_len) {
		int32_t step = node_json_step_char(src, raw_len, &pos, dst + out, cap - 1u - out);
		if (step < 0)
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		out += (size_t)step;
	}
	dst[out] = '\0';
	if (out_len != 0)
		*out_len = (uint32_t)out;
	return SPARK_STATUS_OK;
}

static inline SparkStatus node_json_decode_cstr(
	const SparkJsonDocument *doc, int32_t tok, char *dst, size_t cap)
{
	uint32_t out_len = 0u;
	SparkStatus st = node_json_decode_bytes(doc, tok, dst, cap, &out_len);
	if (st != SPARK_STATUS_OK)
		return st;
	if (strlen(dst) != (size_t)out_len)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

typedef struct NodeJsonViewParser {
	const char *text;
	size_t text_bytes;
	size_t pos;
	SparkJsonToken *tokens;
	uint32_t count;
	uint32_t cap;
} NodeJsonViewParser;

static inline void node_json_skip_ws(NodeJsonViewParser *p)
{
	while (p->pos < p->text_bytes) {
		char c = p->text[p->pos];
		if (c != ' ' && c != '\t' && c != '\r' && c != '\n')
			break;
		p->pos++;
	}
}

static inline SparkStatus node_json_push_tok(
	NodeJsonViewParser *p, SparkJsonTokenType kind, int32_t start, int32_t parent, int32_t *idx)
{
	SparkJsonToken *tok;
	if (p->count >= p->cap)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	*idx = (int32_t)p->count;
	tok = &p->tokens[p->count++];
	tok->type = kind;
	tok->start = start;
	tok->end = -1;
	tok->parent = parent;
	tok->child_count = 0u;
	if (parent >= 0)
		p->tokens[parent].child_count += 1u;
	return SPARK_STATUS_OK;
}

static inline int32_t node_json_check_str_esc(const char *s, size_t n, size_t *pos)
{
	char esc;
	uint32_t k;
	if (*pos >= n)
		return 0;
	esc = s[(*pos)++];
	if (esc == 'u') {
		if (*pos + 4u > n)
			return 0;
		for (k = 0u; k < 4u; k++) {
			if (node_json_hex_val(s[*pos + k]) < 0)
				return 0;
		}
		*pos += 4u;
		return 1;
	}
	return strchr("\"\\/bfnrt", esc) != 0 ? 1 : 0;
}

static inline SparkStatus node_json_parse_str(
	NodeJsonViewParser *p, int32_t parent, int32_t *idx)
{
	size_t start;
	if (p->pos >= p->text_bytes || p->text[p->pos] != '"')
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	p->pos++;
	start = p->pos;
	while (p->pos < p->text_bytes) {
		char c = p->text[p->pos];
		if (c == '"') {
			SparkStatus st = node_json_push_tok(
				p, SPARK_JSON_TOKEN_STRING, (int32_t)start, parent, idx);
			if (st == SPARK_STATUS_OK)
				p->tokens[*idx].end = (int32_t)p->pos++;
			return st;
		}
		if ((uint8_t)c < 0x20u)
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		p->pos++;
		if (c == '\\' && !node_json_check_str_esc(p->text, p->text_bytes, &p->pos))
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
}

static inline int32_t node_json_is_delim(char c)
{
	if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
		return 1;
	return (c == ',' || c == ']' || c == '}') ? 1 : 0;
}

static inline size_t node_json_digits(const char *s, size_t pos, size_t n)
{
	while (pos < n && s[pos] >= '0' && s[pos] <= '9')
		pos++;
	return pos;
}

static inline int32_t node_json_valid_num_tail(const char *s, size_t pos, size_t n)
{
	size_t next;
	if (pos < n && s[pos] == '.') {
		next = node_json_digits(s, pos + 1u, n);
		if (next == pos + 1u)
			return 0;
		pos = next;
	}
	if (pos < n && (s[pos] == 'e' || s[pos] == 'E')) {
		pos++;
		if (pos < n && (s[pos] == '+' || s[pos] == '-'))
			pos++;
		next = node_json_digits(s, pos, n);
		if (next == pos)
			return 0;
		pos = next;
	}
	return pos == n ? 1 : 0;
}

static inline int32_t node_json_valid_num(const char *s, size_t n)
{
	size_t pos = 0u;
	if (n == 0u)
		return 0;
	if (s[pos] == '-') {
		pos++;
		if (pos == n)
			return 0;
	}
	if (s[pos] == '0') {
		pos++;
	} else if (s[pos] >= '1' && s[pos] <= '9') {
		pos = node_json_digits(s, pos + 1u, n);
	} else {
		return 0;
	}
	return node_json_valid_num_tail(s, pos, n);
}

static inline int32_t node_json_valid_prim(const char *s, size_t n)
{
	if (n == 4u && (memcmp(s, "true", 4u) == 0 || memcmp(s, "null", 4u) == 0))
		return 1;
	if (n == 5u && memcmp(s, "false", 5u) == 0)
		return 1;
	return node_json_valid_num(s, n);
}

static inline SparkStatus node_json_parse_prim(
	NodeJsonViewParser *p, int32_t parent, int32_t *idx)
{
	size_t start = p->pos;
	size_t n;
	SparkStatus st;
	while (p->pos < p->text_bytes && !node_json_is_delim(p->text[p->pos]))
		p->pos++;
	n = p->pos - start;
	if (!node_json_valid_prim(p->text + start, n))
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	st = node_json_push_tok(p, SPARK_JSON_TOKEN_PRIMITIVE, (int32_t)start, parent, idx);
	if (st == SPARK_STATUS_OK)
		p->tokens[*idx].end = (int32_t)p->pos;
	return st;
}

static SparkStatus node_json_parse_val(
	NodeJsonViewParser *p, int32_t parent, uint32_t depth, int32_t *idx);

static inline SparkStatus node_json_parse_obj_pair(
	NodeJsonViewParser *p, int32_t obj_idx, uint32_t depth)
{
	int32_t k_idx = -1;
	int32_t v_idx = -1;
	SparkStatus st = node_json_parse_str(p, obj_idx, &k_idx);
	if (st != SPARK_STATUS_OK)
		return st;
	node_json_skip_ws(p);
	if (p->pos >= p->text_bytes || p->text[p->pos] != ':')
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	p->pos++;
	node_json_skip_ws(p);
	return node_json_parse_val(p, obj_idx, depth + 1u, &v_idx);
}

static inline SparkStatus node_json_parse_obj(
	NodeJsonViewParser *p, int32_t parent, uint32_t depth, int32_t *idx)
{
	int32_t obj_idx = -1;
	SparkStatus st;
	if (depth > 256u)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st = node_json_push_tok(p, SPARK_JSON_TOKEN_OBJECT, (int32_t)p->pos++, parent, &obj_idx);
	if (st != SPARK_STATUS_OK)
		return st;
	node_json_skip_ws(p);
	if (p->pos < p->text_bytes && p->text[p->pos] == '}') {
		p->tokens[obj_idx].end = (int32_t)(++p->pos);
		*idx = obj_idx;
		return SPARK_STATUS_OK;
	}
	while (p->pos < p->text_bytes) {
		st = node_json_parse_obj_pair(p, obj_idx, depth);
		if (st != SPARK_STATUS_OK)
			return st;
		node_json_skip_ws(p);
		if (p->pos < p->text_bytes && p->text[p->pos] == '}') {
			p->tokens[obj_idx].end = (int32_t)(++p->pos);
			*idx = obj_idx;
			return SPARK_STATUS_OK;
		}
		if (p->pos >= p->text_bytes || p->text[p->pos] != ',')
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		p->pos++;
		node_json_skip_ws(p);
	}
	SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
}

static inline SparkStatus node_json_parse_arr(
	NodeJsonViewParser *p, int32_t parent, uint32_t depth, int32_t *idx)
{
	int32_t arr_idx = -1;
	SparkStatus st;
	if (depth > 256u)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	st = node_json_push_tok(p, SPARK_JSON_TOKEN_ARRAY, (int32_t)p->pos++, parent, &arr_idx);
	if (st != SPARK_STATUS_OK)
		return st;
	node_json_skip_ws(p);
	if (p->pos < p->text_bytes && p->text[p->pos] == ']') {
		p->tokens[arr_idx].end = (int32_t)(++p->pos);
		*idx = arr_idx;
		return SPARK_STATUS_OK;
	}
	while (p->pos < p->text_bytes) {
		int32_t v_idx = -1;
		st = node_json_parse_val(p, arr_idx, depth + 1u, &v_idx);
		if (st != SPARK_STATUS_OK)
			return st;
		node_json_skip_ws(p);
		if (p->pos < p->text_bytes && p->text[p->pos] == ']') {
			p->tokens[arr_idx].end = (int32_t)(++p->pos);
			*idx = arr_idx;
			return SPARK_STATUS_OK;
		}
		if (p->pos >= p->text_bytes || p->text[p->pos] != ',')
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		p->pos++;
		node_json_skip_ws(p);
	}
	SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
}

static SparkStatus node_json_parse_val(
	NodeJsonViewParser *p, int32_t parent, uint32_t depth, int32_t *idx)
{
	if (p->pos >= p->text_bytes)
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if (p->text[p->pos] == '{')
		return node_json_parse_obj(p, parent, depth, idx);
	if (p->text[p->pos] == '[')
		return node_json_parse_arr(p, parent, depth, idx);
	if (p->text[p->pos] == '"')
		return node_json_parse_str(p, parent, idx);
	return node_json_parse_prim(p, parent, idx);
}

static inline SparkStatus node_json_parse_inplace(
	char *text, size_t bytes, SparkJsonToken *toks, uint32_t cap, SparkJsonDocument *doc)
{
	NodeJsonViewParser p;
	int32_t root = -1;
	SparkStatus st;
	if (text == 0 || toks == 0 || doc == 0 || cap == 0u)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (bytes > (size_t)INT32_MAX)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(&p, 0, sizeof(p));
	p.text = text;
	p.text_bytes = bytes;
	p.tokens = toks;
	p.cap = cap;
	node_json_skip_ws(&p);
	st = node_json_parse_val(&p, -1, 0u, &root);
	if (st != SPARK_STATUS_OK)
		return st;
	node_json_skip_ws(&p);
	if (p.pos != p.text_bytes || root != 0)
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	doc->text = text;
	doc->text_bytes = bytes;
	doc->tokens = toks;
	doc->token_count = p.count;
	return SPARK_STATUS_OK;
}

#endif

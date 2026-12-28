#include "json_parse.h"

void SparkJsonDocumentReset(SparkJsonDocument *document)
{
	if ( document == 0 )
		return;
	memset(document, 0, sizeof(*document));
}

void SparkJsonDocumentDestroy(SparkJsonDocument *document)
{
	if ( document == 0 )
		return;
	if ( document->borrowed_buffers == 0u ) {
		free(document->text);
		free(document->tokens);
	}
	SparkJsonDocumentReset(document);
}

SparkStatus SparkJsonParseInArena(const char *text, size_t text_bytes,
	SparkJsonToken *token_arena, uint32_t token_capacity, SparkJsonDocument *document)
{
	if ( text == 0 || token_arena == 0 || token_capacity == 0u || document == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( text_bytes > (size_t)INT32_MAX )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SparkJsonDocumentReset(document);
	document->borrowed_buffers = 1u;
	uint32_t count = 0u;
	const SparkStatus st = JsonRunParser(text, text_bytes, token_arena, token_capacity, &count);
	if ( st != SPARK_STATUS_OK )
		return st;
	document->text = (char *)(uintptr_t)text;
	document->text_bytes = text_bytes;
	document->tokens = token_arena;
	document->token_count = count;
	return SPARK_STATUS_OK;
}

static SparkStatus json_alloc_doc_buffers(const char *text, size_t text_bytes,
	uint32_t token_count, char **owned_out, SparkJsonToken **tokens_out)
{
	char *owned = (char *)malloc(text_bytes + 1u);
	SparkJsonToken *toks = (SparkJsonToken *)malloc((size_t)token_count * sizeof(*toks));
	if ( owned == 0 || toks == 0 ) {
		free(owned);
		free(toks);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	memcpy(owned, text, text_bytes);
	owned[text_bytes] = '\0';
	*owned_out = owned;
	*tokens_out = toks;
	return SPARK_STATUS_OK;
}

SparkStatus SparkJsonParseText(const char *text, size_t text_bytes, SparkJsonDocument *document)
{
	if ( text == 0 || document == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( text_bytes > (size_t)INT32_MAX )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	SparkJsonDocumentDestroy(document);
	uint32_t needed = 0u;
	SparkStatus st = JsonRunParser(text, text_bytes, 0, 0u, &needed);
	if ( st != SPARK_STATUS_OK )
		return st;
	char *owned = 0;
	SparkJsonToken *toks = 0;
	st = json_alloc_doc_buffers(text, text_bytes, needed, &owned, &toks);
	if ( st != SPARK_STATUS_OK )
		return st;
	uint32_t built = 0u;
	st = JsonRunParser(owned, text_bytes, toks, needed, &built);
	if ( st != SPARK_STATUS_OK ) {
		free(owned);
		free(toks);
		return st;
	}
	document->text = owned;
	document->text_bytes = text_bytes;
	document->tokens = toks;
	document->token_count = built;
	document->borrowed_buffers = 0u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkJsonLoadFile(const char *path, SparkJsonDocument *document)
{
	char *file_text = 0;
	size_t file_bytes = 0u;
	if ( path == 0 || document == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = SparkReadEntireFile(path, &file_text, &file_bytes);
	if ( st != SPARK_STATUS_OK )
		return st;
	st = SparkJsonParseText(file_text, file_bytes, document);
	free(file_text);
	return st;
}

int32_t SparkJsonGetRootToken(const SparkJsonDocument *document)
{
	return document == 0 || document->token_count == 0u ? -1 : 0;
}

bool SparkJsonTokenIsType(const SparkJsonDocument *document, int32_t token_index,
	SparkJsonTokenType expected_type)
{
	if ( document == 0 || token_index < 0 || (uint32_t)token_index >= document->token_count )
		return false;
	return document->tokens[token_index].type == expected_type;
}

static int32_t JsonNextDirectChild(const SparkJsonDocument *doc, int32_t parent_idx, int32_t after_idx)
{
	if ( doc == 0 || parent_idx < 0 || (uint32_t)parent_idx >= doc->token_count )
		return -1;
	uint32_t limit = doc->tokens[parent_idx].next_sibling;
	if ( limit > doc->token_count )
		limit = doc->token_count;
	uint32_t idx = limit;
	if ( after_idx <= parent_idx )
		idx = (uint32_t)parent_idx + 1u;
	else if ( (uint32_t)after_idx < limit )
		idx = doc->tokens[after_idx].next_sibling;
	while ( idx < limit ) {
		if ( doc->tokens[idx].parent == parent_idx )
			return (int32_t)idx;
		const uint32_t step = doc->tokens[idx].next_sibling;
		idx = step > idx ? step : idx + 1u;
	}
	return -1;
}

static uint32_t JsonHexVal(char ch)
{
	if ( ch >= '0' && ch <= '9' )
		return (uint32_t)(ch - '0');
	if ( ch >= 'a' && ch <= 'f' )
		return 10u + (uint32_t)(ch - 'a');
	return 10u + (uint32_t)(ch - 'A');
}

static uint32_t JsonReadHex4(const char *s)
{
	return (JsonHexVal(s[0]) << 12u) | (JsonHexVal(s[1]) << 8u) |
		(JsonHexVal(s[2]) << 4u) | JsonHexVal(s[3]);
}

static uint32_t JsonEncodeUtf8(uint32_t cp, char out[4])
{
	if ( cp <= 0x7fu ) {
		out[0] = (char)cp;
		return 1u;
	}
	if ( cp <= 0x7ffu ) {
		out[0] = (char)(0xc0u | (cp >> 6u));
		out[1] = (char)(0x80u | (cp & 0x3fu));
		return 2u;
	}
	if ( cp <= 0xffffu ) {
		out[0] = (char)(0xe0u | (cp >> 12u));
		out[1] = (char)(0x80u | ((cp >> 6u) & 0x3fu));
		out[2] = (char)(0x80u | (cp & 0x3fu));
		return 3u;
	}
	out[0] = (char)(0xf0u | (cp >> 18u));
	out[1] = (char)(0x80u | ((cp >> 12u) & 0x3fu));
	out[2] = (char)(0x80u | ((cp >> 6u) & 0x3fu));
	out[3] = (char)(0x80u | (cp & 0x3fu));
	return 4u;
}

static SparkStatus JsonStepUnicode(const char *src, uint32_t len, uint32_t *off,
	char out[4], uint32_t *out_len)
{
	if ( *off + 4u > len )
		return SPARK_STATUS_PARSE_ERROR;
	uint32_t cp = JsonReadHex4(src + *off);
	*off += 4u;
	if ( cp >= 0xd800u && cp <= 0xdbffu ) {
		if ( *off + 6u > len || src[*off] != '\\' || src[*off + 1u] != 'u' )
			return SPARK_STATUS_PARSE_ERROR;
		const uint32_t low = JsonReadHex4(src + *off + 2u);
		if ( low < 0xdc00u || low > 0xdfffu )
			return SPARK_STATUS_PARSE_ERROR;
		*off += 6u;
		cp = 0x10000u + (((cp - 0xd800u) << 10u) | (low - 0xdc00u));
	} else if ( cp >= 0xdc00u && cp <= 0xdfffu ) {
		return SPARK_STATUS_PARSE_ERROR;
	}
	*out_len = JsonEncodeUtf8(cp, out);
	return SPARK_STATUS_OK;
}

static SparkStatus JsonStepChar(const char *src, uint32_t len, uint32_t *off,
	char out[4], uint32_t *out_len)
{
	const char ch = src[(*off)++];
	if ( ch != '\\' ) {
		out[0] = ch;
		*out_len = 1u;
		return SPARK_STATUS_OK;
	}
	if ( *off >= len )
		return SPARK_STATUS_PARSE_ERROR;
	const char esc = src[(*off)++];
	if ( esc == 'u' )
		return JsonStepUnicode(src, len, off, out, out_len);
	static const char from[] = "\"\\/bfnrt";
	static const char to[] = "\"\\/\b\f\n\r\t";
	const char *hit = strchr(from, esc);
	if ( hit == 0 )
		return SPARK_STATUS_PARSE_ERROR;
	out[0] = to[hit - from];
	*out_len = 1u;
	return SPARK_STATUS_OK;
}

bool SparkJsonStringEquals(const SparkJsonDocument *document, int32_t token_index,
	const char *expected_text)
{
	if ( expected_text == 0 || !SparkJsonTokenIsType(document, token_index, SPARK_JSON_TOKEN_STRING) )
		return false;
	const SparkJsonToken *tok = &document->tokens[token_index];
	const char *src = document->text + tok->start;
	const uint32_t src_len = (uint32_t)(tok->end - tok->start);
	const size_t exp_len = strlen(expected_text);
	if ( memchr(src, '\\', src_len) == 0 )
		return memchr(src, '\0', src_len) == 0 && src_len == exp_len && memcmp(src, expected_text, exp_len) == 0;
	uint32_t s_off = 0u;
	size_t e_off = 0u;
	while ( s_off < src_len ) {
		char utf8[4];
		uint32_t u_len = 0u;
		if ( JsonStepChar(src, src_len, &s_off, utf8, &u_len) != SPARK_STATUS_OK )
			return false;
		if ( u_len == 1u && utf8[0] == '\0' )
			return false;
		if ( e_off + u_len > exp_len || memcmp(expected_text + e_off, utf8, u_len) != 0 )
			return false;
		e_off += u_len;
	}
	return e_off == exp_len;
}

int32_t SparkJsonFindObjectMember(const SparkJsonDocument *document, int32_t object_token_index,
	const char *member_name)
{
	if ( !SparkJsonTokenIsType(document, object_token_index, SPARK_JSON_TOKEN_OBJECT) || member_name == 0 )
		return -1;
	int32_t key_idx = JsonNextDirectChild(document, object_token_index, object_token_index);
	while ( key_idx >= 0 ) {
		if ( !SparkJsonTokenIsType(document, key_idx, SPARK_JSON_TOKEN_STRING) )
			return -1;
		const int32_t val_idx = JsonNextDirectChild(document, object_token_index, key_idx);
		if ( val_idx < 0 )
			return -1;
		if ( SparkJsonStringEquals(document, key_idx, member_name) )
			return val_idx;
		key_idx = JsonNextDirectChild(document, object_token_index, val_idx);
	}
	return -1;
}

typedef struct JsonKeyCheckSpec {
	const char *const *names;
	uint32_t count;
	uint32_t matched;
	int32_t bad_key;
} JsonKeyCheckSpec;

static uint32_t JsonMarkBitSeen(uint32_t member_idx, uint64_t seen[SPARK_JSON_SEEN_WORDS])
{
	const uint64_t bit = UINT64_C(1) << (member_idx & 63u);
	if ( (seen[member_idx >> 6u] & bit) != 0u )
		return 0u;
	seen[member_idx >> 6u] |= bit;
	return 1u;
}

static uint32_t JsonMatchKeyName(const SparkJsonDocument *doc, int32_t key_idx,
	const char *const *names, uint32_t count)
{
	for ( uint32_t m = 0u; m < count; ++m ) {
		if ( names[m] != 0 && SparkJsonStringEquals(doc, key_idx, names[m]) )
			return m;
	}
	return count;
}

static SparkStatus JsonCheckObjectKeys(const SparkJsonDocument *doc, int32_t obj_idx,
	JsonKeyCheckSpec *spec)
{
	uint64_t seen[SPARK_JSON_SEEN_WORDS];
	memset(seen, 0, sizeof(seen));
	spec->matched = 0u;
	spec->bad_key = -1;
	int32_t key_idx = JsonNextDirectChild(doc, obj_idx, obj_idx);
	while ( key_idx >= 0 ) {
		const int32_t val_idx = JsonNextDirectChild(doc, obj_idx, key_idx);
		if ( !SparkJsonTokenIsType(doc, key_idx, SPARK_JSON_TOKEN_STRING) || val_idx < 0 )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		const uint32_t m = JsonMatchKeyName(doc, key_idx, spec->names, spec->count);
		uint32_t fresh = 0u;
		if ( m < spec->count && m < SPARK_JSON_SEEN_BITS )
			fresh = JsonMarkBitSeen(m, seen);
		else if ( m < spec->count && SparkJsonFindObjectMember(doc, obj_idx, spec->names[m]) == val_idx )
			fresh = 1u;
		if ( fresh == 0u ) {
			spec->bad_key = key_idx;
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
		spec->matched += 1u;
		key_idx = JsonNextDirectChild(doc, obj_idx, val_idx);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkJsonCheckMembersExact(const SparkJsonDocument *doc, int32_t obj_idx,
	const char *const *names, uint32_t count)
{
	if ( !SparkJsonTokenIsType(doc, obj_idx, SPARK_JSON_TOKEN_OBJECT) || names == 0 || count == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( count > UINT32_MAX / 2u || doc->tokens[obj_idx].child_count != count * 2u )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	JsonKeyCheckSpec spec = { names, count, 0u, -1 };
	const SparkStatus st = JsonCheckObjectKeys(doc, obj_idx, &spec);
	if ( st != SPARK_STATUS_OK )
		return st;
	return spec.matched == count ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
}

SparkStatus SparkJsonCheckMembersKnown(const SparkJsonDocument *doc, int32_t obj_idx,
	const char *const *names, uint32_t count, int32_t *unknown_out)
{
	if ( unknown_out != 0 )
		*unknown_out = -1;
	if ( !SparkJsonTokenIsType(doc, obj_idx, SPARK_JSON_TOKEN_OBJECT) || names == 0 || count == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	JsonKeyCheckSpec spec = { names, count, 0u, -1 };
	const SparkStatus st = JsonCheckObjectKeys(doc, obj_idx, &spec);
	if ( st != SPARK_STATUS_OK && unknown_out != 0 )
		*unknown_out = spec.bad_key;
	return st;
}

uint32_t SparkJsonGetArrayCount(const SparkJsonDocument *document, int32_t array_token_index)
{
	if ( !SparkJsonTokenIsType(document, array_token_index, SPARK_JSON_TOKEN_ARRAY) )
		return 0u;
	return document->tokens[array_token_index].child_count;
}

int32_t SparkJsonGetArrayFirst(const SparkJsonDocument *document, int32_t array_token_index)
{
	if ( !SparkJsonTokenIsType(document, array_token_index, SPARK_JSON_TOKEN_ARRAY) )
		return -1;
	return JsonNextDirectChild(document, array_token_index, array_token_index);
}

int32_t SparkJsonGetArrayNext(const SparkJsonDocument *document, int32_t array_token_index,
	int32_t element_token_index)
{
	if ( !SparkJsonTokenIsType(document, array_token_index, SPARK_JSON_TOKEN_ARRAY) ||
			element_token_index < 0 )
		return -1;
	return JsonNextDirectChild(document, array_token_index, element_token_index);
}

int32_t SparkJsonGetArrayElement(const SparkJsonDocument *document, int32_t array_token_index,
	uint32_t element_index)
{
	if ( !SparkJsonTokenIsType(document, array_token_index, SPARK_JSON_TOKEN_ARRAY) )
		return -1;
	int32_t child = JsonNextDirectChild(document, array_token_index, array_token_index);
	uint32_t cur = 0u;
	while ( child >= 0 ) {
		if ( cur == element_index )
			return child;
		cur += 1u;
		child = JsonNextDirectChild(document, array_token_index, child);
	}
	return -1;
}

static SparkStatus JsonStoreUtf8(char *buffer, uint32_t capacity,
	const char utf8[4], uint32_t u_len, uint32_t *d_off)
{
	if ( buffer != 0 ) {
		if ( *d_off + u_len >= capacity )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		memcpy(buffer + *d_off, utf8, u_len);
	}
	*d_off += u_len;
	return SPARK_STATUS_OK;
}

SparkStatus SparkJsonDecodeBytes(const SparkJsonDocument *document, int32_t token_index,
	char *buffer, uint32_t capacity, uint32_t *text_bytes)
{
	if ( !SparkJsonTokenIsType(document, token_index, SPARK_JSON_TOKEN_STRING) || text_bytes == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( buffer == 0 && capacity != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*text_bytes = 0u;
	const SparkJsonToken *tok = &document->tokens[token_index];
	const char *src = document->text + tok->start;
	const uint32_t src_len = (uint32_t)(tok->end - tok->start);
	uint32_t s_off = 0u;
	uint32_t d_off = 0u;
	while ( s_off < src_len ) {
		char utf8[4];
		uint32_t u_len = 0u;
		SparkStatus st = JsonStepChar(src, src_len, &s_off, utf8, &u_len);
		if ( st == SPARK_STATUS_OK )
			st = JsonStoreUtf8(buffer, capacity, utf8, u_len, &d_off);
		if ( st != SPARK_STATUS_OK )
			return st;
	}
	if ( buffer != 0 ) {
		if ( d_off >= capacity )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		buffer[d_off] = '\0';
	}
	*text_bytes = d_off;
	return SPARK_STATUS_OK;
}

static uint32_t JsonSpanHasNul(const char *src, uint32_t src_len)
{
	uint32_t s_off = 0u;
	while ( s_off < src_len ) {
		char utf8[4];
		uint32_t u_len = 0u;
		if ( JsonStepChar(src, src_len, &s_off, utf8, &u_len) != SPARK_STATUS_OK )
			return 1u;
		if ( u_len == 1u && utf8[0] == '\0' )
			return 1u;
	}
	return 0u;
}

SparkStatus SparkJsonDecodeToBuffer(const SparkJsonDocument *document, int32_t token_index,
	char *buffer, uint32_t capacity, uint32_t *text_bytes)
{
	const SparkStatus st = SparkJsonDecodeBytes(document, token_index, buffer, capacity, text_bytes);
	if ( st != SPARK_STATUS_OK )
		return st;
	const SparkJsonToken *tok = &document->tokens[token_index];
	uint32_t has_nul = 0u;
	if ( buffer != 0 )
		has_nul = memchr(buffer, '\0', *text_bytes) != 0 ? 1u : 0u;
	else
		has_nul = JsonSpanHasNul(document->text + tok->start, (uint32_t)(tok->end - tok->start));
	if ( has_nul != 0u ) {
		if ( buffer != 0 && capacity != 0u )
			buffer[0] = '\0';
		*text_bytes = 0u;
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus json_copy_decoded_alloc(const SparkJsonDocument *document, int32_t token_index,
	uint32_t allow_nul, char **text, uint32_t *text_bytes)
{
	if ( !SparkJsonTokenIsType(document, token_index, SPARK_JSON_TOKEN_STRING) ||
			text == 0 || text_bytes == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*text = 0;
	*text_bytes = 0u;
	const SparkJsonToken *tok = &document->tokens[token_index];
	const uint32_t cap = (uint32_t)(tok->end - tok->start) + 1u;
	char *buf = (char *)malloc(cap);
	if ( buf == 0 )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkStatus st = allow_nul != 0u
		? SparkJsonDecodeBytes(document, token_index, buf, cap, text_bytes)
		: SparkJsonDecodeToBuffer(document, token_index, buf, cap, text_bytes);
	if ( st != SPARK_STATUS_OK ) {
		free(buf);
		return st;
	}
	*text = buf;
	return SPARK_STATUS_OK;
}

SparkStatus SparkJsonCopyStringBytes(const SparkJsonDocument *document, int32_t token_index,
	char **text, uint32_t *text_bytes)
{
	return json_copy_decoded_alloc(document, token_index, 1u, text, text_bytes);
}

SparkStatus SparkJsonCopyString(const SparkJsonDocument *document, int32_t token_index, char **text)
{
	uint32_t bytes = 0u;
	return json_copy_decoded_alloc(document, token_index, 0u, text, &bytes);
}

SparkStatus SparkJsonCopyRawValue(const SparkJsonDocument *document, int32_t token_index,
	char **text, uint32_t *text_bytes)
{
	if ( document == 0 || token_index < 0 || (uint32_t)token_index >= document->token_count )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( text == 0 || text_bytes == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*text = 0;
	*text_bytes = 0u;
	const SparkJsonToken *tok = &document->tokens[token_index];
	if ( tok->start < 0 || tok->end < tok->start )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	const uint32_t len = (uint32_t)(tok->end - tok->start);
	char *copied = (char *)malloc((size_t)len + 1u);
	if ( copied == 0 )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	memcpy(copied, document->text + tok->start, len);
	copied[len] = '\0';
	*text = copied;
	*text_bytes = len;
	return SPARK_STATUS_OK;
}

SparkStatus SparkJsonGetWideUint(const SparkJsonDocument *document, int32_t token_index, uint64_t *value)
{
	if ( value == 0 || !SparkJsonTokenIsType(document, token_index, SPARK_JSON_TOKEN_PRIMITIVE) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const SparkJsonToken *tok = &document->tokens[token_index];
	if ( tok->start < 0 || tok->end <= tok->start )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	const char *s = document->text + tok->start;
	const uint32_t len = (uint32_t)(tok->end - tok->start);
	uint64_t acc = 0u;
	for ( uint32_t i = 0u; i < len; ++i ) {
		if ( s[i] < '0' || s[i] > '9' )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		const uint64_t d = (uint64_t)(s[i] - '0');
		if ( acc > (UINT64_MAX - d) / 10u )
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		acc = acc * 10u + d;
	}
	*value = acc;
	return SPARK_STATUS_OK;
}

SparkStatus SparkJsonGetFloat(const SparkJsonDocument *document, int32_t token_index, float *value)
{
	if ( value == 0 || !SparkJsonTokenIsType(document, token_index, SPARK_JSON_TOKEN_PRIMITIVE) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const SparkJsonToken *tok = &document->tokens[token_index];
	if ( tok->start < 0 || tok->end <= tok->start )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	const char *s = document->text + tok->start;
	const size_t len = (size_t)(tok->end - tok->start);
	if ( JsonValidNumber(s, len) == 0u )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	char buf[512];
	if ( len >= sizeof(buf) )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memcpy(buf, s, len);
	buf[len] = '\0';
	errno = 0;
	char *end = 0;
	const float parsed = strtof(buf, &end);
	if ( (errno != 0 && errno != ERANGE) || end != buf + len || !isfinite(parsed) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	*value = parsed;
	return SPARK_STATUS_OK;
}

SparkStatus SparkJsonGetWordUint(const SparkJsonDocument *document, int32_t token_index, uint32_t *value)
{
	uint64_t parsed = 0u;
	if ( value == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const SparkStatus st = SparkJsonGetWideUint(document, token_index, &parsed);
	if ( st != SPARK_STATUS_OK )
		return st;
	if ( parsed > UINT32_MAX )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	*value = (uint32_t)parsed;
	return SPARK_STATUS_OK;
}

SparkStatus SparkJsonGetBoolean(const SparkJsonDocument *document, int32_t token_index, bool *value)
{
	if ( !SparkJsonTokenIsType(document, token_index, SPARK_JSON_TOKEN_PRIMITIVE) || value == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const SparkJsonToken *tok = &document->tokens[token_index];
	const size_t len = (size_t)(tok->end - tok->start);
	if ( len == 4u && memcmp(document->text + tok->start, SparkJsonTrue, len) == 0 ) {
		*value = true;
		return SPARK_STATUS_OK;
	}
	if ( len == 5u && memcmp(document->text + tok->start, SparkJsonFalse, len) == 0 ) {
		*value = false;
		return SPARK_STATUS_OK;
	}
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static uint32_t JsonUtf8LeadNeed(uint8_t lead)
{
	if ( lead >= 0xc2u && lead <= 0xdfu )
		return 2u;
	if ( lead >= 0xe0u && lead <= 0xefu )
		return 3u;
	return lead >= 0xf0u && lead <= 0xf4u ? 4u : 0u;
}

uint32_t SparkJsonUtf8Sequence(const uint8_t *text, size_t available, uint32_t *valid)
{
	if ( valid != 0 )
		*valid = 0u;
	if ( text == 0 || available == 0u || valid == 0 )
		return 0u;
	const uint8_t lead = text[0];
	if ( lead < 0x80u ) {
		*valid = 1u;
		return 1u;
	}
	const uint32_t need = JsonUtf8LeadNeed(lead);
	if ( need == 0u )
		return 1u;
	uint8_t low = 0x80u;
	uint8_t high = 0xbfu;
	if ( lead == 0xe0u )
		low = 0xa0u;
	else if ( lead == 0xf0u )
		low = 0x90u;
	if ( lead == 0xedu )
		high = 0x9fu;
	else if ( lead == 0xf4u )
		high = 0x8fu;
	for ( uint32_t i = 1u; i < need; ++i ) {
		if ( i >= available || text[i] < low || text[i] > high )
			return i;
		low = 0x80u;
		high = 0xbfu;
	}
	*valid = 1u;
	return need;
}

static const char *JsonShortEscape(uint8_t ch)
{
	switch ( ch ) {
		case '"': return "\\\"";
		case '\\': return "\\\\";
		case '\n': return "\\n";
		case '\r': return "\\r";
		case '\t': return "\\t";
		case '\b': return "\\b";
		case '\f': return "\\f";
		default: return 0;
	}
}

static const char *JsonEscapePiece(const char *text, size_t rem,
	char ctrl[7], uint32_t *step_out)
{
	static const char replacement[] = "\xef\xbf\xbd";
	static const char hex[] = "0123456789abcdef";
	const uint8_t ch = (uint8_t)text[0];
	*step_out = 1u;
	const char *esc = JsonShortEscape(ch);
	if ( esc != 0 )
		return esc;
	if ( ch < 0x20u ) {
		ctrl[0] = '\\';
		ctrl[1] = 'u';
		ctrl[2] = '0';
		ctrl[3] = '0';
		ctrl[4] = hex[ch >> 4u];
		ctrl[5] = hex[ch & 0x0fu];
		ctrl[6] = '\0';
		return ctrl;
	}
	if ( ch >= 0x80u ) {
		uint32_t valid = 1u;
		*step_out = SparkJsonUtf8Sequence((const uint8_t *)text, rem, &valid);
		if ( valid == 0u )
			return replacement;
	}
	return 0;
}

bool SparkJsonAppendEscaped(char *buffer, size_t capacity, size_t *length,
	const char *text, size_t text_bytes)
{
	if ( buffer == 0 || length == 0 || capacity == 0u || *length >= capacity )
		return false;
	if ( text == 0 && text_bytes != 0u )
		return false;
	size_t i = 0u;
	while ( i < text_bytes ) {
		char ctrl[7];
		uint32_t step = 1u;
		const char *esc = JsonEscapePiece(text + i, text_bytes - i, ctrl, &step);
		const size_t n = esc != 0 ? strlen(esc) : step;
		if ( n > capacity - 1u - *length )
			return false;
		memcpy(buffer + *length, esc != 0 ? esc : text + i, n);
		*length += n;
		i += step;
	}
	buffer[*length] = '\0';
	return true;
}

char *SparkJsonEscapeString(const char *text)
{
	if ( text == 0 )
		return 0;
	const size_t bytes = strlen(text);
	if ( bytes > (SIZE_MAX - 1u) / 6u )
		return 0;
	const size_t cap = bytes * 6u + 1u;
	char *escaped = (char *)malloc(cap);
	if ( escaped == 0 )
		return 0;
	size_t length = 0u;
	if ( !SparkJsonAppendEscaped(escaped, cap, &length, text, bytes) ) {
		free(escaped);
		return 0;
	}
	return escaped;
}

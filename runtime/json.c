#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_error_site.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "spark_filesystem.h"

#define SPARK_JSON_INITIAL_TOKEN_CAPACITY 256u
#define SPARK_JSON_TOKEN_CAPACITY_GROWTH_FACTOR 2u
#define SPARK_JSON_MAX_NESTING_DEPTH 256u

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

static bool JsonIsSpace(char ch) {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
}

static void JsonSkipSpace(SparkJsonParser *parser) {
    while (parser->position < parser->text_bytes && JsonIsSpace(parser->text[parser->position]))
        parser->position += 1u;
}

static SparkStatus JsonAllocTok(SparkJsonParser *parser, SparkJsonTokenType type, int32_t start,
    int32_t parent, int32_t *token_index) {
    if (parser == 0 || token_index == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (parser->token_count == parser->token_capacity) {
        SparkJsonToken *resized_tokens;
        uint32_t resized_capacity;
        if (parser->token_capacity > UINT32_MAX / SPARK_JSON_TOKEN_CAPACITY_GROWTH_FACTOR)
            SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
        resized_capacity = parser->token_capacity == 0u ? SPARK_JSON_INITIAL_TOKEN_CAPACITY :
            parser->token_capacity * SPARK_JSON_TOKEN_CAPACITY_GROWTH_FACTOR;
        resized_tokens = (SparkJsonToken *)realloc(
            parser->tokens, (size_t)resized_capacity * sizeof(*resized_tokens));
        if (resized_tokens == 0) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        parser->tokens = resized_tokens;
        parser->token_capacity = resized_capacity;
    }
    *token_index = (int32_t)parser->token_count;
    parser->tokens[parser->token_count++] = (SparkJsonToken){type, start, -1, parent, 0u};
    if (parent >= 0) parser->tokens[parent].child_count += 1u;
    return SPARK_STATUS_OK;
}

static bool JsonIsHex(char ch) {
    if (ch >= '0' && ch <= '9') return true;
    return (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
}

static SparkStatus JsonScanEscape(SparkJsonParser *parser) {
    char ch;
    parser->position += 1u;
    if (parser->position >= parser->text_bytes) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    ch = parser->text[parser->position];
    if (ch == 'u') {
        if (parser->position + 4u >= parser->text_bytes) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
        for (uint32_t i = 1u; i <= 4u; ++i)
            if (!JsonIsHex(parser->text[parser->position + i])) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
        parser->position += 4u;
        return SPARK_STATUS_OK;
    }
    if (ch == '\0' || strchr("\"\\/bfnrt", ch) == 0) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    return SPARK_STATUS_OK;
}

static SparkStatus JsonParseStr(SparkJsonParser *parser, int32_t parent, int32_t *token_index) {
    size_t start;
    SparkStatus status;
    if (parser == 0 || token_index == 0 || parser->position >= parser->text_bytes ||
        parser->text[parser->position] != '"')
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    start = ++parser->position;
    while (parser->position < parser->text_bytes && parser->text[parser->position] != '"') {
        char ch = parser->text[parser->position];
        if ((uint8_t)ch < 0x20u) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
        if (ch == '\\' && JsonScanEscape(parser) != SPARK_STATUS_OK)
            SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
        ++parser->position;
    }
    if (parser->position >= parser->text_bytes) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    status = JsonAllocTok(parser, SPARK_JSON_TOKEN_STRING, (int32_t)start, parent, token_index);
    if (status == SPARK_STATUS_OK) parser->tokens[*token_index].end = (int32_t)parser->position++;
    return status;
}

static bool JsonIsDelim(char ch) {
    return JsonIsSpace(ch) || ch == ',' || ch == ']' || ch == '}';
}

static size_t JsonSkipDigits(const char *text, size_t text_bytes, size_t pos) {
    while (pos < text_bytes && text[pos] >= '0' && text[pos] <= '9') pos += 1u;
    return pos;
}

static bool JsonValidExp(const char *text, size_t text_bytes, size_t pos) {
    size_t next;
    pos += 1u;
    if (pos < text_bytes && (text[pos] == '+' || text[pos] == '-')) pos += 1u;
    next = JsonSkipDigits(text, text_bytes, pos);
    return next > pos && next == text_bytes;
}

static bool JsonValidNum(const char *text, size_t text_bytes) {
    size_t pos = 0u;
    if (text == 0 || text_bytes == 0u) return false;
    if (text[pos] == '-' && ++pos == text_bytes) return false;
    if (text[pos] == '0') pos += 1u;
    else if (text[pos] >= '1' && text[pos] <= '9') pos = JsonSkipDigits(text, text_bytes, pos);
    else return false;
    if (pos < text_bytes && text[pos] == '.') {
        size_t next = JsonSkipDigits(text, text_bytes, pos + 1u);
        if (next == pos + 1u) return false;
        pos = next;
    }
    if (pos < text_bytes && (text[pos] == 'e' || text[pos] == 'E'))
        return JsonValidExp(text, text_bytes, pos);
    return pos == text_bytes;
}

static bool JsonIsKeyword(const char *text, size_t text_bytes, const char *kw, size_t kw_len) {
    return text_bytes == kw_len && memcmp(text, kw, kw_len * sizeof(*text)) == 0;
}

static bool JsonValidPrim(const char *text, size_t bytes) {
    return JsonIsKeyword(text, bytes, SparkJsonTrue, 4u) ||
        JsonIsKeyword(text, bytes, SparkJsonFalse, 5u) ||
        JsonIsKeyword(text, bytes, SparkJsonNull, 4u) || JsonValidNum(text, bytes);
}

static SparkStatus JsonParsePrim(SparkJsonParser *parser, int32_t parent, int32_t *token_index) {
    size_t start, bytes;
    SparkStatus status;
    if (parser == 0 || token_index == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    start = parser->position;
    while (parser->position < parser->text_bytes && !JsonIsDelim(parser->text[parser->position]))
        parser->position += 1u;
    bytes = parser->position - start;
    if (bytes == 0u || !JsonValidPrim(parser->text + start, bytes)) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    status = JsonAllocTok(parser, SPARK_JSON_TOKEN_PRIMITIVE, (int32_t)start, parent, token_index);
    if (status == SPARK_STATUS_OK) parser->tokens[*token_index].end = (int32_t)parser->position;
    return status;
}

static SparkStatus JsonParseVal(SparkJsonParser *parser, int32_t parent, uint32_t depth, int32_t *token_index);

static SparkStatus JsonParsePair(SparkJsonParser *parser, int32_t obj_idx, uint32_t depth) {
    int32_t key_idx, val_idx;
    SparkStatus status;
    if (parser->text[parser->position] != '"') SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    status = JsonParseStr(parser, obj_idx, &key_idx);
    if (status != SPARK_STATUS_OK) return status;
    JsonSkipSpace(parser);
    if (parser->position >= parser->text_bytes || parser->text[parser->position] != ':')
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    parser->position += 1u;
    JsonSkipSpace(parser);
    return JsonParseVal(parser, obj_idx, depth + 1u, &val_idx);
}

static SparkStatus JsonParseObj(SparkJsonParser *parser, int32_t parent, uint32_t depth, int32_t *token_index) {
    int32_t obj_idx;
    SparkStatus status;
    if (depth > SPARK_JSON_MAX_NESTING_DEPTH) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    status = JsonAllocTok(parser, SPARK_JSON_TOKEN_OBJECT, (int32_t)parser->position, parent, &obj_idx);
    if (status != SPARK_STATUS_OK) return status;
    parser->position += 1u;
    JsonSkipSpace(parser);
    if (parser->position < parser->text_bytes && parser->text[parser->position] == '}') {
        parser->tokens[obj_idx].end = (int32_t)(++parser->position);
        *token_index = obj_idx;
        return SPARK_STATUS_OK;
    }
    while (parser->position < parser->text_bytes) {
        status = JsonParsePair(parser, obj_idx, depth);
        if (status != SPARK_STATUS_OK) return status;
        JsonSkipSpace(parser);
        if (parser->position >= parser->text_bytes) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
        if (parser->text[parser->position] == '}') {
            parser->tokens[obj_idx].end = (int32_t)(++parser->position);
            *token_index = obj_idx;
            return SPARK_STATUS_OK;
        }
        if (parser->text[parser->position] != ',') SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
        parser->position += 1u;
        JsonSkipSpace(parser);
    }
    SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
}

static SparkStatus JsonParseArr(SparkJsonParser *parser, int32_t parent, uint32_t depth, int32_t *token_index) {
    int32_t arr_idx;
    SparkStatus status;
    if (depth > SPARK_JSON_MAX_NESTING_DEPTH) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    status = JsonAllocTok(parser, SPARK_JSON_TOKEN_ARRAY, (int32_t)parser->position, parent, &arr_idx);
    if (status != SPARK_STATUS_OK) return status;
    parser->position += 1u;
    JsonSkipSpace(parser);
    if (parser->position < parser->text_bytes && parser->text[parser->position] == ']') {
        parser->tokens[arr_idx].end = (int32_t)(++parser->position);
        *token_index = arr_idx;
        return SPARK_STATUS_OK;
    }
    while (parser->position < parser->text_bytes) {
        int32_t val_idx;
        status = JsonParseVal(parser, arr_idx, depth + 1u, &val_idx);
        if (status != SPARK_STATUS_OK) return status;
        JsonSkipSpace(parser);
        if (parser->position >= parser->text_bytes) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
        if (parser->text[parser->position] == ']') {
            parser->tokens[arr_idx].end = (int32_t)(++parser->position);
            *token_index = arr_idx;
            return SPARK_STATUS_OK;
        }
        if (parser->text[parser->position] != ',') SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
        parser->position += 1u;
        JsonSkipSpace(parser);
    }
    SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
}

static SparkStatus JsonParseVal(SparkJsonParser *parser, int32_t parent, uint32_t depth, int32_t *token_index) {
    if (parser == 0 || token_index == 0 || parser->position >= parser->text_bytes)
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    switch (parser->text[parser->position]) {
        case '{': return JsonParseObj(parser, parent, depth, token_index);
        case '[': return JsonParseArr(parser, parent, depth, token_index);
        case '"': return JsonParseStr(parser, parent, token_index);
        default: return JsonParsePrim(parser, parent, token_index);
    }
}

void SparkJsonDocumentReset(SparkJsonDocument *document) {
    if (document != 0) memset(document, 0, sizeof(*document));
}

void SparkJsonDocumentDestroy(SparkJsonDocument *document) {
    if (document == 0) return;
    free(document->text);
    free(document->tokens);
    SparkJsonDocumentReset(document);
}

SparkStatus SparkJsonParseText(const char *text, size_t text_bytes, SparkJsonDocument *document) {
    SparkJsonParser parser;
    SparkStatus status;
    int32_t root_idx;
    char *owned_text;
    if (text == 0 || document == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (text_bytes > (size_t)INT32_MAX) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    SparkJsonDocumentDestroy(document);
    owned_text = (char *)malloc((text_bytes + 1u) * sizeof(*owned_text));
    if (owned_text == 0) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    memcpy(owned_text, text, text_bytes * sizeof(*owned_text));
    owned_text[text_bytes] = '\0';
    memset(&parser, 0, sizeof(parser));
    parser.text = owned_text;
    parser.text_bytes = text_bytes;
    JsonSkipSpace(&parser);
    status = JsonParseVal(&parser, -1, 0u, &root_idx);
    if (status == SPARK_STATUS_OK) {
        JsonSkipSpace(&parser);
        if (parser.position != parser.text_bytes || root_idx != 0) status = SPARK_STATUS_PARSE_ERROR;
    }
    if (status != SPARK_STATUS_OK) {
        free(owned_text);
        free(parser.tokens);
        return status;
    }
    document->text = owned_text;
    document->text_bytes = text_bytes;
    document->tokens = parser.tokens;
    document->token_count = parser.token_count;
    return SPARK_STATUS_OK;
}

SparkStatus SparkJsonLoadFile(const char *path, SparkJsonDocument *document) {
    char *file_text;
    size_t file_bytes;
    SparkStatus status;
    if (path == 0 || document == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    status = SparkReadEntireFile(path, &file_text, &file_bytes);
    if (status != SPARK_STATUS_OK) return status;
    status = SparkJsonParseText(file_text, file_bytes, document);
    free(file_text);
    return status;
}

int32_t SparkJsonGetRootToken(const SparkJsonDocument *document) {
    return (document == 0 || document->token_count == 0u) ? -1 : 0;
}

bool SparkJsonTokenIsType(const SparkJsonDocument *document, int32_t token_index,
    SparkJsonTokenType expected_type) {
    if (document == 0 || token_index < 0) return false;
    return (uint32_t)token_index < document->token_count && document->tokens[token_index].type == expected_type;
}

static int32_t JsonNextChild(const SparkJsonDocument *doc, int32_t parent_idx, int32_t after_idx) {
    if (doc == 0 || parent_idx < 0) return -1;
    for (uint32_t idx = after_idx < 0 ? 0u : (uint32_t)after_idx + 1u; idx < doc->token_count; ++idx)
        if (doc->tokens[idx].parent == parent_idx) return (int32_t)idx;
    return -1;
}

int32_t SparkJsonFindObjectMember(const SparkJsonDocument *document, int32_t object_token_index,
    const char *member_name) {
    if (!SparkJsonTokenIsType(document, object_token_index, SPARK_JSON_TOKEN_OBJECT) || member_name == 0)
        return -1;
    for (int32_t key_idx = JsonNextChild(document, object_token_index, object_token_index); key_idx >= 0; ) {
        int32_t val_idx = JsonNextChild(document, object_token_index, key_idx);
        if (!SparkJsonTokenIsType(document, key_idx, SPARK_JSON_TOKEN_STRING) || val_idx < 0) return -1;
        if (SparkJsonStringEquals(document, key_idx, member_name)) return val_idx;
        key_idx = JsonNextChild(document, object_token_index, val_idx);
    }
    return -1;
}

static bool JsonMatchMember(const SparkJsonDocument *doc, int32_t obj_idx, int32_t key_idx,
    const char *const *names, uint32_t count) {
    int32_t val_idx = JsonNextChild(doc, obj_idx, key_idx);
    for (uint32_t i = 0u; i < count; ++i)
        if (names[i] != 0 && SparkJsonStringEquals(doc, key_idx, names[i]))
            return SparkJsonFindObjectMember(doc, obj_idx, names[i]) == val_idx;
    return false;
}

SparkStatus SparkJsonValidateObjectMembersExact(const SparkJsonDocument *document, int32_t object_token_index,
    const char *const *member_names, uint32_t member_count) {
    uint32_t matched = 0u;
    if (!SparkJsonTokenIsType(document, object_token_index, SPARK_JSON_TOKEN_OBJECT) ||
        member_names == 0 || member_count == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (member_count > UINT32_MAX / 2u || document->tokens[object_token_index].child_count != member_count * 2u)
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    for (int32_t key_idx = JsonNextChild(document, object_token_index, object_token_index); key_idx >= 0; ) {
        int32_t val_idx = JsonNextChild(document, object_token_index, key_idx);
        if (!SparkJsonTokenIsType(document, key_idx, SPARK_JSON_TOKEN_STRING) || val_idx < 0 ||
            !JsonMatchMember(document, object_token_index, key_idx, member_names, member_count))
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        matched += 1u;
        key_idx = JsonNextChild(document, object_token_index, val_idx);
    }
    return matched == member_count ? SPARK_STATUS_OK : SPARK_STATUS_SCHEMA_ERROR;
}

SparkStatus SparkJsonValidateObjectMembersKnown(const SparkJsonDocument *document, int32_t object_token_index,
    const char *const *member_names, uint32_t member_count, int32_t *unknown_key_token_out) {
    if (unknown_key_token_out != 0) *unknown_key_token_out = -1;
    if (!SparkJsonTokenIsType(document, object_token_index, SPARK_JSON_TOKEN_OBJECT) ||
        member_names == 0 || member_count == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    for (int32_t key_idx = JsonNextChild(document, object_token_index, object_token_index); key_idx >= 0; ) {
        int32_t val_idx = JsonNextChild(document, object_token_index, key_idx);
        if (!SparkJsonTokenIsType(document, key_idx, SPARK_JSON_TOKEN_STRING) || val_idx < 0)
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        if (!JsonMatchMember(document, object_token_index, key_idx, member_names, member_count)) {
            if (unknown_key_token_out != 0) *unknown_key_token_out = key_idx;
            SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
        }
        key_idx = JsonNextChild(document, object_token_index, val_idx);
    }
    return SPARK_STATUS_OK;
}

uint32_t SparkJsonGetArrayElementCount(const SparkJsonDocument *document, int32_t array_token_index) {
    if (!SparkJsonTokenIsType(document, array_token_index, SPARK_JSON_TOKEN_ARRAY)) return 0u;
    return document->tokens[array_token_index].child_count;
}

int32_t SparkJsonGetArrayElementFirst(const SparkJsonDocument *document, int32_t array_token_index) {
    if (!SparkJsonTokenIsType(document, array_token_index, SPARK_JSON_TOKEN_ARRAY)) return -1;
    return JsonNextChild(document, array_token_index, array_token_index);
}

int32_t SparkJsonGetArrayElementNext(const SparkJsonDocument *document, int32_t array_token_index,
    int32_t element_token_index) {
    if (!SparkJsonTokenIsType(document, array_token_index, SPARK_JSON_TOKEN_ARRAY) || element_token_index < 0)
        return -1;
    return JsonNextChild(document, array_token_index, element_token_index);
}

int32_t SparkJsonGetArrayElement(const SparkJsonDocument *document, int32_t array_token_index,
    uint32_t element_index) {
    uint32_t current = 0u;
    if (!SparkJsonTokenIsType(document, array_token_index, SPARK_JSON_TOKEN_ARRAY)) return -1;
    for (int32_t child = JsonNextChild(document, array_token_index, array_token_index); child >= 0;
        child = JsonNextChild(document, array_token_index, child)) {
        if (current++ == element_index) return child;
    }
    return -1;
}

static uint32_t JsonHexVal(char ch) {
    if (ch >= '0' && ch <= '9') return (uint32_t)(ch - '0');
    return 10u + (uint32_t)((ch >= 'a' && ch <= 'f') ? (ch - 'a') : (ch - 'A'));
}

static uint32_t JsonReadUnicode(const char *text) {
    return (JsonHexVal(text[0]) << 12u) | (JsonHexVal(text[1]) << 8u) |
        (JsonHexVal(text[2]) << 4u) | JsonHexVal(text[3]);
}

static uint32_t JsonAppendUtf(char *dst, uint32_t dst_off, uint32_t code_point) {
    if (code_point <= 0x7fu) {
        dst[dst_off++] = (char)code_point;
    } else if (code_point <= 0x7ffu) {
        dst[dst_off++] = (char)(0xc0u | (code_point >> 6u));
        dst[dst_off++] = (char)(0x80u | (code_point & 0x3fu));
    } else if (code_point <= 0xffffu) {
        dst[dst_off++] = (char)(0xe0u | (code_point >> 12u));
        dst[dst_off++] = (char)(0x80u | ((code_point >> 6u) & 0x3fu));
        dst[dst_off++] = (char)(0x80u | (code_point & 0x3fu));
    } else {
        dst[dst_off++] = (char)(0xf0u | (code_point >> 18u));
        dst[dst_off++] = (char)(0x80u | ((code_point >> 12u) & 0x3fu));
        dst[dst_off++] = (char)(0x80u | ((code_point >> 6u) & 0x3fu));
        dst[dst_off++] = (char)(0x80u | (code_point & 0x3fu));
    }
    return dst_off;
}

static SparkStatus JsonDecodeUni(const char *src, uint32_t src_bytes, uint32_t *src_off,
    char *dst, uint32_t *dst_off) {
    uint32_t cp = JsonReadUnicode(src + *src_off);
    *src_off += 4u;
    if (cp >= 0xd800u && cp <= 0xdbffu) {
        uint32_t low;
        if (*src_off + 6u > src_bytes || src[*src_off] != '\\' || src[*src_off + 1u] != 'u')
            SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
        low = JsonReadUnicode(src + *src_off + 2u);
        if (low < 0xdc00u || low > 0xdfffu) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
        *src_off += 6u;
        cp = 0x10000u + (((cp - 0xd800u) << 10u) | (low - 0xdc00u));
    } else if (cp >= 0xdc00u && cp <= 0xdfffu) {
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    }
    *dst_off = JsonAppendUtf(dst, *dst_off, cp);
    return SPARK_STATUS_OK;
}

static SparkStatus JsonDecodeEsc(const char *src, uint32_t src_bytes, uint32_t *src_off,
    char *dst, uint32_t *dst_off) {
    static const char from[] = "\"\\/bfnrt";
    static const char to[] = "\"\\/\b\f\n\r\t";
    char ch = src[(*src_off)++];
    if (ch == 'u') return JsonDecodeUni(src, src_bytes, src_off, dst, dst_off);
    const char *hit = ch == '\0' ? 0 : strchr(from, ch);
    if (hit == 0) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    dst[(*dst_off)++] = to[hit - from];
    return SPARK_STATUS_OK;
}

SparkStatus SparkJsonCopyStringBytes(const SparkJsonDocument *document, int32_t token_index,
    char **text, uint32_t *text_bytes) {
    const SparkJsonToken *token;
    const char *src;
    char *dst;
    uint32_t src_off = 0u, dst_off = 0u, src_bytes;
    if (!SparkJsonTokenIsType(document, token_index, SPARK_JSON_TOKEN_STRING) || text == 0 || text_bytes == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *text = 0;
    *text_bytes = 0u;
    token = &document->tokens[token_index];
    src = document->text + token->start;
    src_bytes = (uint32_t)(token->end - token->start);
    dst = (char *)malloc(((size_t)src_bytes + 1u) * sizeof(*dst));
    if (dst == 0) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    while (src_off < src_bytes) {
        char ch = src[src_off++];
        if (ch != '\\') dst[dst_off++] = ch;
        else if (JsonDecodeEsc(src, src_bytes, &src_off, dst, &dst_off) != SPARK_STATUS_OK) {
            free(dst);
            SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
        }
    }
    dst[dst_off] = '\0';
    *text = dst;
    *text_bytes = dst_off;
    return SPARK_STATUS_OK;
}

SparkStatus SparkJsonCopyString(const SparkJsonDocument *document, int32_t token_index, char **text) {
    char *decoded = 0;
    uint32_t bytes = 0u;
    SparkStatus status = SparkJsonCopyStringBytes(document, token_index, &decoded, &bytes);
    if (status != SPARK_STATUS_OK) return status;
    if (strlen(decoded) != bytes) {
        free(decoded);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    *text = decoded;
    return SPARK_STATUS_OK;
}

bool SparkJsonStringEquals(const SparkJsonDocument *document, int32_t token_index, const char *expected_text) {
    char *decoded_text;
    uint32_t decoded_bytes = 0u;
    if (expected_text == 0 ||
        SparkJsonCopyStringBytes(document, token_index, &decoded_text, &decoded_bytes) != SPARK_STATUS_OK)
        return false;
    size_t expected_bytes = strlen(expected_text);
    bool equal = expected_bytes == decoded_bytes &&
        memcmp(decoded_text, expected_text, expected_bytes * sizeof(*decoded_text)) == 0;
    free(decoded_text);
    return equal;
}

SparkStatus SparkJsonCopyRawValue(const SparkJsonDocument *document, int32_t token_index,
    char **text, uint32_t *text_bytes) {
    const SparkJsonToken *token;
    uint32_t value_bytes;
    char *copied_text;
    if (document == 0 || text == 0 || text_bytes == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (token_index < 0 || (uint32_t)token_index >= document->token_count)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *text = 0;
    *text_bytes = 0u;
    token = &document->tokens[token_index];
    if (token->start < 0 || token->end < token->start) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    value_bytes = (uint32_t)(token->end - token->start);
    copied_text = (char *)malloc(((size_t)value_bytes + 1u) * sizeof(*copied_text));
    if (copied_text == 0) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    memcpy(copied_text, document->text + token->start, (size_t)value_bytes * sizeof(*copied_text));
    copied_text[value_bytes] = '\0';
    *text = copied_text;
    *text_bytes = value_bytes;
    return SPARK_STATUS_OK;
}

static SparkStatus JsonCopyPrim(const SparkJsonDocument *doc, int32_t idx, char **prim) {
    uint32_t bytes;
    if (!SparkJsonTokenIsType(doc, idx, SPARK_JSON_TOKEN_PRIMITIVE))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return SparkJsonCopyRawValue(doc, idx, prim, &bytes);
}

SparkStatus SparkJsonGetUInt64(const SparkJsonDocument *document, int32_t token_index, uint64_t *value) {
    char *primitive, *end = 0;
    if (value == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkStatus status = JsonCopyPrim(document, token_index, &primitive);
    if (status != SPARK_STATUS_OK) return status;
    errno = 0;
    uint64_t parsed_value = primitive[0] == '-' ? 0u : strtoull(primitive, &end, 10);
    if (primitive[0] == '-' || errno != 0 || end == primitive || *end != '\0') {
        free(primitive);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    free(primitive);
    *value = parsed_value;
    return SPARK_STATUS_OK;
}

static bool JsonValidFloat(const char *s, const char *end, float val) {
    if (s[0] == '\0' || strchr("-0123456789", s[0]) == 0) return false;
    if (strpbrk(s, "xXiInN") != 0 || (errno != 0 && errno != ERANGE)) return false;
    return end != s && *end == '\0' && isfinite(val);
}

SparkStatus SparkJsonGetFloat(const SparkJsonDocument *document, int32_t token_index, float *value) {
    char *primitive, *end = 0;
    if (value == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkStatus status = JsonCopyPrim(document, token_index, &primitive);
    if (status != SPARK_STATUS_OK) return status;
    errno = 0;
    float parsed_value = strtof(primitive, &end);
    if (!JsonValidFloat(primitive, end, parsed_value)) {
        free(primitive);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    free(primitive);
    *value = parsed_value;
    return SPARK_STATUS_OK;
}

SparkStatus SparkJsonGetUInt32(const SparkJsonDocument *document, int32_t token_index, uint32_t *value) {
    uint64_t parsed_value;
    if (value == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkStatus status = SparkJsonGetUInt64(document, token_index, &parsed_value);
    if (status != SPARK_STATUS_OK) return status;
    if (parsed_value > UINT32_MAX) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    *value = (uint32_t)parsed_value;
    return SPARK_STATUS_OK;
}

SparkStatus SparkJsonGetBoolean(const SparkJsonDocument *document, int32_t token_index, bool *value) {
    if (!SparkJsonTokenIsType(document, token_index, SPARK_JSON_TOKEN_PRIMITIVE) || value == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    const SparkJsonToken *token = &document->tokens[token_index];
    size_t bytes = (size_t)(token->end - token->start);
    if (JsonIsKeyword(document->text + token->start, bytes, SparkJsonTrue, 4u)) {
        *value = true;
        return SPARK_STATUS_OK;
    }
    if (JsonIsKeyword(document->text + token->start, bytes, SparkJsonFalse, 5u)) {
        *value = false;
        return SPARK_STATUS_OK;
    }
    SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static uint32_t JsonUtfLen(uint8_t lead) {
    if (lead >= 0xc2u && lead <= 0xdfu) return 2u;
    if (lead >= 0xe0u && lead <= 0xefu) return 3u;
    return (lead >= 0xf0u && lead <= 0xf4u) ? 4u : 0u;
}

uint32_t SparkJsonUtf8Sequence(const uint8_t *text, size_t available, uint32_t *valid) {
    uint8_t low = 0x80u, high = 0xbfu;
    if (valid != 0) *valid = 0u;
    if (text == 0 || available == 0u || valid == 0) return 0u;
    uint8_t lead = text[0];
    if (lead < 0x80u) {
        *valid = 1u;
        return 1u;
    }
    uint32_t need = JsonUtfLen(lead);
    if (need == 0u) return 1u;
    if (lead == 0xe0u || lead == 0xf0u) low = lead == 0xe0u ? 0xa0u : 0x90u;
    if (lead == 0xedu || lead == 0xf4u) high = lead == 0xedu ? 0x9fu : 0x8fu;
    for (uint32_t idx = 1u; idx < need; ++idx) {
        if (idx >= available || text[idx] < low || text[idx] > high) return idx;
        low = 0x80u;
        high = 0xbfu;
    }
    *valid = 1u;
    return need;
}

static const char *JsonShortEsc(uint8_t c) {
    switch (c) {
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

static const char *JsonEscChunk(const char *text, size_t rem, char *ctrl, uint32_t *step) {
    static const char replacement[] = "\xef\xbf\xbd", hex[] = "0123456789abcdef";
    uint8_t c = (uint8_t)text[0];
    const char *esc = JsonShortEsc(c);
    *step = 1u;
    if (esc != 0) return esc;
    if (c < 0x20u) {
        memcpy(ctrl, "\\u0000", 7u * sizeof(*ctrl));
        ctrl[4] = hex[c >> 4u];
        ctrl[5] = hex[c & 0x0fu];
        return ctrl;
    }
    if (c >= 0x80u) {
        uint32_t valid = 0u;
        *step = SparkJsonUtf8Sequence((const uint8_t *)text, rem, &valid);
        return valid == 0u ? replacement : 0;
    }
    return 0;
}

bool SparkJsonAppendEscaped(char *buffer, size_t capacity, size_t *length,
    const char *text, size_t text_bytes) {
    if (buffer == 0 || length == 0 || capacity == 0u) return false;
    if (*length >= capacity || (text == 0 && text_bytes != 0u)) return false;
    for (size_t i = 0u; i < text_bytes; ) {
        char ctrl[7];
        uint32_t step = 1u;
        const char *esc = JsonEscChunk(text + i, text_bytes - i, ctrl, &step);
        const char *src = esc != 0 ? esc : text + i;
        size_t bytes = esc != 0 ? strlen(esc) : (size_t)step;
        if (bytes > capacity - 1u - *length) return false;
        memcpy(buffer + *length, src, bytes * sizeof(*buffer));
        *length += bytes;
        i += step;
    }
    buffer[*length] = '\0';
    return true;
}

char *SparkJsonEscapeString(const char *text) {
    size_t length = 0u;
    if (text == 0) return 0;
    size_t bytes = strlen(text);
    if (bytes > (SIZE_MAX - 1u) / 6u) return 0;
    size_t capacity = bytes * 6u + 1u;
    char *escaped = (char *)malloc(capacity * sizeof(*escaped));
    if (escaped == 0) return 0;
    if (!SparkJsonAppendEscaped(escaped, capacity, &length, text, bytes)) {
        free(escaped);
        return 0;
    }
    return escaped;
}

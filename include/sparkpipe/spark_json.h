#ifndef SPARKPIPE_SPARK_JSON_H
#define SPARKPIPE_SPARK_JSON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum SparkJsonTokenType {
	SPARK_JSON_TOKEN_UNDEFINED = 0,
	SPARK_JSON_TOKEN_OBJECT,
	SPARK_JSON_TOKEN_ARRAY,
	SPARK_JSON_TOKEN_STRING,
	SPARK_JSON_TOKEN_PRIMITIVE
} SparkJsonTokenType;

typedef struct SparkJsonToken {
	SparkJsonTokenType type;
	int32_t start;
	int32_t end;
	int32_t parent;
	uint32_t child_count;
	uint32_t next_sibling;
} SparkJsonToken;

typedef struct SparkJsonDocument {
	char *text;
	size_t text_bytes;
	SparkJsonToken *tokens;
	uint32_t token_count;
	uint32_t borrowed_buffers;
} SparkJsonDocument;

void SparkJsonDocumentReset(SparkJsonDocument *document);
void SparkJsonDocumentDestroy(SparkJsonDocument *document);
SparkStatus SparkJsonParseInArena(const char *text, size_t text_bytes,
	SparkJsonToken *token_arena, uint32_t token_capacity, SparkJsonDocument *document);
SparkStatus SparkJsonParseText(const char *text, size_t text_bytes, SparkJsonDocument *document);
SparkStatus SparkJsonLoadFile(const char *path, SparkJsonDocument *document);
int32_t SparkJsonGetRootToken(const SparkJsonDocument *document);
int32_t SparkJsonFindObjectMember(const SparkJsonDocument *document, int32_t object_token_index,
	const char *member_name);
SparkStatus SparkJsonCheckMembersExact(const SparkJsonDocument *document,
	int32_t object_token_index, const char *const *member_names, uint32_t member_count);
SparkStatus SparkJsonCheckMembersKnown(const SparkJsonDocument *document,
	int32_t object_token_index, const char *const *member_names, uint32_t member_count,
	int32_t *unknown_key_token_out);
uint32_t SparkJsonGetArrayCount(const SparkJsonDocument *document, int32_t array_token_index);
int32_t SparkJsonGetArrayElement(const SparkJsonDocument *document, int32_t array_token_index,
	uint32_t element_index);
int32_t SparkJsonGetArrayFirst(const SparkJsonDocument *document, int32_t array_token_index);
int32_t SparkJsonGetArrayNext(const SparkJsonDocument *document, int32_t array_token_index,
	int32_t element_token_index);
bool SparkJsonTokenIsType(const SparkJsonDocument *document, int32_t token_index,
	SparkJsonTokenType expected_type);
bool SparkJsonStringEquals(const SparkJsonDocument *document, int32_t token_index,
	const char *expected_text);
SparkStatus SparkJsonDecodeToBuffer(const SparkJsonDocument *document, int32_t token_index,
	char *buffer, uint32_t capacity, uint32_t *text_bytes);
SparkStatus SparkJsonDecodeBytes(const SparkJsonDocument *document, int32_t token_index,
	char *buffer, uint32_t capacity, uint32_t *text_bytes);
SparkStatus SparkJsonCopyString(const SparkJsonDocument *document, int32_t token_index, char **text);
SparkStatus SparkJsonCopyStringBytes(const SparkJsonDocument *document, int32_t token_index,
	char **text, uint32_t *text_bytes);
SparkStatus SparkJsonCopyRawValue(const SparkJsonDocument *document, int32_t token_index,
	char **text, uint32_t *text_bytes);
SparkStatus SparkJsonGetWordUint(const SparkJsonDocument *document, int32_t token_index, uint32_t *value);
SparkStatus SparkJsonGetWideUint(const SparkJsonDocument *document, int32_t token_index, uint64_t *value);
SparkStatus SparkJsonGetFloat(const SparkJsonDocument *document, int32_t token_index, float *value);
SparkStatus SparkJsonGetBoolean(const SparkJsonDocument *document, int32_t token_index, bool *value);
uint32_t SparkJsonUtf8Sequence(const uint8_t *text, size_t available, uint32_t *valid);
bool SparkJsonAppendEscaped(char *buffer, size_t capacity, size_t *length,
	const char *text, size_t text_bytes);
char *SparkJsonEscapeString(const char *text);

#define SparkJsonValidateObjectMembersExact SparkJsonCheckMembersExact
#define SparkJsonValidateObjectMembersKnown SparkJsonCheckMembersKnown
#define SparkJsonGetArrayElementCount SparkJsonGetArrayCount
#define SparkJsonGetArrayElementFirst SparkJsonGetArrayFirst
#define SparkJsonGetArrayElementNext SparkJsonGetArrayNext
#define SparkJsonGetUInt32 SparkJsonGetWordUint
#define SparkJsonGetUInt64 SparkJsonGetWideUint

#ifdef __cplusplus
}
#endif

#endif

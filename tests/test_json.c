#include <assert.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_sha256.h"
#include "../runtime/json_obj_iter.h"

#include <stdio.h>

static void TestJsonFollowups(void)
{
	SparkJsonToken arena[4096];
	SparkJsonDocument uninit_doc;
	char buf[32];
	uint32_t bytes = 0u;
	int32_t root, msg_tok;

	uninit_doc.text = (char *)(uintptr_t)0xdeadbeefULL;
	uninit_doc.text_bytes = 999u;
	uninit_doc.tokens = (SparkJsonToken *)(uintptr_t)0xfeedfaceULL;
	uninit_doc.token_count = 77u;
	uninit_doc.borrowed_buffers = 0u;
	assert(SparkJsonParseInArena("{\"k\":1,}", 8u, arena, 64u, &uninit_doc) == SPARK_STATUS_PARSE_ERROR);
	SparkJsonDocumentDestroy(&uninit_doc);

	uninit_doc.text = (char *)(uintptr_t)0xdeadbeefULL;
	uninit_doc.tokens = (SparkJsonToken *)(uintptr_t)0xfeedfaceULL;
	uninit_doc.borrowed_buffers = 0u;
	assert(SparkJsonParseInArena("{\"msg\":\"Hello\\u0000TAIL\"}", 25u, arena, 64u, &uninit_doc) == SPARK_STATUS_OK);
	root = SparkJsonGetRootToken(&uninit_doc);
	msg_tok = SparkJsonFindObjectMember(&uninit_doc, root, "msg");
	assert(msg_tok >= 0);
	assert(SparkJsonDecodeToBuffer(&uninit_doc, msg_tok, buf, sizeof(buf), &bytes) == SPARK_STATUS_SCHEMA_ERROR);
	assert(SparkJsonDecodeBytes(&uninit_doc, msg_tok, buf, sizeof(buf), &bytes) == SPARK_STATUS_OK);
	assert(bytes == 10u && memcmp(buf, "Hello\0TAIL", 10u) == 0);
	assert(!SparkJsonStringEquals(&uninit_doc, msg_tok, "Hello"));
	SparkJsonDocumentDestroy(&uninit_doc);

	{
		char big[32768];
		size_t pos = 0u;
		uint32_t i, count = 0u;
		int32_t key_tok;
		big[pos++] = '{';
		for (i = 0u; i < 256u; ++i) {
			int n = snprintf(big + pos, sizeof(big) - pos,
				"%s\"k%u\":{\"nested\":[%u,{%s\"leaf\":%u}]}",
				i ? "," : "", i, i, "", i * 3u);
			assert(n > 0 && pos + (size_t)n < sizeof(big));
			pos += (size_t)n;
		}
		big[pos++] = '}';
		big[pos] = '\0';
		assert(SparkJsonParseInArena(big, pos, arena, 4096u, &uninit_doc) == SPARK_STATUS_OK);
		root = SparkJsonGetRootToken(&uninit_doc);
		assert(uninit_doc.tokens[root].next_sibling == uninit_doc.token_count);
		assert(SparkJsonFindObjectMember(&uninit_doc, root, "k255") > 0);
		key_tok = spark_json_next_obj_key(&uninit_doc, root, root);
		while (key_tok >= 0) {
			int32_t val_tok = key_tok + 1;
			count++;
			key_tok = spark_json_next_obj_key(&uninit_doc, root, val_tok);
		}
		assert(count == 256u);
		SparkJsonDocumentDestroy(&uninit_doc);
	}
}

static void TestJsonEscape(void)
{
	char buffer[64];
	size_t length = 0u;
	char *escaped;
	static const char input[] = "a\"b\\c\n\t\x01\xc3\xa9\xff z";
	assert(SparkJsonAppendEscaped(buffer,sizeof(buffer),&length,input,sizeof(input) - 1u));
	assert(strcmp(buffer,"a\\\"b\\\\c\\n\\t\\u0001\xc3\xa9\xef\xbf\xbd z") == 0 && length == strlen(buffer));
	length = 0u;
	assert(!SparkJsonAppendEscaped(buffer,4u,&length,"\"\"\"",3u));
	escaped = SparkJsonEscapeString("\x1f" "end");
	assert(escaped != 0 && strcmp(escaped,"\\u001fend") == 0);
	free(escaped);
	assert(SparkJsonEscapeString(0) == 0);
}

int main(void)
{
	TestJsonFollowups();
	TestJsonEscape();
    static const char ValidJson[] =
        "{\"name\":\"firmware\\nmodel\",\"unicode\":\"\\u03bb\",\"values\":[1,true,{\"x\":7}]}";
    static const char InvalidJson[] = "{\"value\":1,}";
    static const char DuplicateJson[] = "{\"name\":1,\"name\":2,\"values\":[]}";
    static const char UnknownJson[] = "{\"name\":1,\"values\":[],\"stale\":true}";
    static const char *const ExactMembers[] = {"name", "unicode", "values"};
    static const char *const ShortMembers[] = {"name", "values"};
    static const char ExpectedAbcSha256[] = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    SparkJsonDocument document;
    int32_t root_token;
    int32_t name_token;
    int32_t unicode_token;
    int32_t values_token;
    char *decoded_text;
    char sha256[SPARK_SHA256_HEX_BYTES];

    SparkJsonDocumentReset(&document);
    assert(SparkJsonParseText(ValidJson, strlen(ValidJson), &document) == SPARK_STATUS_OK);
    root_token = SparkJsonGetRootToken(&document);
    assert(SparkJsonTokenIsType(&document, root_token, SPARK_JSON_TOKEN_OBJECT));
    assert(SparkJsonValidateObjectMembersExact(&document, root_token, ExactMembers, 3u) == SPARK_STATUS_OK);
    assert(SparkJsonValidateObjectMembersExact(&document, root_token, ShortMembers, 2u) == SPARK_STATUS_SCHEMA_ERROR);

    name_token = SparkJsonFindObjectMember(&document, root_token, "name");
    assert(SparkJsonCopyString(&document, name_token, &decoded_text) == SPARK_STATUS_OK);
    assert(strcmp(decoded_text, "firmware\nmodel") == 0);
    free(decoded_text);

    unicode_token = SparkJsonFindObjectMember(&document, root_token, "unicode");
    assert(SparkJsonCopyString(&document, unicode_token, &decoded_text) == SPARK_STATUS_OK);
    assert(strcmp(decoded_text, "\xce\xbb") == 0);
    free(decoded_text);

    values_token = SparkJsonFindObjectMember(&document, root_token, "values");
    assert(SparkJsonGetArrayElementCount(&document, values_token) == 3u);
    SparkJsonDocumentDestroy(&document);

    {
        static const char ArrayJson[] = "{\"ids\":[7,13,0,999,42,1]}";
        SparkJsonDocumentReset(&document);
        assert(SparkJsonParseText(ArrayJson, strlen(ArrayJson), &document) == SPARK_STATUS_OK);
        root_token = SparkJsonGetRootToken(&document);
        values_token = SparkJsonFindObjectMember(&document, root_token, "ids");
        assert(SparkJsonGetArrayElementCount(&document, values_token) == 6u);
        {
            int32_t walk = SparkJsonGetArrayElementFirst(&document, values_token);
            uint32_t index;
            for (index = 0u; index < 6u; index++)
            {
                assert(walk == SparkJsonGetArrayElement(&document, values_token, index));
                walk = SparkJsonGetArrayElementNext(&document, values_token, walk);
            }
            assert(walk < 0);
        }
        assert(SparkJsonGetArrayElementFirst(&document, root_token) < 0);
        SparkJsonDocumentDestroy(&document);
    }

    SparkJsonDocumentReset(&document);
    assert(SparkJsonParseText(InvalidJson, strlen(InvalidJson), &document) == SPARK_STATUS_PARSE_ERROR);
    SparkJsonDocumentDestroy(&document);

    SparkJsonDocumentReset(&document);
    assert(SparkJsonParseText(DuplicateJson, strlen(DuplicateJson), &document) == SPARK_STATUS_OK);
    root_token = SparkJsonGetRootToken(&document);
    assert(SparkJsonValidateObjectMembersExact(&document, root_token, ShortMembers, 2u) == SPARK_STATUS_SCHEMA_ERROR);
    assert(SparkJsonValidateObjectMembersKnown(&document, root_token, ShortMembers, 2u, 0) == SPARK_STATUS_SCHEMA_ERROR);
    SparkJsonDocumentDestroy(&document);

    SparkJsonDocumentReset(&document);
    assert(SparkJsonParseText(UnknownJson, strlen(UnknownJson), &document) == SPARK_STATUS_OK);
    root_token = SparkJsonGetRootToken(&document);
    assert(SparkJsonValidateObjectMembersExact(&document, root_token, ShortMembers, 2u) == SPARK_STATUS_SCHEMA_ERROR);
    SparkJsonDocumentDestroy(&document);

    SparkJsonDocumentReset(&document);
    assert(SparkJsonParseText(UnknownJson, strlen(UnknownJson), &document) == SPARK_STATUS_OK);
    root_token = SparkJsonGetRootToken(&document);
    {
        static const char *const KnownMembers[] = {"name", "values", "stale"};
        int32_t unknown_token = -1;
        assert(SparkJsonValidateObjectMembersKnown(&document, root_token, KnownMembers, 3u, &unknown_token) == SPARK_STATUS_OK);
        assert(unknown_token < 0);
        assert(SparkJsonValidateObjectMembersKnown(&document, root_token, ExactMembers, 3u, &unknown_token) == SPARK_STATUS_SCHEMA_ERROR);
        assert(unknown_token >= 0 && SparkJsonStringEquals(&document, unknown_token, "stale"));
        assert(SparkJsonValidateObjectMembersKnown(&document, root_token, ShortMembers, 2u, 0) == SPARK_STATUS_SCHEMA_ERROR);
    }
    SparkJsonDocumentDestroy(&document);

    assert(SparkSha256Bytes("abc", 3u, sha256) == SPARK_STATUS_OK);
    assert(strcmp(sha256, ExpectedAbcSha256) == 0);
    assert(SparkSha256HexIsValid(sha256));

    {
        static const char NulKeyJson[] = "{\"enable_thinking\\u0000injected\":true}";
        static const char NulValJson[] = "{\"msg\":\"Hello\\u0000TAIL\",\"sub\":1e-46,\"zero\":1e-100,\"neg\":-1e-100,\"ovf\":1e39}";
        static const char *const ThinkMembers[] = {"enable_thinking"};
        uint32_t raw_bytes = 0u;
        float fv = -1.0f;
        SparkJsonDocumentReset(&document);
        assert(SparkJsonParseText(NulKeyJson, strlen(NulKeyJson), &document) == SPARK_STATUS_OK);
        root_token = SparkJsonGetRootToken(&document);
        assert(SparkJsonFindObjectMember(&document, root_token, "enable_thinking") < 0);
        assert(SparkJsonValidateObjectMembersExact(&document, root_token, ThinkMembers, 1u) == SPARK_STATUS_SCHEMA_ERROR);
        assert(!SparkJsonStringEquals(&document, 1, "enable_thinking"));
        assert(SparkJsonCopyString(&document, 1, &decoded_text) == SPARK_STATUS_SCHEMA_ERROR);
        SparkJsonDocumentDestroy(&document);

        SparkJsonDocumentReset(&document);
        assert(SparkJsonParseText(NulValJson, strlen(NulValJson), &document) == SPARK_STATUS_OK);
        root_token = SparkJsonGetRootToken(&document);
        name_token = SparkJsonFindObjectMember(&document, root_token, "msg");
        assert(SparkJsonCopyString(&document, name_token, &decoded_text) == SPARK_STATUS_SCHEMA_ERROR);
        assert(SparkJsonCopyStringBytes(&document, name_token, &decoded_text, &raw_bytes) == SPARK_STATUS_OK);
        assert(raw_bytes == 10u && memcmp(decoded_text, "Hello\0TAIL", 10u) == 0);
        free(decoded_text);
        assert(SparkJsonGetFloat(&document, SparkJsonFindObjectMember(&document, root_token, "sub"), &fv) == SPARK_STATUS_OK && fv >= 0.0f);
        assert(SparkJsonGetFloat(&document, SparkJsonFindObjectMember(&document, root_token, "zero"), &fv) == SPARK_STATUS_OK && fv == 0.0f);
        assert(SparkJsonGetFloat(&document, SparkJsonFindObjectMember(&document, root_token, "neg"), &fv) == SPARK_STATUS_OK && fv == -0.0f);
        assert(SparkJsonGetFloat(&document, SparkJsonFindObjectMember(&document, root_token, "ovf"), &fv) == SPARK_STATUS_SCHEMA_ERROR);
        SparkJsonDocumentDestroy(&document);
    }
    return 0;
}

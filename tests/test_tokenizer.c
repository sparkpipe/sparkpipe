#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_tokenizer.h"

#define SPARK_TEST_TOKEN_A 1u
#define SPARK_TEST_TOKEN_B 2u
#define SPARK_TEST_TOKEN_C 3u
#define SPARK_TEST_TOKEN_AB 4u
#define SPARK_TEST_TOKEN_ABC 5u
#define SPARK_TEST_TOKEN_UNKNOWN 6u
#define SPARK_TEST_TOKEN_STOP 7u
#define SPARK_TEST_TOKEN_SPACE 8u
#define SPARK_TEST_TOKEN_X 9u
#define SPARK_TEST_TOKEN_Y 10u
#define SPARK_TEST_TOKEN_Z 11u
#define SPARK_TEST_TOKEN_XY 12u
#define SPARK_TEST_TOKEN_XYZ 13u
#define SPARK_TEST_TOKEN_ROLE 14u
#define SPARK_TEST_TOKEN_ROLE_TEXT "<\357\275\234role\357\275\234>"

static const char *SparkTestTokenizerJsonPath(void)
{
    return "build/test_tokenizer_hf_byte_bpe.json";
}

static void SparkTestTokenizerWriteFixtureJson(void)
{
    FILE *file;

    file = fopen(SparkTestTokenizerJsonPath(), "wb");
    assert(file != 0);
    fprintf(file,
        "{\n"
        "  \"model\": {\n"
        "    \"type\": \"BPE\",\n"
        "    \"unk_token\": \"<unk>\",\n"
        "    \"byte_fallback\": false,\n"
        "    \"vocab\": {\n"
        "      \"a\": %u,\n"
        "      \"b\": %u,\n"
        "      \"c\": %u,\n"
        "      \"ab\": %u,\n"
        "      \"abc\": %u,\n"
        "      \"<unk>\": %u,\n"
        "      \"<|stop|>\": %u,\n"
        "      \"\304\240\": %u,\n"
        "      \"x\": %u,\n"
        "      \"y\": %u,\n"
        "      \"z\": %u,\n"
        "      \"xy\": %u,\n"
        "      \"xyz\": %u\n"
        "    },\n"
        "    \"merges\": [\n"
        "      \"a b\",\n"
        "      \"ab c\",\n"
        "      \"x y\",\n"
        "      \"xy z\"\n"
        "    ]\n"
        "  },\n"
        "  \"pre_tokenizer\": {\n"
        "    \"type\": \"ByteLevel\",\n"
        "    \"add_prefix_space\": false\n"
        "  },\n"
        "  \"added_tokens\": [\n"
        "    {\"id\": %u, \"content\": \"<|stop|>\", \"special\": true},\n"
        "    {\"id\": %u, \"content\": \"" SPARK_TEST_TOKEN_ROLE_TEXT "\", \"special\": false}\n"
        "  ]\n"
        "}\n",
        SPARK_TEST_TOKEN_A,
        SPARK_TEST_TOKEN_B,
        SPARK_TEST_TOKEN_C,
        SPARK_TEST_TOKEN_AB,
        SPARK_TEST_TOKEN_ABC,
        SPARK_TEST_TOKEN_UNKNOWN,
        SPARK_TEST_TOKEN_STOP,
        SPARK_TEST_TOKEN_SPACE,
        SPARK_TEST_TOKEN_X,
        SPARK_TEST_TOKEN_Y,
        SPARK_TEST_TOKEN_Z,
        SPARK_TEST_TOKEN_XY,
        SPARK_TEST_TOKEN_XYZ,
        SPARK_TEST_TOKEN_STOP,
        SPARK_TEST_TOKEN_ROLE);
    assert(fclose(file) == 0);
}

static void SparkTestTokenizerLoadFixture(
    SparkTokenizer *tokenizer)
{
    SparkTokenizerHuggingFaceJsonConfiguration configuration;

    SparkTokenizerReset(tokenizer);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes =
        SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.tokenizer_json_path = SparkTestTokenizerJsonPath();
    assert(SparkTokenizerLoadHuggingFaceJson(tokenizer, &configuration) ==
        SPARK_STATUS_OK);
    assert(tokenizer->vocabulary_count == 13u);
    assert(tokenizer->maximum_token_id == SPARK_TEST_TOKEN_ROLE);
}

static void SparkTestTokenizerEncodesByteBpeAndSpecialTokens(void)
{
    SparkTokenizer tokenizer;
    SparkTokenizerEncoding encoding;
    uint32_t token_ids[16u];
    uint32_t token_index;

    SparkTestTokenizerWriteFixtureJson();
    SparkTestTokenizerLoadFixture(&tokenizer);

    memset(token_ids, 0, sizeof(token_ids));
    SparkTokenizerEncodingReset(&encoding);
    encoding.token_capacity = 16u;
    encoding.token_ids = token_ids;
    assert(SparkTokenizerEncodeUtf8(
        &tokenizer,
        "abc",
        3u,
        0u,
        &encoding) == SPARK_STATUS_OK);
    assert(encoding.token_count == 1u);
    assert(encoding.overflow_token_count == 0u);
    assert(encoding.invalid_segment_count == 0u);
    assert(token_ids[0u] == SPARK_TEST_TOKEN_ABC);

    memset(token_ids, 0, sizeof(token_ids));
    SparkTokenizerEncodingReset(&encoding);
    encoding.token_capacity = 16u;
    encoding.token_ids = token_ids;
    assert(SparkTokenizerEncodeUtf8(
        &tokenizer,
        "a<|stop|>bc",
        11u,
        0u,
        &encoding) == SPARK_STATUS_OK);
    assert(encoding.token_count == 4u);
    assert(token_ids[0u] == SPARK_TEST_TOKEN_A);
    assert(token_ids[1u] == SPARK_TEST_TOKEN_STOP);
    assert(token_ids[2u] == SPARK_TEST_TOKEN_B);
    assert(token_ids[3u] == SPARK_TEST_TOKEN_C);

    memset(token_ids, 0, sizeof(token_ids));
    SparkTokenizerEncodingReset(&encoding);
    encoding.token_capacity = 16u;
    encoding.token_ids = token_ids;
    assert(SparkTokenizerEncodeUtf8(
        &tokenizer,
        "a<|stop|>bc",
        11u,
        SPARK_TOKENIZER_ENCODE_FLAG_DISABLE_SPECIAL_TOKEN_MATCH,
        &encoding) == SPARK_STATUS_OK);
    for (token_index = 0u; token_index < encoding.token_count; ++token_index)
    {
        assert(token_ids[token_index] != SPARK_TEST_TOKEN_STOP);
    }

    memset(token_ids, 0, sizeof(token_ids));
    SparkTokenizerEncodingReset(&encoding);
    encoding.token_capacity = 16u;
    encoding.token_ids = token_ids;
    assert(SparkTokenizerEncodeUtf8(
        &tokenizer,
        "a" SPARK_TEST_TOKEN_ROLE_TEXT "bc",
        (uint32_t)sizeof("a" SPARK_TEST_TOKEN_ROLE_TEXT "bc") - 1u,
        SPARK_TOKENIZER_ENCODE_FLAG_DISABLE_SPECIAL_TOKEN_MATCH,
        &encoding) == SPARK_STATUS_OK);
    assert(encoding.token_count == 4u);
    assert(token_ids[0u] == SPARK_TEST_TOKEN_A);
    assert(token_ids[1u] == SPARK_TEST_TOKEN_ROLE);
    assert(token_ids[2u] == SPARK_TEST_TOKEN_B);
    assert(token_ids[3u] == SPARK_TEST_TOKEN_C);
    assert(SparkTokenizerFindTokenId(
        &tokenizer,
        SPARK_TEST_TOKEN_ROLE_TEXT,
        (uint32_t)sizeof(SPARK_TEST_TOKEN_ROLE_TEXT) - 1u,
        &token_ids[0u]) == SPARK_STATUS_OK);
    assert(token_ids[0u] == SPARK_TEST_TOKEN_ROLE);

    memset(token_ids, 0, sizeof(token_ids));
    SparkTokenizerEncodingReset(&encoding);
    encoding.token_capacity = 16u;
    encoding.token_ids = token_ids;
    assert(SparkTokenizerEncodeUtf8(
        &tokenizer,
        "abc",
        3u,
        SPARK_TOKENIZER_ENCODE_FLAG_ADD_PREFIX_SPACE,
        &encoding) == SPARK_STATUS_OK);
    assert(encoding.token_count == 2u);
    assert(token_ids[0u] == SPARK_TEST_TOKEN_SPACE);
    assert(token_ids[1u] == SPARK_TEST_TOKEN_ABC);

    memset(token_ids, 0, sizeof(token_ids));
    SparkTokenizerEncodingReset(&encoding);
    encoding.token_capacity = 2u;
    encoding.token_ids = token_ids;
    assert(SparkTokenizerEncodeUtf8(
        &tokenizer,
        "a<|stop|>bc",
        11u,
        0u,
        &encoding) == SPARK_STATUS_CAPACITY_EXCEEDED);
    assert(encoding.token_count == 2u);
    assert(encoding.overflow_token_count == 2u);
    assert(token_ids[0u] == SPARK_TEST_TOKEN_A);
    assert(token_ids[1u] == SPARK_TEST_TOKEN_STOP);

    SparkTokenizerDestroy(&tokenizer);
}


static void SparkTestTokenizerDecodesByteLevelTokens(void)
{
    SparkTokenizer tokenizer;
    uint32_t token_ids[4u];
    char text[64u];
    uint32_t text_bytes;

    SparkTestTokenizerLoadFixture(&tokenizer);
    token_ids[0u] = SPARK_TEST_TOKEN_SPACE;
    token_ids[1u] = SPARK_TEST_TOKEN_ABC;
    token_ids[2u] = SPARK_TEST_TOKEN_STOP;
    token_ids[3u] = SPARK_TEST_TOKEN_ROLE;
    assert(SparkTokenizerDecodeTokenIds(
        &tokenizer,
        token_ids,
        4u,
        SPARK_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
        text,
        sizeof(text),
        &text_bytes) == SPARK_STATUS_OK);
    assert(text_bytes == 4u + sizeof(SPARK_TEST_TOKEN_ROLE_TEXT) - 1u);
    assert(strcmp(text, " abc" SPARK_TEST_TOKEN_ROLE_TEXT) == 0);

    assert(SparkTokenizerDecodeTokenIds(
        &tokenizer,
        token_ids,
        2u,
        0u,
        text,
        3u,
        &text_bytes) == SPARK_STATUS_CAPACITY_EXCEEDED);

    SparkTokenizerDestroy(&tokenizer);
}

static void SparkTestTokenizerEncodesBatch(void)
{
    SparkTokenizer tokenizer;
    const char *texts[2u];
    uint32_t text_bytes[2u];
    uint32_t token_ids[8u];
    uint32_t token_counts[2u];
    uint32_t overflow_counts[2u];

    SparkTestTokenizerLoadFixture(&tokenizer);
    memset(token_ids, 0, sizeof(token_ids));
    memset(token_counts, 0, sizeof(token_counts));
    memset(overflow_counts, 0, sizeof(overflow_counts));

    texts[0u] = "abc";
    text_bytes[0u] = 3u;
    texts[1u] = "xyz";
    text_bytes[1u] = 3u;
    assert(SparkTokenizerEncodeBatchUtf8(
        &tokenizer,
        texts,
        text_bytes,
        2u,
        0u,
        token_ids,
        4u,
        token_counts,
        overflow_counts) == SPARK_STATUS_OK);
    assert(token_counts[0u] == 1u);
    assert(token_counts[1u] == 1u);
    assert(overflow_counts[0u] == 0u);
    assert(overflow_counts[1u] == 0u);
    assert(token_ids[0u] == SPARK_TEST_TOKEN_ABC);
    assert(token_ids[4u] == SPARK_TEST_TOKEN_XYZ);

    SparkTokenizerDestroy(&tokenizer);
}


static void SparkTestTokenizerCompiledFileAndConfiguredBatch(void)
{
    SparkTokenizer tokenizer;
    SparkTokenizer loaded_tokenizer;
    SparkTokenizerCompiledFileConfiguration compiled_configuration;
    SparkTokenizerBatchEncodeConfiguration batch_configuration;
    const char *texts[3u];
    uint32_t text_bytes[3u];
    uint32_t token_ids[12u];
    uint32_t token_counts[3u];
    uint32_t overflow_counts[3u];
    uint32_t invalid_counts[3u];
    uint32_t decode_ids[2u];
    uint32_t decoded_bytes;
    char decoded[32u];

    SparkTestTokenizerLoadFixture(&tokenizer);
    SparkTokenizerReset(&loaded_tokenizer);
    memset(&compiled_configuration, 0, sizeof(compiled_configuration));
    compiled_configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    compiled_configuration.descriptor_bytes =
        SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
    compiled_configuration.compiled_tokenizer_path = "build/test_tokenizer.compiled";
    assert(SparkTokenizerSaveCompiledFile(&tokenizer, &compiled_configuration) ==
        SPARK_STATUS_OK);
    assert(SparkTokenizerLoadCompiledFile(&loaded_tokenizer, &compiled_configuration) ==
        SPARK_STATUS_OK);
    assert(loaded_tokenizer.vocabulary_count == 13u);
    assert(loaded_tokenizer.maximum_token_id == SPARK_TEST_TOKEN_ROLE);

    texts[0u] = "abc";
    text_bytes[0u] = 3u;
    texts[1u] = "xyz";
    text_bytes[1u] = 3u;
    texts[2u] = "a" SPARK_TEST_TOKEN_ROLE_TEXT "bc";
    text_bytes[2u] = (uint32_t)sizeof("a" SPARK_TEST_TOKEN_ROLE_TEXT "bc") - 1u;
    memset(token_ids, 0, sizeof(token_ids));
    memset(token_counts, 0, sizeof(token_counts));
    memset(overflow_counts, 0, sizeof(overflow_counts));
    memset(invalid_counts, 0, sizeof(invalid_counts));
    memset(&batch_configuration, 0, sizeof(batch_configuration));
    batch_configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    batch_configuration.descriptor_bytes =
        SPARK_TOKENIZER_BATCH_ENCODE_CONFIGURATION_DESCRIPTOR_BYTES;
    batch_configuration.texts = texts;
    batch_configuration.text_bytes = text_bytes;
    batch_configuration.text_count = 3u;
    batch_configuration.token_ids = token_ids;
    batch_configuration.token_stride = 4u;
    batch_configuration.token_counts = token_counts;
    batch_configuration.overflow_token_counts = overflow_counts;
    batch_configuration.invalid_segment_counts = invalid_counts;
    batch_configuration.worker_count = 2u;
    assert(SparkTokenizerEncodeBatchUtf8Configured(
        &loaded_tokenizer,
        &batch_configuration) == SPARK_STATUS_OK);
    assert(token_counts[0u] == 1u);
    assert(token_counts[1u] == 1u);
    assert(token_counts[2u] == 4u);
    assert(token_ids[0u] == SPARK_TEST_TOKEN_ABC);
    assert(token_ids[4u] == SPARK_TEST_TOKEN_XYZ);
    assert(token_ids[8u] == SPARK_TEST_TOKEN_A);
    assert(token_ids[9u] == SPARK_TEST_TOKEN_ROLE);
    assert(token_ids[10u] == SPARK_TEST_TOKEN_B);
    assert(token_ids[11u] == SPARK_TEST_TOKEN_C);
    assert(invalid_counts[0u] == 0u);
    assert(invalid_counts[1u] == 0u);
    assert(invalid_counts[2u] == 0u);
    decode_ids[0u] = SPARK_TEST_TOKEN_STOP;
    decode_ids[1u] = SPARK_TEST_TOKEN_ROLE;
    assert(SparkTokenizerDecodeTokenIds(
        &loaded_tokenizer,
        decode_ids,
        2u,
        SPARK_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
        decoded,
        sizeof(decoded),
        &decoded_bytes) == SPARK_STATUS_OK);
    assert(decoded_bytes == sizeof(SPARK_TEST_TOKEN_ROLE_TEXT) - 1u);
    assert(strcmp(decoded, SPARK_TEST_TOKEN_ROLE_TEXT) == 0);

    SparkTokenizerDestroy(&loaded_tokenizer);
    SparkTokenizerDestroy(&tokenizer);
}


static const char *SparkTestTokenizerHandWrittenCompiledPath(void)
{
    return "build/test_tokenizer_hand_written.compiled";
}

static void SparkTestTokenizerWriteHandWrittenCompiledFile(
    uint32_t version,
    uint32_t added_token_text_bytes)
{
    static const char special_text[] = "<|stop|>";
    const uint64_t magic = SPARK_TOKENIZER_COMPILED_FILE_MAGIC;
    const uint32_t header[] = {
        SPARK_TOKENIZER_BPE_MODEL_KIND_BYTE_LEVEL,
        0u,
        0u,
        0u,
        0u,
        SPARK_TEST_TOKEN_STOP,
        1u};
    const uint32_t current_flags[] = {0u, 0u, 0u};
    const uint32_t counts[] = {1u, 0u, 1u};
    const uint32_t token_id = SPARK_TEST_TOKEN_STOP;
    const uint32_t text_bytes = (uint32_t)sizeof(special_text) - 1u;
    const uint32_t is_special = 1u;
    FILE *file;

    file = fopen(SparkTestTokenizerHandWrittenCompiledPath(), "wb");
    assert(file != 0);
    assert(fwrite(&magic, sizeof(magic), 1u, file) == 1u);
    assert(fwrite(&version, sizeof(version), 1u, file) == 1u);
    assert(fwrite(header, sizeof(header), 1u, file) == 1u);
    if (version == SPARK_TOKENIZER_COMPILED_FILE_VERSION)
    {
        assert(fwrite(current_flags, sizeof(current_flags), 1u, file) == 1u);
    }
    assert(fwrite(counts, sizeof(counts), 1u, file) == 1u);
    assert(fwrite(&token_id, sizeof(token_id), 1u, file) == 1u);
    assert(fwrite(&text_bytes, sizeof(text_bytes), 1u, file) == 1u);
    assert(fwrite(special_text, text_bytes, 1u, file) == 1u);
    assert(fwrite(&token_id, sizeof(token_id), 1u, file) == 1u);
    if (version == SPARK_TOKENIZER_COMPILED_FILE_VERSION)
    {
        assert(fwrite(&is_special, sizeof(is_special), 1u, file) == 1u);
    }
    assert(fwrite(&added_token_text_bytes, sizeof(added_token_text_bytes), 1u, file) == 1u);
    if (added_token_text_bytes != 0u)
    {
        assert(fwrite(special_text, added_token_text_bytes, 1u, file) == 1u);
    }
    assert(fclose(file) == 0);
}

static void SparkTestTokenizerRefusesOlderCompiledFiles(void)
{
    SparkTokenizer tokenizer;
    SparkTokenizerCompiledFileConfiguration configuration;
    uint32_t version;

    for (version = 1u; version < SPARK_TOKENIZER_COMPILED_FILE_TIKTOKEN_VERSION; ++version)
    {
        SparkTestTokenizerWriteHandWrittenCompiledFile(
            version,
            (uint32_t)sizeof("<|stop|>") - 1u);
        SparkTokenizerReset(&tokenizer);
        memset(&configuration, 0, sizeof(configuration));
        configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
        configuration.descriptor_bytes =
            SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
        configuration.compiled_tokenizer_path = SparkTestTokenizerHandWrittenCompiledPath();
        assert(SparkTokenizerLoadCompiledFile(&tokenizer, &configuration) ==
            SPARK_STATUS_SCHEMA_ERROR);
        SparkTokenizerDestroy(&tokenizer);
    }
}

static void SparkTestTokenizerLoadsHandWrittenCompiledFile(void)
{
    SparkTokenizer tokenizer;
    SparkTokenizerCompiledFileConfiguration configuration;
    uint32_t token_id;
    uint32_t text_bytes;
    char text[16u];

    SparkTestTokenizerWriteHandWrittenCompiledFile(
        SPARK_TOKENIZER_COMPILED_FILE_VERSION,
        (uint32_t)sizeof("<|stop|>") - 1u);
    SparkTokenizerReset(&tokenizer);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes =
        SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.compiled_tokenizer_path = SparkTestTokenizerHandWrittenCompiledPath();
    assert(SparkTokenizerLoadCompiledFile(&tokenizer, &configuration) ==
        SPARK_STATUS_OK);
    assert(tokenizer.special_token_count == 1u);
    assert(tokenizer.special_tokens[0u].is_special == 1u);
    token_id = SPARK_TEST_TOKEN_STOP;
    assert(SparkTokenizerDecodeTokenIds(
        &tokenizer,
        &token_id,
        1u,
        SPARK_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
        text,
        sizeof(text),
        &text_bytes) == SPARK_STATUS_OK);
    assert(text_bytes == 0u);
    assert(strcmp(text, "") == 0);
    SparkTokenizerDestroy(&tokenizer);
}


static void SparkTestTokenizerRejectsEmptyAddedTokens(void)
{
    SparkTokenizer tokenizer;
    SparkTokenizerHuggingFaceJsonConfiguration json_configuration;
    SparkTokenizerCompiledFileConfiguration compiled_configuration;
    FILE *file;

    file = fopen(SparkTestTokenizerJsonPath(), "wb");
    assert(file != 0);
    assert(fputs(
        "{\"model\":{\"type\":\"BPE\",\"unk_token\":\"a\","
        "\"byte_fallback\":false,\"vocab\":{\"a\":1},\"merges\":[]},"
        "\"pre_tokenizer\":{\"type\":\"ByteLevel\"},\"added_tokens\":["
        "{\"id\":2,\"content\":\"\",\"special\":false}]}",
        file) >= 0);
    assert(fclose(file) == 0);
    SparkTokenizerReset(&tokenizer);
    memset(&json_configuration, 0, sizeof(json_configuration));
    json_configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    json_configuration.descriptor_bytes =
        SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    json_configuration.tokenizer_json_path = SparkTestTokenizerJsonPath();
    assert(SparkTokenizerLoadHuggingFaceJson(&tokenizer, &json_configuration) ==
        SPARK_STATUS_SCHEMA_ERROR);
    SparkTestTokenizerWriteHandWrittenCompiledFile(SPARK_TOKENIZER_COMPILED_FILE_VERSION, 0u);
    memset(&compiled_configuration, 0, sizeof(compiled_configuration));
    compiled_configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    compiled_configuration.descriptor_bytes =
        SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
    compiled_configuration.compiled_tokenizer_path =
        SparkTestTokenizerHandWrittenCompiledPath();
    assert(SparkTokenizerLoadCompiledFile(&tokenizer, &compiled_configuration) ==
        SPARK_STATUS_SCHEMA_ERROR);
    SparkTokenizerDestroy(&tokenizer);
}


static const char *SparkTestTokenizerLargeMergeJsonPath(void)
{
    return "build/test_tokenizer_large_merge_hf_byte_bpe.json";
}

static void SparkTestTokenizerWriteLargeMergeFixtureJson(
    uint32_t merge_count)
{
    FILE *file;
    uint32_t merge_index;

    file = fopen(SparkTestTokenizerLargeMergeJsonPath(), "wb");
    assert(file != 0);
    fprintf(file,
        "{\n"
        "  \"model\": {\n"
        "    \"type\": \"BPE\",\n"
        "    \"unk_token\": \"<unk>\",\n"
        "    \"byte_fallback\": false,\n"
        "    \"vocab\": {\n"
        "      \"a\": %u,\n"
        "      \"b\": %u,\n"
        "      \"ab\": %u,\n"
        "      \"<unk>\": %u\n"
        "    },\n"
        "    \"merges\": [\n",
        SPARK_TEST_TOKEN_A,
        SPARK_TEST_TOKEN_B,
        SPARK_TEST_TOKEN_AB,
        SPARK_TEST_TOKEN_UNKNOWN);
    fprintf(file, "      \"a b\"");
    for (merge_index = 1u; merge_index < merge_count; ++merge_index)
    {
        fprintf(file,
            ",\n      \"unused_left_%06u unused_right_%06u\"",
            merge_index,
            merge_index);
    }
    fprintf(file,
        "\n"
        "    ]\n"
        "  },\n"
        "  \"pre_tokenizer\": {\n"
        "    \"type\": \"ByteLevel\",\n"
        "    \"add_prefix_space\": false\n"
        "  }\n"
        "}\n");
    assert(fclose(file) == 0);
}

static void SparkTestTokenizerLoadsLargeMergeArrayWithoutIndexedArrayWalk(void)
{
    SparkTokenizer tokenizer;
    SparkTokenizerHuggingFaceJsonConfiguration configuration;
    SparkTokenizerEncoding encoding;
    uint32_t token_ids[4u];
    uint32_t token_id;

    SparkTestTokenizerWriteLargeMergeFixtureJson(8192u);
    SparkTokenizerReset(&tokenizer);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes =
        SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.tokenizer_json_path = SparkTestTokenizerLargeMergeJsonPath();
    assert(SparkTokenizerLoadHuggingFaceJson(&tokenizer, &configuration) ==
        SPARK_STATUS_OK);
    assert(tokenizer.merge_count == 8192u);
    assert(SparkTokenizerFindTokenId(&tokenizer, "ab", 2u, &token_id) ==
        SPARK_STATUS_OK);
    assert(token_id == SPARK_TEST_TOKEN_AB);

    memset(token_ids, 0, sizeof(token_ids));
    SparkTokenizerEncodingReset(&encoding);
    encoding.token_capacity = 4u;
    encoding.token_ids = token_ids;
    assert(SparkTokenizerEncodeUtf8(
        &tokenizer,
        "ab",
        2u,
        0u,
        &encoding) == SPARK_STATUS_OK);
    assert(encoding.token_count == 1u);
    assert(token_ids[0u] == SPARK_TEST_TOKEN_AB);

    SparkTokenizerDestroy(&tokenizer);
}

static void SparkTestTokenizerWarmCacheSurvivesGrowthAndMatches(void)
{
    static const char base[] =
        "the quick brown fox jumps over the lazy dog and the cat sat on the mat "
        "she said don't and he said can't while they walked to the market today "
        "numbers 123 456 and symbols !!! ... mixed with words words words again";
    SparkTokenizerHuggingFaceJsonConfiguration configuration;
    SparkTokenizer tokenizer;
    SparkTokenizerWorkspace workspace;
    uint32_t sizes[6];
    uint32_t base_bytes = (uint32_t)(sizeof(base) - 1u);
    uint32_t request_index;
    memset(&configuration,0,sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes = sizeof(configuration);
    configuration.tokenizer_json_path = "build/test_tokenizer_large_merge_hf_byte_bpe.json";
    if (SparkTokenizerLoadHuggingFaceJson(&tokenizer,&configuration) != SPARK_STATUS_OK)
        return;
    SparkTokenizerWorkspaceReset(&workspace);
    assert(SparkTokenizerWorkspaceInitialize(&workspace,16u) == SPARK_STATUS_OK);
    sizes[0] = 20u;
    sizes[1] = 20u;
    sizes[2] = base_bytes;
    sizes[3] = 20u;
    sizes[4] = base_bytes;
    sizes[5] = 30u;
    for (request_index = 0u; request_index < 6u; ++request_index)
    {
        SparkTokenizerEncoding warm_encoding;
        SparkTokenizerEncoding cold_encoding;
        uint32_t warm_ids[512];
        uint32_t cold_ids[512];
        uint32_t request_bytes = sizes[request_index];
        uint32_t token_index;
        if (request_bytes > base_bytes)
            request_bytes = base_bytes;
        memset(&warm_encoding,0,sizeof(warm_encoding));
        memset(&cold_encoding,0,sizeof(cold_encoding));
        warm_encoding.abi_version = SPARK_TOKENIZER_ABI_VERSION;
        warm_encoding.descriptor_bytes = sizeof(warm_encoding);
        warm_encoding.token_ids = warm_ids;
        warm_encoding.token_capacity = 512u;
        cold_encoding.abi_version = SPARK_TOKENIZER_ABI_VERSION;
        cold_encoding.descriptor_bytes = sizeof(cold_encoding);
        cold_encoding.token_ids = cold_ids;
        cold_encoding.token_capacity = 512u;
        assert(SparkTokenizerEncodeUtf8WithWorkspace(&tokenizer,base,request_bytes,0u,&workspace,&warm_encoding) == SPARK_STATUS_OK);
        assert(SparkTokenizerEncodeUtf8(&tokenizer,base,request_bytes,0u,&cold_encoding) == SPARK_STATUS_OK);
        assert(warm_encoding.token_count == cold_encoding.token_count);
        for (token_index = 0u; token_index < warm_encoding.token_count; ++token_index)
            assert(warm_ids[token_index] == cold_ids[token_index]);
    }
    SparkTokenizerWorkspaceDestroy(&workspace);
    SparkTokenizerDestroy(&tokenizer);
}

static void SparkTestTokenizerPieceCacheMatchesUncached(void)
{
    static const char corpus[] =
        "the quick brown fox the quick brown fox jumps over the lazy dog "
        "the the the quick quick brown fox jumps jumps over over the lazy lazy "
        "hello world hello world foo bar foo bar baz qux the quick brown fox";
    SparkTokenizerHuggingFaceJsonConfiguration configuration;
    SparkTokenizer tokenizer;
    SparkTokenizerEncoding cached_encoding;
    SparkTokenizerEncoding uncached_encoding;
    uint32_t cached_ids[512];
    uint32_t uncached_ids[512];
    uint32_t corpus_bytes = (uint32_t)(sizeof(corpus) - 1u);
    uint32_t token_index;
    memset(&configuration,0,sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes = sizeof(configuration);
    configuration.tokenizer_json_path = "build/test_tokenizer_large_merge_hf_byte_bpe.json";
    if (SparkTokenizerLoadHuggingFaceJson(&tokenizer,&configuration) != SPARK_STATUS_OK)
        return;
    memset(&cached_encoding,0,sizeof(cached_encoding));
    memset(&uncached_encoding,0,sizeof(uncached_encoding));
    cached_encoding.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    cached_encoding.descriptor_bytes = sizeof(cached_encoding);
    cached_encoding.token_ids = cached_ids;
    cached_encoding.token_capacity = 512u;
    uncached_encoding.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    uncached_encoding.descriptor_bytes = sizeof(uncached_encoding);
    uncached_encoding.token_ids = uncached_ids;
    uncached_encoding.token_capacity = 512u;
    assert(SparkTokenizerEncodeUtf8(&tokenizer,corpus,corpus_bytes,0u,&cached_encoding) == SPARK_STATUS_OK);
    assert(SparkTokenizerEncodeUtf8(&tokenizer,corpus,corpus_bytes,SPARK_TOKENIZER_ENCODE_FLAG_DISABLE_PIECE_CACHE,&uncached_encoding) == SPARK_STATUS_OK);
    assert(cached_encoding.token_count == uncached_encoding.token_count);
    for (token_index = 0u; token_index < cached_encoding.token_count; ++token_index)
        assert(cached_ids[token_index] == uncached_ids[token_index]);
    SparkTokenizerDestroy(&tokenizer);
}

#define SPARK_TEST_QWEN_TOKEN_UNKNOWN 0u
#define SPARK_TEST_QWEN_TOKEN_1 10u
#define SPARK_TEST_QWEN_TOKEN_2 11u
#define SPARK_TEST_QWEN_TOKEN_3 12u
#define SPARK_TEST_QWEN_TOKEN_12 13u
#define SPARK_TEST_QWEN_TOKEN_123 14u
#define SPARK_TEST_QWEN_TOKEN_LBRACKET 20u
#define SPARK_TEST_QWEN_TOKEN_A 21u
#define SPARK_TEST_QWEN_TOKEN_B 22u
#define SPARK_TEST_QWEN_TOKEN_AB 23u
#define SPARK_TEST_QWEN_TOKEN_LBRACKET_AB 24u

static const char *SparkTestQwenTokenizerJsonPath(void)
{
    return "build/test_tokenizer_qwen_byte_bpe.json";
}

static void SparkTestQwenTokenizerWriteFixtureJson(const char *split_pattern_json)
{
    FILE *file;

    file = fopen(SparkTestQwenTokenizerJsonPath(), "wb");
    assert(file != 0);
    fprintf(file,
        "{\n"
        "  \"model\": {\n"
        "    \"type\": \"BPE\",\n"
        "    \"unk_token\": \"<unk>\",\n"
        "    \"byte_fallback\": false,\n"
        "    \"vocab\": {\n"
        "      \"<unk>\": %u,\n"
        "      \"1\": %u,\n"
        "      \"2\": %u,\n"
        "      \"3\": %u,\n"
        "      \"12\": %u,\n"
        "      \"123\": %u,\n"
        "      \"[\": %u,\n"
        "      \"a\": %u,\n"
        "      \"b\": %u,\n"
        "      \"ab\": %u,\n"
        "      \"[ab\": %u\n"
        "    },\n"
        "    \"merges\": [\n"
        "      \"1 2\",\n"
        "      \"12 3\",\n"
        "      \"a b\",\n"
        "      \"[ ab\"\n"
        "    ]\n"
        "  },\n"
        "  \"pre_tokenizer\": {\n"
        "    \"type\": \"Sequence\",\n"
        "    \"pretokenizers\": [\n"
        "      {\"type\": \"Split\", \"pattern\": {\"Regex\": \"%s\"}, \"behavior\": \"Isolated\", \"invert\": false},\n"
        "      {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"trim_offsets\": false, \"use_regex\": false}\n"
        "    ]\n"
        "  },\n"
        "  \"added_tokens\": [\n"
        "  ]\n"
        "}\n",
        SPARK_TEST_QWEN_TOKEN_UNKNOWN,
        SPARK_TEST_QWEN_TOKEN_1,
        SPARK_TEST_QWEN_TOKEN_2,
        SPARK_TEST_QWEN_TOKEN_3,
        SPARK_TEST_QWEN_TOKEN_12,
        SPARK_TEST_QWEN_TOKEN_123,
        SPARK_TEST_QWEN_TOKEN_LBRACKET,
        SPARK_TEST_QWEN_TOKEN_A,
        SPARK_TEST_QWEN_TOKEN_B,
        SPARK_TEST_QWEN_TOKEN_AB,
        SPARK_TEST_QWEN_TOKEN_LBRACKET_AB,
        split_pattern_json);
    assert(fclose(file) == 0);
}

static const char *const g_spark_test_letter_split_patterns[] =
{
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{L}\\\\p{M}]+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{M}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+",
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+",
    "'(?i:[sdmt]|ll|ve|re)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?+\\\\p{L}+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]++[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]|\\\\s+(?!\\\\S)|\\\\s+"
};

static void SparkTestQwenTokenizerPretokenizesWithQwenSemantics(const char *split_pattern_json)
{
    SparkTokenizer tokenizer;
    SparkTokenizerEncoding encoding;
    SparkTokenizerHuggingFaceJsonConfiguration configuration;
    uint32_t token_ids[16u];

    SparkTestQwenTokenizerWriteFixtureJson(split_pattern_json);
    SparkTokenizerReset(&tokenizer);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes =
        SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.tokenizer_json_path = SparkTestQwenTokenizerJsonPath();
    assert(SparkTokenizerLoadHuggingFaceJson(&tokenizer, &configuration) ==
        SPARK_STATUS_OK);

    memset(token_ids, 0, sizeof(token_ids));
    SparkTokenizerEncodingReset(&encoding);
    encoding.token_capacity = 16u;
    encoding.token_ids = token_ids;
    assert(SparkTokenizerEncodeUtf8(&tokenizer, "123", 3u, 0u, &encoding) == SPARK_STATUS_OK);
    assert(encoding.token_count == 3u);
    assert(token_ids[0u] == SPARK_TEST_QWEN_TOKEN_1);
    assert(token_ids[1u] == SPARK_TEST_QWEN_TOKEN_2);
    assert(token_ids[2u] == SPARK_TEST_QWEN_TOKEN_3);

    memset(token_ids, 0, sizeof(token_ids));
    SparkTokenizerEncodingReset(&encoding);
    encoding.token_capacity = 16u;
    encoding.token_ids = token_ids;
    assert(SparkTokenizerEncodeUtf8(&tokenizer, "[ab", 3u, 0u, &encoding) == SPARK_STATUS_OK);
    assert(encoding.token_count == 1u);
    assert(token_ids[0u] == SPARK_TEST_QWEN_TOKEN_LBRACKET_AB);

    {
        static const char quoted[] = "She called it the \xe2\x80\x98" "best\xe2\x80\x99, and it was.";
        static const uint32_t quoted_ends[] = {3u, 10u, 13u, 17u, 21u, 25u, 29u, 33u, 36u, 40u, 41u};
        static const char numeral[] = "Chapter \xe2\x85\xa3 begins";
        static const uint32_t numeral_ends[] = {7u, 8u, 11u, 18u};
        static const char spaced[] = "a\xc2\xa0" "b\xc2\xa0\xc2\xa0" "c";
        static const uint32_t spaced_ends[] = {1u, 4u, 6u, 9u};
        uint32_t ends[16u];
        uint32_t count = 0u;
        assert(SparkTokenizerSplitUtf8(&tokenizer, quoted, (uint32_t)strlen(quoted), ends, 16u, &count) == SPARK_STATUS_OK);
        assert(count == sizeof(quoted_ends) / sizeof(quoted_ends[0]) && memcmp(ends, quoted_ends, sizeof(quoted_ends)) == 0);
        assert(SparkTokenizerSplitUtf8(&tokenizer, numeral, (uint32_t)strlen(numeral), ends, 16u, &count) == SPARK_STATUS_OK);
        assert(count == sizeof(numeral_ends) / sizeof(numeral_ends[0]) && memcmp(ends, numeral_ends, sizeof(numeral_ends)) == 0);
        assert(SparkTokenizerSplitUtf8(&tokenizer, spaced, (uint32_t)strlen(spaced), ends, 16u, &count) == SPARK_STATUS_OK);
        assert(count == sizeof(spaced_ends) / sizeof(spaced_ends[0]) && memcmp(ends, spaced_ends, sizeof(spaced_ends)) == 0);
        assert(SparkTokenizerSplitUtf8(&tokenizer, quoted, (uint32_t)strlen(quoted), ends, 4u, &count) == SPARK_STATUS_CAPACITY_EXCEEDED);
        assert(SparkTokenizerSplitUtf8(&tokenizer, "ab\xe2\x80", 4u, ends, 16u, &count) == SPARK_STATUS_PARSE_ERROR);
    }

    SparkTokenizerDestroy(&tokenizer);
}

static const char *SparkTestMetaspaceTokenizerJsonPath(void)
{
    return "build/test_tokenizer_hf_metaspace_bpe.json";
}

static void SparkTestMetaspaceTokenizerWriteFixtureJson(void)
{
    FILE *file;

    file = fopen(SparkTestMetaspaceTokenizerJsonPath(), "wb");
    assert(file != 0);
    fprintf(file,
        "{\"normalizer\":{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"\342\226\201\"},"
        "\"pre_tokenizer\":{\"type\":\"Split\",\"pattern\":{\"String\":\" \"},\"behavior\":\"MergedWithPrevious\",\"invert\":false},"
        "\"added_tokens\":[{\"id\":11,\"content\":\"<s>\",\"special\":true}],"
        "\"model\":{\"type\":\"BPE\",\"unk_token\":\"<unk>\",\"byte_fallback\":true,"
        "\"vocab\":{\"<unk>\":0,\"<0x0A>\":1,\"<0xC3>\":2,\"<0xA9>\":3,\"\342\226\201\":4,\"a\":5,\"b\":6,"
        "\"\342\226\201a\":7,\"ab\":8,\"\342\226\201ab\":9,\"\342\226\201\342\226\201\":10,\"<s>\":11},"
        "\"merges\":[[\"\342\226\201\",\"a\"],[\"a\",\"b\"],[\"\342\226\201a\",\"b\"],[\"\342\226\201\",\"\342\226\201\"]]}}\n");
    assert(fclose(file) == 0);
}

static void SparkTestMetaspaceTokenizerExpect(const SparkTokenizer *tokenizer, const char *text, const uint32_t *expected, uint32_t expected_count)
{
    SparkTokenizerEncoding encoding;
    uint32_t token_ids[16u];
    char decoded[64u];
    uint32_t decoded_bytes;
    uint32_t index;

    memset(token_ids, 0, sizeof(token_ids));
    SparkTokenizerEncodingReset(&encoding);
    encoding.token_capacity = 16u;
    encoding.token_ids = token_ids;
    assert(SparkTokenizerEncodeUtf8(tokenizer, text, (uint32_t)strlen(text), 0u, &encoding) == SPARK_STATUS_OK);
    assert(encoding.token_count == expected_count);
    for (index = 0u; index < expected_count; ++index)
    {
        assert(token_ids[index] == expected[index]);
    }
    assert(SparkTokenizerDecodeTokenIds(tokenizer, token_ids, encoding.token_count, 0u, decoded, sizeof(decoded), &decoded_bytes) == SPARK_STATUS_OK);
    assert(decoded_bytes == strlen(text));
    assert(memcmp(decoded, text, decoded_bytes) == 0);
}

static void SparkTestMetaspaceTokenizerEncodesAndDecodes(void)
{
    SparkTokenizer tokenizer;
    SparkTokenizer loaded_tokenizer;
    SparkTokenizerHuggingFaceJsonConfiguration configuration;
    SparkTokenizerCompiledFileConfiguration compiled_configuration;
    static const uint32_t merged_with_fallback[] = {9u, 1u, 2u, 3u};
    static const uint32_t leading_spaces[] = {4u, 7u};
    static const uint32_t special_then_word[] = {11u, 8u};

    SparkTestMetaspaceTokenizerWriteFixtureJson();
    SparkTokenizerReset(&tokenizer);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.tokenizer_json_path = SparkTestMetaspaceTokenizerJsonPath();
    assert(SparkTokenizerLoadHuggingFaceJson(&tokenizer, &configuration) == SPARK_STATUS_OK);
    assert(tokenizer.model_kind == SPARK_TOKENIZER_BPE_MODEL_KIND_METASPACE);
    SparkTestMetaspaceTokenizerExpect(&tokenizer, " ab\n\303\251", merged_with_fallback, 4u);
    SparkTestMetaspaceTokenizerExpect(&tokenizer, "  a", leading_spaces, 2u);
    SparkTestMetaspaceTokenizerExpect(&tokenizer, "<s>ab", special_then_word, 2u);
    SparkTokenizerReset(&loaded_tokenizer);
    memset(&compiled_configuration, 0, sizeof(compiled_configuration));
    compiled_configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    compiled_configuration.descriptor_bytes = SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
    compiled_configuration.compiled_tokenizer_path = "build/test_tokenizer_metaspace.compiled";
    assert(SparkTokenizerSaveCompiledFile(&tokenizer, &compiled_configuration) == SPARK_STATUS_OK);
    assert(SparkTokenizerLoadCompiledFile(&loaded_tokenizer, &compiled_configuration) == SPARK_STATUS_OK);
    assert(loaded_tokenizer.model_kind == SPARK_TOKENIZER_BPE_MODEL_KIND_METASPACE);
    SparkTestMetaspaceTokenizerExpect(&loaded_tokenizer, " ab\n\303\251", merged_with_fallback, 4u);
    SparkTokenizerDestroy(&loaded_tokenizer);
    SparkTokenizerDestroy(&tokenizer);
}

static void SparkTestTokenizerWriteNfcFixtureJson(const char *path, const char *normalizer_json)
{
    FILE *file = fopen(path, "wb");
    assert(file != 0);
    fprintf(file,
        "{\n"
        "  \"normalizer\": %s,\n"
        "  \"model\": {\"type\": \"BPE\", \"byte_fallback\": false,\n"
        "    \"vocab\": {\"c\": 1, \"a\": 2, \"f\": 3, \"e\": 4, \"\\u00c3\": 5, \"\\u00a9\": 6, \"\\u00c3\\u00a9\": 7, \"\\u00cc\": 8, \"\\u0123\": 9},\n"
        "    \"merges\": [\"\\u00c3 \\u00a9\"]},\n"
        "  \"pre_tokenizer\": {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"trim_offsets\": false, \"use_regex\": false},\n"
        "  \"added_tokens\": []\n"
        "}\n",
        normalizer_json);
    assert(fclose(file) == 0);
}

static void SparkTestCompiledRoundTripEncodes(
    const SparkTokenizer *source,
    const char *path,
    const char *text,
    const uint32_t *expected,
    uint32_t expected_count)
{
    SparkTokenizer loaded;
    SparkTokenizerCompiledFileConfiguration compiled;
    SparkTokenizerEncoding source_encoding;
    SparkTokenizerEncoding loaded_encoding;
    uint32_t source_ids[16u];
    uint32_t loaded_ids[16u];
    uint32_t text_bytes = (uint32_t)strlen(text);
    memset(&compiled, 0, sizeof(compiled));
    compiled.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    compiled.descriptor_bytes = SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
    compiled.compiled_tokenizer_path = path;
    assert(SparkTokenizerSaveCompiledFile(source, &compiled) == SPARK_STATUS_OK);
    SparkTokenizerReset(&loaded);
    assert(SparkTokenizerLoadCompiledFile(&loaded, &compiled) == SPARK_STATUS_OK);
    assert(loaded.ignore_merges == source->ignore_merges);
    assert(loaded.rank_ordered_merges == source->rank_ordered_merges);
    assert(loaded.normalizer_nfc == source->normalizer_nfc);
    assert(loaded.byte_level_use_regex == source->byte_level_use_regex);
    SparkTokenizerEncodingReset(&source_encoding);
    source_encoding.token_capacity = 16u;
    source_encoding.token_ids = source_ids;
    SparkTokenizerEncodingReset(&loaded_encoding);
    loaded_encoding.token_capacity = 16u;
    loaded_encoding.token_ids = loaded_ids;
    assert(SparkTokenizerEncodeUtf8(source, text, text_bytes, 0u, &source_encoding) == SPARK_STATUS_OK);
    assert(SparkTokenizerEncodeUtf8(&loaded, text, text_bytes, 0u, &loaded_encoding) == SPARK_STATUS_OK);
    assert(source_encoding.token_count == expected_count);
    assert(loaded_encoding.token_count == expected_count);
    assert(memcmp(source_ids, expected, expected_count * sizeof(uint32_t)) == 0);
    assert(memcmp(loaded_ids, expected, expected_count * sizeof(uint32_t)) == 0);
    SparkTokenizerDestroy(&loaded);
}

static void SparkTestCompiledFileCarriesEncodingFlags(void)
{
    static const uint32_t whole_word[1] = {5u};
    static const uint32_t ranked[1] = {257u};
    SparkTokenizer tokenizer;
    SparkTokenizerHuggingFaceJsonConfiguration json_configuration;
    SparkTokenizerTiktokenRanksConfiguration ranks_configuration;
    FILE *file;
    uint32_t byte_value;
    file = fopen("build/test_tokenizer_ignore_merges.json", "wb");
    assert(file != 0);
    assert(fputs(
        "{\"model\":{\"type\":\"BPE\",\"byte_fallback\":false,\"ignore_merges\":true,"
        "\"vocab\":{\"a\":1,\"b\":2,\"c\":3,\"ab\":4,\"abc\":5},\"merges\":[\"a b\"]},"
        "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false},"
        "\"added_tokens\":[]}",
        file) >= 0);
    assert(fclose(file) == 0);
    SparkTokenizerReset(&tokenizer);
    memset(&json_configuration, 0, sizeof(json_configuration));
    json_configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    json_configuration.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    json_configuration.tokenizer_json_path = "build/test_tokenizer_ignore_merges.json";
    assert(SparkTokenizerLoadHuggingFaceJson(&tokenizer, &json_configuration) == SPARK_STATUS_OK);
    assert(tokenizer.ignore_merges == 1u);
    SparkTestCompiledRoundTripEncodes(&tokenizer, "build/test_tokenizer_ignore_merges.bin", "abc", whole_word, 1u);
    SparkTokenizerDestroy(&tokenizer);

    file = fopen("build/test_tokenizer_ranks.tiktoken", "wb");
    assert(file != 0);
    for (byte_value = 0u; byte_value < 256u; ++byte_value)
    {
        static const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        unsigned char value = (unsigned char)byte_value;
        assert(fprintf(file, "%c%c==",
            alphabet[value >> 2u],
            alphabet[(value & 3u) << 4u]) > 0);
        assert(fprintf(file, " %u\n", byte_value) > 0);
    }
    assert(fputs("YWI= 256\nYWJj 257\n", file) >= 0);
    assert(fclose(file) == 0);
    SparkTokenizerReset(&tokenizer);
    memset(&ranks_configuration, 0, sizeof(ranks_configuration));
    ranks_configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    ranks_configuration.descriptor_bytes = SPARK_TOKENIZER_TIKTOKEN_RANKS_CONFIGURATION_DESCRIPTOR_BYTES;
    ranks_configuration.ranks_path = "build/test_tokenizer_ranks.tiktoken";
    assert(SparkTokenizerLoadTiktokenRanks(&tokenizer, &ranks_configuration) == SPARK_STATUS_OK);
    assert(tokenizer.rank_ordered_merges == 1u);
    SparkTestCompiledRoundTripEncodes(&tokenizer, "build/test_tokenizer_ranks.bin", "abc", ranked, 1u);
    SparkTokenizerDestroy(&tokenizer);
}

static void SparkTestWriteBase64(FILE *file, const uint8_t *bytes, uint32_t count)
{
    static const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    uint32_t index;
    for (index = 0u; index < count; index += 3u)
    {
        uint32_t group = (uint32_t)bytes[index] << 16u;
        if (index + 1u < count)
        {
            group |= (uint32_t)bytes[index + 1u] << 8u;
        }
        if (index + 2u < count)
        {
            group |= (uint32_t)bytes[index + 2u];
        }
        assert(fputc(alphabet[(group >> 18u) & 63u], file) != EOF);
        assert(fputc(alphabet[(group >> 12u) & 63u], file) != EOF);
        assert(fputc(index + 1u < count ? alphabet[(group >> 6u) & 63u] : '=', file) != EOF);
        assert(fputc(index + 2u < count ? alphabet[group & 63u] : '=', file) != EOF);
    }
}

static void SparkTestTiktokenMergesPastInlineKey(void)
{
    static const uint32_t whole_run[1] = {263u};
    uint8_t spaces[256u];
    char text[257u];
    SparkTokenizer tokenizer;
    SparkTokenizerTiktokenRanksConfiguration ranks_configuration;
    FILE *file;
    uint32_t byte_value;
    uint32_t run;
    memset(spaces, ' ', sizeof(spaces));
    memset(text, ' ', 256u);
    text[256u] = '\0';
    file = fopen("build/test_tokenizer_long_merge.tiktoken", "wb");
    assert(file != 0);
    for (byte_value = 0u; byte_value < 256u; ++byte_value)
    {
        uint8_t value = (uint8_t)byte_value;
        SparkTestWriteBase64(file, &value, 1u);
        assert(fprintf(file, " %u\n", byte_value) > 0);
    }
    for (run = 2u; run <= 256u; run *= 2u)
    {
        SparkTestWriteBase64(file, spaces, run);
        assert(fprintf(file, " %u\n", 255u + (uint32_t)__builtin_ctz(run)) > 0);
    }
    assert(fclose(file) == 0);
    SparkTokenizerReset(&tokenizer);
    memset(&ranks_configuration, 0, sizeof(ranks_configuration));
    ranks_configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    ranks_configuration.descriptor_bytes = SPARK_TOKENIZER_TIKTOKEN_RANKS_CONFIGURATION_DESCRIPTOR_BYTES;
    ranks_configuration.ranks_path = "build/test_tokenizer_long_merge.tiktoken";
    assert(SparkTokenizerLoadTiktokenRanks(&tokenizer, &ranks_configuration) == SPARK_STATUS_OK);
    assert(tokenizer.token_text_bytes_by_id[262u] + tokenizer.token_text_bytes_by_id[262u] > SPARK_TOKENIZER_MAX_MERGE_KEY_INLINE_BYTES);
    SparkTestCompiledRoundTripEncodes(&tokenizer, "build/test_tokenizer_long_merge.bin", text, whole_run, 1u);
    SparkTokenizerDestroy(&tokenizer);
}

static void SparkTestPatchCompiledWord(const char *source, const char *target, long offset, uint32_t value)
{
    FILE *input = fopen(source, "rb");
    FILE *output = fopen(target, "wb");
    int character;
    long position = 0;
    assert(input != 0 && output != 0);
    while ((character = fgetc(input)) != EOF)
    {
        if (position >= offset && position < offset + 4)
            character = (int)((value >> (8u * (uint32_t)(position - offset))) & 0xffu);
        assert(fputc(character, output) != EOF);
        position++;
    }
    assert(fclose(input) == 0 && fclose(output) == 0);
}

static uint32_t SparkTestCompiledWord(const char *path, long offset)
{
    FILE *input = fopen(path, "rb");
    uint8_t bytes[4];
    assert(input != 0 && fseek(input, offset, SEEK_SET) == 0 && fread(bytes, 1u, 4u, input) == 4u && fclose(input) == 0);
    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8u) | ((uint32_t)bytes[2] << 16u) | ((uint32_t)bytes[3] << 24u);
}

static void SparkTestCompiledFileRefusesIdsPastMaximum(void)
{
    const char *good = "build/test_tokenizer_long_merge.bin";
    const char *bad = "build/test_tokenizer_bad_ids.bin";
    const long maximum_offset = 8 + 4 * 6;
    SparkTokenizerCompiledFileConfiguration compiled;
    SparkTokenizer loaded;
    uint32_t maximum,version;
    long first_entry;
    version = SparkTestCompiledWord(good, 8);
    maximum = SparkTestCompiledWord(good, maximum_offset);
    first_entry = maximum_offset + 4 + 4 + (version == SPARK_TOKENIZER_COMPILED_FILE_VERSION ? 12 : 0) + 12;
    assert(maximum == 263u && SparkTestCompiledWord(good, first_entry) <= maximum);
    memset(&compiled, 0, sizeof(compiled));
    compiled.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    compiled.descriptor_bytes = SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
    compiled.compiled_tokenizer_path = bad;
    SparkTestPatchCompiledWord(good, bad, maximum_offset, 0xffffffffu);
    SparkTokenizerReset(&loaded);
    assert(SparkTokenizerLoadCompiledFile(&loaded, &compiled) == SPARK_STATUS_SCHEMA_ERROR);
    SparkTestPatchCompiledWord(good, bad, first_entry, maximum + 1u);
    SparkTokenizerReset(&loaded);
    assert(SparkTokenizerLoadCompiledFile(&loaded, &compiled) == SPARK_STATUS_SCHEMA_ERROR);
    compiled.compiled_tokenizer_path = good;
    SparkTokenizerReset(&loaded);
    assert(SparkTokenizerLoadCompiledFile(&loaded, &compiled) == SPARK_STATUS_OK);
    SparkTokenizerDestroy(&loaded);
    (void)remove(bad);
    printf("PASS a compiled tokenizer whose maximum id is past the cap or whose vocabulary names an id past its maximum is refused\n");
}

static void SparkTestTokenizerNfcNormalizerComposesBeforeBpe(void)
{
    static const char *const normalizers[2] = {"{\"type\": \"NFC\"}", "null"};
    static const uint32_t expected[2][6] = {{1u, 2u, 3u, 7u}, {1u, 2u, 3u, 4u, 8u, 9u}};
    static const uint32_t expected_count[2] = {4u, 6u};
    for (uint32_t variant = 0u; variant < 2u; ++variant)
    {
        SparkTokenizer tokenizer;
        SparkTokenizerEncoding encoding;
        SparkTokenizerHuggingFaceJsonConfiguration configuration;
        SparkTokenizerCompiledFileConfiguration compiled;
        uint32_t token_ids[16u];
        SparkTestTokenizerWriteNfcFixtureJson("build/test_tokenizer_nfc.json", normalizers[variant]);
        SparkTokenizerReset(&tokenizer);
        memset(&configuration, 0, sizeof(configuration));
        configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
        configuration.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
        configuration.tokenizer_json_path = "build/test_tokenizer_nfc.json";
        assert(SparkTokenizerLoadHuggingFaceJson(&tokenizer, &configuration) == SPARK_STATUS_OK);
        assert(tokenizer.normalizer_nfc == (variant == 0u ? 1u : 0u));
        memset(token_ids, 0, sizeof(token_ids));
        SparkTokenizerEncodingReset(&encoding);
        encoding.token_capacity = 16u;
        encoding.token_ids = token_ids;
        assert(SparkTokenizerEncodeUtf8(&tokenizer, "cafe\xcc\x81", 6u, 0u, &encoding) == SPARK_STATUS_OK);
        assert(encoding.token_count == expected_count[variant]);
        assert(memcmp(token_ids, expected[variant], expected_count[variant] * sizeof(uint32_t)) == 0);
        if (variant == 0u)
        {
            SparkTokenizerEncodingReset(&encoding);
            encoding.token_capacity = 16u;
            encoding.token_ids = token_ids;
            assert(SparkTokenizerEncodeUtf8(&tokenizer, "caf\xff", 4u, 0u, &encoding) == SPARK_STATUS_PARSE_ERROR);
            memset(&compiled, 0, sizeof(compiled));
            compiled.abi_version = SPARK_TOKENIZER_ABI_VERSION;
            compiled.descriptor_bytes = SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
            compiled.compiled_tokenizer_path = "build/test_tokenizer_nfc.bin";
            assert(SparkTokenizerSaveCompiledFile(&tokenizer, &compiled) == SPARK_STATUS_OK);
            SparkTestCompiledRoundTripEncodes(&tokenizer, "build/test_tokenizer_nfc.bin", "cafe\xcc\x81", expected[0], expected_count[0]);
            SparkTestCompiledRoundTripEncodes(&tokenizer, "build/test_tokenizer_nfc.bin", "caf\xc3\xa9", expected[0], expected_count[0]);
        }
        SparkTokenizerDestroy(&tokenizer);
    }
}


static const char *SparkTestDigitIdeographTokenizerJsonPath(void)
{
    return "build/test_tokenizer_digit_ideograph_bpe.json";
}

static void SparkTestDigitIdeographEncode(
    const SparkTokenizer *tokenizer,
    const char *text,
    const uint32_t *expected,
    uint32_t expected_count)
{
    SparkTokenizerEncoding encoding;
    uint32_t token_ids[16u];
    uint32_t index;
    memset(token_ids, 0, sizeof(token_ids));
    SparkTokenizerEncodingReset(&encoding);
    encoding.token_capacity = 16u;
    encoding.token_ids = token_ids;
    assert(SparkTokenizerEncodeUtf8(tokenizer, text, (uint32_t)strlen(text), 0u, &encoding) == SPARK_STATUS_OK);
    assert(encoding.token_count == expected_count);
    for (index = 0u; index < expected_count; index++)
    {
        assert(token_ids[index] == expected[index]);
    }
}

static void SparkTestDigitIdeographSequencePretokenizes(void)
{
    static const uint32_t digits[] = {6u, 4u};
    static const uint32_t spaces[] = {8u, 10u, 11u};
    SparkTokenizer tokenizer;
    SparkTokenizerHuggingFaceJsonConfiguration configuration;
    FILE *file;
    file = fopen(SparkTestDigitIdeographTokenizerJsonPath(), "wb");
    assert(file != 0);
    assert(fputs("{\"model\": {\"type\": \"BPE\", \"unk_token\": \"<unk>\", \"byte_fallback\": false, \"vocab\": {\"<unk>\": 0, \"1\": 1, \"2\": 2, \"3\": 3, \"4\": 4, \"12\": 5, \"123\": 6, \"34\": 7, \"a\": 8, \"b\": 9, \"Ġ\": 10, \"Ġb\": 11, \"ĠĠ\": 12}, \"merges\": [\"3 4\", \"1 2\", \"12 3\", \"Ġ Ġ\", \"Ġ b\"]}, \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": [{\"type\": \"Split\", \"pattern\": {\"Regex\": \"\\\\p{N}{1,3}\"}, \"behavior\": \"Isolated\", \"invert\": false}, {\"type\": \"Split\", \"pattern\": {\"Regex\": \"[一-龥぀-ゟ゠-ヿ]+\"}, \"behavior\": \"Isolated\", \"invert\": false}, {\"type\": \"Split\", \"pattern\": {\"Regex\": \"[!\\\"#$%&'()*+,\\\\-./:;<=>?@\\\\[\\\\\\\\\\\\]^_`{|}~][A-Za-z]+|[^\\r\\n\\\\p{L}\\\\p{P}\\\\p{S}]?[\\\\p{L}\\\\p{M}]+| ?[\\\\p{P}\\\\p{S}]+[\\r\\n]*|\\\\s*[\\r\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"}, \"behavior\": \"Isolated\", \"invert\": false}, {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"trim_offsets\": true, \"use_regex\": false}]}, \"added_tokens\": []}", file) >= 0);
    assert(fclose(file) == 0);
    SparkTokenizerReset(&tokenizer);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.tokenizer_json_path = SparkTestDigitIdeographTokenizerJsonPath();
    assert(SparkTokenizerLoadHuggingFaceJson(&tokenizer, &configuration) == SPARK_STATUS_OK);
    SparkTestDigitIdeographEncode(&tokenizer, "1234", digits, 2u);
    SparkTestDigitIdeographEncode(&tokenizer, "a  b", spaces, 3u);
    SparkTokenizerDestroy(&tokenizer);
}

static void SparkTestNewlineRunSequencePretokenizes(void)
{
    static const uint32_t punctuation_then_newlines[] = {0u, 2u, 4u, 1u};
    static const uint32_t newline_then_letter[] = {0u, 3u, 1u};
    SparkTokenizer tokenizer;
    SparkTokenizerHuggingFaceJsonConfiguration configuration;
    FILE *file = fopen("build/test_tokenizer_newline_run_bpe.json", "wb");
    assert(file != 0);
    assert(fputs("{\"model\": {\"type\": \"BPE\", \"unk_token\": \"<unk>\", \"byte_fallback\": false, \"vocab\": {\"<unk>\": 7, \"a\": 0, \"b\": 1, \".\": 2, \"\304\212\": 3, \"\304\212\304\212\": 4, \".\304\212\": 5, \".\304\212\304\212\": 6}, \"merges\": [\". \304\212\", \".\304\212 \304\212\", \"\304\212 \304\212\"]}, "
        "\"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": [{\"type\": \"Split\", \"pattern\": {\"Regex\": \"(?:\\\\r?\\\\n)+(?!\\\\r?\\\\n)\"}, \"behavior\": \"MergedWithNext\", \"invert\": false}, "
        "{\"type\": \"Split\", \"pattern\": {\"Regex\": \"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"}, \"behavior\": \"Isolated\", \"invert\": false}, "
        "{\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"trim_offsets\": true, \"use_regex\": false}]}, \"added_tokens\": []}", file) >= 0);
    assert(fclose(file) == 0);
    SparkTokenizerReset(&tokenizer);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.tokenizer_json_path = "build/test_tokenizer_newline_run_bpe.json";
    assert(SparkTokenizerLoadHuggingFaceJson(&tokenizer, &configuration) == SPARK_STATUS_OK);
    SparkTestDigitIdeographEncode(&tokenizer, "a.\n\nb", punctuation_then_newlines, 4u);
    SparkTestDigitIdeographEncode(&tokenizer, "a\nb", newline_then_letter, 3u);
    SparkTokenizerDestroy(&tokenizer);
    printf("PASS a leading newline-run split merged with the next piece keeps punctuation and newline runs apart\n");
}

static SparkStatus SparkTestShapeLoad(const char *normalizer, const char *pre_tokenizer)
{
    SparkTokenizer tokenizer;
    SparkTokenizerHuggingFaceJsonConfiguration configuration;
    SparkStatus status;
    FILE *file = fopen("build/test_tokenizer_shape.json", "wb");
    assert(file != 0);
    fprintf(file,
        "{\"normalizer\":%s,\"pre_tokenizer\":%s,\"added_tokens\":[],"
        "\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"b\":1,\"\304\240\":2},\"merges\":[]}}\n",
        normalizer, pre_tokenizer);
    assert(fclose(file) == 0);
    SparkTokenizerReset(&tokenizer);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.tokenizer_json_path = "build/test_tokenizer_shape.json";
    status = SparkTokenizerLoadHuggingFaceJson(&tokenizer, &configuration);
    if (status == SPARK_STATUS_OK)
    {
        SparkTokenizerDestroy(&tokenizer);
    }
    return status;
}

static void SparkTestTokenizerRefusesUnimplementedShapes(void)
{
    static const char letters_split[] =
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"},\"behavior\":\"%s\",\"invert\":false}";
    char split[1024],sequence[1400];
    assert(SparkTestShapeLoad("null", "null") == SPARK_STATUS_OK);
    assert(SparkTestShapeLoad("{\"type\":\"NFC\"}", "{\"type\":\"ByteLevel\",\"use_regex\":true}") == SPARK_STATUS_OK);
    (void)snprintf(split, sizeof(split), letters_split, "Isolated");
    assert(SparkTestShapeLoad("null", split) == SPARK_STATUS_OK);
    (void)snprintf(sequence, sizeof(sequence), "{\"type\":\"Sequence\",\"pretokenizers\":[%s,{\"type\":\"ByteLevel\",\"use_regex\":false}]}", split);
    assert(SparkTestShapeLoad("null", sequence) == SPARK_STATUS_OK);
    (void)snprintf(sequence, sizeof(sequence), "{\"type\":\"Sequence\",\"pretokenizers\":[%s,{\"type\":\"ByteLevel\",\"use_regex\":true}]}", split);
    assert(SparkTestShapeLoad("null", sequence) == SPARK_STATUS_PARSE_ERROR);
    (void)snprintf(split, sizeof(split), letters_split, "Removed");
    assert(SparkTestShapeLoad("null", split) == SPARK_STATUS_PARSE_ERROR);
    assert(SparkTestShapeLoad("null", "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\n?\\\\p{L}+\"},\"behavior\":\"Isolated\",\"invert\":false}") == SPARK_STATUS_PARSE_ERROR);
    assert(SparkTestShapeLoad("null", "{\"type\":\"Whitespace\"}") == SPARK_STATUS_PARSE_ERROR);
    assert(SparkTestShapeLoad("{\"type\":\"Strip\",\"strip_left\":true,\"strip_right\":true}", "null") == SPARK_STATUS_PARSE_ERROR);
    assert(SparkTestShapeLoad("{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"NFKC\"},{\"type\":\"Lowercase\"}]}", "null") == SPARK_STATUS_PARSE_ERROR);
    assert(SparkTestShapeLoad("{\"type\":\"Replace\",\"pattern\":{\"String\":\"a\"},\"content\":\"b\"}", "null") == SPARK_STATUS_PARSE_ERROR);
    printf("PASS tokenizer refuses pre-tokenizers and normalizers it does not implement\n");
}

static void SparkTestTokenizerRefusesPrefixSpaceAfterSplits(void)
{
    static const char letters[] =
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"},\"behavior\":\"Isolated\",\"invert\":false}";
    static const char newline[] =
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"(?:\\\\r?\\\\n)+(?!\\\\r?\\\\n)\"},\"behavior\":\"MergedWithNext\",\"invert\":false}";
    static const char digit_ideograph[] =
        "{\"type\": \"Split\", \"pattern\": {\"Regex\": \"\\\\p{N}{1,3}\"}, \"behavior\": \"Isolated\", \"invert\": false}, {\"type\": \"Split\", \"pattern\": {\"Regex\": \"[一-龥぀-ゟ゠-ヿ]+\"}, \"behavior\": \"Isolated\", \"invert\": false}, {\"type\": \"Split\", \"pattern\": {\"Regex\": \"[!\\\"#$%&'()*+,\\\\-./:;<=>?@\\\\[\\\\\\\\\\\\]^_`{|}~][A-Za-z]+|[^\\r\\n\\\\p{L}\\\\p{P}\\\\p{S}]?[\\\\p{L}\\\\p{M}]+| ?[\\\\p{P}\\\\p{S}]+[\\r\\n]*|\\\\s*[\\r\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"}, \"behavior\": \"Isolated\", \"invert\": false}";
    static const char *const byte_level[3] =
    {
        "{\"type\":\"ByteLevel\",\"use_regex\":false}",
        "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false}",
        "{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"use_regex\":false}"
    };
    char sequence[4096];
    uint32_t index;
    for (index = 0u; index < 3u; index++)
    {
        const SparkStatus expected = index < 2u ? SPARK_STATUS_OK : SPARK_STATUS_PARSE_ERROR;
        (void)snprintf(sequence, sizeof(sequence), "{\"type\":\"Sequence\",\"pretokenizers\":[%s,%s]}", letters, byte_level[index]);
        assert(SparkTestShapeLoad("null", sequence) == expected);
        (void)snprintf(sequence, sizeof(sequence), "{\"type\":\"Sequence\",\"pretokenizers\":[%s,%s,%s]}", newline, letters, byte_level[index]);
        assert(SparkTestShapeLoad("null", sequence) == expected);
        (void)snprintf(sequence, sizeof(sequence), "{\"type\":\"Sequence\",\"pretokenizers\":[%s,%s]}", digit_ideograph, byte_level[index]);
        assert(SparkTestShapeLoad("null", sequence) == expected);
    }
    printf("PASS tokenizer refuses a ByteLevel add_prefix_space after a split (it would prefix every piece)\n");
}

static void SparkTestCasedSingleDigitAndInvertedRemovedSplit(void)
{
    static const uint32_t single_digits[] = {1u, 2u, 3u, 4u};
    static const uint32_t split_contraction[] = {5u, 6u};
    static const uint32_t grouped_digits[] = {7u, 4u};
    static const uint32_t kept_contraction[] = {8u};
    SparkTokenizer tokenizer;
    SparkTokenizerHuggingFaceJsonConfiguration configuration;
    SparkTokenizerCompiledFileConfiguration compiled;
    FILE *file = fopen("build/test_tokenizer_cased_single_digit.json", "wb");
    assert(file != 0);
    assert(fputs(
        "{\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+|"
        "[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*|"
        "\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n/]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"},\"behavior\":\"Isolated\",\"invert\":false},"
        "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]},"
        "\"added_tokens\":[],\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"1\":1,\"2\":2,\"3\":3,\"4\":4,\"don\":5,\"'t\":6,\"123\":7,\"don't\":8,\"d\":9,\"o\":10,\"n\":11,\"'\":12,\"t\":13,\"12\":14,\"do\":15},"
        "\"merges\":[\"1 2\",\"12 3\",\"d o\",\"do n\",\"' t\",\"don 't\"]}}", file) >= 0);
    assert(fclose(file) == 0);
    SparkTokenizerReset(&tokenizer);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.tokenizer_json_path = "build/test_tokenizer_cased_single_digit.json";
    assert(SparkTokenizerLoadHuggingFaceJson(&tokenizer, &configuration) == SPARK_STATUS_OK);
    SparkTestDigitIdeographEncode(&tokenizer, "1234", single_digits, 4u);
    SparkTestDigitIdeographEncode(&tokenizer, "don't", split_contraction, 2u);
    memset(&compiled, 0, sizeof(compiled));
    compiled.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    compiled.descriptor_bytes = SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
    compiled.compiled_tokenizer_path = "build/test_tokenizer_cased_single_digit.bin";
    assert(SparkTokenizerSaveCompiledFile(&tokenizer, &compiled) == SPARK_STATUS_OK);
    SparkTestCompiledRoundTripEncodes(&tokenizer, "build/test_tokenizer_cased_single_digit.bin", "1234", single_digits, 4u);
    SparkTestCompiledRoundTripEncodes(&tokenizer, "build/test_tokenizer_cased_single_digit.bin", "don't", split_contraction, 2u);
    SparkTokenizerDestroy(&tokenizer);

    file = fopen("build/test_tokenizer_cased_removed_invert.json", "wb");
    assert(file != 0);
    assert(fputs(
        "{\"normalizer\":{\"type\":\"NFC\"},\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        "[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        "\\\\p{N}{1,3}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n/]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"},\"behavior\":\"Removed\",\"invert\":true},"
        "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]},"
        "\"added_tokens\":[],\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"1\":1,\"2\":2,\"3\":3,\"4\":4,\"don\":5,\"'t\":6,\"123\":7,\"don't\":8,\"d\":9,\"o\":10,\"n\":11,\"'\":12,\"t\":13,\"12\":14,\"do\":15},"
        "\"merges\":[\"1 2\",\"12 3\",\"d o\",\"do n\",\"' t\",\"don 't\"]}}", file) >= 0);
    assert(fclose(file) == 0);
    SparkTokenizerReset(&tokenizer);
    configuration.tokenizer_json_path = "build/test_tokenizer_cased_removed_invert.json";
    assert(SparkTokenizerLoadHuggingFaceJson(&tokenizer, &configuration) == SPARK_STATUS_OK);
    SparkTestDigitIdeographEncode(&tokenizer, "1234", grouped_digits, 2u);
    SparkTestDigitIdeographEncode(&tokenizer, "don't", kept_contraction, 1u);
    SparkTokenizerDestroy(&tokenizer);
    printf("PASS cased single-digit split (Nemotron) and inverted-Removed cased split (MiniMax M3.1) match expected pieces and round-trip compiled\n");
}

static void SparkTestMetaspaceNonSpecialAddedTokenDecodes(void)
{
    SparkTokenizer tokenizer;
    SparkTokenizerHuggingFaceJsonConfiguration configuration;
    FILE *file;
    const uint32_t ids[] = { 1u, 2u, 3u };
    char decoded[64];
    uint32_t decoded_bytes = 0u;

    file = fopen("build/test_tokenizer_metaspace_added.json", "wb");
    assert(file != 0);
    assert(fputs(
        "{\"normalizer\":{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"\xE2\x96\x81\"},"
        "\"pre_tokenizer\":null,"
        "\"added_tokens\":["
        "{\"id\":2,\"content\":\"\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81\",\"special\":false},"
        "{\"id\":3,\"content\":\"<|end|>\",\"special\":true}],"
        "\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"a\":1,\"\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81\":2,\"<|end|>\":3},\"merges\":[]}}",
        file) >= 0);
    assert(fclose(file) == 0);
    SparkTokenizerReset(&tokenizer);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.tokenizer_json_path = "build/test_tokenizer_metaspace_added.json";
    assert(SparkTokenizerLoadHuggingFaceJson(&tokenizer, &configuration) == SPARK_STATUS_OK);
    assert(SparkTokenizerDecodeTokenIds(&tokenizer, ids, 3u, SPARK_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS, decoded, sizeof(decoded), &decoded_bytes) == SPARK_STATUS_OK);
    assert(decoded_bytes == 5u && strcmp(decoded, "a    ") == 0);
    assert(SparkTokenizerDecodeTokenIds(&tokenizer, ids, 3u, 0u, decoded, sizeof(decoded), &decoded_bytes) == SPARK_STATUS_OK);
    assert(decoded_bytes == 12u && strcmp(decoded, "a    <|end|>") == 0);
    SparkTokenizerDestroy(&tokenizer);
    printf("PASS metaspace non-special added tokens decode metaspace to spaces while special tokens stay raw\n");
}

static void SparkTestRightDigitIdeographSequencePretokenizes(void)
{
    SparkTokenizer tokenizer, reloaded;
    SparkTokenizerHuggingFaceJsonConfiguration configuration;
    SparkTokenizerCompiledFileConfiguration compiled_configuration;
    FILE *file;
    uint32_t piece_ends[16u], piece_count = 0u;
    const uint32_t expected_4[] = { 1u, 11u };
    const uint32_t expected_5[] = { 10u, 12u };
    const uint32_t expected_7[] = { 1u, 11u, 13u };

    file = fopen("build/test_tokenizer_ernie55.json", "wb");
    assert(file != 0);
    assert(fputs(
        "{\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
        "{\"type\":\"Digits\",\"individual_digits\":false},"
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\p{Nd}{1,510}(?=(?>\\\\p{Nd}{510})*(?:\\\\P{Nd}|$))|\\\\G\\\\p{Nd}{510}\"},\"behavior\":\"Isolated\",\"invert\":false},"
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\A\\\\p{Nd}{1,2}(?=\\\\p{Nd}{3}+\\\\z)\"},\"behavior\":\"Isolated\",\"invert\":false},"
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\A\\\\p{Nd}{3}|\\\\G\\\\p{Nd}{3}\"},\"behavior\":\"Isolated\",\"invert\":false},"
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"[\xE4\xB8\x80-\xE9\xBE\xA5\xE3\x81\x80-\xE3\x82\x9F\xE3\x82\xA0-\xE3\x83\xBF]+\"},\"behavior\":\"Isolated\",\"invert\":false},"
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"[!\\\"#$%&'()*+,\\\\-./:;<=>?@\\\\[\\\\\\\\\\\\]^_`{|}~][A-Za-z]+|[^\\r\\n\\\\p{L}\\\\p{P}\\\\p{S}]?[\\\\p{L}\\\\p{M}]+| ?[\\\\p{P}\\\\p{S}]+[\\r\\n]*|\\\\s*[\\r\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"},\"behavior\":\"Isolated\",\"invert\":false},"
        "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]},"
        "\"added_tokens\":[],\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"1\":1,\"2\":2,\"3\":3,\"4\":4,\"5\":5,\"6\":6,\"7\":7,\"23\":8,\"45\":9,\"12\":10,\"234\":11,\"345\":12,\"567\":13,\"34\":14,\"56\":15},"
        "\"merges\":[\"1 2\",\"2 3\",\"3 4\",\"4 5\",\"5 6\",\"23 4\",\"34 5\",\"56 7\"]}}", file) >= 0);
    assert(fclose(file) == 0);
    SparkTokenizerReset(&tokenizer);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.tokenizer_json_path = "build/test_tokenizer_ernie55.json";
    assert(SparkTokenizerLoadHuggingFaceJson(&tokenizer, &configuration) == SPARK_STATUS_OK);
    SparkTestDigitIdeographEncode(&tokenizer, "1234", expected_4, 2u);
    SparkTestDigitIdeographEncode(&tokenizer, "12345", expected_5, 2u);
    SparkTestDigitIdeographEncode(&tokenizer, "1234567", expected_7, 3u);
    assert(SparkTokenizerSplitUtf8(&tokenizer, "foo1234567\xE4\xB8\xAD\xE6\x96\x87", 16u, piece_ends, 16u, &piece_count) == SPARK_STATUS_OK);
    assert(piece_count == 5u && piece_ends[0] == 3u && piece_ends[1] == 4u && piece_ends[2] == 7u && piece_ends[3] == 10u && piece_ends[4] == 16u);
    memset(&compiled_configuration, 0, sizeof(compiled_configuration));
    compiled_configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    compiled_configuration.descriptor_bytes = SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
    compiled_configuration.compiled_tokenizer_path = "build/test_tokenizer_ernie55.compiled";
    assert(SparkTokenizerSaveCompiledFile(&tokenizer, &compiled_configuration) == SPARK_STATUS_OK);
    SparkTokenizerReset(&reloaded);
    assert(SparkTokenizerLoadCompiledFile(&reloaded, &compiled_configuration) == SPARK_STATUS_OK);
    SparkTestDigitIdeographEncode(&reloaded, "1234567", expected_7, 3u);
    SparkTokenizerDestroy(&reloaded);
    SparkTokenizerDestroy(&tokenizer);
    printf("PASS ERNIE 5.5 right-aligned 3-digit ideograph sequence matches expected pieces and round-trips compiled\n");
}


static void SparkTestMistral4TekkenCasedRightDigitsPretokenizes(void)
{
    static const uint32_t expected_4[2] = { 1u, 11u };
    static const uint32_t expected_5[2] = { 10u, 12u };
    static const uint32_t expected_7[3] = { 1u, 11u, 13u };
    SparkTokenizer tokenizer, reloaded;
    SparkTokenizerHuggingFaceJsonConfiguration configuration;
    SparkTokenizerCompiledFileConfiguration compiled_configuration;
    uint32_t piece_ends[16], piece_count = 0u;
    FILE *file = fopen("build/test_tokenizer_mistral4_tekken.json", "wb");
    assert(file != 0);
    assert(fputs("{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"normalizer\":null,"
        "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*|\\\\p{N}{1,3}(?=(?:\\\\p{N}{3})*(?!\\\\p{N}))|\\\\p{N}{1,2}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n/]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"},\"behavior\":\"Isolated\",\"invert\":false},"
        "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]},"
        "\"added_tokens\":[],\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"1\":1,\"2\":2,\"3\":3,\"4\":4,\"5\":5,\"6\":6,\"7\":7,\"23\":8,\"45\":9,\"12\":10,\"234\":11,\"345\":12,\"567\":13,\"34\":14,\"56\":15},"
        "\"merges\":[\"1 2\",\"2 3\",\"3 4\",\"4 5\",\"5 6\",\"23 4\",\"34 5\",\"56 7\"]}}", file) >= 0);
    assert(fclose(file) == 0);
    SparkTokenizerReset(&tokenizer);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.tokenizer_json_path = "build/test_tokenizer_mistral4_tekken.json";
    assert(SparkTokenizerLoadHuggingFaceJson(&tokenizer, &configuration) == SPARK_STATUS_OK);
    SparkTestDigitIdeographEncode(&tokenizer, "1234", expected_4, 2u);
    SparkTestDigitIdeographEncode(&tokenizer, "12345", expected_5, 2u);
    SparkTestDigitIdeographEncode(&tokenizer, "1234567", expected_7, 3u);
    assert(SparkTokenizerSplitUtf8(&tokenizer, "don't1234567", 12u, piece_ends, 16u, &piece_count) == SPARK_STATUS_OK);
    assert(piece_count == 5u && piece_ends[0] == 3u && piece_ends[1] == 5u && piece_ends[2] == 6u && piece_ends[3] == 9u && piece_ends[4] == 12u);
    memset(&compiled_configuration, 0, sizeof(compiled_configuration));
    compiled_configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    compiled_configuration.descriptor_bytes = SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
    compiled_configuration.compiled_tokenizer_path = "build/test_tokenizer_mistral4_tekken.compiled";
    assert(SparkTokenizerSaveCompiledFile(&tokenizer, &compiled_configuration) == SPARK_STATUS_OK);
    SparkTokenizerReset(&reloaded);
    assert(SparkTokenizerLoadCompiledFile(&reloaded, &compiled_configuration) == SPARK_STATUS_OK);
    SparkTestDigitIdeographEncode(&reloaded, "1234567", expected_7, 3u);
    SparkTokenizerDestroy(&reloaded);
    SparkTokenizerDestroy(&tokenizer);
    printf("PASS Mistral 4 Tekken cased right-aligned 3-digit split matches expected pieces and round-trips compiled\n");
}

static void SparkTestTokenizerFm14SplitAndLongIgnoreMerges(void)
{
    SparkTokenizer bad_tok, meta_tok, meta_reloaded, im_tok, im_reloaded;
    SparkTokenizerHuggingFaceJsonConfiguration hf_cfg;
    SparkTokenizerCompiledFileConfiguration comp_cfg;
    SparkTokenizerEncoding enc;
    uint32_t ends[16], cnt = 0u, ids[512];
    char long_vocab_raw[321], long_added_raw[301], long_miss_raw[321];
    char long_vocab_glyph[640], long_added_glyph[640];
    uint32_t vg_len = 0u, ag_len = 0u, i;
    FILE *f;

    memset(&bad_tok, 0, sizeof(bad_tok));
    assert(SparkTokenizerSplitUtf8(&bad_tok, "abc", 3u, ends, 16u, &cnt) == SPARK_STATUS_INVALID_ARGUMENT);
    bad_tok.abi_version = SPARK_TOKENIZER_ABI_VERSION + 1u;
    bad_tok.descriptor_bytes = SPARK_TOKENIZER_DESCRIPTOR_BYTES;
    assert(SparkTokenizerSplitUtf8(&bad_tok, "abc", 3u, ends, 16u, &cnt) == SPARK_STATUS_INVALID_ARGUMENT);
    bad_tok.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    bad_tok.descriptor_bytes = SPARK_TOKENIZER_DESCRIPTOR_BYTES - 4u;
    assert(SparkTokenizerSplitUtf8(&bad_tok, "abc", 3u, ends, 16u, &cnt) == SPARK_STATUS_INVALID_ARGUMENT);

    SparkTestMetaspaceTokenizerWriteFixtureJson();
    SparkTokenizerReset(&meta_tok);
    memset(&hf_cfg, 0, sizeof(hf_cfg));
    hf_cfg.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    hf_cfg.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    hf_cfg.tokenizer_json_path = SparkTestMetaspaceTokenizerJsonPath();
    assert(SparkTokenizerLoadHuggingFaceJson(&meta_tok, &hf_cfg) == SPARK_STATUS_OK);
    assert(SparkTokenizerSplitUtf8(&meta_tok, " ab cd", 6u, ends, 16u, &cnt) == SPARK_STATUS_OK);
    assert(cnt == 2u && ends[0] == 3u && ends[1] == 6u);
    assert(SparkTokenizerSplitUtf8(&meta_tok, "  a", 3u, ends, 16u, &cnt) == SPARK_STATUS_OK);
    assert(cnt == 2u && ends[0] == 1u && ends[1] == 3u);
    assert(SparkTokenizerSplitUtf8(&meta_tok, "ab\xe2\x96\x81" "cd ", 8u, ends, 16u, &cnt) == SPARK_STATUS_OK);
    assert(cnt == 3u && ends[0] == 2u && ends[1] == 7u && ends[2] == 8u);
    assert(SparkTokenizerSplitUtf8(&meta_tok, " ab cd", 6u, ends, 1u, &cnt) == SPARK_STATUS_CAPACITY_EXCEEDED);
    assert(SparkTokenizerSplitUtf8(&meta_tok, "a\xc0\xa0", 3u, ends, 16u, &cnt) == SPARK_STATUS_PARSE_ERROR);

    memset(&comp_cfg, 0, sizeof(comp_cfg));
    comp_cfg.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    comp_cfg.descriptor_bytes = SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
    comp_cfg.compiled_tokenizer_path = "build/test_tokenizer_fm14_meta.compiled";
    assert(SparkTokenizerSaveCompiledFile(&meta_tok, &comp_cfg) == SPARK_STATUS_OK);
    SparkTokenizerReset(&meta_reloaded);
    assert(SparkTokenizerLoadCompiledFile(&meta_reloaded, &comp_cfg) == SPARK_STATUS_OK);
    assert(SparkTokenizerSplitUtf8(&meta_reloaded, "hello world", 11u, ends, 16u, &cnt) == SPARK_STATUS_OK);
    assert(cnt == 2u && ends[0] == 5u && ends[1] == 11u);
    SparkTokenizerDestroy(&meta_reloaded);
    SparkTokenizerDestroy(&meta_tok);

    for (i = 0u; i < 320u; ++i) {
        long_vocab_raw[i] = (i == 0u) ? ' ' : ((i & 1u) != 0u ? 'a' : 'b');
        long_miss_raw[i] = (i & 1u) != 0u ? 'a' : 'b';
    }
    long_vocab_raw[320] = '\0';
    long_miss_raw[320] = '\0';
    for (i = 0u; i < 300u; ++i) {
        long_added_raw[i] = (i == 0u) ? ' ' : 'b';
    }
    long_added_raw[300] = '\0';

    memcpy(long_vocab_glyph, "\xc4\xa0", 2u);
    vg_len = 2u;
    for (i = 1u; i < 320u; ++i) {
        long_vocab_glyph[vg_len++] = long_vocab_raw[i];
    }
    long_vocab_glyph[vg_len] = '\0';

    memcpy(long_added_glyph, "\xc4\xa0", 2u);
    ag_len = 2u;
    for (i = 1u; i < 300u; ++i) {
        long_added_glyph[ag_len++] = long_added_raw[i];
    }
    long_added_glyph[ag_len] = '\0';

    f = fopen("build/test_tokenizer_fm14_ignore_merges.json", "wb");
    assert(f != 0);
    assert(fprintf(f,
        "{\"normalizer\":null,"
        "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false},"
        "\"added_tokens\":[{\"id\":6,\"content\":\"%s\",\"special\":false}],"
        "\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,"
        "\"vocab\":{\"\\u0120\":0,\"a\":1,\"b\":2,\"ab\":3,\"ba\":4,\"%s\":5},"
        "\"merges\":[\"a b\",\"b a\"]}}",
        long_added_glyph, long_vocab_glyph) > 0);
    assert(fclose(f) == 0);

    SparkTokenizerReset(&im_tok);
    hf_cfg.tokenizer_json_path = "build/test_tokenizer_fm14_ignore_merges.json";
    assert(SparkTokenizerLoadHuggingFaceJson(&im_tok, &hf_cfg) == SPARK_STATUS_OK);

    SparkTokenizerEncodingReset(&enc);
    enc.token_ids = ids;
    enc.token_capacity = 512u;
    assert(SparkTokenizerEncodeUtf8(&im_tok, long_vocab_raw, 320u, 0u, &enc) == SPARK_STATUS_OK);
    assert(enc.token_count == 1u && ids[0] == 5u);

    SparkTokenizerEncodingReset(&enc);
    enc.token_ids = ids;
    enc.token_capacity = 512u;
    assert(SparkTokenizerEncodeUtf8(&im_tok, long_added_raw, 300u,
        SPARK_TOKENIZER_ENCODE_FLAG_DISABLE_SPECIAL_TOKEN_MATCH, &enc) == SPARK_STATUS_OK);
    assert(enc.token_count == 1u && ids[0] == 6u);

    SparkTokenizerEncodingReset(&enc);
    enc.token_ids = ids;
    enc.token_capacity = 512u;
    assert(SparkTokenizerEncodeUtf8(&im_tok, long_miss_raw, 320u, 0u, &enc) == SPARK_STATUS_OK);
    assert(enc.token_count == 161u && ids[0] == 2u && ids[1] == 3u && ids[160] == 1u);

    comp_cfg.compiled_tokenizer_path = "build/test_tokenizer_fm14_im.compiled";
    assert(SparkTokenizerSaveCompiledFile(&im_tok, &comp_cfg) == SPARK_STATUS_OK);
    SparkTokenizerReset(&im_reloaded);
    assert(SparkTokenizerLoadCompiledFile(&im_reloaded, &comp_cfg) == SPARK_STATUS_OK);
    SparkTokenizerEncodingReset(&enc);
    enc.token_ids = ids;
    enc.token_capacity = 512u;
    assert(SparkTokenizerEncodeUtf8(&im_reloaded, long_vocab_raw, 320u, 0u, &enc) == SPARK_STATUS_OK);
    assert(enc.token_count == 1u && ids[0] == 5u);

    SparkTokenizerDestroy(&im_reloaded);
    SparkTokenizerDestroy(&im_tok);
    printf("PASS FM-14 SplitUtf8 ABI/Metaspace and >256B ignore_merges whole-piece lookup\n");
}

static void SparkTestTokenizerSd15AtomicLittleEndian(void)
{
    SparkTokenizer tok, reloaded;
    SparkTokenizerHuggingFaceJsonConfiguration hf = {
        SPARK_TOKENIZER_ABI_VERSION, sizeof(hf), "build/test_tok_sd15.json", 0u, 0u
    };
    SparkTokenizerCompiledFileConfiguration cc = {
        SPARK_TOKENIZER_ABI_VERSION, sizeof(cc), "build/test_tok_sd15.sptok", 0u, 0u
    };
    SparkTokenizerCompiledFileConfiguration bad = {
        SPARK_TOKENIZER_ABI_VERSION, sizeof(bad), "build/no_such_dir_sd15/out.sptok", 0u, 0u
    };
    uint8_t raw[16];
    uint64_t magic = 0u;
    uint32_t ver = 0u, i;
    FILE *f = fopen(hf.tokenizer_json_path, "wb");
    assert(f != 0);
    assert(fputs("{\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"ByteLevel\","
        "\"add_prefix_space\":false,\"use_regex\":false},\"added_tokens\":[],"
        "\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"b\":1,\"ab\":2},"
        "\"merges\":[\"a b\"]}}", f) >= 0);
    assert(fclose(f) == 0);
    SparkTokenizerReset(&tok);
    assert(SparkTokenizerLoadHuggingFaceJson(&tok, &hf) == SPARK_STATUS_OK);
    assert(SparkTokenizerSaveCompiledFile(&tok, &cc) == SPARK_STATUS_OK);
    f = fopen(cc.compiled_tokenizer_path, "rb");
    assert(f != 0 && fread(raw, sizeof(raw), 1u, f) == 1u && fclose(f) == 0);
    for (i = 0u; i < 8u; ++i)
        magic |= ((uint64_t)raw[i]) << (8u * i);
    for (i = 0u; i < 4u; ++i)
        ver |= ((uint32_t)raw[8u + i]) << (8u * i);
    assert(magic == SPARK_TOKENIZER_COMPILED_FILE_MAGIC);
    assert(ver == SPARK_TOKENIZER_COMPILED_FILE_VERSION);
    assert(SparkTokenizerSaveCompiledFile(&tok, &bad) == SPARK_STATUS_IO_ERROR);
    SparkTokenizerReset(&reloaded);
    assert(SparkTokenizerLoadCompiledFile(&reloaded, &cc) == SPARK_STATUS_OK);
    assert(reloaded.vocabulary_count == 3u);
    SparkTokenizerDestroy(&reloaded);
    SparkTokenizerDestroy(&tok);
    printf("PASS SD-15 compiled tokenizer atomic save and explicit little-endian wire format\n");
}

int main(void)
{
    SparkTestTokenizerRefusesUnimplementedShapes();
    SparkTestTokenizerPieceCacheMatchesUncached();
    SparkTestTokenizerWarmCacheSurvivesGrowthAndMatches();
    SparkTestTokenizerEncodesByteBpeAndSpecialTokens();
    SparkTestTokenizerDecodesByteLevelTokens();
    SparkTestTokenizerEncodesBatch();
    SparkTestTokenizerCompiledFileAndConfiguredBatch();
    SparkTestTokenizerLoadsHandWrittenCompiledFile();
    SparkTestTokenizerRefusesOlderCompiledFiles();
    SparkTestTokenizerRejectsEmptyAddedTokens();
    SparkTestTokenizerLoadsLargeMergeArrayWithoutIndexedArrayWalk();
    for (uint32_t pattern_index = 0u; pattern_index < sizeof(g_spark_test_letter_split_patterns) / sizeof(g_spark_test_letter_split_patterns[0]); ++pattern_index)
    {
        SparkTestQwenTokenizerPretokenizesWithQwenSemantics(g_spark_test_letter_split_patterns[pattern_index]);
    }
    SparkTestMetaspaceTokenizerEncodesAndDecodes();
    SparkTestTokenizerNfcNormalizerComposesBeforeBpe();
    SparkTestCompiledFileCarriesEncodingFlags();
    SparkTestTiktokenMergesPastInlineKey();
    SparkTestCompiledFileRefusesIdsPastMaximum();
    SparkTestDigitIdeographSequencePretokenizes();
    SparkTestNewlineRunSequencePretokenizes();
    SparkTestTokenizerRefusesPrefixSpaceAfterSplits();
    SparkTestCasedSingleDigitAndInvertedRemovedSplit();
    SparkTestMetaspaceNonSpecialAddedTokenDecodes();
    SparkTestRightDigitIdeographSequencePretokenizes();
    SparkTestMistral4TekkenCasedRightDigitsPretokenizes();
    SparkTestTokenizerFm14SplitAndLongIgnoreMerges();
    SparkTestTokenizerSd15AtomicLittleEndian();
    return 0;
}

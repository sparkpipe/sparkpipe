#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_tokenizer_sidecar.h"

#define HF_DIGIT_RUNS_PATH "build/test_tokenizer_sidecar_hf_digit_runs.json"
#define HF_SINGLE_DIGIT_PATH "build/test_tokenizer_sidecar_hf_single_digit.json"
#define RANKS_PATH "build/test_tokenizer_sidecar_ranks.model"
#define COMPILED_PATH "build/test_tokenizer_sidecar_compiled.tok"

#define GT_TOKENIZER_PATH "qualification/ds4_eval/tokenizer/glm-5.3-flash-tokenizer.json"
#define GT_FIXTURE_PATH "qualification/ds4_eval/quality-fixtures-glm5.3-flash.json"
#define GT_CASES_PATH "qualification/ds4_eval/runs/kimi-k3-api-20260728/cases.json"
#define K3_RANKS_PATH "qualification/ds4_eval/tokenizer/kimi-k3-tiktoken.model"

static void WriteFileOrDie(const char *path, const char *content)
{
    FILE *file = fopen(path, "wb");
    assert(file != 0);
    assert(fputs(content, file) != EOF);
    assert(fclose(file) == 0);
}


static uint32_t ByteGlyphCodePoint(uint8_t byte)
{
    uint32_t shifted;
    uint8_t candidate;
    if ((byte >= '!' && byte <= '~') ||
        (byte >= 0xa1 && byte <= 0xac) ||
        (byte >= 0xae))
    {
        return (uint32_t)byte;
    }
    shifted = 0u;
    for (candidate = 0u; ; candidate++)
    {
        if (!((candidate >= '!' && candidate <= '~') ||
                (candidate >= 0xa1 && candidate <= 0xac) ||
                (candidate >= 0xae)))
        {
            if (candidate == byte)
                return 256u + shifted;
            shifted++;
        }
        if (candidate == 255u)
            break;
    }
    return 0u;
}

static void AppendUtf8(FILE *file, uint32_t code_point)
{
    if (code_point < 0x80u)
        fputc((int)code_point, file);
    else if (code_point < 0x800u)
    {
        fputc((int)(0xc0u | (code_point >> 6)), file);
        fputc((int)(0x80u | (code_point & 0x3fu)), file);
    }
    else
    {
        fputc((int)(0xe0u | (code_point >> 12)), file);
        fputc((int)(0x80u | ((code_point >> 6) & 0x3fu)), file);
        fputc((int)(0x80u | (code_point & 0x3fu)), file);
    }
}

static void WriteHuggingFaceFixture(const char *path, uint32_t ignore_merges,
    const char *digit_pattern)
{
    FILE *file = fopen(path, "wb");
    uint32_t byte_value;
    assert(file != 0);
    fprintf(file,
        "{\n"
        "  \"model\": {\n"
        "    \"type\": \"BPE\",\n"
        "    \"ignore_merges\": %s,\n"
        "    \"byte_fallback\": false,\n"
        "    \"vocab\": {\n",
        ignore_merges ? "true" : "false");
    for (byte_value = 0u; byte_value < 256u; byte_value++)
    {
        uint32_t code_point = ByteGlyphCodePoint((uint8_t)byte_value);
        fprintf(file, "      ");
        fputc('"', file);
        if (code_point == (uint32_t)'"')
            fputs("\\\"", file);
        else if (code_point == (uint32_t)'\\')
            fputs("\\\\", file);
        else
            AppendUtf8(file, code_point);
        fprintf(file, "\": %u,\n", byte_value);
    }
    fprintf(file,
        "      \"\304\240a\": 300,\n"
        "      \"ab\": 301,\n"
        "      \"\304\240ab\": 302,\n"
        "      \"12\": 303\n"
        "    },\n"
        "    \"merges\": [\n"
        "      \"\304\240 a\",\n"
        "      \"a b\",\n"
        "      \"1 2\"\n"
        "    ]\n"
        "  },\n"
        "  \"pre_tokenizer\": {\n"
        "    \"type\": \"Sequence\",\n"
        "    \"pretokenizers\": [\n"
        "      {\"type\": \"Split\", \"pattern\": {\"Regex\": \"%s\"}, \"behavior\": \"Isolated\", \"invert\": false},\n"
        "      {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"use_regex\": false}\n"
        "    ]\n"
        "  },\n"
        "  \"added_tokens\": [\n"
        "    {\"id\": 304, \"content\": \"<|stop|>\", \"special\": true},\n"
        "    {\"id\": 305, \"content\": \"[role]\", \"special\": false}\n"
        "  ]\n"
        "}\n",
        digit_pattern);
    assert(fclose(file) == 0);
}

#define DIGIT_RUNS_PATTERN \
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}{1,3}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+"
#define SINGLE_DIGIT_PATTERN \
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{L}\\\\p{M}]+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{M}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+"

static void WriteRanksFixture(void)
{
    WriteFileOrDie(RANKS_PATH,
        "IQ== 5\n"
        "IA== 4\n"
        "YQ== 6\n"
        "Yg== 7\n"
        "aA== 8\n"
        "YWI= 1\n"
        "IGFi 2\n"
        "YWg= 3\n"
        "IGJhaA== 9\n");
}

static void LoadSidecarAuto(SparkTokenizerSidecar *sidecar, const char *path)
{
    SparkTokenizerSidecarConfiguration configuration;
    SparkTokenizerSidecarReset(sidecar);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_SIDECAR_ABI_VERSION;
    configuration.descriptor_bytes = SPARK_TOKENIZER_SIDECAR_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.asset_path = path;
    configuration.format = SPARK_TOKENIZER_SIDECAR_FORMAT_AUTO;
    assert(SparkTokenizerSidecarLoad(sidecar, &configuration) == SPARK_STATUS_OK);
}

static void EncodeText(const SparkTokenizerSidecar *sidecar, const char *text,
    uint32_t *ids, uint32_t capacity, uint32_t *count_out)
{
    SparkTokenizerWorkspace workspace;
    SparkTokenizerEncoding encoding;
    SparkTokenizerWorkspaceReset(&workspace);
    assert(SparkTokenizerWorkspaceInitialize(&workspace,
        (uint32_t)strlen(text) + 2u) == SPARK_STATUS_OK);
    SparkTokenizerEncodingReset(&encoding);
    encoding.token_capacity = capacity;
    encoding.token_ids = ids;
    assert(SparkTokenizerSidecarEncodeText(sidecar, text,
        (uint32_t)strlen(text), 0u, &workspace, &encoding) == SPARK_STATUS_OK);
    assert(encoding.overflow_token_count == 0u);
    *count_out = encoding.token_count;
    SparkTokenizerWorkspaceDestroy(&workspace);
}

static void DecodeIds(const SparkTokenizerSidecar *sidecar, const uint32_t *ids,
    uint32_t count, const uint32_t *stops, uint32_t stop_count,
    uint32_t decode_flags, char *text, uint32_t capacity, uint32_t *bytes_out)
{
    assert(SparkTokenizerSidecarDecodeText(sidecar, ids, count, stops,
        stop_count, decode_flags, text, capacity, bytes_out) == SPARK_STATUS_OK);
}

static void AssertRoundTrip(const SparkTokenizerSidecar *sidecar, const char *text)
{
    uint32_t ids[512];
    uint32_t count = 0;
    char decoded[4096];
    uint32_t decoded_bytes = 0;
    EncodeText(sidecar, text, ids, 512u, &count);
    DecodeIds(sidecar, ids, count, 0, 0, 0u, decoded, sizeof(decoded), &decoded_bytes);
    assert(decoded_bytes == strlen(text));
    assert(memcmp(decoded, text, decoded_bytes) == 0);
}

static void TestFormatDetectionAndRoundTrips(void)
{
    SparkTokenizerSidecar sidecar;
    uint32_t ids[64];
    uint32_t count = 0;
    char decoded[1024];
    uint32_t decoded_bytes = 0;
    uint32_t stop_tokens[1];

    WriteHuggingFaceFixture(HF_DIGIT_RUNS_PATH, 1u, DIGIT_RUNS_PATTERN);
    LoadSidecarAuto(&sidecar, HF_DIGIT_RUNS_PATH);
    assert(sidecar.format == SPARK_TOKENIZER_SIDECAR_FORMAT_HUGGINGFACE_JSON);
    assert(sidecar.tokenizer.ignore_merges == 1u);

    EncodeText(&sidecar, " ab", ids, 64u, &count);
    assert(count == 1u && ids[0] == 302u);

    EncodeText(&sidecar, "x123", ids, 64u, &count);
    assert(count == 3u);
    assert(ids[0] == (uint32_t)'x' && ids[1] == 303u && ids[2] == (uint32_t)'3');

    EncodeText(&sidecar, "<|stop|>", ids, 64u, &count);
    assert(count == 1u && ids[0] == 304u);

    AssertRoundTrip(&sidecar, " ab!");
    AssertRoundTrip(&sidecar, "[role]x");
    AssertRoundTrip(&sidecar, "caf\xc3\xa9 na\xc3\xafve \xe4\xbd\xa0\xe5\xa5\xbd \xf0\x9f\x8c\x8d");
    AssertRoundTrip(&sidecar, "tabs\tand\nnewlines\r\n\r\n");
    AssertRoundTrip(&sidecar, "contractions don't we'll I've");
    SparkTokenizerSidecarUnload(&sidecar);

    WriteHuggingFaceFixture(HF_SINGLE_DIGIT_PATH, 0u, SINGLE_DIGIT_PATTERN);
    LoadSidecarAuto(&sidecar, HF_SINGLE_DIGIT_PATH);
    assert(sidecar.format == SPARK_TOKENIZER_SIDECAR_FORMAT_HUGGINGFACE_JSON);
    EncodeText(&sidecar, "x123", ids, 64u, &count);
    assert(count == 4u);
    assert(ids[0] == (uint32_t)'x' && ids[1] == (uint32_t)'1' &&
        ids[2] == (uint32_t)'2' && ids[3] == (uint32_t)'3');
    SparkTokenizerSidecarUnload(&sidecar);

    {
        SparkTokenizer tokenizer;
        SparkTokenizerHuggingFaceJsonConfiguration load_configuration;
        SparkTokenizerCompiledFileConfiguration compiled_configuration;
        SparkTokenizerReset(&tokenizer);
        memset(&load_configuration, 0, sizeof(load_configuration));
        load_configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
        load_configuration.descriptor_bytes =
            SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
        load_configuration.tokenizer_json_path = HF_SINGLE_DIGIT_PATH;
        assert(SparkTokenizerLoadHuggingFaceJson(&tokenizer, &load_configuration) ==
            SPARK_STATUS_OK);
        memset(&compiled_configuration, 0, sizeof(compiled_configuration));
        compiled_configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
        compiled_configuration.descriptor_bytes =
            SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
        compiled_configuration.compiled_tokenizer_path = COMPILED_PATH;
        assert(SparkTokenizerSaveCompiledFile(&tokenizer, &compiled_configuration) ==
            SPARK_STATUS_OK);
        SparkTokenizerDestroy(&tokenizer);
    }
    LoadSidecarAuto(&sidecar, COMPILED_PATH);
    assert(sidecar.format == SPARK_TOKENIZER_SIDECAR_FORMAT_COMPILED);
    AssertRoundTrip(&sidecar, " ab!");
    SparkTokenizerSidecarUnload(&sidecar);

    WriteRanksFixture();
    LoadSidecarAuto(&sidecar, RANKS_PATH);
    assert(sidecar.format == SPARK_TOKENIZER_SIDECAR_FORMAT_TIKTOKEN_RANKS);
    assert(sidecar.tokenizer.rank_ordered_merges == 1u);
    EncodeText(&sidecar, " ab!", ids, 64u, &count);
    assert(count == 2u);
    assert(ids[0] == 2u && ids[1] == 5u);
    EncodeText(&sidecar, " bah", ids, 64u, &count);
    assert(count == 3u);
    assert(ids[0] == 4u && ids[1] == 7u && ids[2] == 3u);
    AssertRoundTrip(&sidecar, " ab! bah hhh aha");
    SparkTokenizerSidecarUnload(&sidecar);

    LoadSidecarAuto(&sidecar, HF_DIGIT_RUNS_PATH);
    {
        uint32_t stream[3];
        EncodeText(&sidecar, " ab", stream, 64u, &count);
        assert(count == 1u);
        stream[1] = 304u;
        stream[2] = 302u;
        stop_tokens[0] = 304u;
        DecodeIds(&sidecar, stream, 3u, stop_tokens, 1u, 0u,
            decoded, sizeof(decoded), &decoded_bytes);
        assert(decoded_bytes == 3u);
        assert(memcmp(decoded, " ab", 3u) == 0);
        DecodeIds(&sidecar, stream, 3u, 0, 0, 0u,
            decoded, sizeof(decoded), &decoded_bytes);
        assert(decoded_bytes == 3u + 8u + 3u);
        DecodeIds(&sidecar, stream, 3u, 0, 0,
            SPARK_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
            decoded, sizeof(decoded), &decoded_bytes);
        assert(decoded_bytes == 6u);
    }
    SparkTokenizerSidecarUnload(&sidecar);

    {
        SparkTokenizerSidecarConfiguration configuration;
        SparkTokenizerSidecarReset(&sidecar);
        memset(&configuration, 0, sizeof(configuration));
        configuration.abi_version = SPARK_TOKENIZER_SIDECAR_ABI_VERSION;
        configuration.descriptor_bytes =
            SPARK_TOKENIZER_SIDECAR_CONFIGURATION_DESCRIPTOR_BYTES;
        configuration.asset_path = "build/definitely_missing_tokenizer.json";
        configuration.format = SPARK_TOKENIZER_SIDECAR_FORMAT_AUTO;
        assert(SparkTokenizerSidecarLoad(&sidecar, &configuration) ==
            SPARK_STATUS_IO_ERROR);
    }
    printf("test_tokenizer_sidecar: format detection + round trips OK\n");
}


static uint32_t GroundTruthCasesReady(uint32_t *case_count_out,
    SparkJsonDocument *fixture_document, SparkJsonDocument *cases_document)
{
    SparkJsonDocument fixture;
    SparkJsonDocument cases;
    int32_t fixture_root, cases_root, fixture_cases_array, cases_cases_array;
    memset(&fixture, 0, sizeof(fixture));
    memset(&cases, 0, sizeof(cases));
    if (SparkJsonLoadFile(GT_FIXTURE_PATH, &fixture) != SPARK_STATUS_OK)
    {
        fprintf(stderr, "SKIP ground truth: %s unavailable\n", GT_FIXTURE_PATH);
        return 0u;
    }
    if (SparkJsonLoadFile(GT_CASES_PATH, &cases) != SPARK_STATUS_OK)
    {
        fprintf(stderr, "SKIP ground truth: %s unavailable\n", GT_CASES_PATH);
        SparkJsonDocumentDestroy(&fixture);
        return 0u;
    }
    fixture_root = SparkJsonGetRootToken(&fixture);
    cases_root = SparkJsonGetRootToken(&cases);
    fixture_cases_array = SparkJsonFindObjectMember(&fixture, fixture_root, "cases");
    cases_cases_array = SparkJsonFindObjectMember(&cases, cases_root, "cases");
    assert(SparkJsonTokenIsType(&fixture, fixture_cases_array, SPARK_JSON_TOKEN_ARRAY));
    assert(SparkJsonTokenIsType(&cases, cases_cases_array, SPARK_JSON_TOKEN_ARRAY));
    *case_count_out = SparkJsonGetArrayElementCount(&fixture, fixture_cases_array);
    assert(*case_count_out == SparkJsonGetArrayElementCount(&cases, cases_cases_array));
    *fixture_document = fixture;
    *cases_document = cases;
    return 1u;
}

static void GroundTruthCase(SparkTokenizerSidecar *sidecar,
    const SparkJsonDocument *fixture_document,
    const SparkJsonDocument *cases_document,
    SparkTokenizerWorkspace *workspace,
    uint32_t case_index)
{
    int32_t fixture_root = SparkJsonGetRootToken((SparkJsonDocument *)fixture_document);
    int32_t cases_root = SparkJsonGetRootToken((SparkJsonDocument *)cases_document);
    int32_t fixture_cases = SparkJsonFindObjectMember((SparkJsonDocument *)fixture_document, fixture_root, "cases");
    int32_t cases_cases = SparkJsonFindObjectMember((SparkJsonDocument *)cases_document, cases_root, "cases");
    int32_t fixture_case = SparkJsonGetArrayElement((SparkJsonDocument *)fixture_document, fixture_cases, case_index);
    int32_t cases_case = SparkJsonGetArrayElement((SparkJsonDocument *)cases_document, cases_cases, case_index);
    int32_t ids_member, prompt_member, fixture_id_member, cases_id_member;
    int32_t ids_element;
    uint32_t ids[8192];
    uint32_t id_count;
    uint32_t encoded[65536];
    char *prompt_text = 0;
    char *fixture_id = 0;
    char *cases_id = 0;
    char decoded_text[1u << 20];
    uint32_t decoded_bytes = 0;
    SparkTokenizerEncoding encoding;
    uint32_t index;

    fixture_id_member = SparkJsonFindObjectMember((SparkJsonDocument *)fixture_document, fixture_case, "id");
    cases_id_member = SparkJsonFindObjectMember((SparkJsonDocument *)cases_document, cases_case, "id");
    assert(SparkJsonCopyString((SparkJsonDocument *)fixture_document, fixture_id_member, &fixture_id) == SPARK_STATUS_OK);
    assert(SparkJsonCopyString((SparkJsonDocument *)cases_document, cases_id_member, &cases_id) == SPARK_STATUS_OK);
    assert(strcmp(fixture_id, cases_id) == 0);

    ids_member = SparkJsonFindObjectMember((SparkJsonDocument *)fixture_document, fixture_case, "prompt_token_ids");
    assert(SparkJsonTokenIsType((SparkJsonDocument *)fixture_document, ids_member, SPARK_JSON_TOKEN_ARRAY));
    id_count = SparkJsonGetArrayElementCount((SparkJsonDocument *)fixture_document, ids_member);
    assert(id_count <= sizeof(ids) / sizeof(ids[0]));
    ids_element = SparkJsonGetArrayElementFirst((SparkJsonDocument *)fixture_document, ids_member);
    for (index = 0u; index < id_count; index++)
    {
        assert(ids_element >= 0);
        assert(SparkJsonGetUInt32((SparkJsonDocument *)fixture_document, ids_element, &ids[index]) == SPARK_STATUS_OK);
        ids_element = SparkJsonGetArrayElementNext((SparkJsonDocument *)fixture_document, ids_member, ids_element);
    }

    prompt_member = SparkJsonFindObjectMember((SparkJsonDocument *)cases_document, cases_case, "rendered_prompt");
    assert(SparkJsonCopyString((SparkJsonDocument *)cases_document, prompt_member, &prompt_text) == SPARK_STATUS_OK);

    assert(SparkTokenizerSidecarDecodeText(sidecar, ids, id_count, 0, 0, 0u,
        decoded_text, sizeof(decoded_text), &decoded_bytes) == SPARK_STATUS_OK);
    assert(decoded_bytes == strlen(prompt_text));
    assert(memcmp(decoded_text, prompt_text, decoded_bytes) == 0);

    SparkTokenizerEncodingReset(&encoding);
    encoding.token_capacity = (uint32_t)sizeof(encoded) / sizeof(encoded[0]);
    encoding.token_ids = encoded;
    assert(SparkTokenizerSidecarEncodeText(sidecar, prompt_text,
        (uint32_t)strlen(prompt_text), 0u, workspace, &encoding) == SPARK_STATUS_OK);
    assert(encoding.overflow_token_count == 0u);
    assert(encoding.token_count == id_count);
    for (index = 0u; index < id_count; index++)
        assert(encoded[index] == ids[index]);

    free(prompt_text);
    free(fixture_id);
    free(cases_id);
}

static void TestGroundTruth(void)
{
    SparkTokenizerSidecar sidecar;
    SparkTokenizerSidecarConfiguration configuration;
    SparkJsonDocument fixture_document;
    SparkJsonDocument cases_document;
    SparkTokenizerWorkspace workspace;
    uint32_t case_count = 0;
    uint32_t case_index;
    memset(&fixture_document, 0, sizeof(fixture_document));
    memset(&cases_document, 0, sizeof(cases_document));
    if (GroundTruthCasesReady(&case_count, &fixture_document, &cases_document) == 0u)
        return;
    {
        FILE *probe = fopen(GT_TOKENIZER_PATH, "rb");
        if (probe == 0)
        {
            fprintf(stderr, "SKIP ground truth: %s unavailable\n", GT_TOKENIZER_PATH);
            SparkJsonDocumentDestroy(&fixture_document);
            SparkJsonDocumentDestroy(&cases_document);
            return;
        }
        fclose(probe);
    }
    SparkTokenizerSidecarReset(&sidecar);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_SIDECAR_ABI_VERSION;
    configuration.descriptor_bytes = SPARK_TOKENIZER_SIDECAR_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.asset_path = GT_TOKENIZER_PATH;
    configuration.format = SPARK_TOKENIZER_SIDECAR_FORMAT_AUTO;
    assert(SparkTokenizerSidecarLoad(&sidecar, &configuration) == SPARK_STATUS_OK);
    assert(sidecar.format == SPARK_TOKENIZER_SIDECAR_FORMAT_HUGGINGFACE_JSON);
    SparkTokenizerWorkspaceReset(&workspace);
    assert(SparkTokenizerWorkspaceInitialize(&workspace, 1u << 16) == SPARK_STATUS_OK);
    for (case_index = 0u; case_index < case_count; case_index++)
        GroundTruthCase(&sidecar, &fixture_document, &cases_document,
            &workspace, case_index);
    SparkTokenizerWorkspaceDestroy(&workspace);
    SparkTokenizerSidecarUnload(&sidecar);
    SparkJsonDocumentDestroy(&fixture_document);
    SparkJsonDocumentDestroy(&cases_document);
    printf("test_tokenizer_sidecar: ds4_eval ground truth %u/%u cases "
        "encode+decode identity OK\n", case_count, case_count);
}

static void TestKimiRanksAsset(void)
{
    SparkTokenizerSidecar sidecar;
    SparkTokenizerSidecarConfiguration configuration;
    uint32_t ids[256];
    uint32_t count = 0;
    FILE *probe = fopen(K3_RANKS_PATH, "rb");
    if (probe == 0)
    {
        fprintf(stderr, "SKIP kimi ranks: %s unavailable\n", K3_RANKS_PATH);
        return;
    }
    fclose(probe);
    SparkTokenizerSidecarReset(&sidecar);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_SIDECAR_ABI_VERSION;
    configuration.descriptor_bytes = SPARK_TOKENIZER_SIDECAR_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.asset_path = K3_RANKS_PATH;
    configuration.format = SPARK_TOKENIZER_SIDECAR_FORMAT_AUTO;
    assert(SparkTokenizerSidecarLoad(&sidecar, &configuration) == SPARK_STATUS_OK);
    assert(sidecar.format == SPARK_TOKENIZER_SIDECAR_FORMAT_TIKTOKEN_RANKS);
    EncodeText(&sidecar, "!", ids, 256u, &count);
    assert(count == 1u && ids[0] == 0u);
    AssertRoundTrip(&sidecar,
        "Serving ourselves: messages in, text out. \xe6\x9c\x8d\xe5\x8a\xa1\xe8\x87\xaa\xe5\xb7\xb1");
    AssertRoundTrip(&sidecar, "def gate():\n    return 0xdeadbeef  # 12345\n");
    SparkTokenizerSidecarUnload(&sidecar);
    printf("test_tokenizer_sidecar: tiktoken ranks asset round trip OK\n");
}

static void AssertParityCase(const SparkTokenizerSidecar *sidecar,
    const char *text, uint32_t encode_flags, uint32_t capacity)
{
    SparkTokenizerWorkspace ws_fast, ws_ref;
    SparkTokenizerEncoding enc_fast, enc_ref;
    uint32_t fast_ids[256], ref_ids[256];
    uint32_t text_bytes = (uint32_t)strlen(text);
    SparkTokenizerWorkspaceReset(&ws_fast);
    SparkTokenizerWorkspaceReset(&ws_ref);
    assert(SparkTokenizerWorkspaceInitialize(&ws_fast, text_bytes + 8u) == SPARK_STATUS_OK);
    assert(SparkTokenizerWorkspaceInitialize(&ws_ref, text_bytes + 8u) == SPARK_STATUS_OK);
    SparkTokenizerEncodingReset(&enc_fast);
    SparkTokenizerEncodingReset(&enc_ref);
    enc_fast.token_capacity = capacity;
    enc_fast.token_ids = capacity != 0u ? fast_ids : 0;
    enc_ref.token_capacity = capacity;
    enc_ref.token_ids = capacity != 0u ? ref_ids : 0;
    SparkStatus fast_status = SparkTokenizerSidecarEncodeText(sidecar, text, text_bytes, encode_flags, &ws_fast, &enc_fast);
    SparkStatus ref_status = SparkTokenizerEncodeUtf8WithWorkspace(&sidecar->tokenizer, text, text_bytes, encode_flags, &ws_ref, &enc_ref);
    assert(fast_status == ref_status);
    assert(enc_fast.token_count == enc_ref.token_count);
    assert(enc_fast.overflow_token_count == enc_ref.overflow_token_count);
    assert(enc_fast.invalid_segment_count == enc_ref.invalid_segment_count);
    if (enc_fast.token_count != 0u)
        assert(memcmp(fast_ids, ref_ids, (size_t)enc_fast.token_count * sizeof(uint32_t)) == 0);
    SparkTokenizerWorkspaceDestroy(&ws_fast);
    SparkTokenizerWorkspaceDestroy(&ws_ref);
}

static void TestSpecialTokenPrefilterParity(void)
{
    SparkTokenizerSidecar sidecar;
    static const char *const cases[] = {
        "plain text with <stdio.h> and [Record 00001] and a < b",
        "<|stop|> ab!",
        " ab!<|stop|>",
        "   \t<|strip|> ab!<|stop|><|stop|>[role]x",
        "leading   <|strip|>mid\xc2\xa0<|strip|><|p042|>tail~end",
        "~<|p199|><stdio.h> [role] !",
        ""
    };
    const char *path = "build/test_tokenizer_sidecar_prefilter.json";
    FILE *file = fopen(path, "wb");
    uint32_t i;
    assert(file != 0);
    fprintf(file,
        "{\n"
        "  \"model\": {\"type\": \"BPE\", \"ignore_merges\": false, \"byte_fallback\": false, \"vocab\": {\n");
    for (i = 0u; i < 256u; ++i)
    {
        uint32_t cp = ByteGlyphCodePoint((uint8_t)i);
        fprintf(file, "    \"");
        if (cp == (uint32_t)'"')
            fputs("\\\"", file);
        else if (cp == (uint32_t)'\\')
            fputs("\\\\", file);
        else
            AppendUtf8(file, cp);
        fprintf(file, "\": %u,\n", i);
    }
    fprintf(file,
        "    \"\xc4\xa0" "a\": 300, \"ab\": 301, \"\xc4\xa0" "ab\": 302\n"
        "  }, \"merges\": [[\"\xc4\xa0\", \"a\"], [\"\xc4\xa0" "a\", \"b\"], [\"a\", \"b\"]]},\n"
        "  \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": [\n"
        "    {\"type\": \"Split\", \"pattern\": {\"Regex\": \"%s\"}, \"behavior\": \"Isolated\", \"invert\": false},\n"
        "    {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"use_regex\": false}\n"
        "  ]},\n"
        "  \"added_tokens\": [\n"
        "    {\"id\": 400, \"content\": \"<|stop|>\", \"special\": true},\n"
        "    {\"id\": 401, \"content\": \"[role]\", \"special\": false},\n"
        "    {\"id\": 402, \"content\": \"<|strip|>\", \"special\": true, \"lstrip\": true},\n"
        "    {\"id\": 403, \"content\": \"~\", \"special\": true},\n",
        DIGIT_RUNS_PATTERN);
    for (i = 0u; i < 256u; ++i)
        fprintf(file, "    {\"id\": %u, \"content\": \"<|p%03u|>\", \"special\": true}%s\n",
            500u + i, i, i + 1u == 256u ? "" : ",");
    fprintf(file, "  ]\n}\n");
    assert(fclose(file) == 0);
    LoadSidecarAuto(&sidecar, path);
    for (i = 0u; i < sizeof(cases) / sizeof(cases[0]); ++i)
    {
        AssertParityCase(&sidecar, cases[i], 0u, 256u);
        AssertParityCase(&sidecar, cases[i], SPARK_TOKENIZER_ENCODE_FLAG_DISABLE_SPECIAL_TOKEN_MATCH, 256u);
        AssertParityCase(&sidecar, cases[i], SPARK_TOKENIZER_ENCODE_FLAG_ADD_PREFIX_SPACE, 256u);
        AssertParityCase(&sidecar, cases[i], 0u, 3u);
        AssertParityCase(&sidecar, cases[i], 0u, 0u);
    }
    SparkTokenizerSidecarUnload(&sidecar);
    printf("test_tokenizer_sidecar: special-token prefilter parity OK\n");
}

static SparkStatus LoadHfTokenizerPath(SparkTokenizer *tok, const char *path)
{
    SparkTokenizerHuggingFaceJsonConfiguration cfg;
    SparkTokenizerReset(tok);
    memset(&cfg, 0, sizeof(cfg));
    cfg.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    cfg.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    cfg.tokenizer_json_path = path;
    return SparkTokenizerLoadHuggingFaceJson(tok, &cfg);
}

static void AssertAddedFallbackBehavior(const SparkTokenizer *tok)
{
    static const char raw_in[] = {' ', 'a', 'b', '\n', (char)0xC3, (char)0xA9, '\0', 'z'};
    static const uint32_t exp_ids[] = {9u, 2u, 3u, 4u, 1u, 0u};
    static const uint32_t dec_ids[] = {10u, 9u, 2u, 3u, 4u};
    uint32_t out_ids[16];
    uint32_t id = 999u;
    SparkTokenizerEncoding enc;
    char dec[32];
    uint32_t dec_bytes = 0u;

    assert(SparkTokenizerFindTokenId(tok, "<unk>", 5u, &id) == SPARK_STATUS_OK && id == 0u);
    assert(SparkTokenizerFindTokenId(tok, "<0x0A>", 6u, &id) == SPARK_STATUS_OK && id == 2u);
    assert(SparkTokenizerFindTokenId(tok, "\xe2\x96\x81" "ab", 5u, &id) == SPARK_STATUS_OK && id == 9u);

    SparkTokenizerEncodingReset(&enc);
    enc.token_ids = out_ids;
    enc.token_capacity = 16u;
    assert(SparkTokenizerEncodeUtf8(tok, raw_in, (uint32_t)sizeof(raw_in), 0u, &enc) == SPARK_STATUS_OK);
    assert(enc.token_count == 6u);
    assert(memcmp(out_ids, exp_ids, sizeof(exp_ids)) == 0);

    assert(SparkTokenizerDecodeTokenIds(tok, dec_ids, 5u,
        SPARK_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS, dec, sizeof(dec), &dec_bytes) == SPARK_STATUS_OK);
    assert(dec_bytes == 6u && memcmp(dec, " ab\n\xc3\xa9", 6u) == 0);

    assert(SparkTokenizerDecodeTokenIds(tok, dec_ids, 5u, 0u, dec, sizeof(dec), &dec_bytes) == SPARK_STATUS_OK);
    assert(dec_bytes == 9u && memcmp(dec, "<s> ab\n\xc3\xa9", 9u) == 0);
}

static void TestAddedTokensByteFallbackAndUnk(void)
{
    const char *json_path = "build/test_tokenizer_fm13_added_fallback.json";
    const char *sptok_path = "build/test_tokenizer_fm13_added_fallback.sptok";
    SparkTokenizer tok;
    SparkTokenizer reloaded;
    SparkTokenizerCompiledFileConfiguration ccfg;

    WriteFileOrDie(json_path,
        "{"
        "\"normalizer\":{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"\xe2\x96\x81\"},"
        "\"pre_tokenizer\":{\"type\":\"Split\",\"pattern\":{\"String\":\" \"},"
        "\"behavior\":\"MergedWithPrevious\",\"invert\":false},"
        "\"added_tokens\":["
        "{\"id\":0,\"content\":\"<unk>\",\"special\":true},"
        "{\"id\":1,\"content\":\"<0x00>\",\"special\":true},"
        "{\"id\":2,\"content\":\"<0x0A>\",\"special\":true},"
        "{\"id\":3,\"content\":\"<0xC3>\",\"special\":true},"
        "{\"id\":4,\"content\":\"<0xA9>\",\"special\":true},"
        "{\"id\":9,\"content\":\"\xe2\x96\x81" "ab\",\"special\":false},"
        "{\"id\":10,\"content\":\"<s>\",\"special\":true}"
        "],"
        "\"model\":{\"type\":\"BPE\",\"unk_token\":\"<unk>\",\"byte_fallback\":true,"
        "\"vocab\":{\"\xe2\x96\x81\":5,\"a\":6,\"b\":7,\"\xe2\x96\x81" "a\":8},"
        "\"merges\":[[\"\xe2\x96\x81\",\"a\"],[\"\xe2\x96\x81" "a\",\"b\"]]}"
        "}");

    assert(LoadHfTokenizerPath(&tok, json_path) == SPARK_STATUS_OK);
    AssertAddedFallbackBehavior(&tok);

    memset(&ccfg, 0, sizeof(ccfg));
    ccfg.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    ccfg.descriptor_bytes = SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
    ccfg.compiled_tokenizer_path = sptok_path;
    assert(SparkTokenizerSaveCompiledFile(&tok, &ccfg) == SPARK_STATUS_OK);

    SparkTokenizerReset(&reloaded);
    assert(SparkTokenizerLoadCompiledFile(&reloaded, &ccfg) == SPARK_STATUS_OK);
    AssertAddedFallbackBehavior(&reloaded);

    SparkTokenizerDestroy(&reloaded);
    SparkTokenizerDestroy(&tok);
    printf("test_tokenizer_sidecar: FM-13 added_tokens <unk> + byte_fallback OK\n");
}

static void TestNulVocabAndDuplicateIdRejection(void)
{
    const char *nul_json = "build/test_tokenizer_fm15_nul.json";
    const char *nul_sptok = "build/test_tokenizer_fm15_nul.sptok";
    const char *dup_vocab_json = "build/test_tokenizer_fm15_dup_vocab.json";
    const char *dup_cross_json = "build/test_tokenizer_fm15_dup_cross.json";
    const char *dup_added_json = "build/test_tokenizer_fm15_dup_added.json";
    SparkTokenizer tok;
    SparkTokenizer reloaded;
    SparkTokenizerCompiledFileConfiguration ccfg;
    SparkTokenizerEncoding enc;
    uint32_t ids[8];
    uint32_t id = 0u;
    char dec[16];
    uint32_t dec_bytes = 0u;

    WriteFileOrDie(nul_json,
        "{"
        "\"model\":{\"type\":\"BPE\",\"byte_fallback\":false,"
        "\"vocab\":{\"a\":1,\"b\":2,\"a\\u0000\":3,\"a\\u0000b\":4,\"\\u0100\":5},"
        "\"merges\":[[\"a\\u0000\",\"b\"]]},"
        "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false},"
        "\"added_tokens\":[{\"id\":6,\"content\":\"<\\u0000sp>\",\"special\":true}]"
        "}");
    assert(LoadHfTokenizerPath(&tok, nul_json) == SPARK_STATUS_OK);
    assert(SparkTokenizerFindTokenId(&tok, "a", 1u, &id) == SPARK_STATUS_OK && id == 1u);
    assert(SparkTokenizerFindTokenId(&tok, "a\0", 2u, &id) == SPARK_STATUS_OK && id == 3u);
    assert(SparkTokenizerFindTokenId(&tok, "a\0b", 3u, &id) == SPARK_STATUS_OK && id == 4u);
    assert(SparkTokenizerFindTokenId(&tok, "<\0sp>", 5u, &id) == SPARK_STATUS_OK && id == 6u);

    SparkTokenizerEncodingReset(&enc);
    enc.token_ids = ids;
    enc.token_capacity = 8u;
    assert(SparkTokenizerEncodeUtf8(&tok, "<\0sp>", 5u, 0u, &enc) == SPARK_STATUS_OK);
    assert(enc.token_count == 1u && ids[0] == 6u);
    assert(SparkTokenizerDecodeTokenIds(&tok, ids, 1u, 0u, dec, sizeof(dec), &dec_bytes) == SPARK_STATUS_OK);
    assert(dec_bytes == 5u && memcmp(dec, "<\0sp>", 5u) == 0);

    memset(&ccfg, 0, sizeof(ccfg));
    ccfg.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    ccfg.descriptor_bytes = SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES;
    ccfg.compiled_tokenizer_path = nul_sptok;
    assert(SparkTokenizerSaveCompiledFile(&tok, &ccfg) == SPARK_STATUS_OK);
    SparkTokenizerReset(&reloaded);
    assert(SparkTokenizerLoadCompiledFile(&reloaded, &ccfg) == SPARK_STATUS_OK);
    assert(SparkTokenizerFindTokenId(&reloaded, "a\0b", 3u, &id) == SPARK_STATUS_OK && id == 4u);
    assert(SparkTokenizerFindTokenId(&reloaded, "<\0sp>", 5u, &id) == SPARK_STATUS_OK && id == 6u);
    SparkTokenizerDestroy(&reloaded);
    SparkTokenizerDestroy(&tok);

    WriteFileOrDie(dup_vocab_json,
        "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":1,\"b\":1},\"merges\":[]},"
        "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false},"
        "\"added_tokens\":[]}");
    assert(LoadHfTokenizerPath(&tok, dup_vocab_json) == SPARK_STATUS_DUPLICATE);

    WriteFileOrDie(dup_cross_json,
        "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":1},\"merges\":[]},"
        "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false},"
        "\"added_tokens\":[{\"id\":1,\"content\":\"<alias>\",\"special\":true}]}");
    assert(LoadHfTokenizerPath(&tok, dup_cross_json) == SPARK_STATUS_DUPLICATE);

    WriteFileOrDie(dup_added_json,
        "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":1},\"merges\":[]},"
        "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false},"
        "\"added_tokens\":[{\"id\":5,\"content\":\"<s>\",\"special\":true},"
        "{\"id\":5,\"content\":\"</s>\",\"special\":true}]}");
    assert(LoadHfTokenizerPath(&tok, dup_added_json) == SPARK_STATUS_DUPLICATE);

    printf("test_tokenizer_sidecar: FM-15 embedded-NUL vocab + duplicate-ID rejection OK\n");
}

int main(void)
{
    TestFormatDetectionAndRoundTrips();
    TestSpecialTokenPrefilterParity();
    TestAddedTokensByteFallbackAndUnk();
    TestNulVocabAndDuplicateIdRejection();
    TestKimiRanksAsset();
    TestGroundTruth();
    printf("test_tokenizer_sidecar: ALL OK\n");
    return 0;
}

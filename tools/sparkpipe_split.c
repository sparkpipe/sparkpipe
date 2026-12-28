#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_tokenizer.h"

enum { SPARK_SPLIT_INPUT_CAP = 32u << 20 };

static char g_split_text[SPARK_SPLIT_INPUT_CAP];
static uint32_t g_split_ends[SPARK_SPLIT_INPUT_CAP + 1u];

typedef struct SplitCtx {
    SparkTokenizer *tokenizer;
    uint32_t *ends;
    uint32_t capacity;
    int32_t encode;
} SplitCtx;

static int32_t spark_split_read_all(size_t *length_out)
{
    size_t length = 0u;
    while (length < SPARK_SPLIT_INPUT_CAP) {
        size_t chunk = fread(g_split_text + length, 1u, SPARK_SPLIT_INPUT_CAP - length, stdin);
        if (chunk == 0u) {
            break;
        }
        length += chunk;
    }
    if (ferror(stdin) || !feof(stdin)) {
        return 0;
    }
    *length_out = length;
    return 1;
}

static void spark_split_emit_record(
    const SplitCtx *ctx,
    const char *record_ptr,
    uint32_t record_len)
{
    uint32_t count = 0u;
    SparkStatus status;
    if (ctx->encode != 0) {
        SparkTokenizerEncoding encoding;
        SparkTokenizerEncodingReset(&encoding);
        encoding.token_capacity = ctx->capacity;
        encoding.token_ids = ctx->ends;
        status = SparkTokenizerEncodeUtf8(ctx->tokenizer, record_ptr, record_len, 0u, &encoding);
        count = encoding.token_count;
    } else {
        status = SparkTokenizerSplitUtf8(
            ctx->tokenizer, record_ptr, record_len, ctx->ends, ctx->capacity, &count);
    }
    if (status != SPARK_STATUS_OK) {
        printf("error %" PRId32 "\n", (int32_t)status);
        return;
    }
    for (uint32_t index = 0u; index < count; ++index) {
        printf(index == 0u ? "%" PRIu32 : " %" PRIu32, ctx->ends[index]);
    }
    printf("\n");
}

int main(int argument_count, char **arguments)
{
    SparkTokenizer tokenizer;
    SparkTokenizerHuggingFaceJsonConfiguration configuration;
    SplitCtx ctx;
    size_t length = 0u;
    size_t record = 0u;
    int32_t encode = (argument_count == 3 && strcmp(arguments[2], "--encode") == 0) ? 1 : 0;
    if (argument_count != 2 && encode == 0) {
        fprintf(stderr, "usage: %s TOKENIZER_JSON [--encode] < NUL-separated records\n", arguments[0]);
        return 2;
    }
    SparkTokenizerReset(&tokenizer);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.tokenizer_json_path = arguments[1];
    if (SparkTokenizerLoadHuggingFaceJson(&tokenizer, &configuration) != SPARK_STATUS_OK ||
        spark_split_read_all(&length) == 0) {
        fprintf(stderr, "sparkpipe_split: cannot load %s or read input\n", arguments[1]);
        SparkTokenizerDestroy(&tokenizer);
        return 1;
    }
    ctx.tokenizer = &tokenizer;
    ctx.ends = g_split_ends;
    ctx.capacity = (uint32_t)length + 1u;
    ctx.encode = encode;
    while (record < length) {
        size_t stop = record;
        while (stop < length && g_split_text[stop] != '\0') {
            stop += 1u;
        }
        spark_split_emit_record(&ctx, g_split_text + record, (uint32_t)(stop - record));
        record = stop + 1u;
    }
    SparkTokenizerDestroy(&tokenizer);
    return 0;
}

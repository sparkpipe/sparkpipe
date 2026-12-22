#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_tokenizer.h"

typedef struct SplitCtx {
    SparkTokenizer *tokenizer;
    uint32_t *ends;
    uint32_t capacity;
    int32_t encode;
} SplitCtx;

static int32_t spark_split_read_all(char **text_out, size_t *length_out)
{
    size_t capacity = 1u << 20;
    size_t length = 0u;
    char *text = (char *)malloc(capacity);
    if (text == 0) {
        return 0;
    }
    for (;;) {
        size_t chunk = fread(text + length, 1u, capacity - length, stdin);
        if (chunk == 0u) {
            break;
        }
        length += chunk;
        if (length == capacity) {
            char *grown = (char *)realloc(text, capacity + capacity);
            if (grown == 0) {
                free(text);
                return 0;
            }
            text = grown;
            capacity *= 2u;
        }
    }
    *text_out = text;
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

int main(int argc, char **argv)
{
    SparkTokenizer tokenizer;
    SparkTokenizerHuggingFaceJsonConfiguration configuration;
    SplitCtx ctx;
    char *text = 0;
    size_t length = 0u;
    size_t record = 0u;
    uint32_t *ends;
    int32_t encode = (argc == 3 && strcmp(argv[2], "--encode") == 0) ? 1 : 0;
    if (argc != 2 && encode == 0) {
        fprintf(stderr, "usage: %s TOKENIZER_JSON [--encode] < NUL-separated records\n", argv[0]);
        return 2;
    }
    SparkTokenizerReset(&tokenizer);
    memset(&configuration, 0, sizeof(configuration));
    configuration.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    configuration.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    configuration.tokenizer_json_path = argv[1];
    if (SparkTokenizerLoadHuggingFaceJson(&tokenizer, &configuration) != SPARK_STATUS_OK ||
        spark_split_read_all(&text, &length) == 0) {
        fprintf(stderr, "sparkpipe_split: cannot load %s or read input\n", argv[1]);
        return 1;
    }
    ends = (uint32_t *)malloc((length + 1u) * sizeof(uint32_t));
    if (ends == 0 || length > UINT32_MAX) {
        free(ends);
        free(text);
        SparkTokenizerDestroy(&tokenizer);
        return 1;
    }
    ctx.tokenizer = &tokenizer;
    ctx.ends = ends;
    ctx.capacity = (uint32_t)length + 1u;
    ctx.encode = encode;
    while (record < length) {
        size_t stop = record;
        while (stop < length && text[stop] != '\0') {
            stop += 1u;
        }
        spark_split_emit_record(&ctx, text + record, (uint32_t)(stop - record));
        record = stop + 1u;
    }
    free(ends);
    free(text);
    SparkTokenizerDestroy(&tokenizer);
    return 0;
}

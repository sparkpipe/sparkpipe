#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

#include "sparkpipe/spark_tokenizer.h"

typedef struct SplitCtx {
    SparkTokenizer *tokenizer;
    uint32_t *ends;
    uint32_t capacity;
    int32_t encode;
} SplitCtx;

static void *split_map(size_t n)
{
    void *m = mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return m == MAP_FAILED ? 0 : m;
}

static int32_t spark_split_read_all(char **text_out, size_t *len_out, size_t *cap_out)
{
    size_t cap = 1u << 20;
    size_t len = 0;
    char *text = split_map(cap);
    if (!text)
        return 0;
    for (;;) {
        size_t chunk = fread(text + len, 1, cap - len, stdin);
        if (!chunk)
            break;
        len += chunk;
        if (len == cap) {
            char *g = split_map(cap * 2);
            if (!g) {
                munmap(text, cap);
                return 0;
            }
            memcpy(g, text, len);
            munmap(text, cap);
            text = g;
            cap *= 2;
        }
    }
    *text_out = text;
    *len_out = len;
    *cap_out = cap;
    return 1;
}

static void spark_split_emit_record(const SplitCtx *ctx, const char *rec, uint32_t rec_len)
{
    uint32_t count = 0;
    SparkStatus st;
    if (ctx->encode) {
        SparkTokenizerEncoding enc;
        SparkTokenizerEncodingReset(&enc);
        enc.token_capacity = ctx->capacity;
        enc.token_ids = ctx->ends;
        st = SparkTokenizerEncodeUtf8(ctx->tokenizer, rec, rec_len, 0, &enc);
        count = enc.token_count;
    } else {
        st = SparkTokenizerSplitUtf8(ctx->tokenizer, rec, rec_len, ctx->ends, ctx->capacity, &count);
    }
    if (st) {
        printf("error %" PRId32 "\n", st);
        return;
    }
    for (uint32_t i = 0; i < count; ++i)
        printf(i ? " %" PRIu32 : "%" PRIu32, ctx->ends[i]);
    printf("\n");
}

int main(int argc, char **argv)
{
    SparkTokenizer tok;
    SparkTokenizerHuggingFaceJsonConfiguration cfg = {0};
    char *text = 0;
    size_t len = 0, cap = 0;
    int32_t encode = argc == 3 && !strcmp(argv[2], "--encode");
    if (argc != 2 && !encode) {
        fprintf(stderr, "usage: %s TOKENIZER_JSON [--encode] < NUL-separated records\n", argv[0]);
        return 2;
    }
    SparkTokenizerReset(&tok);
    cfg.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    cfg.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    cfg.tokenizer_json_path = argv[1];
    if (SparkTokenizerLoadHuggingFaceJson(&tok, &cfg) || !spark_split_read_all(&text, &len, &cap)) {
        fprintf(stderr, "sparkpipe_split: cannot load %s or read input\n", argv[1]);
        SparkTokenizerDestroy(&tok);
        return 1;
    }
    size_t eb = (len + 1) * sizeof(uint32_t);
    uint32_t *em = len <= UINT32_MAX ? split_map(eb) : 0;
    if (!em) {
        munmap(text, cap);
        SparkTokenizerDestroy(&tok);
        return 1;
    }
    SplitCtx ctx = {&tok, em, (uint32_t)len + 1u, encode};
    for (size_t r = 0; r < len; ) {
        size_t s = r;
        while (s < len && text[s])
            ++s;
        spark_split_emit_record(&ctx, text + r, s - r);
        r = s + 1;
    }
    munmap(em, eb);
    munmap(text, cap);
    SparkTokenizerDestroy(&tok);
    return 0;
}

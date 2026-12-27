#define _DEFAULT_SOURCE
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include "sparkpipe/spark_tokenizer.h"

#define MAX_IN ((size_t)64u << 20)
#define WS_BYTES (MAX_IN + (MAX_IN + 4096u) * 4u)

typedef struct {
    SparkTokenizer *tok;
    uint32_t *ends;
    uint32_t cap;
    int32_t enc;
} SplitCtx;

static int32_t split_read_stdin(char *buf, size_t *len_out)
{
    size_t n = 0u;
    while (n < MAX_IN) {
        size_t got = fread(buf + n, 1u, MAX_IN - n, stdin);
        if (!got) {
            *len_out = n;
            return !ferror(stdin);
        }
        n += got;
    }
    if (fgetc(stdin) != EOF)
        return 0;
    *len_out = n;
    return !ferror(stdin);
}

static void split_emit(const SplitCtx *c, const char *ptr, uint32_t len)
{
    uint32_t n = 0u;
    SparkStatus st;
    if (c->enc) {
        SparkTokenizerEncoding e;
        SparkTokenizerEncodingReset(&e);
        e.token_capacity = c->cap;
        e.token_ids = c->ends;
        st = SparkTokenizerEncodeUtf8(c->tok, ptr, len, 0u, &e);
        n = e.token_count;
    } else {
        st = SparkTokenizerSplitUtf8(c->tok, ptr, len, c->ends, c->cap, &n);
    }
    if (st != SPARK_STATUS_OK) {
        printf("error %" PRId32 "\n", (int32_t)st);
        return;
    }
    for (uint32_t i = 0u; i < n; ++i)
        printf(i ? " %" PRIu32 : "%" PRIu32, c->ends[i]);
    printf("\n");
}

int main(int argc, char **argv)
{
    SparkTokenizer tok;
    SparkTokenizerHuggingFaceJsonConfiguration cfg;
    size_t len = 0u, rec = 0u;
    int32_t enc = argc == 3 && !strcmp(argv[2], "--encode");
    if (argc != 2 && !enc) {
        fprintf(stderr, "usage: %s TOKENIZER_JSON [--encode] < NUL-separated records\n", argv[0]);
        return 2;
    }
    uint8_t *ws = mmap(0, WS_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ws == MAP_FAILED)
        return 1;
    char *txt = (char *)ws;
    SparkTokenizerReset(&tok);
    memset(&cfg, 0, sizeof(cfg));
    cfg.abi_version = SPARK_TOKENIZER_ABI_VERSION;
    cfg.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;
    cfg.tokenizer_json_path = argv[1];
    if (SparkTokenizerLoadHuggingFaceJson(&tok, &cfg) != SPARK_STATUS_OK || !split_read_stdin(txt, &len)) {
        fprintf(stderr, "sparkpipe_split: cannot load %s or read input\n", argv[1]);
        SparkTokenizerDestroy(&tok);
        (void)munmap(ws, WS_BYTES);
        return 1;
    }
    SplitCtx c = { &tok, (uint32_t *)(ws + MAX_IN), (uint32_t)len + 1u, enc };
    while (rec < len) {
        size_t stop = rec;
        while (stop < len && txt[stop])
            stop += 1u;
        split_emit(&c, txt + rec, (uint32_t)(stop - rec));
        rec = stop + 1u;
    }
    SparkTokenizerDestroy(&tok);
    (void)munmap(ws, WS_BYTES);
    return 0;
}

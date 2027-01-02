#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static char *read_file_all(const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "FAIL missing file: %s\n", path);
        exit(1);
    }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); exit(1); }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); exit(1); }
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); exit(1); }
    size_t n = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    buf[n] = '\0';
    return buf;
}

static void require_str(const char *text, const char *needle, const char *label)
{
    if (strstr(text, needle) == NULL) {
        fprintf(stderr, "FAIL missing %s: %s\n", label, needle);
        exit(1);
    }
}

static void reject_str(const char *text, const char *needle, const char *label)
{
    if (strstr(text, needle) != NULL) {
        fprintf(stderr, "FAIL forbidden %s: %s\n", label, needle);
        exit(1);
    }
}

static char *strip_line_comments(const char *src)
{
    size_t len = strlen(src);
    char *out = (char *)malloc(len + 1u);
    if (!out) exit(1);
    size_t w = 0u;
    size_t i = 0u;
    while (i < len) {
        if (src[i] == '/' && i + 1u < len && src[i + 1u] == '/') {
            while (i < len && src[i] != '\n') i++;
            continue;
        }
        out[w++] = src[i++];
    }
    out[w] = '\0';
    return out;
}

static void forbid_exists(const char *path, const char *label)
{
    struct stat st;
    if (stat(path, &st) == 0) {
        fprintf(stderr, "FAIL %s: %s\n", label, path);
        exit(1);
    }
}

int main(void)
{
    char *route = read_file_all("inference/kernels/route.h");
    require_str(route, "r->packed_rows != r->rows * r->top_k", "route cardinality validation");
    require_str(route, "LmLaunchGroupedTileM(r->rows, r->top_k, r->experts)", "token-priced grouped tile");
    free(route);

    char *k3 = read_file_all("model-families/k3/source/layer.h");
    require_str(k3, "LmRouteBuildC(", "k3 device route build");
    require_str(k3, "group_tile_prefix_w1", "k3 W1 prefix");
    require_str(k3, "group_tile_prefix_w2", "k3 W2 prefix");
    require_str(k3, "prefix_built = 1u", "k3 prebuilt prefix");
    require_str(k3, "LM_TOPK_SCORE_SIGMOID", "k3 router transform");
    require_str(k3, "K3_ROUTED_SCALE", "k3 router scale");
    reject_str(k3, "LmLaunchGroupedTileM(packed_rows", "k3 route-priced tile");
    require_str(k3, "K3ExpertGemmDispatch(b, b->expert_w1_weight, b->latent_bf16, b->group_tile_prefix_w1,\n\t\t\tb->route_source_token, rows, packed_rows, rows,", "K3 W1 token count and route map");
    require_str(k3, "K3ExpertGemmDispatch(b, b->expert_w2_weight, b->intermediate_bf16, b->group_tile_prefix_w2,\n\t\t0, 0u, packed_rows, rows,", "K3 W2 token count");
    require_str(k3, "gemm.source_row_map = src_map;", "K3 W1 route-map A rows");
    require_str(k3, "LmGemmWeightOnlyLaunchModeC(LM_FMT_MXFP4, K3_LAYER_TILE_N, K3_LAYER_STAGES, is_w2 == 0u ? 1u : 0u,", "K3 indirect routed W1");
    require_str(k3, "&gemm, act, weight, packed_rows, rows, K3_TOP_K,", "K3 grouped GEMM token count");
    char *k3_code = strip_line_comments(k3);
    reject_str(k3_code, "LmGatherRowsKernel", "K3 gathered routed activation");
    reject_str(k3_code, "route_gather_bf16", "K3 packed activation copy");
    free(k3_code);
    free(k3);

    char *model = read_file_all("tests/studies/sparkpipe_glm52_batchplane_model.c");
    require_str(model, "expert_sweeps_per_active_expert = 1.0", "one expert sweep model");
    require_str(model, "replay/chunk expert-sweep multiplier: 1.0", "removed replay multiplier");
    reject_str(model, "BP_LAYERS * (BP_EXPERTS", "old queue-depth divisor");
    free(model);

    forbid_exists("model-families/glm52/include/sparkpipe/spark_glm52_expert_queue.h", "forbidden legacy GLM expert queue");
    forbid_exists("model-families/glm52/src/spark_glm52_expert_queue.c", "forbidden legacy GLM expert queue");

    char *gemm = read_file_all("inference/kernels/gemm.h");
    require_str(gemm, "const uint32_t *source_row_map;", "indirect-A row map word");
    free(gemm);

    char *mma = read_file_all("skl2/stdlib/mma.skl2");
    require_str(mma, "std_mma_load_a_tile(", "skl2 indirect-A staging path");
    require_str(mma, "std_mma_report_route_err(", "skl2 indirect-A route bounds reporting");
    free(mma);

    forbid_exists("inference/kernels/tile.cuh", "retired CUDA helper still exists");
    forbid_exists("inference/kernels/tma.cuh", "retired CUDA helper still exists");

    puts("PASS grouped-MoE source contracts");
    return 0;
}

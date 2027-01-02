#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <ctype.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model-families/k3/include/sparkpipe/spark_k3_llm_defines.h"
#include "model-families/k3/source/config.h"

static char *read_file_all(const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t n = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    buf[n] = '\0';
    return buf;
}

static bool json_get_u64(const char *json, const char *key, uint64_t *out)
{
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return false;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != ':') return false;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (!isdigit((unsigned char)*p)) return false;
    char *end = NULL;
    *out = strtoull(p, &end, 10);
    return end != p;
}

static bool is_ident_char(unsigned char c)
{
    return isalnum(c) || c == '_';
}

static bool has_define(const char *text, const char *name)
{
    size_t nlen = strlen(name);
    const char *p = text;
    while ((p = strstr(p, "#define ")) != NULL) {
        p += 8;
        while (*p == ' ' || *p == '\t') p++;
        if (strncmp(p, name, nlen) == 0 && !is_ident_char((unsigned char)p[nlen])) {
            return true;
        }
    }
    return false;
}

int main(void)
{
    char *contract = read_file_all("model_contracts/k3.json");
    if (!contract) {
        fprintf(stderr, "FAIL missing model_contracts/k3.json\n");
        return 1;
    }

    int failures = 0;
    struct {
        const char *macro_name;
        uint64_t actual;
        const char *json_key;
    } contract_pairs[] = {
        {"SPARK_K3_MODEL_HIDDEN_DIMENSION", (uint64_t)SPARK_K3_MODEL_HIDDEN_DIMENSION, "hidden_dimension"},
        {"SPARK_K3_MODEL_LAYER_COUNT", (uint64_t)SPARK_K3_MODEL_LAYER_COUNT, "layer_count"},
        {"SPARK_K3_MODEL_OUTPUT_VOCAB_COUNT", (uint64_t)SPARK_K3_MODEL_OUTPUT_VOCAB_COUNT, "output_vocab_count"},
        {"SPARK_K3_MODEL_MAXIMUM_CONTEXT_TOKENS", (uint64_t)SPARK_K3_MODEL_MAXIMUM_CONTEXT_TOKENS, "maximum_context_tokens"},
        {"SPARK_K3_MODEL_FIRST_ROUTED_LAYER", (uint64_t)SPARK_K3_MODEL_FIRST_ROUTED_LAYER, "first_routed_layer"},
        {"SPARK_K3_MODEL_ATTENTION_PERIOD", (uint64_t)SPARK_K3_MODEL_ATTENTION_PERIOD, "attention_period"},
        {"SPARK_K3_MODEL_GLOBAL_ATTENTION_PHASE", (uint64_t)SPARK_K3_MODEL_GLOBAL_ATTENTION_PHASE, "global_attention_phase"},
        {"SPARK_K3_MODEL_MLA_LAYER_COUNT", (uint64_t)SPARK_K3_MODEL_MLA_LAYER_COUNT, "mla_layer_count"},
        {"SPARK_K3_MODEL_KDA_LAYER_COUNT", (uint64_t)SPARK_K3_MODEL_KDA_LAYER_COUNT, "kda_layer_count"},
        {"SPARK_K3_MODEL_MLA_HEAD_COUNT", (uint64_t)SPARK_K3_MODEL_MLA_HEAD_COUNT, "head_count"},
        {"SPARK_K3_MODEL_MLA_QK_NOPE_HEAD_DIMENSION", (uint64_t)SPARK_K3_MODEL_MLA_QK_NOPE_HEAD_DIMENSION, "qk_nope_head_dimension"},
        {"SPARK_K3_MODEL_MLA_UNROTATED_DIMENSION", (uint64_t)SPARK_K3_MODEL_MLA_UNROTATED_DIMENSION, "qk_unrotated_head_dimension"},
        {"SPARK_K3_MODEL_MLA_VALUE_HEAD_DIMENSION", (uint64_t)SPARK_K3_MODEL_MLA_VALUE_HEAD_DIMENSION, "value_head_dimension"},
        {"SPARK_K3_MODEL_MLA_QUERY_A_DIMENSION", (uint64_t)SPARK_K3_MODEL_MLA_QUERY_A_DIMENSION, "query_a_dimension"},
        {"SPARK_K3_MODEL_KDA_HEAD_COUNT", (uint64_t)SPARK_K3_MODEL_KDA_HEAD_COUNT, "kda_head_count"},
        {"SPARK_K3_MODEL_KDA_HEAD_KEY_DIMENSION", (uint64_t)SPARK_K3_MODEL_KDA_HEAD_KEY_DIMENSION, "kda_head_key_dimension"},
        {"SPARK_K3_MODEL_KDA_HEAD_VALUE_DIMENSION", (uint64_t)SPARK_K3_MODEL_KDA_HEAD_VALUE_DIMENSION, "kda_head_value_dimension"},
        {"SPARK_K3_MODEL_KDA_CONV_KERNEL", (uint64_t)SPARK_K3_MODEL_KDA_CONV_KERNEL, "kda_short_conv_kernel"},
        {"SPARK_K3_MODEL_MOE_EXPERT_COUNT", (uint64_t)SPARK_K3_MODEL_MOE_EXPERT_COUNT, "moe_expert_count"},
        {"SPARK_K3_MODEL_MOE_TOP_K", (uint64_t)SPARK_K3_MODEL_MOE_TOP_K, "moe_top_k"},
        {"SPARK_K3_MODEL_MOE_SHARED_EXPERT_COUNT", (uint64_t)SPARK_K3_MODEL_MOE_SHARED_EXPERT_COUNT, "moe_shared_expert_count"},
        {"SPARK_K3_MODEL_MOE_INTERMEDIATE_DIMENSION", (uint64_t)SPARK_K3_MODEL_MOE_INTERMEDIATE_DIMENSION, "moe_intermediate_dimension"},
        {"SPARK_K3_MODEL_MOE_ROUTED_EXPERT_HIDDEN_DIMENSION", (uint64_t)SPARK_K3_MODEL_MOE_ROUTED_EXPERT_HIDDEN_DIMENSION, "latent_dimension"},
        {"SPARK_K3_MODEL_DENSE_INTERMEDIATE_DIMENSION", (uint64_t)SPARK_K3_MODEL_DENSE_INTERMEDIATE_DIMENSION, "dense_intermediate_dimension"},
        {"SPARK_K3_MODEL_ATTNRES_BLOCK_LAYERS", (uint64_t)SPARK_K3_MODEL_ATTNRES_BLOCK_LAYERS, "attnres_block_layers"},
        {"SPARK_K3_MODEL_ATTNRES_MAX_REPRESENTATIONS", (uint64_t)SPARK_K3_MODEL_ATTNRES_MAX_REPRESENTATIONS, "attnres_max_representations"},
        {"SPARK_K3_MODEL_MXFP4_GROUP_SIZE", (uint64_t)SPARK_K3_MODEL_MXFP4_GROUP_SIZE, "mxfp4_group_size"},
    };

    for (size_t i = 0; i < sizeof(contract_pairs) / sizeof(contract_pairs[0]); i++) {
        uint64_t expected = 0;
        if (!json_get_u64(contract, contract_pairs[i].json_key, &expected) ||
            contract_pairs[i].actual != expected) {
            fprintf(stderr, "FAIL %s=%llu != contract %s=%llu\n",
                    contract_pairs[i].macro_name,
                    (unsigned long long)contract_pairs[i].actual,
                    contract_pairs[i].json_key,
                    (unsigned long long)expected);
            failures++;
        }
    }

    struct {
        const char *name;
        uint64_t lhs;
        const char *kname;
        uint64_t rhs;
    } kernel_pairs[] = {
        {"SPARK_K3_MODEL_MLA_LATENT_DIMENSION", (uint64_t)SPARK_K3_MODEL_MLA_LATENT_DIMENSION, "K3_KV_LORA_RANK", (uint64_t)K3_KV_LORA_RANK},
        {"SPARK_K3_MODEL_MLA_ROPE_DIMENSION", (uint64_t)SPARK_K3_MODEL_MLA_ROPE_DIMENSION, "K3_QK_UNROTATED_DIM", (uint64_t)K3_QK_UNROTATED_DIM},
        {"SPARK_K3_KV_BITS", (uint64_t)SPARK_K3_KV_BITS, "K3_KV_BITS", (uint64_t)K3_KV_BITS},
        {"SPARK_K3_KV_PAGE_SLOTS", (uint64_t)SPARK_K3_KV_PAGE_SLOTS, "K3_KV_PAGE_SLOTS", (uint64_t)K3_KV_PAGE_SLOTS},
        {"SPARK_K3_MODEL_KDA_STATE_ELEMENT_BYTES", (uint64_t)SPARK_K3_MODEL_KDA_STATE_ELEMENT_BYTES, "K3_KDA_STATE_ELEMENT_BYTES", (uint64_t)K3_KDA_STATE_ELEMENT_BYTES},
        {"SPARK_K3_MODEL_KDA_A_LOG_SOURCE_HEAD_COUNT", (uint64_t)SPARK_K3_MODEL_KDA_A_LOG_SOURCE_HEAD_COUNT, "K3_KDA_A_LOG_SOURCE_HEADS", (uint64_t)K3_KDA_A_LOG_SOURCE_HEADS},
    };
    for (size_t i = 0; i < sizeof(kernel_pairs) / sizeof(kernel_pairs[0]); i++) {
        if (kernel_pairs[i].lhs != kernel_pairs[i].rhs) {
            fprintf(stderr, "FAIL %s=%llu != %s=%llu\n",
                    kernel_pairs[i].name, (unsigned long long)kernel_pairs[i].lhs,
                    kernel_pairs[i].kname, (unsigned long long)kernel_pairs[i].rhs);
            failures++;
        }
    }

    uint64_t expected_slot = 69ULL * (96ULL * 128ULL * 128ULL * 4ULL + ((2ULL * 96ULL * 128ULL) + 96ULL * 128ULL) * 4ULL * 2ULL);
    if ((uint64_t)SPARK_K3_MODEL_KDA_SLOT_BYTES != expected_slot) {
        fprintf(stderr, "FAIL KDA slot bytes mismatch\n");
        failures++;
    }

    uint64_t layer_count = 0;
    (void)json_get_u64(contract, "layer_count", &layer_count);
    static const uint64_t exp_first[4] = {0u, 24u, 47u, 70u};
    static const uint64_t exp_layers[4] = {24u, 23u, 23u, 23u};
    uint64_t sum_layers = 0u;
    if ((uint64_t)SPARK_K3_PP_STAGE_COUNT != 4u) {
        fprintf(stderr, "FAIL pp stage count != 4\n");
        failures++;
    } else {
        for (uint64_t idx = 0u; idx < (uint64_t)SPARK_K3_PP_STAGE_COUNT; idx++) {
            uint64_t l = (uint64_t)SPARK_K3_PP_STAGE_BASE_LAYERS + (idx < (uint64_t)SPARK_K3_PP_STAGE_REMAINDER ? 1u : 0u);
            uint64_t f = idx * (uint64_t)SPARK_K3_PP_STAGE_BASE_LAYERS + (idx < (uint64_t)SPARK_K3_PP_STAGE_REMAINDER ? idx : (uint64_t)SPARK_K3_PP_STAGE_REMAINDER);
            sum_layers += l;
            if (f != exp_first[idx] || l != exp_layers[idx]) {
                fprintf(stderr, "FAIL pp stage %llu tiling mismatch\n", (unsigned long long)idx);
                failures++;
            }
        }
        if (sum_layers != layer_count) {
            fprintf(stderr, "FAIL pp stage sum %llu != %llu\n", (unsigned long long)sum_layers, (unsigned long long)layer_count);
            failures++;
        }
    }

    static const char *const shims[4] = {
        "model-families/k3/include/sparkpipe/spark_k3_model.h",
        "model-families/k3/include/sparkpipe/spark_k3_kv_geometry.h",
        "model-families/k3/include/sparkpipe/spark_k3_pool_sizing.h",
        "model-families/k3/include/sparkpipe/spark_k3_resident_decode_stage_module.h"
    };
    char *shim_texts[4] = {0};
    for (int i = 0; i < 4; i++) {
        shim_texts[i] = read_file_all(shims[i]);
        if (!shim_texts[i]) {
            fprintf(stderr, "FAIL missing shim %s\n", shims[i]);
            failures++;
        }
    }

    char *defs = read_file_all("model-families/k3/include/sparkpipe/spark_k3_llm_defines.h");
    if (!defs) {
        fprintf(stderr, "FAIL missing spark_k3_llm_defines.h\n");
        failures++;
    } else {
        const char *p = defs;
        while ((p = strstr(p, "#define SPARK_K3_")) != NULL) {
            p += 8;
            char name[128];
            size_t n = 0u;
            while (is_ident_char((unsigned char)p[n]) && n + 1u < sizeof(name)) {
                name[n] = p[n];
                n++;
            }
            name[n] = '\0';
            for (int i = 0; i < 4; i++) {
                if (shim_texts[i] && has_define(shim_texts[i], name)) {
                    fprintf(stderr, "FAIL %s re-defines %s\n", shims[i], name);
                    failures++;
                }
            }
            p += n;
        }
        free(defs);
    }

    for (int i = 0; i < 4; i++) free(shim_texts[i]);
    free(contract);

    if (failures > 0) {
        fprintf(stderr, "FAIL (%d)\n", failures);
        return 1;
    }
    puts("PASS k3 kv geometry: 27 contract pairs, 6 kernel pairs, kda slab, pp tiling, and 4 shims verified");
    return 0;
}

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>

#include "sparkpipe/spark_json.h"

static uint32_t get_u32(const SparkJsonDocument *doc, int32_t obj, const char *key)
{
    uint32_t v = 0u;
    int32_t tok = SparkJsonFindObjectMember(doc, obj, key);
    assert(tok >= 0 && SparkJsonGetWordUint(doc, tok, &v) == SPARK_STATUS_OK);
    return v;
}

static void check_make_dry_run(void)
{
    static const char *const k_needles[6] = {
        "libglm54_loop106_nvfp4_tp16_serving_adapter.",
        "SPARK_WEIGHT_CODEC_BF16",
        "SPARK_WEIGHT_CODEC_NVFP4_E2M1",
        "glm54_loop106-nvfp4-tp16",
        "zai-org/GLM-5.4",
        "glm54_loop106_nvfp4_tp16_stage"
    };
    bool seen[6] = { false, false, false, false, false, false };
    FILE *fp = popen("make -n glm54_loop106", "r");
    assert(fp != NULL);
    char line[4096];
    while (fgets(line, (int)sizeof(line), fp) != NULL) {
        for (uint32_t i = 0u; i < 6u; ++i) {
            if (strstr(line, k_needles[i]) != NULL) {
                seen[i] = true;
            }
        }
    }
    int status = pclose(fp);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    for (uint32_t i = 0u; i < 6u; ++i) {
        assert(seen[i]);
    }
}

int main(void)
{
    SparkJsonDocument doc;
    SparkJsonDocumentReset(&doc);
    assert(SparkJsonLoadFile(
        "examples/model_descriptions/glm54_loop106_resident_decode_stage_nvfp4_firmware.json",
        &doc) == SPARK_STATUS_OK);
    int32_t root = SparkJsonGetRootToken(&doc);
    assert(get_u32(&doc, root, "schema_version") == 1u);
    int32_t meta = SparkJsonFindObjectMember(&doc, root, "metadata");
    int32_t geom = SparkJsonFindObjectMember(&doc, meta, "module_geometry");
    assert(get_u32(&doc, geom, "layer_count") == 78u);
    assert(get_u32(&doc, geom, "prelude_layers") +
        get_u32(&doc, geom, "loop_layers") * get_u32(&doc, geom, "loop_cycles") +
        get_u32(&doc, geom, "coda_layers") == 106u);
    assert(get_u32(&doc, geom, "effective_steps") == 106u);
    assert(get_u32(&doc, geom, "loop_swa_window") == 128u);
    assert(get_u32(&doc, geom, "hidden_dimension") == 6144u);
    assert(get_u32(&doc, geom, "output_vocab_count") == 154880u);
    assert(get_u32(&doc, geom, "moe_expert_count") == 256u);
    assert(get_u32(&doc, geom, "moe_top_k") == 8u);
    assert(get_u32(&doc, geom, "tp_degree") == 16u);
    int32_t prec = SparkJsonFindObjectMember(&doc, meta, "precision_contract");
    assert(SparkJsonStringEquals(&doc, SparkJsonFindObjectMember(&doc, prec, "linear_weight_codec"), "bf16"));
    assert(SparkJsonStringEquals(&doc, SparkJsonFindObjectMember(&doc, prec, "expert_weight_codec"), "nvfp4"));
    assert(get_u32(&doc, prec, "expert_weight_codec_id") == 6u);
    assert(get_u32(&doc, prec, "expert_scale_group_size") == 16u);
    assert(SparkJsonStringEquals(&doc, SparkJsonFindObjectMember(&doc, prec, "kv_cache_codec"), "bf16"));
    bool fb = true;
    assert(SparkJsonGetBoolean(&doc, SparkJsonFindObjectMember(&doc, prec, "fallback_allowed"), &fb) == SPARK_STATUS_OK && !fb);
    int32_t src = SparkJsonFindObjectMember(&doc, meta, "source_model");
    assert(SparkJsonStringEquals(&doc, SparkJsonFindObjectMember(&doc, src, "id"), "zai-org/GLM-5.4"));
    char rev[128];
    uint32_t rev_len = 0u;
    assert(SparkJsonDecodeToBuffer(&doc, SparkJsonFindObjectMember(&doc, src, "revision"), rev, sizeof(rev), &rev_len) == SPARK_STATUS_OK);
    assert(rev_len == 64u);
    SparkJsonDocumentDestroy(&doc);
    check_make_dry_run();
    printf("PASS test_glm54_loop106_adapter (pure C11)\n");
    return 0;
}

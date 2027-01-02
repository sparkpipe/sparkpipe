#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "../tools/sparkpipe_river_launch.h"

static bool is_allowed_fleet(const char *f)
{
    return strcmp(f, "fleet0") == 0 || strcmp(f, "pod_1_2") == 0 || strcmp(f, "quad5090") == 0;
}

int main(void)
{
    SparkRiverLaunchProfile profiles[16];
    uint32_t count = 0u;
    assert(spark_rl_load_all("config/river_launch_profiles.json", profiles, 16u, &count) == 0);
    assert(count == 5u);
    for (uint32_t i = 0u; i < count; ++i) {
        const SparkRiverLaunchProfile *p = &profiles[i];
        for (uint32_t j = i + 1u; j < count; ++j) {
            assert(strcmp(p->profile_id, profiles[j].profile_id) != 0);
        }
        assert(is_allowed_fleet(p->target_fleet));
        assert(strncmp(p->stage_dir, "/srv/models/", 12u) == 0);
        assert(p->tp > 0u && p->layers > 0u && p->hidden_size > 0u && p->memory_pool_tib > 0.0);
        double min_tgt = floor(p->sota_b1_tok_s * 1.1 * 100.0 + 0.5) / 100.0;
        assert(p->target_b1_tok_s + 1e-9 >= min_tgt);
        if (strcmp(p->architecture, "River1ForCausalLM") == 0) {
            assert(p->has_mandatory_prefix_bos && p->mandatory_prefix_bos == 128000u);
            assert(p->engram_count == 2u && p->engram_layers[0] == 1u && p->engram_layers[1] == 30u);
        }
        char env[1024];
        assert(spark_rl_render_env(p, env, sizeof(env)) == 0);
        assert(strstr(env, "SPARKPIPE_NO_DIRECT_DOWNLOAD=1\n") != NULL);
        assert(strstr(env, p->model_id) != NULL && strstr(env, p->stage_dir) != NULL);
    }
    assert(spark_rl_find(profiles, count, "river-nonexistent-profile") == NULL);

    const SparkRiverLaunchProfile *bf16 = spark_rl_find(profiles, count, "river-decider-v0-bf16-tp2");
    const SparkRiverLaunchProfile *fp8 = spark_rl_find(profiles, count, "river-decider-v0-fp8-tp1");
    assert(bf16 != NULL && fp8 != NULL);
    assert(bf16->layers == 64u && bf16->output_vocab_size == 248077u);
    assert(fp8->vocab_size == 248320u && strcmp(fp8->driver_ref, "pr3277:SparkRiver27bDeviceStageModelAt") == 0);
    char env_fp8[1024];
    assert(spark_rl_render_env(fp8, env_fp8, sizeof(env_fp8)) == 0);
    assert(strstr(env_fp8, "SPARKPIPE_MODEL_ID=river-decider-v0\n") != NULL);
    assert(strstr(env_fp8, "SPARKPIPE_QUANT=FP8\n") != NULL);
    assert(strstr(env_fp8, "SPARKPIPE_TP=1\n") != NULL);
    assert(strstr(env_fp8, "SPARKPIPE_OUTPUT_VOCAB=248077\n") != NULL);
    assert(strstr(env_fp8, "SPARKPIPE_MANDATORY_PREFIX_BOS=") == NULL);
    assert(strstr(env_fp8, "SPARKPIPE_ENGRAM_LAYERS=") == NULL);

    const SparkRiverLaunchProfile *r2 = spark_rl_find(profiles, count, "river-1-base-nvfp4-2tb-tp16");
    const SparkRiverLaunchProfile *r5 = spark_rl_find(profiles, count, "river-1-base-fp8-5tb-tp32");
    assert(r2 != NULL && r5 != NULL);
    char env_2tb[1024];
    char env_5tb[1024];
    assert(spark_rl_render_env(r2, env_2tb, sizeof(env_2tb)) == 0);
    assert(spark_rl_render_env(r5, env_5tb, sizeof(env_5tb)) == 0);
    assert(strstr(env_2tb, "SPARKPIPE_MANDATORY_PREFIX_BOS=128000\n") != NULL);
    assert(strstr(env_2tb, "SPARKPIPE_ENGRAM_LAYERS=1,30\n") != NULL);
    assert(strstr(env_5tb, "SPARKPIPE_TP=32\n") != NULL && strstr(env_5tb, "SPARKPIPE_QUANT=FP8\n") != NULL);

    printf("PASS test_river_launch_configs (pure C11, 5 profiles)\n");
    return 0;
}

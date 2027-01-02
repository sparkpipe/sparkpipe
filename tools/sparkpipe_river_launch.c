#include "sparkpipe_river_launch.h"

static int32_t cmd_list(const SparkRiverLaunchProfile *list, uint32_t count)
{
    for (uint32_t i = 0u; i < count; ++i) {
        printf("%s\t%s\t%s\tTP%u\t%s\n", list[i].profile_id, list[i].model_id,
            list[i].quant, list[i].tp, list[i].target_fleet);
    }
    return 0;
}

static int32_t cmd_env(const SparkRiverLaunchProfile *list, uint32_t count, const char *pid)
{
    const SparkRiverLaunchProfile *p = spark_rl_find(list, count, pid);
    char out[1024];
    if (p == NULL || spark_rl_render_env(p, out, sizeof(out)) != 0) {
        return 2;
    }
    fputs(out, stdout);
    return 0;
}

int main(int argc, char **argv)
{
    SparkRiverLaunchProfile profiles[16];
    uint32_t count = 0u;
    const char *cfg = "config/river_launch_profiles.json";
    if (spark_rl_load_all(cfg, profiles, 16u, &count) != 0) {
        return 2;
    }
    if (argc == 2 && strcmp(argv[1], "--list") == 0) {
        return cmd_list(profiles, count);
    }
    if (argc == 3 && strcmp(argv[1], "--env") == 0) {
        return cmd_env(profiles, count, argv[2]);
    }
    return 2;
}

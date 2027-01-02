#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>
#include "skl2/include/spark_skl2_agx_mla.h"

static int run_skl2c_compile(const char *arch, const char *out_path)
{
    pid_t pid = fork();
    if (pid < 0)
        return -1;
    if (pid == 0) {
        char *const argv[] = {
            "./build/skl2c",
            "skl2/kernels/agx_splitk_mla.skl2",
            "--arch",
            (char *)arch,
            "-o",
            (char *)out_path,
            NULL
        };
        execv(argv[0], argv);
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0)
        return -1;
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : -1;
}

static int test_plan_split_bounds(void)
{
    SparkAgxMlaSplitSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.n_queries = 16u;
    sp.n_cand_blocks = 128u;
    sp.sm_scale = 0.08838835f;
    sp.codec = SPARK_AGX_MLA_CODEC_FP8;
    if (SparkAgxPlanSplit(&sp) != 0)
        return 1;
    if (sp.grid_x != 2u || sp.grid_y_splits != 40u || sp.reduce_grid_x != 16u)
        return 2;
    if (sp.block_words_u32 != SPARK_AGX_MLA_BLK_U32_8B)
        return 3;
    if ((uint32_t)(sp.cfg_packed & 0xFFFFu) != 128u)
        return 4;
    if ((uint32_t)((sp.cfg_packed >> 16u) & 0xFFFu) != 16u)
        return 5;

    sp.codec = SPARK_AGX_MLA_CODEC_FP4;
    if (SparkAgxPlanSplit(&sp) != 0 || sp.block_words_u32 != SPARK_AGX_MLA_BLK_U32_4B)
        return 6;

    sp.n_cand_blocks = 65536u;
    if (SparkAgxPlanSplit(&sp) == 0)
        return 7;

    sp.n_cand_blocks = 65535u;
    sp.n_queries = 4096u;
    if (SparkAgxPlanSplit(&sp) == 0)
        return 8;

    sp.n_queries = 4095u;
    if (SparkAgxPlanSplit(&sp) != 0)
        return 9;

    sp.n_queries = 0u;
    if (SparkAgxPlanSplit(&sp) == 0)
        return 10;

    sp.n_queries = 8u;
    sp.codec = 3u;
    if (SparkAgxPlanSplit(&sp) == 0)
        return 11;

    return 0;
}


static int run_cmd(char *const argv[]) {
  pid_t pid = fork();
  if (pid < 0) return -1;
  if (pid == 0) {
    execvp(argv[0], argv);
    _exit(127);
  }
  int st = 0;
  if (waitpid(pid, &st, 0) < 0) return -1;
  return (WIFEXITED(st) && WEXITSTATUS(st) == 0) ? 0 : 1;
}

static int test_agx_32k_smem_and_u32_red(void) {
    char tmp[] = "/tmp/skl2_32k_XXXXXX";
    if (!mkdtemp(tmp))
        return -1;
    char in_p[256], out_p[256];
    snprintf(in_p, sizeof in_p, "%s/t32k.skl2", tmp);
    snprintf(out_p, sizeof out_p, "%s/t32k.metal", tmp);
    FILE *fp = fopen(in_p, "wb");
    if (!fp)
        return -1;
    fputs(
        "kernel[32, 32] static_32k_u32_red(global u32* out_ptr, u32 val) {\n"
        "    shared u32 s_tile[8192];\n"
        "    reg u32 ln = lane_id();\n"
        "    sts32(s_tile, ln, val + ln);\n"
        "    warpsync();\n"
        "    reg u32 x = lds32(s_tile, ln);\n"
        "    reg u32 s = warp_sum_u32(x) ^ warp_max_u32(x) ^ warp_min_u32(x);\n"
        "    s = s ^ warp_or_u32(1 << ln) ^ warp_and_u32(0xFFFF0000 | (1 << ln));\n"
        "    if (ln == 0) { stg32(out_ptr, s); }\n"
        "}\n"
        "kernel[32, 32] dyn_30k_spills(global u32* out_ptr) {\n"
        "    shared u32 s_tile[7680];\n"
        "    reg u32 ln = lane_id();\n"
        "    sts32(s_tile, ln, dyn_lds32(ln));\n"
        "    barrier();\n"
        "    if (ln == 0) { stg32(out_ptr, lds32(s_tile, 0)); }\n"
        "}\n",
        fp);
    fclose(fp);
    char *const cmd[] = {"./build/skl2c", "--arch", "metal4.0", "-o", out_p, in_p, NULL};
    int rc = run_cmd(cmd);
    int ok = 0;
    if (rc == 0) {
        FILE *mf = fopen(out_p, "rb");
        if (mf) {
            fseek(mf, 0, SEEK_END);
            long sz = ftell(mf);
            fseek(mf, 0, SEEK_SET);
            char *buf = sz > 0 ? (char *)malloc((size_t)sz + 1u) : NULL;
            if (buf) {
                size_t n = fread(buf, 1u, (size_t)sz, mf);
                buf[n] = '\0';
                const char *k1 = strstr(buf, "kernel void static_32k_u32_red");
                const char *k2 = strstr(buf, "kernel void dyn_30k_spills");
                if (k1 && k2 && k2 > k1 && strstr(k1, "simd_sum(") && strstr(k1, "simd_max(") &&
                    strstr(k1, "simd_min(") && strstr(k1, "simd_and(") &&
                    strstr(k2, "_smem_spill") && (strstr(k1, "_smem_spill") == NULL || strstr(k1, "_smem_spill") > k2))
                    ok = 1;
                free(buf);
            }
            fclose(mf);
        }
    }
    unlink(in_p);
    unlink(out_p);
    rmdir(tmp);
    return ok ? 0 : -1;
}

int main(void)
{
    int rc = test_plan_split_bounds();
    if (rc != 0) {
        fprintf(stderr, "FAIL test_plan_split_bounds rc=%d\n", rc);
        return rc;
    }
    const char *m_out = "/tmp/test_agx_splitk_mla.metal";
    const char *c121 = "/tmp/test_agx_splitk_mla_121.cubin";
    const char *c120 = "/tmp/test_agx_splitk_mla_120.cubin";
    if (run_skl2c_compile("metal4.0", m_out) != 0) {
        fprintf(stderr, "FAIL skl2c metal4.0\n");
        return 20;
    }
    if (run_skl2c_compile("sm_121a", c121) != 0) {
        fprintf(stderr, "FAIL skl2c sm_121a\n");
        return 21;
    }
    if (run_skl2c_compile("sm_120a", c120) != 0) {
        fprintf(stderr, "FAIL skl2c sm_120a\n");
        return 22;
    }
    unlink(m_out);
    unlink(c121);
    unlink(c120);
    printf("PASS test_skl2_agx_splitk_mla (bounds + metal4.0/sm_121a/sm_120a)\n");
    if (test_agx_32k_smem_and_u32_red() != 0) return 9;
    return 0;
}

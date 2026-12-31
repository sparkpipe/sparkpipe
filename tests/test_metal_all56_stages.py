#!/usr/bin/env python3
"""Verify all 56 RAIS v1.2 models resolve valid Metal/DRY stage interfaces across TP={1,2,4,8},
reject invalid TP=7, and write unshifted row-strided teacher logits when logit_stride > vocab.
"""
import json
import os
import shlex
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tools.rais_score as rais_score  # noqa: E402

PROBE_C = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define main spark_metal_stage_run_main
#include "tools/metal_stage_run.c"
#undef main

static SparkDeviceStageRunnerResult g_mock_result;
static uint32_t g_mock_argmax[8];
static float g_mock_logprob[32];
static uint32_t g_mock_step_calls = 0u;

SparkStatus SparkDeviceStageRunnerResetSequence(SparkDeviceStageRunner *runner, uint32_t sequence)
{
    (void)runner;
    (void)sequence;
    return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceStageRunnerStep(SparkDeviceStageRunner *runner, const SparkDeviceStageRunnerBatch *batch,
    SparkDeviceStageRunnerResult *result)
{
    (void)runner;
    g_mock_step_calls++;
    for (uint32_t r = 0u; r < batch->rows; r++)
    {
        g_mock_argmax[r] = 100u + r;
        g_mock_logprob[r * 4u + 2u] = -0.25f * (float)(r + 1u);
    }
    g_mock_result.argmax = g_mock_argmax;
    g_mock_result.logprob = g_mock_logprob;
    *result = g_mock_result;
    return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceStageRunnerOpen(SparkDeviceStageRunner **runner, const SparkDeviceStageRunnerConfig *config)
{
    (void)runner; (void)config; return SPARK_STATUS_OK;
}
SparkStatus SparkDeviceStageRunnerInfoGet(const SparkDeviceStageRunner *runner, SparkDeviceStageRunnerInfo *info)
{
    (void)runner; memset(info, 0, sizeof(*info)); return SPARK_STATUS_OK;
}
void SparkDeviceStageRunnerClose(SparkDeviceStageRunner *runner) { (void)runner; }
uint64_t SparkDeviceStageRunnerDecodeBytes(const SparkDeviceStageRunner *runner, uint32_t context)
{
    (void)runner; (void)context; return 0u;
}
SparkStatus SparkDeviceStageRunnerKeepRows(SparkDeviceStageRunner *runner, const uint32_t *kept, uint32_t count)
{
    (void)runner; (void)kept; (void)count; return SPARK_STATUS_OK;
}
SparkStatus SparkDeviceStageRunnerKeepPath(SparkDeviceStageRunner *runner, const uint32_t *path, const uint32_t *begin, uint32_t count)
{
    (void)runner; (void)path; (void)begin; (void)count; return SPARK_STATUS_OK;
}
SparkStatus SparkDeviceCollectiveTb5Create(SparkDeviceCollective *collective, uint32_t degree, uint32_t rank, const char *const *hosts, uint16_t port)
{
    (void)collective; (void)degree; (void)rank; (void)hosts; (void)port; return SPARK_STATUS_OK;
}
void SparkDeviceCollectiveTb5Destroy(SparkDeviceCollective *collective) { (void)collective; }

static int TestStridedRunTeacher(const char *tmp_dir)
{
    const uint32_t vocab = 248077u;
    const uint32_t stride = 248080u;
    const uint32_t rows = 3u;
    uint32_t prompt_tokens[5] = { 10u, 20u, 30u, 40u, 50u };
    SparkTokenPrompt prompt = { .name = "stride_probe", .tokens = prompt_tokens, .count = 5u };
    Session session;
    RunOptions options;
    memset(&session, 0, sizeof(session));
    memset(&options, 0, sizeof(options));
    options.out = tmp_dir;
    options.prefill_rows = 8u;
    options.decode_positions = 1u;
    session.capacity = 8u;
    session.rows = (uint32_t *)calloc(8u, sizeof(uint32_t));
    session.positions = (uint32_t *)calloc(8u, sizeof(uint32_t));
    session.sequence = (uint32_t *)calloc(8u, sizeof(uint32_t));
    session.targets = (uint32_t *)calloc(8u, sizeof(uint32_t));

    float *buf = (float *)calloc((size_t)rows * stride, sizeof(float));
    uint32_t argmax_buf[8] = { 0 };
    float logprob_buf[32] = { 0 };
    for (uint32_t r = 0u; r < rows; r++)
    {
        for (uint32_t v = 0u; v < vocab; v++)
            buf[(size_t)r * stride + v] = (float)(r * 1000000u + v);
        for (uint32_t pad = vocab; pad < stride; pad++)
            buf[(size_t)r * stride + pad] = -999999.0f;
    }
    g_mock_result.logits = buf;
    g_mock_result.logit_stride = stride;
    g_mock_result.argmax = argmax_buf;
    g_mock_result.logprob = logprob_buf;

    int rc = RunTeacher(&session, &options, &prompt, vocab);
    free(session.rows); free(session.positions); free(session.sequence); free(session.targets);
    free(buf);
    if (rc != 0)
    {
        fprintf(stderr, "FAIL RunTeacher returned %d\n", rc);
        return 1;
    }

    char logits_path[4096];
    snprintf(logits_path, sizeof(logits_path), "%s/stride_probe.metal.logits", tmp_dir);
    FILE *fp = fopen(logits_path, "rb");
    if (!fp) { fprintf(stderr, "FAIL missing %s\n", logits_path); return 1; }
    const size_t total_floats = 4u * (size_t)vocab;
    float *read_back = (float *)malloc(total_floats * sizeof(float));
    size_t got = fread(read_back, sizeof(float), total_floats, fp);
    fclose(fp);
    if (got != total_floats)
    {
        fprintf(stderr, "FAIL short read %zu != %zu\n", got, total_floats);
        free(read_back);
        return 1;
    }
    for (uint32_t r = 0u; r < 3u; r++)
    {
        const float first_v = read_back[(size_t)r * vocab + 0u];
        const float last_v = read_back[(size_t)r * vocab + (vocab - 1u)];
        if (first_v != (float)(r * 1000000u) || last_v != (float)(r * 1000000u + vocab - 1u))
        {
            fprintf(stderr, "FAIL row %u stride corruption: first=%.1f last=%.1f\n", r, first_v, last_v);
            free(read_back);
            return 1;
        }
    }
    free(read_back);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3) return 2;
    const char *tmp_dir = argv[1];
    if (TestStridedRunTeacher(tmp_dir) != 0) return 1;

    const uint32_t valid_tps[4] = { 1u, 2u, 4u, 8u };
    for (int i = 2; i < argc; i++)
    {
        const char *slug = argv[i];
        for (int t = 0; t < 4; t++)
        {
            const uint32_t tp = valid_tps[t];
            const SparkStageRunnerModelInterface *m = RunModel(slug, tp);
            if (m == 0)
            {
                fprintf(stderr, "FAIL model %s returned NULL for TP=%u\n", slug, tp);
                return 1;
            }
            if (m->abi_version != SPARK_STAGE_RUNNER_MODEL_ABI_VERSION)
            {
                fprintf(stderr, "FAIL model %s TP=%u ABI=%u != %u\n", slug, tp, m->abi_version, SPARK_STAGE_RUNNER_MODEL_ABI_VERSION);
                return 1;
            }
            if (!m->open || !m->close || !m->step || !m->bind_device || !m->attach_kv)
            {
                fprintf(stderr, "FAIL model %s TP=%u missing core vtable pointer\n", slug, tp);
                return 1;
            }
            if (!m->keep_rows)
            {
                fprintf(stderr, "FAIL model %s TP=%u missing keep_rows vtable pointer\n", slug, tp);
                return 1;
            }
            const uint32_t vocab = RunModelOutputVocabulary(m);
            if (vocab == 0u)
            {
                fprintf(stderr, "FAIL model %s TP=%u has 0 output vocabulary\n", slug, tp);
                return 1;
            }
        }
        if (RunModel(slug, 7u) != 0)
        {
            fprintf(stderr, "FAIL model %s accepted invalid non-divisor TP=7\n", slug);
            return 1;
        }
    }
    printf("PASS all %d RAIS v1.2 models verified across TP={1,2,4,8}, TP=7 rejected, and RunTeacher row-stride verified\n", argc - 2);
    return 0;
}
"""


def main() -> int:
    basket = list(rais_score.BASKETS[rais_score.DEFAULT_BASKET_ID]["weights"].keys())
    assert len(basket) == 56, f"expected 56 models, got {len(basket)}"

    missing_cat = [s for s in basket if s not in rais_score.MODEL_SPECS]
    if missing_cat:
        print(f"FAIL basket models missing from MODEL_SPECS: {missing_cat}", file=sys.stderr)
        return 1

    metal_objs = sorted(str(p) for p in (ROOT / "build" / "metal").glob("*_device_stage.o"))
    if len(metal_objs) < 20:
        subprocess.run(["make", "build/metal_stage_run"], cwd=str(ROOT), check=True)
        metal_objs = sorted(str(p) for p in (ROOT / "build" / "metal").glob("*_device_stage.o"))

    fam_inc = [f"-I{p}" for p in sorted((ROOT / "model-families").glob("*/include"))]

    with tempfile.TemporaryDirectory(prefix="sp_all56_") as tmp:
        c_path = os.path.join(tmp, "probe_all56.c")
        bin_path = os.path.join(tmp, "probe_all56")
        with open(c_path, "w", encoding="utf-8") as fh:
            fh.write(PROBE_C)
        cmd = [
            *shlex.split(os.environ.get("CC", "cc")), "-std=c11", "-O2", "-D_GNU_SOURCE", "-D_FILE_OFFSET_BITS=64",
            "-I.", "-Iinclude", "-Isrc", *fam_inc,
            c_path,
            str(ROOT / "tools/token_prompts.c"),
            str(ROOT / "src/spark_speculation_lookup_draft.c"),
            str(ROOT / "src/spark_speculation_frame.c"),
            str(ROOT / "src/spark_speculation_tree_frame.c"),
            str(ROOT / "src/spark_sha256.c"),
            str(ROOT / "runtime/named_pack.c"),
            str(ROOT / "runtime/json.c"),
            str(ROOT / "runtime/filesystem.c"),
            str(ROOT / "inference/runner/device_stage_model.c"),
            str(ROOT / "inference/runner/device_ops.c"),
            str(ROOT / "inference/runner/device_layers.c"),
            str(ROOT / "inference/runner/device_indexer.c"),
            *metal_objs,
            str(ROOT / "runtime/device/device.c"),
            str(ROOT / "runtime/device/program.c"),
            str(ROOT / "runtime/device/host/device_host.c"),
            "-lm", "-ldl", "-pthread",
            "-o", bin_path,
        ]
        subprocess.run(cmd, cwd=str(ROOT), check=True)
        proc = subprocess.run([bin_path, tmp, *basket], cwd=str(ROOT), capture_output=True, text=True)
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        return proc.returncode


if __name__ == "__main__":
    sys.exit(main())

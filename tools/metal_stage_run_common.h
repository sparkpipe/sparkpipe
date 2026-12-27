#pragma once

#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "inference/runner/device_stage_model.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_beam_device_stage.h"
#include "sparkpipe/spark_dsv41_flash_device_stage.h"
#include "sparkpipe/spark_ergo_device_stage.h"
#include "sparkpipe/spark_ernie55_device_stage.h"
#include "sparkpipe/spark_gemma4_device_stage.h"
#include "sparkpipe/spark_gigachat4_device_stage.h"
#include "sparkpipe/spark_glm52_device_stage.h"
#include "sparkpipe/spark_glm5_next_device_stage.h"
#include "sparkpipe/spark_hy4_device_stage.h"
#include "sparkpipe/spark_inkling2_device_stage.h"
#include "sparkpipe/spark_k3_device_stage.h"
#include "sparkpipe/spark_keye_vl_device_stage.h"
#include "sparkpipe/spark_ling_device_stage.h"
#include "sparkpipe/spark_longcat_device_stage.h"
#include "sparkpipe/spark_mimo26_device_stage.h"
#include "sparkpipe/spark_minimax_m3_device_stage.h"
#include "sparkpipe/spark_mistral4_device_stage.h"
#include "sparkpipe/spark_motif_device_stage.h"
#include "sparkpipe/spark_muse_spark_device_stage.h"
#include "sparkpipe/spark_nemotron_h_device_stage.h"
#include "sparkpipe/spark_qwen38_device_stage.h"
#include "sparkpipe/spark_raon1_device_stage.h"
#include "sparkpipe/spark_speculation_frame.h"
#include "sparkpipe/spark_speculation_lookup_draft.h"
#include "sparkpipe/spark_speculation_tree_frame.h"
#include "sparkpipe/spark_step5_device_stage.h"
#include "sparkpipe/spark_weight_codec.h"
#include "tools/token_prompts.h"

#define RUN_MAX_CONTEXT 9216u
#define RUN_STATE_BUDGET (16ull << 30)
#define RUN_LADDER_STATE_BUDGET (96ull << 30)
#define RUN_LADDER_MAX 16u
#define RUN_PROMPT_STRIDE 331u
#define RUN_LOOKUP_GRAM 3u
#define RUN_LOOKUP_MAX_MATCH 64u
#define RUN_LOOKUP_BUCKETS 4096u
#define RUN_LOOKUP_CANDIDATES 64u
#define RUN_TREE_MATCHES 8u
#define RUN_FRAME_SIZES 7u
#define RUN_WEIGHT_SEGMENT_BYTES (1ull << 30)
#define MSR_ARENA_BYTES (256ull << 20)

static const uint32_t run_frame_sizes[RUN_FRAME_SIZES] = { 1u, 2u, 4u, 8u, 16u, 32u, 64u };
static uint8_t *g_msr_base;
static size_t g_msr_used;

static bool msr_init_arena(void) {
    if (!g_msr_base)
        g_msr_base = calloc(1u, MSR_ARENA_BYTES);
    return g_msr_base != 0;
}

static void *msr_take(size_t n, size_t elem) {
    if (!msr_init_arena())
        return 0;
    size_t b = ((n * elem) + 63u) & ~(size_t)63u;
    if (b > MSR_ARENA_BYTES - g_msr_used)
        return 0;
    uint8_t *r = g_msr_base + g_msr_used;
    g_msr_used += b;
    return memset(r, 0, b);
}

static void msr_destroy_arena(void) {
    free(g_msr_base);
    g_msr_base = 0;
    g_msr_used = 0;
}

static void SortU64(uint64_t *a, uint32_t n) {
    for (uint32_t i = 1u; i < n; ++i) {
        uint64_t v = a[i];
        uint32_t j = i;
        for (; j && a[j - 1u] > v; --j)
            a[j] = a[j - 1u];
        a[j] = v;
    }
}

static void SortF64(double *a, uint32_t n) {
    for (uint32_t i = 1u; i < n; ++i) {
        double v = a[i];
        uint32_t j = i;
        for (; j && a[j - 1u] > v; --j)
            a[j] = a[j - 1u];
        a[j] = v;
    }
}

static void DumpU32Json(FILE *f, const uint32_t *v, uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i)
        fprintf(f, "%s%u", i ? "," : "", v[i]);
}

static void DumpF32Json(FILE *f, const float *v, uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i)
        fprintf(f, "%s%.9g", i ? "," : "", v[i]);
}

typedef const SparkStageRunnerModelInterface *(*RunModelGetter)(void);
typedef const SparkStageRunnerModelInterface *(*RunModelAt)(uint32_t tp_degree);

static const RunModelGetter run_models[] = {
    SparkQwen38_27bDeviceStageModel, SparkDaisyrose27bDeviceStageModel, SparkMimo26DistillQwen9bDeviceStageModel,
    SparkGemma4_26bDeviceStageModel, SparkGemma4_31bDeviceStageModel, SparkMuseGlimmerDeviceStageModel,
    SparkQwen38FlashDeviceStageModel, SparkQwen35_4bDeviceStageModel, SparkQwen35_2bDeviceStageModel
};

static const RunModelAt run_models_at[] = {
    SparkQwen38_27bDeviceStageModelAt, SparkDaisyrose27bDeviceStageModelAt,
    SparkMimo26DistillQwen9bDeviceStageModelAt, SparkQwen38FlashDeviceStageModelAt,
    SparkGemma4_26bDeviceStageModelAt, SparkGemma4_31bDeviceStageModelAt, SparkGemma4_12bDeviceStageModelAt,
    SparkGemma4_E4bDeviceStageModelAt, SparkMuseGlimmerDeviceStageModelAt, SparkLagunaDeviceStageModelAt,
    SparkKexaone2DeviceStageModelAt, SparkDeepSeekProverV2_7bDeviceStageModelAt,
    SparkJoyAiVlInteractionDeviceStageModelAt, SparkAion10Instruct23bDeviceStageModelAt,
    SparkLing3FlashDeviceStageModelAt, SparkLing3FinDeviceStageModelAt, SparkLing31FlashDeviceStageModelAt,
    SparkLing32FlashDeviceStageModelAt,
    SparkLing33FlashDeviceStageModelAt, SparkLingSante31FlashDeviceStageModelAt, SparkLing32AirDeviceStageModelAt,
    SparkLingSante31AirVlDeviceStageModelAt, SparkSolarOpen2DeviceStageModelAt, SparkGlm53FlashDeviceStageModelAt,
    SparkSage21FlashDeviceStageModelAt, SparkHy4DeviceStageModelAt, SparkHy4FlashDeviceStageModelAt,
    SparkMimo26FlashDeviceStageModelAt, SparkMimo26ProDeviceStageModelAt, SparkGlm53FullDeviceStageModelAt,
    SparkAxk2DeviceStageModelAt, SparkDsv41FlashDeviceStageModelAt, SparkDeepSeekV4ProDeviceStageModelAt,
    SparkK3DeviceStageModelAt, SparkK31ProDeviceStageModelAt, SparkMotif3DeviceStageModelAt,
    SparkQwen38MaxDeviceStageModelAt, SparkInternS2_397bDeviceStageModelAt, SparkQwen4_35bDeviceStageModelAt,
    SparkKeyeVl671bDeviceStageModelAt, SparkDeepSeekProverV2_671bDeviceStageModelAt,
    SparkGigaChat4_708bDeviceStageModelAt, SparkGigaChat4_37bDeviceStageModelAt, SparkBeamDeviceStageModelAt,
    SparkMistral4DeviceStageModelAt, SparkErgoDeviceStageModelAt, SparkMuseSparkDeviceStageModelAt,
    SparkMinimaxM31FlashDeviceStageModelAt, SparkStep5PreviewDeviceStageModelAt, SparkErnie55FlashDeviceStageModelAt,
    SparkRaon1MiniDeviceStageModelAt, SparkRaon1NanoDeviceStageModelAt, SparkNemotron35SuperVlDeviceStageModelAt,
    SparkNemotron3NanoOmniDeviceStageModelAt, SparkInkling2SmallDeviceStageModelAt,
    SparkInkling2MiniDeviceStageModelAt, SparkLongcatFlashOmniDeviceStageModelAt
};

typedef struct RunOutputVocabulary {
    const char *model;
    uint32_t vocabulary;
} RunOutputVocabulary;

static uint32_t RunModelOutputVocabulary(const SparkStageRunnerModelInterface *model) {
    static const RunOutputVocabulary pfx[] = {
        { "ling", 157153u }, { "gemma", 262144u }, { "qwen3.8-", 248077u }, { "qwen3.5-", 248070u },
        { "glm-5.3-", 154856u }, { "hy4-", 120832u }, { "deepseek-v4", 129280u }, { "kimi-k3", 163840u },
        { "gigachat4-", 128256u }, { "raon-1-", 259840u }, { "nemotron-3", 131072u }, { "inkling-2-", 201024u }
    };
    static const RunOutputVocabulary exact[] = {
        { "daisyrose-27b", 248077u }, { "mimo-v2.6-distill-qwen-9b", 248077u }, { "qwen4-35b-a3b", 248077u },
        { "intern-s2-397b", 251392u }, { "deepseek-prover-v2-7b", 102400u }, { "joyai-vl-interaction", 151936u },
        { "aion-1.0-instruct-2.3b", 200029u }, { "muse-glimmer-30b", 202048u }, { "mimo-v2.6-flash", 151675u },
        { "mimo-v2.6-pro", 151675u }, { "laguna-s-2.1", 100352u }, { "k-exaone-2.0", 153600u },
        { "solar-open-2", 196608u }, { "sage-s2.1-flash", 154856u }, { "ax-k2", 163840u }, { "motif-3", 220160u },
        { "keye-vl-671b", 129280u }, { "deepseek-prover-v2-671b", 129280u }, { "beam-1.0-501b", 151936u },
        { "mistral-large-4", 204800u }, { "amazon-ergo", 262144u }, { "muse-spark", 202048u },
        { "minimax-m3.1-flash", 200064u }, { "step-5-preview", 128896u }, { "ernie-5.5-flash", 201216u },
        { "longcat-flash-omni", 131072u }
    };
    for (size_t i = 0; i < 12u; ++i)
        if (!strncmp(model->weightd_model, pfx[i].model, strlen(pfx[i].model)))
            return pfx[i].vocabulary;
    for (size_t i = 0; i < 26u; ++i)
        if (!strcmp(model->weightd_model, exact[i].model))
            return exact[i].vocabulary;
    return 0u;
}

static const char *RunModelCanonical(const char *name) {
    static const char *const map[][2] = {
        { "glm-5.3", "glm-5.3-full" }, { "a.x-k2", "ax-k2" }, { "gemma-4-31b", "gemma4-31b" },
        { "gemma-4-26b-a4b", "gemma4-26b-a4b" }, { "gigachat4_708b", "gigachat4-708b-a41b" },
        { "gigachat4_37b", "gigachat4-37b-a4b" }
    };
    for (size_t i = 0; name && i < 6u; ++i)
        if (!strcmp(name, map[i][0]))
            return map[i][1];
    return name;
}

static const SparkStageRunnerModelInterface *RunModel(const char *name, uint32_t tp) {
    uint32_t eff = tp > 1u ? tp : 1u;
    name = RunModelCanonical(name);
    for (size_t i = 0; name && i < sizeof(run_models_at) / sizeof(run_models_at[0]); ++i)
        if (!strcmp(name, run_models_at[i](1u)->weightd_model))
            return run_models_at[i](eff);
    if (tp > 1u)
        return 0;
    if (!name)
        return run_models[0]();
    for (size_t i = 0; i < 9u; ++i)
        if (!strcmp(name, run_models[i]()->weightd_model))
            return run_models[i]();
    return 0;
}

typedef struct Session {
    SparkDeviceStageRunner *runner;
    uint32_t *rows;
    uint32_t *positions;
    uint32_t *sequence;
    uint32_t *targets;
    uint32_t *kept;
    uint32_t *parents;
    uint32_t capacity;
    uint32_t layers;
    uint32_t tree_verify;
    SparkDeviceBuffer routes;
    uint16_t *pinned;
    uint32_t pinned_positions;
    uint32_t pinned_width;
} Session;

typedef struct MsrStepReq {
    const uint32_t *tokens;
    const uint32_t *targets;
    uint32_t sequence;
    uint32_t first;
    uint32_t count;
    uint32_t head_all;
} MsrStepReq;

static SparkStatus FillPinnedBatch(Session *s, uint32_t first, uint32_t cnt, SparkDeviceStageRunnerBatch *b) {
    uint32_t *dst = s->routes.host;
    uint32_t w = s->pinned_width;
    if (first + cnt > s->pinned_positions)
        return SPARK_STATUS_INVALID_ARGUMENT;
    for (uint32_t l = 0; l < s->layers; ++l)
        for (uint32_t r = 0; r < cnt; ++r)
            for (uint32_t k = 0; k < w; ++k)
                dst[((uint64_t)l * cnt + r) * w + k] =
                    s->pinned[((uint64_t)l * s->pinned_positions + first + r) * w + k];
    b->route_override = (const uint32_t *)(uintptr_t)s->routes.device;
    b->route_override_width = w;
    return SPARK_STATUS_OK;
}

static SparkStatus SessionStepReq(Session *s, const MsrStepReq *q, SparkDeviceStageRunnerResult *res) {
    SparkDeviceStageRunnerBatch b;
    for (uint32_t r = 0; r < q->count; ++r) {
        s->positions[r] = q->first + r;
        s->sequence[r] = q->sequence;
        s->rows[r] = r;
        s->targets[r] = q->targets ? q->targets[r] : 0u;
    }
    memset(&b, 0, sizeof(b));
    b.rows = q->count;
    b.token_ids = q->tokens;
    b.positions = s->positions;
    b.sequence_of_row = s->sequence;
    b.head_rows = q->head_all ? q->count : 1u;
    b.head_row_index = q->head_all ? s->rows : s->rows + (q->count - 1u);
    b.targets = q->targets ? s->targets : 0;
    if (s->pinned) {
        SparkStatus st = FillPinnedBatch(s, q->first, q->count, &b);
        if (st != SPARK_STATUS_OK)
            return st;
    }
    return SparkDeviceStageRunnerStep(s->runner, &b, res);
}

static SparkStatus SessionStepOne(Session *s, const uint32_t *tok, uint32_t pos, SparkDeviceStageRunnerResult *res) {
    MsrStepReq q = { tok, 0, 0u, pos, 1u, 0u };
    return SessionStepReq(s, &q, res);
}

static SparkStatus SessionPrefillSeq(Session *s, uint32_t seq, const uint32_t *toks, uint32_t cnt, uint32_t *next) {
    SparkDeviceStageRunnerResult res;
    SparkStatus st = SPARK_STATUS_OK;
    uint32_t chunk = s->capacity;
    for (uint32_t f = 0; st == SPARK_STATUS_OK && f < cnt; f += chunk) {
        uint32_t rows = cnt - f < chunk ? cnt - f : chunk;
        MsrStepReq q = { toks + f, 0, seq, f, rows, 0u };
        st = SessionStepReq(s, &q, &res);
        if (st == SPARK_STATUS_OK && next)
            *next = res.argmax[0];
    }
    return st;
}

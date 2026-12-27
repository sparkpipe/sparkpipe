#ifndef SPARKPIPE_INFERENCE_RUNNER_DEVICE_STAGE_C_H
#define SPARKPIPE_INFERENCE_RUNNER_DEVICE_STAGE_C_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "inference/runner/device_layers.h"
#include "sparkpipe/spark_error_site.h"

#define SPARK_DEVICE_STAGE_MAX_SLICES 64u
#define SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, plan) \
    SparkStageAppendSlices((slices), (count), (plan), (uint32_t)(sizeof(plan) / sizeof((plan)[0])))
#define SPARK_TRY(s, expr) \
    do { \
        if ((s) == SPARK_STATUS_OK) { \
            (s) = (expr); \
        } \
    } while (0)

typedef struct SparkDeviceHyper {
    SparkTensor fn, base, scale;
} SparkDeviceHyper;

typedef struct SparkDeviceFrame {
    SparkDeviceStepTensors t;
    SparkDeviceQueue *queue;
} SparkDeviceFrame;

typedef struct SparkDeviceStageBase {
    SparkDeviceStage stage;
    SparkDeviceStageShape shape;
} SparkDeviceStageBase;

typedef struct SparkDeviceStageSpec {
    uint32_t state_bytes;
    uint32_t tree_verify;
    void (*pre_init)(void *state, const void *variant);
    void (*shapes)(void *state);
    SparkStatus (*configure)(void *state, const SparkStageRunnerModelOpen *request);
    uint32_t (*recurrent_pools)(const void *state, SparkDeviceStageRecurrentPlan *pools);
    uint32_t (*scratch_slices)(void *state, SparkDeviceStageSlice *slices);
    SparkStatus (*after_reserve)(void *state, const SparkStageRunnerModelOpen *request);
    SparkStatus (*bind_weights)(void *state, const SparkStageRunnerDeviceWeights *weights);
    void (*after_allocate)(void *state);
    uint32_t (*tree_verify_fn)(const void *state);
} SparkDeviceStageSpec;

typedef struct SparkStageRoutedScratchCtx {
    SparkDeviceExpertsScratch *scratch;
    uint64_t routes;
    uint64_t inter;
    uint64_t width;
    SparkDeviceStageSlice *slices;
    uint32_t count;
} SparkStageRoutedScratchCtx;

typedef struct SparkStageDeltaScratchCtx {
    const SparkDeviceStage *stage;
    const SparkDeviceChannelDeltaShape *shape;
    uint32_t kda_layers;
    uint64_t low_rank;
    SparkDeviceChannelDeltaScratch *scratch;
    SparkDeviceStageSlice *slices;
    uint32_t count;
} SparkStageDeltaScratchCtx;

typedef struct SparkStageHyperBindCtx {
    SparkDeviceStage *stage;
    const SparkStageRunnerDeviceWeights *weights;
    const char *prefix;
    const char *sep;
    uint32_t mixes;
    uint32_t residual;
    uint32_t scales;
    SparkDeviceHyper *hyper;
} SparkStageHyperBindCtx;

typedef struct SparkStageExpertBindCtx {
    SparkDeviceStage *stage;
    const SparkStageRunnerDeviceWeights *weights;
    uint32_t index;
    const char *name;
    const char *kind;
    const char *scale_sep;
    const char *scale_kind;
    uint32_t codec;
    uint32_t scale_group;
    uint32_t experts;
    uint32_t top_k;
    uint64_t values_bytes;
    uint64_t scale_bytes;
    SparkDeviceExpertMatrix *matrix;
} SparkStageExpertBindCtx;

typedef struct SparkStageLinearCtx {
    SparkDeviceStage *stage;
    SparkDeviceQueue *queue;
    SparkTensor x;
    SparkTensor w;
    SparkTensor y;
    uint32_t rows;
    uint32_t input_dim;
    uint32_t output_dim;
    uint32_t output_f32;
} SparkStageLinearCtx;

typedef struct SparkStageNormCfg {
    uint32_t rows;
    uint32_t width;
    float epsilon;
    uint32_t round_first;
    uint32_t has_addend;
    uint32_t weightless;
} SparkStageNormCfg;

typedef struct SparkStageHyperExpandCtx {
    SparkDeviceStage *stage;
    SparkDeviceQueue *queue;
    SparkTensor hidden;
    SparkTensor streams;
    uint32_t rows;
    uint32_t stream_count;
    uint32_t width;
} SparkStageHyperExpandCtx;

typedef struct SparkStageRouteSigmoidCtx {
    SparkDeviceStage *stage;
    SparkDeviceQueue *queue;
    SparkTensor normed;
    SparkTensor router;
    SparkTensor bias;
    SparkTensor logits;
    SparkDeviceExpertsScratch *scratch;
    uint32_t rows;
    uint32_t hidden;
    uint32_t experts;
    uint32_t local_experts;
    uint32_t top_k;
    uint32_t tp_degree;
    float scale;
    uint32_t tree_sum;
    uint32_t groups;
    uint32_t topk_groups;
    uint32_t score;
    uint32_t combine_width;
    SparkRouteParams *out_route;
} SparkStageRouteSigmoidCtx;

typedef struct SparkStageKeepAttnCtx {
    SparkDeviceStage *stage;
    void *queue;
    const SparkStageRunnerStep *step;
    const uint32_t *kept;
    uint32_t layers;
    const SparkDeviceAttentionShape *(*shape_of)(const void *state, uint32_t index);
    const void *state;
} SparkStageKeepAttnCtx;

typedef struct SparkStageKeepIndexCtx {
    SparkDeviceStage *stage;
    void *queue;
    const SparkStageRunnerStep *step;
    const uint32_t *kept;
    uint32_t index_layers;
    uint32_t index_dim;
} SparkStageKeepIndexCtx;

static inline uint64_t SparkStageMax(uint64_t a, uint64_t b)
{
    return a > b ? a : b;
}
#define SparkDeviceStageMax SparkStageMax

static inline uint32_t SparkStageAppendSlices(
    SparkDeviceStageSlice *slices,
    uint32_t count,
    const SparkDeviceStageSlice *plan,
    uint32_t plan_count)
{
    if (count > SPARK_DEVICE_STAGE_MAX_SLICES ||
        plan_count > SPARK_DEVICE_STAGE_MAX_SLICES - count) {
        return SPARK_DEVICE_STAGE_MAX_SLICES + 1u;
    }
    for (uint32_t index = 0u; index < plan_count; index++) {
        slices[count++] = plan[index];
    }
    return count;
}
#define SparkDeviceStageAppendSlicesN SparkStageAppendSlices

static inline uint32_t SparkStageExpertsScratch(
    const SparkDeviceStage *stage,
    const SparkDeviceExpertsShape *shape,
    SparkDeviceExpertsScratch *scratch,
    SparkDeviceStageSlice *slices,
    uint32_t count)
{
    SparkTensor *targets[] = {
        &scratch->routed, &scratch->logits, &scratch->experts,
        &scratch->weights, &scratch->normed, &scratch->gate_up,
        &scratch->act, &scratch->out, &scratch->sorted
    };
    const uint32_t n = (uint32_t)(sizeof(targets) / sizeof(targets[0]));
    if (count > SPARK_DEVICE_STAGE_MAX_SLICES ||
        n > SPARK_DEVICE_STAGE_MAX_SLICES - count) {
        return SPARK_DEVICE_STAGE_MAX_SLICES + 1u;
    }
    for (uint32_t i = 0u; i < n; i++) {
        slices[count++] = (SparkDeviceStageSlice){
            SparkDeviceExpertsScratchBytes(stage, shape, i),
            targets[i]
        };
    }
    return count;
}
#define SparkDeviceStageAppendExpertsScratch SparkStageExpertsScratch

static inline uint32_t SparkStageRoutedScratch(const SparkStageRoutedScratchCtx *c)
{
    SparkDeviceExpertsScratch *s = c->scratch;
    const SparkDeviceStageSlice plan[] = {
        { c->routes * sizeof(uint32_t), &s->experts },
        { c->routes * sizeof(float), &s->weights },
        { c->routes * 2u * c->inter * 2u, &s->gate_up },
        { c->routes * c->inter * 2u, &s->act },
        { c->routes * c->width * 2u, &s->out },
        { (c->routes + 1u) * c->width * 2u, &s->sorted }
    };
    return SPARK_DEVICE_STAGE_APPEND_SLICES(c->slices, c->count, plan);
}
#define SparkDeviceStageAppendRoutedScratch(s_, r_, in_, w_, sl_, cn_) \
    SparkStageRoutedScratch(&(const SparkStageRoutedScratchCtx){ \
        (s_), (r_), (in_), (w_), (sl_), (cn_) })

static inline uint32_t SparkStageDeltaScratch(const SparkStageDeltaScratchCtx *c)
{
    const uint64_t rows = c->stage->max_rows;
    const uint64_t width = SparkDeviceChannelDeltaWidth(c->shape);
    SparkDeviceChannelDeltaScratch *s = c->scratch;
    const SparkDeviceStageSlice plan[] = {
        { rows * 3u * width * sizeof(uint16_t), &s->qkv },
        { rows * c->shape->heads * sizeof(uint16_t), &s->beta },
        { rows * c->low_rank * sizeof(uint16_t), &s->low },
        { rows * width * sizeof(uint16_t), &s->decay },
        { rows * width * sizeof(uint16_t), &s->gate },
        { SparkOpsChannelDeltaScratchBytes(c->stage->max_rows, c->shape->heads, c->shape->dimension), &s->delta },
        { rows * width * sizeof(uint16_t), &s->core },
        { rows * width * sizeof(uint16_t), &s->gated },
        { SparkDeviceChannelDeltaKeepBytes(c->shape, c->stage->verify_rows, c->kda_layers), &s->keep }
    };
    return SPARK_DEVICE_STAGE_APPEND_SLICES(c->slices, c->count, plan);
}
#define SparkDeviceStageAppendChannelDeltaScratch(st_, sh_, kl_, lr_, sc_, sl_, cn_) \
    SparkStageDeltaScratch(&(const SparkStageDeltaScratchCtx){ \
        (st_), (sh_), (kl_), (lr_), (sc_), (sl_), (cn_) })

static inline SparkStatus SparkStageCheckWeights(
    SparkDeviceStage *stage,
    const SparkStageRunnerDeviceWeights *weights)
{
    if (weights == 0 || weights->pack_address == 0u || weights->pack_bytes != stage->pack_bytes) {
        return SparkDeviceStageRefuse(
            stage,
            SPARK_STATUS_INVALID_ARGUMENT,
            "bind_device needs the device mapping of the whole rank pack");
    }
    return SPARK_STATUS_OK;
}
#define SparkDeviceStageCheckWeights SparkStageCheckWeights

static inline SparkStatus SparkStageBindHyper(const SparkStageHyperBindCtx *c)
{
    char name[128];
    SparkStatus status;
    snprintf(name, sizeof(name), "%s%sfn", c->prefix, c->sep);
    status = SparkDeviceStageTensor(
        c->stage, c->weights, name, "f32",
        (uint64_t)c->mixes * c->residual * sizeof(float), &c->hyper->fn);
    snprintf(name, sizeof(name), "%s%sbase", c->prefix, c->sep);
    SPARK_TRY(status, SparkDeviceStageTensor(
        c->stage, c->weights, name, "f32",
        (uint64_t)c->mixes * sizeof(float), &c->hyper->base));
    snprintf(name, sizeof(name), "%s%sscale", c->prefix, c->sep);
    SPARK_TRY(status, SparkDeviceStageTensor(
        c->stage, c->weights, name, "f32",
        (uint64_t)c->scales * sizeof(float), &c->hyper->scale));
    return status;
}
#define SparkDeviceStageBindHyper(st_, wt_, pf_, sp_, mx_, rs_, sc_, hy_) \
    SparkStageBindHyper(&(const SparkStageHyperBindCtx){ \
        (st_), (wt_), (pf_), (sp_), (mx_), (rs_), (sc_), (hy_) })

static inline SparkStatus SparkStageBindLayerHyper(uint32_t index, const SparkStageHyperBindCtx *c)
{
    char full[64];
    SparkStageHyperBindCtx sub = *c;
    snprintf(full, sizeof(full), "layers.%u.%s", index, c->prefix);
    sub.prefix = full;
    return SparkStageBindHyper(&sub);
}
#define SparkDeviceStageBindLayerHyper(st_, wt_, ix_, pf_, sp_, mx_, rs_, sc_, hy_) \
    SparkStageBindLayerHyper((ix_), &(const SparkStageHyperBindCtx){ \
        (st_), (wt_), (pf_), (sp_), (mx_), (rs_), (sc_), (hy_) })

static inline SparkStatus SparkStageBindExpert(const SparkStageExpertBindCtx *c)
{
    char scale_name[64];
    SparkStatus status = SparkDeviceStageLayerTensor(
        c->stage, c->weights, c->index, c->name, c->kind, c->values_bytes, &c->matrix->values);
    c->matrix->codec = c->codec;
    c->matrix->scale_group = c->scale_group;
    snprintf(scale_name, sizeof(scale_name), "%s%sscale", c->name, c->scale_sep);
    SPARK_TRY(status, SparkDeviceStageLayerTensor(
        c->stage, c->weights, c->index, scale_name, c->scale_kind, c->scale_bytes, &c->matrix->scale));
    if (status == SPARK_STATUS_OK) {
        SparkDeviceStageNoteRouted(
            c->stage, c->matrix->values.bytes + c->matrix->scale.bytes, c->experts, c->top_k);
    }
    return status;
}
#define SparkDeviceStageBindExpertMatrix(st_, wt_, ix_, nm_, kd_, ss_, sk_, cd_, sg_, ex_, tk_, vb_, sb_, mx_) \
    SparkStageBindExpert(&(const SparkStageExpertBindCtx){ \
        (st_), (wt_), (ix_), (nm_), (kd_), (ss_), (sk_), (cd_), (sg_), (ex_), (tk_), (vb_), (sb_), (mx_) })

#define SparkDeviceStageBindExpertMxfp4(st_, wt_, ix_, nm_, ss_, ex_, tk_, rw_, cl_, gp_, mx_) \
    SparkStageBindExpert(&(const SparkStageExpertBindCtx){ \
        (st_), (wt_), (ix_), (nm_), "mxfp4_e2m1", (ss_), "e8m0", \
        SPARK_WEIGHT_CODEC_MXFP4_E2M1, 0u, (ex_), (tk_), \
        (uint64_t)(ex_) * (rw_) * ((cl_) / 2u), \
        (uint64_t)(ex_) * (rw_) * ((cl_) / (gp_)), (mx_) })

#define SparkDeviceStageBindExpertFp8(st_, wt_, ix_, nm_, ex_, tk_, rw_, cl_, sb_, mx_) \
    SparkStageBindExpert(&(const SparkStageExpertBindCtx){ \
        (st_), (wt_), (ix_), (nm_), "fp8", "_", "f32", \
        SPARK_WEIGHT_CODEC_FP8_E4M3, 0u, (ex_), (tk_), \
        (uint64_t)(ex_) * (rw_) * (cl_), \
        (uint64_t)(ex_) * (rw_) * ((cl_) / (sb_)) * sizeof(float), (mx_) })

#define SparkDeviceStageBindExpertMxfp8(st_, wt_, ix_, nm_, ex_, tk_, rw_, cl_, sg_, mx_) \
    SparkStageBindExpert(&(const SparkStageExpertBindCtx){ \
        (st_), (wt_), (ix_), (nm_), "fp8", "_", "u8", \
        SPARK_WEIGHT_CODEC_FP8_E4M3, (sg_), (ex_), (tk_), \
        (uint64_t)(ex_) * (rw_) * (cl_), \
        (uint64_t)(ex_) * (rw_) * ((cl_) / (sg_)), (mx_) })

static inline SparkStatus SparkStageLinear(const SparkStageLinearCtx *c)
{
    SparkGemvParams p = {
        .rows = c->rows,
        .input_dimension = c->input_dim,
        .input_stride = c->input_dim,
        .output_dimension = c->output_dim,
        .output_stride = c->output_dim,
        .output_f32 = c->output_f32,
        .projection = c->stage->shape->projection,
        .row_exact = c->stage->step_exact
    };
    return SparkOpsLinear(c->stage->ops, c->queue, c->x, c->w, c->y, &p);
}
#define SparkDeviceStageLinearEx(st_, q_, x_, w_, y_, rw_, id_, od_, f32_) \
    SparkStageLinear(&(const SparkStageLinearCtx){ \
        (st_), (q_), (x_), (w_), (y_), (rw_), (id_), (od_), (f32_) })

#define SparkDeviceStageLinearF32(st_, q_, x_, w_, y_, rw_, id_, od_) \
    SparkStageLinear(&(const SparkStageLinearCtx){ \
        (st_), (q_), (x_), (w_), (y_), (rw_), (id_), (od_), 1u })

static inline SparkNormParams SparkStageNormBuild(const SparkStageNormCfg *c)
{
    return (SparkNormParams){
        .rows = c->rows,
        .dimension = c->width,
        .input_stride = c->width,
        .output_stride = c->width,
        .has_addend = c->has_addend,
        .epsilon = c->epsilon,
        .weightless = c->weightless,
        .round_first = c->round_first
    };
}
#define SparkDeviceStageNormParamsEx(rw_, wd_, ep_, rf_, ha_, wl_) \
    SparkStageNormBuild(&(const SparkStageNormCfg){ (rw_), (wd_), (ep_), (rf_), (ha_), (wl_) })

static inline SparkNormParams SparkStageNormBasic(uint32_t rows, uint32_t width, float epsilon)
{
    const SparkStageNormCfg cfg = { rows, width, epsilon, 0u, 0u, 0u };
    return SparkStageNormBuild(&cfg);
}
#define SparkDeviceStageNormParams SparkStageNormBasic

static inline SparkStatus SparkStageHyperExpand(const SparkStageHyperExpandCtx *c)
{
    SparkHyperParams p = { .rows = c->rows, .streams = c->stream_count, .width = c->width };
    return SparkOpsHyperExpand(c->stage->ops, c->queue, c->hidden, c->streams, &p);
}
#define SparkDeviceStageHyperExpand(st_, q_, hd_, sm_, rw_, sc_, wd_) \
    SparkStageHyperExpand(&(const SparkStageHyperExpandCtx){ \
        (st_), (q_), (hd_), (sm_), (rw_), (sc_), (wd_) })

static inline SparkStatus SparkStageRouteSigmoid(const SparkStageRouteSigmoidCtx *c)
{
    SparkRouteParams route = {
        .rows = c->rows,
        .experts = c->experts,
        .top_k = c->top_k,
        .width = c->combine_width,
        .logit_stride = c->experts,
        .scale = c->scale,
        .tree_sum = c->tree_sum,
        .groups = c->groups,
        .topk_groups = c->topk_groups,
        .score = c->score,
        .local_experts = c->local_experts,
        .first_expert = c->stage->tp_rank * c->local_experts
    };
    const uint64_t r_elems = (uint64_t)c->experts * c->hidden;
    SparkTensor rw = c->router;
    SparkStatus status = SPARK_STATUS_OK;
    SparkStageLinearCtx lin;
    if (c->router.bytes == r_elems * sizeof(float) &&
        c->scratch->gate_up.bytes >= r_elems * sizeof(uint16_t)) {
        rw = SparkTensorSlice(c->scratch->gate_up, 0u, r_elems * sizeof(uint16_t));
        status = SparkOpsRankSumF32(c->stage->ops, c->queue, c->router, rw, 1u, r_elems);
    }
    lin = (SparkStageLinearCtx){
        c->stage, c->queue, c->normed, rw, c->logits, c->rows, c->hidden, c->experts, 1u
    };
    SPARK_TRY(status, SparkStageLinear(&lin));
    SPARK_TRY(status, SparkOpsRouteSigmoid(
        c->stage->ops, c->queue, c->logits, c->bias,
        c->scratch->experts, c->scratch->weights, &route));
    (void)c->tp_degree;
    if (status == SPARK_STATUS_OK && c->local_experts != c->experts) {
        status = SparkOpsRouteLocal(c->stage->ops, c->queue, c->scratch->experts, &route);
    }
    if (c->out_route != 0) {
        *c->out_route = route;
    }
    return status;
}
#define SparkDeviceStageRouteSigmoid( \
    st_, q_, nm_, rt_, bs_, lg_, sc_, rw_, hd_, ex_, \
    le_, tk_, tp_, sl_, ts_, gp_, tg_, sr_, cw_, or_) \
    SparkStageRouteSigmoid(&(const SparkStageRouteSigmoidCtx){ \
        (st_), (q_), (nm_), (rt_), (bs_), (lg_), (sc_), (rw_), (hd_), (ex_), \
        (le_), (tk_), (tp_), (sl_), (ts_), (gp_), (tg_), (sr_), (cw_), (or_) })

static inline SparkStatus SparkStageKeepRelocate(
    void *model,
    const SparkStageRunnerStep *step,
    const uint32_t *kept,
    SparkDeviceQueue *queue)
{
    SparkDeviceStage *stage = (SparkDeviceStage *)model;
    SparkDeviceKeepTensors keep;
    SparkStatus status = SparkDeviceStageKeepTables(stage, step, kept, &keep);
    if (status == SPARK_STATUS_OK && step->tree != 0u) {
        status = SparkDeviceStageKeepRelocate(stage, queue, step, &keep);
    }
    return status;
}
#define SparkDeviceStageKeepRelocateOnly SparkStageKeepRelocate

static inline SparkStatus SparkStageKeepAttn(const SparkStageKeepAttnCtx *c)
{
    SparkDeviceKeepTensors keep;
    SparkDeviceStepTensors frame;
    SparkStatus status = SparkDeviceStageKeepTables(c->stage, c->step, c->kept, &keep);
    if (status != SPARK_STATUS_OK || c->step->tree == 0u || keep.moves == 0u) {
        return status;
    }
    status = SparkDeviceStageStepTables(c->stage, c->step, &frame);
    for (uint32_t index = 0u; index < c->layers && status == SPARK_STATUS_OK; index++) {
        const SparkDeviceAttentionShape *a = c->shape_of(c->state, index);
        SparkOpsPaged paged = SparkDeviceStagePaged(c->stage, &frame, index);
        SparkKvParams move = {
            keep.moves, a->kv_heads, a->head_dimension,
            paged.page_slots, paged.pages_per_sequence,
            0u, 0u, 0u, paged.pool_pages, a->value_dimension, 0u, 0u
        };
        paged.kv_heads = a->kv_heads;
        status = SparkOpsKvMove(
            c->stage->ops, (SparkDeviceQueue *)c->queue,
            &paged, keep.move_sources, keep.move_destinations, &move);
    }
    return status;
}
#define SparkDeviceStageKeepAttentionKv(st_, q_, sp_, kp_, ly_, sf_, s_) \
    SparkStageKeepAttn(&(const SparkStageKeepAttnCtx){ \
        (st_), (q_), (sp_), (kp_), (ly_), (sf_), (s_) })

static inline SparkStatus SparkStageMoveIndexLoop(
    const SparkStageKeepIndexCtx *c,
    const SparkDeviceStepTensors *frame,
    const SparkDeviceKeepTensors *keep)
{
    SparkStatus status = SPARK_STATUS_OK;
    for (uint32_t index = 0u; index < c->index_layers && status == SPARK_STATUS_OK; index++) {
        SparkOpsPaged paged = SparkDeviceStagePaged(c->stage, frame, 0u);
        SparkKvParams move = {
            keep->moves, 1u, c->index_dim / 2u,
            paged.page_slots, paged.pages_per_sequence,
            0u, 0u, 0u, paged.pool_pages, c->index_dim / 2u, 0u, 0u
        };
        paged.pool = SparkDeviceStageIndexCache(c->stage, index).pool;
        paged.kv_heads = 1u;
        status = SparkOpsKvMove(
            c->stage->ops, (SparkDeviceQueue *)c->queue,
            &paged, keep->move_sources, keep->move_destinations, &move);
    }
    return status;
}

static inline SparkStatus SparkStageKeepIndexRun(const SparkStageKeepIndexCtx *c)
{
    SparkDeviceKeepTensors keep;
    SparkDeviceStepTensors frame;
    SparkStatus status = SparkDeviceStageKeepTables(c->stage, c->step, c->kept, &keep);
    if (status != SPARK_STATUS_OK || c->step->tree == 0u || keep.moves == 0u) {
        return status;
    }
    status = SparkDeviceStageKeepRelocate(c->stage, (SparkDeviceQueue *)c->queue, c->step, &keep);
    SPARK_TRY(status, SparkDeviceStageStepTables(c->stage, c->step, &frame));
    return status == SPARK_STATUS_OK ? SparkStageMoveIndexLoop(c, &frame, &keep) : status;
}
#define SparkDeviceStageKeepIndexKv(st_, q_, sp_, kp_, il_, id_) \
    SparkStageKeepIndexRun(&(const SparkStageKeepIndexCtx){ \
        (st_), (q_), (sp_), (kp_), (il_), (id_) })

static inline SparkStatus SparkStageBeginFrame(
    SparkDeviceStage *stage,
    const SparkStageRunnerStep *step,
    void *queue,
    SparkDeviceFrame *frame)
{
    frame->queue = (SparkDeviceQueue *)queue;
    return SparkDeviceStageStepTables(stage, step, &frame->t);
}
#define SparkDeviceStageBeginFrame SparkStageBeginFrame

static inline SparkStatus SparkStageRmsNorm(
    SparkDeviceStage *stage,
    const SparkDeviceFrame *frame,
    SparkTensor weight,
    SparkTensor normed)
{
    return SparkDeviceResidualNorm(stage, frame->queue, &frame->t, 0, weight, normed);
}
#define SparkDeviceStageRmsNorm SparkStageRmsNorm

static inline SparkStatus SparkStageAddRmsNorm(
    SparkDeviceStage *stage,
    const SparkDeviceFrame *frame,
    SparkTensor partial,
    SparkTensor weight,
    SparkTensor normed)
{
    return SparkDeviceResidualNorm(stage, frame->queue, &frame->t, &partial, weight, normed);
}
#define SparkDeviceStageAddRmsNorm SparkStageAddRmsNorm

static inline SparkStatus SparkStageAddRows(
    SparkDeviceStage *stage,
    const SparkDeviceFrame *frame,
    SparkTensor partial)
{
    return SparkOpsAddRows(
        stage->ops, frame->queue, frame->t.hidden, partial,
        frame->t.rows, stage->shape->hidden, stage->shape->hidden, stage->shape->hidden);
}
#define SparkDeviceStageAddRows SparkStageAddRows

static inline SparkStatus SparkStageRelu2(
    SparkDeviceStage *s,
    SparkDeviceQueue *q,
    SparkTensor buf,
    uint32_t rows,
    uint32_t dim)
{
    const SparkHeadGateParams p = {
        .rows = rows,
        .heads = 1u,
        .head_dimension = dim,
        .gate_stride = dim,
        .gate_head_stride = dim,
        .activation = SPARK_HEAD_GATE_RELU
    };
    return SparkOpsHeadGate(s->ops, q, buf, buf, &p);
}

static inline SparkStatus SparkStageLayerDump(
    SparkDeviceStage *stage,
    const SparkDeviceFrame *frame,
    uint32_t index)
{
    SparkDeviceStageLayerDone(stage, index);
    return SparkDeviceStageDumpRows(
        stage, frame->queue, &frame->t, frame->t.hidden, stage->shape->hidden, index);
}
#define SparkDeviceStageLayerDoneDump SparkStageLayerDump

static inline SparkDeviceStageBase *spark_stage_open_state(uint32_t state_bytes)
{
    return (SparkDeviceStageBase *)calloc(1u, state_bytes);
}

static inline SparkStatus SparkStageReservePlans(
    const SparkDeviceStageSpec *spec,
    SparkDeviceStageBase *base,
    uint64_t budget_bytes)
{
    SparkDeviceStageSlice slices[SPARK_DEVICE_STAGE_MAX_SLICES];
    SparkDeviceStageRecurrentPlan pools[SPARK_DEVICE_STAGE_MAX_RECURRENT_POOLS];
    const uint32_t slice_count = spec->scratch_slices(base, slices);
    const uint32_t pool_count = spec->recurrent_pools != 0
        ? spec->recurrent_pools(base, pools)
        : 0u;
    if (slice_count > SPARK_DEVICE_STAGE_MAX_SLICES) {
        return SparkDeviceStageRefuse(
            &base->stage,
            SPARK_STATUS_CAPACITY_EXCEEDED,
            "scratch plan exceeds SPARK_DEVICE_STAGE_MAX_SLICES");
    }
    return SparkDeviceStageReserve(
        &base->stage,
        SparkDeviceStagePlan(0, slices, slice_count),
        pool_count != 0u ? pools : 0,
        pool_count,
        budget_bytes);
}

static inline uint32_t SparkStageTreeVerify(
    const SparkDeviceStageSpec *spec,
    const SparkDeviceStageBase *base)
{
    if (spec->tree_verify_fn != 0) {
        return spec->tree_verify_fn(base);
    }
    return spec->tree_verify != 0u ? 1u : 0u;
}

static inline SparkStatus SparkStageModelOpen(
    const SparkDeviceStageSpec *spec,
    const void *variant,
    const SparkStageRunnerModelOpen *request,
    void **out,
    SparkStageRunnerModelGeometry *geometry)
{
    SparkDeviceStageBase *base = spark_stage_open_state(spec->state_bytes);
    SparkStatus status;
    *out = base;
    if (base == 0) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if (spec->pre_init != 0) {
        spec->pre_init(base, variant);
    }
    spec->shapes(base);
    status = SparkDeviceStageOpen(&base->stage, &base->shape, request);
    if (status == SPARK_STATUS_OK && spec->configure != 0) {
        status = spec->configure(base, request);
    }
    if (status == SPARK_STATUS_OK) {
        status = SparkStageReservePlans(spec, base, request->configuration->state_budget_bytes);
    }
    if (status == SPARK_STATUS_OK && spec->after_reserve != 0) {
        status = spec->after_reserve(base, request);
    }
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = SparkDeviceStageGeometry(&base->stage, geometry);
    if (status == SPARK_STATUS_OK) {
        geometry->tree_verify = SparkStageTreeVerify(spec, base);
    }
    return status;
}
#define SparkDeviceStageModelOpen SparkStageModelOpen

static inline SparkStatus SparkStageModelBind(
    const SparkDeviceStageSpec *spec,
    void *model,
    const SparkStageRunnerDeviceWeights *weights,
    SparkStageRunnerModelGeometry *geometry)
{
    SparkDeviceStageBase *base = (SparkDeviceStageBase *)model;
    SparkDeviceStageSlice slices[SPARK_DEVICE_STAGE_MAX_SLICES];
    SparkStatus status = SparkStageCheckWeights(&base->stage, weights);
    uint32_t slice_count;
    (void)geometry;
    if (status == SPARK_STATUS_OK && spec->bind_weights != 0) {
        status = spec->bind_weights(base, weights);
    }
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    slice_count = spec->scratch_slices(base, slices);
    if (slice_count > SPARK_DEVICE_STAGE_MAX_SLICES) {
        return SparkDeviceStageRefuse(
            &base->stage,
            SPARK_STATUS_CAPACITY_EXCEEDED,
            "scratch plan exceeds SPARK_DEVICE_STAGE_MAX_SLICES");
    }
    status = SparkDeviceStageAllocate(&base->stage, slices, slice_count);
    if (status == SPARK_STATUS_OK && spec->after_allocate != 0) {
        spec->after_allocate(base);
    }
    return status;
}
#define SparkDeviceStageModelBindDevice SparkStageModelBind

#define SPARK_DEVICE_STAGE_DEFINE_INTERFACE( \
    fn_name, tag_expr, name_expr, open_fn, close_fn, step_fn, keep_fn, bind_fn) \
static const SparkStageRunnerModelInterface *fn_name(void) \
{ \
    static const SparkStageRunnerModelInterface interface_table = \
    { \
        SPARK_STAGE_RUNNER_MODEL_ABI_VERSION, \
        (tag_expr), \
        (name_expr), \
        "official", \
        (open_fn), \
        SparkDeviceStageManifestCheck, \
        SparkDeviceStageBindWeightd, \
        (close_fn), \
        (step_fn), \
        SparkDeviceStageSideband, \
        SparkDeviceStageAttachKv, \
        SparkDeviceStageRecurrentCopy, \
        SparkDeviceStageResetSlot, \
        SparkDeviceStageProbeBuffers, \
        SparkDeviceStageReport, \
        0, \
        SparkDeviceStageLane, \
        (keep_fn), \
        0, \
        (bind_fn), \
        0, \
        0, \
        0, \
        0, \
        0, \
        0, \
        0, \
        0u, \
        0u, \
        0, \
        0 \
    }; \
    return &interface_table; \
}

#define SPARK_DEVICE_STAGE_DEFINE_VARIANT_TP( \
    prefix, id, tp, tag_expr, name_expr, spec_ptr, variant_expr, \
    close_fn, step_fn, keep_fn, bind_fn) \
static SparkStatus prefix##_##id##_tp##tp##_Open( \
    const SparkStageRunnerModelOpen *request, void **out, SparkStageRunnerModelGeometry *geometry) \
{ \
    return SparkStageModelOpen((spec_ptr), (variant_expr), request, out, geometry); \
} \
SPARK_DEVICE_STAGE_DEFINE_INTERFACE( \
    prefix##_##id##_tp##tp##_Interface, tag_expr, name_expr, \
    prefix##_##id##_tp##tp##_Open, close_fn, step_fn, keep_fn, bind_fn)

#define SPARK_DEVICE_STAGE_DEFINE_AT(fn_name, prefix, id) \
const SparkStageRunnerModelInterface *fn_name(uint32_t tp_degree) \
{ \
    switch (tp_degree) { \
    case 1u: return prefix##_##id##_tp1_Interface(); \
    case 2u: return prefix##_##id##_tp2_Interface(); \
    case 4u: return prefix##_##id##_tp4_Interface(); \
    case 8u: return prefix##_##id##_tp8_Interface(); \
    default: return 0; \
    } \
}

#define SPARK_DEVICE_STAGE_DEFINE_TP4( \
    fn_name, pfx, id, tag_s, name_s, spec_p, tbl, cl_fn, st_fn, kp_fn, bd_fn) \
    SPARK_DEVICE_STAGE_DEFINE_VARIANT_TP( \
        pfx, id, 1, tag_s, name_s, spec_p, &(tbl)[0], cl_fn, st_fn, kp_fn, bd_fn) \
    SPARK_DEVICE_STAGE_DEFINE_VARIANT_TP( \
        pfx, id, 2, tag_s, name_s, spec_p, &(tbl)[1], cl_fn, st_fn, kp_fn, bd_fn) \
    SPARK_DEVICE_STAGE_DEFINE_VARIANT_TP( \
        pfx, id, 4, tag_s, name_s, spec_p, &(tbl)[2], cl_fn, st_fn, kp_fn, bd_fn) \
    SPARK_DEVICE_STAGE_DEFINE_VARIANT_TP( \
        pfx, id, 8, tag_s, name_s, spec_p, &(tbl)[3], cl_fn, st_fn, kp_fn, bd_fn) \
    SPARK_DEVICE_STAGE_DEFINE_AT(fn_name, pfx, id)

#endif

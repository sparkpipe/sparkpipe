#pragma once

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
	SparkDeviceStageAppendSlicesN((slices), (count), (plan), (uint32_t)(sizeof(plan) / sizeof((plan)[0])))
#define SPARK_TRY(s, expr) do { if ( (s) == SPARK_STATUS_OK ) (s) = (expr); } while ( 0 )

typedef struct SparkDeviceHyper { SparkTensor fn, base, scale; } SparkDeviceHyper;
typedef struct SparkDeviceFrame { SparkDeviceStepTensors t; SparkDeviceQueue *queue; } SparkDeviceFrame;
typedef struct SparkDeviceStageBase { SparkDeviceStage stage; SparkDeviceStageShape shape; } SparkDeviceStageBase;

typedef struct SparkDeviceStageSpec
{
	uint32_t state_bytes, tree_verify;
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

static inline uint64_t SparkDeviceStageMax(uint64_t a, uint64_t b) { return a > b ? a : b; }

static inline uint32_t SparkDeviceStageAppendSlicesN(SparkDeviceStageSlice *slices, uint32_t count,
	const SparkDeviceStageSlice *plan, uint32_t plan_count)
{
	if ( count > SPARK_DEVICE_STAGE_MAX_SLICES || plan_count > SPARK_DEVICE_STAGE_MAX_SLICES - count ) return SPARK_DEVICE_STAGE_MAX_SLICES + 1u;
	for ( uint32_t index = 0u; index < plan_count; index++ ) slices[count++] = plan[index];
	return count;
}

static inline uint32_t SparkDeviceStageAppendExpertsScratch(const SparkDeviceStage *stage, const SparkDeviceExpertsShape *shape,
	SparkDeviceExpertsScratch *scratch, SparkDeviceStageSlice *slices, uint32_t count)
{
	SparkTensor *targets[] = {
		&scratch->routed, &scratch->logits, &scratch->experts, &scratch->weights,
		&scratch->normed, &scratch->gate_up, &scratch->act, &scratch->out, &scratch->sorted
	};
	const uint32_t n = (uint32_t)(sizeof(targets) / sizeof(targets[0]));
	if ( count > SPARK_DEVICE_STAGE_MAX_SLICES || n > SPARK_DEVICE_STAGE_MAX_SLICES - count ) return SPARK_DEVICE_STAGE_MAX_SLICES + 1u;
	for ( uint32_t i = 0u; i < n; i++ )
		slices[count++] = (SparkDeviceStageSlice){ SparkDeviceExpertsScratchBytes(stage, shape, i), targets[i] };
	return count;
}

static inline uint32_t SparkDeviceStageAppendRoutedScratch(SparkDeviceExpertsScratch *s, uint64_t routes, uint64_t inter, uint64_t width,
	SparkDeviceStageSlice *slices, uint32_t count)
{
	const SparkDeviceStageSlice plan[] = {
		{ routes * sizeof(uint32_t), &s->experts }, { routes * sizeof(float), &s->weights },
		{ routes * 2u * inter * 2u, &s->gate_up }, { routes * inter * 2u, &s->act },
		{ routes * width * 2u, &s->out }, { (routes + 1u) * width * 2u, &s->sorted }
	};
	return SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, plan);
}

static inline uint32_t SparkDeviceStageAppendChannelDeltaScratch(const SparkDeviceStage *stage, const SparkDeviceChannelDeltaShape *shape,
	uint32_t kda_layers, uint64_t low_rank, SparkDeviceChannelDeltaScratch *s, SparkDeviceStageSlice *slices, uint32_t count)
{
	const uint64_t rows = stage->max_rows, width = SparkDeviceChannelDeltaWidth(shape);
	const SparkDeviceStageSlice plan[] = {
		{ rows * 3u * width * sizeof(uint16_t), &s->qkv }, { rows * shape->heads * sizeof(uint16_t), &s->beta },
		{ rows * low_rank * sizeof(uint16_t), &s->low }, { rows * width * sizeof(uint16_t), &s->decay },
		{ rows * width * sizeof(uint16_t), &s->gate },
		{ SparkOpsChannelDeltaScratchBytes(stage->max_rows, shape->heads, shape->dimension), &s->delta },
		{ rows * width * sizeof(uint16_t), &s->core }, { rows * width * sizeof(uint16_t), &s->gated },
		{ SparkDeviceChannelDeltaKeepBytes(shape, stage->verify_rows, kda_layers), &s->keep }
	};
	return SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, plan);
}

static inline SparkStatus SparkDeviceStageCheckWeights(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights)
{
	if ( weights == 0 || weights->pack_address == 0u || weights->pack_bytes != stage->pack_bytes )
		return SparkDeviceStageRefuse(stage, SPARK_STATUS_INVALID_ARGUMENT, "bind_device needs the device mapping of the whole rank pack");
	return SPARK_STATUS_OK;
}

static inline SparkStatus SparkDeviceStageBindHyper(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, const char *prefix,
	const char *sep, uint32_t mixes, uint32_t residual, uint32_t scales, SparkDeviceHyper *hyper)
{
	char name[128];
	snprintf(name, sizeof(name), "%s%sfn", prefix, sep);
	SparkStatus status = SparkDeviceStageTensor(stage, weights, name, "f32", (uint64_t)mixes * residual * sizeof(float), &hyper->fn);
	snprintf(name, sizeof(name), "%s%sbase", prefix, sep);
	SPARK_TRY(status, SparkDeviceStageTensor(stage, weights, name, "f32", (uint64_t)mixes * sizeof(float), &hyper->base));
	snprintf(name, sizeof(name), "%s%sscale", prefix, sep);
	SPARK_TRY(status, SparkDeviceStageTensor(stage, weights, name, "f32", (uint64_t)scales * sizeof(float), &hyper->scale));
	return status;
}

static inline SparkStatus SparkDeviceStageBindLayerHyper(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t index,
	const char *prefix, const char *sep, uint32_t mixes, uint32_t residual, uint32_t scales, SparkDeviceHyper *hyper)
{
	char full[64];
	snprintf(full, sizeof(full), "layers.%u.%s", index, prefix);
	return SparkDeviceStageBindHyper(stage, weights, full, sep, mixes, residual, scales, hyper);
}

static inline SparkStatus SparkDeviceStageBindExpertMatrix(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t index,
	const char *name, const char *kind, const char *scale_sep, const char *scale_kind, uint32_t codec, uint32_t scale_group,
	uint32_t experts, uint32_t top_k, uint64_t values_bytes, uint64_t scale_bytes, SparkDeviceExpertMatrix *matrix)
{
	char scale_name[64];
	SparkStatus status = SparkDeviceStageLayerTensor(stage, weights, index, name, kind, values_bytes, &matrix->values);
	matrix->codec = codec;
	matrix->scale_group = scale_group;
	snprintf(scale_name, sizeof(scale_name), "%s%sscale", name, scale_sep);
	SPARK_TRY(status, SparkDeviceStageLayerTensor(stage, weights, index, scale_name, scale_kind, scale_bytes, &matrix->scale));
	if ( status == SPARK_STATUS_OK ) SparkDeviceStageNoteRouted(stage, matrix->values.bytes + matrix->scale.bytes, experts, top_k);
	return status;
}

static inline SparkStatus SparkDeviceStageBindExpertMxfp4(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t index,
	const char *name, const char *scale_sep, uint32_t experts, uint32_t top_k, uint64_t rows, uint64_t columns, uint32_t group,
	SparkDeviceExpertMatrix *matrix)
{
	return SparkDeviceStageBindExpertMatrix(stage, weights, index, name, "mxfp4_e2m1", scale_sep, "e8m0", SPARK_WEIGHT_CODEC_MXFP4_E2M1, 0u,
		experts, top_k, (uint64_t)experts * rows * (columns / 2u), (uint64_t)experts * rows * (columns / group), matrix);
}

static inline SparkStatus SparkDeviceStageBindExpertFp8(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t index,
	const char *name, uint32_t experts, uint32_t top_k, uint64_t rows, uint64_t columns, uint32_t scale_block, SparkDeviceExpertMatrix *matrix)
{
	return SparkDeviceStageBindExpertMatrix(stage, weights, index, name, "fp8", "_", "f32", SPARK_WEIGHT_CODEC_FP8_E4M3, 0u,
		experts, top_k, (uint64_t)experts * rows * columns, (uint64_t)experts * rows * (columns / scale_block) * sizeof(float), matrix);
}

static inline SparkStatus SparkDeviceStageBindExpertMxfp8(SparkDeviceStage *stage, const SparkStageRunnerDeviceWeights *weights, uint32_t index,
	const char *name, uint32_t experts, uint32_t top_k, uint64_t rows, uint64_t columns, uint32_t scale_group, SparkDeviceExpertMatrix *matrix)
{
	return SparkDeviceStageBindExpertMatrix(stage, weights, index, name, "fp8", "_", "u8", SPARK_WEIGHT_CODEC_FP8_E4M3, scale_group,
		experts, top_k, (uint64_t)experts * rows * columns, (uint64_t)experts * rows * (columns / scale_group), matrix);
}

static inline SparkStatus SparkDeviceStageLinearEx(SparkDeviceStage *stage, SparkDeviceQueue *queue, SparkTensor x, SparkTensor w, SparkTensor y,
	uint32_t rows, uint32_t input_dim, uint32_t output_dim, uint32_t output_f32)
{
	SparkGemvParams p = { .rows = rows, .input_dimension = input_dim, .input_stride = input_dim,
		.output_dimension = output_dim, .output_stride = output_dim, .output_f32 = output_f32,
		.projection = stage->shape->projection, .row_exact = stage->step_exact };
	return SparkOpsLinear(stage->ops, queue, x, w, y, &p);
}

static inline SparkStatus SparkDeviceStageLinearF32(SparkDeviceStage *stage, SparkDeviceQueue *queue, SparkTensor x, SparkTensor w, SparkTensor y,
	uint32_t rows, uint32_t input_dim, uint32_t output_dim)
{
	return SparkDeviceStageLinearEx(stage, queue, x, w, y, rows, input_dim, output_dim, 1u);
}

static inline SparkNormParams SparkDeviceStageNormParamsEx(uint32_t rows, uint32_t width, float epsilon, uint32_t round_first,
	uint32_t has_addend, uint32_t weightless)
{
	return (SparkNormParams){ .rows = rows, .dimension = width, .input_stride = width, .output_stride = width,
		.has_addend = has_addend, .epsilon = epsilon, .weightless = weightless, .round_first = round_first };
}

static inline SparkNormParams SparkDeviceStageNormParams(uint32_t rows, uint32_t width, float epsilon)
{
	return SparkDeviceStageNormParamsEx(rows, width, epsilon, 0u, 0u, 0u);
}

static inline SparkStatus SparkDeviceStageHyperExpand(SparkDeviceStage *stage, SparkDeviceQueue *queue, SparkTensor hidden, SparkTensor streams,
	uint32_t rows, uint32_t stream_count, uint32_t width)
{ SparkHyperParams p = { .rows = rows, .streams = stream_count, .width = width }; return SparkOpsHyperExpand(stage->ops, queue, hidden, streams, &p); }

static inline SparkStatus SparkDeviceStageRouteSigmoid(SparkDeviceStage *stage, SparkDeviceQueue *queue, SparkTensor normed, SparkTensor router,
	SparkTensor bias, SparkTensor logits, SparkDeviceExpertsScratch *scratch, uint32_t rows, uint32_t hidden, uint32_t experts,
	uint32_t local_experts, uint32_t top_k, uint32_t tp_degree, float scale, uint32_t tree_sum, uint32_t groups, uint32_t topk_groups,
	uint32_t score, uint32_t combine_width, SparkRouteParams *out_route)
{
	SparkRouteParams route = { .rows = rows, .experts = experts, .top_k = top_k, .width = combine_width,
		.logit_stride = experts, .scale = scale, .tree_sum = tree_sum, .groups = groups, .topk_groups = topk_groups, .score = score,
		.local_experts = local_experts, .first_expert = stage->tp_rank * local_experts };
	const uint64_t r_elems = (uint64_t)experts * hidden;
	SparkTensor rw = router;
	SparkStatus status = SPARK_STATUS_OK;
	if ( router.bytes == r_elems * sizeof(float) && scratch->gate_up.bytes >= r_elems * sizeof(uint16_t) )
	{ rw = SparkTensorSlice(scratch->gate_up, 0u, r_elems * sizeof(uint16_t)); status = SparkOpsRankSumF32(stage->ops, queue, router, rw, 1u, r_elems); }
	SPARK_TRY(status, SparkDeviceStageLinearF32(stage, queue, normed, rw, logits, rows, hidden, experts));
	SPARK_TRY(status, SparkOpsRouteSigmoid(stage->ops, queue, logits, bias, scratch->experts, scratch->weights, &route));
	(void)tp_degree;
	if ( status == SPARK_STATUS_OK && local_experts != experts ) status = SparkOpsRouteLocal(stage->ops, queue, scratch->experts, &route);
	if ( out_route != 0 ) *out_route = route;
	return status;
}

static inline SparkStatus SparkDeviceStageKeepRelocateOnly(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *queue)
{
	SparkDeviceStage *stage = (SparkDeviceStage *)model; SparkDeviceKeepTensors keep;
	SparkStatus status = SparkDeviceStageKeepTables(stage, step, kept, &keep);
	if ( status == SPARK_STATUS_OK && step->tree != 0u ) status = SparkDeviceStageKeepRelocate(stage, queue, step, &keep);
	return status;
}

static inline SparkStatus SparkDeviceStageKeepAttentionKv(SparkDeviceStage *stage, void *queue, const SparkStageRunnerStep *step,
	const uint32_t *kept, uint32_t layers, const SparkDeviceAttentionShape *(*shape_of)(const void *state, uint32_t index), const void *state)
{
	SparkDeviceKeepTensors keep;
	SparkDeviceStepTensors frame;
	SparkStatus status = SparkDeviceStageKeepTables(stage, step, kept, &keep);
	if ( status != SPARK_STATUS_OK || step->tree == 0u || keep.moves == 0u ) return status;
	status = SparkDeviceStageStepTables(stage, step, &frame);
	for ( uint32_t index = 0u; index < layers && status == SPARK_STATUS_OK; index++ )
	{
		const SparkDeviceAttentionShape *a = shape_of(state, index);
		SparkOpsPaged paged = SparkDeviceStagePaged(stage, &frame, index);
		SparkKvParams move = { keep.moves, a->kv_heads, a->head_dimension, paged.page_slots, paged.pages_per_sequence, 0u, 0u, 0u, paged.pool_pages, a->value_dimension, 0u, 0u };
		paged.kv_heads = a->kv_heads;
		status = SparkOpsKvMove(stage->ops, (SparkDeviceQueue *)queue, &paged, keep.move_sources, keep.move_destinations, &move);
	}
	return status;
}

static inline SparkStatus SparkStageKeepIndex(SparkDeviceStage *stage, void *queue,
	const SparkDeviceStepTensors *frame, const SparkDeviceKeepTensors *keep, uint32_t index_layers, uint32_t index_dim)
{
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t index = 0u; index < index_layers && status == SPARK_STATUS_OK; index++ )
	{
		SparkOpsPaged paged = SparkDeviceStagePaged(stage, frame, 0u);
		SparkKvParams move = { keep->moves, 1u, index_dim / 2u, paged.page_slots, paged.pages_per_sequence,
			0u, 0u, 0u, paged.pool_pages, index_dim / 2u, 0u, 0u };
		paged.pool = SparkDeviceStageIndexCache(stage, index).pool;
		paged.kv_heads = 1u;
		status = SparkOpsKvMove(stage->ops, (SparkDeviceQueue *)queue, &paged,
			keep->move_sources, keep->move_destinations, &move);
	}
	return status;
}
static inline SparkStatus SparkDeviceStageKeepIndexKv(SparkDeviceStage *stage, void *queue,
	const SparkStageRunnerStep *step, const uint32_t *kept, uint32_t index_layers, uint32_t index_dim)
{
	SparkDeviceKeepTensors keep;
	SparkDeviceStepTensors frame;
	SparkStatus status = SparkDeviceStageKeepTables(stage, step, kept, &keep);
	if ( status != SPARK_STATUS_OK || step->tree == 0u || keep.moves == 0u ) return status;
	status = SparkDeviceStageKeepRelocate(stage, (SparkDeviceQueue *)queue, step, &keep);
	SPARK_TRY(status, SparkDeviceStageStepTables(stage, step, &frame));
	return status == SPARK_STATUS_OK
		? SparkStageKeepIndex(stage, queue, &frame, &keep, index_layers, index_dim) : status;
}

static inline SparkStatus SparkDeviceStageBeginFrame(SparkDeviceStage *stage, const SparkStageRunnerStep *step, void *queue, SparkDeviceFrame *frame)
{
	frame->queue = (SparkDeviceQueue *)queue;
	return SparkDeviceStageStepTables(stage, step, &frame->t);
}

static inline SparkStatus SparkDeviceStageRmsNorm(SparkDeviceStage *stage, const SparkDeviceFrame *frame, SparkTensor weight, SparkTensor normed)
{ return SparkDeviceResidualNorm(stage, frame->queue, &frame->t, 0, weight, normed); }

static inline SparkStatus SparkDeviceStageAddRmsNorm(SparkDeviceStage *stage, const SparkDeviceFrame *frame, SparkTensor partial, SparkTensor weight, SparkTensor normed)
{ return SparkDeviceResidualNorm(stage, frame->queue, &frame->t, &partial, weight, normed); }

static inline SparkStatus SparkDeviceStageAddRows(SparkDeviceStage *stage, const SparkDeviceFrame *frame, SparkTensor partial)
{ return SparkOpsAddRows(stage->ops, frame->queue, frame->t.hidden, partial, frame->t.rows, stage->shape->hidden, stage->shape->hidden, stage->shape->hidden); }
static inline SparkStatus SparkStageRelu2(SparkDeviceStage *s, SparkDeviceQueue *q, SparkTensor buf, uint32_t rows, uint32_t dim)
{
	const SparkHeadGateParams p = { .rows = rows, .heads = 1u, .head_dimension = dim,
		.gate_stride = dim, .gate_head_stride = dim, .activation = SPARK_HEAD_GATE_RELU };
	return SparkOpsHeadGate(s->ops, q, buf, buf, &p);
}

static inline SparkStatus SparkDeviceStageLayerDoneDump(SparkDeviceStage *stage, const SparkDeviceFrame *frame, uint32_t index)
{
	SparkDeviceStageLayerDone(stage, index);
	return SparkDeviceStageDumpRows(stage, frame->queue, &frame->t, frame->t.hidden, stage->shape->hidden, index);
}

static inline SparkStatus SparkDeviceStageModelOpen(const SparkDeviceStageSpec *spec, const void *variant,
	const SparkStageRunnerModelOpen *request, void **out, SparkStageRunnerModelGeometry *geometry)
{
	SparkDeviceStageSlice slices[SPARK_DEVICE_STAGE_MAX_SLICES];
	SparkDeviceStageRecurrentPlan pools[SPARK_DEVICE_STAGE_MAX_RECURRENT_POOLS];
	SparkDeviceStageBase *base = (SparkDeviceStageBase *)calloc(1u, spec->state_bytes);
	SparkStatus status;
	*out = base;
	if ( base == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( spec->pre_init != 0 ) spec->pre_init(base, variant);
	spec->shapes(base);
	status = SparkDeviceStageOpen(&base->stage, &base->shape, request);
	if ( status == SPARK_STATUS_OK && spec->configure != 0 ) status = spec->configure(base, request);
	if ( status == SPARK_STATUS_OK )
	{
		const uint32_t slice_count = spec->scratch_slices(base, slices);
		const uint32_t pool_count = spec->recurrent_pools != 0 ? spec->recurrent_pools(base, pools) : 0u;
		status = slice_count > SPARK_DEVICE_STAGE_MAX_SLICES
			? SparkDeviceStageRefuse(&base->stage, SPARK_STATUS_CAPACITY_EXCEEDED, "scratch plan exceeds SPARK_DEVICE_STAGE_MAX_SLICES")
			: SparkDeviceStageReserve(&base->stage, SparkDeviceStagePlan(0, slices, slice_count),
				pool_count != 0u ? pools : 0, pool_count, request->configuration->state_budget_bytes);
	}
	if ( status == SPARK_STATUS_OK && spec->after_reserve != 0 ) status = spec->after_reserve(base, request);
	if ( status != SPARK_STATUS_OK ) return status;
	status = SparkDeviceStageGeometry(&base->stage, geometry);
	if ( status == SPARK_STATUS_OK )
		geometry->tree_verify = spec->tree_verify_fn != 0 ? spec->tree_verify_fn(base) : (spec->tree_verify != 0u ? 1u : 0u);
	return status;
}

static inline SparkStatus SparkDeviceStageModelBindDevice(const SparkDeviceStageSpec *spec, void *model,
	const SparkStageRunnerDeviceWeights *weights, SparkStageRunnerModelGeometry *geometry)
{
	SparkDeviceStageBase *base = (SparkDeviceStageBase *)model;
	SparkDeviceStageSlice slices[SPARK_DEVICE_STAGE_MAX_SLICES];
	SparkStatus status = SparkDeviceStageCheckWeights(&base->stage, weights);
	(void)geometry;
	if ( status == SPARK_STATUS_OK && spec->bind_weights != 0 ) status = spec->bind_weights(base, weights);
	if ( status != SPARK_STATUS_OK ) return status;
	const uint32_t slice_count = spec->scratch_slices(base, slices);
	if ( slice_count > SPARK_DEVICE_STAGE_MAX_SLICES )
		return SparkDeviceStageRefuse(&base->stage, SPARK_STATUS_CAPACITY_EXCEEDED, "scratch plan exceeds SPARK_DEVICE_STAGE_MAX_SLICES");
	status = SparkDeviceStageAllocate(&base->stage, slices, slice_count);
	if ( status == SPARK_STATUS_OK && spec->after_allocate != 0 ) spec->after_allocate(base);
	return status;
}

#define SPARK_DEVICE_STAGE_DEFINE_INTERFACE(fn_name, tag_expr, name_expr, open_fn, close_fn, step_fn, keep_fn, bind_fn) \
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

#define SPARK_DEVICE_STAGE_DEFINE_VARIANT_TP(prefix, id, tp, tag_expr, name_expr, spec_ptr, variant_expr, close_fn, step_fn, keep_fn, bind_fn) \
static SparkStatus prefix##_##id##_tp##tp##_Open(const SparkStageRunnerModelOpen *request, void **out, SparkStageRunnerModelGeometry *geometry) \
{ return SparkDeviceStageModelOpen((spec_ptr), (variant_expr), request, out, geometry); } \
SPARK_DEVICE_STAGE_DEFINE_INTERFACE(prefix##_##id##_tp##tp##_Interface, tag_expr, name_expr, prefix##_##id##_tp##tp##_Open, close_fn, step_fn, keep_fn, bind_fn)

#define SPARK_DEVICE_STAGE_DEFINE_AT(fn_name, prefix, id) \
const SparkStageRunnerModelInterface *fn_name(uint32_t tp_degree) \
{ \
	switch ( tp_degree ) \
	{ \
	case 1u: return prefix##_##id##_tp1_Interface(); \
	case 2u: return prefix##_##id##_tp2_Interface(); \
	case 4u: return prefix##_##id##_tp4_Interface(); \
	case 8u: return prefix##_##id##_tp8_Interface(); \
	default: return 0; \
	} \
}

#define SPARK_DEVICE_STAGE_DEFINE_TP4(fn_name, prefix, id, tag_s, name_s, spec_ptr, table, close_fn, step_fn, keep_fn, bind_fn) \
	SPARK_DEVICE_STAGE_DEFINE_VARIANT_TP(prefix, id, 1, tag_s, name_s, spec_ptr, &(table)[0], close_fn, step_fn, keep_fn, bind_fn) \
	SPARK_DEVICE_STAGE_DEFINE_VARIANT_TP(prefix, id, 2, tag_s, name_s, spec_ptr, &(table)[1], close_fn, step_fn, keep_fn, bind_fn) \
	SPARK_DEVICE_STAGE_DEFINE_VARIANT_TP(prefix, id, 4, tag_s, name_s, spec_ptr, &(table)[2], close_fn, step_fn, keep_fn, bind_fn) \
	SPARK_DEVICE_STAGE_DEFINE_VARIANT_TP(prefix, id, 8, tag_s, name_s, spec_ptr, &(table)[3], close_fn, step_fn, keep_fn, bind_fn) \
	SPARK_DEVICE_STAGE_DEFINE_AT(fn_name, prefix, id)

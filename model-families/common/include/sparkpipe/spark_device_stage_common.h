#pragma once

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "inference/runner/device_stage_c.h"

typedef struct SdsTensorSpec
{
	const char *name;
	const char *kind;
	uint64_t bytes;
	SparkTensor *out;
} SdsTensorSpec;

typedef struct SdsWeightSpec
{
	const char *name;
	uint32_t rows;
	uint32_t cols;
	SparkDeviceWeight *out;
} SdsWeightSpec;

typedef struct SdsLayerSlots
{
	uint32_t first;
	uint32_t second;
} SdsLayerSlots;

typedef SparkStatus (*SdsBindLayerFn)(
	void *state,
	const SparkStageRunnerDeviceWeights *weights,
	uint32_t index,
	SdsLayerSlots *slots);

typedef struct SdsBindPlan
{
	SparkDeviceStage *stage;
	const SparkStageRunnerDeviceWeights *weights;
	const char *head_name;
	const char *head_kind;
	uint64_t head_bytes;
	SparkTensor *head_out;
	uint32_t layers;
	void *state;
	SdsBindLayerFn bind_layer;
} SdsBindPlan;

typedef struct SdsMoePackCfg
{
	SparkDeviceStage *stage;
	const SparkDeviceStageConfigValue *expect;
	uint32_t expect_count;
	uint32_t *dense_rows;
	uint32_t *shared_rows;
	uint32_t *latent_rows;
	uint32_t *local_experts;
	uint32_t *is_fp8;
	const char *err_msg;
} SdsMoePackCfg;

typedef struct SdsExpertReq
{
	SparkDeviceStage *stage;
	const SparkStageRunnerDeviceWeights *weights;
	uint32_t layer;
	const char *name;
	uint64_t rows;
	uint64_t cols;
	uint32_t local_experts;
	uint32_t top_k;
	uint32_t fp8_block;
	uint32_t is_fp8;
} SdsExpertReq;

typedef struct SdsNvfp4Req
{
	SparkDeviceStage *stage;
	const SparkStageRunnerDeviceWeights *weights;
	uint32_t layer;
	const char *name;
	const char *val_kind;
	const char *scale_kind;
	uint64_t rows;
	uint64_t cols;
	uint32_t local_experts;
	uint32_t top_k;
} SdsNvfp4Req;

typedef struct SdsTailRopeSpec
{
	uint32_t heads;
	uint32_t width;
	uint32_t rope_dim;
	const float *table;
	float sign;
} SdsTailRopeSpec;

typedef struct SdsSingleKvReq
{
	SparkDeviceStage *stage;
	const SparkDeviceFrame *frame;
	uint32_t kv_layer;
	uint32_t head_dim;
	SparkTensor rows;
	SparkTensor pos;
	uint32_t skip;
} SdsSingleKvReq;

typedef struct SdsSplitMlpPlan
{
	SparkDeviceStage *stage;
	const SparkDeviceFrame *frame;
	SparkTensor normed;
	SparkTensor gate_buf;
	SparkTensor act_buf;
	SparkTensor out;
	uint32_t hidden;
	uint32_t inter;
	uint32_t activation;
	float limit;
} SdsSplitMlpPlan;

typedef struct SdsSigmoidMoeReq
{
	SparkDeviceStage *stage;
	SparkDeviceQueue *queue;
	SparkTensor input;
	SparkTensor router_w;
	SparkTensor router_b;
	SparkTensor router_logits;
	SparkDeviceExpertsScratch *experts;
	const SparkDeviceExpertMatrix *w1;
	const SparkDeviceExpertMatrix *w3;
	const SparkDeviceExpertMatrix *w2;
	uint32_t rows;
	uint32_t hidden;
	uint32_t total_experts;
	uint32_t local_experts;
	uint32_t top_k;
	uint32_t moe_inter;
	uint32_t tp_degree;
	uint32_t weighted;
} SdsSigmoidMoeReq;

typedef struct SdsLatentStepCtx
{
	SparkDeviceStage *stage;
	SparkDeviceFrame *frame;
	const SparkNormParams *norm;
	const SparkDeviceLatentAttentionShape *attn_shape;
	const SparkDeviceLatentAttentionRope *rope;
	SparkDeviceLatentAttentionScratch *attn_scratch;
	SparkTensor normed;
	SparkTensor partial;
} SdsLatentStepCtx;

static inline SparkStatus SdsBindLayerTensors(
	SparkDeviceStage *stage,
	const SparkStageRunnerDeviceWeights *weights,
	uint32_t layer,
	const SdsTensorSpec *items,
	uint32_t count)
{
	SparkStatus st = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < count && st == SPARK_STATUS_OK; i++ )
	{
		st = SparkDeviceStageLayerTensor(
			stage, weights, layer, items[i].name,
			items[i].kind, items[i].bytes, items[i].out);
	}
	return st;
}

static inline SparkStatus SdsBindGlobalTensors(
	SparkDeviceStage *stage,
	const SparkStageRunnerDeviceWeights *weights,
	const SdsTensorSpec *items,
	uint32_t count)
{
	SparkStatus st = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < count && st == SPARK_STATUS_OK; i++ )
	{
		st = SparkDeviceStageTensor(
			stage, weights, items[i].name,
			items[i].kind, items[i].bytes, items[i].out);
	}
	return st;
}

static inline SparkStatus SdsBindLayerWeights(
	SparkDeviceStage *stage,
	const SparkStageRunnerDeviceWeights *weights,
	uint32_t layer,
	const SdsWeightSpec *items,
	uint32_t count)
{
	SparkStatus st = SPARK_STATUS_OK;
	for ( uint32_t i = 0u; i < count && st == SPARK_STATUS_OK; i++ )
	{
		st = SparkDeviceStageLayerWeight(
			stage, weights, layer, items[i].name,
			items[i].rows, items[i].cols, items[i].out);
	}
	return st;
}

static inline SparkStatus SdsBindModelLayers(const SdsBindPlan *plan)
{
	SdsLayerSlots slots = { 0u, 0u };
	SparkStatus st = SparkDeviceStageTensor(
		plan->stage, plan->weights, plan->head_name,
		plan->head_kind, plan->head_bytes, plan->head_out);
	for ( uint32_t i = 0u; i < plan->layers && st == SPARK_STATUS_OK; i++ )
	{
		st = plan->bind_layer(plan->state, plan->weights, i, &slots);
	}
	return st;
}

static inline SdsTensorSpec SdsBf16Spec(const char *name, uint32_t elems, SparkTensor *out)
{
	return (SdsTensorSpec){ name, "bf16", (uint64_t)elems * 2u, out };
}

static inline SparkStatus SdsBindBaseLayers(
	SparkDeviceStageBase *base,
	const SparkStageRunnerDeviceWeights *weights,
	SdsTensorSpec head,
	uint32_t layers,
	SdsBindLayerFn fn)
{
	const SdsBindPlan plan = {
		&base->stage, weights, head.name, head.kind, head.bytes, head.out, layers, base, fn
	};
	return SdsBindModelLayers(&plan);
}

static inline SparkStatus SdsReadPackDim(
	SparkNamedPack *pack,
	const char *key,
	uint32_t *target,
	SparkStatus status,
	uint32_t *bad_zero)
{
	if ( target == 0 )
	{
		return status;
	}
	SPARK_TRY(status, SparkNamedPackConfigU32(pack, key, target));
	if ( status == SPARK_STATUS_OK && *target == 0u )
	{
		*bad_zero = 1u;
	}
	return status;
}

static inline SparkStatus SdsConfigureMoePack(const SdsMoePackCfg *cfg)
{
	SparkDeviceStage *s = cfg->stage;
	uint32_t bad_zero = 0u;
	SparkStatus st = SparkDeviceStageExpectConfig(s, cfg->expect, cfg->expect_count);
	st = SdsReadPackDim(&s->pack, "dense_rows", cfg->dense_rows, st, &bad_zero);
	st = SdsReadPackDim(&s->pack, "shared_rows", cfg->shared_rows, st, &bad_zero);
	st = SdsReadPackDim(&s->pack, "latent_rows", cfg->latent_rows, st, &bad_zero);
	st = SdsReadPackDim(&s->pack, "local_experts", cfg->local_experts, st, &bad_zero);
	if ( st == SPARK_STATUS_OK && cfg->is_fp8 != 0 )
	{
		if ( SparkNamedPackConfigU32(&s->pack, "is_fp8", cfg->is_fp8) != SPARK_STATUS_OK )
		{
			*cfg->is_fp8 = 0u;
		}
	}
	if ( st == SPARK_STATUS_OK && bad_zero != 0u )
	{
		return SparkDeviceStageRefuse(s, SPARK_STATUS_INVALID_ARGUMENT, cfg->err_msg);
	}
	return st;
}

static inline uint32_t sds_expert_elems_ok(
	uint32_t local_experts, uint32_t rows, uint32_t cols, uint64_t *elems_out)
{
	if ( local_experts == 0u || rows == 0u || cols == 0u )
		return 0u;
	const uint64_t le_rows = (uint64_t)local_experts * rows;
	if ( cols > UINT64_MAX / le_rows )
		return 0u;
	*elems_out = le_rows * cols;
	return 1u;
}

static inline SparkStatus SdsBindRoutedExpert(
	const SdsExpertReq *req,
	SparkDeviceExpertMatrix *matrix)
{
	uint64_t elems = 0u;
	if ( req == 0 || matrix == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( !sds_expert_elems_ok(req->local_experts, req->rows, req->cols, &elems) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( req->is_fp8 != 0u )
	{
		if ( req->fp8_block == 0u )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		const uint64_t le_rows = (uint64_t)req->local_experts * req->rows;
		const uint64_t sc_cols = ((uint64_t)req->cols + req->fp8_block - 1u) / req->fp8_block;
		if ( sc_cols > (UINT64_MAX / sizeof(float)) / le_rows )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		const uint64_t sc_bytes = le_rows * sc_cols * sizeof(float);
		return SparkDeviceStageBindExpertMatrix(
			req->stage, req->weights, req->layer, req->name,
			"fp8_e4m3", ".", "f32", SPARK_WEIGHT_CODEC_FP8_E4M3, 0u,
			req->local_experts, req->top_k, elems, sc_bytes, matrix);
	}
	if ( elems > UINT64_MAX / 2u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStatus st = SparkDeviceStageLayerTensor(
			req->stage, req->weights, req->layer, req->name,
			"bf16", elems * 2u, &matrix->values);
	matrix->codec = SPARK_WEIGHT_CODEC_BF16;
	matrix->scale = (SparkTensor){ 0 };
	matrix->scale_group = 0u;
	if ( st == SPARK_STATUS_OK )
	{
		SparkDeviceStageNoteRouted(
			req->stage, matrix->values.bytes, req->local_experts, req->top_k);
	}
	return st;
}

static inline SparkStatus SdsBindNvfp4Expert(
	const SdsNvfp4Req *req,
	SparkDeviceExpertMatrix *matrix)
{
	uint64_t elems = 0u;
	if ( req == 0 || matrix == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( !sds_expert_elems_ok(req->local_experts, req->rows, req->cols, &elems) ||
	     (req->cols % 16u) != 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint64_t gbytes = (uint64_t)req->local_experts * sizeof(float);
	const uint64_t plane = elems / 16u;
	if ( plane > UINT64_MAX - gbytes )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	char sc_name[64];
	SparkTensor full_scale = { 0 };
	snprintf(sc_name, sizeof(sc_name), "%s.scale", req->name);
	SparkStatus st = SparkDeviceStageLayerTensor(
			req->stage, req->weights, req->layer, req->name,
			req->val_kind, elems / 2u, &matrix->values);
	SPARK_TRY(st, SparkDeviceStageLayerTensor(
			req->stage, req->weights, req->layer, sc_name,
			req->scale_kind, gbytes + plane, &full_scale));
	if ( st == SPARK_STATUS_OK )
	{
		matrix->codec = SPARK_WEIGHT_CODEC_NVFP4_E2M1;
		matrix->scale_group = 16u;
		matrix->global = SparkTensorSlice(full_scale, 0u, gbytes);
		matrix->scale = SparkTensorSlice(full_scale, gbytes, plane);
		SparkDeviceStageNoteRouted(
			req->stage, matrix->values.bytes + full_scale.bytes,
			req->local_experts, req->top_k);
	}
	return st;
}

static inline uint32_t sds_tail_rope_valid(const SdsTailRopeSpec *spec)
{
	if ( spec == 0 || (spec->rope_dim & 1u) != 0u || spec->width < spec->rope_dim )
		return 0u;
	if ( (spec->rope_dim / 2u) > SPARK_KERNEL_ROPE_PAIRS )
		return 0u;
	if ( spec->rope_dim != 0u && spec->table == 0 )
		return 0u;
	if ( spec->width != 0u && spec->heads > UINT32_MAX / spec->width )
		return 0u;
	return 1u;
}

static inline SparkHeadRopeParams SdsTailRope(const SdsTailRopeSpec *spec)
{
	if ( !sds_tail_rope_valid(spec) )
		return (SparkHeadRopeParams){ 0 };
	const uint32_t rope = spec->rope_dim;
	const uint32_t pairs = rope / 2u;
	const uint32_t row_stride = spec->heads * spec->width;
	SparkHeadRopeParams p = {
		.heads = spec->heads,
		.head_dimension = rope,
		.rope_dimension = rope,
		.input_stride = row_stride,
		.output_stride = row_stride,
		.input_offset = spec->width - rope,
		.input_head_stride = spec->width,
		.output_head_stride = spec->width,
		.plain = 1u,
		.interleaved = 1u,
		.scale = 1.0f
	};
	for ( uint32_t pair = 0u; pair < pairs; pair++ )
		p.inverse_frequency[pair] = spec->sign * spec->table[pair];
	return p;
}

static inline SparkStatus SdsTailRopeChecked(const SdsTailRopeSpec *spec, SparkHeadRopeParams *out)
{
	if ( out == 0 || !sds_tail_rope_valid(spec) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*out = SdsTailRope(spec);
	return SPARK_STATUS_OK;
}

static inline SparkStatus SdsStoreSingleKv(const SdsSingleKvReq *req)
{
	SparkOpsPaged paged = SparkDeviceStagePaged(req->stage, &req->frame->t, req->kv_layer);
	const SparkKvParams p = {
		.rows = req->frame->t.rows,
		.kv_heads = 1u,
		.head_dimension = req->head_dim,
		.key_stride = req->head_dim,
		.value_stride = req->head_dim,
		.page_slots = paged.page_slots,
		.pages_per_sequence = paged.pages_per_sequence,
		.pool_pages = paged.pool_pages,
		.skip = req->skip
	};
	paged.positions = req->pos;
	return SparkOpsKvStore(
		req->stage->ops, req->frame->queue, &paged, req->rows, req->rows, &p);
}

typedef SparkStatus (*SdsMlpLinearFn)(
	const SdsSplitMlpPlan *plan,
	const void *weight,
	SparkTensor input,
	SparkTensor output,
	const uint32_t dims[3]);

static inline SparkStatus SdsMlpLinTensor(
	const SdsSplitMlpPlan *p,
	const void *w,
	SparkTensor x,
	SparkTensor y,
	const uint32_t dims[3])
{
	return SparkDeviceLinear(
		p->stage, p->frame->queue, x, dims[0], *(const SparkTensor *)w,
		y, dims[2], p->frame->t.rows, dims[0], dims[1]);
}

static inline SparkStatus SdsMlpLinWeight(
	const SdsSplitMlpPlan *p,
	const void *w,
	SparkTensor x,
	SparkTensor y,
	const uint32_t dims[3])
{
	return SparkDeviceLinearWeight(
		p->stage, p->frame->queue, x, dims[0], (const SparkDeviceWeight *)w,
		y, dims[2], p->frame->t.rows, dims[0], dims[1]);
}

static inline uint32_t sds_split_mlp_valid(const SdsSplitMlpPlan *p)
{
	uint64_t rows;
	uint64_t inter_b;
	uint64_t hid_b;
	if ( p->hidden == 0u || p->inter == 0u || p->inter > UINT32_MAX / 2u )
		return 0u;
	rows = p->frame->t.rows;
	inter_b = (uint64_t)p->inter * 2u;
	hid_b = (uint64_t)p->hidden * 2u;
	if ( inter_b * 2u > UINT64_MAX / rows || hid_b > UINT64_MAX / rows )
		return 0u;
	if ( p->gate_buf.bytes < rows * inter_b * 2u || p->act_buf.bytes < rows * inter_b )
		return 0u;
	return (p->normed.bytes >= rows * hid_b && p->out.bytes >= rows * hid_b) ? 1u : 0u;
}

static inline SparkStatus SdsSplitMlpRun(
	const SdsSplitMlpPlan *p,
	const void *g,
	const void *u,
	const void *d,
	SdsMlpLinearFn lin)
{
	if ( p == 0 || p->stage == 0 || p->frame == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( g == 0 || u == 0 || d == 0 || lin == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( p->frame->t.rows == 0u )
		return SPARK_STATUS_OK;
	if ( !sds_split_mlp_valid(p) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint64_t up_off = (uint64_t)p->inter * 2u;
	const SparkTensor up_dst = SparkTensorSlice(p->gate_buf, up_off, p->gate_buf.bytes - up_off);
	const uint32_t gu_dims[3] = { p->hidden, p->inter, 2u * p->inter };
	const uint32_t dn_dims[3] = { p->inter, p->hidden, p->hidden };
	const SparkSiluMulParams sp = {
		.rows = p->frame->t.rows, .dimension = p->inter,
		.input_stride = 2u * p->inter, .output_stride = p->inter, .limit = p->limit
	};
	SparkStatus st = lin(p, g, p->normed, p->gate_buf, gu_dims);
	SPARK_TRY(st, lin(p, u, p->normed, up_dst, gu_dims));
	SPARK_TRY(st, SparkOpsGatedMul(p->stage->ops, p->frame->queue, p->gate_buf, p->act_buf, &sp, p->activation));
	SPARK_TRY(st, lin(p, d, p->act_buf, p->out, dn_dims));
	return st;
}

static inline SparkStatus SdsSplitMlpTensor(
	const SdsSplitMlpPlan *plan,
	SparkTensor gate,
	SparkTensor up,
	SparkTensor down)
{
	return SdsSplitMlpRun(plan, &gate, &up, &down, SdsMlpLinTensor);
}

static inline SparkStatus SdsSplitMlpWeight(
	const SdsSplitMlpPlan *plan,
	const SparkDeviceWeight *gate,
	const SparkDeviceWeight *up,
	const SparkDeviceWeight *down)
{
	return SdsSplitMlpRun(plan, gate, up, down, SdsMlpLinWeight);
}

static inline SparkStatus SdsSigmoidMoeRoute(
	const SdsSigmoidMoeReq *req,
	SparkRouteParams *route_out)
{
	const SparkDeviceRoutedFfnShape ffn = {
		req->local_experts, req->top_k, req->moe_inter,
		SPARK_GATED_SILU, req->weighted, 0.0f, 0.0f, 0u
	};
	SparkStatus st = SparkDeviceStageRouteSigmoid(
		req->stage, req->queue, req->input, req->router_w, req->router_b,
		req->router_logits, req->experts, req->rows, req->hidden,
		req->total_experts, req->local_experts, req->top_k, req->tp_degree,
		1.0f, 1u, 0u, 0u, 0u, req->hidden, route_out);
	SPARK_TRY(st, SparkDeviceRoutedFfn(
		req->stage, req->queue, &ffn, req->rows,
		req->w1, req->w3, req->w2, req->experts, req->input));
	return st;
}

static inline SparkStatus SdsRunLatentSublayer(
	const SdsLatentStepCtx *ctx,
	SparkTensor input_norm,
	SparkTensor post_norm,
	const SparkDeviceLatentAttentionWeights *attn_weights,
	uint32_t layer_idx)
{
	SparkDeviceStage *s = ctx->stage;
	SparkDeviceFrame *f = ctx->frame;
	SparkStatus st = SparkOpsRmsNormBf16(
		s->ops, f->queue, f->t.hidden, input_norm, ctx->normed, ctx->norm);
	SPARK_TRY(st, SparkDeviceLatentAttention(
		s, f->queue, ctx->attn_shape, ctx->rope, &f->t,
		attn_weights, layer_idx, ctx->attn_scratch, ctx->normed, ctx->partial));
	SPARK_TRY(st, SparkDeviceStageAllReduce(s, f->queue, ctx->partial, f->t.rows));
	SPARK_TRY(st, SparkDeviceStageAddRows(s, f, ctx->partial));
	SPARK_TRY(st, SparkOpsRmsNormBf16(
		s->ops, f->queue, f->t.hidden, post_norm, ctx->normed, ctx->norm));
	return st;
}

static inline SparkStatus SdsFinishLatentLayer(
	const SdsLatentStepCtx *ctx,
	SparkStatus st,
	uint32_t layer_idx)
{
	SparkDeviceStage *s = ctx->stage;
	SparkDeviceFrame *f = ctx->frame;
	SPARK_TRY(st, SparkDeviceStageAllReduce(s, f->queue, ctx->partial, f->t.rows));
	SPARK_TRY(st, SparkDeviceStageAddRows(s, f, ctx->partial));
	SPARK_TRY(st, SparkDeviceStageLayerDoneDump(s, f, layer_idx));
	return st;
}

static inline SparkStatus SdsCombineSharedMoe(
	const SdsSigmoidMoeReq *req,
	SparkTensor shared_out,
	SparkTensor partial,
	const SparkRouteParams *route,
	SparkStatus st)
{
	SPARK_TRY(st, SparkOpsRouteCombineShared(
		req->stage->ops, req->queue, req->experts->out, shared_out, partial, route));
	return st;
}

static inline SparkDeviceRoutedFfnShape SdsSiluRoutedFfn(
	uint32_t local_experts,
	uint32_t top_k,
	uint32_t moe_inter)
{
	SparkDeviceRoutedFfnShape s = {
		local_experts, top_k, moe_inter, SPARK_GATED_SILU, 0u, 0.0f, 0.0f, 0u
	};
	return s;
}

static inline SparkKvParams SdsMakePagedKvParams(
	uint32_t rows,
	uint32_t kv_heads,
	uint32_t head_dim,
	uint32_t kvw,
	const SparkOpsPaged *paged)
{
	SparkKvParams p;
	memset(&p, 0, sizeof(p));
	p.rows = rows;
	p.kv_heads = kv_heads;
	p.head_dimension = head_dim;
	p.page_slots = paged->page_slots;
	p.pages_per_sequence = paged->pages_per_sequence;
	p.key_stride = kvw;
	p.value_stride = kvw;
	p.pool_pages = paged->pool_pages;
	return p;
}

static inline void SdsBindLatentBase(
	SdsLatentStepCtx *ctx,
	SparkDeviceStage *stage,
	SparkDeviceFrame *frame,
	const SparkNormParams *norm)
{
	ctx->stage = stage;
	ctx->frame = frame;
	ctx->norm = norm;
}

static inline void SdsBindLatentAttn(
	SdsLatentStepCtx *ctx,
	const SparkDeviceLatentAttentionShape *shape,
	const SparkDeviceLatentAttentionRope *rope,
	SparkDeviceLatentAttentionScratch *scratch)
{
	ctx->attn_shape = shape;
	ctx->rope = rope;
	ctx->attn_scratch = scratch;
}

static inline uint32_t SdsFrameMaxPos(const SparkDeviceFrame *frame)
{
	uint32_t best = 0u;
	for ( uint32_t r = 0u; frame->t.host_positions != 0 && r < frame->t.rows; r++ )
	{
		if ( frame->t.host_positions[r] > best )
		{
			best = frame->t.host_positions[r];
		}
	}
	return best;
}

static inline uint32_t SdsDeltaPools(
	uint32_t layers,
	const SparkDeviceChannelDeltaShape *shape,
	SparkDeviceStageRecurrentPlan *pools)
{
	pools[0] = (SparkDeviceStageRecurrentPlan){ layers, SparkDeviceChannelDeltaStateBytes(shape) };
	pools[1] = (SparkDeviceStageRecurrentPlan){ layers, SparkDeviceChannelDeltaWindowBytes(shape) };
	return SPARK_DEVICE_GATED_DELTA_POOLS;
}

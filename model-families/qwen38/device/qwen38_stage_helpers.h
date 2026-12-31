#pragma once

#include <math.h>
#include "inference/runner/device_indexer.h"
#include "sparkpipe/spark_device_stage_common.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_qwen38_27b_stage_model.h"
#include "sparkpipe/spark_qwen38_device_stage.h"
#include "sparkpipe/spark_qwen38_family.h"
#include "sparkpipe/spark_qwen38_flash_stage_model.h"
#include "sparkpipe/spark_qwen38_max_stage_model.h"

#define QD_MAX_LAYERS 92u
#define QD_PLE_HISTORY_POOL 3u
#define QD_INDEX_WINDOW_POOL 4u
#define QD_INDEX_RATIO SPARK_QWEN38_FLASH_STAGE_INDEX_RATIO
#define QD_COUNT(a) ((uint32_t)(sizeof(a) / sizeof(*(a))))
#define QD_PERIOD 4u
#define QD_PHASE 3u
#define QD_GDN_KEY_HEADS 16u
#define QD_HEAD_DIM 256u
#define QD_ROPE_DIM 64u
#define QD_PLE_WINDOW_POOL 2u
#define QD_PLE_HISTORY 4u
#define QD_PLE_LAYER 1u
#define QD_PLE_ORDERS 2u
#define QD_PLE_HEADS 8u
#define QD_PLE_COLUMNS 16u
#define QD_PLE_CONV 4u
#define QD_PLE_DILATION 3u
#define QD_PLE_EOS 248044u
#define QD_INDEX_HEADS 4u
#define QD_INDEX_BUDGET 2048u
#define QD_INDEX_DIM SPARK_QWEN38_FLASH_STAGE_INDEX_DIM
#define QD_INDEX_WIDTH (5u * SPARK_QWEN38_FLASH_STAGE_INDEX_DIM)
#define QD_INDEX_BLOCKS (2048u / QD_INDEX_RATIO)
#define QD_INDEX_EXPANDED ((2048u / QD_INDEX_RATIO) * QD_INDEX_RATIO + QD_INDEX_RATIO - 1u)
#define QD_DENSE_INDEX_POS ((2048u / QD_INDEX_RATIO + 1u) * QD_INDEX_RATIO - 1u)
#define QD_ROPE_THETA 10000000.0f

typedef struct QdVariant
{
	const char *tag;
	uint32_t tp_degree;
	uint32_t hidden;
	uint32_t layers;
	uint32_t vocab;
	uint32_t gdn_value_heads;
	uint32_t heads;
	uint32_t kv_heads;
	uint32_t rank_heads;
	uint32_t moe;
	uint32_t experts;
	uint32_t local_experts;
	uint32_t top_k;
	uint32_t moe_inter;
	uint32_t expert_bf16;
	uint32_t gdn_sigmoid_gate;
	uint32_t rope_rounded_terms;
	uint32_t tied_head;
	uint32_t streams;
	uint32_t hc_low_rank;
	uint32_t ple;
	uint32_t ple_head_dim;
	uint32_t indexer;
} QdVariant;

typedef struct QdHyper
{
	SparkTensor norm;
	SparkTensor down;
	SparkTensor up;
	SparkTensor inject;
} QdHyper;

typedef struct QdPleWeights
{
	SparkTensor key;
	SparkTensor value;
	SparkTensor norm_key;
	SparkTensor norm_query;
	SparkTensor norm_conv;
	SparkTensor conv;
	SparkTensor multipliers;
	SparkTensor primes;
	SparkTensor offsets;
	SparkTensor table;
	SparkTensor table_scale;
	uint64_t table_rows;
} QdPleWeights;

typedef struct QdFrame
{
	SparkDeviceFrame base;
	uint32_t sparse;
} QdFrame;

typedef struct QdLayer
{
	SparkTensor input_norm;
	SparkTensor post_norm;
	SparkTensor router;
	SparkTensor shared_gate;
	SparkTensor shared_gate_up;
	SparkTensor shared_down;
	SparkTensor index_qk;
	SparkTensor index_q_norm;
	SparkTensor index_k_norm;
	SparkDeviceFfnWeights ffn;
	SparkDeviceGatedDeltaWeights delta;
	SparkDeviceAttentionWeights attention;
	QdHyper hyper[2];
	SparkDeviceExpertMatrix gate;
	SparkDeviceExpertMatrix up;
	SparkDeviceExpertMatrix down;
	uint32_t recurrent_index;
	uint32_t kv_index;
} QdLayer;

typedef struct QdState
{
	SparkDeviceStageBase base;
	const QdVariant *v;
	SparkDeviceGatedDeltaShape delta_shape;
	SparkDeviceAttentionShape attention_shape;
	SparkDeviceGatedDeltaScratch delta;
	SparkDeviceAttentionScratch attention;
	SparkDeviceFfnScratch ffn_scratch;
	SparkDeviceAttentionRope rope;
	SparkDeviceExpertsScratch experts;
	SparkIndexerShape index_shape;
	SparkIndexerShape index_store_shape;
	SparkHeadRopeParams index_query_rope;
	SparkHeadRopeParams index_key_rope;
	QdHyper final_hyper;
	QdPleWeights ple;
	QdLayer layers[QD_MAX_LAYERS];
	uint32_t ffn;
	uint32_t fp8;
	uint32_t shared_rows;
	uint32_t index_score_stride;
	SparkTensor normed;
	SparkTensor partial;
	SparkTensor residual;
	SparkTensor hc_normed;
	SparkTensor hc_low;
	SparkTensor hc_up;
	SparkTensor hc_inject;
	SparkTensor router_logits;
	SparkTensor shared_gate_up;
	SparkTensor shared_act;
	SparkTensor shared_out;
	SparkTensor shared_logit;
	SparkTensor ple_ids;
	SparkTensor ple_embed;
	SparkTensor ple_key;
	SparkTensor ple_value;
	SparkTensor ple_query;
	SparkTensor ple_gated;
	SparkTensor ple_conv_in;
	SparkTensor ple_conv_out;
	SparkTensor ple_keep;
	SparkTensor index_qk;
	SparkTensor index_query;
	SparkTensor index_pooled;
	SparkTensor index_store;
	SparkTensor index_rope;
	SparkTensor index_last;
	SparkTensor index_scores;
	SparkTensor index_selected;
	SparkTensor index_expanded;
	SparkTensor index_keep;
} QdState;

static inline bool QdIsAttn(uint32_t index)
{
	return index % QD_PERIOD == QD_PHASE;
}

static inline uint32_t QdAttnLayers(const QdVariant *v)
{
	return v->layers / QD_PERIOD;
}

static inline uint32_t QdGdnLayers(const QdVariant *v)
{
	return v->layers - QdAttnLayers(v);
}

static inline bool QdIsHyper(const QdVariant *v)
{
	return v->streams > 1u;
}

static inline uint32_t QdResidual(const QdVariant *v)
{
	return v->streams * v->hidden;
}

static inline uint32_t QdMixWidth(const QdState *s)
{
	return (uint32_t)SparkDeviceStageMax(
		SparkDeviceGatedDeltaMix(&s->delta_shape),
		SparkDeviceAttentionFusedWidth(&s->attention_shape));
}

static inline uint32_t QdGatedWidth(const QdState *s)
{
	return (uint32_t)SparkDeviceStageMax(
		SparkDeviceGatedDeltaValues(&s->delta_shape),
		SparkDeviceAttentionQueryWidth(&s->attention_shape));
}

static inline SparkHyperParams QdHyperShape(uint32_t rows, uint32_t streams, uint32_t width)
{
	return (SparkHyperParams){
		.rows = rows, .streams = streams, .width = width, .epsilon = QH_EPSILON
	};
}

static inline void QdIndexRope(
	SparkHeadRopeParams *p,
	uint32_t heads,
	uint32_t in_s,
	uint32_t out_s)
{
	*p = (SparkHeadRopeParams){
		.heads = heads, .head_dimension = QD_INDEX_DIM, .input_stride = in_s,
		.input_head_stride = QD_INDEX_DIM, .output_stride = out_s,
		.rope_dimension = QD_ROPE_DIM, .epsilon = QH_EPSILON, .has_weight = 1u,
		.rope_rounding = SPARK_ROPE_ROUNDING_FP32, .scale = 1.0f
	};
	for ( uint32_t i = 0u; i < QD_ROPE_DIM / 2u; i++ )
	{
		p->inverse_frequency[i] = (float)(
			1.0 / pow((double)QD_ROPE_THETA, (double)(2u * i) / (double)QD_ROPE_DIM));
	}
}

static inline uint32_t QdAppendBaseSlices(QdState *state, SparkDeviceStageSlice *slices)
{
	const QdVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t rows = s->max_rows;
	const uint64_t hidden = v->hidden;
	const SparkDeviceGatedDeltaShape *d = &state->delta_shape;
	const SparkDeviceAttentionShape *a = &state->attention_shape;
	const uint32_t lheads = a->heads / v->tp_degree;
	const uint64_t idx_rec = v->indexer != 0u
		? SparkIndexerAttentionScratchBytes(s->max_rows, lheads, a->head_dimension, QD_INDEX_EXPANDED)
		: 0u;
	const uint64_t records = SparkDeviceStageMax(
		SparkOpsAttentionScratchBytes(s->max_rows, lheads, a->head_dimension, s->max_positions),
		idx_rec);
	const SparkDeviceStageSlice plan[] = {
		{ rows * hidden * 2u, &state->normed },
		{ rows * hidden * 2u, &state->partial },
		{ rows * QdMixWidth(state) * 2u, &state->delta.mix },
		{ rows * SparkDeviceGatedDeltaGates(d) * 2u, &state->delta.gates },
		{ SparkOpsDeltaScratchBytes(s->max_rows, d->key_heads, d->value_heads, d->key_dimension), &state->delta.delta },
		{ rows * SparkDeviceGatedDeltaValues(d) * 2u, &state->delta.core },
		{ rows * QdGatedWidth(state) * 2u, &state->delta.gated },
		{ rows * SparkDeviceAttentionQueryWidth(a) * 2u, &state->attention.query },
		{ rows * SparkDeviceAttentionKvWidth(a) * 2u, &state->attention.key },
		{ records, &state->attention.records },
		{ rows * 2u * state->ffn * 2u, &state->ffn_scratch.gate_up },
		{ rows * state->ffn * 2u, &state->ffn_scratch.act },
		{ SparkDeviceGatedDeltaKeepBytes(d, s->verify_rows, QdGdnLayers(v)), &state->delta.keep },
		{ v->ple != 0u ? 0u : SparkDeviceGatedDeltaSnapshotBytes(d), &state->delta.snapshots }
	};
	return SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan);
}

static inline uint32_t QdAppendHyperPleSlices(
	QdState *state,
	SparkDeviceStageSlice *slices,
	uint32_t count)
{
	const QdVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t rows = s->max_rows;
	const uint64_t hidden = v->hidden;
	const uint64_t res_w = QdResidual(v);
	const uint64_t hm = QdIsHyper(v) ? 1u : 0u;
	const uint64_t mm = v->moe != 0u ? 1u : 0u;
	const uint64_t pm = v->ple != 0u ? 1u : 0u;
	const uint64_t residual = hm * rows * res_w * 2u;
	const uint64_t ple_b = pm * residual;
	const uint64_t dq_w = SparkDeviceStageMax(
		2u * (uint64_t)state->ffn, SparkDeviceStageMax(QdMixWidth(state), QdGatedWidth(state)));
	const SparkDeviceStageSlice plan[] = {
		{ state->fp8 != 0u ? dq_w * hidden * 2u : 0u, &s->dequant },
		{ residual, &state->residual },
		{ residual, &state->hc_normed },
		{ hm * rows * v->hc_low_rank * 2u, &state->hc_low },
		{ residual, &state->hc_up },
		{ hm * rows * v->streams * sizeof(float), &state->hc_inject },
		{ mm * rows * v->experts * 2u, &state->router_logits },
		{ rows * 2u * state->shared_rows * 2u, &state->shared_gate_up },
		{ rows * state->shared_rows * 2u, &state->shared_act },
		{ mm * rows * hidden * 2u, &state->shared_out },
		{ mm * rows * 2u, &state->shared_logit },
		{ pm * rows * QD_PLE_COLUMNS * sizeof(int64_t), &state->ple_ids },
		{ pm * rows * QD_PLE_COLUMNS * v->ple_head_dim * 2u, &state->ple_embed },
		{ ple_b, &state->ple_key },
		{ pm * rows * hidden * 2u, &state->ple_value },
		{ ple_b, &state->ple_query },
		{ ple_b, &state->ple_gated },
		{ ple_b, &state->ple_conv_in },
		{ ple_b, &state->ple_conv_out },
		{ pm * (uint64_t)s->verify_rows * res_w * 2u, &state->ple_keep }
	};
	return SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, plan);
}

static inline uint32_t QdAppendExtraSlices(
	QdState *state,
	SparkDeviceStageSlice *slices,
	uint32_t count)
{
	const QdVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	const uint64_t rows = s->max_rows;
	const uint64_t im = v->indexer != 0u ? 1u : 0u;
	const uint64_t tm = v->tp_degree > 1u ? 1u : 0u;
	const uint64_t fused = SparkDeviceAttentionFusedWidth(&state->attention_shape);
	count = QdAppendHyperPleSlices(state, slices, count);
	const SparkDeviceStageSlice plan[] = {
		{ tm * rows * (fused / v->tp_degree) * 2u, &state->attention.qkv_local },
		{ tm * rows * fused * 2u, &state->attention.qkv_gathered },
		{ im * rows * QD_INDEX_WIDTH * 2u, &state->index_qk },
		{ im * rows * QD_INDEX_HEADS * QD_INDEX_DIM * 2u, &state->index_query },
		{ im * rows * QD_INDEX_DIM * 2u, &state->index_pooled },
		{ im * rows * sizeof(uint32_t), &state->index_store },
		{ im * rows * sizeof(uint32_t), &state->index_rope },
		{ im * rows * sizeof(uint32_t), &state->index_last },
		{ im * SparkIndexerScoreBytes(s->max_rows, state->index_score_stride), &state->index_scores },
		{ im * SparkIndexerSelectedBytes(s->max_rows, QD_INDEX_BLOCKS), &state->index_selected },
		{ im * SparkIndexerSelectedBytes(s->max_rows, QD_INDEX_EXPANDED), &state->index_expanded },
		{ im * (uint64_t)s->verify_rows * QD_INDEX_WIDTH * 2u * QdAttnLayers(v), &state->index_keep }
	};
	return SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, plan);
}

typedef struct QdHyperBindReq
{
	QdState *state;
	const SparkStageRunnerDeviceWeights *weights;
	uint32_t index;
	const char *prefix;
	uint32_t inject;
} QdHyperBindReq;

static inline SparkStatus QdBindHyper(const QdHyperBindReq *req, QdHyper *bound)
{
	const QdVariant *v = req->state->v;
	const uint64_t width = QdResidual(v);
	const SdsTensorSpec items[] = {
		{ "norm", "f32", width * sizeof(float), &bound->norm },
		{ "down", "bf16", (uint64_t)v->hc_low_rank * width * 2u, &bound->down },
		{ "up", "bf16", width * v->hc_low_rank * 2u, &bound->up },
		{ "inject", "bf16", (uint64_t)v->streams * width * 2u, &bound->inject }
	};
	char name[64];
	SparkStatus status = SPARK_STATUS_OK;
	const uint32_t n = req->inject != 0u ? 4u : 3u;
	for ( uint32_t i = 0u; i < n && status == SPARK_STATUS_OK; i++ )
	{
		if ( req->index == v->layers )
		{
			snprintf(name, sizeof(name), "%s%s", req->prefix, items[i].name);
		}
		else
		{
			snprintf(name, sizeof(name), "layers.%u.%s%s", req->index, req->prefix, items[i].name);
		}
		status = SparkDeviceStageTensor(
			&req->state->base.stage, req->weights, name,
			items[i].kind, items[i].bytes, items[i].out);
	}
	return status;
}

typedef struct QdExpertBindReq
{
	QdState *state;
	const SparkStageRunnerDeviceWeights *weights;
	uint32_t index;
	const char *name;
	uint64_t rows;
	uint64_t columns;
} QdExpertBindReq;

static inline SparkStatus QdBindExpert(
	const QdExpertBindReq *req,
	SparkDeviceExpertMatrix *bound)
{
	SparkDeviceStage *s = &req->state->base.stage;
	const QdVariant *v = req->state->v;
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry entry;
	snprintf(key, sizeof(key), "layers.%u.%s", req->index, req->name);
	const bool is_fp8 = SparkNamedPackEntryLoad(&s->pack, key, &entry) == SPARK_STATUS_OK
		&& strcmp(entry.kind, "fp8_e4m3") == 0;
	if ( is_fp8 || v->expert_bf16 != 0u )
	{
		const SdsExpertReq er = {
			s, req->weights, req->index, req->name, req->rows, req->columns,
			v->local_experts, v->top_k, SPARK_FP8_SCALE_K, is_fp8 ? 1u : 0u
		};
		return SdsBindRoutedExpert(&er, bound);
	}
	const SdsNvfp4Req nr = {
		s, req->weights, req->index, req->name, "nvfp4_e2m1", "ue4m3_f32_global",
		req->rows, req->columns, v->local_experts, v->top_k
	};
	return SdsBindNvfp4Expert(&nr, bound);
}

static inline SparkStatus QdBindMoe(
	QdState *state,
	const SparkStageRunnerDeviceWeights *weights,
	uint32_t index,
	QdLayer *layer)
{
	const QdVariant *v = state->v;
	const uint64_t hidden = v->hidden;
	const uint64_t shared = state->shared_rows;
	const SdsTensorSpec items[] = {
		{ "moe_router", "bf16", (uint64_t)v->experts * hidden * 2u, &layer->router },
		{ "moe_shared_gate", "bf16", hidden * 2u, &layer->shared_gate },
		{ "moe_shared_gate_up", "bf16", 2u * shared * hidden * 2u, &layer->shared_gate_up },
		{ "moe_shared_down", "bf16", hidden * shared * 2u, &layer->shared_down }
	};
	const QdExpertBindReq w1 = { state, weights, index, "moe_w1", v->moe_inter, hidden };
	const QdExpertBindReq w3 = { state, weights, index, "moe_w3", v->moe_inter, hidden };
	const QdExpertBindReq w2 = { state, weights, index, "moe_w2", hidden, v->moe_inter };
	SparkStatus status = SdsBindLayerTensors(
		&state->base.stage, weights, index, items, QD_COUNT(items));
	SPARK_TRY(status, QdBindExpert(&w1, &layer->gate));
	SPARK_TRY(status, QdBindExpert(&w3, &layer->up));
	SPARK_TRY(status, QdBindExpert(&w2, &layer->down));
	return status;
}

static inline SparkStatus QdBindPle(
	QdState *state,
	const SparkStageRunnerDeviceWeights *weights)
{
	const QdVariant *v = state->v;
	const uint64_t width = QdResidual(v);
	const uint64_t hidden = v->hidden;
	QdPleWeights *ple = &state->ple;
	uint64_t offset = 0u;
	uint64_t bytes = 0u;
	char name[64];
	snprintf(name, sizeof(name), "layers.%u.ple_table", QD_PLE_LAYER);
	SparkStatus status = SparkDeviceStageEntry(
		&state->base.stage, name, "fp8_e4m3", &offset, &bytes, 0);
	ple->table_rows = bytes / v->ple_head_dim;
	const SdsTensorSpec items[] = {
		{ "ple_table", "fp8_e4m3", ple->table_rows * v->ple_head_dim, &ple->table },
		{ "ple_table_scale", "f32", sizeof(float), &ple->table_scale },
		{ "ple_key", "bf16", width * hidden * 2u, &ple->key },
		{ "ple_value", "bf16", hidden * hidden * 2u, &ple->value },
		{ "ple_norm_key", "f32", width * sizeof(float), &ple->norm_key },
		{ "ple_norm_query", "f32", width * sizeof(float), &ple->norm_query },
		{ "ple_norm_conv", "f32", width * sizeof(float), &ple->norm_conv },
		{ "ple_conv", "bf16", width * QD_PLE_CONV * 2u, &ple->conv },
		{ "ple_multipliers", "i64", (QD_PLE_ORDERS + 1u) * sizeof(int64_t), &ple->multipliers },
		{ "ple_vocab_sizes", "i64", QD_PLE_COLUMNS * sizeof(int64_t), &ple->primes },
		{ "ple_offsets", "i64", QD_PLE_COLUMNS * sizeof(int64_t), &ple->offsets }
	};
	const QdHyperBindReq fh = { state, weights, v->layers, "final_hc_", 0u };
	SPARK_TRY(status, SdsBindLayerTensors(
		&state->base.stage, weights, QD_PLE_LAYER, items, QD_COUNT(items)));
	SPARK_TRY(status, QdBindHyper(&fh, &state->final_hyper));
	return status;
}

static inline SparkStatus QdBindLayer(
	QdState *state,
	const SparkStageRunnerDeviceWeights *weights,
	uint32_t index)
{
	const QdVariant *v = state->v;
	SparkDeviceStage *s = &state->base.stage;
	QdLayer *layer = &state->layers[index];
	SparkStatus status;
	if ( QdIsHyper(v) )
	{
		const QdHyperBindReq h0 = { state, weights, index, "attn_hc_", 1u };
		const QdHyperBindReq h1 = { state, weights, index, "mlp_hc_", 1u };
		status = QdBindHyper(&h0, &layer->hyper[0]);
		SPARK_TRY(status, QdBindHyper(&h1, &layer->hyper[1]));
	}
	else
	{
		const SdsTensorSpec norms[] = {
			{ "input_norm", "f32", (uint64_t)v->hidden * sizeof(float), &layer->input_norm },
			{ "post_norm", "f32", (uint64_t)v->hidden * sizeof(float), &layer->post_norm }
		};
		status = SdsBindLayerTensors(s, weights, index, norms, QD_COUNT(norms));
	}
	SPARK_TRY(status, v->moe != 0u
		? QdBindMoe(state, weights, index, layer)
		: SparkDeviceFfnBind(s, weights, index, state->ffn, &layer->ffn));
	if ( v->indexer != 0u && QdIsAttn(index) )
	{
		const SdsTensorSpec idx[] = {
			{ "attn_index_qk", "bf16", (uint64_t)QD_INDEX_WIDTH * v->hidden * 2u, &layer->index_qk },
			{ "attn_index_q_norm", "f32", (uint64_t)QD_INDEX_DIM * sizeof(float), &layer->index_q_norm },
			{ "attn_index_k_norm", "f32", (uint64_t)QD_INDEX_DIM * sizeof(float), &layer->index_k_norm }
		};
		SPARK_TRY(status, SdsBindLayerTensors(s, weights, index, idx, QD_COUNT(idx)));
	}
	if ( status != SPARK_STATUS_OK )
	{
		return status;
	}
	return QdIsAttn(index)
		? SparkDeviceAttentionBind(s, weights, index, &state->attention_shape, &layer->attention)
		: SparkDeviceGatedDeltaBind(s, weights, index, &state->delta_shape, &layer->delta);
}

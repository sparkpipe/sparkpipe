#include <math.h>
#include "inference/runner/device_indexer.h"
#include "inference/runner/device_stage_c.h"
#include "inference/runner/device_stage_runner.h"
#include "sparkpipe/spark_dsv41_flash_device_stage.h"
#include "sparkpipe/spark_rope_plan.h"

#define D4P_ALIGN 128u
#define D4P_LAYERS 61u
#define D4P_HIDDEN 7168u
#define D4P_VOCAB 129280u
#define D4P_HEADS 128u
#define D4P_HEAD_DIM 512u
#define D4P_ROPE 64u
#define D4P_Q_LORA 1536u
#define D4P_O_GROUPS 16u
#define D4P_O_LORA 1024u
#define D4P_GROUP_IN 4096u
#define D4P_EXPERTS 384u
#define D4P_TOP_K 6u
#define D4P_MOE_INTER 3072u
#define D4P_HASH_LAYERS 3u
#define D4P_STREAMS 4u
#define D4P_RESIDUAL (D4P_STREAMS * D4P_HIDDEN)
#define D4P_WINDOW 128u
#define D4P_IDX_HEADS 64u
#define D4P_IDX_DIM 128u
#define D4P_IDX_WIDTH (D4P_IDX_HEADS * D4P_IDX_DIM)
#define D4P_IDX_TOPK 1024u
#define D4P_POOL128_COUNT 31u
#define D4P_POOL4_COUNT 30u
#define D4P_EPS 1.0e-6f
#define D4P_ROUTE_SCALE 2.5f
#define D4P_SWIGLU_LIMIT 10.0f

typedef struct D4pTBind
{
	const char *name;
	const char *kind;
	uint64_t bytes;
	SparkTensor *out;
} D4pTBind;

typedef struct D4pWBind
{
	const char *name;
	uint32_t rows;
	uint32_t cols;
	SparkDeviceWeight *out;
} D4pWBind;

typedef struct D4pLayer
{
	SparkDeviceHyper hyper[2];
	SparkTensor norm[2], q_norm, kv_norm, sinks, router, router_bias, tid2eid;
	SparkTensor c_kv, c_gate, c_ape, c_norm, ic_kv, ic_gate, ic_ape, ic_norm, idx_weights;
	SparkDeviceWeight q_a, q_b, kv, o_a, o_b, idx_q_b, shared_gate_up, shared_down;
	SparkDeviceExpertMatrix gate, up, down;
} D4pLayer;

typedef struct D4pState
{
	SparkDeviceStageBase base;
	uint32_t tp_degree, heads, query_width, groups, output_width, local_experts, shared_rows;
	SparkHeadRopeParams query_rope, key_rope, output_rope, idx_q_rope, idx_k_rope;
	SparkDeviceHyper hc_head;
	SparkTensor final_norm;
	D4pLayer layers[D4P_LAYERS];
	SparkTensor streams, post, comb, mixed, normed, partial, shared_out, router_logits, pinned;
	SparkTensor q_latent, q_normed, query, kv, attended, records, wo_a_out;
	SparkTensor comp_kv, comp_sc, pooled, latent, idx_k, idx_q, idx_w, idx_scores, selected;
	SparkTensor store[2], rope[2], last[2];
	SparkTensor keep_kv128, keep_sc128, keep_kv4, keep_sc4, keep_ikv4, keep_isc4;
	SparkDeviceFfnScratch ffn;
	SparkDeviceExpertsScratch experts;
	SparkDeviceBuffer host_last;
} D4pState;

static uint32_t D4pEven(uint32_t i)
{
	return i >= 2u && (i & 1u) == 0u ? 1u : 0u;
}

static uint32_t D4pRatio(uint32_t i)
{
	return D4pEven(i) != 0u ? 4u : 128u;
}

static uint32_t D4pPoolIdx(uint32_t i)
{
	if ( D4pEven(i) != 0u )
		return (i - 2u) / 2u;
	return i == 0u ? 0u : (i + 1u) / 2u;
}

static SparkIndexerShape D4pIdxShape(void)
{
	return (SparkIndexerShape){ .heads = D4P_IDX_HEADS, .head_dimension = D4P_IDX_DIM,
		.key_norm = SPARK_INDEXER_NORM_NONE, .key_norm_epsilon = D4P_EPS, .score_scale = 1.0f,
		.topk = D4P_IDX_TOPK, .key_ratio = 4u, .query_stride = D4P_IDX_WIDTH,
		.weight_stride = D4P_IDX_HEADS, .heads_in_order = 1u, .round_bf16 = 1u, .key_stride = D4P_IDX_DIM };
}

static SparkHeadRopeParams D4pTailRope(uint32_t heads, uint32_t width, const float *table, float sign)
{
	SparkHeadRopeParams p = { .heads = heads, .head_dimension = D4P_ROPE, .rope_dimension = D4P_ROPE,
		.input_stride = heads * width, .output_stride = heads * width, .input_offset = width - D4P_ROPE,
		.input_head_stride = width, .output_head_stride = width, .plain = 1u, .interleaved = 1u, .scale = 1.0f };
	for ( uint32_t k = 0u; k < D4P_ROPE / 2u; k++ )
		p.inverse_frequency[k] = sign * table[k];
	return p;
}

static void D4pInit(void *raw, const void *variant)
{
	D4pState *s = (D4pState *)raw;
	const uint32_t tp = *(const uint32_t *)variant;
	s->tp_degree = tp;
	s->heads = D4P_HEADS / tp;
	s->query_width = s->heads * D4P_HEAD_DIM;
	s->groups = D4P_O_GROUPS / tp;
	s->output_width = s->groups * D4P_O_LORA;
	s->local_experts = D4P_EXPERTS / tp;
	s->shared_rows = D4P_MOE_INTER / tp;
}

static void D4pShapes(void *raw)
{
	D4pState *s = (D4pState *)raw;
	const SparkIndexerShape idx = D4pIdxShape();
	float table[SPARK_KERNEL_ROPE_PAIRS];
	s->base.shape = (SparkDeviceStageShape){ .tag = "sparkpipe_dsv4_pro_device", .hidden = D4P_HIDDEN,
		.vocab = D4P_VOCAB, .layers = D4P_LAYERS, .kv_layers = 2u * D4P_LAYERS, .kv_heads = 1u,
		.kv_head_dimension = D4P_HEAD_DIM, .pack_alignment = D4P_ALIGN, .epsilon = D4P_EPS,
		.projection = SPARK_PROJECTION_GEMV, .prenormed_head = 1u, .index_layers = D4P_POOL4_COUNT,
		.index_page_bytes = SparkIndexerCacheBytes(&idx, 1u, SPARK_DEVICE_RUNNER_PAGE_SLOTS) };
	SparkRopeYarnRampTable(table, D4P_ROPE, 160000.0f, 16.0f, 32.0f, 1.0f, 65536u);
	s->query_rope = D4pTailRope(s->heads, D4P_HEAD_DIM, table, 1.0f);
	s->key_rope = D4pTailRope(1u, D4P_HEAD_DIM, table, 1.0f);
	s->output_rope = D4pTailRope(s->heads, D4P_HEAD_DIM, table, -1.0f);
	s->idx_q_rope = D4pTailRope(D4P_IDX_HEADS, D4P_IDX_DIM, table, 1.0f);
	s->idx_k_rope = D4pTailRope(1u, D4P_IDX_DIM, table, 1.0f);
}

static uint32_t D4pPools(const void *raw, SparkDeviceStageRecurrentPlan *pools)
{
	(void)raw;
	pools[0] = (SparkDeviceStageRecurrentPlan){ D4P_POOL128_COUNT, 3u * D4P_HEAD_DIM * sizeof(float) };
	pools[1] = (SparkDeviceStageRecurrentPlan){ D4P_POOL4_COUNT, 9u * D4P_HEAD_DIM * sizeof(float) };
	pools[2] = (SparkDeviceStageRecurrentPlan){ D4P_POOL4_COUNT, 9u * D4P_IDX_DIM * sizeof(float) };
	return 3u;
}

static SparkStatus D4pConfig(void *raw, const SparkStageRunnerModelOpen *request)
{
	D4pState *s = (D4pState *)raw;
	const SparkDeviceStageConfigValue cfg[] = { { "hidden", D4P_HIDDEN }, { "layers", D4P_LAYERS },
		{ "vocab_rows", SparkCeilDivU32(D4P_VOCAB, s->tp_degree) }, { "heads", s->heads },
		{ "experts", D4P_EXPERTS }, { "local_experts", s->local_experts },
		{ "top_k", D4P_TOP_K }, { "shared_rows", s->shared_rows } };
	(void)request;
	return SparkDeviceStageExpectConfig(&s->base.stage, cfg, sizeof(cfg) / sizeof(cfg[0]));
}

static uint32_t D4pScratchKeep(D4pState *s, SparkDeviceStageSlice *slices, uint32_t count)
{
	SparkDeviceStage *st = &s->base.stage;
	const uint64_t r = st->max_rows, vr = st->verify_rows;
	const uint64_t dq_a = SparkDeviceStageMax((uint64_t)s->query_width * D4P_Q_LORA,
		(uint64_t)D4P_IDX_WIDTH * D4P_Q_LORA);
	const uint64_t dq_b = SparkDeviceStageMax((uint64_t)D4P_HIDDEN * s->output_width,
		(uint64_t)2u * s->shared_rows * D4P_HIDDEN);
	const uint64_t dq = SparkDeviceStageMax(dq_a, dq_b);
	const SparkDeviceStageSlice plan[] = {
		{ (uint64_t)D4P_POOL128_COUNT * vr * D4P_HEAD_DIM * 4u, &s->keep_kv128 },
		{ (uint64_t)D4P_POOL128_COUNT * vr * D4P_HEAD_DIM * 4u, &s->keep_sc128 },
		{ (uint64_t)D4P_POOL4_COUNT * vr * 2u * D4P_HEAD_DIM * 4u, &s->keep_kv4 },
		{ (uint64_t)D4P_POOL4_COUNT * vr * 2u * D4P_HEAD_DIM * 4u, &s->keep_sc4 },
		{ (uint64_t)D4P_POOL4_COUNT * vr * 2u * D4P_IDX_DIM * 4u, &s->keep_ikv4 },
		{ (uint64_t)D4P_POOL4_COUNT * vr * 2u * D4P_IDX_DIM * 4u, &s->keep_isc4 },
		{ r * 2u * s->shared_rows * 2u, &s->ffn.gate_up },
		{ r * s->shared_rows * 2u, &s->ffn.act },
		{ dq * 2u, &st->dequant }
	};
	return SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, plan);
}

static uint32_t D4pScratchComp(D4pState *s, SparkDeviceStageSlice *slices, uint32_t count)
{
	SparkDeviceStage *st = &s->base.stage;
	const uint64_t r = st->max_rows, t = r * 4u;
	const uint64_t sf = SparkDeviceStageMax(r * SparkIndexerScoreStride(st->max_positions / 4u + 1u), 256u);
	const SparkDeviceStageSlice plan[] = {
		{ r * 2u * D4P_HEAD_DIM * 4u, &s->comp_kv }, { r * 2u * D4P_HEAD_DIM * 4u, &s->comp_sc },
		{ r * D4P_HEAD_DIM * 2u, &s->pooled }, { r * D4P_HEAD_DIM * 2u, &s->latent },
		{ r * D4P_IDX_DIM * 2u, &s->idx_k }, { r * D4P_IDX_WIDTH * 2u, &s->idx_q },
		{ r * D4P_IDX_HEADS * 2u, &s->idx_w }, { sf * 4u, &s->idx_scores },
		{ SparkIndexerSelectedBytes(st->max_rows, D4P_IDX_TOPK), &s->selected },
		{ t, &s->store[0] }, { t, &s->store[1] }, { t, &s->rope[0] }, { t, &s->rope[1] },
		{ t, &s->last[0] }, { t, &s->last[1] }
	};
	return D4pScratchKeep(s, slices, SPARK_DEVICE_STAGE_APPEND_SLICES(slices, count, plan));
}

static uint32_t D4pScratch(void *raw, SparkDeviceStageSlice *slices)
{
	D4pState *s = (D4pState *)raw;
	SparkDeviceStage *st = &s->base.stage;
	const uint32_t max_pos = st->max_positions;
	const uint32_t pos = max_pos < D4P_IDX_TOPK ? max_pos : D4P_IDX_TOPK;
	const uint64_t r = st->max_rows, h = D4P_HIDDEN, parts = 2u * (((uint64_t)pos + 127u) / 128u);
	const uint64_t rec = SparkDeviceStageMax(
		SparkOpsAttentionScratchBytes(st->max_rows, s->heads, D4P_HEAD_DIM, pos),
		r * s->heads * parts * (D4P_HEAD_DIM + 2u) * 4u);
	const SparkDeviceStageSlice plan[] = {
		{ r * D4P_RESIDUAL * 2u, &s->streams }, { r * D4P_STREAMS * 4u, &s->post },
		{ r * D4P_STREAMS * D4P_STREAMS * 4u, &s->comb }, { r * h * 2u, &s->mixed },
		{ r * h * 2u, &s->normed }, { r * h * 2u, &s->partial }, { r * h * 2u, &s->shared_out },
		{ r * D4P_EXPERTS * 4u, &s->router_logits }, { r * D4P_TOP_K * 4u, &s->pinned },
		{ r * D4P_Q_LORA * 2u, &s->q_latent }, { r * D4P_Q_LORA * 2u, &s->q_normed },
		{ r * s->query_width * 2u, &s->query }, { r * D4P_HEAD_DIM * 2u, &s->kv },
		{ r * s->query_width * 2u, &s->attended }, { rec, &s->records },
		{ r * s->output_width * 2u, &s->wo_a_out }
	};
	const uint32_t n = D4pScratchComp(s, slices, SPARK_DEVICE_STAGE_APPEND_SLICES(slices, 0u, plan));
	return SparkDeviceStageAppendRoutedScratch(&s->experts, r * D4P_TOP_K, D4P_MOE_INTER, h, slices, n);
}

static SparkStatus D4pReserve(void *raw, const SparkStageRunnerModelOpen *request)
{
	D4pState *s = (D4pState *)raw;
	const uint64_t bytes = (uint64_t)2u * s->base.stage.max_rows * sizeof(uint32_t);
	(void)request;
	return SparkDeviceAllocate(&s->host_last, SPARK_DEVICE_SPACE_SHARED_COHERENT, bytes, "dsv4 pro last");
}

static void D4pClose(void *model)
{
	D4pState *s = (D4pState *)model;
	if ( s != 0 && s->host_last.handle != 0u )
		(void)SparkDeviceFree(&s->host_last);
	SparkDeviceStageClose(model);
}

static SparkStatus D4pBindT(SparkDeviceStage *st, const SparkStageRunnerDeviceWeights *w,
	uint32_t i, const D4pTBind *b, uint32_t n)
{
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t k = 0u; k < n && status == SPARK_STATUS_OK; k++ )
		status = SparkDeviceStageLayerTensor(st, w, i, b[k].name, b[k].kind, b[k].bytes, b[k].out);
	return status;
}

static SparkStatus D4pBindW(SparkDeviceStage *st, const SparkStageRunnerDeviceWeights *w,
	uint32_t i, const D4pWBind *b, uint32_t n)
{
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t k = 0u; k < n && status == SPARK_STATUS_OK; k++ )
		status = SparkDeviceStageLayerWeight(st, w, i, b[k].name, b[k].rows, b[k].cols, b[k].out);
	return status;
}

static SparkStatus D4pBindIdx(D4pState *s, const SparkStageRunnerDeviceWeights *w, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	D4pLayer *l = &s->layers[i];
	const D4pTBind it[] = {
		{ "ic_kv", "bf16", (uint64_t)2u * D4P_IDX_DIM * D4P_HIDDEN * 2u, &l->ic_kv },
		{ "ic_gate", "bf16", (uint64_t)2u * D4P_IDX_DIM * D4P_HIDDEN * 2u, &l->ic_gate },
		{ "ic_ape", "f32", (uint64_t)4u * 2u * D4P_IDX_DIM * 4u, &l->ic_ape },
		{ "ic_norm", "f32", D4P_IDX_DIM * 4u, &l->ic_norm },
		{ "idx_weights", "bf16", (uint64_t)D4P_IDX_HEADS * D4P_HIDDEN * 2u, &l->idx_weights }
	};
	SparkStatus status = D4pBindT(st, w, i, it, 5u);
	SPARK_TRY(status, SparkDeviceStageLayerWeight(st, w, i, "idx_q_b", D4P_IDX_WIDTH, D4P_Q_LORA, &l->idx_q_b));
	return status;
}

static SparkStatus D4pBindMoe(D4pState *s, const SparkStageRunnerDeviceWeights *w, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	D4pLayer *l = &s->layers[i];
	SparkStatus status = i < D4P_HASH_LAYERS
		? SparkDeviceStageLayerTensor(st, w, i, "tid2eid", "u32", (uint64_t)D4P_VOCAB * D4P_TOP_K * 4u, &l->tid2eid)
		: SparkDeviceStageLayerTensor(st, w, i, "router_bias", "f32", D4P_EXPERTS * 4u, &l->router_bias);
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(st, w, i, "moe_w1", ".", s->local_experts,
		D4P_TOP_K, D4P_MOE_INTER, D4P_HIDDEN, SPARK_MXFP4_GROUP, &l->gate));
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(st, w, i, "moe_w3", ".", s->local_experts,
		D4P_TOP_K, D4P_MOE_INTER, D4P_HIDDEN, SPARK_MXFP4_GROUP, &l->up));
	SPARK_TRY(status, SparkDeviceStageBindExpertMxfp4(st, w, i, "moe_w2", ".", s->local_experts,
		D4P_TOP_K, D4P_HIDDEN, D4P_MOE_INTER, SPARK_MXFP4_GROUP, &l->down));
	return status;
}

static SparkStatus D4pBindBase(D4pState *s, const SparkStageRunnerDeviceWeights *w, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	D4pLayer *l = &s->layers[i];
	const uint32_t coff = D4pEven(i) != 0u ? 2u : 1u, ratio = D4pRatio(i);
	const D4pTBind t[] = {
		{ "attn_norm", "f32", D4P_HIDDEN * 4u, &l->norm[0] },
		{ "ffn_norm", "f32", D4P_HIDDEN * 4u, &l->norm[1] },
		{ "q_norm", "f32", D4P_Q_LORA * 4u, &l->q_norm },
		{ "kv_norm", "f32", D4P_HEAD_DIM * 4u, &l->kv_norm },
		{ "sinks", "f32", (uint64_t)s->heads * 4u, &l->sinks },
		{ "router", "bf16", (uint64_t)D4P_EXPERTS * D4P_HIDDEN * 2u, &l->router },
		{ "c_kv", "bf16", (uint64_t)coff * D4P_HEAD_DIM * D4P_HIDDEN * 2u, &l->c_kv },
		{ "c_gate", "bf16", (uint64_t)coff * D4P_HEAD_DIM * D4P_HIDDEN * 2u, &l->c_gate },
		{ "c_ape", "f32", (uint64_t)ratio * coff * D4P_HEAD_DIM * 4u, &l->c_ape },
		{ "c_norm", "f32", D4P_HEAD_DIM * 4u, &l->c_norm }
	};
	SparkStatus status = SparkDeviceStageBindLayerHyper(st, w, i, "attn_hc", "_", SPARK_HC_COMB_MIXES,
		D4P_RESIDUAL, 3u, &l->hyper[0]);
	SPARK_TRY(status, SparkDeviceStageBindLayerHyper(st, w, i, "ffn_hc", "_", SPARK_HC_COMB_MIXES,
		D4P_RESIDUAL, 3u, &l->hyper[1]));
	SPARK_TRY(status, D4pBindT(st, w, i, t, 10u));
	return status;
}

static SparkStatus D4pBindLayer(D4pState *s, const SparkStageRunnerDeviceWeights *w, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	D4pLayer *l = &s->layers[i];
	const D4pWBind wb[] = {
		{ "q_a", D4P_Q_LORA, D4P_HIDDEN, &l->q_a }, { "q_b", s->query_width, D4P_Q_LORA, &l->q_b },
		{ "kv", D4P_HEAD_DIM, D4P_HIDDEN, &l->kv }, { "o_a", s->output_width, D4P_GROUP_IN, &l->o_a },
		{ "o_b", D4P_HIDDEN, s->output_width, &l->o_b },
		{ "shared_gate_up", 2u * s->shared_rows, D4P_HIDDEN, &l->shared_gate_up },
		{ "shared_down", D4P_HIDDEN, s->shared_rows, &l->shared_down }
	};
	SparkStatus status = D4pBindBase(s, w, i);
	SPARK_TRY(status, D4pBindW(st, w, i, wb, 7u));
	if ( status == SPARK_STATUS_OK && D4pEven(i) != 0u )
		status = D4pBindIdx(s, w, i);
	SPARK_TRY(status, D4pBindMoe(s, w, i));
	return status;
}

static SparkStatus D4pBind(void *raw, const SparkStageRunnerDeviceWeights *w)
{
	D4pState *s = (D4pState *)raw;
	SparkDeviceStage *st = &s->base.stage;
	SparkStatus status = SparkDeviceStageTensor(st, w, "final_norm", "f32", D4P_HIDDEN * 4u, &s->final_norm);
	SPARK_TRY(status, SparkDeviceStageBindHyper(st, w, "hc_head", "_", D4P_STREAMS, D4P_RESIDUAL, 1u, &s->hc_head));
	for ( uint32_t i = 0u; i < D4P_LAYERS && status == SPARK_STATUS_OK; i++ )
		status = D4pBindLayer(s, w, i);
	return status;
}

static SparkHcParams D4pHcParams(const SparkDeviceFrame *f, uint32_t mixes)
{
	return (SparkHcParams){ .rows = f->t.rows, .streams = D4P_STREAMS, .width = D4P_HIDDEN,
		.mixes = mixes, .norm_epsilon = D4P_EPS, .hc_epsilon = D4P_EPS, .post_magnitude = 2.0f, .iterations = 20u };
}

static SparkStatus D4pNorm(D4pState *s, const SparkDeviceFrame *f, SparkTensor in,
	SparkTensor w, SparkTensor out, uint32_t width)
{
	const SparkNormParams p = SparkDeviceStageNormParams(f->t.rows, width, D4P_EPS);
	return SparkOpsRmsNormResidual(s->base.stage.ops, f->queue, in, 0, w, out, &p);
}

static SparkStatus D4pHeadNorm(D4pState *s, const SparkDeviceFrame *f, SparkTensor q)
{
	const SparkNormParams p = SparkDeviceStageNormParamsEx(f->t.rows * s->heads, D4P_HEAD_DIM, D4P_EPS, 0u, 0u, 1u);
	return SparkOpsRmsNormResidual(s->base.stage.ops, f->queue, q, 0, q, q, &p);
}

static SparkStatus D4pTail(D4pState *s, const SparkDeviceFrame *f, const SparkHeadRopeParams *base,
	SparkTensor rows, SparkTensor pos)
{
	SparkHeadRopeParams p = *base;
	const uint64_t off = (uint64_t)base->input_offset * 2u;
	p.rows = f->t.rows;
	return SparkOpsHeadRmsNormRope(s->base.stage.ops, f->queue, rows, pos, pos,
		SparkTensorSlice(rows, off, rows.bytes - off), &p);
}

static SparkStatus D4pStoreKv(D4pState *s, const SparkDeviceFrame *f, uint32_t kv_layer,
	SparkTensor rows, SparkTensor pos, uint32_t skip)
{
	SparkOpsPaged paged = SparkDeviceStagePaged(&s->base.stage, &f->t, kv_layer);
	const SparkKvParams p = { .rows = f->t.rows, .kv_heads = 1u, .head_dimension = D4P_HEAD_DIM,
		.key_stride = D4P_HEAD_DIM, .value_stride = D4P_HEAD_DIM, .page_slots = paged.page_slots,
		.pages_per_sequence = paged.pages_per_sequence, .pool_pages = paged.pool_pages, .skip = skip };
	paged.positions = pos;
	return SparkOpsKvStore(s->base.stage.ops, f->queue, &paged, rows, rows, &p);
}

static SparkTensor D4pKeepSlice(SparkTensor t, uint32_t idx, uint64_t per_layer)
{
	return SparkTensorSlice(t, (uint64_t)idx * per_layer, per_layer);
}

static uint32_t D4pLongest(const SparkDeviceFrame *f, uint32_t ratio)
{
	uint32_t best = 0u;
	for ( uint32_t r = 0u; r < f->t.rows; r++ )
	{
		const uint32_t cnt = (f->t.host_positions[r] + 1u) / ratio;
		if ( cnt > best )
			best = cnt;
	}
	return best;
}

static SparkStatus D4pCompress(D4pState *s, const SparkDeviceFrame *f, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	const D4pLayer *l = &s->layers[i];
	const uint32_t r4 = D4pEven(i);
	const uint32_t coff = r4 != 0u ? 2u : 1u;
	const uint32_t pidx = D4pPoolIdx(i);
	const uint32_t keep = f->t.sequences.commit == 0u;
	const uint64_t kb = (uint64_t)st->verify_rows * coff * D4P_HEAD_DIM * 4u;
	const SparkTensor kbase = r4 != 0u ? s->keep_kv4 : s->keep_kv128;
	const SparkTensor sbase = r4 != 0u ? s->keep_sc4 : s->keep_sc128;
	const SparkTensor ckv = keep != 0u ? D4pKeepSlice(kbase, pidx, kb) : s->comp_kv;
	const SparkTensor csc = keep != 0u ? D4pKeepSlice(sbase, pidx, kb) : s->comp_sc;
	const uint32_t stride = (r4 != 0u ? 9u : 3u) * D4P_HEAD_DIM;
	const SparkCompressParams cp = { .rows = f->t.rows, .sequences = f->t.sequences.sequences,
		.width = D4P_HEAD_DIM, .ratio = D4pRatio(i), .state_stride = stride,
		.commit = f->t.sequences.commit, .overlap = r4 };
	SparkStatus status = SparkDeviceStageLinearF32(st, f->queue, s->normed, l->c_kv, ckv,
		f->t.rows, D4P_HIDDEN, coff * D4P_HEAD_DIM);
	SPARK_TRY(status, SparkDeviceStageLinearF32(st, f->queue, s->normed, l->c_gate, csc,
		f->t.rows, D4P_HIDDEN, coff * D4P_HEAD_DIM));
	SPARK_TRY(status, SparkOpsKvCompressWindow(st->ops, f->queue, ckv, csc, l->c_ape,
		SparkDeviceStageRecurrent(st, r4, pidx), &f->t.sequences, f->t.positions, 0, s->pooled, &cp));
	SPARK_TRY(status, D4pNorm(s, f, s->pooled, l->c_norm, s->latent, D4P_HEAD_DIM));
	SPARK_TRY(status, D4pTail(s, f, &s->key_rope, s->latent, s->rope[r4]));
	SPARK_TRY(status, D4pStoreKv(s, f, D4P_LAYERS + i, s->latent, s->store[r4], 1u));
	return status;
}

static SparkStatus D4pIdxCompress(D4pState *s, const SparkDeviceFrame *f, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	const D4pLayer *l = &s->layers[i];
	const uint32_t pidx = D4pPoolIdx(i), rows = f->t.rows;
	const uint64_t kb = (uint64_t)st->verify_rows * 2u * D4P_IDX_DIM * 4u;
	const SparkTensor ckv = f->t.sequences.commit == 0u ? D4pKeepSlice(s->keep_ikv4, pidx, kb) : s->comp_kv;
	const SparkTensor csc = f->t.sequences.commit == 0u ? D4pKeepSlice(s->keep_isc4, pidx, kb) : s->comp_sc;
	const SparkCompressParams cp = { .rows = rows, .sequences = f->t.sequences.sequences, .width = D4P_IDX_DIM,
		.ratio = 4u, .state_stride = 9u * D4P_IDX_DIM, .commit = f->t.sequences.commit, .overlap = 1u };
	SparkStatus status = SparkDeviceStageLinearF32(st, f->queue, s->normed, l->ic_kv, ckv,
		rows, D4P_HIDDEN, 2u * D4P_IDX_DIM);
	SPARK_TRY(status, SparkDeviceStageLinearF32(st, f->queue, s->normed, l->ic_gate, csc,
		rows, D4P_HIDDEN, 2u * D4P_IDX_DIM));
	SPARK_TRY(status, SparkOpsKvCompressWindow(st->ops, f->queue, ckv, csc, l->ic_ape,
		SparkDeviceStageRecurrent(st, 2u, pidx), &f->t.sequences, f->t.positions, 0, s->idx_k, &cp));
	return status;
}

static SparkStatus D4pIdxStore(D4pState *s, const SparkDeviceFrame *f, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	const D4pLayer *l = &s->layers[i];
	const uint32_t rows = f->t.rows;
	const SparkIndexerShape shape = D4pIdxShape();
	const SparkIndexerCache cache = SparkDeviceStageIndexCache(st, D4pPoolIdx(i));
	const SparkQdqParams qk = { .rows = rows, .width = D4P_IDX_DIM, .input_stride = D4P_IDX_DIM,
		.output_stride = D4P_IDX_DIM, .format = SPARK_QDQ_FP4_POW2 };
	SparkStatus status = D4pIdxCompress(s, f, i);
	SPARK_TRY(status, D4pNorm(s, f, s->idx_k, l->ic_norm, s->idx_k, D4P_IDX_DIM));
	SPARK_TRY(status, D4pTail(s, f, &s->idx_k_rope, s->idx_k, s->rope[1]));
	SPARK_TRY(status, SparkOpsHadamard128(st->ops, f->queue, s->idx_k, rows));
	SPARK_TRY(status, SparkOpsBlockQdq(st->ops, f->queue, s->idx_k, s->idx_k, &qk));
	SPARK_TRY(status, SparkIndexerStoreKeys(st->ops, f->queue, &cache, s->idx_k, 0, 0, 0,
		f->t.sequence_of_row, s->rope[1], s->store[1], &shape, rows));
	return status;
}

static SparkStatus D4pIdxSelect(D4pState *s, const SparkDeviceFrame *f, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	const D4pLayer *l = &s->layers[i];
	const uint32_t rows = f->t.rows;
	const uint32_t longest = D4pLongest(f, 4u);
	if ( longest <= D4P_IDX_TOPK )
		return SPARK_STATUS_OK;
	const SparkIndexerShape shape = D4pIdxShape();
	const SparkIndexerCache cache = SparkDeviceStageIndexCache(st, D4pPoolIdx(i));
	const SparkQdqParams qq = { .rows = rows, .width = D4P_IDX_WIDTH, .input_stride = D4P_IDX_WIDTH,
		.output_stride = D4P_IDX_WIDTH, .format = SPARK_QDQ_FP4_POW2 };
	const uint32_t stride = SparkIndexerScoreStride(longest);
	const float wscale = (float)(pow(128.0, -0.5) * pow(64.0, -0.5));
	SparkStatus status = SparkDeviceLinearWeight(st, f->queue, s->q_normed, D4P_Q_LORA, &l->idx_q_b,
		s->idx_q, D4P_IDX_WIDTH, rows, D4P_Q_LORA, D4P_IDX_WIDTH);
	SPARK_TRY(status, D4pTail(s, f, &s->idx_q_rope, s->idx_q, f->t.positions));
	SPARK_TRY(status, SparkOpsHadamard128(st->ops, f->queue, s->idx_q, (uint64_t)rows * D4P_IDX_HEADS));
	SPARK_TRY(status, SparkOpsBlockQdq(st->ops, f->queue, s->idx_q, s->idx_q, &qq));
	SPARK_TRY(status, SparkDeviceStageLinearEx(st, f->queue, s->normed, l->idx_weights, s->idx_w,
		rows, D4P_HIDDEN, D4P_IDX_HEADS, 0u));
	SPARK_TRY(status, SparkOpsScaleRows(st->ops, f->queue, s->idx_w, (uint64_t)rows * D4P_IDX_HEADS, wscale));
	SPARK_TRY(status, SparkIndexerScore(st->ops, f->queue, &cache, s->idx_q, s->idx_w,
		f->t.sequence_of_row, f->t.positions, s->idx_scores, &shape, rows, stride));
	SPARK_TRY(status, SparkIndexerTopk(st->ops, f->queue, s->idx_scores, s->selected, rows, stride, D4P_IDX_TOPK));
	return status;
}

static SparkStatus D4pAttend(D4pState *s, const SparkDeviceFrame *f, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	const D4pLayer *l = &s->layers[i];
	const uint32_t r4 = D4pEven(i);
	const uint32_t longest = D4pLongest(f, D4pRatio(i));
	SparkOpsPaged paged = SparkDeviceStagePaged(st, &f->t, i);
	const SparkAttentionParams base = { .rows = f->t.rows, .heads = s->heads, .kv_heads = 1u,
		.head_dimension = D4P_HEAD_DIM, .page_slots = paged.page_slots, .pages_per_sequence = paged.pages_per_sequence,
		.pool_pages = paged.pool_pages, .query_stride = s->query_width, .output_stride = s->query_width,
		.scale = 1.0f / sqrtf((float)D4P_HEAD_DIM), .row_exact = st->step_exact, .has_sinks = 1u, .window = D4P_WINDOW };
	if ( longest == 0u )
		return SparkOpsAttention(st->ops, f->queue, &paged, s->query, s->query, &l->sinks, s->records, s->attended,
			&base, f->t.host_positions, f->t.host_sequence_of_row);
	SparkOpsPaged extra = SparkDeviceStagePaged(st, &f->t, D4P_LAYERS + i);
	extra.positions = s->last[r4];
	if ( r4 == 0u || longest <= D4P_IDX_TOPK )
		return SparkOpsAttentionExtra(st->ops, f->queue, &paged, &extra, s->query, &l->sinks, s->records, s->attended,
			&base, f->t.host_positions, (const uint32_t *)s->host_last.host + (uint64_t)r4 * st->max_rows);
	return SparkIndexerAttentionExtra(st->ops, f->queue, &paged, &extra, s->query, &l->sinks, s->selected,
		D4P_IDX_TOPK, s->records, s->attended, &base, f->t.host_positions);
}

static SparkStatus D4pAttnOut(D4pState *s, const SparkDeviceFrame *f, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	const D4pLayer *l = &s->layers[i];
	const uint32_t rows = f->t.rows;
	SparkStatus status = D4pTail(s, f, &s->output_rope, s->attended, f->t.positions);
	for ( uint32_t g = 0u; g < s->groups && status == SPARK_STATUS_OK; g++ )
	{
		SparkDeviceWeight part = l->o_a;
		const uint64_t e = (uint64_t)D4P_O_LORA * D4P_GROUP_IN;
		const uint64_t fp8 = l->o_a.scale.bytes != 0u;
		const uint64_t vals = fp8 != 0u ? e : e * 2u;
		const uint64_t sg = l->o_a.scale_group;
		const uint64_t scales = sg != 0u ? e / sg : e / SPARK_FP8_SCALE_K * 4u;
		const uint64_t ao = (uint64_t)g * D4P_GROUP_IN * 2u;
		const uint64_t wo = (uint64_t)g * D4P_O_LORA * 2u;
		part.values = SparkTensorSlice(l->o_a.values, g * vals, vals);
		if ( fp8 != 0u )
			part.scale = SparkTensorSlice(l->o_a.scale, g * scales, scales);
		status = SparkDeviceLinearWeight(st, f->queue, SparkTensorSlice(s->attended, ao, s->attended.bytes - ao),
			s->query_width, &part, SparkTensorSlice(s->wo_a_out, wo, s->wo_a_out.bytes - wo),
			s->output_width, rows, D4P_GROUP_IN, D4P_O_LORA);
	}
	SPARK_TRY(status, SparkDeviceLinearWeight(st, f->queue, s->wo_a_out, s->output_width, &l->o_b,
		s->partial, D4P_HIDDEN, rows, s->output_width, D4P_HIDDEN));
	SPARK_TRY(status, SparkDeviceStageAllReduce(st, f->queue, s->partial, rows));
	return status;
}

static SparkStatus D4pAttn(D4pState *s, const SparkDeviceFrame *f, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	const D4pLayer *l = &s->layers[i];
	const uint32_t rows = f->t.rows;
	SparkStatus status = SparkDeviceLinearWeight(st, f->queue, s->normed, D4P_HIDDEN, &l->q_a,
		s->q_latent, D4P_Q_LORA, rows, D4P_HIDDEN, D4P_Q_LORA);
	SPARK_TRY(status, D4pNorm(s, f, s->q_latent, l->q_norm, s->q_normed, D4P_Q_LORA));
	SPARK_TRY(status, SparkDeviceLinearWeight(st, f->queue, s->q_normed, D4P_Q_LORA, &l->q_b,
		s->query, s->query_width, rows, D4P_Q_LORA, s->query_width));
	SPARK_TRY(status, D4pHeadNorm(s, f, s->query));
	SPARK_TRY(status, D4pTail(s, f, &s->query_rope, s->query, f->t.positions));
	SPARK_TRY(status, SparkDeviceLinearWeight(st, f->queue, s->normed, D4P_HIDDEN, &l->kv,
		s->kv, D4P_HEAD_DIM, rows, D4P_HIDDEN, D4P_HEAD_DIM));
	SPARK_TRY(status, D4pNorm(s, f, s->kv, l->kv_norm, s->kv, D4P_HEAD_DIM));
	SPARK_TRY(status, D4pTail(s, f, &s->key_rope, s->kv, f->t.positions));
	SPARK_TRY(status, D4pStoreKv(s, f, i, s->kv, f->t.positions, 0u));
	SPARK_TRY(status, D4pCompress(s, f, i));
	if ( status == SPARK_STATUS_OK && D4pEven(i) != 0u )
	{
		status = D4pIdxStore(s, f, i);
		SPARK_TRY(status, D4pIdxSelect(s, f, i));
	}
	SPARK_TRY(status, D4pAttend(s, f, i));
	SPARK_TRY(status, D4pAttnOut(s, f, i));
	return status;
}

static SparkStatus D4pRoute(D4pState *s, const SparkDeviceFrame *f, uint32_t i, SparkRouteParams *out)
{
	SparkDeviceStage *st = &s->base.stage;
	const D4pLayer *l = &s->layers[i];
	const uint32_t rows = f->t.rows;
	SparkRouteParams route = { .rows = rows, .experts = D4P_EXPERTS, .top_k = D4P_TOP_K, .width = D4P_HIDDEN,
		.logit_stride = D4P_EXPERTS, .scale = D4P_ROUTE_SCALE, .tree_sum = 1u,
		.score = SPARK_ROUTE_SCORE_SQRT_SOFTPLUS, .local_experts = s->local_experts,
		.first_expert = st->tp_rank * s->local_experts };
	SparkStatus status = SparkDeviceStageLinearF32(st, f->queue, s->normed, l->router,
		s->router_logits, rows, D4P_HIDDEN, D4P_EXPERTS);
	if ( i < D4P_HASH_LAYERS )
	{
		SPARK_TRY(status, SparkOpsGather(st->ops, f->queue, l->tid2eid, f->t.token_ids,
			s->pinned, rows, 2u * D4P_TOP_K, D4P_VOCAB));
		SPARK_TRY(status, SparkOpsRouteSigmoidPinned(st->ops, f->queue, s->router_logits,
			SparkDeviceStageUnitScale(st), s->pinned, s->experts.experts, s->experts.weights, &route));
	}
	else
		SPARK_TRY(status, SparkOpsRouteSigmoid(st->ops, f->queue, s->router_logits, l->router_bias,
			s->experts.experts, s->experts.weights, &route));
	if ( status == SPARK_STATUS_OK && s->local_experts != D4P_EXPERTS )
		status = SparkOpsRouteLocal(st->ops, f->queue, s->experts.experts, &route);
	*out = route;
	return status;
}

static SparkStatus D4pMoe(D4pState *s, const SparkDeviceFrame *f, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	const D4pLayer *l = &s->layers[i];
	const uint32_t rows = f->t.rows, sr = s->shared_rows;
	const SparkDeviceRoutedFfnShape ffn = { s->local_experts, D4P_TOP_K, D4P_MOE_INTER,
		SPARK_GATED_SILU_GATE_LIMIT, 1u, D4P_SWIGLU_LIMIT, 0.0f, 0u };
	const SparkSiluMulParams gated = { .rows = rows, .dimension = sr, .input_stride = 2u * sr,
		.output_stride = sr, .limit = D4P_SWIGLU_LIMIT };
	SparkRouteParams route;
	SparkStatus status = D4pRoute(s, f, i, &route);
	SPARK_TRY(status, SparkDeviceRoutedFfn(st, f->queue, &ffn, rows, &l->gate, &l->up, &l->down, &s->experts, s->normed));
	SPARK_TRY(status, SparkDeviceLinearWeight(st, f->queue, s->normed, D4P_HIDDEN, &l->shared_gate_up,
		s->ffn.gate_up, 2u * sr, rows, D4P_HIDDEN, 2u * sr));
	SPARK_TRY(status, SparkOpsGatedMul(st->ops, f->queue, s->ffn.gate_up, s->ffn.act,
		&gated, SPARK_GATED_SILU_GATE_LIMIT));
	SPARK_TRY(status, SparkDeviceLinearWeight(st, f->queue, s->ffn.act, sr, &l->shared_down,
		s->shared_out, D4P_HIDDEN, rows, sr, D4P_HIDDEN));
	SPARK_TRY(status, SparkOpsRouteCombineShared(st->ops, f->queue, s->experts.out, s->shared_out, s->partial, &route));
	SPARK_TRY(status, SparkDeviceStageAllReduce(st, f->queue, s->partial, rows));
	return status;
}

static SparkStatus D4pLayerStep(D4pState *s, const SparkDeviceFrame *f, const SparkHcParams *hcp, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	const D4pLayer *l = &s->layers[i];
	SparkStatus status = SparkOpsHcSite(st->ops, f->queue, s->streams, l->hyper[0].fn, l->hyper[0].base,
		l->hyper[0].scale, s->post, s->comb, s->mixed, hcp);
	SPARK_TRY(status, D4pNorm(s, f, s->mixed, l->norm[0], s->normed, D4P_HIDDEN));
	SPARK_TRY(status, D4pAttn(s, f, i));
	SPARK_TRY(status, SparkOpsHcPostCombF32(st->ops, f->queue, s->streams, s->post, s->comb, s->partial, hcp));
	SPARK_TRY(status, SparkOpsHcSite(st->ops, f->queue, s->streams, l->hyper[1].fn, l->hyper[1].base,
		l->hyper[1].scale, s->post, s->comb, s->mixed, hcp));
	SPARK_TRY(status, D4pNorm(s, f, s->mixed, l->norm[1], s->normed, D4P_HIDDEN));
	SPARK_TRY(status, D4pMoe(s, f, i));
	SPARK_TRY(status, SparkOpsHcPostCombF32(st->ops, f->queue, s->streams, s->post, s->comb, s->partial, hcp));
	SparkDeviceStageLayerDone(st, i);
	SPARK_TRY(status, SparkDeviceStageDumpRows(st, f->queue, &f->t, s->streams, D4P_RESIDUAL, i));
	return status;
}

static SparkStatus D4pStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *queue)
{
	D4pState *s = (D4pState *)model;
	SparkDeviceStage *st = &s->base.stage;
	SparkDeviceFrame f;
	SparkStatus status = SparkDeviceStageBeginFrame(st, step, queue, &f);
	if ( status != SPARK_STATUS_OK )
		return status;
	uint32_t *hl = (uint32_t *)s->host_last.host;
	for ( uint32_t r = 0u; r < f.t.rows; r++ )
	{
		const uint32_t pos = f.t.host_positions[r];
		hl[r] = pos >= 127u ? (pos + 1u) / 128u - 1u : SPARK_KV_SKIP;
		hl[st->max_rows + r] = pos >= 3u ? (pos + 1u) / 4u - 1u : SPARK_KV_SKIP;
	}
	status = SparkDeviceStageHyperExpand(st, f.queue, f.t.hidden, s->streams, f.t.rows, D4P_STREAMS, D4P_HIDDEN);
	const SparkCompressParams p128 = { .rows = f.t.rows, .ratio = 128u };
	const SparkCompressParams p4 = { .rows = f.t.rows, .ratio = 4u };
	SPARK_TRY(status, SparkOpsCompressedPositions(st->ops, f.queue, f.t.positions, s->store[0], s->rope[0], s->last[0], &p128));
	SPARK_TRY(status, SparkOpsCompressedPositions(st->ops, f.queue, f.t.positions, s->store[1], s->rope[1], s->last[1], &p4));
	const SparkHcParams hcp = D4pHcParams(&f, SPARK_HC_COMB_MIXES);
	const SparkHcParams hch = D4pHcParams(&f, D4P_STREAMS);
	for ( uint32_t i = 0u; i < D4P_LAYERS && status == SPARK_STATUS_OK; i++ )
		status = D4pLayerStep(s, &f, &hcp, i);
	SPARK_TRY(status, SparkOpsHcMix(st->ops, f.queue, s->streams, s->hc_head.fn, s->hc_head.base,
		s->hc_head.scale, s->post, s->mixed, &hch));
	SPARK_TRY(status, D4pNorm(s, &f, s->mixed, s->final_norm, f.t.hidden, D4P_HIDDEN));
	return status;
}

static SparkStatus D4pKeepLayer(D4pState *s, SparkDeviceQueue *queue, const SparkDeviceStepTensors *frame,
	const SparkDeviceKeepTensors *keep, uint32_t i)
{
	SparkDeviceStage *st = &s->base.stage;
	const D4pLayer *l = &s->layers[i];
	const uint32_t r4 = D4pEven(i);
	const uint32_t pidx = D4pPoolIdx(i);
	const uint32_t coff = r4 != 0u ? 2u : 1u;
	const uint32_t stride = (r4 != 0u ? 9u : 3u) * D4P_HEAD_DIM;
	const uint64_t kb = (uint64_t)st->verify_rows * coff * D4P_HEAD_DIM * 4u;
	const SparkTensor kbase = r4 != 0u ? s->keep_kv4 : s->keep_kv128;
	const SparkTensor sbase = r4 != 0u ? s->keep_sc4 : s->keep_sc128;
	const SparkCompressParams cp = { .rows = keep->rows, .sequences = keep->sequences.sequences,
		.width = D4P_HEAD_DIM, .ratio = D4pRatio(i), .state_stride = stride, .commit = 1u, .overlap = r4 };
	SparkStatus status = SparkOpsKvCompressWindow(st->ops, queue, D4pKeepSlice(kbase, pidx, kb),
		D4pKeepSlice(sbase, pidx, kb), l->c_ape, SparkDeviceStageRecurrent(st, r4, pidx),
		&keep->sequences, frame->positions, &keep->kept_rows, s->pooled, &cp);
	if ( status != SPARK_STATUS_OK || r4 == 0u )
		return status;
	const uint64_t ikb = (uint64_t)st->verify_rows * 2u * D4P_IDX_DIM * 4u;
	const SparkCompressParams icp = { .rows = keep->rows, .sequences = keep->sequences.sequences,
		.width = D4P_IDX_DIM, .ratio = 4u, .state_stride = 9u * D4P_IDX_DIM, .commit = 1u, .overlap = 1u };
	return SparkOpsKvCompressWindow(st->ops, queue, D4pKeepSlice(s->keep_ikv4, pidx, ikb),
		D4pKeepSlice(s->keep_isc4, pidx, ikb), l->ic_ape, SparkDeviceStageRecurrent(st, 2u, pidx),
		&keep->sequences, frame->positions, &keep->kept_rows, s->idx_k, &icp);
}

static SparkStatus D4pKeep(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *queue)
{
	D4pState *s = (D4pState *)model;
	SparkDeviceStage *st = &s->base.stage;
	SparkDeviceStepTensors frame;
	SparkDeviceKeepTensors keep;
	SparkStatus status = SparkDeviceStageStepTables(st, step, &frame);
	SPARK_TRY(status, SparkDeviceStageKeepTables(st, step, kept, &keep));
	if ( status != SPARK_STATUS_OK || keep.rows == 0u )
		return status;
	for ( uint32_t i = 0u; i < D4P_LAYERS && status == SPARK_STATUS_OK; i++ )
		status = D4pKeepLayer(s, queue, &frame, &keep, i);
	return status;
}

static const SparkDeviceStageSpec d4p_spec = { sizeof(D4pState), 0u, D4pInit, D4pShapes, D4pConfig,
	D4pPools, D4pScratch, D4pReserve, D4pBind, 0, 0 };

static SparkStatus D4pBindDevice(void *m, const SparkStageRunnerDeviceWeights *w, SparkStageRunnerModelGeometry *g)
{
	return SparkDeviceStageModelBindDevice(&d4p_spec, m, w, g);
}

static const uint32_t d4p_tp_degrees[4] = { 1u, 2u, 4u, 8u };
SPARK_DEVICE_STAGE_DEFINE_TP4(SparkDeepSeekV4ProDeviceStageModelAt, D4p, dsv4_pro, "sparkpipe_dsv4_pro_device",
	"deepseek-v4-pro", &d4p_spec, d4p_tp_degrees, D4pClose, D4pStep, D4pKeep, D4pBindDevice)

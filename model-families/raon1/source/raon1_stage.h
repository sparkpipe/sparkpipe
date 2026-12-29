#pragma once

#include <math.h>
#include <stdio.h>

#include "sparkpipe/spark_stage_family_dry.h"
#include "sparkpipe/spark_weight_codec.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_raon1_stage_model.h"
#include "skl2_raon1_embedded.h"

#define R1_TP SPARK_RAON1_STAGE_TP_DEGREE
#define R1_MAX_LAYERS 32u
#define R1_MAX_MLA_LAYERS 16u
#define R1_PAGE_SLOTS SPARK_RAON1_STAGE_PAGE_SLOTS
#define R1_KV_SLOT SPARK_RAON1_STAGE_KV_SLOT
#define R1_KV_SLOT_BYTES SPARK_RAON1_STAGE_KV_SLOT_BYTES
#define R1_KV_PAGE_BYTES SPARK_RAON1_STAGE_KV_PAGE_BYTES
#define R1_VERIFY_ROWS 256u
#define R1_SNAP_COUNT 8u
#define R1_MLA_MAX_SPLITS 16u
#define R1_MLA_SPLIT_ROWS 32u
#define R1_MLA_PART_STRIDE 514u
#define R1_SITU_BETA 4.0f
#define R1_SITU_LIN_BETA 25.0f
#define R1_TAG "sparkpipe_raon1"
#define R1_NAME "raon1"
#define R1_REPORT_TAG "RAON1-STATE"

typedef struct Raon1Config {
	uint32_t hidden, layers, vocab, local_vocab;
	uint32_t rda_layers, mla_layers, rda_heads, local_rda_heads, mla_heads, local_mla_heads;
	uint32_t q_lora, kv_lora, dense_inter, local_dense_inter;
	uint32_t moe_inter, shared_inter, local_shared_inter, experts, local_experts, top_k;
	uint32_t ple_dim, first_moe_layer, is_tied, use_situ, tap_streams;
	uint32_t rda_mask, steer_mask;
	float rms_eps, mla_eps, mhc_eps, route_scale, effort_alpha, qk_scale;
} Raon1Config;

typedef struct Raon1Layer {
	uint32_t is_rda, rec_index, kv_index, is_moe, has_steer;
	const uint16_t *in_norm, *post_norm, *attn_mhc_phi, *mlp_mhc_phi;
	const float *attn_mhc_param, *mlp_mhc_param;
	const uint16_t *rda_qkv, *rda_conv, *rda_fa, *rda_fb, *rda_bw, *rda_g, *rda_onorm, *rda_o;
	const float *rda_alog, *rda_dt;
	const uint16_t *mla_qa, *mla_qn, *mla_qb, *mla_kva, *mla_kvn, *mla_kvb_kt, *mla_kvb_v, *mla_g, *mla_o;
	const uint16_t *mlp_gate, *mlp_up, *mlp_down, *sh_gate, *sh_up, *sh_down;
	const float *router, *router_bias, *steer;
	const uint8_t *moe_w1, *moe_s1, *moe_w3, *moe_s3, *moe_w2, *moe_s2;
	const uint16_t *ple_gate, *ple_proj, *ple_norm;
} Raon1Layer;

typedef struct Raon1State {
	CudaStagePackState pack_state;
	Raon1Config cfg;
	uint32_t expert_first, tap_enabled;
	uint64_t tap_stride;
	uint16_t *tap_slab;
	int16_t tap_output[R1_MAX_LAYERS];
	const uint16_t *final_norm, *ple_table, *ple_emb_proj, *ple_proj_norm;
	Raon1Layer layers[R1_MAX_LAYERS];
	LmKvShardView kv_views[R1_MAX_MLA_LAYERS];
	uint16_t *streams, *mhc_z;
	float *mhc_post, *mhc_res;
	uint16_t *x_norm, *branch_out;
	uint16_t *conv_state;
	float *rda_state;
	uint16_t *conv_snaps;
	float *rda_snaps;
	uint16_t *replay_qkv, *replay_decay, *replay_bw;
	uint16_t *qkv_raw, *qkv_conv, *f_lat, *decay_raw, *bw_raw, *rda_g, *rda_out;
	uint16_t *q_lat, *q_raw, *kv_full, *q_abs;
	float *mla_partials;
	uint16_t *o_lat, *mla_g, *mla_ctx;
	uint16_t *mlp_gate, *mlp_up, *mlp_act, *shared_out;
	float *router_logits;
	uint32_t *route_idx;
	float *route_wt;
	uint32_t *group_row_offset, *route_packed_row, *route_source_token;
	uint32_t *tile_prefix_up, *tile_prefix_down;
	uint16_t *moe_inter, *moe_packed_out;
	uint16_t *ple_proj, *ple_tbl, *ple_all, *ple_h, *ple_g, *ple_gated, *ple_p;
} Raon1State;

typedef struct Raon1Frame {
	const SparkStageRunnerStep *step;
} Raon1Frame;


static inline const CudaStageState *Raon1BaseC(const Raon1State *s) { return &s->pack_state.base; }

static inline float R1BitsF32(uint32_t bits)
{
	float v = 0.0f;
	memcpy(&v, &bits, sizeof(v));
	return v;
}

static inline uint32_t Raon1CfgU32(const SparkNamedPack *p, const char *k, uint32_t d)
{
	uint32_t v = d;
	(void)SparkNamedPackConfigU32(p, k, &v);
	return v;
}

static inline float Raon1CfgF32(const SparkNamedPack *p, const char *k, float d)
{
	uint32_t bits = 0u;
	return SparkNamedPackConfigU32(p, k, &bits) == SPARK_STATUS_OK ? R1BitsF32(bits) : d;
}

static inline SparkStatus Raon1AllReduce(
	const CudaStageState *b, uint16_t *buf, uint32_t r, SparkGpuStream sm)
{
	return R1_TP > 1u ? CudaStageAllReduceSum(b, sm, buf, r) : SPARK_STATUS_OK;
}

static inline SparkStatus Raon1LinGo(
	const StageBf16LinReq *r, const SparkStageRunnerStep *st, SparkGpuStream sm)
{
	return LmLinearDispatchC(LM_FMT_BF16, r->w, LmScaleTensorNone(), r->src, r->dst, 0,
		r->rows, r->k, r->n, CudaStagePrefillWave(st), CudaStageExact(st),
		st->multiprocessors, sm) == LM_LAUNCH_OK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

#define Raon1Linear(w, sr, ds, rw, k, n, st, sm) \
	Raon1LinGo(&(const StageBf16LinReq){ (w), (sr), (ds), (rw), (k), (n) }, (st), (sm))

#include "raon1_fast_helpers.h"

typedef struct Raon1BindSpec {
	const char *suf, *kind;
	uint64_t bytes;
	void *dst;
} Raon1BindSpec;

#define R1_BF(s, e, d) \
	{ (s), "bf16", (uint64_t)(e) * 2u, &(d) }
#define R1_F4(s, e, d) \
	{ (s), "f32", (uint64_t)(e) * 4u, &(d) }
#define R1_F8(s, e, d) \
	{ (s), "fp8_e4m3", (uint64_t)(e), &(d) }
#define R1_U8(s, e, d) \
	{ (s), "u8", (uint64_t)(e), &(d) }
#define R1_SROW(st) \
	(st)->recurrent_index, (st)->sequence_of_row, (st)->sequence_row_begin, (st)->sequence_row_indices

static inline SparkStatus Raon1BindTop(
	const SparkNamedPack *p, SparkWeightdLazyPack *lp, const char *n, uint64_t b, void *dst)
{
	const void *ptr = 0;
	STG_REQ(SparkNamedPackBindSized(p, lp, R1_TAG, n, "bf16", b, &ptr) == SPARK_STATUS_OK,
		SPARK_STATUS_PARSE_ERROR);
	memcpy(dst, &ptr, sizeof(ptr));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1BindMany(
	const SparkNamedPack *p, SparkWeightdLazyPack *lp, uint32_t l, const Raon1BindSpec *sp, size_t n)
{
	for ( size_t i = 0u; i < n; ++i )
	{
		char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
		snprintf(key, sizeof(key), "layers.%u.%s", l, sp[i].suf);
		const void *ptr = 0;
		STG_REQ(SparkNamedPackBindSized(p, lp, R1_TAG, key, sp[i].kind, sp[i].bytes, &ptr) ==
			SPARK_STATUS_OK, SPARK_STATUS_PARSE_ERROR);
		memcpy(sp[i].dst, &ptr, sizeof(ptr));
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1RdaReplay(
	Raon1State *s, const Raon1Layer *L, uint32_t r, SparkGpuStream sm)
{
	STG_REQ(r <= R1_VERIFY_ROWS, SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t lh = s->cfg.local_rda_heads, pj = lh * 128u, w[3] = { 3u * pj, pj, 2u * lh };
	const uint64_t ri = (uint64_t)L->rec_index * R1_VERIFY_ROWS;
	uint16_t *dst[3] = { s->replay_qkv + ri * w[0], s->replay_decay + ri * pj, s->replay_bw + ri * w[2] };
	const uint16_t *src[3] = { s->qkv_raw, s->decay_raw, s->bw_raw };
	for ( uint32_t i = 0u; i < 3u; ++i )
		STG_GPU(SparkGpuMemcpyAsync(dst[i], src[i], (size_t)r * w[i] * sizeof(uint16_t),
			SPARK_GPU_COPY_DEVICE_TO_DEVICE, sm));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1RdaRecur(
	Raon1State *s, const Raon1Layer *L, const SparkStageRunnerStep *st, SparkGpuStream sm)
{
	const uint32_t lh = s->cfg.local_rda_heads;
	float *rst = s->rda_state + (uint64_t)L->rec_index * Raon1BaseC(s)->slots * lh * 16384u;
	if ( st->tree == 0u )
	{
		STG_GPU(Raon1RdaLaunch(&(Raon1RdaDesc){
			rst, s->qkv_conv, s->decay_raw, s->bw_raw, L->rda_alog, L->rda_dt, s->rda_out,
			R1_SROW(st), 0, st->sequences, lh, st->commit, 0u }, sm));
		return SPARK_STATUS_OK;
	}
	STG_GPU(Raon1Skl2_raon1_rda_recur_256(S2D(lh, st->sequences, sm), rst, s->qkv_conv,
		s->decay_raw, s->bw_raw, L->rda_alog, L->rda_dt, s->rda_out, R1_SROW(st), 0,
		st->state_loads, st->state_saves, s->rda_snaps, st->sequences, lh, st->commit));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1RunRda(
	Raon1State *s, const Raon1Layer *L, const SparkStageRunnerStep *st, SparkGpuStream sm)
{
	const Raon1Config *c = &s->cfg;
	const CudaStageState *b = Raon1BaseC(s);
	const uint32_t rows = st->rows, lh = c->local_rda_heads, proj = lh * 128u, ch = 3u * proj;
	STG_OK(Raon1RdaProj(s, L, st, sm));
	if ( st->commit == 0u )
		STG_OK(Raon1RdaReplay(s, L, rows, sm));
	const uint64_t c_str = (uint64_t)b->slots * ch * 4u;
	STG_GPU(Raon1Skl2_raon1_rda_conv1d_256(S2D((ch + 255u) / 256u, st->sequences, sm),
		s->qkv_raw, L->rda_conv, s->conv_state + (uint64_t)L->rec_index * c_str, s->qkv_conv,
		R1_SROW(st), 0, st->tree != 0u ? st->state_loads : 0,
		st->tree != 0u ? st->state_saves : 0, s->conv_snaps, st->sequences, ch, st->commit));
	STG_OK(Raon1RdaRecur(s, L, st, sm));
	STG_GPU(Raon1Skl2_raon1_rda_out_norm_gate_128(S2D(rows, lh, sm),
		s->rda_out, s->rda_g, L->rda_onorm, rows, lh, c->rms_eps));
	STG_OK(Raon1Linear(L->rda_o, s->rda_out, s->branch_out, rows, proj, c->hidden, st, sm));
	return Raon1AllReduce(b, s->branch_out, rows, sm);
}

static inline SparkStatus Raon1RunMla(
	Raon1State *s, const Raon1Layer *L, const SparkStageRunnerStep *st, SparkGpuStream sm)
{
	const Raon1Config *c = &s->cfg;
	const CudaStageState *b = Raon1BaseC(s);
	const uint32_t rows = st->rows, lh = c->local_mla_heads;
	const LmKvShardView *view = &s->kv_views[L->kv_index];
	STG_REQ(b->kv_attached != 0u, SPARK_STATUS_INVALID_ARGUMENT);
	STG_OK(Raon1MlaProj(s, L, st, sm));
	CudaStageRowState(b, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_READ);
	STG_GPU(Raon1Skl2_raon1_mla_lat_norm_kv_store_256(S2D(rows, 2u, sm),
		s->q_lat, L->mla_qn, s->kv_full, L->mla_kvn, st->sequence_of_row,
		st->tree != 0u ? st->slots : st->positions, view, rows, c->q_lora, c->mla_eps));
	CudaStageRowState(b, L->kv_index, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);
	STG_OK(Raon1Linear(L->mla_qb, s->q_lat, s->q_raw, rows, c->q_lora, lh * 192u, st, sm));
	STG_GPU(Raon1Skl2_raon1_mla_q_absorb_256(S2D(rows, lh, sm),
		s->q_raw, L->mla_kvb_kt, s->q_abs, rows, lh));
	STG_OK(Raon1MlaRun(s, view, st, sm));
	STG_GPU(Raon1Skl2_raon1_mla_v_proj_gate_256(S2D(rows, lh, sm),
		s->o_lat, L->mla_kvb_v, s->mla_g, s->mla_ctx, rows, lh));
	STG_OK(Raon1Linear(L->mla_o, s->mla_ctx, s->branch_out, rows, lh * 128u, c->hidden, st, sm));
	return Raon1AllReduce(b, s->branch_out, rows, sm);
}

typedef struct Raon1DenseSpec {
	Raon1GluArgs gu;
	const uint16_t *wd;
	uint16_t *dst;
} Raon1DenseSpec;

static inline SparkStatus Raon1RunDenseMlp(
	Raon1State *s, const Raon1DenseSpec *d, const SparkStageRunnerStep *st, SparkGpuStream sm)
{
	const Raon1Config *c = &s->cfg;
	const uint32_t rows = st->rows, inter = d->gu.inter;
	const uint32_t elems = rows * inter, gx = ((elems >> 2u) + 255u) / 256u;
	const int32_t fu = Raon1DenseUp(s, &d->gu, st, sm);
	STG_REQ(fu != 0, SPARK_STATUS_INTERNAL_ERROR);
	if ( fu > 0 )
		return Raon1Linear(d->wd, s->mlp_act, d->dst, rows, inter, c->hidden, st, sm);
	STG_OK(Raon1Linear(d->gu.wg, s->x_norm, s->mlp_gate, rows, c->hidden, inter, st, sm));
	STG_OK(Raon1Linear(d->gu.wu, s->x_norm, s->mlp_up, rows, c->hidden, inter, st, sm));
	STG_GPU(c->use_situ != 0u
		? Raon1Skl2_raon1_situ_glu_bf16_256(S1D(gx, sm),
			s->mlp_gate, s->mlp_up, s->mlp_act, elems, R1_SITU_BETA, R1_SITU_LIN_BETA)
		: Raon1Skl2_raon1_silu_glu_bf16_256(S1D(gx, sm),
			s->mlp_gate, s->mlp_up, s->mlp_act, elems, 0.0f, 0.0f));
	return Raon1Linear(d->wd, s->mlp_act, d->dst, rows, inter, c->hidden, st, sm);
}

typedef SparkGpuError (*Raon1MoeMmaFn)(
	uint32_t, uint32_t, uint32_t, size_t, uint32_t, SparkGpuStream,
	const void *, const void *, const void *, const void *, const void *, const void *,
	const void *, const void *, uint32_t, uint32_t, uint32_t, float, float);

static inline SparkStatus Raon1RunMoeLarge(
	Raon1State *s, const Raon1Layer *L, uint32_t rows, uint32_t layer, SparkGpuStream sm)
{
	static const Raon1MoeMmaFn kUp[3] = {
		Raon1Skl2_raon1_moe_mxfp8_mma_w1w3_m16,
		Raon1Skl2_raon1_moe_mxfp8_mma_w1w3_m32,
		Raon1Skl2_raon1_moe_mxfp8_mma_w1w3_m64
	};
	static const Raon1MoeMmaFn kDn[3] = {
		Raon1Skl2_raon1_moe_mxfp8_mma_w2_m16,
		Raon1Skl2_raon1_moe_mxfp8_mma_w2_m32,
		Raon1Skl2_raon1_moe_mxfp8_mma_w2_m64
	};
	const Raon1Config *c = &s->cfg;
	const uint32_t le = c->local_experts;
	const int32_t rst = LmRouteBuildC(le, s->route_idx, rows, rows * c->top_k, c->top_k,
		s->group_row_offset, s->route_packed_row, s->route_source_token,
		c->moe_inter, c->hidden, 64u, 128u, s->tile_prefix_up, s->tile_prefix_down, sm);
	STG_OK(CudaStageCheckLaunch(R1_TAG, rst, "route_build", layer, false));
	const uint32_t tm = LmLaunchGroupedTileM(rows, c->top_k, le);
	uint32_t ti = tm <= 16u ? 0u : 1u;
	if ( tm > 32u ) ti = 2u;
	STG_GPU(kUp[ti](S1D(le * ((c->moe_inter + 63u) / 64u), sm),
		L->moe_w1, L->moe_s1, L->moe_w3, L->moe_s3, s->x_norm, s->moe_inter,
		s->group_row_offset, s->route_source_token, le, c->hidden, c->moe_inter,
		R1_SITU_BETA, R1_SITU_LIN_BETA));
	STG_GPU(kDn[ti](S1D(le * ((c->hidden + 127u) / 128u), sm),
		L->moe_w2, L->moe_s2, L->moe_w2, L->moe_s2, s->moe_inter, s->moe_packed_out,
		s->group_row_offset, s->route_source_token, le, c->moe_inter, c->hidden,
		R1_SITU_BETA, R1_SITU_LIN_BETA));
	STG_GPU(LmMoeLocalWeightedFinalizeLaunch(s->moe_packed_out, s->route_packed_row,
		s->route_idx, s->route_wt, s->shared_out, s->branch_out, rows, c->top_k,
		le, c->hidden, sm));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1RunMoe(
	Raon1State *s, const Raon1Layer *L, uint32_t layer,
	const SparkStageRunnerStep *st, SparkGpuStream sm)
{
	const Raon1Config *c = &s->cfg;
	const uint32_t rows = st->rows;
	STG_GPU(Raon1Skl2_raon1_router_f32_256(S2D((c->experts + 7u) / 8u, rows, sm),
		L->router, s->x_norm, s->router_logits, rows, c->hidden, c->experts));
	STG_GPU(Raon1Skl2_raon1_moe_route_e128_32(S1D(rows, sm), s->router_logits,
		L->router_bias, s->route_idx, s->route_wt, rows, c->experts, s->expert_first,
		c->local_experts, c->top_k, c->route_scale));
	const Raon1DenseSpec sh = { { L->sh_gate, L->sh_up, c->local_shared_inter }, L->sh_down, s->shared_out };
	STG_OK(Raon1RunDenseMlp(s, &sh, st, sm));
	if ( rows == 1u && (c->hidden & 31u) == 0u && (c->moe_inter & 31u) == 0u )
		return Raon1MoeSingle(s, L, sm);
	if ( rows <= 8u )
	{
		STG_GPU(Raon1Skl2_raon1_moe_mxfp8_w1w3_256(
			S2D(rows * c->top_k, (c->moe_inter + 31u) / 32u, sm),
			L->moe_w1, L->moe_s1, L->moe_w3, L->moe_s3, s->x_norm, s->route_idx,
			s->moe_inter, rows, c->local_experts, c->top_k, c->hidden, c->moe_inter,
			R1_SITU_BETA, R1_SITU_LIN_BETA));
		STG_GPU(Raon1Skl2_raon1_moe_mxfp8_w2_acc_256(S2D(rows, (c->hidden + 15u) / 16u, sm),
			L->moe_w2, L->moe_s2, s->moe_inter, s->route_idx, s->route_wt, s->shared_out,
			s->branch_out, rows, c->local_experts, c->top_k, c->hidden, c->moe_inter));
		return SPARK_STATUS_OK;
	}
	return Raon1RunMoeLarge(s, L, rows, layer, sm);
}

static inline SparkStatus Raon1BeginPle(
	Raon1State *s, const SparkStageRunnerStep *st, SparkGpuStream sm)
{
	const Raon1Config *c = &s->cfg;
	const CudaStageState *b = Raon1BaseC(s);
	const uint32_t rows = st->rows, pw = c->layers * c->ple_dim;
	STG_REQ(st->token_ids != 0, SPARK_STATUS_INVALID_ARGUMENT);
	STG_GPU(Raon1Skl2_raon1_ple_gather_256(S2D(((pw >> 3u) + 255u) / 256u, rows, sm),
		s->ple_table, st->token_ids, s->ple_tbl, rows, pw,
		b->tp_rank * c->local_vocab, c->local_vocab));
	STG_OK(Raon1AllReduce(b, s->ple_tbl, rows * (pw / c->hidden), sm));
	STG_OK(Raon1Linear(s->ple_emb_proj, st->hidden_bf16, s->ple_proj,
		rows, c->hidden, pw, st, sm));
	STG_GPU(Raon1Skl2_raon1_ple_combine_256(S2D(rows, c->layers, sm),
		s->ple_proj, s->ple_tbl, s->ple_proj_norm, s->ple_all, rows,
		c->layers, c->ple_dim, c->rms_eps, sqrtf((float)c->ple_dim)));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1StepBegin(
	void *model, const SparkStageRunnerStep *st, void *frame_ptr, void *stream_ptr)
{
	Raon1State *s = (Raon1State *)model;
	Raon1Frame *f = (Raon1Frame *)frame_ptr;
	const Raon1Config *c = &s->cfg;
	const CudaStageState *b = Raon1BaseC(s);
	SparkGpuStream sm = (SparkGpuStream)stream_ptr;
	STG_REQ(s && st && st->hidden_bf16 && st->positions, SPARK_STATUS_INVALID_ARGUMENT);
	STG_REQ(st->context_length && st->sequence_of_row, SPARK_STATUS_INVALID_ARGUMENT);
	STG_REQ(st->rows > 0u && st->rows <= b->max_rows &&
		st->sequences > 0u && st->sequences <= b->slots, SPARK_STATUS_INVALID_ARGUMENT);
	STG_REQ((c->rda_layers == 0u || st->sequence_row_begin != 0) &&
		(c->mla_layers == 0u || b->kv_attached != 0u), SPARK_STATUS_INVALID_ARGUMENT);
	STG_REQ(CudaStageCheckTreeBeginC(st, c->rda_layers > 0u, s->rda_snaps) == SPARK_STATUS_OK,
		SPARK_STATUS_UNSUPPORTED);
	f->step = st;
	STG_GPU(Raon1Skl2_raon1_stream_expand_256(
		S2D(((c->hidden >> 3u) + 255u) / 256u, st->rows, sm),
		st->hidden_bf16, s->streams, st->rows, c->hidden));
	return c->ple_dim > 0u ? Raon1BeginPle(s, st, sm) : SPARK_STATUS_OK;
}

static inline SparkStatus Raon1StepPle(
	Raon1State *s, const Raon1Layer *L, uint32_t layer,
	const SparkStageRunnerStep *st, SparkGpuStream sm)
{
	const Raon1Config *c = &s->cfg;
	const uint32_t rows = st->rows;
	STG_GPU(Raon1Skl2_raon1_stream_mean_norm_256(S1D(rows, sm),
		s->streams, 0, s->ple_h, rows, c->hidden, c->rms_eps));
	STG_OK(Raon1Linear(L->ple_gate, s->ple_h, s->ple_g, rows, c->hidden, c->ple_dim, st, sm));
	STG_GPU(Raon1Skl2_raon1_ple_gelu_mul_256(S1D(rows, sm),
		s->ple_g, s->ple_all, s->ple_gated, rows, c->layers, layer, c->ple_dim));
	STG_OK(Raon1Linear(L->ple_proj, s->ple_gated, s->ple_p, rows, c->ple_dim, c->hidden, st, sm));
	STG_GPU(Raon1Skl2_raon1_ple_norm_add_stream_256(S1D(rows, sm),
		s->ple_p, L->ple_norm, s->streams, rows, c->hidden, c->rms_eps));
	return SPARK_STATUS_OK;
}

typedef struct Raon1MhcSpec {
	const uint16_t *phi;
	const float *param;
	const uint16_t *norm;
} Raon1MhcSpec;

static inline SparkStatus Raon1MhcPrep(
	Raon1State *s, const Raon1MhcSpec *m, const SparkStageRunnerStep *st, SparkGpuStream sm)
{
	const Raon1Config *c = &s->cfg;
	const uint32_t rows = st->rows;
	STG_OK(Raon1Linear(m->phi, s->streams, s->mhc_z, rows, 4u * c->hidden, 18u, st, sm));
	STG_GPU(Raon1Skl2_raon1_mhc_route_agg_norm_256(S1D(rows, sm), s->streams, s->mhc_z,
		m->param, m->norm, s->mhc_post, s->mhc_res, s->x_norm,
		rows, c->hidden, c->mhc_eps, c->rms_eps));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1MhcMix(
	Raon1State *s, const float *steer, float alpha, uint32_t rows, SparkGpuStream sm)
{
	STG_GPU(Raon1Skl2_raon1_mhc_mix_256(S1D(rows, sm), s->streams, s->branch_out,
		s->mhc_post, s->mhc_res, steer, rows, s->cfg.hidden, alpha));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1StepLayer(
	void *model, void *frame_ptr, uint32_t l, void *stream_ptr)
{
	Raon1State *s = (Raon1State *)model;
	const SparkStageRunnerStep *st = ((const Raon1Frame *)frame_ptr)->step;
	const Raon1Config *c = &s->cfg;
	const CudaStageState *b = Raon1BaseC(s);
	const Raon1Layer *L = &s->layers[l];
	SparkGpuStream sm = (SparkGpuStream)stream_ptr;
	const uint32_t r = st->rows;
	STG_OK(Raon1MhcPrep(s, &(const Raon1MhcSpec){ L->attn_mhc_phi, L->attn_mhc_param, L->in_norm }, st, sm));
	STG_OK(L->is_rda ? Raon1RunRda(s, L, st, sm) : Raon1RunMla(s, L, st, sm));
	STG_OK(Raon1MhcMix(s, 0, 0.0f, r, sm));
	STG_OK(Raon1MhcPrep(s, &(const Raon1MhcSpec){ L->mlp_mhc_phi, L->mlp_mhc_param, L->post_norm }, st, sm));
	const Raon1DenseSpec dm = { { L->mlp_gate, L->mlp_up, c->local_dense_inter }, L->mlp_down, s->branch_out };
	STG_OK(L->is_moe ? Raon1RunMoe(s, L, l, st, sm) : Raon1RunDenseMlp(s, &dm, st, sm));
	STG_OK(Raon1AllReduce(b, s->branch_out, r, sm));
	STG_OK(Raon1MhcMix(s, L->steer, L->has_steer ? c->effort_alpha : 0.0f, r, sm));
	if ( c->ple_dim > 0u )
		STG_OK(Raon1StepPle(s, L, l, st, sm));
	if ( s->tap_enabled && s->tap_slab && s->tap_output[l] >= 0 )
	{
		const uint32_t tw = c->tap_streams * c->hidden;
		uint16_t *dst = s->tap_slab + (uint64_t)st->dispatch_row_offset * s->tap_stride +
			(uint64_t)s->tap_output[l] * tw;
		STG_REQ(Raon1Skl2_raon1_tap_copy_256(S2D(((tw >> 3u) + 255u) / 256u, r, sm),
			s->streams, dst, r, tw, s->tap_stride) == SPARK_GPU_SUCCESS, SPARK_STATUS_IO_ERROR);
	}
	CudaStageLayerDone(b, l);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1StepEnd(
	void *model, void *frame_ptr, SparkStatus status, void *stream_ptr)
{
	Raon1State *s = (Raon1State *)model;
	const Raon1Frame *f = (const Raon1Frame *)frame_ptr;
	if ( status != SPARK_STATUS_OK ) return status;
	STG_GPU(Raon1Skl2_raon1_stream_mean_norm_256(S1D(f->step->rows, (SparkGpuStream)stream_ptr),
		s->streams, s->final_norm, f->step->hidden_bf16, f->step->rows, s->cfg.hidden, s->cfg.rms_eps));
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(Raon1Step, Raon1StepBegin, Raon1StepLayer, Raon1StepEnd,
	Raon1Frame, ((const Raon1State *)model)->cfg.layers)

static inline SparkStatus Raon1KeepRows(
	void *model, const SparkStageRunnerStep *st, const uint32_t *kept, SparkDeviceQueue *stream_ptr)
{
	Raon1State *s = (Raon1State *)model;
	const Raon1Config *c = &s->cfg;
	const CudaStageState *b = Raon1BaseC(s);
	SparkGpuStream sm = (SparkGpuStream)stream_ptr;
	STG_OK(CudaStageKeepRowsCheck(b, st, kept));
	STG_REQ(st->rows <= R1_VERIFY_ROWS, SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t lh = c->local_rda_heads, proj = lh * 128u, ch = 3u * proj;
	const uint64_t c_str = (uint64_t)b->slots * ch * 4u;
	const uint64_t s_str = (uint64_t)b->slots * lh * 128u * 128u;
	for ( uint32_t l = 0u; l < c->layers; ++l )
	{
		const Raon1Layer *L = &s->layers[l];
		if ( L->is_rda == 0u ) continue;
		const uint64_t ri = L->rec_index;
		STG_GPU(Raon1Skl2_raon1_rda_conv1d_256(S2D((ch + 255u) / 256u, st->sequences, sm),
			s->replay_qkv + ri * R1_VERIFY_ROWS * ch, L->rda_conv, s->conv_state + ri * c_str,
			s->qkv_conv, R1_SROW(st), kept, 0, 0, 0, st->sequences, ch, 1u));
		STG_GPU(Raon1RdaLaunch(&(Raon1RdaDesc){
			s->rda_state + ri * s_str, s->qkv_conv, s->replay_decay + ri * R1_VERIFY_ROWS * proj,
			s->replay_bw + ri * R1_VERIFY_ROWS * (2u * lh), L->rda_alog, L->rda_dt, 0,
			R1_SROW(st), kept, st->sequences, lh, 1u, 0u }, sm));
	}
	if ( st->tree != 0u && c->mla_layers > 0u )
		return CudaStageKeepMoveViewsC(R1_PAGE_SLOTS, R1_KV_PAGE_BYTES, R1_KV_SLOT_BYTES, b,
			s->kv_views, c->mla_layers, R1_KV_SLOT, R1_VERIFY_ROWS, st, kept, sm, false);
	return CudaStageLaunched();
}

static inline SparkStatus Raon1TapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	Raon1State *s = (Raon1State *)model;
	return CudaStageTapPlanApplyC(R1_TAG, "raon1_tap_plan", plan, s->tap_output,
		s->cfg.layers, &s->tap_slab, &s->tap_stride, &s->tap_enabled);
}

static inline uint32_t Raon1Accepts(const SparkStageRunnerConfiguration *cfg)
{
	return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u;
}

static inline SparkStatus Raon1ValidateCfg(const Raon1Config *c)
{
	STG_REQ(c->hidden != 0u && (c->hidden % 32u) == 0u && c->vocab != 0u, SPARK_STATUS_SCHEMA_ERROR);
	STG_REQ(c->layers != 0u && c->layers <= R1_MAX_LAYERS && (c->vocab % R1_TP) == 0u,
		SPARK_STATUS_SCHEMA_ERROR);
	STG_REQ(c->tap_streams <= UINT32_MAX / c->hidden, SPARK_STATUS_SCHEMA_ERROR);
	if ( c->ple_dim > 0u )
		STG_REQ(c->ple_dim <= UINT32_MAX / c->layers &&
			((c->layers * c->ple_dim) % c->hidden) == 0u, SPARK_STATUS_SCHEMA_ERROR);
	if ( c->experts > 0u )
		STG_REQ((c->experts % R1_TP) == 0u && (c->moe_inter % 32u) == 0u, SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1FinishCfg(Raon1State *s, const SparkNamedPack *p, uint32_t tp_rank)
{
	Raon1Config *c = &s->cfg;
	c->local_vocab = c->vocab / R1_TP;
	c->local_rda_heads = Raon1CfgU32(p, "local_rda_heads", (c->rda_heads + R1_TP - 1u) / R1_TP);
	c->local_mla_heads = Raon1CfgU32(p, "local_mla_heads", (c->mla_heads + R1_TP - 1u) / R1_TP);
	c->local_dense_inter = c->dense_inter / R1_TP;
	c->local_shared_inter = c->shared_inter / R1_TP;
	c->local_experts = c->experts / R1_TP;
#define R1_CF(f, d) \
	c->f = Raon1CfgF32(p, #f "_bits", (d))
	R1_CF(rms_eps, 1.0e-5f);
	R1_CF(mla_eps, 1.0e-6f);
	R1_CF(mhc_eps, 1.0e-5f);
	R1_CF(route_scale, 1.0f);
	R1_CF(effort_alpha, 0.05f);
#undef R1_CF
	c->qk_scale = 1.0f / sqrtf(192.0f);
	c->rda_layers = 0u;
	c->mla_layers = 0u;
	for ( uint32_t l = 0u; l < c->layers; ++l )
	{
		if ( ((c->rda_mask >> l) & 1u) != 0u ) c->rda_layers += 1u;
		else c->mla_layers += 1u;
		s->tap_output[l] = -1;
	}
	STG_REQ(c->mla_layers <= R1_MAX_MLA_LAYERS, SPARK_STATUS_CAPACITY_EXCEEDED);
	s->expert_first = tp_rank * c->local_experts;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1ConfigFn(void *model, const SparkStageRunnerConfiguration *cfg)
{
	Raon1State *s = (Raon1State *)model;
	Raon1Config *c = &s->cfg;
	const SparkNamedPack *p = &s->pack_state.pack;
	const CudaStagePackCheck checks[] = { { "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank } };
	if ( CUDA_STAGE_PACK_EXPECT(R1_TAG, p, checks) != SPARK_STATUS_OK )
		return SPARK_STATUS_TARGET_MISMATCH;
#define R1_CU(f, d) \
	c->f = Raon1CfgU32(p, #f, (d))
	R1_CU(hidden, SPARK_RAON1_STAGE_DEFAULT_HIDDEN);
	R1_CU(layers, SPARK_RAON1_STAGE_DEFAULT_LAYERS);
	R1_CU(vocab, SPARK_RAON1_STAGE_DEFAULT_VOCAB);
	R1_CU(rda_heads, 40u);
	R1_CU(mla_heads, 40u);
	R1_CU(q_lora, 576u);
	R1_CU(kv_lora, 512u);
	R1_CU(dense_inter, 12032u);
	R1_CU(moe_inter, 0u);
	R1_CU(shared_inter, 0u);
	R1_CU(experts, 0u);
	R1_CU(top_k, 0u);
	R1_CU(ple_dim, 0u);
	R1_CU(is_tied, 0u);
	R1_CU(use_situ, 0u);
	R1_CU(tap_streams, 4u);
	R1_CU(rda_mask, 0u);
	R1_CU(steer_mask, 0u);
#undef R1_CU
	c->first_moe_layer = Raon1CfgU32(p, "first_moe_layer", c->layers);
	STG_OK(Raon1ValidateCfg(c));
	return Raon1FinishCfg(s, p, cfg->tp_rank);
}

static inline SparkStatus Raon1HeadFn(void *model, SparkStageRunnerModelGeometry *g)
{
	Raon1State *s = (Raon1State *)model;
	const Raon1Config *c = &s->cfg;
	const SparkNamedPack *p = &s->pack_state.pack;
	g->hidden = c->hidden;
	g->vocab = c->vocab;
	g->total_layers = c->layers;
	g->layer_count = c->layers;
	g->rms_epsilon = c->rms_eps;
	g->kv_layer_count = c->mla_layers;
	g->kv_layer_page_bytes = c->mla_layers > 0u ? R1_KV_PAGE_BYTES : 0u;
	g->kv_shard = (SparkKvShard){ 1u, 0u, 1u };
	g->tree_verify = 1u;
	g->tree_slot_grain = 1u;
	g->head_prenormed = 1u;
	g->logit_softcap = 0.0f;
	g->logit_scale = 1.0f;
	g->tap_width = c->tap_streams * c->hidden;
	const char *hk = c->is_tied != 0u ? "embed" : "head";
	STG_REQ(SparkNamedPackTensorRange(p, R1_TAG, "embed", "bf16",
			&g->embed_offset, &g->embed_bytes, &g->embed_rows) == SPARK_STATUS_OK &&
		SparkNamedPackTensorRange(p, R1_TAG, hk, "bf16",
			&g->head_offset, &g->head_bytes, &g->head_rows) == SPARK_STATUS_OK,
		SPARK_STATUS_PARSE_ERROR);
	STG_REQ(g->embed_rows == c->local_vocab && g->head_rows == c->local_vocab,
		SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

static inline uint32_t Raon1RecurParts(const void *model, CudaStageRecurrent *parts)
{
	const Raon1State *s = (const Raon1State *)model;
	const Raon1Config *c = &s->cfg;
	if ( c->rda_layers == 0u ) return 0u;
	parts[0] = (CudaStageRecurrent){ (uint8_t *)s->conv_state,
		(uint64_t)c->local_rda_heads * 384u * 4u * sizeof(uint16_t), c->rda_layers };
	parts[1] = (CudaStageRecurrent){ (uint8_t *)s->rda_state,
		(uint64_t)c->local_rda_heads * 128u * 128u * sizeof(float), c->rda_layers };
	return 2u;
}

static inline uint64_t Raon1PlanTail(Raon1State *s, uint8_t *base, uint64_t cur)
{
	const Raon1Config *c = &s->cfg;
	const uint64_t r = Raon1BaseC(s)->max_rows, h = c->hidden;
	const uint64_t he = c->experts ? 1u : 0u, hp = c->ple_dim ? 1u : 0u;
	const uint64_t rt = he * r * c->top_k, e1 = he * (c->local_experts + 1u) * 4u;
	const uint64_t mi = c->local_dense_inter > c->local_shared_inter ? c->local_dense_inter : c->local_shared_inter;
	const uint64_t pt = hp * r * c->layers * c->ple_dim * 2u, pd = hp * r * c->ple_dim * 2u;
	const uint64_t sz[] = {
		r * mi * 2u, r * mi * 2u, r * mi * 2u, he * r * h * 2u, he * r * c->experts * 4u,
		rt * 4u, rt * 4u, e1, rt * 4u, rt * 4u, e1, e1, rt * c->moe_inter * 2u, rt * h * 2u,
		pt, pt, pt, hp * r * h * 2u, pd, pd, hp * r * h * 2u
	};
	cur = StageAlignCursor(cur);
	return cur + StagePlaceSpan(s, offsetof(Raon1State, mlp_gate),
		sz, CUDA_STAGE_ARRAY_LEN(sz), base ? base + cur : 0);
}

static inline uint64_t Raon1PlanFn(void *model, uint8_t *base, uint32_t lane)
{
	Raon1State *s = (Raon1State *)model;
	const Raon1Config *c = &s->cfg;
	const uint64_t r = Raon1BaseC(s)->max_rows, sl = lane ? 0u : Raon1BaseC(s)->slots;
	const uint64_t h = c->hidden, lh = c->local_rda_heads, pj = lh * 128u, ch = 3u * pj;
	const uint64_t mh = c->local_mla_heads, hr = c->rda_layers ? 1u : 0u, hm = c->mla_layers ? 1u : 0u;
	const uint64_t lr = (lane ? 0u : hr) * c->rda_layers * R1_VERIFY_ROWS;
	const uint64_t ms = r < R1_MLA_SPLIT_ROWS ? r : R1_MLA_SPLIT_ROWS;
	const uint64_t sz[] = {
		r * 8u * h, r * 36u, r * 16u, r * 64u, r * h * 2u, r * h * 2u,
		hr * c->rda_layers * sl * ch * 8u, hr * c->rda_layers * sl * lh * 65536u,
		hr * R1_SNAP_COUNT * ch * 8u, hr * R1_SNAP_COUNT * lh * 65536u,
		lr * ch * 2u, lr * pj * 2u, lr * 4u * lh, hr * r * ch * 2u, hr * r * ch * 2u,
		hr * r * 256u, hr * r * pj * 2u, hr * r * 4u * lh, hr * r * pj * 2u, hr * r * pj * 2u,
		hm * r * c->q_lora * 2u, hm * r * mh * 384u, hm * r * R1_KV_SLOT * 2u,
		hm * r * mh * R1_KV_SLOT * 2u, hm * ms * mh * R1_MLA_MAX_SPLITS * R1_MLA_PART_STRIDE * 4u,
		hm * r * mh * 1024u, hm * r * mh * 256u, hm * r * mh * 256u
	};
	static_assert(offsetof(Raon1State, ple_p) - offsetof(Raon1State, streams) == 48u * sizeof(void *), "r1");
	return Raon1PlanTail(s, base, StagePlaceSpan(s, offsetof(Raon1State, streams),
		sz, CUDA_STAGE_ARRAY_LEN(sz), base));
}

static inline SparkStatus Raon1BindLayerAttn(
	const SparkNamedPack *p, SparkWeightdLazyPack *lp, const Raon1Config *c, uint32_t l, Raon1Layer *L)
{
	const uint64_t H = c->hidden;
	if ( L->is_rda != 0u )
	{
		const uint64_t lh = c->local_rda_heads, proj = lh * 128u, ch = 3u * proj;
		const Raon1BindSpec sp[] = {
			R1_BF("rda.qkv", ch * H, L->rda_qkv), R1_BF("rda.conv", ch * 4u, L->rda_conv),
			R1_BF("rda.fa", 128u * H, L->rda_fa), R1_BF("rda.fb", proj * 128u, L->rda_fb),
			R1_BF("rda.bw", 2u * lh * H, L->rda_bw), R1_BF("rda.g", proj * H, L->rda_g),
			R1_F4("rda.alog", lh, L->rda_alog), R1_F4("rda.dt", proj, L->rda_dt),
			R1_BF("rda.onorm", 128u, L->rda_onorm), R1_BF("rda.o", H * proj, L->rda_o)
		};
		return Raon1BindMany(p, lp, l, sp, CUDA_STAGE_ARRAY_LEN(sp));
	}
	const uint64_t lh = c->local_mla_heads;
	const Raon1BindSpec sp[] = {
		R1_BF("mla.qa", (uint64_t)c->q_lora * H, L->mla_qa), R1_BF("mla.qn", c->q_lora, L->mla_qn),
		R1_BF("mla.qb", lh * 192u * c->q_lora, L->mla_qb), R1_BF("mla.kva", R1_KV_SLOT * H, L->mla_kva),
		R1_BF("mla.kvn", 512u, L->mla_kvn), R1_BF("mla.kvb_kt", lh * 512u * 128u, L->mla_kvb_kt),
		R1_BF("mla.kvb_v", lh * 128u * 512u, L->mla_kvb_v), R1_BF("mla.g", lh * 128u * H, L->mla_g),
		R1_BF("mla.o", H * lh * 128u, L->mla_o)
	};
	return Raon1BindMany(p, lp, l, sp, CUDA_STAGE_ARRAY_LEN(sp));
}

static inline SparkStatus Raon1BindLayerMlp(
	const SparkNamedPack *p, SparkWeightdLazyPack *lp, const Raon1Config *c, uint32_t l, Raon1Layer *L)
{
	const uint64_t H = c->hidden;
	if ( L->is_moe != 0u )
	{
		const uint64_t le = c->local_experts, mi = c->moe_inter, si = c->local_shared_inter;
		const Raon1BindSpec sp[] = {
			R1_F4("moe.router", (uint64_t)c->experts * H, L->router),
			R1_F4("moe.bias", c->experts, L->router_bias),
			R1_BF("moe.sh_gate", si * H, L->sh_gate), R1_BF("moe.sh_up", si * H, L->sh_up),
			R1_BF("moe.sh_down", H * si, L->sh_down),
			R1_F8("moe.w1", le * mi * H, L->moe_w1), R1_U8("moe.s1", le * mi * (H / 32u), L->moe_s1),
			R1_F8("moe.w3", le * mi * H, L->moe_w3), R1_U8("moe.s3", le * mi * (H / 32u), L->moe_s3),
			R1_F8("moe.w2", le * H * mi, L->moe_w2), R1_U8("moe.s2", le * H * (mi / 32u), L->moe_s2)
		};
		STG_OK(Raon1BindMany(p, lp, l, sp, CUDA_STAGE_ARRAY_LEN(sp)));
		if ( L->has_steer != 0u )
			STG_OK(Raon1BindMany(p, lp, l, &(const Raon1BindSpec)R1_F4("moe.steer", H, L->steer), 1u));
		return SPARK_STATUS_OK;
	}
	const uint64_t di = c->local_dense_inter;
	const Raon1BindSpec sp[] = {
		R1_BF("mlp.gate", di * H, L->mlp_gate),
		R1_BF("mlp.up", di * H, L->mlp_up),
		R1_BF("mlp.down", H * di, L->mlp_down)
	};
	return Raon1BindMany(p, lp, l, sp, CUDA_STAGE_ARRAY_LEN(sp));
}

static inline SparkStatus Raon1BindOneLayer(
	const SparkNamedPack *p, SparkWeightdLazyPack *lp, const Raon1Config *c, uint32_t l, Raon1Layer *L)
{
	const uint64_t H = c->hidden;
	const Raon1BindSpec sp[] = {
		R1_BF("in_norm", H, L->in_norm), R1_BF("post_norm", H, L->post_norm),
		R1_BF("attn_mhc.phi", 72u * H, L->attn_mhc_phi), R1_F4("attn_mhc.param", 21u, L->attn_mhc_param),
		R1_BF("mlp_mhc.phi", 72u * H, L->mlp_mhc_phi), R1_F4("mlp_mhc.param", 21u, L->mlp_mhc_param)
	};
	STG_OK(Raon1BindMany(p, lp, l, sp, CUDA_STAGE_ARRAY_LEN(sp)));
	STG_OK(Raon1BindLayerAttn(p, lp, c, l, L));
	STG_OK(Raon1BindLayerMlp(p, lp, c, l, L));
	if ( c->ple_dim > 0u )
	{
		const Raon1BindSpec ps[] = {
			R1_BF("ple.gate", (uint64_t)c->ple_dim * H, L->ple_gate),
			R1_BF("ple.proj", H * c->ple_dim, L->ple_proj),
			R1_BF("ple.norm", H, L->ple_norm)
		};
		STG_OK(Raon1BindMany(p, lp, l, ps, CUDA_STAGE_ARRAY_LEN(ps)));
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Raon1Bind(
	void *model, SparkWeightdLazyPack *lp, SparkStageRunnerModelGeometry *geometry)
{
	Raon1State *s = (Raon1State *)model;
	const Raon1Config *c = &s->cfg;
	const SparkNamedPack *p = &s->pack_state.pack;
	const uint64_t H = c->hidden, b2 = sizeof(uint16_t);
	uint32_t r_i = 0u, m_i = 0u;
	(void)geometry;
	STG_OK(Raon1BindTop(p, lp, "head_norm", H * b2, &s->final_norm));
	if ( c->ple_dim > 0u )
	{
		const uint64_t pw = (uint64_t)c->layers * c->ple_dim;
		STG_OK(Raon1BindTop(p, lp, "ple.table", (uint64_t)c->local_vocab * pw * b2, &s->ple_table));
		STG_OK(Raon1BindTop(p, lp, "ple.emb_proj", pw * H * b2, &s->ple_emb_proj));
		STG_OK(Raon1BindTop(p, lp, "ple.proj_norm", (uint64_t)c->ple_dim * b2, &s->ple_proj_norm));
	}
	for ( uint32_t l = 0u; l < c->layers; ++l )
	{
		Raon1Layer *L = &s->layers[l];
		memset(L, 0, sizeof(*L));
		L->is_rda = ((c->rda_mask >> l) & 1u);
		L->rec_index = L->is_rda != 0u ? r_i++ : 0u;
		L->kv_index = L->is_rda == 0u ? m_i++ : 0u;
		L->is_moe = (c->experts > 0u && l >= c->first_moe_layer) ? 1u : 0u;
		L->has_steer = ((c->steer_mask >> l) & 1u);
		STG_OK(Raon1BindOneLayer(p, lp, c, l, L));
	}
	return SparkGpuStageAllocate(Raon1BaseC(s)->spec, model);
}

static inline SparkStatus Raon1AttachKv(void *model, const SparkStageRunnerKv *kv)
{
	Raon1State *s = (Raon1State *)model;
	if ( s->cfg.mla_layers == 0u )
	{
		s->pack_state.base.kv_attached = 1u;
		return SPARK_STATUS_OK;
	}
	const CudaStageKvViewDesc d = {
		0u, s->cfg.mla_layers, 0u, R1_PAGE_SLOTS, R1_KV_PAGE_BYTES,
		R1_KV_SLOT_BYTES, 0u, offsetof(Raon1State, kv_views), 0
	};
	return CudaStageKvAttachC(R1_TAG, &d, 1u, model, kv);
}

static inline uint32_t Raon1ReportFields(const void *model, CudaStageReportField *fields)
{
	const Raon1State *s = (const Raon1State *)model;
	const uint32_t inter = s->cfg.moe_inter != 0u ? s->cfg.moe_inter : s->cfg.dense_inter;
	return CudaStageStandardReport(Raon1BaseC(s), fields, inter, s->expert_first);
}

static const CudaStageKvViewDesc kRaon1Kv[] = {
	{ 0u, SPARK_RAON1_STAGE_DEFAULT_MLA_LAYERS, 0u, R1_PAGE_SLOTS,
		R1_KV_PAGE_BYTES, R1_KV_SLOT_BYTES, 0u, offsetof(Raon1State, kv_views), 0 }
};

static const SparkGpuStageSpec kRaon1Spec = {
	R1_TAG, R1_REPORT_TAG, 0, R1_TP, SPARK_RAON1_STAGE_DEFAULT_HIDDEN,
	SPARK_RAON1_STAGE_DEFAULT_VOCAB, SPARK_RAON1_STAGE_DEFAULT_LAYERS,
	1.0e-5f, SPARK_NAMED_PACK_ALIGNMENT, 0u, 1u, (uint32_t)sizeof(Raon1State),
	SPARK_STATUS_UNSUPPORTED, kRaon1Kv, (uint32_t)CUDA_STAGE_ARRAY_LEN(kRaon1Kv),
	Raon1Accepts, 0, Raon1ConfigFn, 0, Raon1PlanFn, Raon1HeadFn, 0, 0, 0, 0, 0, 0, 0,
	Raon1RecurParts, Raon1ReportFields, 0, 0, 0, 0, 0
};

static inline SparkStatus Raon1Open(
	const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom)
{
	return SparkGpuStageOpen(&kRaon1Spec, req, model, geom);
}

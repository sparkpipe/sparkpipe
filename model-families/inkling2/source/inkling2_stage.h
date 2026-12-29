#pragma once

#include "sparkpipe/spark_stage_family_dry.h"
#include "sparkpipe/spark_weight_codec.h"
#include "sparkpipe/spark_gpu.h"
#include "skl2_inkling2_embedded.h"

#define INK2_LOOP_LAYERS (INK2_LOOP_END - INK2_LOOP_START)
#define INK2_LOGICAL_LAYERS (INK2_LAYERS + (INK2_LOOP_PASSES - 1u) * INK2_LOOP_LAYERS)
#define INK2_VOCAB 201024u
#define INK2_PERIOD 6u
#define INK2_Q_WIDTH (INK2_LOCAL_HEADS * INK2_HEAD_DIM)
#define INK2_KV_WIDTH (INK2_LOCAL_KV_HEADS * INK2_HEAD_DIM)
#define INK2_D_REL 16u
#define INK2_R_WIDTH (INK2_LOCAL_HEADS * INK2_D_REL)
#define INK2_REL_EXTENT 1024u
#define INK2_SLIDING_WINDOW 1024u
#define INK2_SCONV_KERNEL 4u
#define INK2_SCONV_STATE (INK2_SCONV_KERNEL - 1u)
#define INK2_LOCAL_EXPERTS (INK2_EXPERTS / INK2_TP)
#define INK2_TOP_K 8u
#define INK2_GATE_RANK 64u
#define INK2_VERIFY_ROWS 256u
#define INK2_KV_SLOT_BYTES (INK2_LOCAL_KV_HEADS * INK2_HEAD_DIM * 4u)
#define INK2_KV_PAGE_BYTES (INK2_KV_SLOT_BYTES * INK2_PAGE_SLOTS)
#define INK2_EPSILON 1.0e-6f
#define INK2_LOG_ALPHA 0.1f
#define INK2_ROUTE_SCALE 8.0f
#define INK2_GATE_CAP 4.0f
#define INK2_UP_CAP 25.0f
#define INK2_LOGIT_SOFTCAP 30.0f
#define INK2_NORM_TAIL INK2_LOG_ALPHA, INK2_LOGN_FLOOR, INK2_EPSILON
#define INK2_AV(s, x, L) &(s)->kv_views[(x)->cl], (s)->q_bf16, (s)->rel_bf16, (L)->rel_proj_t
#define INK2_ASEQ(st) (st)->sequence_of_row, (st)->context_length, (st)->positions
#define INK2_CP32(sm, sr, ds, rf) \
	Inkling2Skl2_ink2_copy_f32(S1D((((rf) >> 2u) + 255u) / 256u, (sm)), (sr), (ds), (rf))

#if INK2_LOCAL_KV_HEADS == 1u
#define INK2_K_SPLITK Inkling2Skl2_ink2_kv1_gqa_rel_sink_splitk
#define INK2_K_REDUCE Inkling2Skl2_ink2_kv1_gqa_rel_sink_reduce
#define INK2_K_FA_TC Inkling2Skl2_ink2_kv1_fa_prefill_tc
#define INK2_K_TREE Inkling2Skl2_ink2_kv1_gqa_rel_sink_tree
#define INK2_K_PREFILL Inkling2Skl2_ink2_kv1_gqa_rel_sink_prefill
#else
#define INK2_K_SPLITK Inkling2Skl2_ink2_gqa_rel_sink_splitk
#define INK2_K_REDUCE Inkling2Skl2_ink2_gqa_rel_sink_reduce
#define INK2_K_FA_TC Inkling2Skl2_ink2_fa_prefill_tc
#define INK2_K_TREE Inkling2Skl2_ink2_gqa_rel_sink_tree
#define INK2_K_PREFILL Inkling2Skl2_ink2_gqa_rel_sink_prefill
#endif

static inline bool Ink2IsFull(uint32_t layer) { return (layer % INK2_PERIOD) == 5u; }

typedef struct Inkling2CtrlWeights {
	const uint16_t *down, *forget, *gain;
} Inkling2CtrlWeights;

typedef struct Inkling2Layer {
	const float *attn_query, *mlp_query, *attn_norm, *q_input_norm, *k_input_norm, *v_input_norm, *mlp_norm;
	const uint16_t *q_proj, *k_proj, *v_proj, *r_proj, *gate_attn, *sink_proj, *o_proj;
	const float *q_clip_scale, *rel_clip_scale, *rel_proj_t, *k_sconv, *v_sconv, *attn_sconv, *mlp_sconv;
	const uint16_t *k_sconv_proj, *v_sconv_proj, *gate_weight;
	Inkling2CtrlWeights ctrl_q, ctrl_k, ctrl_v, ctrl_mlp;
	const float *gate_bias;
	const uint8_t *moe_w1, *moe_w1_scale, *moe_w3, *moe_w3_scale, *moe_w2, *moe_w2_scale;
	uint32_t is_mxfp8;
} Inkling2Layer;

typedef struct Inkling2State {
	CudaStagePackState pack_state;
	uint64_t mxfp8_layer_mask;
	uint32_t expert_first;
	const float *embed_norm, *head_norm, *output_query, *loop_msg_queries;
	Inkling2Layer layers[INK2_LAYERS];
	LmKvShardView kv_views[INK2_LOGICAL_LAYERS];
	float *conv_k, *conv_v, *conv_attn, *conv_mlp;
	uint16_t *replay_k, *replay_v, *replay_attn, *replay_mlp;
	float *block_states, *prev_block_state, *prev_hidden, *pre_loop_hidden;
	float *hidden_f32, *residual_f32, *attn_res_out, *msg_out, *gated_f32;
	uint16_t *gate_cat_bf16, *gate_low_bf16, *gate_fg_bf16, *gate_mg_bf16;
	uint16_t *q_in_bf16, *k_in_bf16, *v_in_bf16, *q_bf16, *k_raw_bf16, *k_bf16, *v_raw_bf16, *v_bf16;
	uint16_t *dyn_w_bf16, *rel_bf16, *sink_bf16, *gate_attn_bf16, *attn_out_bf16, *proj_bf16, *sconv_out_bf16;
	uint16_t *router_logits_bf16;
	uint32_t *route_idx;
	float *route_wt;
	uint16_t *moe_inter_bf16, *moe_packed_out;
	uint32_t *group_row_offset, *route_packed_row, *route_source_token, *tile_prefix_up, *tile_prefix_down;
	float *attn_split_buf;
	uint16_t *tap_slab;
	uint64_t tap_stride;
	int16_t tap_output[INK2_LOGICAL_LAYERS + 1u];
} Inkling2State;

typedef struct Inkling2Frame {
	const SparkStageRunnerStep *step;
	SparkGpuStream stream;
	uint32_t n_blocks, pre_loop_blocks;
} Inkling2Frame;

typedef struct Ink2PrefillRuns {
	uint32_t row0[64], count[64];
} Ink2PrefillRuns;

typedef struct Ink2StepCtx {
	Inkling2State *s;
	const SparkStageRunnerStep *st;
	SparkGpuStream sm;
	uint32_t l, cl;
	bool full, msg;
} Ink2StepCtx;


static inline const CudaStageState *Ink2BaseC(const Inkling2State *s) { return &s->pack_state.base; }

static inline void Ink2RecordRun(void *ctx, const StagePrefillRun *r)
{
	Ink2PrefillRuns *runs = (Ink2PrefillRuns *)ctx;
	runs->row0[r->index] = r->row0;
	runs->count[r->index] = r->len;
}

static inline SparkStatus Ink2LinGo(
	const StageBf16LinReq *r, const SparkStageRunnerStep *st, SparkGpuStream sm)
{
	const uint32_t odd = r->n & 1u;
	return LmLinearDispatchC(LM_FMT_BF16, r->w, LmScaleTensorNone(), r->src, r->dst, 0,
		r->rows, r->k, r->n, odd == 0u && r->rows > 8u, odd, st->multiprocessors, sm) == LM_LAUNCH_OK
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

#define Ink2Linear(w, sr, ds, rw, k, n, st, sm) \
	Ink2LinGo(&(const StageBf16LinReq){ (w), (sr), (ds), (rw), (k), (n) }, (st), (sm))

#include "inkling2_fast_helpers.h"

static inline SparkStatus Ink2SaveReplay(
	const Ink2StepCtx *x, uint16_t *dst, const uint16_t *src, uint32_t w)
{
	if ( x->st->commit != 0u ) return SPARK_STATUS_OK;
	STG_GPU(SparkGpuMemcpyAsync(dst + (uint64_t)x->cl * INK2_VERIFY_ROWS * w, src,
		(size_t)x->st->rows * w * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, x->sm));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2RunMsgGate(
	const Ink2StepCtx *x, const Inkling2CtrlWeights *ctrl,
	const float *h_in, const float *m_in, float *out)
{
	Inkling2State *s = x->s;
	const uint32_t r = x->st->rows;
	const uint64_t cnt64 = (uint64_t)r * INK2_HIDDEN;
	STG_REQ(cnt64 <= UINT32_MAX, SPARK_STATUS_CAPACITY_EXCEEDED);
	const uint32_t cnt = (uint32_t)cnt64;
	STG_GPU(Inkling2Skl2_ink2_msg_gate_prep_f32(S1D(r, x->sm),
		h_in, m_in, s->gate_cat_bf16, r, INK2_HIDDEN, INK2_EPSILON));
	STG_OK(Ink2Linear(ctrl->down, s->gate_cat_bf16, s->gate_low_bf16,
		r, INK2_HIDDEN * 2u, INK2_GATE_RANK, x->st, x->sm));
	STG_OK(Ink2MsgFgGain(s, ctrl, x->st, x->sm));
	STG_GPU(Inkling2Skl2_ink2_msg_gate_mix_f32(S1D(((cnt >> 2u) + 255u) / 256u, x->sm),
		h_in, m_in, s->gate_fg_bf16, s->gate_mg_bf16, out, cnt));
	return SPARK_STATUS_OK;
}

typedef struct Ink2SconvReq {
	const uint16_t *in_bf16, *dyn_w;
	const float *w_f32;
	float *c_st;
	uint16_t *out;
	uint32_t width, kvh, hd;
	float inv_s;
} Ink2SconvReq;

#define INK2_SC_SEQ(st) \
	(st)->sequence_row_begin, (st)->sequence_row_indices, (st)->recurrent_index

#define INK2_SC_DYN(r, st) (r)->in_bf16, (r)->w_f32, (r)->dyn_w, (r)->c_st, INK2_SC_SEQ(st)
#define INK2_SC_STA(r, st) (r)->in_bf16, (r)->w_f32, (r)->c_st, INK2_SC_SEQ(st)

static inline SparkGpuError Ink2SconvPar(const Ink2StepCtx *x, const Ink2SconvReq *r, uint32_t gx)
{
	const SparkStageRunnerStep *st = x->st;
	const uint32_t gy = (st->rows + 31u) / 32u, seq = st->sequences;
	SparkGpuError e = r->dyn_w
		? Inkling2Skl2_ink2_sconv_dynamic_par(gx, gy, seq, 0u, 1u, x->sm,
			INK2_SC_DYN(r, st), r->out, r->width, r->kvh, r->hd, r->inv_s)
		: Inkling2Skl2_ink2_sconv_static_par(gx, gy, seq, 0u, 1u, x->sm,
			INK2_SC_STA(r, st), r->out, r->width, r->inv_s);
	if ( e == SPARK_GPU_SUCCESS && st->commit != 0u )
		e = Inkling2Skl2_ink2_sconv_save_state(S2D(gx, seq, x->sm), r->in_bf16,
			r->c_st, INK2_SC_SEQ(st), r->width, st->commit);
	return e;
}

static inline SparkStatus Ink2RunSconv(const Ink2StepCtx *x, const Ink2SconvReq *r)
{
	const SparkStageRunnerStep *st = x->st;
	const uint32_t gx = (r->width + 255u) / 256u, seq = st->sequences;
	SparkGpuError e;
	if ( st->tree != 0u )
		e = r->dyn_w
			? Inkling2Skl2_ink2_sconv_dynamic_tree(S1D(gx, x->sm), INK2_SC_DYN(r, st),
				st->parent_rows, r->out, r->width, r->kvh, r->hd, r->inv_s)
			: Inkling2Skl2_ink2_sconv_static_tree(S1D(gx, x->sm), INK2_SC_STA(r, st),
				st->parent_rows, r->out, r->width, r->inv_s);
	else if ( st->rows > 32u * seq )
		e = Ink2SconvPar(x, r, gx);
	else
		e = r->dyn_w
			? Inkling2Skl2_ink2_sconv_dynamic(S2D(gx, seq, x->sm), INK2_SC_DYN(r, st),
				0, r->out, seq, r->width, r->kvh, r->hd, st->commit, r->inv_s)
			: Inkling2Skl2_ink2_sconv_static(S2D(gx, seq, x->sm), INK2_SC_STA(r, st),
				0, r->out, seq, r->width, st->commit, r->inv_s);
	STG_GPU(e);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2RunAttnSpan(const Ink2StepCtx *x, uint32_t r0, uint32_t cnt)
{
	Inkling2State *s = x->s;
	const Inkling2Layer *L = &s->layers[x->l];
	const SparkStageRunnerStep *st = x->st;
	const uint16_t *q = s->q_bf16 + (uint64_t)r0 * INK2_Q_WIDTH;
	const uint16_t *rel = s->rel_bf16 + (uint64_t)r0 * INK2_R_WIDTH;
	const uint16_t *sk = s->sink_bf16 + (uint64_t)r0 * INK2_LOCAL_HEADS;
	const uint16_t *gt = s->gate_attn_bf16 + (uint64_t)r0 * INK2_Q_WIDTH;
	uint16_t *out = s->attn_out_bf16 + (uint64_t)r0 * INK2_Q_WIDTH;
	const uint32_t win = x->full ? 0u : INK2_SLIDING_WINDOW;
	const float qks = 1.0f / sqrtf((float)INK2_HEAD_DIM);
	if ( cnt <= 8u )
	{
		STG_GPU(INK2_K_SPLITK(cnt, INK2_LOCAL_KV_HEADS, 32u, 0u, 1u, x->sm, &s->kv_views[x->cl],
			q, rel, L->rel_proj_t, st->sequence_of_row + r0, st->context_length,
			st->positions + r0, s->attn_split_buf, cnt, win, INK2_REL_EXTENT, qks));
		STG_GPU(INK2_K_REDUCE(S2D(cnt, INK2_LOCAL_HEADS, x->sm), s->attn_split_buf, sk, gt, out, cnt));
		return SPARK_STATUS_OK;
	}
	STG_GPU(INK2_K_FA_TC(S2D(INK2_LOCAL_HEADS, (cnt + 63u) / 64u, x->sm), &s->kv_views[x->cl],
		q, rel, L->rel_proj_t, sk, gt, st->sequence_of_row + r0, st->context_length,
		st->positions + r0, out, cnt, win, INK2_REL_EXTENT, qks));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2RunKvBranch(const Ink2StepCtx *x, uint32_t v, const uint16_t *in_bf16)
{
	Inkling2State *s = x->s;
	const Inkling2Layer *L = &s->layers[x->l];
	const uint32_t r = x->st->rows;
	const uint16_t *pjs[2] = { L->k_proj, L->v_proj }, *sps[2] = { L->k_sconv_proj, L->v_sconv_proj };
	const float *sws[2] = { L->k_sconv, L->v_sconv };
	uint16_t *raws[2] = { s->k_raw_bf16, s->v_raw_bf16 }, *outs[2] = { s->k_bf16, s->v_bf16 };
	uint16_t *reps[2] = { s->replay_k, s->replay_v };
	float *cvs[2] = { s->conv_k, s->conv_v };
	const uint64_t cs = (uint64_t)Ink2BaseC(s)->slots * INK2_KV_WIDTH * INK2_SCONV_STATE;
	if ( x->full )
	{
		const uint16_t *const kw[2] = { pjs[v], sps[v] };
		uint16_t *const kd[2] = { raws[v], s->dyn_w_bf16 };
		STG_OK(Ink2KvPairProj(kw, kd, in_bf16, x->st, x->sm));
	}
	else
		STG_OK(Ink2Linear(pjs[v], in_bf16, raws[v], r, INK2_HIDDEN, INK2_KV_WIDTH, x->st, x->sm));
	STG_OK(Ink2SaveReplay(x, reps[v], raws[v], INK2_KV_WIDTH));
	const float inv_s = 1.0f / sqrtf((float)((x->full ? 2u : 1u) * INK2_SCONV_KERNEL + 1u));
	const Ink2SconvReq sr = {
		raws[v], x->full ? s->dyn_w_bf16 : 0, sws[v], cvs[v] + (uint64_t)x->cl * cs,
		outs[v], INK2_KV_WIDTH, INK2_LOCAL_KV_HEADS, INK2_HEAD_DIM, inv_s
	};
	STG_OK(Ink2RunSconv(x, &sr));
	STG_GPU(Inkling2Skl2_ink2_qkvr_norm_bf16(S2D(r, INK2_LOCAL_KV_HEADS, x->sm), outs[v], 0,
		x->st->positions, r, INK2_LOCAL_KV_HEADS, INK2_HEAD_DIM, v * 4u, INK2_QK_CLIP, INK2_NORM_TAIL));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2AttnMsg(const Ink2StepCtx *x, const float *const res[3], const float *const nrm[3])
{
	Inkling2State *s = x->s;
	const Inkling2Layer *L = &s->layers[x->l];
	const uint32_t r = x->st->rows, H = INK2_HIDDEN;
	const uint64_t rf = (uint64_t)r * H;
	const Inkling2CtrlWeights *ct[3] = { &L->ctrl_q, &L->ctrl_k, &L->ctrl_v };
	uint16_t *outs[3] = { s->q_in_bf16, s->k_in_bf16, s->v_in_bf16 };
	STG_GPU(Inkling2Skl2_ink2_attn_res_f32(S1D(r, x->sm), s->prev_block_state, s->prev_hidden,
		s->loop_msg_queries + (uint64_t)(x->l - INK2_LOOP_START) * 4u * H,
		s->msg_out, r, r, H, 1u, 4u, INK2_EPSILON, 1.0f / sqrtf((float)H)));
	for ( uint32_t i = 0u; i < 3u; ++i )
	{
		STG_OK(Ink2RunMsgGate(x, ct[i], res[i], s->msg_out + i * rf, s->gated_f32));
		STG_GPU(Inkling2Skl2_ink2_rmsnorm_f32_to_bf16(S1D(r, x->sm),
			s->gated_f32, nrm[i], outs[i], r, H, INK2_EPSILON));
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2AttnPrep(const Ink2StepCtx *x, uint32_t n_blk, bool *sep_kv)
{
	Inkling2State *s = x->s;
	const Inkling2Layer *L = &s->layers[x->l];
	const uint32_t r = x->st->rows, H = INK2_HIDDEN;
	const uint64_t rf = (uint64_t)r * H;
	const float *res[3] = { s->hidden_f32, s->hidden_f32, s->hidden_f32 };
	const float *nrm[3] = { L->attn_norm, L->attn_norm, L->attn_norm };
	uint16_t *outs[3] = { s->q_in_bf16, s->k_in_bf16, s->v_in_bf16 };
	if ( x->full )
	{
		nrm[0] = L->q_input_norm;
		nrm[1] = L->k_input_norm;
		nrm[2] = L->v_input_norm;
	}
	if ( x->l > 0u )
	{
		STG_GPU(Inkling2Skl2_ink2_attn_res_f32(S1D(r, x->sm), s->block_states, s->hidden_f32,
			L->attn_query, s->attn_res_out, r, r, H, n_blk, x->full ? 3u : 1u,
			INK2_EPSILON, 1.0f / sqrtf((float)H)));
		res[0] = s->attn_res_out;
		res[1] = x->full ? s->attn_res_out + rf : s->attn_res_out;
		res[2] = x->full ? s->attn_res_out + 2u * rf : s->attn_res_out;
	}
	*sep_kv = x->msg || x->full;
	if ( x->msg )
		return Ink2AttnMsg(x, res, nrm);
	const uint32_t n_in = x->full ? 3u : 1u;
	for ( uint32_t i = 0u; i < n_in; ++i )
		STG_GPU(Inkling2Skl2_ink2_rmsnorm_f32_to_bf16(S1D(r, x->sm),
			res[i], nrm[i], outs[i], r, H, INK2_EPSILON));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2AttnDispatch(const Ink2StepCtx *x)
{
	Inkling2State *s = x->s;
	const Inkling2Layer *L = &s->layers[x->l];
	const SparkStageRunnerStep *st = x->st;
	const uint32_t r = st->rows, win = x->full ? 0u : INK2_SLIDING_WINDOW;
	const float qks = 1.0f / sqrtf((float)INK2_HEAD_DIM);
	if ( st->tree != 0u )
	{
		STG_GPU(INK2_K_TREE(S2D(r, INK2_LOCAL_KV_HEADS, x->sm), INK2_AV(s, x, L),
			s->sink_bf16, s->gate_attn_bf16, INK2_ASEQ(st), st->fork_positions, st->slot_offsets,
			s->attn_out_bf16, r, win, INK2_REL_EXTENT, qks));
		return SPARK_STATUS_OK;
	}
	if ( r <= 8u )
		return Ink2RunAttnSpan(x, 0u, r);
	Ink2PrefillRuns runs;
	uint32_t rc = 0u;
	if ( CudaStagePrefillWave(st) && StageScanPrefill(st, 64u, &rc, Ink2RecordRun, &runs) )
	{
		for ( uint32_t i = 0u; i < rc; ++i )
			STG_OK(Ink2RunAttnSpan(x, runs.row0[i], runs.count[i]));
		return SPARK_STATUS_OK;
	}
	STG_GPU(INK2_K_PREFILL(S2D((r + 3u) / 4u, INK2_LOCAL_KV_HEADS, x->sm),
		INK2_AV(s, x, L), s->sink_bf16, s->gate_attn_bf16,
		INK2_ASEQ(st), s->attn_out_bf16,
		r, win, INK2_REL_EXTENT, qks));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2AttnCore(const Ink2StepCtx *x, bool sep_kv)
{
	Inkling2State *s = x->s;
	const Inkling2Layer *L = &s->layers[x->l];
	const SparkStageRunnerStep *st = x->st;
	const uint32_t r = st->rows, md = x->full ? 3u : 1u;
	STG_OK(Ink2AttnProjs(s, L, st, x->sm));
	STG_GPU(Inkling2Skl2_ink2_qkvr_norm_bf16(S2D(r, INK2_LOCAL_HEADS, x->sm), s->q_bf16,
		L->q_clip_scale, st->positions, r, INK2_LOCAL_HEADS, INK2_HEAD_DIM, md,
		INK2_QK_CLIP, INK2_NORM_TAIL));
	STG_GPU(Inkling2Skl2_ink2_qkvr_norm_bf16(S2D(r, INK2_LOCAL_HEADS, x->sm), s->rel_bf16,
		L->rel_clip_scale, st->positions, r, INK2_LOCAL_HEADS, INK2_D_REL, md,
		INK2_REL_CLIP, INK2_NORM_TAIL));
	STG_OK(Ink2RunKvBranch(x, 0u, sep_kv ? s->k_in_bf16 : s->q_in_bf16));
	STG_OK(Ink2RunKvBranch(x, 1u, sep_kv ? s->v_in_bf16 : s->q_in_bf16));
	STG_GPU(Inkling2Skl2_ink2_kv_store_bf16(S1D(r, x->sm), &s->kv_views[x->cl], s->k_bf16,
		s->v_bf16, st->sequence_of_row, st->tree ? st->slots : st->positions, r, INK2_KV_WIDTH));
	return Ink2AttnDispatch(x);
}

static inline SparkStatus Ink2AttnPost(const Ink2StepCtx *x, uint32_t *n_blk, uint32_t rf32)
{
	Inkling2State *s = x->s;
	const Inkling2Layer *L = &s->layers[x->l];
	const uint32_t r = x->st->rows, H = INK2_HIDDEN, vg = ((rf32 >> 2u) + 255u) / 256u;
	const uint64_t chs = (uint64_t)Ink2BaseC(s)->slots * H * INK2_SCONV_STATE;
	STG_OK(Ink2Linear(L->o_proj, s->attn_out_bf16, s->proj_bf16, r, INK2_Q_WIDTH, H, x->st, x->sm));
	if ( Ink2BaseC(s)->tp_degree > 1u )
		STG_OK(CudaStageAllReduceSum(Ink2BaseC(s), x->sm, s->proj_bf16, r));
	STG_OK(Ink2SaveReplay(x, s->replay_attn, s->proj_bf16, H));
	const Ink2SconvReq sr = {
		s->proj_bf16, 0, L->attn_sconv, s->conv_attn + (uint64_t)x->cl * chs,
		s->sconv_out_bf16, H, 0u, 0u, 1.0f / sqrtf((float)(INK2_SCONV_KERNEL + 1u))
	};
	STG_OK(Ink2RunSconv(x, &sr));
	if ( (x->l % INK2_PERIOD) == 0u )
	{
		STG_GPU(INK2_CP32(x->sm, s->hidden_f32, s->block_states + (uint64_t)(*n_blk) * rf32, rf32));
		STG_GPU(Inkling2Skl2_ink2_bf16_to_f32(S1D(vg, x->sm), s->sconv_out_bf16, s->residual_f32, rf32));
		(*n_blk)++;
		return SPARK_STATUS_OK;
	}
	STG_GPU(Inkling2Skl2_ink2_add_f32_bf16(S1D(vg, x->sm),
		s->hidden_f32, s->sconv_out_bf16, s->residual_f32, rf32));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2MoeRun(const Ink2StepCtx *x)
{
	Inkling2State *s = x->s;
	const Inkling2Layer *L = &s->layers[x->l];
	const uint32_t r = x->st->rows, H = INK2_HIDDEN;
	STG_OK(Ink2Linear(L->gate_weight, s->q_in_bf16, s->router_logits_bf16, r, H, INK2_EXPERTS, x->st, x->sm));
#if INK2_EXPERTS == 384u
	STG_GPU(Inkling2Skl2_ink2_moe_route_e384_ep_f32(S1D(r, x->sm), s->router_logits_bf16,
		L->gate_bias, s->route_idx, s->route_wt, r, INK2_EXPERTS, INK2_TOP_K,
		INK2_ROUTE_SCALE, s->expert_first, INK2_LOCAL_EXPERTS));
#else
	STG_GPU(Inkling2Skl2_ink2_moe_route_f32(S1D(r, x->sm), s->router_logits_bf16,
		L->gate_bias, s->route_idx, s->route_wt, r, INK2_EXPERTS, INK2_TOP_K, INK2_ROUTE_SCALE));
#endif
	if ( r <= 4u )
		return Ink2MoeSmall(s, L, x->st, x->sm);
	STG_LM(LmRouteBuildC(INK2_LOCAL_EXPERTS, s->route_idx, r, r * INK2_TOP_K, INK2_TOP_K,
		s->group_row_offset, s->route_packed_row, s->route_source_token, INK2_INTER, H,
		64u, 128u, s->tile_prefix_up, s->tile_prefix_down, x->sm));
	STG_OK(Ink2MoeMma(s, L, r, 1u, x->sm));
	STG_OK(Ink2MoeMma(s, L, r, 0u, x->sm));
	STG_GPU(LmMoeLocalWeightedFinalizeLaunch(s->moe_packed_out, s->route_packed_row,
		s->route_idx, s->route_wt, 0, s->proj_bf16, r, INK2_TOP_K, INK2_LOCAL_EXPERTS, H, x->sm));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2MlpRun(const Ink2StepCtx *x, uint32_t n_blk, uint32_t rf32)
{
	Inkling2State *s = x->s;
	const Inkling2Layer *L = &s->layers[x->l];
	const uint32_t r = x->st->rows, H = INK2_HIDDEN, vg = ((rf32 >> 2u) + 255u) / 256u;
	const uint64_t chs = (uint64_t)Ink2BaseC(s)->slots * H * INK2_SCONV_STATE;
	STG_GPU(Inkling2Skl2_ink2_attn_res_f32(S1D(r, x->sm), s->block_states, s->residual_f32,
		L->mlp_query, s->attn_res_out, r, r, H, n_blk, 1u, INK2_EPSILON, 1.0f / sqrtf((float)H)));
	const float *mlp_in = s->attn_res_out;
	if ( x->msg )
	{
		STG_OK(Ink2RunMsgGate(x, &L->ctrl_mlp, s->attn_res_out, s->msg_out + 3ull * rf32, s->gated_f32));
		mlp_in = s->gated_f32;
	}
	STG_GPU(Inkling2Skl2_ink2_rmsnorm_f32_to_bf16(S1D(r, x->sm),
		mlp_in, L->mlp_norm, s->q_in_bf16, r, H, INK2_EPSILON));
	STG_OK(Ink2MoeRun(x));
	if ( Ink2BaseC(s)->tp_degree > 1u )
		STG_OK(CudaStageAllReduceSum(Ink2BaseC(s), x->sm, s->proj_bf16, r));
	STG_OK(Ink2SaveReplay(x, s->replay_mlp, s->proj_bf16, H));
	const Ink2SconvReq sr = {
		s->proj_bf16, 0, L->mlp_sconv, s->conv_mlp + (uint64_t)x->cl * chs,
		s->sconv_out_bf16, H, 0u, 0u, 1.0f / sqrtf((float)(INK2_SCONV_KERNEL + 1u))
	};
	STG_OK(Ink2RunSconv(x, &sr));
	STG_GPU(Inkling2Skl2_ink2_add_f32_bf16(S1D(vg, x->sm),
		s->residual_f32, s->sconv_out_bf16, s->hidden_f32, rf32));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2RunLayer(
	Inkling2State *s, Inkling2Frame *f, uint32_t l, uint32_t cl, bool msg)
{
	const uint64_t rf64 = (uint64_t)f->step->rows * INK2_HIDDEN;
	STG_REQ(rf64 <= UINT32_MAX, SPARK_STATUS_CAPACITY_EXCEEDED);
	const uint32_t rf32 = (uint32_t)rf64;
	const Ink2StepCtx x = { s, f->step, f->stream, l, cl, Ink2IsFull(l), msg };
	bool sep_kv = false;
	STG_OK(Ink2AttnPrep(&x, f->n_blocks, &sep_kv));
	STG_OK(Ink2AttnCore(&x, sep_kv));
	STG_OK(Ink2AttnPost(&x, &f->n_blocks, rf32));
	return Ink2MlpRun(&x, f->n_blocks, rf32);
}

static inline SparkStatus Ink2StepBegin(
	void *model, const SparkStageRunnerStep *step, void *frame_raw, void *stream_ptr)
{
	Inkling2State *s = (Inkling2State *)model;
	Inkling2Frame *f = (Inkling2Frame *)frame_raw;
	const CudaStageState *b = Ink2BaseC(s);
	STG_REQ(s && step && f && b->kv_attached != 0u, SPARK_STATUS_INVALID_ARGUMENT);
	STG_REQ(step->rows > 0u && step->rows <= b->max_rows &&
		step->sequences > 0u && step->sequences <= b->slots, SPARK_STATUS_INVALID_ARGUMENT);
	STG_REQ(step->commit != 0u || step->rows <= INK2_VERIFY_ROWS, SPARK_STATUS_INVALID_ARGUMENT);
	STG_OK(CudaStageCheckTreeBeginC(step, false, 0));
	STG_REQ(step->tree == 0u || step->parent_rows != 0, SPARK_STATUS_UNSUPPORTED);
	f->step = step;
	f->stream = (SparkGpuStream)stream_ptr;
	f->n_blocks = 0u;
	f->pre_loop_blocks = 0u;
	STG_GPU(Inkling2Skl2_ink2_rmsnorm_bf16_to_f32(S1D(step->rows, f->stream),
		step->hidden_bf16, s->embed_norm, s->hidden_f32, step->rows, INK2_HIDDEN, INK2_EPSILON));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2MaybeTap(
	const Inkling2State *s, const Inkling2Frame *f, uint32_t visit, const void *src, bool in_f32)
{
	if ( !s->tap_slab || visit > INK2_LOGICAL_LAYERS || s->tap_output[visit] < 0 )
		return SPARK_STATUS_OK;
	uint16_t *dst = s->tap_slab + (uint64_t)f->step->dispatch_row_offset * s->tap_stride +
		(uint64_t)s->tap_output[visit] * INK2_HIDDEN;
	const uint32_t gx = (INK2_HIDDEN + 255u) / 256u, r = f->step->rows;
	STG_GPU(in_f32
		? Inkling2Skl2_ink2_tap_f32_to_bf16(S2D(gx, r, f->stream), src, dst, r, INK2_HIDDEN, s->tap_stride)
		: Inkling2Skl2_ink2_tap_bf16(S2D(gx, r, f->stream), src, dst, r, INK2_HIDDEN, s->tap_stride));
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2TapPlan(void *model, const SparkStageRunnerTapPlan *plan)
{
	Inkling2State *s = (Inkling2State *)model;
	STG_REQ(s != 0, SPARK_STATUS_INVALID_ARGUMENT);
	return CudaStageTapPlanApplyC(INK2_TAG,
		"logical layer outputs 0..47 are post-MLP hidden states and 48 is post-final-norm",
		plan, s->tap_output, INK2_LOGICAL_LAYERS + 1u, &s->tap_slab, &s->tap_stride, 0);
}

#if INK2_LOOP_PASSES > 1u
static inline SparkStatus Ink2StepLoopPasses(Inkling2State *s, Inkling2Frame *f)
{
	const uint64_t rf64 = (uint64_t)f->step->rows * INK2_HIDDEN;
	STG_REQ(rf64 <= UINT32_MAX, SPARK_STATUS_CAPACITY_EXCEEDED);
	const uint32_t rf32 = (uint32_t)rf64;
	for ( uint32_t pass = 1u; pass < INK2_LOOP_PASSES; ++pass )
	{
		const uint32_t cb = INK2_LAYERS + (pass - 1u) * INK2_LOOP_LAYERS;
		const uint32_t vb = INK2_LOOP_END + (pass - 1u) * INK2_LOOP_LAYERS;
		STG_GPU(INK2_CP32(f->stream,
			s->block_states + (uint64_t)(f->pre_loop_blocks + 1u) * rf64, s->prev_block_state, rf32));
		STG_GPU(INK2_CP32(f->stream, s->hidden_f32, s->prev_hidden, rf32));
		STG_GPU(INK2_CP32(f->stream, s->pre_loop_hidden, s->hidden_f32, rf32));
		f->n_blocks = f->pre_loop_blocks;
		for ( uint32_t l = INK2_LOOP_START; l < INK2_LOOP_END; ++l )
		{
			STG_OK(Ink2RunLayer(s, f, l, cb + (l - INK2_LOOP_START), true));
			STG_OK(Ink2MaybeTap(s, f, vb + (l - INK2_LOOP_START), s->hidden_f32, true));
		}
	}
	return SPARK_STATUS_OK;
}
#endif

static inline SparkStatus Ink2StepLayer(void *model, void *frame_raw, uint32_t idx, void *stream_ptr)
{
	Inkling2State *s = (Inkling2State *)model;
	Inkling2Frame *f = (Inkling2Frame *)frame_raw;
	f->stream = (SparkGpuStream)stream_ptr;
	STG_REQ(idx < INK2_LAYERS, SPARK_STATUS_INVALID_ARGUMENT);
#if INK2_LOOP_PASSES > 1u
	const uint32_t visit = idx >= INK2_LOOP_END
		? INK2_LOOP_END + (INK2_LOOP_PASSES - 1u) * INK2_LOOP_LAYERS + (idx - INK2_LOOP_END) : idx;
	if ( idx == INK2_LOOP_START )
	{
		const uint64_t rf64 = (uint64_t)f->step->rows * INK2_HIDDEN;
		STG_REQ(rf64 <= UINT32_MAX, SPARK_STATUS_CAPACITY_EXCEEDED);
		const uint32_t rf32 = (uint32_t)rf64;
		f->pre_loop_blocks = f->n_blocks;
		STG_GPU(INK2_CP32(f->stream, s->hidden_f32, s->pre_loop_hidden, rf32));
	}
#else
	const uint32_t visit = idx;
#endif
	STG_OK(Ink2RunLayer(s, f, idx, idx, false));
	STG_OK(Ink2MaybeTap(s, f, visit, s->hidden_f32, true));
#if INK2_LOOP_PASSES > 1u
	if ( idx + 1u == INK2_LOOP_END )
		STG_OK(Ink2StepLoopPasses(s, f));
#endif
	CudaStageLayerDone(Ink2BaseC(s), idx);
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2StepEnd(void *model, void *frame_raw, SparkStatus status, void *stream_ptr)
{
	if ( status != SPARK_STATUS_OK ) return status;
	Inkling2State *s = (Inkling2State *)model;
	Inkling2Frame *f = (Inkling2Frame *)frame_raw;
	f->stream = (SparkGpuStream)stream_ptr;
	const uint32_t r = f->step->rows, H = INK2_HIDDEN;
	STG_GPU(Inkling2Skl2_ink2_attn_res_f32(S1D(r, f->stream), s->block_states, s->hidden_f32,
		s->output_query, s->attn_res_out, r, r, H, f->n_blocks, 1u, INK2_EPSILON, 1.0f / sqrtf((float)H)));
	STG_GPU(Inkling2Skl2_ink2_rmsnorm_f32_to_bf16(S1D(r, f->stream),
		s->attn_res_out, s->head_norm, f->step->hidden_bf16, r, H, INK2_EPSILON));
	STG_OK(Ink2MaybeTap(s, f, INK2_LOGICAL_LAYERS, f->step->hidden_bf16, false));
	return CudaStageLaunched();
}

CUDA_STAGE_DEFINE_STEP(Ink2Step, Ink2StepBegin, Ink2StepLayer, Ink2StepEnd, Inkling2Frame, INK2_LAYERS)

static inline SparkStatus Ink2KeepRows(
	void *model, const SparkStageRunnerStep *st, const uint32_t *kept, SparkDeviceQueue *stream_ptr)
{
	Inkling2State *s = (Inkling2State *)model;
	const CudaStageState *b = Ink2BaseC(s);
	SparkGpuStream sm = (SparkGpuStream)stream_ptr;
	STG_OK(CudaStageKeepRowsCheck(b, st, kept));
	STG_REQ(st->commit == 0u && st->rows <= INK2_VERIFY_ROWS, SPARK_STATUS_INVALID_ARGUMENT);
	const uint64_t ckv = (uint64_t)b->slots * INK2_KV_WIDTH * INK2_SCONV_STATE;
	const uint64_t ch = (uint64_t)b->slots * INK2_HIDDEN * INK2_SCONV_STATE;
	for ( uint32_t c = 0u; c < INK2_LOGICAL_LAYERS; ++c )
	{
		uint32_t li = c;
#if INK2_LOOP_LAYERS > 0u
		if ( c >= INK2_LAYERS )
			li = INK2_LOOP_START + ((c - INK2_LAYERS) % INK2_LOOP_LAYERS);
#endif
		const Inkling2Layer *L = &s->layers[li];
		const uint64_t rk = (uint64_t)c * INK2_VERIFY_ROWS * INK2_KV_WIDTH;
		const uint64_t rh = (uint64_t)c * INK2_VERIFY_ROWS * INK2_HIDDEN;
		const uint16_t *rp[4] = { s->replay_k + rk, s->replay_v + rk, s->replay_attn + rh, s->replay_mlp + rh };
		const float *wt[4] = { L->k_sconv, L->v_sconv, L->attn_sconv, L->mlp_sconv };
		float *cv[4] = { s->conv_k + c * ckv, s->conv_v + c * ckv, s->conv_attn + c * ch, s->conv_mlp + c * ch };
		uint16_t *ou[4] = { s->k_bf16, s->v_bf16, s->sconv_out_bf16, s->sconv_out_bf16 };
		const uint32_t wd[4] = { INK2_KV_WIDTH, INK2_KV_WIDTH, INK2_HIDDEN, INK2_HIDDEN };
		for ( uint32_t i = 0u; i < 4u; ++i )
			STG_GPU(Inkling2Skl2_ink2_sconv_static(S2D((wd[i] + 255u) / 256u, st->sequences, sm),
				rp[i], wt[i], cv[i], INK2_SC_SEQ(st), kept, ou[i], st->sequences, wd[i], 1u, 1.0f));
	}
	if ( st->tree != 0u )
		return CudaStageKeepMoveViewsC(INK2_PAGE_SLOTS, INK2_KV_PAGE_BYTES, INK2_KV_SLOT_BYTES,
			b, s->kv_views, INK2_LOGICAL_LAYERS, 2u * INK2_KV_WIDTH, INK2_VERIFY_ROWS, st, kept, sm, false);
	return CudaStageLaunched();
}

static inline uint32_t Ink2Accepts(const SparkStageRunnerConfiguration *cfg)
{
	return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ? 1u : 0u;
}

static inline SparkStatus Ink2ConfigFn(void *model, const SparkStageRunnerConfiguration *cfg)
{
	Inkling2State *s = (Inkling2State *)model;
	const uint32_t ef = cfg->tp_rank * INK2_LOCAL_EXPERTS;
	uint32_t mx_lo = 0u, mx_hi = 0u;
	const CudaStagePackCheck checks[] = {
		{ "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank }, { "hidden", INK2_HIDDEN },
		{ "layers", INK2_LAYERS }, { "vocab", INK2_VOCAB }, { "experts", INK2_EXPERTS },
		{ "top_k", INK2_TOP_K }, { "intermediate", INK2_INTER }, { "loop_start", INK2_LOOP_START },
		{ "loop_end", INK2_LOOP_END }, { "loop_passes", INK2_LOOP_PASSES }
	};
	STG_OK(CUDA_STAGE_PACK_EXPECT(INK2_TAG, &s->pack_state.pack, checks));
	if ( INK2_TP > 1u )
	{
		const CudaStagePackCheck tp_c[] = {
			{ "heads", INK2_HEADS }, { "kv_heads", INK2_KV_HEADS }, { "local_heads", INK2_LOCAL_HEADS },
			{ "local_kv_heads", INK2_LOCAL_KV_HEADS }, { "local_experts", INK2_LOCAL_EXPERTS },
			{ "expert_first", ef }
		};
		STG_OK(CUDA_STAGE_PACK_EXPECT(INK2_TAG, &s->pack_state.pack, tp_c));
	}
	s->expert_first = ef;
	(void)SparkNamedPackConfigU32(&s->pack_state.pack, "mxfp8_layer_mask", &mx_lo);
	(void)SparkNamedPackConfigU32(&s->pack_state.pack, "mxfp8_layer_mask_hi", &mx_hi);
	s->mxfp8_layer_mask = (uint64_t)mx_lo | ((uint64_t)mx_hi << 32u);
	for ( uint32_t i = 0u; i <= INK2_LOGICAL_LAYERS; ++i )
		s->tap_output[i] = -1;
	return SPARK_STATUS_OK;
}

static inline SparkStatus Ink2HeadFn(void *model, SparkStageRunnerModelGeometry *g)
{
	Inkling2State *s = (Inkling2State *)model;
	g->tree_verify = 1u;
	g->head_prenormed = 1u;
	g->kv_shard = (SparkKvShard){ 1u, 0u, 1u };
	g->logit_softcap = INK2_LOGIT_SOFTCAP;
	g->logit_scale = 1.0f;
	return CudaStageHeadCheckC(INK2_TAG, &s->pack_state.pack, INK2_TP, INK2_VOCAB,
		INK2_HIDDEN, g, false, false, true);
}

static inline uint32_t Ink2RecurrentPartsFn(const void *model, CudaStageRecurrent *parts)
{
	const Inkling2State *s = (const Inkling2State *)model;
	const uint64_t kw = (uint64_t)INK2_KV_WIDTH * INK2_SCONV_STATE * sizeof(float);
	const uint64_t hw = (uint64_t)INK2_HIDDEN * INK2_SCONV_STATE * sizeof(float);
	parts[0] = (CudaStageRecurrent){ (uint8_t *)s->conv_k, kw, INK2_LOGICAL_LAYERS };
	parts[1] = (CudaStageRecurrent){ (uint8_t *)s->conv_v, kw, INK2_LOGICAL_LAYERS };
	parts[2] = (CudaStageRecurrent){ (uint8_t *)s->conv_attn, hw, INK2_LOGICAL_LAYERS };
	parts[3] = (CudaStageRecurrent){ (uint8_t *)s->conv_mlp, hw, INK2_LOGICAL_LAYERS };
	return 4u;
}

static inline uint64_t Ink2PlanFn(void *model, uint8_t *base, uint32_t lane)
{
	Inkling2State *s = (Inkling2State *)model;
	const uint64_t r = Ink2BaseC(s)->max_rows, sl = Ink2BaseC(s)->slots, H = INK2_HIDDEN;
	const uint64_t rf = r * H * 4u, rb = r * H * 2u;
	const uint64_t lrf = INK2_LOOP_PASSES > 1u ? rf : 0u, lrb = INK2_LOOP_PASSES > 1u ? rb : 0u;
	const uint64_t ckv = lane ? 0u : (uint64_t)INK2_LOGICAL_LAYERS * sl * INK2_KV_WIDTH * INK2_SCONV_STATE * 4u;
	const uint64_t ch = lane ? 0u : (uint64_t)INK2_LOGICAL_LAYERS * sl * H * INK2_SCONV_STATE * 4u;
	const uint64_t rkv = lane ? 0u : (uint64_t)INK2_LOGICAL_LAYERS * INK2_VERIFY_ROWS * INK2_KV_WIDTH * 2u;
	const uint64_t rh = lane ? 0u : (uint64_t)INK2_LOGICAL_LAYERS * INK2_VERIFY_ROWS * H * 2u;
	const uint64_t rq = r * INK2_Q_WIDTH * 2u, rk = r * INK2_KV_WIDTH * 2u;
	const uint64_t e1 = (INK2_LOCAL_EXPERTS + 1u) * 4u, rt = r * INK2_TOP_K;
	const uint64_t sz[] = {
		ckv, ckv, ch, ch, rkv, rkv, rh, rh, INK2_MAX_BLOCKS * rf, lrf, lrf, lrf, rf, rf,
		3u * rf, 4u * lrf, lrf, 2u * lrb, INK2_LOOP_PASSES > 1u ? r * INK2_GATE_RANK * 2u : 0u,
		lrb, lrb, rb, rb, rb, rq, rk, rk, rk, rk, r * INK2_LOCAL_KV_HEADS * INK2_SCONV_KERNEL * 2u,
		r * INK2_R_WIDTH * 2u, r * INK2_LOCAL_HEADS * 2u, rq, rq, rb, rb, r * INK2_EXPERTS * 2u,
		rt * 4u, rt * 4u, rt * INK2_INTER * 2u, rt * H * 2u, e1, rt * 4u, rt * 4u, e1, e1,
		8u * INK2_LOCAL_HEADS * 32u * 130u * 4u
	};
	static_assert(offsetof(Inkling2State, attn_split_buf) - offsetof(Inkling2State, conv_k) ==
		(CUDA_STAGE_ARRAY_LEN(sz) - 1u) * sizeof(void *), "ink2 plan");
	return StagePlaceSpan(s, offsetof(Inkling2State, conv_k), sz, CUDA_STAGE_ARRAY_LEN(sz), base);
}

static inline SparkStatus Ink2GlobalTensorsFn(void *model, CudaStageTensors *t)
{
	Inkling2State *s = (Inkling2State *)model;
	StageAddF32(t, "embed_norm", INK2_HIDDEN, &s->embed_norm);
	StageAddF32(t, "head_norm", INK2_HIDDEN, &s->head_norm);
	StageAddF32(t, "attn_res.output_query", INK2_HIDDEN, &s->output_query);
	if ( INK2_LOOP_LAYERS > 0u )
		StageAddF32(t, "loop.message_queries", (uint64_t)INK2_LOOP_LAYERS * 4u * INK2_HIDDEN, &s->loop_msg_queries);
	return SPARK_STATUS_OK;
}

static inline void Ink2AddCtrl(
	CudaStageTensors *t, const char *p, Inkling2CtrlWeights *c, uint64_t dn_b, uint64_t up_b)
{
	CudaStageTensorsAddScaled(t, p, ".down", "bf16", dn_b, (const void **)&c->down, 0u);
	CudaStageTensorsAddScaled(t, p, ".forget", "bf16", up_b, (const void **)&c->forget, 0u);
	CudaStageTensorsAddScaled(t, p, ".gain", "bf16", up_b, (const void **)&c->gain, 0u);
}

static inline void Ink2LayerAttnTensors(Inkling2Layer *L, uint32_t idx, CudaStageTensors *t)
{
	const bool full = Ink2IsFull(idx);
	const uint64_t H = INK2_HIDDEN, ks = (uint64_t)INK2_KV_WIDTH * INK2_SCONV_KERNEL;
	if ( idx > 0u )
		StageAddF32(t, "attn_res.attn_query", (full ? 3u : 1u) * H, &L->attn_query);
	if ( full )
	{
		StageAddF32(t, "q_input_norm", H, &L->q_input_norm);
		StageAddF32(t, "k_input_norm", H, &L->k_input_norm);
		StageAddF32(t, "v_input_norm", H, &L->v_input_norm);
		StageAddBf16(t, "attn.k_sconv_proj", (uint64_t)INK2_LOCAL_KV_HEADS * INK2_SCONV_KERNEL * H, &L->k_sconv_proj);
		StageAddBf16(t, "attn.v_sconv_proj", (uint64_t)INK2_LOCAL_KV_HEADS * INK2_SCONV_KERNEL * H, &L->v_sconv_proj);
	}
	else
		StageAddF32(t, "attn_norm", H, &L->attn_norm);
	const StageNamedSpan bf16s[] = {
		{ "attn.q_proj", (uint64_t)INK2_Q_WIDTH * H, &L->q_proj },
		{ "attn.k_proj", (uint64_t)INK2_KV_WIDTH * H, &L->k_proj },
		{ "attn.v_proj", (uint64_t)INK2_KV_WIDTH * H, &L->v_proj },
		{ "attn.r_proj", (uint64_t)INK2_R_WIDTH * H, &L->r_proj },
		{ "attn.gate_attn", (uint64_t)INK2_Q_WIDTH * H, &L->gate_attn },
		{ "attn.sink_proj", (uint64_t)INK2_LOCAL_HEADS * H, &L->sink_proj },
		{ "attn.o_proj", H * (uint64_t)INK2_Q_WIDTH, &L->o_proj }
	};
	const StageNamedSpan f32s[] = {
		{ "attn_res.mlp_query", H, &L->mlp_query }, { "mlp_norm", H, &L->mlp_norm },
		{ "attn.q_clip_scale", INK2_Q_WIDTH, &L->q_clip_scale },
		{ "attn.rel_clip_scale", INK2_R_WIDTH, &L->rel_clip_scale },
		{ "attn.rel_proj_t", (uint64_t)INK2_REL_EXTENT * INK2_D_REL, &L->rel_proj_t },
		{ full ? "attn.k_sconv_static" : "attn.k_sconv", ks, &L->k_sconv },
		{ full ? "attn.v_sconv_static" : "attn.v_sconv", ks, &L->v_sconv },
		{ "attn_sconv", H * INK2_SCONV_KERNEL, &L->attn_sconv },
		{ "mlp_sconv", H * INK2_SCONV_KERNEL, &L->mlp_sconv }
	};
	StageAddBf16Table(t, bf16s, CUDA_STAGE_ARRAY_LEN(bf16s));
	StageAddF32Table(t, f32s, CUDA_STAGE_ARRAY_LEN(f32s));
}

static inline SparkStatus Ink2LayerTensorsFn(void *model, uint32_t idx, CudaStageTensors *t)
{
	Inkling2State *s = (Inkling2State *)model;
	Inkling2Layer *L = &s->layers[idx];
	const uint64_t H = INK2_HIDDEN, le = INK2_LOCAL_EXPERTS, mi = INK2_INTER;
	Ink2LayerAttnTensors(L, idx, t);
#if INK2_LOOP_LAYERS > 0u
	if ( idx >= INK2_LOOP_START && idx < INK2_LOOP_END )
	{
		const uint64_t dn_b = (uint64_t)INK2_GATE_RANK * 4u * H, up_b = H * (uint64_t)INK2_GATE_RANK * 2u;
		Ink2AddCtrl(t, "ctrl.q", &L->ctrl_q, dn_b, up_b);
		Ink2AddCtrl(t, "ctrl.k", &L->ctrl_k, dn_b, up_b);
		Ink2AddCtrl(t, "ctrl.v", &L->ctrl_v, dn_b, up_b);
		Ink2AddCtrl(t, "ctrl.mlp", &L->ctrl_mlp, dn_b, up_b);
	}
#endif
	StageAddBf16(t, "mlp.gate.weight", (uint64_t)INK2_EXPERTS * H, &L->gate_weight);
	StageAddF32(t, "mlp.gate.bias", INK2_EXPERTS, &L->gate_bias);
	L->is_mxfp8 = ((s->mxfp8_layer_mask >> idx) & 1ull) != 0ull ? 1u : 0u;
	const uint64_t w13 = le * mi * (L->is_mxfp8 ? H : H / 2u);
	const uint64_t s13 = L->is_mxfp8 ? le * mi * (H / 32u) : le * (4u + mi * (H / 16u));
	const uint64_t w2 = le * H * (L->is_mxfp8 ? mi : mi / 2u);
	const uint64_t s2 = L->is_mxfp8 ? le * H * (mi / 32u) : le * (4u + H * (mi / 16u));
#define INK2_U8(nm, sz, fp) \
	CudaStageTensorsAdd(t, (nm), "u8", (sz), (const void **)&(fp), 0u)
	INK2_U8("mlp.w1", w13, L->moe_w1);
	INK2_U8("mlp.w1_scale", s13, L->moe_w1_scale);
	INK2_U8("mlp.w3", w13, L->moe_w3);
	INK2_U8("mlp.w3_scale", s13, L->moe_w3_scale);
	INK2_U8("mlp.w2", w2, L->moe_w2);
	INK2_U8("mlp.w2_scale", s2, L->moe_w2_scale);
#undef INK2_U8
	return SPARK_STATUS_OK;
}

static inline uint32_t Ink2ReportFieldsFn(const void *model, CudaStageReportField *fields)
{
	const Inkling2State *s = (const Inkling2State *)model;
	return CudaStageStandardReport(Ink2BaseC(s), fields, INK2_INTER, s->expert_first);
}

static const CudaStageKvViewDesc kInk2Kv[] = {
	{ 0u, INK2_LOGICAL_LAYERS, 0u, INK2_PAGE_SLOTS, INK2_KV_PAGE_BYTES,
		INK2_KV_SLOT_BYTES, 0u, offsetof(Inkling2State, kv_views), 0 }
};

static const SparkGpuStageSpec kInk2Spec = {
	INK2_TAG, INK2_REPORT_TAG, 0, INK2_TP, INK2_HIDDEN, INK2_VOCAB, INK2_LAYERS, INK2_EPSILON,
	SPARK_NAMED_PACK_ALIGNMENT, 0u, 1u, (uint32_t)sizeof(Inkling2State),
	SPARK_STATUS_UNSUPPORTED, kInk2Kv, (uint32_t)CUDA_STAGE_ARRAY_LEN(kInk2Kv),
	Ink2Accepts, 0, Ink2ConfigFn, 0, Ink2PlanFn, Ink2HeadFn, Ink2GlobalTensorsFn, Ink2LayerTensorsFn,
	0, 0, 0, 0, 0, Ink2RecurrentPartsFn, Ink2ReportFieldsFn, 0, 0, 0, 0, 0
};

static inline SparkStatus Ink2Open(
	const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom)
{
	return SparkGpuStageOpen(&kInk2Spec, req, model, geom);
}

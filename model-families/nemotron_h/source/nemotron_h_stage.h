#pragma once

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/launch.h"
#include "sparkpipe/spark_weight_codec.h"
#include "inference/kernels/kv_shard.h"
#include "inference/runner/stage_model_gpu.h"
#include "sparkpipe/spark_gpu.h"
#include "sparkpipe/spark_nemotron_h_stage_model.h"
#include "skl2_nemotron_h_embedded.h"

#define NEM_TP SPARK_NEMOTRON_H_STAGE_TP_DEGREE
#define NEM_MAX_LAYERS 192u
#define NEM_MAX_ATTN_LAYERS 64u
#define NEM_MAX_MAMBA_LAYERS 128u
#define NEM_MAX_MTP_SUBLAYERS 16u
#define NEM_MAX_MTP_DEPTH SPARK_NEMOTRON_H_STAGE_MAX_MTP_LAYERS
#define NEM_HEAD_DIM SPARK_NEMOTRON_H_STAGE_HEAD_DIM
#define NEM_PAGE_SLOTS SPARK_NEMOTRON_H_STAGE_PAGE_SLOTS
#define NEM_VERIFY_ROWS 256u
#define NEM_SNAP_COUNT 8u
#define NEM_MTP_KV_WINDOW 512u
#define NEM_TAG "sparkpipe_nemotron_h"
#define NEM_NAME "nemotron-h"
#define NEM_REPORT_TAG "NEMOTRON_H-STATE"

#define NEM_BLK_MAMBA 0u
#define NEM_BLK_ATTN 1u
#define NEM_BLK_MLP 2u
#define NEM_BLK_MOE 3u

#define NEM_CODEC_BF16 0u
#define NEM_CODEC_FP8_TENSOR 1u
#define NEM_CODEC_NVFP4 2u

typedef struct NemLinear {
	const void *weight;
	const void *scale;
	uint32_t codec;
} NemLinear;

typedef struct NemConfig {
	uint32_t hidden, layers, vocab, local_vocab;
	uint32_t mamba_layers, attn_layers, moe_layers, mlp_layers;
	uint32_t mamba_num_heads, local_mamba_heads, mamba_head_dim, ssm_state_size, n_groups, local_groups, conv_kernel;
	uint32_t local_d_inner, local_conv_dim, local_proj_dim, full_group_size;
	uint32_t num_attn_heads, local_q_heads, num_kv_heads, local_kv_heads, head_dim;
	uint32_t q_width, kv_width, use_rope, rotary_dim;
	uint32_t dense_inter, local_dense_inter;
	uint32_t moe_latent_size, expert_dim, moe_inter, share_inter, local_share_inter;
	uint32_t n_routed_experts, local_experts, top_k, n_group, topk_group, norm_topk_prob;
	uint32_t mtp_layers, mtp_sublayers, mtp_use_repeated, mtp_phys_sublayers;
	float eps, rope_theta, route_scale, dt_min, dt_max, qk_scale;
	uint8_t block_type[NEM_MAX_LAYERS];
	uint8_t mtp_block_type[NEM_MAX_MTP_SUBLAYERS];
} NemConfig;

typedef struct NemLayer {
	uint32_t block_type, type_index;
	const uint16_t *norm;
	NemLinear in_proj, out_proj;
	const uint16_t *conv_w, *conv_b, *mamba_norm;
	const float *a_log, *d_skip, *dt_bias;
	NemLinear q_proj, k_proj, v_proj, o_proj;
	NemLinear mlp_up, mlp_down;
	NemLinear moe_gate, fc1_latent, fc2_latent, share_up, share_down;
	const float *router_bias;
	const uint8_t *moe_up_w, *moe_up_s, *moe_down_w, *moe_down_s;
	uint32_t moe_codec, has_latent;
} NemLayer;

typedef struct NemMtpSub {
	uint32_t has_fusion, has_final_norm, attn_slot;
	const uint16_t *enorm, *hnorm, *final_norm;
	NemLinear eh_proj;
	NemLayer blk;
} NemMtpSub;

typedef struct NemState {
	CudaStagePackState pack_state;
	NemConfig cfg;
	uint32_t kv_slot_bytes, kv_page_bytes, rope_uploaded, mtp_anchor_rows;
	uint32_t mtp_attn_count;
	const uint16_t *embed_tokens, *norm_f;
	NemLinear lm_head;
	NemLayer layers[NEM_MAX_LAYERS];
	NemMtpSub mtp[NEM_MAX_MTP_DEPTH * NEM_MAX_MTP_SUBLAYERS];
	LmKvShardView kv_views[NEM_MAX_ATTN_LAYERS];
	float h_inv_freq[NEM_HEAD_DIM / 2u];
	float *inv_freq;
	uint16_t *conv_state, *conv_snapshots, *replay_proj;
	float *ssm_state, *ssm_snapshots, *mamba_y_f32, *mamba_sq_local, *mamba_sq_all;
	uint16_t *hidden_bf16, *norm_bf16, *proj_bf16, *mamba_proj_bf16, *mamba_xbc_bf16, *mamba_ng_bf16;
	uint16_t *q_bf16, *k_bf16, *v_bf16, *attn_out_bf16;
	uint16_t *dense_act_bf16, *share_act_bf16, *share_out_bf16, *latent_in_bf16, *latent_out_bf16, *moe_inter_bf16;
	float *router_logits_f32, *route_wt, *mtp_logits_f32, *mtp_val_f32;
	uint32_t *route_idx;
	uint16_t *mtp_anchor_bf16, *mtp_h_bf16, *mtp_emb_bf16, *mtp_eh_bf16, *mtp_kv_pool;
	uint32_t *mtp_kv_pt, *mtp_tok_u32, *mtp_seq_u32, *mtp_pos_u32, *mtp_ctx_u32;
	LmKvShardView mtp_kv_views[NEM_MAX_MTP_DEPTH * NEM_MAX_MTP_SUBLAYERS];
	uint32_t mtp_pt_uploaded, h_mtp_seq, h_mtp_tok, h_mtp_pos, h_mtp_ctx;
} NemState;

typedef struct NemFrame { const SparkStageRunnerStep *step; } NemFrame;

static inline const CudaStageState *NemBaseC(const NemState *s) { return &s->pack_state.base; }

static inline float NemBitsToF32(uint32_t bits)
{
	float v = 0.0f;
	memcpy(&v, &bits, sizeof(v));
	return v;
}

static inline uint32_t NemReadU32Opt(const SparkNamedPack *pack, const char *key, uint32_t def_val)
{
	uint32_t v = def_val;
	(void)SparkNamedPackConfigU32(pack, key, &v);
	return v;
}

static inline float NemReadF32BitsOpt(const SparkNamedPack *pack, const char *key, float def_val)
{
	uint32_t bits = 0u;
	if ( SparkNamedPackConfigU32(pack, key, &bits) == SPARK_STATUS_OK ) return NemBitsToF32(bits);
	return def_val;
}

static inline SparkStatus NemMaybeAllReduce(const CudaStageState *b, uint16_t *buf, uint32_t rows, SparkGpuStream stream)
{
	if ( NEM_TP <= 1u ) return SPARK_STATUS_OK;
	return CudaStageAllReduceSum(b, stream, buf, rows);
}

static inline SparkStatus NemRunLinear(const NemLinear *w, const uint16_t *src, uint16_t *dst_bf16, float *dst_f32,
	uint32_t rows, uint32_t K, uint32_t N, uint32_t sms, SparkGpuStream stream)
{
	if ( w->codec == NEM_CODEC_BF16 )
	{
		return LmLinearDispatchC(LM_FMT_BF16, w->weight, LmScaleTensorNone(), src, dst_bf16, dst_f32, rows, K, N, rows > 8u, 0u, sms, stream) == LM_LAUNCH_OK
			? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	const uint32_t gy = (N + 15u) / 16u;
	if ( w->codec == NEM_CODEC_FP8_TENSOR )
	{
		const SparkGpuError e = dst_f32 != 0
			? NemotronHSkl2_nem_fp8_tensor_linear_f32_256(rows, gy, 1u, 0u, 1u, stream, w->weight, w->scale, src, dst_f32, rows, K, N)
			: NemotronHSkl2_nem_fp8_tensor_linear_256(rows, gy, 1u, 0u, 1u, stream, w->weight, w->scale, src, dst_bf16, rows, K, N);
		return e == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	if ( dst_bf16 == 0 ) SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	return NemotronHSkl2_nem_nvfp4_linear_256(rows, gy, 1u, 0u, 1u, stream, w->weight, w->scale, src, dst_bf16, rows, K, N) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus NemBindLinear(const SparkNamedPack *pack, SparkWeightdLazyPack *lp, const char *prefix,
	const char *name, uint32_t out_dim, uint32_t in_dim, NemLinear *out)
{
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES], skey[128];
	SparkNamedPackEntry entry;
	snprintf(key, sizeof(key), "%s%s", prefix, name);
	if ( SparkNamedPackEntryLoad(pack, key, &entry) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	memset(out, 0, sizeof(*out));
	if ( strcmp(entry.kind, "bf16") == 0 )
	{
		out->codec = NEM_CODEC_BF16;
		return SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "bf16", (uint64_t)out_dim * in_dim * sizeof(uint16_t), &out->weight);
	}
	snprintf(skey, sizeof(skey), "%s.scale", key);
	if ( strcmp(entry.kind, "fp8_e4m3") == 0 )
	{
		out->codec = NEM_CODEC_FP8_TENSOR;
		if ( SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "fp8_e4m3", (uint64_t)out_dim * in_dim, &out->weight) != SPARK_STATUS_OK ||
			SparkNamedPackBindSized(pack, lp, NEM_TAG, skey, "f32", sizeof(float), &out->scale) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( strcmp(entry.kind, "nvfp4") == 0 )
	{
		const uint64_t w_bytes = (uint64_t)out_dim * (in_dim / 2u);
		const uint64_t s_bytes = sizeof(float) + (uint64_t)out_dim * (in_dim / 16u);
		out->codec = NEM_CODEC_NVFP4;
		if ( SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "nvfp4", w_bytes, &out->weight) != SPARK_STATUS_OK ||
			SparkNamedPackBindSized(pack, lp, NEM_TAG, skey, "u8", s_bytes, &out->scale) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		return SPARK_STATUS_OK;
	}
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static inline SparkStatus NemBindMoeExperts(const SparkNamedPack *pack, SparkWeightdLazyPack *lp, const char *prefix,
	const NemConfig *c, NemLayer *L)
{
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES], dkey[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	char uskey[SPARK_NAMED_PACK_MAX_NAME_BYTES], dskey[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry entry;
	const uint64_t loc = c->local_experts, dim = c->expert_dim, inter = c->moe_inter;
	snprintf(key, sizeof(key), "%smoe.up", prefix);
	snprintf(dkey, sizeof(dkey), "%smoe.down", prefix);
	snprintf(uskey, sizeof(uskey), "%smoe.up.scale", prefix);
	snprintf(dskey, sizeof(dskey), "%smoe.down.scale", prefix);
	if ( SparkNamedPackEntryLoad(pack, key, &entry) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( strcmp(entry.kind, "bf16") == 0 )
	{
		L->moe_codec = NEM_CODEC_BF16;
		if ( SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "bf16", loc * inter * dim * sizeof(uint16_t), (const void **)&L->moe_up_w) != SPARK_STATUS_OK ||
			SparkNamedPackBindSized(pack, lp, NEM_TAG, dkey, "bf16", loc * dim * inter * sizeof(uint16_t), (const void **)&L->moe_down_w) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( strcmp(entry.kind, "fp8_e4m3") == 0 )
	{
		L->moe_codec = NEM_CODEC_FP8_TENSOR;
		if ( SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "fp8_e4m3", loc * inter * dim, (const void **)&L->moe_up_w) != SPARK_STATUS_OK ||
			SparkNamedPackBindSized(pack, lp, NEM_TAG, uskey, "f32", loc * sizeof(float), (const void **)&L->moe_up_s) != SPARK_STATUS_OK ||
			SparkNamedPackBindSized(pack, lp, NEM_TAG, dkey, "fp8_e4m3", loc * dim * inter, (const void **)&L->moe_down_w) != SPARK_STATUS_OK ||
			SparkNamedPackBindSized(pack, lp, NEM_TAG, dskey, "f32", loc * sizeof(float), (const void **)&L->moe_down_s) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		return SPARK_STATUS_OK;
	}
	if ( strcmp(entry.kind, "nvfp4") == 0 )
	{
		L->moe_codec = NEM_CODEC_NVFP4;
		if ( SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "nvfp4", loc * inter * (dim / 2u), (const void **)&L->moe_up_w) != SPARK_STATUS_OK ||
			SparkNamedPackBindSized(pack, lp, NEM_TAG, uskey, "u8", loc * sizeof(float) + loc * inter * (dim / 16u), (const void **)&L->moe_up_s) != SPARK_STATUS_OK ||
			SparkNamedPackBindSized(pack, lp, NEM_TAG, dkey, "nvfp4", loc * dim * (inter / 2u), (const void **)&L->moe_down_w) != SPARK_STATUS_OK ||
			SparkNamedPackBindSized(pack, lp, NEM_TAG, dskey, "u8", loc * sizeof(float) + loc * dim * (inter / 16u), (const void **)&L->moe_down_s) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		return SPARK_STATUS_OK;
	}
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

static inline SparkStatus NemBindBlock(const SparkNamedPack *pack, SparkWeightdLazyPack *lp, const NemConfig *c,
	const char *prefix, uint32_t btype, uint32_t type_idx, NemLayer *L)
{
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry entry;
	const uint64_t H = c->hidden, b2 = sizeof(uint16_t), b4 = sizeof(float);
	L->block_type = btype;
	L->type_index = type_idx;
	snprintf(key, sizeof(key), "%snorm", prefix);
	if ( SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "bf16", H * b2, (const void **)&L->norm) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( btype == NEM_BLK_MAMBA )
	{
		if ( NemBindLinear(pack, lp, prefix, "mamba.in_proj", c->local_proj_dim, c->hidden, &L->in_proj) != SPARK_STATUS_OK ||
			NemBindLinear(pack, lp, prefix, "mamba.out_proj", c->hidden, c->local_d_inner, &L->out_proj) != SPARK_STATUS_OK )
			return SPARK_STATUS_PARSE_ERROR;
		snprintf(key, sizeof(key), "%smamba.conv_w", prefix);
		if ( SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "bf16", (uint64_t)c->local_conv_dim * c->conv_kernel * b2, (const void **)&L->conv_w) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		snprintf(key, sizeof(key), "%smamba.conv_b", prefix);
		if ( SparkNamedPackEntryLoad(pack, key, &entry) == SPARK_STATUS_OK &&
			SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "bf16", (uint64_t)c->local_conv_dim * b2, (const void **)&L->conv_b) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		snprintf(key, sizeof(key), "%smamba.a_log", prefix);
		if ( SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "f32", (uint64_t)c->local_mamba_heads * b4, (const void **)&L->a_log) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		snprintf(key, sizeof(key), "%smamba.d", prefix);
		if ( SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "f32", (uint64_t)c->local_mamba_heads * b4, (const void **)&L->d_skip) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		snprintf(key, sizeof(key), "%smamba.dt_bias", prefix);
		if ( SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "f32", (uint64_t)c->local_mamba_heads * b4, (const void **)&L->dt_bias) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		snprintf(key, sizeof(key), "%smamba.norm", prefix);
		return SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "bf16", (uint64_t)c->local_d_inner * b2, (const void **)&L->mamba_norm);
	}
	if ( btype == NEM_BLK_ATTN )
	{
		if ( NemBindLinear(pack, lp, prefix, "attn.q_proj", c->q_width, c->hidden, &L->q_proj) != SPARK_STATUS_OK ||
			NemBindLinear(pack, lp, prefix, "attn.k_proj", c->kv_width, c->hidden, &L->k_proj) != SPARK_STATUS_OK ||
			NemBindLinear(pack, lp, prefix, "attn.v_proj", c->kv_width, c->hidden, &L->v_proj) != SPARK_STATUS_OK ||
			NemBindLinear(pack, lp, prefix, "attn.o_proj", c->hidden, c->q_width, &L->o_proj) != SPARK_STATUS_OK )
			return SPARK_STATUS_PARSE_ERROR;
		return SPARK_STATUS_OK;
	}
	if ( btype == NEM_BLK_MLP )
	{
		if ( NemBindLinear(pack, lp, prefix, "mlp.up_proj", c->local_dense_inter, c->hidden, &L->mlp_up) != SPARK_STATUS_OK ||
			NemBindLinear(pack, lp, prefix, "mlp.down_proj", c->hidden, c->local_dense_inter, &L->mlp_down) != SPARK_STATUS_OK )
			return SPARK_STATUS_PARSE_ERROR;
		return SPARK_STATUS_OK;
	}
	if ( NemBindLinear(pack, lp, prefix, "moe.gate", c->n_routed_experts, c->hidden, &L->moe_gate) != SPARK_STATUS_OK )
		return SPARK_STATUS_PARSE_ERROR;
	snprintf(key, sizeof(key), "%smoe.router_bias", prefix);
	if ( SparkNamedPackEntryLoad(pack, key, &entry) == SPARK_STATUS_OK &&
		SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "f32", (uint64_t)c->n_routed_experts * b4, (const void **)&L->router_bias) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	L->has_latent = c->moe_latent_size != 0u ? 1u : 0u;
	if ( L->has_latent != 0u &&
		(NemBindLinear(pack, lp, prefix, "moe.fc1_latent", c->moe_latent_size, c->hidden, &L->fc1_latent) != SPARK_STATUS_OK ||
		NemBindLinear(pack, lp, prefix, "moe.fc2_latent", c->hidden, c->moe_latent_size, &L->fc2_latent) != SPARK_STATUS_OK) )
		return SPARK_STATUS_PARSE_ERROR;
	if ( c->share_inter != 0u &&
		(NemBindLinear(pack, lp, prefix, "share.up_proj", c->local_share_inter, c->hidden, &L->share_up) != SPARK_STATUS_OK ||
		NemBindLinear(pack, lp, prefix, "share.down_proj", c->hidden, c->local_share_inter, &L->share_down) != SPARK_STATUS_OK) )
		return SPARK_STATUS_PARSE_ERROR;
	return NemBindMoeExperts(pack, lp, prefix, c, L);
}

static inline SparkStatus NemRunMamba(NemState *s, const NemLayer *L, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	const uint32_t rows = step->rows, seqs = step->sequences, sms = step->multiprocessors;
	const uint32_t m_idx = L->type_index;
	const uint64_t c_stride = (uint64_t)b->slots * c->local_conv_dim * c->conv_kernel;
	const uint64_t s_stride = (uint64_t)b->slots * c->local_mamba_heads * c->mamba_head_dim * c->ssm_state_size;
	uint16_t *c_st = s->conv_state + (uint64_t)m_idx * c_stride;
	float *s_st = s->ssm_state + (uint64_t)m_idx * s_stride;
	const uint32_t *sl = step->tree != 0u ? step->state_loads : 0;
	const uint32_t *ss = step->tree != 0u ? step->state_saves : 0;
	uint16_t *csnap = step->tree != 0u ? s->conv_snapshots : 0;
	float *ssnap = step->tree != 0u ? s->ssm_snapshots : 0;
	if ( NemRunLinear(&L->in_proj, s->norm_bf16, s->mamba_proj_bf16, 0, rows, c->hidden, c->local_proj_dim, sms, stream) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( step->commit == 0u && rows <= NEM_VERIFY_ROWS && s->replay_proj != 0 )
	{
		const uint64_t rep_off = (uint64_t)m_idx * NEM_VERIFY_ROWS * c->local_proj_dim;
		const uint64_t rep_bytes = (uint64_t)rows * c->local_proj_dim * sizeof(uint16_t);
		if ( SparkGpuMemcpyAsync(s->replay_proj + rep_off, s->mamba_proj_bf16, (size_t)rep_bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( NemotronHSkl2_nem_mamba_conv1d_step((c->local_conv_dim + 255u) / 256u, seqs, 1u, 0u, 1u, stream,
			s->mamba_proj_bf16, L->conv_w, L->conv_b, c_st, s->mamba_xbc_bf16,
			step->sequence_of_row, step->sequence_row_begin, step->sequence_row_indices, (const uint32_t *)0,
			sl, ss, csnap, seqs, c->local_conv_dim, c->local_proj_dim, c->local_d_inner, step->commit) != SPARK_GPU_SUCCESS ||
		NemotronHSkl2_nem_mamba_ssm_scan(c->local_mamba_heads, seqs, 1u, 0u, 1u, stream,
			s->mamba_xbc_bf16, s->mamba_proj_bf16, L->a_log, L->d_skip, L->dt_bias, s_st, s->mamba_y_f32,
			step->sequence_of_row, step->sequence_row_begin, step->sequence_row_indices, (const uint32_t *)0,
			sl, ss, ssnap, seqs, c->local_mamba_heads, c->mamba_head_dim, c->ssm_state_size,
			c->local_groups, c->local_conv_dim, c->local_proj_dim, c->local_d_inner + c->local_conv_dim,
			step->commit, c->dt_min, c->dt_max) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( NEM_TP <= c->n_groups )
	{
		if ( NemotronHSkl2_nem_mamba_norm_gated_256(rows, c->local_groups, 1u, 0u, 1u, stream,
				s->mamba_y_f32, s->mamba_proj_bf16, L->mamba_norm, s->mamba_ng_bf16,
				rows, c->local_d_inner, c->local_proj_dim, c->local_groups, c->eps) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	else
	{
		const uint32_t rep_grp = NEM_TP / c->n_groups;
		const uint32_t g_begin = (b->tp_rank / rep_grp) * rep_grp;
		if ( NemotronHSkl2_nem_mamba_norm_gated_sq_256(rows, 1u, 1u, 0u, 1u, stream,
				s->mamba_y_f32, s->mamba_proj_bf16, s->mamba_y_f32, s->mamba_sq_local,
				rows, c->local_d_inner, c->local_proj_dim) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( CudaStageRoundNoWire(b, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, rows, 8u, s->mamba_sq_local, s->mamba_sq_all) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( NemotronHSkl2_nem_mamba_norm_gated_apply_256(rows, 1u, 1u, 0u, 1u, stream,
				s->mamba_y_f32, s->mamba_sq_all, L->mamba_norm, s->mamba_ng_bf16,
				rows, c->local_d_inner, c->full_group_size, g_begin, rep_grp, c->eps) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( NemRunLinear(&L->out_proj, s->mamba_ng_bf16, s->proj_bf16, 0, rows, c->local_d_inner, c->hidden, sms, stream) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return NemMaybeAllReduce(b, s->proj_bf16, rows, stream);
}

static inline SparkStatus NemRunAttn(NemState *s, const NemLayer *L, const LmKvShardView *kv_view,
	const uint32_t *seq_of_row, const uint32_t *ctx_len, const uint32_t *rope_pos, const uint32_t *store_pos,
	const uint32_t *fork_pos, const uint32_t *slot_off, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const NemConfig *c = &s->cfg;
	if ( NemRunLinear(&L->q_proj, s->norm_bf16, s->q_bf16, 0, rows, c->hidden, c->q_width, sms, stream) != SPARK_STATUS_OK ||
		NemRunLinear(&L->k_proj, s->norm_bf16, s->k_bf16, 0, rows, c->hidden, c->kv_width, sms, stream) != SPARK_STATUS_OK ||
		NemRunLinear(&L->v_proj, s->norm_bf16, s->v_bf16, 0, rows, c->hidden, c->kv_width, sms, stream) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( NemotronHSkl2_nem_gqa_store_kv_128(rows, c->local_q_heads + c->local_kv_heads, 1u, 0u, 1u, stream,
			kv_view, s->q_bf16, s->k_bf16, s->v_bf16, s->inv_freq, seq_of_row, rope_pos, store_pos,
			rows, c->local_q_heads, c->local_kv_heads, c->rotary_dim, c->use_rope, NEM_PAGE_SLOTS) != SPARK_GPU_SUCCESS ||
		NemotronHSkl2_nem_gqa_attend_128(rows, c->local_q_heads, 1u, 0u, 1u, stream,
			kv_view, s->q_bf16, seq_of_row, ctx_len, rope_pos, fork_pos, slot_off, s->attn_out_bf16,
			rows, c->local_q_heads, c->local_kv_heads, NEM_PAGE_SLOTS, c->qk_scale) != SPARK_GPU_SUCCESS ||
		NemRunLinear(&L->o_proj, s->attn_out_bf16, s->proj_bf16, 0, rows, c->q_width, c->hidden, sms, stream) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return NemMaybeAllReduce(NemBaseC(s), s->proj_bf16, rows, stream);
}

static inline SparkStatus NemRunDenseMlp(NemState *s, const NemLayer *L, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const NemConfig *c = &s->cfg;
	const uint32_t elems = rows * c->local_dense_inter;
	if ( NemRunLinear(&L->mlp_up, s->norm_bf16, s->dense_act_bf16, 0, rows, c->hidden, c->local_dense_inter, sms, stream) != SPARK_STATUS_OK ||
		NemotronHSkl2_nem_relu2_256((elems + 255u) / 256u, 1u, 1u, 0u, 1u, stream, s->dense_act_bf16, s->dense_act_bf16, elems) != SPARK_GPU_SUCCESS ||
		NemRunLinear(&L->mlp_down, s->dense_act_bf16, s->proj_bf16, 0, rows, c->local_dense_inter, c->hidden, sms, stream) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return NemMaybeAllReduce(NemBaseC(s), s->proj_bf16, rows, stream);
}

static inline SparkGpuError NemLaunchMoeExperts(const NemLayer *L, const NemConfig *c, const uint16_t *exp_in,
	uint16_t *inter_buf, const uint32_t *r_idx, const float *r_wt, uint16_t *exp_out, uint32_t rows, SparkGpuStream stream)
{
	const uint32_t gy_up = (c->moe_inter + 15u) / 16u, gy_dn = (c->expert_dim + 15u) / 16u;
	if ( L->moe_codec == NEM_CODEC_BF16 )
	{
		const SparkGpuError e = NemotronHSkl2_nem_moe_relu2_up_bf16(rows * c->top_k, gy_up, 1u, 0u, 1u, stream, L->moe_up_w, exp_in, r_idx, inter_buf, rows, c->local_experts, c->top_k, c->expert_dim, c->moe_inter);
		return e != SPARK_GPU_SUCCESS ? e : NemotronHSkl2_nem_moe_relu2_bf16(rows, gy_dn, 1u, 0u, 1u, stream, L->moe_down_w, inter_buf, r_idx, r_wt, exp_out, rows, c->local_experts, c->top_k, c->expert_dim, c->moe_inter);
	}
	if ( L->moe_codec == NEM_CODEC_FP8_TENSOR )
	{
		const SparkGpuError e = NemotronHSkl2_nem_moe_relu2_up_fp8(rows * c->top_k, gy_up, 1u, 0u, 1u, stream, L->moe_up_w, L->moe_up_s, exp_in, r_idx, inter_buf, rows, c->local_experts, c->top_k, c->expert_dim, c->moe_inter);
		return e != SPARK_GPU_SUCCESS ? e : NemotronHSkl2_nem_moe_relu2_fp8(rows, gy_dn, 1u, 0u, 1u, stream, L->moe_down_w, L->moe_down_s, inter_buf, r_idx, r_wt, exp_out, rows, c->local_experts, c->top_k, c->expert_dim, c->moe_inter);
	}
	const SparkGpuError e = NemotronHSkl2_nem_moe_relu2_up_nvfp4(rows * c->top_k, gy_up, 1u, 0u, 1u, stream, L->moe_up_w, L->moe_up_s, exp_in, r_idx, inter_buf, rows, c->local_experts, c->top_k, c->expert_dim, c->moe_inter);
	return e != SPARK_GPU_SUCCESS ? e : NemotronHSkl2_nem_moe_relu2_nvfp4(rows, gy_dn, 1u, 0u, 1u, stream, L->moe_down_w, L->moe_down_s, inter_buf, r_idx, r_wt, exp_out, rows, c->local_experts, c->top_k, c->expert_dim, c->moe_inter);
}

static inline SparkStatus NemRunMoe(NemState *s, const NemLayer *L, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	const uint32_t first_e = b->tp_rank * c->local_experts;
	if ( NemRunLinear(&L->moe_gate, s->norm_bf16, 0, s->router_logits_f32, rows, c->hidden, c->n_routed_experts, sms, stream) != SPARK_STATUS_OK ||
		NemotronHSkl2_nem_moe_sigmoid_group_topk_256(rows, 1u, 1u, 0u, 1u, stream, s->router_logits_f32, L->router_bias, s->route_idx, s->route_wt, rows, c->n_routed_experts, c->top_k, c->n_group, c->topk_group, c->norm_topk_prob, c->route_scale, first_e, c->local_experts) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const uint16_t *exp_in = s->norm_bf16;
	uint16_t *exp_out = L->has_latent != 0u ? s->latent_out_bf16 : s->proj_bf16;
	if ( L->has_latent != 0u )
	{
		if ( NemRunLinear(&L->fc1_latent, s->norm_bf16, s->latent_in_bf16, 0, rows, c->hidden, c->moe_latent_size, sms, stream) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		exp_in = s->latent_in_bf16;
	}
	if ( NemLaunchMoeExperts(L, c, exp_in, s->moe_inter_bf16, s->route_idx, s->route_wt, exp_out, rows, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( L->has_latent != 0u && NemRunLinear(&L->fc2_latent, s->latent_out_bf16, s->proj_bf16, 0, rows, c->moe_latent_size, c->hidden, sms, stream) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( c->share_inter != 0u )
	{
		const uint32_t sh_elems = rows * c->local_share_inter, h_elems = rows * c->hidden;
		if ( NemRunLinear(&L->share_up, s->norm_bf16, s->share_act_bf16, 0, rows, c->hidden, c->local_share_inter, sms, stream) != SPARK_STATUS_OK ||
			NemotronHSkl2_nem_relu2_256((sh_elems + 255u) / 256u, 1u, 1u, 0u, 1u, stream, s->share_act_bf16, s->share_act_bf16, sh_elems) != SPARK_GPU_SUCCESS ||
			NemRunLinear(&L->share_down, s->share_act_bf16, s->share_out_bf16, 0, rows, c->local_share_inter, c->hidden, sms, stream) != SPARK_STATUS_OK ||
			NemotronHSkl2_nem_add_bf16_256((h_elems + 255u) / 256u, 1u, 1u, 0u, 1u, stream, s->proj_bf16, s->share_out_bf16, h_elems) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return NemMaybeAllReduce(b, s->proj_bf16, rows, stream);
}

static inline SparkStatus NemStepBegin(void *model, const SparkStageRunnerStep *step, void *frame_ptr, void *stream_ptr)
{
	NemState *s = (NemState *)model;
	NemFrame *f = (NemFrame *)frame_ptr;
	const CudaStageState *b = NemBaseC(s);
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !s || !step || !step->hidden_bf16 || !step->positions || !step->context_length || !step->sequence_of_row ||
		step->rows == 0u || step->rows > b->max_rows || step->sequences == 0u || step->sequences > b->slots ||
		(s->cfg.attn_layers > 0u && b->kv_attached == 0u) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( CudaStageCheckTreeBeginC(step, s->cfg.mamba_layers > 0u, s->ssm_snapshots) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	if ( s->cfg.use_rope != 0u && s->rope_uploaded == 0u )
	{
		if ( SparkGpuMemcpyAsync(s->inv_freq, s->h_inv_freq, (size_t)(s->cfg.rotary_dim / 2u) * sizeof(float), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		s->rope_uploaded = 1u;
	}
	f->step = step;
	const uint64_t h_bytes = (uint64_t)step->rows * s->cfg.hidden * sizeof(uint16_t);
	if ( SparkGpuMemcpyAsync(s->hidden_bf16, step->hidden_bf16, (size_t)h_bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemStepLayer(void *model, void *frame_ptr, uint32_t layer, void *stream_ptr)
{
	NemState *s = (NemState *)model;
	const SparkStageRunnerStep *step = ((NemFrame *)frame_ptr)->step;
	const NemLayer *L = &s->layers[layer];
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	const uint32_t rows = step->rows, H = s->cfg.hidden, elems = rows * H;
	if ( NemotronHSkl2_nem_rmsnorm_256(rows, 1u, 1u, 0u, 1u, stream, s->hidden_bf16, L->norm, s->norm_bf16, rows, H, s->cfg.eps) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	SparkStatus st = SPARK_STATUS_OK;
	if ( L->block_type == NEM_BLK_MAMBA ) st = NemRunMamba(s, L, step, stream);
	else if ( L->block_type == NEM_BLK_ATTN )
	{
		const uint32_t *spos = step->tree != 0u ? step->slots : step->positions;
		const uint32_t *fpos = step->tree != 0u ? step->fork_positions : 0;
		const uint32_t *soff = step->tree != 0u ? step->slot_offsets : 0;
		st = NemRunAttn(s, L, &s->kv_views[L->type_index], step->sequence_of_row, step->context_length, step->positions, spos, fpos, soff, rows, step->multiprocessors, stream);
	}
	else if ( L->block_type == NEM_BLK_MLP ) st = NemRunDenseMlp(s, L, rows, step->multiprocessors, stream);
	else st = NemRunMoe(s, L, rows, step->multiprocessors, stream);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( NemotronHSkl2_nem_add_bf16_256((elems + 255u) / 256u, 1u, 1u, 0u, 1u, stream, s->hidden_bf16, s->proj_bf16, elems) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemStepEnd(void *model, void *frame_ptr, SparkStatus status, void *stream_ptr)
{
	NemState *s = (NemState *)model;
	const SparkStageRunnerStep *step = ((NemFrame *)frame_ptr)->step;
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( status != SPARK_STATUS_OK ) return status;
	if ( s->cfg.mtp_layers > 0u )
	{
		const uint64_t bytes = (uint64_t)step->rows * s->cfg.hidden * sizeof(uint16_t);
		if ( SparkGpuMemcpyAsync(s->mtp_anchor_bf16, s->hidden_bf16, (size_t)bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		s->mtp_anchor_rows = step->rows;
	}
	if ( NemotronHSkl2_nem_rmsnorm_256(step->rows, 1u, 1u, 0u, 1u, stream, s->hidden_bf16, s->norm_f, step->hidden_bf16, step->rows, s->cfg.hidden, s->cfg.eps) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return CudaStageLaunched();
}

static inline SparkStatus NemStep(void *model, const SparkStageRunnerStep *step, SparkDeviceQueue *stream_ptr)
{
	NemFrame frame;
	const NemState *s = (const NemState *)model;
	SparkStatus st = NemStepBegin(model, step, &frame, stream_ptr);
	for ( uint32_t l = 0u; st == SPARK_STATUS_OK && l < s->cfg.layers; ++l ) st = NemStepLayer(model, &frame, l, stream_ptr);
	return NemStepEnd(model, &frame, st, stream_ptr);
}

static inline SparkStatus NemKeepRows(void *model, const SparkStageRunnerStep *step, const uint32_t *kept, SparkDeviceQueue *stream_ptr)
{
	NemState *s = (NemState *)model;
	const NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	const SparkStatus st = CudaStageKeepRowsCheck(b, step, kept);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( step->rows > NEM_VERIFY_ROWS ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t l = 0u; l < c->layers; ++l )
	{
		const NemLayer *L = &s->layers[l];
		if ( L->block_type != NEM_BLK_MAMBA ) continue;
		const uint32_t m_idx = L->type_index;
		const uint64_t c_stride = (uint64_t)b->slots * c->local_conv_dim * c->conv_kernel;
		const uint64_t s_stride = (uint64_t)b->slots * c->local_mamba_heads * c->mamba_head_dim * c->ssm_state_size;
		const uint16_t *rep_p = s->replay_proj + (uint64_t)m_idx * NEM_VERIFY_ROWS * c->local_proj_dim;
		if ( NemotronHSkl2_nem_mamba_conv1d_step((c->local_conv_dim + 255u) / 256u, step->sequences, 1u, 0u, 1u, stream,
				rep_p, L->conv_w, L->conv_b, s->conv_state + (uint64_t)m_idx * c_stride, s->mamba_xbc_bf16,
				step->sequence_of_row, step->sequence_row_begin, step->sequence_row_indices, kept,
				(const uint32_t *)0, (const uint32_t *)0, (uint16_t *)0,
				step->sequences, c->local_conv_dim, c->local_proj_dim, c->local_d_inner, 1u) != SPARK_GPU_SUCCESS ||
			NemotronHSkl2_nem_mamba_ssm_scan(c->local_mamba_heads, step->sequences, 1u, 0u, 1u, stream,
				s->mamba_xbc_bf16, rep_p, L->a_log, L->d_skip, L->dt_bias, s->ssm_state + (uint64_t)m_idx * s_stride, (float *)0,
				step->sequence_of_row, step->sequence_row_begin, step->sequence_row_indices, kept,
				(const uint32_t *)0, (const uint32_t *)0, (float *)0,
				step->sequences, c->local_mamba_heads, c->mamba_head_dim, c->ssm_state_size,
				c->local_groups, c->local_conv_dim, c->local_proj_dim, c->local_d_inner + c->local_conv_dim,
				1u, c->dt_min, c->dt_max) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if ( step->tree != 0u && c->attn_layers > 0u )
		return CudaStageKeepMoveViewsC(NEM_PAGE_SLOTS, s->kv_page_bytes, s->kv_slot_bytes, b, s->kv_views, c->attn_layers, 2u * c->kv_width, NEM_VERIFY_ROWS, step, kept, stream, false);
	return CudaStageLaunched();
}

static inline SparkStatus NemEnsureMtpKvPt(NemState *s, SparkGpuStream stream)
{
	const CudaStageState *b = NemBaseC(s);
	const uint32_t pgs = NEM_MTP_KV_WINDOW / NEM_PAGE_SLOTS;
	if ( s->mtp_pt_uploaded != 0u || s->mtp_attn_count == 0u ) return SPARK_STATUS_OK;
	uint32_t *h_pt = (uint32_t *)malloc((size_t)b->slots * pgs * sizeof(uint32_t));
	if ( !h_pt ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t sl = 0u; sl < b->slots; ++sl )
		for ( uint32_t p = 0u; p < pgs; ++p ) h_pt[sl * pgs + p] = sl * pgs + p;
	const SparkGpuError err = SparkGpuMemcpyAsync(s->mtp_kv_pt, h_pt, (size_t)b->slots * pgs * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream);
	if ( err == SPARK_GPU_SUCCESS ) (void)SparkGpuStreamSynchronize(stream);
	free(h_pt);
	if ( err != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	s->mtp_pt_uploaded = 1u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemMtpDraftImpl(void *model, const SparkNemotronHMtpDraftRequest *req, SparkNemotronHMtpDraftResult *out, void *stream_ptr)
{
	NemState *s = (NemState *)model;
	const NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !s || !req || !out || c->mtp_layers == 0u || req->sequence_slot >= b->slots ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(out, 0, sizeof(*out));
	if ( NemEnsureMtpKvPt(s, stream) != SPARK_STATUS_OK ) return SPARK_STATUS_IO_ERROR;
	const uint32_t max_d = c->mtp_use_repeated != 0u ? NEM_MAX_MTP_DEPTH : c->mtp_layers;
	const uint32_t count = req->draft_count < max_d ? req->draft_count : max_d;
	if ( count == 0u ) return SPARK_STATUS_OK;
	const uint32_t vocab_off = b->tp_rank * c->local_vocab;
	const uint16_t *prev_h = req->anchor_hidden_bf16 != 0 ? req->anchor_hidden_bf16 : s->mtp_anchor_bf16;
	uint32_t cur_tok = req->anchor_token, cur_pos = req->anchor_position;
	s->h_mtp_seq = req->sequence_slot;
	if ( SparkGpuMemcpyAsync(s->mtp_seq_u32, &s->h_mtp_seq, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t m = 0u; m < count; ++m )
	{
		const uint32_t m_phys = c->mtp_use_repeated != 0u ? 0u : m;
		const uint32_t base_sub = m_phys * c->mtp_sublayers;
		const NemMtpSub *first = &s->mtp[base_sub];
		s->h_mtp_tok = cur_tok; s->h_mtp_pos = cur_pos % NEM_MTP_KV_WINDOW; s->h_mtp_ctx = s->h_mtp_pos + 1u;
		if ( SparkGpuMemcpyAsync(s->mtp_tok_u32, &s->h_mtp_tok, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(s->mtp_pos_u32, &s->h_mtp_pos, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(s->mtp_ctx_u32, &s->h_mtp_ctx, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			{ (void)SparkGpuStreamSynchronize(stream); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
		if ( NemotronHSkl2_nem_embed_gather_256(1u, 1u, 1u, 0u, 1u, stream, s->embed_tokens, s->mtp_tok_u32, s->mtp_emb_bf16, 1u, c->hidden, vocab_off, c->local_vocab) != SPARK_GPU_SUCCESS ||
			NemMaybeAllReduce(b, s->mtp_emb_bf16, 1u, stream) != SPARK_STATUS_OK ||
			NemotronHSkl2_nem_mtp_fuse_256(1u, 1u, 1u, 0u, 1u, stream, s->mtp_emb_bf16, prev_h, first->enorm, first->hnorm, s->mtp_eh_bf16, 1u, c->hidden, c->eps) != SPARK_GPU_SUCCESS ||
			NemRunLinear(&first->eh_proj, s->mtp_eh_bf16, s->mtp_h_bf16, 0, 1u, 2u * c->hidden, c->hidden, req->multiprocessors, stream) != SPARK_STATUS_OK )
			{ (void)SparkGpuStreamSynchronize(stream); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
		for ( uint32_t j = 0u; j < c->mtp_sublayers; ++j )
		{
			const NemMtpSub *sub = &s->mtp[base_sub + j];
			const NemLayer *L = &sub->blk;
			if ( NemotronHSkl2_nem_rmsnorm_256(1u, 1u, 1u, 0u, 1u, stream, s->mtp_h_bf16, L->norm, s->norm_bf16, 1u, c->hidden, c->eps) != SPARK_GPU_SUCCESS )
				{ (void)SparkGpuStreamSynchronize(stream); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
			SparkStatus bst = SPARK_STATUS_OK;
			if ( L->block_type == NEM_BLK_ATTN )
				bst = NemRunAttn(s, L, &s->mtp_kv_views[sub->attn_slot], s->mtp_seq_u32, s->mtp_ctx_u32, s->mtp_pos_u32, s->mtp_pos_u32, 0, 0, 1u, req->multiprocessors, stream);
			else if ( L->block_type == NEM_BLK_MLP ) bst = NemRunDenseMlp(s, L, 1u, req->multiprocessors, stream);
			else if ( L->block_type == NEM_BLK_MOE ) bst = NemRunMoe(s, L, 1u, req->multiprocessors, stream);
			else { (void)SparkGpuStreamSynchronize(stream); SPARK_FAIL(SPARK_STATUS_UNSUPPORTED); }
			if ( bst != SPARK_STATUS_OK || NemotronHSkl2_nem_add_bf16_256((c->hidden + 255u) / 256u, 1u, 1u, 0u, 1u, stream, s->mtp_h_bf16, s->proj_bf16, c->hidden) != SPARK_GPU_SUCCESS )
				{ (void)SparkGpuStreamSynchronize(stream); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
		}
		const NemMtpSub *last = &s->mtp[base_sub + c->mtp_sublayers - 1u];
		const uint16_t *fn_w = last->final_norm != 0 ? last->final_norm : s->norm_f;
		if ( NemotronHSkl2_nem_rmsnorm_256(1u, 1u, 1u, 0u, 1u, stream, s->mtp_h_bf16, fn_w, s->norm_bf16, 1u, c->hidden, c->eps) != SPARK_GPU_SUCCESS ||
			NemRunLinear(&s->lm_head, s->norm_bf16, 0, s->mtp_logits_f32, 1u, c->hidden, c->local_vocab, req->multiprocessors, stream) != SPARK_STATUS_OK ||
			NemotronHSkl2_nem_argmax_f32_256(1u, 1u, 1u, 0u, 1u, stream, s->mtp_logits_f32, s->mtp_tok_u32, s->mtp_val_f32, 1u, c->local_vocab, vocab_off) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(&out->draft_tokens[m], s->mtp_tok_u32, sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(&out->draft_scores[m], s->mtp_val_f32, sizeof(float), SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS )
			{ (void)SparkGpuStreamSynchronize(stream); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
		out->drafted_count = m + 1u;
		cur_tok = out->draft_tokens[m];
		cur_pos += 1u;
		prev_h = s->mtp_h_bf16;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemMtpVerifyImpl(void *model, uint32_t seq_slot, uint32_t anchor_pos, const uint32_t *draft_tokens,
	const uint32_t *target_tokens, uint32_t draft_count, SparkNemotronHMtpVerifyResult *out)
{
	NemState *s = (NemState *)model;
	if ( !s || !draft_tokens || !target_tokens || !out || seq_slot >= NemBaseC(s)->slots || draft_count > NEM_MAX_MTP_DEPTH )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	uint32_t accepted = 0u;
	while ( accepted < draft_count && draft_tokens[accepted] == target_tokens[accepted] ) ++accepted;
	out->accepted_count = accepted;
	out->bonus_token = target_tokens[accepted];
	out->next_position = anchor_pos + accepted + 1u;
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemMtpResetImpl(void *model, uint32_t seq_slot, void *stream_ptr)
{
	NemState *s = (NemState *)model;
	const CudaStageState *b = NemBaseC(s);
	SparkGpuStream stream = (SparkGpuStream)stream_ptr;
	if ( !s || seq_slot >= b->slots ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( s->mtp_attn_count == 0u || !s->mtp_kv_pool ) return SPARK_STATUS_OK;
	const uint64_t slot_bytes = (uint64_t)NEM_MTP_KV_WINDOW * s->kv_slot_bytes;
	const uint64_t layer_bytes = (uint64_t)b->slots * slot_bytes;
	for ( uint32_t a = 0u; a < s->mtp_attn_count; ++a )
		if ( SparkGpuMemsetAsync((uint8_t *)s->mtp_kv_pool + (uint64_t)a * layer_bytes + (uint64_t)seq_slot * slot_bytes, 0, (size_t)slot_bytes, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static inline uint32_t NemAccepts(const SparkStageRunnerConfiguration *cfg)
{
	return (cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 || cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3 ||
		cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1) ? 1u : 0u;
}

static inline SparkStatus NemConfigFn(void *model, const SparkStageRunnerConfiguration *cfg)
{
	NemState *s = (NemState *)model;
	NemConfig *c = &s->cfg;
	const SparkNamedPack *p = &s->pack_state.pack;
	const CudaStagePackCheck checks[] = { { "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank } };
	if ( CUDA_STAGE_PACK_EXPECT(NEM_TAG, p, checks) != SPARK_STATUS_OK ) return SPARK_STATUS_TARGET_MISMATCH;
	c->hidden = NemReadU32Opt(p, "hidden", SPARK_NEMOTRON_H_STAGE_DEFAULT_HIDDEN);
	c->layers = NemReadU32Opt(p, "layers", SPARK_NEMOTRON_H_STAGE_DEFAULT_LAYERS);
	c->vocab = NemReadU32Opt(p, "vocab", SPARK_NEMOTRON_H_STAGE_DEFAULT_VOCAB);
	if ( c->hidden == 0u || c->layers == 0u || c->layers > NEM_MAX_LAYERS || c->vocab == 0u || (c->vocab % NEM_TP) != 0u ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	c->local_vocab = c->vocab / NEM_TP;
	c->mamba_num_heads = NemReadU32Opt(p, "mamba_num_heads", 128u); c->mamba_head_dim = NemReadU32Opt(p, "mamba_head_dim", 64u);
	c->ssm_state_size = NemReadU32Opt(p, "ssm_state_size", 128u); c->n_groups = NemReadU32Opt(p, "n_groups", 8u);
	c->conv_kernel = NemReadU32Opt(p, "conv_kernel", 4u); c->num_attn_heads = NemReadU32Opt(p, "num_attention_heads", 32u);
	c->num_kv_heads = NemReadU32Opt(p, "num_key_value_heads", 2u); c->head_dim = NemReadU32Opt(p, "head_dim", NEM_HEAD_DIM);
	c->use_rope = NemReadU32Opt(p, "use_rope", 0u); c->rotary_dim = NemReadU32Opt(p, "rotary_dim", c->use_rope != 0u ? c->head_dim : 0u);
	c->dense_inter = NemReadU32Opt(p, "intermediate_size", 0u); c->moe_latent_size = NemReadU32Opt(p, "moe_latent_size", 0u);
	c->moe_inter = NemReadU32Opt(p, "moe_intermediate_size", 0u); c->share_inter = NemReadU32Opt(p, "moe_shared_expert_intermediate_size", 0u);
	c->n_routed_experts = NemReadU32Opt(p, "n_routed_experts", 0u); c->top_k = NemReadU32Opt(p, "num_experts_per_tok", 0u);
	c->n_group = NemReadU32Opt(p, "n_group", 1u); c->topk_group = NemReadU32Opt(p, "topk_group", 1u);
	c->norm_topk_prob = NemReadU32Opt(p, "norm_topk_prob", 1u); c->mtp_layers = NemReadU32Opt(p, "mtp_layers", 0u);
	c->mtp_sublayers = NemReadU32Opt(p, "mtp_sublayers", 0u); c->mtp_use_repeated = NemReadU32Opt(p, "mtp_use_repeated_layer", 0u);
	c->eps = NemReadF32BitsOpt(p, "eps_bits", 1.0e-5f); c->rope_theta = NemReadF32BitsOpt(p, "rope_theta_bits", 500000.0f);
	c->route_scale = NemReadF32BitsOpt(p, "routed_scaling_bits", 1.0f); c->dt_min = NemReadF32BitsOpt(p, "dt_min_bits", 0.0f);
	c->dt_max = NemReadF32BitsOpt(p, "dt_max_bits", 1.0e30f);
	if ( c->mamba_num_heads == 0u || (c->mamba_num_heads % NEM_TP) != 0u || c->mamba_head_dim == 0u || c->ssm_state_size == 0u ||
		c->n_groups == 0u || ((c->n_groups % NEM_TP) != 0u && (NEM_TP % c->n_groups) != 0u) || ((c->mamba_num_heads * c->mamba_head_dim) % c->n_groups) != 0u ||
		c->conv_kernel == 0u || c->num_attn_heads == 0u || (c->num_attn_heads % NEM_TP) != 0u || c->num_kv_heads == 0u ||
		((c->num_kv_heads % NEM_TP) != 0u && (NEM_TP % c->num_kv_heads) != 0u) || c->head_dim == 0u || c->head_dim > NEM_HEAD_DIM ||
		(c->dense_inter % NEM_TP) != 0u || (c->share_inter % NEM_TP) != 0u || (c->n_routed_experts % NEM_TP) != 0u ||
		!isfinite(c->eps) || c->eps <= 0.0f || !isfinite(c->route_scale) || !isfinite(c->dt_min) || !isfinite(c->dt_max) ||
		(c->use_rope != 0u && (c->rotary_dim < 2u || (c->rotary_dim % 2u) != 0u || c->rotary_dim > c->head_dim || !isfinite(c->rope_theta) || c->rope_theta <= 0.0f)) ||
		(c->mtp_layers > 0u && c->mtp_sublayers == 0u) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	c->qk_scale = 1.0f / sqrtf((float)c->head_dim);
	c->local_mamba_heads = c->mamba_num_heads / NEM_TP;
	c->local_groups = NEM_TP <= c->n_groups ? (c->n_groups / NEM_TP) : 1u;
	c->local_d_inner = c->local_mamba_heads * c->mamba_head_dim;
	c->local_conv_dim = c->local_d_inner + 2u * c->local_groups * c->ssm_state_size;
	c->local_proj_dim = c->local_d_inner + c->local_conv_dim + c->local_mamba_heads;
	c->full_group_size = (c->mamba_num_heads * c->mamba_head_dim) / c->n_groups;
	c->local_q_heads = c->num_attn_heads / NEM_TP;
	c->local_kv_heads = NEM_TP <= c->num_kv_heads ? (c->num_kv_heads / NEM_TP) : 1u;
	c->q_width = c->local_q_heads * c->head_dim;
	c->kv_width = c->local_kv_heads * c->head_dim;
	c->local_dense_inter = c->dense_inter / NEM_TP;
	c->local_share_inter = c->share_inter / NEM_TP;
	c->local_experts = c->n_routed_experts / NEM_TP;
	c->expert_dim = c->moe_latent_size != 0u ? c->moe_latent_size : c->hidden;
	c->mamba_layers = 0u; c->attn_layers = 0u; c->moe_layers = 0u; c->mlp_layers = 0u;
	for ( uint32_t l = 0u; l < c->layers; ++l )
	{
		char kname[32];
		snprintf(kname, sizeof(kname), "layer_types_%u", l / 16u);
		const uint32_t word = NemReadU32Opt(p, kname, 0u);
		const uint8_t bt = (uint8_t)((word >> ((l % 16u) * 2u)) & 3u);
		c->block_type[l] = bt;
		if ( bt == NEM_BLK_MAMBA ) c->mamba_layers += 1u;
		else if ( bt == NEM_BLK_ATTN ) c->attn_layers += 1u;
		else if ( bt == NEM_BLK_MLP ) c->mlp_layers += 1u;
		else c->moe_layers += 1u;
	}
	if ( c->attn_layers > NEM_MAX_ATTN_LAYERS || c->mamba_layers > NEM_MAX_MAMBA_LAYERS ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	c->mtp_phys_sublayers = (c->mtp_use_repeated != 0u && c->mtp_layers > 0u) ? c->mtp_sublayers : (c->mtp_layers * c->mtp_sublayers);
	if ( c->mtp_layers > NEM_MAX_MTP_DEPTH || c->mtp_sublayers > NEM_MAX_MTP_SUBLAYERS ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	const uint32_t mtp_word = NemReadU32Opt(p, "mtp_types_0", 0u);
	s->mtp_attn_count = 0u;
	for ( uint32_t j = 0u; j < c->mtp_sublayers; ++j )
	{
		c->mtp_block_type[j] = (uint8_t)((mtp_word >> (j * 2u)) & 3u);
		if ( c->mtp_block_type[j] == NEM_BLK_ATTN ) s->mtp_attn_count += (c->mtp_use_repeated != 0u ? 1u : c->mtp_layers);
	}
	s->kv_slot_bytes = c->local_kv_heads * c->head_dim * 2u * (uint32_t)sizeof(uint16_t);
	s->kv_page_bytes = s->kv_slot_bytes * NEM_PAGE_SLOTS;
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemHeadFn(void *model, SparkStageRunnerModelGeometry *g)
{
	NemState *s = (NemState *)model;
	const NemConfig *c = &s->cfg;
	const SparkNamedPack *p = &s->pack_state.pack;
	g->hidden = c->hidden; g->vocab = c->vocab; g->total_layers = c->layers; g->layer_count = c->layers; g->rms_epsilon = c->eps;
	g->kv_layer_count = c->attn_layers; g->kv_layer_page_bytes = c->attn_layers > 0u ? s->kv_page_bytes : 0u; g->kv_shard = (SparkKvShard){ 1u, 0u, 1u };
	g->tree_verify = 1u; g->head_prenormed = 1u; g->logit_softcap = 0.0f; g->logit_scale = 1.0f;
	if ( SparkNamedPackTensorRange(p, NEM_TAG, "embed", "bf16", &g->embed_offset, &g->embed_bytes, &g->embed_rows) != SPARK_STATUS_OK ||
		SparkNamedPackTensorRange(p, NEM_TAG, "head", "bf16", &g->head_offset, &g->head_bytes, &g->head_rows) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( g->embed_rows != c->local_vocab || g->head_rows != c->local_vocab ) SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	return SPARK_STATUS_OK;
}

static inline uint32_t NemRecurrentPartsFn(const void *model, CudaStageRecurrent *parts)
{
	const NemState *s = (const NemState *)model;
	const NemConfig *c = &s->cfg;
	uint32_t n = 0u;
	if ( c->mamba_layers > 0u )
	{
		parts[n++] = (CudaStageRecurrent){ (uint8_t *)s->conv_state, (uint64_t)c->local_conv_dim * c->conv_kernel * sizeof(uint16_t), c->mamba_layers };
		parts[n++] = (CudaStageRecurrent){ (uint8_t *)s->ssm_state, (uint64_t)c->local_mamba_heads * c->mamba_head_dim * c->ssm_state_size * sizeof(float), c->mamba_layers };
	}
	if ( s->mtp_attn_count > 0u )
		parts[n++] = (CudaStageRecurrent){ (uint8_t *)s->mtp_kv_pool, (uint64_t)NEM_MTP_KV_WINDOW * s->kv_slot_bytes, s->mtp_attn_count };
	return n;
}

static inline uint64_t NemPlanFn(void *model, uint8_t *base, uint32_t lane)
{
	NemState *s = (NemState *)model;
	const NemConfig *c = &s->cfg;
	const uint64_t rows = NemBaseC(s)->max_rows, slots = lane == 0u ? NemBaseC(s)->slots : 0u;
	const uint64_t H = c->hidden, b2 = sizeof(uint16_t), b4 = sizeof(float);
	const uint64_t rtk = rows * (uint64_t)c->top_k;
	const uint64_t conv_b = c->mamba_layers > 0u ? (uint64_t)c->mamba_layers * slots * c->local_conv_dim * c->conv_kernel * b2 : 0u;
	const uint64_t ssm_b = c->mamba_layers > 0u ? (uint64_t)c->mamba_layers * slots * c->local_mamba_heads * c->mamba_head_dim * c->ssm_state_size * b4 : 0u;
	const uint64_t csnap_b = c->mamba_layers > 0u ? (uint64_t)NEM_SNAP_COUNT * c->local_conv_dim * c->conv_kernel * b2 : 0u;
	const uint64_t ssnap_b = c->mamba_layers > 0u ? (uint64_t)NEM_SNAP_COUNT * c->local_mamba_heads * c->mamba_head_dim * c->ssm_state_size * b4 : 0u;
	const uint64_t rep_b = (lane == 0u && c->mamba_layers > 0u) ? (uint64_t)c->mamba_layers * NEM_VERIFY_ROWS * c->local_proj_dim * b2 : 0u;
	const uint64_t sq_b = (c->mamba_layers > 0u && NEM_TP > c->n_groups) ? rows * 4u * b4 : 0u;
	const uint64_t mtp_kv_b = (lane == 0u && s->mtp_attn_count > 0u) ? (uint64_t)s->mtp_attn_count * slots * NEM_MTP_KV_WINDOW * s->kv_slot_bytes : 0u;
	const uint64_t mtp_pt_b = (lane == 0u && s->mtp_attn_count > 0u) ? slots * (NEM_MTP_KV_WINDOW / NEM_PAGE_SLOTS) * sizeof(uint32_t) : 0u;
	const uint32_t has_mtp = c->mtp_layers > 0u ? 1u : 0u;
	const CudaStageSlice plan[] = {
		{ (void **)&s->inv_freq, c->use_rope != 0u ? (uint64_t)(c->rotary_dim / 2u) * b4 : 0u },
		{ (void **)&s->conv_state, conv_b }, { (void **)&s->ssm_state, ssm_b },
		{ (void **)&s->conv_snapshots, csnap_b }, { (void **)&s->ssm_snapshots, ssnap_b },
		{ (void **)&s->replay_proj, rep_b },
		{ (void **)&s->mamba_y_f32, c->mamba_layers > 0u ? rows * c->local_d_inner * b4 : 0u },
		{ (void **)&s->mamba_sq_local, sq_b }, { (void **)&s->mamba_sq_all, sq_b * NEM_TP },
		{ (void **)&s->hidden_bf16, rows * H * b2 }, { (void **)&s->norm_bf16, rows * H * b2 },
		{ (void **)&s->proj_bf16, rows * H * b2 },
		{ (void **)&s->mamba_proj_bf16, c->mamba_layers > 0u ? rows * c->local_proj_dim * b2 : 0u },
		{ (void **)&s->mamba_xbc_bf16, c->mamba_layers > 0u ? rows * c->local_conv_dim * b2 : 0u },
		{ (void **)&s->mamba_ng_bf16, c->mamba_layers > 0u ? rows * c->local_d_inner * b2 : 0u },
		{ (void **)&s->q_bf16, (c->attn_layers > 0u || s->mtp_attn_count > 0u) ? rows * c->q_width * b2 : 0u },
		{ (void **)&s->k_bf16, (c->attn_layers > 0u || s->mtp_attn_count > 0u) ? rows * c->kv_width * b2 : 0u },
		{ (void **)&s->v_bf16, (c->attn_layers > 0u || s->mtp_attn_count > 0u) ? rows * c->kv_width * b2 : 0u },
		{ (void **)&s->attn_out_bf16, (c->attn_layers > 0u || s->mtp_attn_count > 0u) ? rows * c->q_width * b2 : 0u },
		{ (void **)&s->dense_act_bf16, c->local_dense_inter > 0u ? rows * c->local_dense_inter * b2 : 0u },
		{ (void **)&s->share_act_bf16, c->local_share_inter > 0u ? rows * c->local_share_inter * b2 : 0u },
		{ (void **)&s->share_out_bf16, c->local_share_inter > 0u ? rows * H * b2 : 0u },
		{ (void **)&s->latent_in_bf16, c->moe_latent_size > 0u ? rows * c->moe_latent_size * b2 : 0u },
		{ (void **)&s->latent_out_bf16, c->moe_latent_size > 0u ? rows * c->moe_latent_size * b2 : 0u },
		{ (void **)&s->router_logits_f32, c->n_routed_experts > 0u ? rows * c->n_routed_experts * b4 : 0u },
		{ (void **)&s->route_idx, rtk * sizeof(uint32_t) }, { (void **)&s->route_wt, rtk * b4 },
		{ (void **)&s->moe_inter_bf16, rtk * c->moe_inter * b2 },
		{ (void **)&s->mtp_anchor_bf16, (lane == 0u && has_mtp != 0u) ? rows * H * b2 : 0u },
		{ (void **)&s->mtp_h_bf16, has_mtp != 0u ? H * b2 : 0u },
		{ (void **)&s->mtp_emb_bf16, has_mtp != 0u ? H * b2 : 0u },
		{ (void **)&s->mtp_eh_bf16, has_mtp != 0u ? 2u * H * b2 : 0u },
		{ (void **)&s->mtp_logits_f32, has_mtp != 0u ? (uint64_t)c->local_vocab * b4 : 0u },
		{ (void **)&s->mtp_val_f32, has_mtp != 0u ? b4 : 0u },
		{ (void **)&s->mtp_tok_u32, has_mtp != 0u ? sizeof(uint32_t) : 0u },
		{ (void **)&s->mtp_seq_u32, has_mtp != 0u ? sizeof(uint32_t) : 0u },
		{ (void **)&s->mtp_pos_u32, has_mtp != 0u ? sizeof(uint32_t) : 0u },
		{ (void **)&s->mtp_ctx_u32, has_mtp != 0u ? sizeof(uint32_t) : 0u },
		{ (void **)&s->mtp_kv_pool, mtp_kv_b }, { (void **)&s->mtp_kv_pt, mtp_pt_b }
	};
	return CUDA_STAGE_PLACE(plan, base);
}

static inline SparkStatus NemUploadFn(void *model)
{
	NemState *s = (NemState *)model;
	const NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	s->rope_uploaded = 0u;
	s->mtp_pt_uploaded = 0u;
	if ( c->use_rope != 0u )
	{
		const uint32_t half = c->rotary_dim / 2u;
		for ( uint32_t i = 0u; i < half; ++i )
			s->h_inv_freq[i] = (float)(1.0 / pow((double)c->rope_theta, (double)(2u * i) / (double)c->rotary_dim));
	}
	if ( s->mtp_attn_count > 0u )
	{
		const uint32_t pgs = NEM_MTP_KV_WINDOW / NEM_PAGE_SLOTS;
		const uint64_t layer_b = (uint64_t)b->slots * NEM_MTP_KV_WINDOW * s->kv_slot_bytes;
		const SparkKvShard sh = { 1u, 0u, 1u };
		for ( uint32_t a = 0u; a < s->mtp_attn_count; ++a )
			if ( LmKvShardViewInitC(&s->mtp_kv_views[a], NEM_PAGE_SLOTS, 1u, (uint8_t *)s->mtp_kv_pool + (uint64_t)a * layer_b,
				s->mtp_kv_pt, pgs, b->slots, b->slots * pgs, b->kv_error, sh) != 0 )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemBind(void *model, SparkWeightdLazyPack *lp, SparkStageRunnerModelGeometry *geometry)
{
	NemState *s = (NemState *)model;
	const NemConfig *c = &s->cfg;
	const SparkNamedPack *p = &s->pack_state.pack;
	char prefix[32], key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry entry;
	uint32_t m_i = 0u, a_i = 0u, e_i = 0u, d_i = 0u, ma_i = 0u;
	(void)geometry;
	if ( SparkNamedPackBindSized(p, lp, NEM_TAG, "head_norm", "bf16", (uint64_t)c->hidden * sizeof(uint16_t), (const void **)&s->norm_f) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( c->mtp_layers > 0u )
	{
		const char *head_key = SparkNamedPackEntryLoad(p, "head_fp8", &entry) == SPARK_STATUS_OK ? "head_fp8" : "head";
		if ( SparkNamedPackBindSized(p, lp, NEM_TAG, "embed", "bf16", (uint64_t)c->local_vocab * c->hidden * sizeof(uint16_t), (const void **)&s->embed_tokens) != SPARK_STATUS_OK ||
			NemBindLinear(p, lp, "", head_key, c->local_vocab, c->hidden, &s->lm_head) != SPARK_STATUS_OK )
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	for ( uint32_t l = 0u; l < c->layers; ++l )
	{
		const uint32_t bt = c->block_type[l];
		const uint32_t ti = bt == NEM_BLK_MAMBA ? m_i++ : (bt == NEM_BLK_ATTN ? a_i++ : (bt == NEM_BLK_MLP ? d_i++ : e_i++));
		snprintf(prefix, sizeof(prefix), "layers.%u.", l);
		const SparkStatus st = NemBindBlock(p, lp, c, prefix, bt, ti, &s->layers[l]);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	for ( uint32_t sub_i = 0u; sub_i < c->mtp_phys_sublayers; ++sub_i )
	{
		NemMtpSub *ms = &s->mtp[sub_i];
		const uint32_t local_j = sub_i % c->mtp_sublayers;
		const uint32_t bt = c->mtp_block_type[local_j];
		snprintf(prefix, sizeof(prefix), "mtp.%u.", sub_i);
		ms->has_fusion = local_j == 0u ? 1u : 0u;
		ms->has_final_norm = (local_j + 1u == c->mtp_sublayers) ? 1u : 0u;
		ms->attn_slot = bt == NEM_BLK_ATTN ? ma_i++ : 0u;
		if ( ms->has_fusion != 0u )
		{
			snprintf(key, sizeof(key), "%senorm", prefix);
			if ( SparkNamedPackBindSized(p, lp, NEM_TAG, key, "bf16", (uint64_t)c->hidden * sizeof(uint16_t), (const void **)&ms->enorm) != SPARK_STATUS_OK )
				SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
			snprintf(key, sizeof(key), "%shnorm", prefix);
			if ( SparkNamedPackBindSized(p, lp, NEM_TAG, key, "bf16", (uint64_t)c->hidden * sizeof(uint16_t), (const void **)&ms->hnorm) != SPARK_STATUS_OK )
				SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
			if ( NemBindLinear(p, lp, prefix, "eh_proj", c->hidden, 2u * c->hidden, &ms->eh_proj) != SPARK_STATUS_OK )
				SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		if ( ms->has_final_norm != 0u )
		{
			snprintf(key, sizeof(key), "%sfinal_norm", prefix);
			if ( SparkNamedPackEntryLoad(p, key, &entry) == SPARK_STATUS_OK &&
				SparkNamedPackBindSized(p, lp, NEM_TAG, key, "bf16", (uint64_t)c->hidden * sizeof(uint16_t), (const void **)&ms->final_norm) != SPARK_STATUS_OK )
				SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		const SparkStatus st = NemBindBlock(p, lp, c, prefix, bt, ms->attn_slot, &ms->blk);
		if ( st != SPARK_STATUS_OK ) return st;
	}
	return SparkGpuStageAllocate(NemBaseC(s)->spec, model);
}

static inline SparkStatus NemAttachKv(void *model, const SparkStageRunnerKv *kv)
{
	NemState *s = (NemState *)model;
	CudaStageState *b = &s->pack_state.base;
	if ( s->cfg.attn_layers == 0u ) { b->kv_attached = 1u; return SPARK_STATUS_OK; }
	if ( !kv || kv->layer_count != s->cfg.attn_layers || kv->layer_page_bytes != s->kv_page_bytes || kv->sequence_count > b->slots )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t l = 0u; l < s->cfg.attn_layers; ++l )
		if ( LmKvShardViewInitC(&s->kv_views[l], NEM_PAGE_SLOTS, 1u, kv->pool + (uint64_t)l * kv->layer_stride_bytes,
			kv->page_table, kv->page_table_stride, kv->sequence_count, kv->pool_page_count, b->kv_error, kv->context_shard) != 0 )
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	b->kv_attached = 1u;
	return SPARK_STATUS_OK;
}

static inline uint32_t NemReportFieldsFn(const void *model, CudaStageReportField *fields)
{
	const NemState *s = (const NemState *)model;
	return CudaStageStandardReport(NemBaseC(s), fields, s->cfg.moe_inter != 0u ? s->cfg.moe_inter : s->cfg.dense_inter, NemBaseC(s)->tp_rank * s->cfg.local_experts);
}

static const CudaStageKvViewDesc kNemKv[] = {
	{ 0u, SPARK_NEMOTRON_H_STAGE_DEFAULT_ATTN_LAYERS, 0u, NEM_PAGE_SLOTS, SPARK_NEMOTRON_H_STAGE_PAGE_SLOTS * SPARK_NEMOTRON_H_STAGE_SLOT_BYTES, SPARK_NEMOTRON_H_STAGE_SLOT_BYTES, 0u, offsetof(NemState, kv_views), 0 }
};

static const SparkGpuStageSpec kNemSpec = {
	NEM_TAG, NEM_REPORT_TAG, 0, NEM_TP, SPARK_NEMOTRON_H_STAGE_DEFAULT_HIDDEN, SPARK_NEMOTRON_H_STAGE_DEFAULT_VOCAB, SPARK_NEMOTRON_H_STAGE_DEFAULT_LAYERS, 1.0e-5f, SPARK_NAMED_PACK_ALIGNMENT, 0u, 1u, (uint32_t)sizeof(NemState),
	SPARK_STATUS_UNSUPPORTED, kNemKv, (uint32_t)CUDA_STAGE_ARRAY_LEN(kNemKv),
	NemAccepts, 0, NemConfigFn, 0, NemPlanFn, NemHeadFn, 0, 0, 0, 0, 0, NemUploadFn, 0, NemRecurrentPartsFn,
	NemReportFieldsFn, 0, 0, 0, 0, 0
};

static inline SparkStatus NemOpen(const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom)
{
	return SparkGpuStageOpen(&kNemSpec, req, model, geom);
}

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
#include "inference/kernels/head_skl2.h"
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
#define NEM_MAX_SLOTS 1024u
#define NEM_MAX_STEP_ROWS 4096u
#define NEM_MAX_EXPERTS 512u
#define NEM_MAX_GROUPS 32u
#define NEM_MAX_TOPK 32u
#define NEM_MAX_SSM_STATE 128u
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
	uint8_t codec;
} NemLinear;

typedef struct NemLinCall {
	const uint16_t *src;
	uint16_t *dst_bf16;
	float *dst_f32;
	uint32_t rows;
	uint32_t k_dim;
	uint32_t n_dim;
	uint32_t sms;
} NemLinCall;

typedef struct NemBindReq {
	const SparkNamedPack *pack;
	SparkWeightdLazyPack *lp;
	const char *prefix;
	const char *name;
	uint32_t out_dim;
	uint32_t in_dim;
} NemBindReq;

typedef struct NemAttnCall {
	const LmKvShardView *kv_view;
	const uint32_t *seq_of_row;
	const uint32_t *ctx_len;
	const uint32_t *rope_pos;
	const uint32_t *store_pos;
	const uint32_t *fork_pos;
	const uint32_t *slot_off;
	uint32_t rows;
	uint32_t sms;
} NemAttnCall;

typedef struct NemConfig {
	uint32_t hidden, layers, vocab, local_vocab;
	uint32_t mamba_layers, attn_layers, moe_layers, mlp_layers;
	uint32_t mamba_num_heads, local_mamba_heads, mamba_head_dim, ssm_state_size;
	uint32_t n_groups, local_groups, conv_kernel;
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
	CudaStageKvViewDesc kv_desc;
	SparkGpuStageSpec runtime_spec;
	NemConfig cfg;
	uint32_t kv_slot_bytes, kv_page_bytes, rope_uploaded, mtp_anchor_rows;
	uint32_t mtp_anchor_pending, mtp_attn_count;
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
	uint16_t *dense_act_bf16, *share_act_bf16, *share_out_bf16;
	uint16_t *latent_in_bf16, *latent_out_bf16, *moe_inter_bf16;
	float *router_logits_f32, *route_wt, *mtp_logits_f32, *mtp_val_f32;
	uint64_t *mtp_maxloc_u64;
	uint32_t *route_idx;
	uint16_t *mtp_slot_anchor_bf16, *mtp_anchor_bf16, *mtp_h_bf16, *mtp_emb_bf16, *mtp_eh_bf16, *mtp_kv_pool;
	uint32_t *mtp_anchor_seq_u32, *mtp_kv_pt, *mtp_tok_u32, *mtp_seq_u32;
	uint32_t *mtp_pos_u32, *mtp_store_u32, *mtp_ctx_u32;
	LmKvShardView mtp_kv_views[NEM_MAX_MTP_DEPTH * NEM_MAX_MTP_SUBLAYERS];
	uint32_t mtp_pt_uploaded, h_mtp_seq, h_mtp_tok, h_mtp_pos, h_mtp_store, h_mtp_ctx;
	uint8_t mtp_slot_valid[NEM_MAX_SLOTS];
	uint32_t h_mtp_row_seq[NEM_MAX_STEP_ROWS];
} NemState;

typedef struct NemFrame {
	const SparkStageRunnerStep *step;
} NemFrame;

static inline const CudaStageState *NemBaseC(const NemState *s)
{
	return &s->pack_state.base;
}

static inline SparkStatus NemMaybeAllReduce(
	const CudaStageState *b, uint16_t *buf, uint32_t rows, SparkGpuStream stream)
{
	if (NEM_TP <= 1u) {
		return SPARK_STATUS_OK;
	}
	return CudaStageAllReduceSum(b, stream, buf, rows);
}

static inline SparkStatus NemRunLinear(
	const NemLinear *w, const NemLinCall *a, SparkGpuStream stream)
{
	if (a->rows == 0u || a->k_dim == 0u || a->n_dim == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (w->codec == NEM_CODEC_BF16) {
		const int32_t rc = LmLinearDispatchC(
			LM_FMT_BF16, w->weight, LmScaleTensorNone(), a->src, a->dst_bf16, a->dst_f32,
			a->rows, a->k_dim, a->n_dim, a->rows > 8u, 0u, a->sms, stream);
		return rc == LM_LAUNCH_OK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	const uint32_t gy = (a->n_dim + 15u) / 16u;
	if (w->codec == NEM_CODEC_FP8_TENSOR) {
		const SparkGpuError e = a->dst_f32 != 0
			? NemotronHSkl2_nem_fp8_tensor_linear_f32_256(
				a->rows, gy, 1u, 0u, 1u, stream, w->weight, w->scale,
				a->src, a->dst_f32, a->rows, a->k_dim, a->n_dim)
			: NemotronHSkl2_nem_fp8_tensor_linear_256(
				a->rows, gy, 1u, 0u, 1u, stream, w->weight, w->scale,
				a->src, a->dst_bf16, a->rows, a->k_dim, a->n_dim);
		return e == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	if (a->dst_bf16 == 0) {
		SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	const SparkGpuError e = NemotronHSkl2_nem_nvfp4_linear_256(
		a->rows, gy, 1u, 0u, 1u, stream, w->weight, w->scale,
		a->src, a->dst_bf16, a->rows, a->k_dim, a->n_dim);
	return e == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static inline SparkStatus NemBindLinear(const NemBindReq *r, NemLinear *out)
{
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES], skey[128];
	SparkNamedPackEntry entry;
	snprintf(key, sizeof(key), "%s%s", r->prefix, r->name);
	if (SparkNamedPackEntryLoad(r->pack, key, &entry) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	memset(out, 0, sizeof(*out));
	const uint64_t elems = (uint64_t)r->out_dim * r->in_dim;
	if (strcmp(entry.kind, "bf16") == 0) {
		out->codec = NEM_CODEC_BF16;
		return SparkNamedPackBindSized(
			r->pack, r->lp, NEM_TAG, key, "bf16", elems * sizeof(uint16_t), &out->weight);
	}
	snprintf(skey, sizeof(skey), "%s.scale", key);
	if (strcmp(entry.kind, "fp8_e4m3") == 0) {
		out->codec = NEM_CODEC_FP8_TENSOR;
		if (SparkNamedPackBindSized(r->pack, r->lp, NEM_TAG, key, "fp8_e4m3", elems, &out->weight) != SPARK_STATUS_OK ||
			SparkNamedPackBindSized(r->pack, r->lp, NEM_TAG, skey, "f32", sizeof(float), &out->scale) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		return SPARK_STATUS_OK;
	}
	if (strcmp(entry.kind, "nvfp4") == 0) {
		if ((r->in_dim % 16u) != 0u) {
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
		const uint64_t wb = (uint64_t)r->out_dim * (r->in_dim / 2u);
		const uint64_t sb = sizeof(float) + (uint64_t)r->out_dim * (r->in_dim / 16u);
		out->codec = NEM_CODEC_NVFP4;
		if (SparkNamedPackBindSized(r->pack, r->lp, NEM_TAG, key, "nvfp4", wb, &out->weight) != SPARK_STATUS_OK ||
			SparkNamedPackBindSized(r->pack, r->lp, NEM_TAG, skey, "u8", sb, &out->scale) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		return SPARK_STATUS_OK;
	}
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

typedef struct NemMoeBindSpec {
	const char *wkind;
	const char *skind;
	uint64_t w_bytes;
	uint64_t s_bytes;
} NemMoeBindSpec;

static inline SparkStatus NemBindMoeTensors(
	const SparkNamedPack *pack, SparkWeightdLazyPack *lp, const char *prefix,
	const NemMoeBindSpec *sp, NemLayer *L)
{
	char ukey[SPARK_NAMED_PACK_MAX_NAME_BYTES], dkey[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(ukey, sizeof(ukey), "%smoe.up", prefix);
	snprintf(dkey, sizeof(dkey), "%smoe.down", prefix);
	if (SparkNamedPackBindSized(
			pack, lp, NEM_TAG, ukey, sp->wkind, sp->w_bytes, (const void **)&L->moe_up_w) != SPARK_STATUS_OK ||
		SparkNamedPackBindSized(
			pack, lp, NEM_TAG, dkey, sp->wkind, sp->w_bytes, (const void **)&L->moe_down_w) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	if (sp->skind == 0) {
		return SPARK_STATUS_OK;
	}
	char uskey[SPARK_NAMED_PACK_MAX_NAME_BYTES], dskey[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(uskey, sizeof(uskey), "%smoe.up.scale", prefix);
	snprintf(dskey, sizeof(dskey), "%smoe.down.scale", prefix);
	if (SparkNamedPackBindSized(
			pack, lp, NEM_TAG, uskey, sp->skind, sp->s_bytes, (const void **)&L->moe_up_s) != SPARK_STATUS_OK ||
		SparkNamedPackBindSized(
			pack, lp, NEM_TAG, dskey, sp->skind, sp->s_bytes, (const void **)&L->moe_down_s) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemBindMoeExperts(
	const SparkNamedPack *pack, SparkWeightdLazyPack *lp, const char *prefix,
	const NemConfig *c, NemLayer *L)
{
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry entry;
	const uint64_t loc = c->local_experts, dim = c->expert_dim, inter = c->moe_inter;
	snprintf(key, sizeof(key), "%smoe.up", prefix);
	if (SparkNamedPackEntryLoad(pack, key, &entry) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	if (strcmp(entry.kind, "bf16") == 0) {
		L->moe_codec = NEM_CODEC_BF16;
		const NemMoeBindSpec sp = { "bf16", 0, loc * inter * dim * sizeof(uint16_t), 0u };
		return NemBindMoeTensors(pack, lp, prefix, &sp, L);
	}
	if (strcmp(entry.kind, "fp8_e4m3") == 0) {
		L->moe_codec = NEM_CODEC_FP8_TENSOR;
		const NemMoeBindSpec sp = { "fp8_e4m3", "f32", loc * inter * dim, loc * sizeof(float) };
		return NemBindMoeTensors(pack, lp, prefix, &sp, L);
	}
	if (strcmp(entry.kind, "nvfp4") == 0) {
		if ((dim % 16u) != 0u || (inter % 16u) != 0u) {
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
		L->moe_codec = NEM_CODEC_NVFP4;
		const NemMoeBindSpec sp = {
			"nvfp4", "u8",
			loc * inter * (dim / 2u),
			loc * sizeof(float) + loc * inter * (dim / 16u)
		};
		return NemBindMoeTensors(pack, lp, prefix, &sp, L);
	}
	SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

typedef struct NemPfxTensor {
	const char *suffix;
	const char *kind;
	uint64_t bytes;
	const void **dst;
} NemPfxTensor;

static inline SparkStatus NemBindPrefixedList(
	const SparkNamedPack *pack, SparkWeightdLazyPack *lp, const char *prefix,
	const NemPfxTensor *list, uint32_t count)
{
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	for (uint32_t i = 0u; i < count; ++i) {
		snprintf(key, sizeof(key), "%s%s", prefix, list[i].suffix);
		if (SparkNamedPackBindSized(
				pack, lp, NEM_TAG, key, list[i].kind, list[i].bytes, list[i].dst) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemBindMambaBlock(
	const SparkNamedPack *pack, SparkWeightdLazyPack *lp, const NemConfig *c,
	const char *prefix, NemLayer *L)
{
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry entry;
	const uint64_t b2 = sizeof(uint16_t), b4 = sizeof(float);
	const NemBindReq r_in = { pack, lp, prefix, "mamba.in_proj", c->local_proj_dim, c->hidden };
	const NemBindReq r_out = { pack, lp, prefix, "mamba.out_proj", c->hidden, c->local_d_inner };
	if (NemBindLinear(&r_in, &L->in_proj) != SPARK_STATUS_OK ||
		NemBindLinear(&r_out, &L->out_proj) != SPARK_STATUS_OK) {
		return SPARK_STATUS_PARSE_ERROR;
	}
	snprintf(key, sizeof(key), "%smamba.conv_b", prefix);
	if (SparkNamedPackEntryLoad(pack, key, &entry) == SPARK_STATUS_OK &&
		SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "bf16",
			(uint64_t)c->local_conv_dim * b2, (const void **)&L->conv_b) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	const NemPfxTensor reqs[5] = {
		{ "mamba.conv_w", "bf16", (uint64_t)c->local_conv_dim * c->conv_kernel * b2, (const void **)&L->conv_w },
		{ "mamba.a_log", "f32", (uint64_t)c->local_mamba_heads * b4, (const void **)&L->a_log },
		{ "mamba.d", "f32", (uint64_t)c->local_mamba_heads * b4, (const void **)&L->d_skip },
		{ "mamba.dt_bias", "f32", (uint64_t)c->local_mamba_heads * b4, (const void **)&L->dt_bias },
		{ "mamba.norm", "bf16", (uint64_t)c->local_d_inner * b2, (const void **)&L->mamba_norm },
	};
	return NemBindPrefixedList(pack, lp, prefix, reqs, 5u);
}

static inline SparkStatus NemBindMoeBlock(
	const SparkNamedPack *pack, SparkWeightdLazyPack *lp, const NemConfig *c,
	const char *prefix, NemLayer *L)
{
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry entry;
	const NemBindReq r_gate = { pack, lp, prefix, "moe.gate", c->n_routed_experts, c->hidden };
	if (NemBindLinear(&r_gate, &L->moe_gate) != SPARK_STATUS_OK) {
		return SPARK_STATUS_PARSE_ERROR;
	}
	snprintf(key, sizeof(key), "%smoe.router_bias", prefix);
	if (SparkNamedPackEntryLoad(pack, key, &entry) == SPARK_STATUS_OK &&
		SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "f32",
			(uint64_t)c->n_routed_experts * sizeof(float), (const void **)&L->router_bias) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	L->has_latent = c->moe_latent_size != 0u ? 1u : 0u;
	if (L->has_latent != 0u) {
		const NemBindReq f1 = { pack, lp, prefix, "moe.fc1_latent", c->moe_latent_size, c->hidden };
		const NemBindReq f2 = { pack, lp, prefix, "moe.fc2_latent", c->hidden, c->moe_latent_size };
		if (NemBindLinear(&f1, &L->fc1_latent) != SPARK_STATUS_OK ||
			NemBindLinear(&f2, &L->fc2_latent) != SPARK_STATUS_OK) {
			return SPARK_STATUS_PARSE_ERROR;
		}
	}
	if (c->share_inter != 0u) {
		const NemBindReq su = { pack, lp, prefix, "share.up_proj", c->local_share_inter, c->hidden };
		const NemBindReq sd = { pack, lp, prefix, "share.down_proj", c->hidden, c->local_share_inter };
		if (NemBindLinear(&su, &L->share_up) != SPARK_STATUS_OK ||
			NemBindLinear(&sd, &L->share_down) != SPARK_STATUS_OK) {
			return SPARK_STATUS_PARSE_ERROR;
		}
	}
	return NemBindMoeExperts(pack, lp, prefix, c, L);
}

static inline SparkStatus NemBindBlock(
	const SparkNamedPack *pack, SparkWeightdLazyPack *lp, const NemConfig *c,
	const char *prefix, NemLayer *L)
{
	char key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	snprintf(key, sizeof(key), "%snorm", prefix);
	if (SparkNamedPackBindSized(pack, lp, NEM_TAG, key, "bf16",
			(uint64_t)c->hidden * sizeof(uint16_t), (const void **)&L->norm) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	if (L->block_type == NEM_BLK_MAMBA) {
		return NemBindMambaBlock(pack, lp, c, prefix, L);
	}
	if (L->block_type == NEM_BLK_ATTN) {
		const NemBindReq rq = { pack, lp, prefix, "attn.q_proj", c->q_width, c->hidden };
		const NemBindReq rk = { pack, lp, prefix, "attn.k_proj", c->kv_width, c->hidden };
		const NemBindReq rv = { pack, lp, prefix, "attn.v_proj", c->kv_width, c->hidden };
		const NemBindReq ro = { pack, lp, prefix, "attn.o_proj", c->hidden, c->q_width };
		if (NemBindLinear(&rq, &L->q_proj) != SPARK_STATUS_OK ||
			NemBindLinear(&rk, &L->k_proj) != SPARK_STATUS_OK ||
			NemBindLinear(&rv, &L->v_proj) != SPARK_STATUS_OK ||
			NemBindLinear(&ro, &L->o_proj) != SPARK_STATUS_OK) {
			return SPARK_STATUS_PARSE_ERROR;
		}
		return SPARK_STATUS_OK;
	}
	if (L->block_type == NEM_BLK_MLP) {
		const NemBindReq ru = { pack, lp, prefix, "mlp.up_proj", c->local_dense_inter, c->hidden };
		const NemBindReq rd = { pack, lp, prefix, "mlp.down_proj", c->hidden, c->local_dense_inter };
		if (NemBindLinear(&ru, &L->mlp_up) != SPARK_STATUS_OK ||
			NemBindLinear(&rd, &L->mlp_down) != SPARK_STATUS_OK) {
			return SPARK_STATUS_PARSE_ERROR;
		}
		return SPARK_STATUS_OK;
	}
	return NemBindMoeBlock(pack, lp, c, prefix, L);
}

static inline SparkStatus NemRunMambaNorm(
	NemState *s, const NemLayer *L, uint32_t rows, SparkGpuStream stream)
{
	const NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	if (NEM_TP <= c->n_groups) {
		if (NemotronHSkl2_nem_mamba_norm_gated_256(
				rows, c->local_groups, 1u, 0u, 1u, stream,
				s->mamba_y_f32, s->mamba_proj_bf16, L->mamba_norm, s->mamba_ng_bf16,
				rows, c->local_d_inner, c->local_proj_dim, c->local_groups, c->eps) != SPARK_GPU_SUCCESS) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		return SPARK_STATUS_OK;
	}
	const uint32_t rep_grp = NEM_TP / c->n_groups;
	const uint32_t g_begin = (b->tp_rank / rep_grp) * rep_grp;
	if (NemotronHSkl2_nem_mamba_norm_gated_sq_256(
			rows, 1u, 1u, 0u, 1u, stream,
			s->mamba_y_f32, s->mamba_proj_bf16, s->mamba_y_f32, s->mamba_sq_local,
			rows, c->local_d_inner, c->local_proj_dim) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (CudaStageRoundNoWire(
			b, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
			rows, 8u, s->mamba_sq_local, s->mamba_sq_all) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (NemotronHSkl2_nem_mamba_norm_gated_apply_256(
			rows, 1u, 1u, 0u, 1u, stream,
			s->mamba_y_f32, s->mamba_sq_all, L->mamba_norm, s->mamba_ng_bf16,
			rows, c->local_d_inner, c->full_group_size, g_begin, rep_grp, c->eps) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemLaunchMambaScan(
	NemState *s, const NemLayer *L, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	const uint32_t seqs = step->sequences, m_idx = L->type_index;
	const uint64_t c_stride = (uint64_t)b->slots * c->local_conv_dim * c->conv_kernel;
	const uint64_t s_stride = (uint64_t)b->slots * c->local_mamba_heads * c->mamba_head_dim * c->ssm_state_size;
	uint16_t *c_st = s->conv_state + (uint64_t)m_idx * c_stride;
	float *s_st = s->ssm_state + (uint64_t)m_idx * s_stride;
	const uint32_t *sl = step->tree != 0u ? step->state_loads : 0;
	const uint32_t *ss = step->tree != 0u ? step->state_saves : 0;
	uint16_t *csnap = step->tree != 0u ? s->conv_snapshots : 0;
	float *ssnap = step->tree != 0u ? s->ssm_snapshots : 0;
	if (NemotronHSkl2_nem_mamba_conv1d_step(
			(c->local_conv_dim + 255u) / 256u, seqs, 1u, 0u, 1u, stream,
			s->mamba_proj_bf16, L->conv_w, L->conv_b, c_st, s->mamba_xbc_bf16,
			step->sequence_of_row, step->sequence_row_begin, step->sequence_row_indices, (const uint32_t *)0,
			sl, ss, csnap, seqs, c->local_conv_dim, c->local_proj_dim, c->local_d_inner,
			step->commit) != SPARK_GPU_SUCCESS ||
		NemotronHSkl2_nem_mamba_ssm_scan(
			c->local_mamba_heads, seqs, 1u, 0u, 1u, stream,
			s->mamba_xbc_bf16, s->mamba_proj_bf16, L->a_log, L->d_skip, L->dt_bias, s_st, s->mamba_y_f32,
			step->sequence_of_row, step->sequence_row_begin, step->sequence_row_indices, (const uint32_t *)0,
			sl, ss, ssnap, seqs, c->local_mamba_heads, c->mamba_head_dim, c->ssm_state_size,
			c->local_groups, c->local_conv_dim, c->local_proj_dim, c->local_d_inner + c->local_conv_dim,
			step->commit, c->dt_min, c->dt_max) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemRunMamba(
	NemState *s, const NemLayer *L, const SparkStageRunnerStep *step, SparkGpuStream stream)
{
	const NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	const uint32_t rows = step->rows, sms = step->multiprocessors;
	const NemLinCall in_c = { s->norm_bf16, s->mamba_proj_bf16, 0, rows, c->hidden, c->local_proj_dim, sms };
	if (NemRunLinear(&L->in_proj, &in_c, stream) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (step->commit == 0u && rows <= NEM_VERIFY_ROWS && s->replay_proj != 0) {
		const uint64_t rep_off = (uint64_t)L->type_index * NEM_VERIFY_ROWS * c->local_proj_dim;
		const size_t rep_bytes = (size_t)((uint64_t)rows * c->local_proj_dim * sizeof(uint16_t));
		if (SparkGpuMemcpyAsync(
				s->replay_proj + rep_off, s->mamba_proj_bf16, rep_bytes,
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	if (NemLaunchMambaScan(s, L, step, stream) != SPARK_STATUS_OK ||
		NemRunMambaNorm(s, L, rows, stream) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const NemLinCall out_c = { s->mamba_ng_bf16, s->proj_bf16, 0, rows, c->local_d_inner, c->hidden, sms };
	if (NemRunLinear(&L->out_proj, &out_c, stream) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return NemMaybeAllReduce(b, s->proj_bf16, rows, stream);
}

static inline SparkStatus NemRunAttn(
	NemState *s, const NemLayer *L, const NemAttnCall *a, SparkGpuStream stream)
{
	const NemConfig *c = &s->cfg;
	const NemLinCall cq = { s->norm_bf16, s->q_bf16, 0, a->rows, c->hidden, c->q_width, a->sms };
	const NemLinCall ck = { s->norm_bf16, s->k_bf16, 0, a->rows, c->hidden, c->kv_width, a->sms };
	const NemLinCall cv = { s->norm_bf16, s->v_bf16, 0, a->rows, c->hidden, c->kv_width, a->sms };
	const NemLinCall co = { s->attn_out_bf16, s->proj_bf16, 0, a->rows, c->q_width, c->hidden, a->sms };
	if (NemRunLinear(&L->q_proj, &cq, stream) != SPARK_STATUS_OK ||
		NemRunLinear(&L->k_proj, &ck, stream) != SPARK_STATUS_OK ||
		NemRunLinear(&L->v_proj, &cv, stream) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (NemotronHSkl2_nem_gqa_store_kv_128(
			a->rows, c->local_q_heads + c->local_kv_heads, 1u, 0u, 1u, stream,
			a->kv_view, s->q_bf16, s->k_bf16, s->v_bf16, s->inv_freq,
			a->seq_of_row, a->rope_pos, a->store_pos,
			a->rows, c->local_q_heads, c->local_kv_heads, c->rotary_dim, c->use_rope,
			NEM_PAGE_SLOTS) != SPARK_GPU_SUCCESS ||
		NemotronHSkl2_nem_gqa_attend_128(
			a->rows, c->local_q_heads, 1u, 0u, 1u, stream,
			a->kv_view, s->q_bf16, a->seq_of_row, a->ctx_len, a->rope_pos,
			a->fork_pos, a->slot_off, s->attn_out_bf16,
			a->rows, c->local_q_heads, c->local_kv_heads, NEM_PAGE_SLOTS,
			c->qk_scale) != SPARK_GPU_SUCCESS ||
		NemRunLinear(&L->o_proj, &co, stream) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return NemMaybeAllReduce(NemBaseC(s), s->proj_bf16, a->rows, stream);
}

static inline SparkStatus NemRunDenseMlp(
	NemState *s, const NemLayer *L, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const NemConfig *c = &s->cfg;
	const uint32_t elems = rows * c->local_dense_inter;
	const NemLinCall cu = { s->norm_bf16, s->dense_act_bf16, 0, rows, c->hidden, c->local_dense_inter, sms };
	const NemLinCall cd = { s->dense_act_bf16, s->proj_bf16, 0, rows, c->local_dense_inter, c->hidden, sms };
	if (elems == 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (NemRunLinear(&L->mlp_up, &cu, stream) != SPARK_STATUS_OK ||
		NemotronHSkl2_nem_relu2_256(
			(elems + 255u) / 256u, 1u, 1u, 0u, 1u, stream,
			s->dense_act_bf16, s->dense_act_bf16, elems) != SPARK_GPU_SUCCESS ||
		NemRunLinear(&L->mlp_down, &cd, stream) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return NemMaybeAllReduce(NemBaseC(s), s->proj_bf16, rows, stream);
}

static inline SparkGpuError NemLaunchMoeExperts(
	const NemState *s, const NemLayer *L, const uint16_t *in_p,
	uint32_t rows, SparkGpuStream sm)
{
	const uint32_t le = s->cfg.local_experts, tk = s->cfg.top_k;
	const uint32_t ed = s->cfg.expert_dim, mi = s->cfg.moe_inter;
	const uint32_t gu = (mi + 15u) / 16u, gd = (ed + 15u) / 16u, rtk = rows * tk;
	uint16_t *ib = s->moe_inter_bf16;
	uint16_t *out_p = L->has_latent != 0u ? s->latent_out_bf16 : s->proj_bf16;
	if (rtk == 0u || gu == 0u || gd == 0u || le == 0u) {
		return SPARK_GPU_ERROR_INVALID_VALUE;
	}
	if (L->moe_codec == NEM_CODEC_BF16) {
		const SparkGpuError e = NemotronHSkl2_nem_moe_relu2_up_bf16(
			rtk, gu, 1u, 0u, 1u, sm, L->moe_up_w, in_p, s->route_idx, ib, rows, le, tk, ed, mi);
		return e != SPARK_GPU_SUCCESS ? e : NemotronHSkl2_nem_moe_relu2_bf16(
			rows, gd, 1u, 0u, 1u, sm, L->moe_down_w, ib, s->route_idx, s->route_wt, out_p, rows, le, tk, ed, mi);
	}
	if (L->moe_codec == NEM_CODEC_FP8_TENSOR) {
		const SparkGpuError e = NemotronHSkl2_nem_moe_relu2_up_fp8(
			rtk, gu, 1u, 0u, 1u, sm, L->moe_up_w, L->moe_up_s, in_p, s->route_idx, ib, rows, le, tk, ed, mi);
		return e != SPARK_GPU_SUCCESS ? e : NemotronHSkl2_nem_moe_relu2_fp8(
			rows, gd, 1u, 0u, 1u, sm, L->moe_down_w, L->moe_down_s, ib, s->route_idx, s->route_wt,
			out_p, rows, le, tk, ed, mi);
	}
	const SparkGpuError e = NemotronHSkl2_nem_moe_relu2_up_nvfp4(
		rtk, gu, 1u, 0u, 1u, sm, L->moe_up_w, L->moe_up_s, in_p, s->route_idx, ib, rows, le, tk, ed, mi);
	return e != SPARK_GPU_SUCCESS ? e : NemotronHSkl2_nem_moe_relu2_nvfp4(
		rows, gd, 1u, 0u, 1u, sm, L->moe_down_w, L->moe_down_s, ib, s->route_idx, s->route_wt,
		out_p, rows, le, tk, ed, mi);
}

static inline SparkStatus NemRunMoeShared(
	NemState *s, const NemLayer *L, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const NemConfig *c = &s->cfg;
	if (c->share_inter == 0u) {
		return SPARK_STATUS_OK;
	}
	const uint32_t sh_elems = rows * c->local_share_inter;
	const uint32_t h_elems = rows * c->hidden;
	const NemLinCall cu = { s->norm_bf16, s->share_act_bf16, 0, rows, c->hidden, c->local_share_inter, sms };
	const NemLinCall cd = { s->share_act_bf16, s->share_out_bf16, 0, rows, c->local_share_inter, c->hidden, sms };
	if (NemRunLinear(&L->share_up, &cu, stream) != SPARK_STATUS_OK ||
		NemotronHSkl2_nem_relu2_256(
			(sh_elems + 255u) / 256u, 1u, 1u, 0u, 1u, stream,
			s->share_act_bf16, s->share_act_bf16, sh_elems) != SPARK_GPU_SUCCESS ||
		NemRunLinear(&L->share_down, &cd, stream) != SPARK_STATUS_OK ||
		NemotronHSkl2_nem_add_bf16_256(
			(h_elems + 255u) / 256u, 1u, 1u, 0u, 1u, stream,
			s->proj_bf16, s->share_out_bf16, h_elems) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemRunMoe(
	NemState *s, const NemLayer *L, uint32_t rows, uint32_t sms, SparkGpuStream stream)
{
	const NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	if (c->n_routed_experts == 0u || c->local_experts == 0u || c->top_k == 0u || c->moe_inter == 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	const uint32_t first_e = b->tp_rank * c->local_experts;
	const NemLinCall cg = { s->norm_bf16, 0, s->router_logits_f32, rows, c->hidden, c->n_routed_experts, sms };
	if (NemRunLinear(&L->moe_gate, &cg, stream) != SPARK_STATUS_OK ||
		NemotronHSkl2_nem_moe_sigmoid_group_topk_256(
			rows, 1u, 1u, 0u, 1u, stream, s->router_logits_f32, L->router_bias,
			s->route_idx, s->route_wt, rows, c->n_routed_experts, c->top_k, c->n_group,
			c->topk_group, c->norm_topk_prob, c->route_scale, first_e, c->local_experts) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	const uint16_t *exp_in = s->norm_bf16;
	if (L->has_latent != 0u) {
		const NemLinCall cf1 = { s->norm_bf16, s->latent_in_bf16, 0, rows, c->hidden, c->moe_latent_size, sms };
		if (NemRunLinear(&L->fc1_latent, &cf1, stream) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		exp_in = s->latent_in_bf16;
	}
	if (NemLaunchMoeExperts(s, L, exp_in, rows, stream) != SPARK_GPU_SUCCESS) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	if (L->has_latent != 0u) {
		const NemLinCall cf2 = { s->latent_out_bf16, s->proj_bf16, 0, rows, c->moe_latent_size, c->hidden, sms };
		if (NemRunLinear(&L->fc2_latent, &cf2, stream) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
	}
	if (NemRunMoeShared(s, L, rows, sms, stream) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	return NemMaybeAllReduce(b, s->proj_bf16, rows, stream);
}

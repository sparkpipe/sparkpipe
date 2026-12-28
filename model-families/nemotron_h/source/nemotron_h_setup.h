#pragma once

#include "nemotron_h_blocks.h"

static inline float NemBitsToFloat(uint32_t bits)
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

static inline float NemReadFloatOpt(const SparkNamedPack *pack, const char *key, float def_val)
{
	uint32_t bits = 0u;
	if (SparkNamedPackConfigU32(pack, key, &bits) == SPARK_STATUS_OK) {
		return NemBitsToFloat(bits);
	}
	return def_val;
}

static inline uint32_t NemAccepts(const SparkStageRunnerConfiguration *cfg)
{
	if (cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_BF16 ||
		cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3) {
		return 1u;
	}
	return cfg->linear_weight_codec == SPARK_WEIGHT_CODEC_NVFP4_E2M1 ? 1u : 0u;
}

static inline bool NemCheckMambaCfg(const NemConfig *c)
{
	if (c->mamba_num_heads == 0u || (c->mamba_num_heads % NEM_TP) != 0u) {
		return false;
	}
	if (c->mamba_head_dim == 0u || c->ssm_state_size == 0u || c->conv_kernel == 0u) {
		return false;
	}
	if (c->n_groups == 0u || ((c->mamba_num_heads * c->mamba_head_dim) % c->n_groups) != 0u) {
		return false;
	}
	return (c->n_groups % NEM_TP) == 0u || (NEM_TP % c->n_groups) == 0u;
}

static inline bool NemCheckAttnShardCfg(const NemConfig *c)
{
	if (c->num_attn_heads == 0u || (c->num_attn_heads % NEM_TP) != 0u || c->num_kv_heads == 0u) {
		return false;
	}
	if (((c->num_kv_heads % NEM_TP) != 0u && (NEM_TP % c->num_kv_heads) != 0u) ||
		c->head_dim == 0u || c->head_dim > NEM_HEAD_DIM) {
		return false;
	}
	return (c->dense_inter % NEM_TP) == 0u &&
		(c->share_inter % NEM_TP) == 0u &&
		(c->n_routed_experts % NEM_TP) == 0u;
}

static inline bool NemCheckFloatRopeCfg(const NemConfig *c)
{
	if (!isfinite(c->eps) || c->eps <= 0.0f || !isfinite(c->route_scale)) {
		return false;
	}
	if (!isfinite(c->dt_min) || !isfinite(c->dt_max) || c->dt_min > c->dt_max) {
		return false;
	}
	if (c->use_rope != 0u) {
		if (c->rotary_dim < 2u || (c->rotary_dim % 2u) != 0u || c->rotary_dim > c->head_dim) {
			return false;
		}
		if (!isfinite(c->rope_theta) || c->rope_theta <= 0.0f) {
			return false;
		}
	}
	if (c->mtp_layers > NEM_MAX_MTP_DEPTH || c->mtp_sublayers > NEM_MAX_MTP_SUBLAYERS) {
		return false;
	}
	return c->mtp_layers == 0u || c->mtp_sublayers > 0u;
}

static inline bool NemCheckMoeCfg(const NemConfig *c)
{
	if (c->n_routed_experts == 0u || c->n_routed_experts > NEM_MAX_EXPERTS) {
		return false;
	}
	if (c->local_experts == 0u || c->moe_inter == 0u) {
		return false;
	}
	if (c->top_k == 0u || c->top_k > NEM_MAX_TOPK || c->top_k > c->n_routed_experts) {
		return false;
	}
	if (c->n_group == 0u || c->n_group > NEM_MAX_GROUPS || (c->n_routed_experts % c->n_group) != 0u) {
		return false;
	}
	return c->topk_group > 0u && c->topk_group <= c->n_group;
}

static inline bool NemCheckActiveBlocks(
	const NemConfig *c, uint32_t mtp_attn, uint32_t mtp_mlp, uint32_t mtp_moe)
{
	if (c->mamba_layers > 0u && c->ssm_state_size > NEM_MAX_SSM_STATE) {
		return false;
	}
	if (c->attn_layers > 0u || mtp_attn > 0u) {
		if (c->head_dim != NEM_HEAD_DIM || c->local_q_heads < c->local_kv_heads) {
			return false;
		}
		if ((c->local_q_heads % c->local_kv_heads) != 0u) {
			return false;
		}
	}
	if ((c->mlp_layers > 0u || mtp_mlp > 0u) && c->local_dense_inter == 0u) {
		return false;
	}
	if ((c->moe_layers > 0u || mtp_moe > 0u) && !NemCheckMoeCfg(c)) {
		return false;
	}
	return true;
}

static inline void NemReadPackFields(const SparkNamedPack *p, NemConfig *c)
{
	c->hidden = NemReadU32Opt(p, "hidden", SPARK_NEMOTRON_H_STAGE_DEFAULT_HIDDEN);
	c->layers = NemReadU32Opt(p, "layers", SPARK_NEMOTRON_H_STAGE_DEFAULT_LAYERS);
	c->vocab = NemReadU32Opt(p, "vocab", SPARK_NEMOTRON_H_STAGE_DEFAULT_VOCAB);
	c->mamba_num_heads = NemReadU32Opt(p, "mamba_num_heads", 128u);
	c->mamba_head_dim = NemReadU32Opt(p, "mamba_head_dim", 64u);
	c->ssm_state_size = NemReadU32Opt(p, "ssm_state_size", 128u);
	c->n_groups = NemReadU32Opt(p, "n_groups", 8u);
	c->conv_kernel = NemReadU32Opt(p, "conv_kernel", 4u);
	c->num_attn_heads = NemReadU32Opt(p, "num_attention_heads", 32u);
	c->num_kv_heads = NemReadU32Opt(p, "num_key_value_heads", 2u);
	c->head_dim = NemReadU32Opt(p, "head_dim", NEM_HEAD_DIM);
	c->use_rope = NemReadU32Opt(p, "use_rope", 0u);
	c->rotary_dim = NemReadU32Opt(p, "rotary_dim", c->use_rope != 0u ? c->head_dim : 0u);
	c->dense_inter = NemReadU32Opt(p, "intermediate_size", 0u);
	c->moe_latent_size = NemReadU32Opt(p, "moe_latent_size", 0u);
	c->moe_inter = NemReadU32Opt(p, "moe_intermediate_size", 0u);
	c->share_inter = NemReadU32Opt(p, "moe_shared_expert_intermediate_size", 0u);
	c->n_routed_experts = NemReadU32Opt(p, "n_routed_experts", 0u);
	c->top_k = NemReadU32Opt(p, "num_experts_per_tok", 0u);
	c->n_group = NemReadU32Opt(p, "n_group", 1u);
	c->topk_group = NemReadU32Opt(p, "topk_group", 1u);
	c->norm_topk_prob = NemReadU32Opt(p, "norm_topk_prob", 1u);
	c->mtp_layers = NemReadU32Opt(p, "mtp_layers", 0u);
	c->mtp_sublayers = NemReadU32Opt(p, "mtp_sublayers", 0u);
	c->mtp_use_repeated = NemReadU32Opt(p, "mtp_use_repeated_layer", 0u);
	c->eps = NemReadFloatOpt(p, "eps_bits", 1.0e-5f);
	c->rope_theta = NemReadFloatOpt(p, "rope_theta_bits", 500000.0f);
	c->route_scale = NemReadFloatOpt(p, "routed_scaling_bits", 1.0f);
	c->dt_min = NemReadFloatOpt(p, "dt_min_bits", 0.0f);
	c->dt_max = NemReadFloatOpt(p, "dt_max_bits", 1.0e30f);
}

static inline void NemDeriveLocalDims(NemConfig *c)
{
	c->local_vocab = c->vocab / NEM_TP;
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
	c->mtp_phys_sublayers = (c->mtp_use_repeated != 0u && c->mtp_layers > 0u)
		? c->mtp_sublayers
		: (c->mtp_layers * c->mtp_sublayers);
}

static inline SparkStatus NemParseBlockTypes(
	NemState *s, const SparkNamedPack *p, uint32_t *mtp_mlp_out, uint32_t *mtp_moe_out)
{
	NemConfig *c = &s->cfg;
	uint32_t tally[4] = { 0u, 0u, 0u, 0u };
	for (uint32_t l = 0u; l < c->layers; ++l) {
		char kname[32];
		snprintf(kname, sizeof(kname), "layer_types_%u", l / 16u);
		const uint32_t word = NemReadU32Opt(p, kname, 0u);
		const uint8_t bt = (uint8_t)((word >> ((l % 16u) * 2u)) & 3u);
		c->block_type[l] = bt;
		tally[bt] += 1u;
	}
	c->mamba_layers = tally[NEM_BLK_MAMBA];
	c->attn_layers = tally[NEM_BLK_ATTN];
	c->mlp_layers = tally[NEM_BLK_MLP];
	c->moe_layers = tally[NEM_BLK_MOE];
	if (c->attn_layers > NEM_MAX_ATTN_LAYERS || c->mamba_layers > NEM_MAX_MAMBA_LAYERS) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	const uint32_t mtp_word = NemReadU32Opt(p, "mtp_types_0", 0u);
	const uint32_t active_subs = c->mtp_layers > 0u ? c->mtp_sublayers : 0u;
	const uint32_t mult = c->mtp_use_repeated != 0u ? 1u : c->mtp_layers;
	uint32_t mtally[4] = { 0u, 0u, 0u, 0u };
	for (uint32_t j = 0u; j < active_subs; ++j) {
		const uint8_t bt = (uint8_t)((mtp_word >> (j * 2u)) & 3u);
		c->mtp_block_type[j] = bt;
		mtally[bt] += 1u;
	}
	if (mtally[NEM_BLK_MAMBA] != 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	s->mtp_attn_count = mtally[NEM_BLK_ATTN] * mult;
	*mtp_mlp_out = mtally[NEM_BLK_MLP];
	*mtp_moe_out = mtally[NEM_BLK_MOE];
	return SPARK_STATUS_OK;
}

static inline void NemSyncRuntimeSpec(NemState *s)
{
	const NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	s->kv_slot_bytes = c->local_kv_heads * c->head_dim * 2u * (uint32_t)sizeof(uint16_t);
	s->kv_page_bytes = s->kv_slot_bytes * NEM_PAGE_SLOTS;
	s->kv_desc = (CudaStageKvViewDesc){
		0u, c->attn_layers, 0u, NEM_PAGE_SLOTS,
		c->attn_layers > 0u ? s->kv_page_bytes : 0u,
		c->attn_layers > 0u ? s->kv_slot_bytes : 0u,
		0u, offsetof(NemState, kv_views), 0
	};
	if (b->spec != 0) {
		s->runtime_spec = *b->spec;
		s->runtime_spec.hidden = c->hidden;
		s->runtime_spec.vocab = c->vocab;
		s->runtime_spec.layers = c->layers;
		s->runtime_spec.epsilon = c->eps;
		s->runtime_spec.kv = c->attn_layers > 0u ? &s->kv_desc : 0;
		s->runtime_spec.kv_count = c->attn_layers > 0u ? 1u : 0u;
		s->pack_state.base.spec = &s->runtime_spec;
	}
}

static inline SparkStatus NemConfigFn(void *model, const SparkStageRunnerConfiguration *cfg)
{
	NemState *s = (NemState *)model;
	NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	const SparkNamedPack *p = &s->pack_state.pack;
	const CudaStagePackCheck checks[] = { { "tp_degree", cfg->tp_degree }, { "tp_rank", cfg->tp_rank } };
	if (CUDA_STAGE_PACK_EXPECT(NEM_TAG, p, checks) != SPARK_STATUS_OK) {
		return SPARK_STATUS_TARGET_MISMATCH;
	}
	if (b->slots > NEM_MAX_SLOTS || b->max_rows > NEM_MAX_STEP_ROWS) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	NemReadPackFields(p, c);
	if (c->hidden == 0u || c->layers == 0u || c->layers > NEM_MAX_LAYERS) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (c->vocab == 0u || (c->vocab % NEM_TP) != 0u) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (!NemCheckMambaCfg(c) || !NemCheckAttnShardCfg(c) || !NemCheckFloatRopeCfg(c)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	NemDeriveLocalDims(c);
	uint32_t mtp_mlp = 0u, mtp_moe = 0u;
	SparkStatus st = NemParseBlockTypes(s, p, &mtp_mlp, &mtp_moe);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	if (!NemCheckActiveBlocks(c, s->mtp_attn_count, mtp_mlp, mtp_moe)) {
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	NemSyncRuntimeSpec(s);
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemHeadFn(void *model, SparkStageRunnerModelGeometry *g)
{
	NemState *s = (NemState *)model;
	const NemConfig *c = &s->cfg;
	const SparkNamedPack *p = &s->pack_state.pack;
	g->hidden = c->hidden;
	g->vocab = c->vocab;
	g->total_layers = c->layers;
	g->layer_count = c->layers;
	g->rms_epsilon = c->eps;
	g->kv_layer_count = c->attn_layers;
	g->kv_layer_page_bytes = c->attn_layers > 0u ? s->kv_page_bytes : 0u;
	g->kv_shard = (SparkKvShard){ 1u, 0u, 1u };
	g->tree_verify = 1u;
	g->head_prenormed = 1u;
	g->logit_softcap = 0.0f;
	g->logit_scale = 1.0f;
	if (SparkNamedPackTensorRange(
			p, NEM_TAG, "embed", "bf16", &g->embed_offset, &g->embed_bytes, &g->embed_rows) != SPARK_STATUS_OK ||
		SparkNamedPackTensorRange(
			p, NEM_TAG, "head", "bf16", &g->head_offset, &g->head_bytes, &g->head_rows) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	if (g->embed_rows != c->local_vocab || g->head_rows != c->local_vocab) {
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	return SPARK_STATUS_OK;
}

static inline uint32_t NemRecurrentPartsFn(const void *model, CudaStageRecurrent *parts)
{
	const NemState *s = (const NemState *)model;
	const NemConfig *c = &s->cfg;
	uint32_t n = 0u;
	if (c->mamba_layers > 0u) {
		parts[n++] = (CudaStageRecurrent){
			(uint8_t *)s->conv_state,
			(uint64_t)c->local_conv_dim * c->conv_kernel * sizeof(uint16_t),
			c->mamba_layers
		};
		parts[n++] = (CudaStageRecurrent){
			(uint8_t *)s->ssm_state,
			(uint64_t)c->local_mamba_heads * c->mamba_head_dim * c->ssm_state_size * sizeof(float),
			c->mamba_layers
		};
	}
	if (s->mtp_attn_count > 0u) {
		parts[n++] = (CudaStageRecurrent){
			(uint8_t *)s->mtp_kv_pool,
			(uint64_t)NEM_MTP_KV_WINDOW * s->kv_slot_bytes,
			s->mtp_attn_count
		};
	}
	return n;
}

static inline uint32_t NemFillStateSlices(
	NemState *s, uint32_t lane, CudaStageSlice *out)
{
	const NemConfig *c = &s->cfg;
	const uint64_t rows = NemBaseC(s)->max_rows;
	const uint64_t slots = lane == 0u ? NemBaseC(s)->slots : 0u;
	const uint64_t b2 = sizeof(uint16_t), b4 = sizeof(float);
	const uint64_t has_m = c->mamba_layers > 0u ? 1u : 0u;
	const uint64_t conv_el = (uint64_t)c->local_conv_dim * c->conv_kernel;
	const uint64_t ssm_el = (uint64_t)c->local_mamba_heads * c->mamba_head_dim * c->ssm_state_size;
	const uint64_t sq_b = (has_m != 0u && NEM_TP > c->n_groups) ? rows * 4u * b4 : 0u;
	uint32_t k = 0u;
	out[k++] = (CudaStageSlice){ (void **)&s->inv_freq, c->use_rope != 0u ? (uint64_t)(c->rotary_dim / 2u) * b4 : 0u };
	out[k++] = (CudaStageSlice){ (void **)&s->conv_state, has_m * c->mamba_layers * slots * conv_el * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->ssm_state, has_m * c->mamba_layers * slots * ssm_el * b4 };
	out[k++] = (CudaStageSlice){ (void **)&s->conv_snapshots, has_m * NEM_SNAP_COUNT * conv_el * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->ssm_snapshots, has_m * NEM_SNAP_COUNT * ssm_el * b4 };
	out[k++] = (CudaStageSlice){
		(void **)&s->replay_proj,
		(lane == 0u ? has_m : 0u) * c->mamba_layers * NEM_VERIFY_ROWS * c->local_proj_dim * b2
	};
	out[k++] = (CudaStageSlice){ (void **)&s->mamba_y_f32, has_m * rows * c->local_d_inner * b4 };
	out[k++] = (CudaStageSlice){ (void **)&s->mamba_sq_local, sq_b };
	out[k++] = (CudaStageSlice){ (void **)&s->mamba_sq_all, sq_b * NEM_TP };
	return k;
}

static inline uint32_t NemFillWorkSlices(NemState *s, CudaStageSlice *out)
{
	const NemConfig *c = &s->cfg;
	const uint64_t rows = NemBaseC(s)->max_rows;
	const uint64_t H = c->hidden, b2 = sizeof(uint16_t);
	const uint64_t has_m = c->mamba_layers > 0u ? 1u : 0u;
	const uint64_t has_a = (c->attn_layers > 0u || s->mtp_attn_count > 0u) ? 1u : 0u;
	uint32_t k = 0u;
	out[k++] = (CudaStageSlice){ (void **)&s->hidden_bf16, rows * H * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->norm_bf16, rows * H * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->proj_bf16, rows * H * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->mamba_proj_bf16, has_m * rows * c->local_proj_dim * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->mamba_xbc_bf16, has_m * rows * c->local_conv_dim * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->mamba_ng_bf16, has_m * rows * c->local_d_inner * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->q_bf16, has_a * rows * c->q_width * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->k_bf16, has_a * rows * c->kv_width * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->v_bf16, has_a * rows * c->kv_width * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->attn_out_bf16, has_a * rows * c->q_width * b2 };
	return k;
}

static inline uint32_t NemFillFfnSlices(NemState *s, CudaStageSlice *out)
{
	const NemConfig *c = &s->cfg;
	const uint64_t rows = NemBaseC(s)->max_rows;
	const uint64_t H = c->hidden, b2 = sizeof(uint16_t), b4 = sizeof(float);
	const uint64_t rtk = rows * (uint64_t)c->top_k;
	uint32_t k = 0u;
	out[k++] = (CudaStageSlice){ (void **)&s->dense_act_bf16, rows * c->local_dense_inter * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->share_act_bf16, rows * c->local_share_inter * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->share_out_bf16, c->local_share_inter > 0u ? rows * H * b2 : 0u };
	out[k++] = (CudaStageSlice){ (void **)&s->latent_in_bf16, rows * c->moe_latent_size * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->latent_out_bf16, rows * c->moe_latent_size * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->router_logits_f32, rows * c->n_routed_experts * b4 };
	out[k++] = (CudaStageSlice){ (void **)&s->route_idx, rtk * sizeof(uint32_t) };
	out[k++] = (CudaStageSlice){ (void **)&s->route_wt, rtk * b4 };
	out[k++] = (CudaStageSlice){ (void **)&s->moe_inter_bf16, rtk * c->moe_inter * b2 };
	return k;
}

static inline uint32_t NemFillMtpBufSlices(
	NemState *s, uint32_t lane, CudaStageSlice *out)
{
	const NemConfig *c = &s->cfg;
	const uint64_t rows = NemBaseC(s)->max_rows;
	const uint64_t slots = lane == 0u ? NemBaseC(s)->slots : 0u;
	const uint64_t H = c->hidden, b2 = sizeof(uint16_t), b4 = sizeof(float);
	const uint64_t has_mtp = c->mtp_layers > 0u ? 1u : 0u;
	const uint64_t l0_mtp = (lane == 0u && has_mtp != 0u) ? 1u : 0u;
	uint32_t k = 0u;
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_slot_anchor_bf16, l0_mtp * slots * H * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_anchor_bf16, l0_mtp * rows * H * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_anchor_seq_u32, l0_mtp * rows * sizeof(uint32_t) };
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_h_bf16, has_mtp * H * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_emb_bf16, has_mtp * H * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_eh_bf16, has_mtp * 2u * H * b2 };
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_logits_f32, has_mtp * c->local_vocab * b4 };
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_val_f32, has_mtp * b4 };
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_maxloc_u64, has_mtp * sizeof(uint64_t) };
	return k;
}

static inline uint32_t NemFillMtpMetaSlices(
	NemState *s, uint32_t lane, CudaStageSlice *out)
{
	const NemConfig *c = &s->cfg;
	const uint64_t slots = lane == 0u ? NemBaseC(s)->slots : 0u;
	const uint64_t has_mtp = c->mtp_layers > 0u ? 1u : 0u;
	const uint64_t l0_mtp = (lane == 0u && has_mtp != 0u) ? 1u : 0u;
	const uint64_t l0_att = (lane == 0u && s->mtp_attn_count > 0u) ? 1u : 0u;
	const uint64_t mtp_kv_b = l0_att * s->mtp_attn_count * slots * NEM_MTP_KV_WINDOW * s->kv_slot_bytes;
	const uint64_t mtp_pt_b = l0_att * slots * (NEM_MTP_KV_WINDOW / NEM_PAGE_SLOTS) * sizeof(uint32_t);
	uint32_t k = 0u;
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_tok_u32, has_mtp * sizeof(uint32_t) };
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_seq_u32, has_mtp * sizeof(uint32_t) };
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_pos_u32, has_mtp * sizeof(uint32_t) };
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_store_u32, has_mtp * sizeof(uint32_t) };
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_ctx_u32, l0_mtp * slots * sizeof(uint32_t) };
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_kv_pool, mtp_kv_b };
	out[k++] = (CudaStageSlice){ (void **)&s->mtp_kv_pt, mtp_pt_b };
	return k;
}

static inline uint64_t NemPlanFn(void *model, uint8_t *base, uint32_t lane)
{
	NemState *s = (NemState *)model;
	CudaStageSlice plan[48];
	uint32_t count = NemFillStateSlices(s, lane, plan);
	count += NemFillWorkSlices(s, plan + count);
	count += NemFillFfnSlices(s, plan + count);
	count += NemFillMtpBufSlices(s, lane, plan + count);
	count += NemFillMtpMetaSlices(s, lane, plan + count);
	return CudaStagePlaceN(plan, count, base);
}

static inline SparkStatus NemUploadFn(void *model)
{
	NemState *s = (NemState *)model;
	const NemConfig *c = &s->cfg;
	const CudaStageState *b = NemBaseC(s);
	s->rope_uploaded = 0u;
	s->mtp_pt_uploaded = 0u;
	s->mtp_anchor_pending = 0u;
	memset(s->mtp_slot_valid, 0, sizeof(s->mtp_slot_valid));
	if (c->use_rope != 0u) {
		const uint32_t half = c->rotary_dim / 2u;
		for (uint32_t i = 0u; i < half; ++i) {
			s->h_inv_freq[i] = (float)(1.0 / pow((double)c->rope_theta, (double)(2u * i) / (double)c->rotary_dim));
		}
	}
	if (s->mtp_attn_count > 0u) {
		const uint32_t pgs = NEM_MTP_KV_WINDOW / NEM_PAGE_SLOTS;
		const uint64_t layer_b = (uint64_t)b->slots * NEM_MTP_KV_WINDOW * s->kv_slot_bytes;
		const SparkKvShard sh = { 1u, 0u, 1u };
		for (uint32_t a = 0u; a < s->mtp_attn_count; ++a) {
			uint8_t *pool = (uint8_t *)s->mtp_kv_pool + (uint64_t)a * layer_b;
			if (LmKvShardViewInitC(
					&s->mtp_kv_views[a], NEM_PAGE_SLOTS, 1u, pool,
					s->mtp_kv_pt, pgs, b->slots, b->slots * pgs, b->kv_error, sh) != 0) {
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			}
		}
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus NemBindMtpSublayer(
	NemState *s, SparkWeightdLazyPack *lp, uint32_t sub_i, uint32_t *ma_i)
{
	const NemConfig *c = &s->cfg;
	const SparkNamedPack *p = &s->pack_state.pack;
	NemMtpSub *ms = &s->mtp[sub_i];
	char prefix[32], key[SPARK_NAMED_PACK_MAX_NAME_BYTES];
	SparkNamedPackEntry entry;
	const uint32_t local_j = sub_i % c->mtp_sublayers;
	const uint32_t bt = c->mtp_block_type[local_j];
	const uint64_t hb = (uint64_t)c->hidden * sizeof(uint16_t);
	snprintf(prefix, sizeof(prefix), "mtp.%u.", sub_i);
	ms->has_fusion = local_j == 0u ? 1u : 0u;
	ms->has_final_norm = (local_j + 1u == c->mtp_sublayers) ? 1u : 0u;
	ms->attn_slot = bt == NEM_BLK_ATTN ? (*ma_i)++ : 0u;
	if (ms->has_fusion != 0u) {
		snprintf(key, sizeof(key), "%senorm", prefix);
		if (SparkNamedPackBindSized(p, lp, NEM_TAG, key, "bf16", hb, (const void **)&ms->enorm) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		snprintf(key, sizeof(key), "%shnorm", prefix);
		if (SparkNamedPackBindSized(p, lp, NEM_TAG, key, "bf16", hb, (const void **)&ms->hnorm) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
		const NemBindReq reh = { p, lp, prefix, "eh_proj", c->hidden, 2u * c->hidden };
		if (NemBindLinear(&reh, &ms->eh_proj) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
	}
	if (ms->has_final_norm != 0u) {
		snprintf(key, sizeof(key), "%sfinal_norm", prefix);
		if (SparkNamedPackEntryLoad(p, key, &entry) == SPARK_STATUS_OK &&
			SparkNamedPackBindSized(p, lp, NEM_TAG, key, "bf16", hb, (const void **)&ms->final_norm) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
	}
	ms->blk.block_type = bt;
	ms->blk.type_index = ms->attn_slot;
	return NemBindBlock(p, lp, c, prefix, &ms->blk);
}

static inline SparkStatus NemBind(void *model, SparkWeightdLazyPack *lp, SparkStageRunnerModelGeometry *geometry)
{
	NemState *s = (NemState *)model;
	const NemConfig *c = &s->cfg;
	const SparkNamedPack *p = &s->pack_state.pack;
	char prefix[32];
	SparkNamedPackEntry entry;
	uint32_t counts[4] = { 0u, 0u, 0u, 0u };
	uint32_t ma_i = 0u;
	(void)geometry;
	if (SparkNamedPackBindSized(p, lp, NEM_TAG, "head_norm", "bf16",
			(uint64_t)c->hidden * sizeof(uint16_t), (const void **)&s->norm_f) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	if (c->mtp_layers > 0u) {
		const char *hk = SparkNamedPackEntryLoad(p, "head_fp8", &entry) == SPARK_STATUS_OK ? "head_fp8" : "head";
		const uint64_t eb = (uint64_t)c->local_vocab * c->hidden * sizeof(uint16_t);
		const NemBindReq rh = { p, lp, "", hk, c->local_vocab, c->hidden };
		if (SparkNamedPackBindSized(
				p, lp, NEM_TAG, "embed", "bf16", eb, (const void **)&s->embed_tokens) != SPARK_STATUS_OK ||
			NemBindLinear(&rh, &s->lm_head) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
		}
	}
	for (uint32_t l = 0u; l < c->layers; ++l) {
		const uint32_t bt = c->block_type[l];
		s->layers[l].block_type = bt;
		s->layers[l].type_index = counts[bt & 3u]++;
		snprintf(prefix, sizeof(prefix), "layers.%u.", l);
		const SparkStatus st = NemBindBlock(p, lp, c, prefix, &s->layers[l]);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
	}
	for (uint32_t sub_i = 0u; sub_i < c->mtp_phys_sublayers; ++sub_i) {
		const SparkStatus st = NemBindMtpSublayer(s, lp, sub_i, &ma_i);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
	}
	return SparkGpuStageAllocate(NemBaseC(s)->spec, model);
}

static inline SparkStatus NemAttachKv(void *model, const SparkStageRunnerKv *kv)
{
	NemState *s = (NemState *)model;
	if (!s) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (s->cfg.attn_layers == 0u) {
		s->pack_state.base.kv_attached = 1u;
		return SPARK_STATUS_OK;
	}
	return CudaStageKvAttachC(NEM_TAG, &s->kv_desc, 1u, model, kv);
}

static inline uint32_t NemReportFieldsFn(const void *model, CudaStageReportField *fields)
{
	const NemState *s = (const NemState *)model;
	const uint32_t inter = s->cfg.moe_inter != 0u ? s->cfg.moe_inter : s->cfg.dense_inter;
	return CudaStageStandardReport(NemBaseC(s), fields, inter, NemBaseC(s)->tp_rank * s->cfg.local_experts);
}

static const SparkGpuStageSpec kNemSpec = {
	.tag = NEM_TAG,
	.report_tag = NEM_REPORT_TAG,
	.tp_degree = NEM_TP,
	.hidden = SPARK_NEMOTRON_H_STAGE_DEFAULT_HIDDEN,
	.vocab = SPARK_NEMOTRON_H_STAGE_DEFAULT_VOCAB,
	.layers = SPARK_NEMOTRON_H_STAGE_DEFAULT_LAYERS,
	.epsilon = 1.0e-5f,
	.pack_alignment = SPARK_NAMED_PACK_ALIGNMENT,
	.has_lanes = 0u,
	.has_pack = 1u,
	.state_bytes = (uint32_t)sizeof(NemState),
	.lane_refusal = SPARK_STATUS_UNSUPPORTED,
	.kv = 0,
	.kv_count = 0u,
	.accepts = NemAccepts,
	.config = NemConfigFn,
	.plan = NemPlanFn,
	.head = NemHeadFn,
	.upload = NemUploadFn,
	.recurrent_parts = NemRecurrentPartsFn,
	.report_fields = NemReportFieldsFn,
};

static inline SparkStatus NemOpen(
	const SparkStageRunnerModelOpen *req, void **model, SparkStageRunnerModelGeometry *geom)
{
	return SparkGpuStageOpen(&kNemSpec, req, model, geom);
}

#pragma once
#include "sparkpipe_pack_arena.h"

#include "sparkpipe_pack_ernie55_ops.h"

typedef SpPackCliArgs ErCli;

static bool er_emit_moe_router(const ErCtx *ctx, const char *lpfx, uint32_t out_l) {
    const SpE55Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden;
    const uint32_t lr = c->moe_latent / ctx->tp;
    char s1[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = true;
    snprintf(s1, sizeof(s1), "%s.block_sparse_moe.gate", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.router", out_l);
    ErDims rdim = { c->experts, H };
    ok = ok && er_stage_router(ctx->w, ctx->ckpt, s1, d1, rdim);
    snprintf(s1, sizeof(s1), "%s.block_sparse_moe.e_score_correction_bias", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.router_bias", out_l);
    ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->experts, 0u, c->experts, 0u);
    snprintf(s1, sizeof(s1), "%s.block_sparse_moe.gate.routed_scaling_factor_param", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.router_scale", out_l);
    ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->experts, 0u, c->experts, 0u);
    snprintf(s1, sizeof(s1), "%s.block_sparse_moe.fc1_latent_proj", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.fc1_latent", out_l);
    ErSlice sl_fc1 = { { c->moe_latent, H }, { 0u, 0u }, { c->moe_latent, H }, SP_FP8_E4M3_GROUP };
    ok = ok && er_emit_fp(ctx->w, ctx->ckpt, s1, d1, &sl_fc1);
    snprintf(s1, sizeof(s1), "%s.block_sparse_moe.latent_norm.weight", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.latent_norm", out_l);
    ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, c->moe_latent, 1u, 0u, c->moe_latent, true);
    snprintf(s1, sizeof(s1), "%s.block_sparse_moe.fc2_latent_proj", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.fc2_latent", out_l);
    ErSlice sl_fc2 = { { H, c->moe_latent }, { 0u, ctx->rank * lr }, { H, lr }, SP_FP8_E4M3_GROUP };
    return ok && er_emit_fp(ctx->w, ctx->ckpt, s1, d1, &sl_fc2);
}

static bool er_emit_ffn_pair(const ErCtx *ctx, uint32_t inter, const char *const src_p[3], const char *gu_dst,
                             const char *dn_dst) {
    const uint32_t H = ctx->cfg->hidden;
    const uint32_t shard = inter / ctx->tp;
    ErNames gu_nm = { src_p[0], src_p[1] };
    ErSlice sl_gu = { { inter, H }, { ctx->rank * shard, 0u }, { shard, H }, SP_FP8_E4M3_GROUP };
    if (!er_stage_gate_up(ctx->w, ctx->ckpt, &gu_nm, gu_dst, &sl_gu)) {
        return false;
    }
    ErSlice sl_dn = { { H, inter }, { 0u, ctx->rank * shard }, { H, shard }, SP_FP8_E4M3_GROUP };
    return er_emit_fp(ctx->w, ctx->ckpt, src_p[2], dn_dst, &sl_dn);
}

static bool er_emit_moe_shared(const ErCtx *ctx, const char *lpfx, uint32_t out_l) {
    char s1[SP_NAME_CAP];
    char s2[SP_NAME_CAP];
    char s3[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    if (!er_emit_moe_router(ctx, lpfx, out_l)) {
        return false;
    }
    snprintf(s1, sizeof(s1), "%s.block_sparse_moe.shared_experts.w1", lpfx);
    snprintf(s2, sizeof(s2), "%s.block_sparse_moe.shared_experts.w3", lpfx);
    snprintf(s3, sizeof(s3), "%s.block_sparse_moe.shared_experts.w2", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.shared_gate_up", out_l);
    snprintf(d2, sizeof(d2), "layers.%u.shared_down", out_l);
    const char *const src_p[3] = { s1, s2, s3 };
    return er_emit_ffn_pair(ctx, ctx->cfg->shared_inter, src_p, d1, d2);
}

static bool er_emit_moe(const ErCtx *ctx, const char *lpfx, uint32_t out_l) {
    const SpE55Cfg *c = ctx->cfg;
    const uint32_t le = c->experts / ctx->tp;
    const uint32_t exp0 = ctx->rank * le;
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    if (!er_emit_moe_shared(ctx, lpfx, out_l)) {
        return false;
    }
    snprintf(d1, sizeof(d1), "layers.%u.moe_w1", out_l);
    ErExpSpec sp1 = { lpfx, "w1", d1, exp0, le, c->moe_inter, c->moe_latent, ctx->mxfp4 };
    if (!er_emit_experts(ctx->w, ctx->ckpt, &sp1)) {
        return false;
    }
    snprintf(d1, sizeof(d1), "layers.%u.moe_w3", out_l);
    ErExpSpec sp3 = { lpfx, "w3", d1, exp0, le, c->moe_inter, c->moe_latent, ctx->mxfp4 };
    if (!er_emit_experts(ctx->w, ctx->ckpt, &sp3)) {
        return false;
    }
    snprintf(d1, sizeof(d1), "layers.%u.moe_w2", out_l);
    ErExpSpec sp2 = { lpfx, "w2", d1, exp0, le, c->moe_latent, c->moe_inter, ctx->mxfp4 };
    return er_emit_experts(ctx->w, ctx->ckpt, &sp2);
}

static bool er_emit_hca_comp(const ErCtx *ctx, const char *lpfx, uint32_t l) {
    const SpE55Cfg *c = ctx->cfg;
    char s1[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = true;
    snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.compressor.linear_wkv.weight", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.comp_wkv", l);
    ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, s1, d1, c->hca_dim, c->hidden, 0u, c->hca_dim);
    snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.compressor.linear_wgate.weight", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.comp_wgate", l);
    ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, s1, d1, c->hca_dim, c->hidden, 0u, c->hca_dim);
    snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.compressor.ape", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.comp_ape", l);
    ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->swa * c->hca_dim, 0u, c->swa * c->hca_dim, 0u);
    snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.compressor.norm.weight", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.comp_norm", l);
    return ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, c->hca_dim, 1u, 0u, c->hca_dim, true);
}

typedef struct {
    const char *lpfx;
    uint32_t l;
} ErLyr;

static bool er_emit_l_fp(const ErCtx *ctx, ErLyr ly,
    const char *s_sfx, const char *d_sfx, const ErSlice *sl) {
    char s1[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s1, sizeof(s1), "%s.%s", ly.lpfx, s_sfx);
    snprintf(d1, sizeof(d1), "layers.%u.%s", ly.l, d_sfx);
    return er_emit_fp(ctx->w, ctx->ckpt, s1, d1, sl);
}

static bool er_emit_hca_qkv(const ErCtx *ctx, const char *lpfx, uint32_t l) {
    const SpE55Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden;
    const uint32_t lh = c->heads / ctx->tp;
    const uint32_t h0 = ctx->rank * lh;
    char s1[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    const ErSlice sl_qa = { { c->q_lora, H }, { 0u, 0u }, { c->q_lora, H }, SP_FP8_E4M3_GROUP };
    const ErSlice sl_qb = { { c->heads * c->hca_dim, c->q_lora }, { h0 * c->hca_dim, 0u }, { lh * c->hca_dim,
        c->q_lora }, SP_FP8_E4M3_GROUP };
    const ErSlice sl_kv = { { c->hca_dim, H }, { 0u, 0u }, { c->hca_dim, H }, SP_FP8_E4M3_GROUP };
    bool ok = er_emit_l_fp(ctx, (ErLyr){ lpfx, l }, "self_attn.linear_q_down_proj", "q_a", &sl_qa);
    snprintf(s1, sizeof(s1), "%s.self_attn.q_layernorm.weight", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.q_a_norm", l);
    ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, c->q_lora, 1u, 0u, c->q_lora, true);
    ok = ok && er_emit_l_fp(ctx, (ErLyr){ lpfx, l }, "self_attn.linear_q_up_proj", "q_b", &sl_qb);
    ok = ok && er_emit_l_fp(ctx, (ErLyr){ lpfx, l }, "self_attn.linear_kv_proj", "kv_a", &sl_kv);
    snprintf(s1, sizeof(s1), "%s.self_attn.kv_layernorm.weight", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.kv_norm", l);
    ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, c->hca_dim, 1u, 0u, c->hca_dim, true);
    snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.attn_sink", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.attn_sink", l);
    return ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->heads, h0, lh, 0u);
}

static bool er_emit_hca_attn(const ErCtx *ctx, const char *lpfx, uint32_t l) {
    const SpE55Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden;
    const uint32_t o_w = c->o_groups * c->o_lora;
    const uint32_t o_sl = o_w / ctx->tp;
    const uint32_t o_off = ctx->rank * o_sl;
    const uint32_t grp_in = (c->heads * c->hca_dim) / c->o_groups;
    const uint32_t grp = ctx->tp > c->o_groups ? (ctx->rank / 2u) : (ctx->rank * (c->o_groups / ctx->tp));
    const uint32_t wo_r = ctx->tp > c->o_groups ? c->o_lora : o_sl;
    const uint32_t wo_c0 = ctx->tp > c->o_groups ? ((ctx->rank % 2u) * (grp_in / 2u)) : 0u;
    const uint32_t wo_nc = ctx->tp > c->o_groups ? (grp_in / 2u) : grp_in;
    char s1[SP_NAME_CAP];
    char s2[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = er_emit_hca_qkv(ctx, lpfx, l) && er_emit_hca_comp(ctx, lpfx, l);
    snprintf(s1, sizeof(s1), "%s.self_attn.linear_o_group_proj", lpfx);
    snprintf(s2, sizeof(s2), "%s.self_attn.linear_o_group_proj_scale_inv", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.wo_a", l);
    ErNames wo_nm = { s1, s2 };
    ErSlice sl_woa = { { o_w, grp_in }, { grp * c->o_lora, wo_c0 }, { wo_r, wo_nc }, SP_FP8_E4M3_GROUP };
    ok = ok && er_stage_fp_raw(ctx->w, ctx->ckpt, &wo_nm, d1, &sl_woa);
    const ErSlice sl_og = { { o_w, c->q_lora }, { o_off, 0u }, { o_sl, c->q_lora }, SP_FP8_E4M3_GROUP };
    const ErSlice sl_wob = { { H, o_w }, { 0u, o_off }, { H, o_sl }, SP_FP8_E4M3_GROUP };
    return ok && er_emit_l_fp(ctx, (ErLyr){ lpfx, l }, "self_attn.gate_proj", "o_gate", &sl_og) &&
        er_emit_l_fp(ctx, (ErLyr){ lpfx, l }, "self_attn.o_proj", "wo_b", &sl_wob);
}

static bool er_emit_dsa_fi(const ErCtx *ctx, const char *lpfx, uint32_t l) {
    const SpE55Cfg *c = ctx->cfg;
    char s1[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.indexer.linear_gate.weight", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.fi_gate", l);
    bool ok = SpInk2EmitBf16RowSlice(ctx->w, ctx->fi, s1, d1, c->idx_heads, c->hidden, 0u, c->idx_heads);
    snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.indexer.flashindexer_bias", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.fi_bias", l);
    return ok && SpR1EmitF32(ctx->w, ctx->fi, s1, d1, c->idx_heads, 0u, c->idx_heads, 0u);
}

static bool er_emit_dsa_indexer(const ErCtx *ctx, const char *lpfx, uint32_t l) {
    const SpE55Cfg *c = ctx->cfg;
    char s1[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = true;
    snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.indexer.wq_b", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.index_q", l);
    ErSlice sl_iq = { { c->idx_heads * c->idx_dim, c->q_lora }, { 0u, 0u }, { c->idx_heads * c->idx_dim,
        c->q_lora }, SP_FP8_E4M3_GROUP };
    ok = ok && er_emit_fp(ctx->w, ctx->ckpt, s1, d1, &sl_iq);
    snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.indexer.wk.weight", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.index_k", l);
    ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, s1, d1, c->idx_dim, c->hidden, 0u, c->idx_dim);
    snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.indexer.k_norm.weight", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.index_k_norm", l);
    ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->idx_dim, 0u, c->idx_dim, 0u);
    snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.indexer.k_norm.bias", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.index_k_bias", l);
    ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->idx_dim, 0u, c->idx_dim, 0u);
    snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.indexer.weights_proj.weight", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.index_weights", l);
    ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, s1, d1, c->idx_heads, c->hidden, 0u, c->idx_heads);
    return ok && (!ctx->fi || er_emit_dsa_fi(ctx, lpfx, l));
}

static bool er_emit_dsa_qkv(const ErCtx *ctx, const char *lpfx, uint32_t l) {
    const SpE55Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden;
    const uint32_t lh = c->heads / ctx->tp;
    const uint32_t h0 = ctx->rank * lh;
    const uint32_t mla_qk = c->mla_nope + c->rope_dim;
    const uint32_t slot = c->kv_lora + c->rope_dim;
    char s1[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = true;
    snprintf(s1, sizeof(s1), "%s.self_attn.q_a_proj", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.q_a", l);
    ErSlice sl_qa = { { c->q_lora, H }, { 0u, 0u }, { c->q_lora, H }, SP_FP8_E4M3_GROUP };
    ok = ok && er_emit_fp(ctx->w, ctx->ckpt, s1, d1, &sl_qa);
    snprintf(s1, sizeof(s1), "%s.self_attn.q_a_layernorm.weight", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.q_a_norm", l);
    ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, c->q_lora, 1u, 0u, c->q_lora, true);
    snprintf(s1, sizeof(s1), "%s.self_attn.q_b_proj", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.q_b", l);
    ErSlice sl_qb = { { c->heads * mla_qk, c->q_lora }, { h0 * mla_qk, 0u }, { lh * mla_qk, c->q_lora },
        SP_FP8_E4M3_GROUP };
    ok = ok && er_emit_fp(ctx->w, ctx->ckpt, s1, d1, &sl_qb);
    snprintf(s1, sizeof(s1), "%s.self_attn.kv_a_proj_with_mqa", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.kv_a", l);
    ErDims kv_dim = { slot, H };
    ok = ok && er_stage_dsa_kva(ctx->w, ctx->ckpt, s1, d1, kv_dim);
    snprintf(s1, sizeof(s1), "%s.self_attn.kv_a_layernorm.weight", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.kv_norm", l);
    return ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, c->kv_lora, 1u, 0u, c->kv_lora, true);
}

static bool er_emit_dsa_attn(const ErCtx *ctx, const char *lpfx, uint32_t l) {
    const SpE55Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden;
    const uint32_t lh = c->heads / ctx->tp;
    const uint32_t h0 = ctx->rank * lh;
    char s1[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = er_emit_dsa_qkv(ctx, lpfx, l);
    snprintf(s1, sizeof(s1), "%s.self_attn.kv_b_proj", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.uk", l);
    snprintf(d2, sizeof(d2), "layers.%u.uv", l);
    ok = ok && SpE55EmitDsaKvB(ctx->w, ctx->ckpt, s1, d1, d2, c->heads, h0, lh, c->mla_nope, c->mla_v, c->kv_lora);
    snprintf(s1, sizeof(s1), "%s.self_attn.core_attention.softmax_offset", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.attn_sink", l);
    ok = ok && SpR1EmitF32(ctx->w, ctx->ckpt, s1, d1, c->heads, h0, lh, 0u);
    snprintf(s1, sizeof(s1), "%s.self_attn.gate_proj", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.o_gate", l);
    ErSlice sl_og = { { c->heads * c->mla_v, c->q_lora }, { h0 * c->mla_v, 0u }, { lh * c->mla_v, c->q_lora },
        SP_FP8_E4M3_GROUP };
    ok = ok && er_emit_fp(ctx->w, ctx->ckpt, s1, d1, &sl_og);
    snprintf(s1, sizeof(s1), "%s.self_attn.o_proj", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.wo_b", l);
    ErSlice sl_wob = { { H, c->heads * c->mla_v }, { 0u, h0 * c->mla_v }, { H, lh * c->mla_v }, SP_FP8_E4M3_GROUP };
    ok = ok && er_emit_fp(ctx->w, ctx->ckpt, s1, d1, &sl_wob);
    return ok && er_emit_dsa_indexer(ctx, lpfx, l);
}

static bool er_emit_layer_base(const ErCtx *ctx, const char *lpfx, uint32_t l) {
    const SpE55Cfg *c = ctx->cfg;
    const uint32_t H = c->hidden;
    const uint32_t lh = c->heads / ctx->tp;
    const uint32_t h0 = ctx->rank * lh;
    const uint32_t hc_flat = c->hc_mult * H;
    char s1[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = true;
    snprintf(s1, sizeof(s1), "%s.input_layernorm.weight", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.input_norm", l);
    ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, H, 1u, 0u, H, true);
    snprintf(s1, sizeof(s1), "%s.post_attention_layernorm.weight", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.post_norm", l);
    ok = ok && SpR1EmitBf16Rows(ctx->w, ctx->ckpt, s1, d1, H, 1u, 0u, H, true);
    snprintf(s1, sizeof(s1), "%s.self_attention_hyper_connection", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.attn_hc", l);
    ok = ok && er_emit_hc_triplet(ctx->w, ctx->ckpt, s1, d1, hc_flat);
    snprintf(s1, sizeof(s1), "%s.mlp_hyper_connection", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.ffn_hc", l);
    ok = ok && er_emit_hc_triplet(ctx->w, ctx->ckpt, s1, d1, hc_flat);
    snprintf(s1, sizeof(s1), "%s.self_attn.vha_postmix_U", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.vha_u", l);
    ok = ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, s1, d1, c->heads, c->vha_rank, h0, lh);
    snprintf(s1, sizeof(s1), "%s.self_attn.vha_postmix_V", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.vha_v", l);
    return ok && SpInk2EmitBf16RowSlice(ctx->w, ctx->ckpt, s1, d1, c->heads, c->vha_rank, h0, lh);
}

static bool er_emit_dense_ffn(const ErCtx *ctx, const char *lpfx, uint32_t l) {
    char s1[SP_NAME_CAP];
    char s2[SP_NAME_CAP];
    char s3[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    char d2[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    snprintf(s1, sizeof(s1), "%s.mlp.gate_proj", lpfx);
    snprintf(s2, sizeof(s2), "%s.mlp.up_proj", lpfx);
    snprintf(s3, sizeof(s3), "%s.mlp.down_proj", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.ffn_gate_up", l);
    snprintf(d2, sizeof(d2), "layers.%u.ffn_down", l);
    const char *const src_p[3] = { s1, s2, s3 };
    return er_emit_ffn_pair(ctx, ctx->cfg->dense_inter, src_p, d1, d2);
}

static bool er_emit_layer(const ErCtx *ctx, uint32_t l) {
    char lpfx[64];
    snprintf(lpfx, sizeof(lpfx), "model.layers.%u", l);
    if (!er_emit_layer_base(ctx, lpfx, l)) {
        return false;
    }
    bool attn_ok = SparkErnie55IsDsa(l) == 0u ? er_emit_hca_attn(ctx, lpfx, l) : er_emit_dsa_attn(ctx, lpfx, l);
    if (!attn_ok) {
        return false;
    }
    if (l == 0u) {
        return er_emit_dense_ffn(ctx, lpfx, l);
    }
    return er_emit_moe(ctx, lpfx, l);
}

static bool er_emit_rank_head(SpRankWriter *w, const ErCtx *base) {
    const SpE55Cfg *c = base->cfg;
    const uint32_t lv = c->vocab / base->tp;
    const uint32_t hc_flat = c->hc_mult * c->hidden;
    bool ok = SpInk2EmitBf16RowSlice(w, base->ckpt, "model.embed_tokens.weight", "embed", c->vocab, c->hidden,
                                     base->rank * lv, lv);
    ok = ok && SpInk2EmitBf16RowSlice(w, base->ckpt, "lm_head.weight", "head", c->vocab, c->hidden,
                                      base->rank * lv, lv);
    ok = ok && SpR1EmitF32(w, base->ckpt, "model.norm.weight", "head_norm", c->hidden, 0u, c->hidden, 0u);
    ok = ok && er_emit_rope_tables(w, c, true);
    ok = ok && SpEmitTranspose(w, base->ckpt, "model.mhc_contract.hc_head_fn", "mhc_contract_fn", hc_flat, c->hc_mult,
                               false);
    ok = ok && SpR1EmitF32(w, base->ckpt, "model.mhc_contract.hc_head_base", "mhc_contract_base", c->hc_mult, 0u,
                           c->hc_mult, 0u);
    ok = ok && SpR1EmitF32(w, base->ckpt, "model.mhc_contract.hc_head_scale", "mhc_contract_scale", 1u, 0u, 1u, 0u);
    ok = ok && SpR1EmitF32(w, base->ckpt, "model.lm_head.multimax_ranges", "multimax_ranges", 4u, 0u, 4u, 0u);
    return ok && SpR1EmitF32(w, base->ckpt, "model.lm_head.multimax_ts", "multimax_ts", 4u, 0u, 4u, 0u);
}

static bool er_finish_rank(SpRankWriter *w, const ErCtx *base, bool ok) {
    const SpE55Cfg *c = base->cfg;
    const char *codec = base->mxfp4 ? "mxfp4" : "fp8";
    const uint32_t lv = c->vocab / base->tp;
    const uint32_t le = c->experts / base->tp;
    uint32_t hca_n = 0u;
    uint32_t dsa_n = 0u;
    char cfg[1024];
    for (uint32_t l = 0u; l < c->layers; ++l) {
        if (SparkErnie55IsDsa(l) != 0u) {
            dsa_n++;
        } else {
            hca_n++;
        }
    }
    snprintf(cfg, sizeof(cfg),
             "\"tp_degree\":%u,\"tp_rank\":%u,\"hidden\":%u,\"layers\":%u,\"hca_layers\":%u,\"dsa_layers\":%u,"
             "\"vocab_rows\":%u,\"dense_rows\":%u,\"shared_rows\":%u,\"latent_rows\":%u,\"experts\":%u,"
             "\"local_experts\":%u,\"expert_first\":%u,\"top_k\":%u,\"moe_intermediate\":%u,\"has_flashindexer\":%u,"
             "\"expert_codec\":\"%s\"",
             base->tp, base->rank, c->hidden, c->layers, hca_n, dsa_n, lv, c->dense_inter / base->tp,
             c->shared_inter / base->tp, c->moe_latent / base->tp, c->experts, le, base->rank * le, c->top_k,
             c->moe_inter, base->fi != NULL ? 1u : 0u, codec);
    if (ok) {
        ok = SpWriterFinalizeJson(w, cfg, codec);
        if (ok) {
            printf("WROTE %s tensors=%zu codec=%s flashindexer=%u\n", w->final_path, w->entry_count, codec,
                   base->fi != NULL ? 1u : 0u);
        }
    }
    if (!ok) {
        SpWriterCleanupPayload(w);
    }
    sp_writer_destroy(w);
    return ok;
}

static bool er_pack_rank(const ErCtx *base, const char *out_dir, const char *pack_name) {
    SpRankWriter w;
    const char *codec = base->mxfp4 ? "mxfp4" : "fp8";
    memset(&w, 0, sizeof(w));
    w.rank = base->rank;
    snprintf(w.final_path, sizeof(w.final_path), "%s/%s.%s.tp%u.rank%02u.pack", out_dir, pack_name, codec, base->tp,
             base->rank);
    snprintf(w.payload_path, sizeof(w.payload_path), "%s/%s.%s.tp%u.rank%02u.pack.payload", out_dir, pack_name, codec,
             base->tp, base->rank);
    w.payload_fp = fopen(w.payload_path, "wb");
    bool ok = w.payload_fp != NULL && er_emit_rank_head(&w, base);
    ErCtx ctx = *base;
    ctx.w = &w;
    for (uint32_t l = 0u; ok && l < base->cfg->layers; ++l) {
        ok = er_emit_layer(&ctx, l);
    }
    return er_finish_rank(&w, base, ok);
}

static bool er_parse_cli(int32_t argc, char **argv, ErCli *cli) {
    SpPackCliCommon c = { 0 };
    if (!sp_pack_parse_cli(argc, argv, "pack-ernie55", "ernie55_flash", &c)) {
        return false;
    }
    *cli = (ErCli){ c.source_dir, c.out_dir, c.pack_name, c.tp, c.rank };
    return true;
}

static bool er_valid_tp(const SpE55Cfg *cfg, uint32_t tp) {
    bool og_ok = tp > cfg->o_groups ? (cfg->o_groups == tp / 2u) : (cfg->o_groups % tp) == 0u;
    if (!og_ok || (cfg->vocab % tp) != 0u || (cfg->experts % tp) != 0u) {
        return false;
    }
    if ((cfg->heads % tp) != 0u || (cfg->dense_inter % tp) != 0u) {
        return false;
    }
    return (cfg->shared_inter % tp) == 0u && (cfg->moe_latent % tp) == 0u;
}

static bool er_run_ranks(const ErCli *cli, const SpE55Cfg *cfg, const SpCheckpoint *ckpt, const SpCheckpoint *fi) {
    const SpTensorMeta *e0 = SpFindTensor(ckpt, "model.layers.1.block_sparse_moe.experts.0.w1.weight");
    bool is_mxfp4 = e0 != NULL && e0->dtype == SP_DTYPE_U8;
    uint32_t r_beg = cli->only_rank >= 0 ? (uint32_t)cli->only_rank : 0u;
    uint32_t r_end = cli->only_rank >= 0 ? (uint32_t)cli->only_rank + 1u : cli->tp;
    bool ok = true;
    for (uint32_t r = r_beg; ok && r < r_end; ++r) {
        sp_pack_arena_reset(&g_e55_ar);
        ErCtx ctx = { NULL, ckpt, fi, cfg, r, cli->tp, is_mxfp4 };
        ok = er_pack_rank(&ctx, cli->out_dir, cli->pack_name);
    }
    return ok;
}

static int32_t SpCmdPackErnie55(int32_t argc, char **argv) {
    ErCli cli = { NULL, NULL, "ernie55_flash", 16u, -1 };
    if (!er_parse_cli(argc, argv, &cli)) {
        return 2;
    }
    SpE55Cfg cfg;
    if (!er_parse_config(cli.source_dir, &cfg)) {
        return 1;
    }
    if (!er_valid_tp(&cfg, cli.tp)) {
        fprintf(stderr, "sparkpipe_pack pack-ernie55: invalid tp=%u rank=%" PRId32 " for ERNIE 5.5 geometry\n",
            cli.tp,
                cli.only_rank);
        return 1;
    }
    SpCheckpoint ckpt;
    SpCheckpoint fi_ckpt;
    memset(&ckpt, 0, sizeof(ckpt));
    memset(&fi_ckpt, 0, sizeof(fi_ckpt));
    if (!SpCheckpointLoad(cli.source_dir, &ckpt)) {
        return 1;
    }
    char fi_dir[SP_PATH_CAP];
    char fi_file[SP_PATH_CAP + 32];
    snprintf(fi_dir, sizeof(fi_dir), "%s/flashindexer", cli.source_dir);
    snprintf(fi_file, sizeof(fi_file), "%s/flashindexer.safetensors", fi_dir);
    bool has_fi = SparkPathExists(fi_file) && SpCheckpointLoad(fi_dir, &fi_ckpt);
    bool ok = sp_pack_arena_init(&g_e55_ar, 0u) && SpMakeDirs(cli.out_dir) &&
        er_run_ranks(&cli, &cfg, &ckpt, has_fi ? &fi_ckpt : NULL);
    sp_pack_arena_destroy(&g_e55_ar);
    if (has_fi) {
        SpCheckpointDestroy(&fi_ckpt);
    }
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}

static bool er_emit_mtp_head(SpRankWriter *w, const SpCheckpoint *ckpt, const SpE55Cfg *c) {
    const uint32_t hc_flat = c->hc_mult * c->hidden;
    bool ok = er_emit_rope_tables(w, c, false);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, "model.embed_tokens.weight", "target.embed", c->vocab, c->hidden, 0u,
                                      c->vocab);
    ok = ok && SpInk2EmitBf16RowSlice(w, ckpt, "lm_head.weight", "target.head", c->vocab, c->hidden, 0u, c->vocab);
    ok = ok && SpR1EmitF32(w, ckpt, "model.lm_head.multimax_ranges", "multimax_ranges", 4u, 0u, 4u, 0u);
    ok = ok && SpR1EmitF32(w, ckpt, "model.lm_head.multimax_ts", "multimax_ts", 4u, 0u, 4u, 0u);
    ErSlice sl_fp = { { c->hidden, c->mtp_taps * c->hidden }, { 0u, 0u }, { c->hidden, c->mtp_taps * c->hidden },
        SP_FP8_E4M3_GROUP };
    ok = ok && er_emit_fp(w, ckpt, "model.mtp.feature_projection", "feature_projection", &sl_fp);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, "model.mtp.feature_norm.weight", "feature_norm", c->hidden, 1u, 0u,
        c->hidden,
                                true);
    ok = ok && SpEmitTranspose(w, ckpt, "model.mtp.mhc_contract.hc_head_fn", "mhc_contract_fn", hc_flat, c->hc_mult,
                               false);
    ok = ok && SpR1EmitF32(w, ckpt, "model.mtp.mhc_contract.hc_head_base", "mhc_contract_base", c->hc_mult, 0u,
                           c->hc_mult, 0u);
    ok = ok && SpR1EmitF32(w, ckpt, "model.mtp.mhc_contract.hc_head_scale", "mhc_contract_scale", 1u, 0u, 1u, 0u);
    ok = ok && SpR1EmitBf16Rows(w, ckpt, "model.mtp.norm.weight", "final_norm", c->hidden, 1u, 0u, c->hidden, true);
    ok = ok && SpEmitTranspose(w, ckpt, "model.mtp.markov_head.markov_w1.weight", "markov_w1", c->mtp_markov,
        c->vocab,
                               true);
    return ok && SpInk2EmitBf16RowSlice(w, ckpt, "model.mtp.markov_head.markov_w2.weight", "markov_w2", c->vocab,
                                        c->mtp_markov, 0u, c->vocab);
}

static bool er_emit_mtp_attn(const ErCtx *ctx, const char *lpfx, uint32_t l) {
    const SpE55Cfg *c = ctx->cfg;
    const uint32_t o_w = c->o_groups * c->o_lora;
    const uint32_t grp_in = (c->heads * c->hca_dim) / c->o_groups;
    char s1[SP_NAME_CAP];
    char s2[SP_NAME_CAP];
    char d1[SPARK_NAMED_PACK_MAX_NAME_BYTES];
    bool ok = er_emit_hca_qkv(ctx, lpfx, l);
    snprintf(s1, sizeof(s1), "%s.self_attn.linear_o_group_proj", lpfx);
    snprintf(s2, sizeof(s2), "%s.self_attn.linear_o_group_proj_scale_inv", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.wo_a", l);
    ErNames wo_nm = { s1, s2 };
    ErSlice sl_woa = { { o_w, grp_in }, { 0u, 0u }, { o_w, grp_in }, SP_FP8_E4M3_GROUP };
    ok = ok && er_stage_fp_raw(ctx->w, ctx->ckpt, &wo_nm, d1, &sl_woa);
    snprintf(s1, sizeof(s1), "%s.self_attn.gate_proj", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.o_gate", l);
    ErSlice sl_og = { { o_w, c->q_lora }, { 0u, 0u }, { o_w, c->q_lora }, SP_FP8_E4M3_GROUP };
    ok = ok && er_emit_fp(ctx->w, ctx->ckpt, s1, d1, &sl_og);
    snprintf(s1, sizeof(s1), "%s.self_attn.o_proj", lpfx);
    snprintf(d1, sizeof(d1), "layers.%u.wo_b", l);
    ErSlice sl_wob = { { c->hidden, o_w }, { 0u, 0u }, { c->hidden, o_w }, SP_FP8_E4M3_GROUP };
    return ok && er_emit_fp(ctx->w, ctx->ckpt, s1, d1, &sl_wob);
}

static bool er_emit_mtp_layer(const ErCtx *ctx, uint32_t l) {
    char lpfx[64];
    snprintf(lpfx, sizeof(lpfx), "model.mtp.%u", l);
    if (!er_emit_layer_base(ctx, lpfx, l)) {
        return false;
    }
    if (!er_emit_mtp_attn(ctx, lpfx, l)) {
        return false;
    }
    return er_emit_moe(ctx, lpfx, l);
}

static bool er_parse_dspark_cli(int32_t argc, char **argv, ErCli *cli) {
    for (int32_t i = 0; i < argc; i += 2) {
        if (i + 1 >= argc) {
            fprintf(stderr, "sparkpipe_pack pack-ernie55-dspark: unexpected argument %s\n", argv[i]);
            return false;
        }
        if (strcmp(argv[i], "--source") == 0) {
            cli->source_dir = argv[i + 1];
        } else if (strcmp(argv[i], "--out") == 0) {
            cli->out_dir = argv[i + 1];
        } else if (strcmp(argv[i], "--name") == 0) {
            cli->pack_name = argv[i + 1];
        } else {
            fprintf(stderr, "sparkpipe_pack pack-ernie55-dspark: unexpected argument %s\n", argv[i]);
            return false;
        }
    }
    return cli->source_dir != NULL && cli->out_dir != NULL && SpIsSafeName(cli->pack_name);
}

static bool er_init_dspark_path(SpRankWriter *w, const char *out_arg, const char *pack_name, bool mxfp4) {
    struct stat st;
    int32_t nf = 0;
    if (stat(out_arg, &st) == 0 && S_ISDIR(st.st_mode)) {
        nf = snprintf(w->final_path, sizeof(w->final_path), "%s/%s.%s.tp1.rank0.sp", out_arg, pack_name,
                      mxfp4 ? "mxfp4" : "fp8");
    } else {
        nf = snprintf(w->final_path, sizeof(w->final_path), "%s", out_arg);
    }
    int32_t np = snprintf(w->payload_path, sizeof(w->payload_path), "%s.payload", w->final_path);
    return nf > 0 && (size_t)nf < sizeof(w->final_path) && np > 0 && (size_t)np < sizeof(w->payload_path);
}

static uint32_t er_count_mtp_layers(const SpCheckpoint *ckpt, uint32_t configured) {
    if (configured != 0u) {
        return configured;
    }
    uint32_t l = 0u;
    char s1[SP_NAME_CAP];
    for (; l < 16u; ++l) {
        snprintf(s1, sizeof(s1), "model.mtp.%u.input_layernorm.weight", l);
        if (!SpFindTensor(ckpt, s1)) {
            break;
        }
    }
    return l;
}

static bool er_finish_dspark(SpRankWriter *w, const SpE55Cfg *c, bool mxfp4, bool ok) {
    char cfg[1024];
    snprintf(cfg, sizeof(cfg),
             "{\"checkpoint_config\":{\"hidden\":%u,\"vocab\":%u,\"layers\":%u,\"block\":%u,\"window\":%u,"
             "\"markov_rank\":%u,\"taps\":%u,\"noise_token\":%u,\"experts\":%u,\"top_k\":%u,\"moe_latent\":%u,"
             "\"moe_intermediate\":%u,\"rms_eps\":%.8g,\"hc_eps\":%.8g}}",
             c->hidden, c->vocab, c->mtp_layers, c->mtp_block, c->swa, c->mtp_markov, c->mtp_taps, c->mtp_noise,
             c->experts, c->top_k, c->moe_latent, c->moe_inter, (double)c->rms_eps, (double)c->hc_eps);
    return sp_writer_close_sp(w, ok, cfg, mxfp4 ? SP_CODEC_MXFP4 : SP_CODEC_FP8_E4M3, mxfp4 ? "mxfp4" : "fp8");
}

static int32_t SpPackE55Dspark(int32_t argc, char **argv) {
    ErCli cli = { NULL, NULL, "ernie55_dspark", 1u, -1 };
    if (!er_parse_dspark_cli(argc, argv, &cli)) {
        fprintf(stderr,
                "usage: sparkpipe_pack pack-ernie55-dspark --source <dir> "
                "--out <dir_or_file> [--name ernie55_dspark]\n");
        return 2;
    }
    SpE55Cfg c;
    SpCheckpoint ckpt;
    SpRankWriter w;
    memset(&ckpt, 0, sizeof(ckpt));
    memset(&w, 0, sizeof(w));
    if (!er_parse_config(cli.source_dir, &c) || !SpCheckpointLoad(cli.source_dir, &ckpt)) {
        SpCheckpointDestroy(&ckpt);
        return 1;
    }
    const SpTensorMeta *e0 = SpFindTensor(&ckpt, "model.mtp.0.block_sparse_moe.experts.0.w1.weight");
    bool is_mxfp4 = e0 != NULL && e0->dtype == SP_DTYPE_U8;
    if (!er_init_dspark_path(&w, cli.out_dir, cli.pack_name, is_mxfp4)) {
        SpCheckpointDestroy(&ckpt);
        return 1;
    }
    w.payload_fp = fopen(w.payload_path, "wb");
    bool ok = sp_pack_arena_init(&g_e55_ar, 0u) && w.payload_fp != NULL &&
        er_emit_mtp_head(&w, &ckpt, &c);
    c.mtp_layers = er_count_mtp_layers(&ckpt, c.mtp_layers);
    ErCtx ctx = { &w, &ckpt, NULL, &c, 0u, 1u, is_mxfp4 };
    for (uint32_t l = 0u; ok && l < c.mtp_layers; ++l) {
        ok = er_emit_mtp_layer(&ctx, l);
    }
    ok = er_finish_dspark(&w, &c, is_mxfp4, ok);
    sp_pack_arena_destroy(&g_e55_ar);
    SpCheckpointDestroy(&ckpt);
    return ok ? 0 : 1;
}

#define SpCmdPackErnie55Dspark SpPackE55Dspark

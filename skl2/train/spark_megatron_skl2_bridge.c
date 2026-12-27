#include "spark_megatron_skl2_bridge.h"

#include <stdbool.h>
#include <string.h>

#define SKL2_MAX_ADAMW_NUMEL (UINT32_MAX - 31u)
#define SKL2_MAX_GRID_X      0x7FFFFFFFu
#define SKL2_MAX_GRID_YZ     65535u

#define BR_EXPORT(ret, sym, sig, expr) \
    ret sym sig { return expr; }

#define BR_EXPORT_VOID(sym, sig, stmt) \
    void sym sig { stmt; }

typedef struct {
    Skl2TrainKernelId id;
    SparkDeviceGrid groups;
    uint32_t block_x;
    uint32_t param_bytes;
    uint32_t req_ptrs;
    const void *params;
} BrLaunchSpec;

typedef struct {
    SparkDeviceAddress src;
    SparkDeviceAddress dst;
    uint32_t rows_k;
    uint32_t cols_r;
    uint32_t k_pad_pairs;
} BrTransArgs;

typedef struct {
    const SparkDeviceAddress *peers;
    SparkDeviceAddress dst;
    uint32_t deg;
    uint32_t rank;
    uint32_t cnt;
    uint32_t is_rs;
} BrMeshArgs;

typedef struct {
    SparkDeviceAddress route_global;
    SparkDeviceAddress expert_counts;
    uint32_t total_routes;
    uint32_t experts;
} BrHistArgs;

typedef struct {
    SparkDeviceAddress expert_counts;
    SparkDeviceAddress bias_f32;
    uint32_t total_routes;
    uint32_t experts;
    float step_size;
    float clamp_abs;
} BrBiasArgs;

typedef struct {
    SparkDeviceAddress src_f32;
    SparkDeviceAddress dst_bf16x2;
    uint32_t rows;
    uint32_t k_dim;
    uint32_t k_pad_pairs;
} BrPackPadArgs;

typedef struct {
    SparkDeviceAddress src;
    SparkDeviceAddress dst;
    uint32_t n_elem;
    uint32_t pad_elem;
    float scale;
} BrArQuadArgs;

static const char *const kTrainKernelNames[SKL2_TRAIN_KERNEL_COUNT] = {
    "swiglu_bwd_bf16", "rope_bwd_exact", "fused_residual_rmsnorm_bwd_f32",
    "fused_chunked_vocab_ce_kl_bwd", "adamw_master_f32_repack_mxfp",
    "moe_combine_unpermute_bwd", "moe_expert_count_hist_256", "moe_router_bias_update_auxfree",
    "flash_mla_fwd_train", "flash_mla_bwd_dkv_dq", "recurrent_gdn_kda_bwd",
    "mxfp8_transpose_quant_k128", "grouped_moe_bwd_dx_mxfp8", "grouped_moe_bwd_dw_splitk",
    "mesh_allreduce_sum_f32", "mesh_reduce_scatter_sum_f32",
    "embed_ktok_engram_fwd", "embed_ktok_engram_bwd",
    "grad_norm_sq_f32", "adamw_step_bf16_shadow",
    "gqa_spectree_fwd", "gqa_spectree_bwd_dq", "gqa_spectree_bwd_dkv",
    "bf16_pack_pad64", "f32_trans_pack_pad64_bf16", "bf16_trans_pad64", "qmma_nt_bf16_f32",
    "graft_gemm_fp8_e4m3_nt_fwd", "graft_gemm_int4_group_nt_fwd",
    "ar_pack_f32_to_bf16_sys", "ar_accum_bf16_sys", "ar_unpack_bf16_sys_to_f32"
};

static const char *br_kernel_name(Skl2TrainKernelId id) {
    return ((uint32_t)id < (uint32_t)SKL2_TRAIN_KERNEL_COUNT) ? kTrainKernelNames[id] : NULL;
}

static void br_bridge_close(Skl2TrainBridge *bridge) {
    if (!bridge) return;
    for (uint32_t i = 0u; i < (uint32_t)SKL2_TRAIN_KERNEL_COUNT; ++i) {
        if (bridge->kernels[i]) {
            (void)SparkDeviceKernelDestroy(bridge->kernels[i]);
            bridge->kernels[i] = NULL;
        }
    }
    if (bridge->library) {
        (void)SparkDeviceLibraryUnload(bridge->library);
        bridge->library = NULL;
    }
}

static SparkStatus br_bridge_open(Skl2TrainBridge *bridge, const char *cubin_path) {
    if (!bridge || !cubin_path || !cubin_path[0]) return SPARK_STATUS_INVALID_ARGUMENT;
    memset(bridge, 0, sizeof(*bridge));
    SparkStatus st = SparkDeviceLibraryLoad(&bridge->library, cubin_path, "skl2_train_kllm01");
    if (st != SPARK_STATUS_OK) return st;
    for (uint32_t i = 0u; i < (uint32_t)SKL2_TRAIN_KERNEL_COUNT; ++i) {
        st = SparkDeviceKernelCreate(&bridge->kernels[i], bridge->library, kTrainKernelNames[i]);
        if (st != SPARK_STATUS_OK) {
            br_bridge_close(bridge);
            return st;
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus br_arena_valid(const Skl2TrainArenaBinding *binding) {
    if (!binding || !binding->master_f32) return SPARK_STATUS_INVALID_ARGUMENT;
    if (!binding->numel || binding->numel > (uint64_t)SKL2_MAX_ADAMW_NUMEL) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (!(binding->arena_flags & SPARK_WEIGHTD_ARENA_TRAINABLE)) return SPARK_STATUS_UNSUPPORTED;
    if (binding->repack_mode > SKL2_TRAIN_REPACK_MXFP4_E2M1) return SPARK_STATUS_INVALID_ARGUMENT;
    if (binding->repack_mode != SKL2_TRAIN_REPACK_NONE &&
        (!binding->live_codes || !binding->live_scales)) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    return SPARK_STATUS_OK;
}

static bool br_any_zero(const SparkDeviceAddress *addrs, uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i) {
        if (!addrs[i]) return true;
    }
    return false;
}

static uint32_t br_ceil_div(uint32_t n, uint32_t d) {
    return n ? (((n - 1u) / d) + 1u) : 0u;
}

static uint32_t br_grid_cap(uint64_t items, uint32_t tile) {
    if (!items) return 0u;
    uint64_t g = ((items - 1ull) / (uint64_t)tile) + 1ull;
    return (g > 1024ull) ? 1024u : (uint32_t)g;
}

static SparkStatus br_launch_raw(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const BrLaunchSpec *spec) {
    if (!bridge || !queue || !spec->params) return SPARK_STATUS_INVALID_ARGUMENT;
    if ((uint32_t)spec->id >= (uint32_t)SKL2_TRAIN_KERNEL_COUNT || !bridge->kernels[spec->id]) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (br_any_zero((const SparkDeviceAddress *)spec->params, spec->req_ptrs)) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (!spec->groups.x || !spec->groups.y || !spec->groups.z) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (spec->groups.x > SKL2_MAX_GRID_X || spec->groups.y > SKL2_MAX_GRID_YZ ||
        spec->groups.z > SKL2_MAX_GRID_YZ) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    SparkDeviceLaunch launch = {
        .groups = spec->groups,
        .threads = { spec->block_x, 1u, 1u },
        .constant_bytes = spec->param_bytes,
        .constants = spec->params,
        .dependent = 1u
    };
    return SparkDeviceKernelLaunch(queue, bridge->kernels[spec->id], &launch);
}

static SparkStatus br_swiglu_bwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2SwigluBwdArgs *args) {
    if (!args || !args->rows || !args->inter_dim) return SPARK_STATUS_INVALID_ARGUMENT;
    uint64_t total = (uint64_t)args->rows * (uint64_t)args->inter_dim;
    if (total * 2ull > UINT32_MAX) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t g, d, dg;
        uint32_t r, id;
    } p = { args->gate_up_bf16, args->dout_bf16, args->dgate_up_bf16, args->rows, args->inter_dim };
    uint32_t gx = (uint32_t)(((total - 1ull) >> 8u) + 1ull);
    BrLaunchSpec s = { SKL2_TRAIN_K_SWIGLU_BWD, { gx, 1u, 1u }, 256u, 32u, 3u, &p };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_rope_bwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2RopeBwdArgs *args) {
    if (!args || !args->rows || !args->heads) return SPARK_STATUS_INVALID_ARGUMENT;
    if (args->head_dim < 2u || (args->head_dim & 1u)) return SPARK_STATUS_INVALID_ARGUMENT;
    uint64_t elems = (uint64_t)args->rows * (uint64_t)args->heads * (uint64_t)args->head_dim;
    if (elems > UINT32_MAX) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t dy, pos, fr, dx;
        uint32_t r, h, d, pad;
    } p = {
        args->dy_bf16, args->positions, args->inv_freq, args->dx_bf16,
        args->rows, args->heads, args->head_dim, 0u
    };
    uint32_t gx = (uint32_t)((((elems >> 1u) - 1ull) >> 8u) + 1ull);
    BrLaunchSpec s = { SKL2_TRAIN_K_ROPE_BWD, { gx, 1u, 1u }, 256u, 44u, 4u, &p };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_rmsnorm_bwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2RmsnormBwdArgs *args) {
    if (!args || !args->rows) return SPARK_STATUS_INVALID_ARGUMENT;
    if (!args->dim || args->eps < 0.0f) return SPARK_STATUS_INVALID_ARGUMENT;
    if (!args->dx_f32 || !args->dgamma_f32) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t x, g, dy, dr, dx, dg;
        uint32_t r, d;
        float eps;
        uint32_t pad;
    } p = {
        args->x_f32, args->gamma_f32, args->dy_f32, args->dres_in_f32,
        args->dx_f32, args->dgamma_f32, args->rows, args->dim, args->eps, 0u
    };
    BrLaunchSpec s = { SKL2_TRAIN_K_RMSNORM_BWD, { args->rows, 1u, 1u }, 256u, 60u, 3u, &p };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_moe_combine(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2MoeCombineBwdArgs *args) {
    if (!args || !args->tokens) return SPARK_STATUS_INVALID_ARGUMENT;
    if (!args->top_k || !args->hidden) return SPARK_STATUS_INVALID_ARGUMENT;
    uint64_t routes = (uint64_t)args->tokens * (uint64_t)args->top_k;
    if (routes > (uint64_t)SKL2_MAX_GRID_X) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t dy, xe, rs, rw, dx, drw;
        uint32_t t, k, h, pad;
    } p = {
        args->dy_bf16, args->x_exp_bf16, args->route_slot, args->route_weight,
        args->dx_exp_bf16, args->droute_weight_f32, args->tokens, args->top_k, args->hidden, 0u
    };
    BrLaunchSpec s = { SKL2_TRAIN_K_MOE_COMBINE_BWD, { (uint32_t)routes, 1u, 1u }, 256u, 60u, 6u, &p };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_moe_hist(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const BrHistArgs *a) {
    if (!a->total_routes || !a->experts) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t rg, ec;
        uint32_t tr, ex;
    } p = { a->route_global, a->expert_counts, a->total_routes, a->experts };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_MOE_HIST, { br_ceil_div(a->total_routes, 256u), 1u, 1u }, 256u, 24u, 2u, &p
    };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_moe_bias(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const BrBiasArgs *a) {
    if (!a->experts || a->clamp_abs < 0.0f) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t ec, bf;
        uint32_t tr, ex;
        float ss, ca;
    } p = { a->expert_counts, a->bias_f32, a->total_routes, a->experts, a->step_size, a->clamp_abs };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_MOE_BIAS_AUXFREE, { br_ceil_div(a->experts, 256u), 1u, 1u }, 256u, 32u, 2u, &p
    };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_gdn_bwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2GdnKdaBwdArgs *args) {
    if (!args || !args->seq_len) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t q, k, v, g, d, sb, dq, dk, dv, dg;
        uint32_t bh, sl, dv_d, pad;
    } p = {
        args->q_f32, args->k_f32, args->v_f32, args->g_f32, args->do_f32,
        args->state_buf_f32, args->dq_f32, args->dk_f32, args->dv_f32, args->dg_f32,
        args->batch_heads, args->seq_len, args->dv_dim, 0u
    };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_GDN_KDA_BWD, { args->batch_heads, args->dv_dim, 1u }, 32u, 92u, 10u, &p
    };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_trans_quant(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2Mxfp8TransposeQuantArgs *args) {
    if (!args || !args->rows || !args->cols) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t s, dc, ds;
        uint32_t r, c, sl, sh;
    } p = {
        args->src_f32, args->dst_codes, args->dst_scales,
        args->rows, args->cols, args->seed_lo, args->seed_hi
    };
    SparkDeviceGrid g = { br_ceil_div(args->cols, 32u), br_ceil_div(args->rows, 32u), 1u };
    BrLaunchSpec s = { SKL2_TRAIN_K_MXFP8_TRANSPOSE_QUANT, g, 256u, 40u, 3u, &p };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_vocab_bwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2VocabCeKlArgs *args) {
    if (!args || !args->rows || !args->vocab) return SPARK_STATUS_INVALID_ARGUMENT;
    if (!args->dlogits_f32 || !args->loss_out) return SPARK_STATUS_INVALID_ARGUMENT;
    if (args->teacher_k && args->alpha_kl != 0.0f && (!args->teacher_idx || !args->teacher_prob)) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t z, t, ti, tp, dz, lo;
        uint32_t r, v, tk;
        float ace, akl, gs;
    } p = {
        args->logits_f32, args->targets, args->teacher_idx, args->teacher_prob,
        args->dlogits_f32, args->loss_out, args->rows, args->vocab,
        args->teacher_k, args->alpha_ce, args->alpha_kl, args->grad_scale
    };
    BrLaunchSpec s = { SKL2_TRAIN_K_VOCAB_CE_KL_BWD, { args->rows, 1u, 1u }, 256u, 72u, 2u, &p };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_adamw_repack(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2AdamwStepArgs *args) {
    if (!args) return SPARK_STATUS_INVALID_ARGUMENT;
    SparkStatus st = br_arena_valid(&args->arena);
    if (st != SPARK_STATUS_OK) return st;
    uint32_t n_u32 = (uint32_t)args->arena.numel;
    struct {
        uint64_t mw, g, m, v, lc, ls;
        uint32_t n;
        float lr, b1, b2, bc1, bc2, eps, wd, gs;
        uint32_t rm;
    } p = {
        args->arena.master_f32, args->grad_f32, args->exp_avg, args->exp_avg_sq,
        args->arena.live_codes, args->arena.live_scales, n_u32,
        args->lr, args->beta1, args->beta2, args->bc1_inv, args->bc2_inv,
        args->eps, args->weight_decay, args->grad_scale, args->arena.repack_mode
    };
    uint32_t gx = br_ceil_div(br_ceil_div(n_u32, 32u), 8u);
    BrLaunchSpec s = { SKL2_TRAIN_K_ADAMW_REPACK, { gx, 1u, 1u }, 256u, 88u, 4u, &p };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_launch_flash_mla(const Skl2TrainBridge *b, SparkDeviceQueue *q,
    const Skl2FlashMlaBwdArgs *a, uint32_t bwd) {
    if (!a || !a->seq_q || !a->seq_kv) return SPARK_STATUS_INVALID_ARGUMENT;
    if (!a->heads || !a->kv_heads) return SPARK_STATUS_INVALID_ARGUMENT;
    uint64_t buf[12] = {
        a->q_f32, a->k_f32, a->v_f32, a->o_f32, a->lse_f32, a->do_f32, a->dq_f32, a->dk_f32, a->dv_f32
    };
    struct {
        uint32_t sq, sk, h, kh;
        float sc;
        uint32_t c;
    } tl = { a->seq_q, a->seq_kv, a->heads, a->kv_heads, a->scale, a->causal };
    uint32_t n_req = bwd ? 9u : 5u;
    memcpy(buf + n_req, &tl, sizeof(tl));
    Skl2TrainKernelId kid = bwd ? SKL2_TRAIN_K_FLASH_MLA_BWD : SKL2_TRAIN_K_FLASH_MLA_FWD;
    BrLaunchSpec s = { kid, { a->seq_q, a->heads, 1u }, 64u, bwd ? 96u : 64u, n_req, buf };
    return br_launch_raw(b, q, &s);
}

static SparkStatus br_moe_input_bwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2GroupedMmaDesc *desc) {
    if (!desc || !desc->experts) return SPARK_STATUS_INVALID_ARGUMENT;
    if (!desc->k_dim || !desc->m_padded) return SPARK_STATUS_INVALID_ARGUMENT;
    if (!desc->n_dim || (desc->n_dim & 31u)) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t dyc, dys, wtc, wts, go, dx;
        uint32_t e, n, k, pad;
    } p = {
        desc->dy_codes, desc->dy_scales, desc->rhs_codes, desc->rhs_scales,
        desc->group_off, desc->out_f32, desc->experts, desc->n_dim, desc->k_dim, 0u
    };
    SparkDeviceGrid g = {
        br_ceil_div(desc->k_dim, 8u), br_ceil_div(desc->m_padded, 16u), desc->experts
    };
    BrLaunchSpec s = { SKL2_TRAIN_K_GROUPED_MOE_BWD_DX, g, 32u, 60u, 6u, &p };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_moe_weight_bwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2GroupedMmaDesc *desc) {
    if (!desc || !desc->experts) return SPARK_STATUS_INVALID_ARGUMENT;
    if (!desc->n_dim || !desc->k_dim) return SPARK_STATUS_INVALID_ARGUMENT;
    if (!desc->m_padded || (desc->m_padded & 31u) || !desc->split_k) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    uint64_t gz = (uint64_t)desc->experts * (uint64_t)desc->split_k;
    if (gz > (uint64_t)SKL2_MAX_GRID_YZ) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t dyc, dys, xc, xs, dw;
        uint32_t e, n, k, mp, sk, pad;
    } p = {
        desc->dy_codes, desc->dy_scales, desc->rhs_codes, desc->rhs_scales,
        desc->out_f32, desc->experts, desc->n_dim, desc->k_dim, desc->m_padded, desc->split_k, 0u
    };
    SparkDeviceGrid g = {
        br_ceil_div(desc->k_dim, 8u), br_ceil_div(desc->n_dim, 16u), (uint32_t)gz
    };
    BrLaunchSpec s = { SKL2_TRAIN_K_GROUPED_MOE_BWD_DW, g, 32u, 60u, 5u, &p };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_launch_mesh(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const BrMeshArgs *m) {
    if (!m->peers || !m->deg || m->deg > SKL2_TRAIN_MAX_PEERS) return SPARK_STATUS_INVALID_ARGUMENT;
    if (!m->dst || !m->cnt) return SPARK_STATUS_INVALID_ARGUMENT;
    if (br_any_zero(m->peers, m->deg)) return SPARK_STATUS_INVALID_ARGUMENT;
    if (m->is_rs && (m->rank >= m->deg || (uint64_t)m->cnt * (uint64_t)m->deg > UINT32_MAX)) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t peers[SKL2_TRAIN_MAX_PEERS];
        uint64_t dst;
        uint32_t cnt, deg, rnk, pad;
    } p;
    memset(&p, 0, sizeof(p));
    memcpy(p.peers, m->peers, (size_t)m->deg * sizeof(uint64_t));
    p.dst = m->dst;
    p.cnt = m->cnt;
    p.deg = m->deg;
    p.rnk = m->rank;
    Skl2TrainKernelId kid = m->is_rs ? SKL2_TRAIN_K_MESH_REDUCE_SCATTER_F32 : SKL2_TRAIN_K_MESH_ALLREDUCE_F32;
    BrLaunchSpec s = {
        kid, { br_ceil_div(m->cnt, 256u), 1u, 1u }, 256u, m->is_rs ? 148u : 144u, 0u, &p
    };
    return br_launch_raw(bridge, queue, &s);
}

static bool br_embed_valid(const Skl2EmbedKtokEngramArgs *a) {
    if (!a || !a->n_rows || !a->d_model) return false;
    if (!a->tok_ids || !a->ktok_meta) return false;
    if (!a->io_x_f32 || !a->tab_tok) return false;
    if (a->ktok_scale != 0.0f && !a->tab_ktok) return false;
    return a->engram_scale == 0.0f || a->tab_engram != 0u;
}

static SparkStatus br_launch_embed(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2EmbedKtokEngramArgs *args, uint32_t bwd) {
    if (!br_embed_valid(args)) return SPARK_STATUS_INVALID_ARGUMENT;
    uint64_t ord[2][4] = {
        { args->tab_tok, args->tab_ktok, args->tab_engram, args->io_x_f32 },
        { args->io_x_f32, args->tab_tok, args->tab_ktok, args->tab_engram }
    };
    struct {
        uint64_t p0, p1, p2, p3, p4, p5;
        uint32_t nr, dm, km, em;
        float ks, es;
    } p = {
        args->tok_ids, args->ktok_meta, ord[bwd][0], ord[bwd][1], ord[bwd][2], ord[bwd][3],
        args->n_rows, args->d_model, args->k_half_mask, args->e_mask,
        args->ktok_scale, args->engram_scale
    };
    Skl2TrainKernelId kid = bwd ? SKL2_TRAIN_K_EMBED_KTOK_ENGRAM_BWD : SKL2_TRAIN_K_EMBED_KTOK_ENGRAM_FWD;
    BrLaunchSpec s = {
        kid, { args->n_rows, br_ceil_div(args->d_model, 256u), 1u }, 256u, 72u, 0u, &p
    };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_grad_norm(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress grad_f32, SparkDeviceAddress out_sq_f32, uint32_t numel) {
    if (!numel) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t g, out;
        uint32_t n, pad;
    } p = { grad_f32, out_sq_f32, numel, 0u };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_GRAD_NORM_SQ_F32, { br_ceil_div(numel, 1024u), 1u, 1u }, 256u, 20u, 2u, &p
    };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_adamw_shadow(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2AdamwBf16ShadowArgs *args) {
    if (!args || !args->numel) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t mw, g, m, v, bf;
        uint32_t n;
        float lr, b1, b2, bc1, bc2, eps, wd, gs, pad;
    } p = {
        args->master_w, args->grad_f32, args->exp_avg, args->exp_avg_sq, args->live_bf16x2,
        args->numel, args->lr, args->beta1, args->beta2, args->bc1_inv, args->bc2_inv,
        args->eps, args->weight_decay, args->grad_scale, 0.0f
    };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_ADAMW_BF16_SHADOW, { br_ceil_div(args->numel, 1024u), 1u, 1u }, 256u, 76u, 4u, &p
    };
    return br_launch_raw(bridge, queue, &s);
}

static bool br_gqa_valid(const Skl2GqaSpectreeArgs *a) {
    if (!a || !a->batch_size) return false;
    if (!a->q_len || !a->kv_len) return false;
    if (!a->heads || !a->kv_heads) return false;
    return !a->mode || a->tree_mask != 0u;
}

static SparkStatus br_launch_gqa_tree(const Skl2TrainBridge *b, SparkDeviceQueue *q,
    const Skl2GqaSpectreeArgs *a, uint32_t mode) {
    if (!br_gqa_valid(a)) return SPARK_STATUS_INVALID_ARGUMENT;
    uint64_t buf[13] = { a->q_f32, a->k_f32, a->v_f32 };
    if (br_any_zero(buf, 3u)) return SPARK_STATUS_INVALID_ARGUMENT;
    uint64_t m0[3] = { a->tree_mask, a->o_f32, a->lse_f32 };
    uint64_t m1[6] = { a->tree_mask, a->o_f32, a->lse_f32, a->do_f32, a->dq_f32, a->ddelta_f32 };
    uint64_t m2[6] = { a->do_f32, a->lse_f32, a->ddelta_f32, a->tree_mask, a->dk_f32, a->dv_f32 };
    if (!mode && br_any_zero(m0 + 1, 2u)) return SPARK_STATUS_INVALID_ARGUMENT;
    if (mode == 1u && br_any_zero(m1 + 1, 5u)) return SPARK_STATUS_INVALID_ARGUMENT;
    if (mode == 2u && (br_any_zero(m2, 3u) || br_any_zero(m2 + 4, 2u))) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    const uint64_t *srcs[3] = { m0, m1, m2 };
    uint32_t n64[3] = { 3u, 6u, 6u };
    memcpy(buf + 3, srcs[mode], n64[mode] * sizeof(uint64_t));
    struct {
        uint32_t ql, kl, h, kh, gs, pl, md;
        float sc;
    } tl = {
        a->q_len, a->kv_len, a->heads, a->kv_heads, a->gqa_shift, a->prefix_len, a->mode, a->scale
    };
    memcpy(buf + 3 + n64[mode], &tl, sizeof(tl));
    uint32_t lens[3] = { a->q_len, a->q_len, a->kv_len };
    uint32_t hds[3] = { a->heads, a->heads, a->kv_heads };
    uint32_t szs[3] = { 80u, 104u, 104u };
    Skl2TrainKernelId kids[3] = {
        SKL2_TRAIN_K_GQA_SPECTREE_FWD, SKL2_TRAIN_K_GQA_SPECTREE_BWD_DQ, SKL2_TRAIN_K_GQA_SPECTREE_BWD_DKV
    };
    SparkDeviceGrid g = { br_ceil_div(lens[mode], 8u), hds[mode], a->batch_size };
    BrLaunchSpec s = { kids[mode], g, 256u, szs[mode], 0u, buf };
    return br_launch_raw(b, q, &s);
}

static SparkStatus br_pack_pad(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const BrPackPadArgs *a) {
    uint64_t pad_cols = (uint64_t)a->k_pad_pairs << 1u;
    if (!a->rows || !a->k_dim || pad_cols < a->k_dim) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t s, d;
        uint32_t r, k, kp, pad;
    } p = { a->src_f32, a->dst_bf16x2, a->rows, a->k_dim, a->k_pad_pairs, 0u };
    SparkDeviceGrid g = {
        (uint32_t)(((pad_cols - 1ull) >> 9u) + 1ull),
        (a->rows > SKL2_MAX_GRID_YZ) ? SKL2_MAX_GRID_YZ : a->rows, 1u
    };
    BrLaunchSpec s = { SKL2_TRAIN_K_BF16_PACK_PAD64, g, 128u, 28u, 2u, &p };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_launch_trans(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    Skl2TrainKernelId id, const BrTransArgs *a) {
    uint64_t pad_rows = (uint64_t)a->k_pad_pairs << 1u;
    uint64_t gy64 = pad_rows ? (((pad_rows - 1ull) >> 5u) + 1ull) : 0ull;
    if (!a->rows_k || !a->cols_r || pad_rows < a->rows_k) return SPARK_STATUS_INVALID_ARGUMENT;
    if (gy64 > (uint64_t)SKL2_MAX_GRID_YZ) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t s, d;
        uint32_t rk, cr, kp, pad;
    } p = { a->src, a->dst, a->rows_k, a->cols_r, a->k_pad_pairs, 0u };
    SparkDeviceGrid g = { br_ceil_div(a->cols_r, 32u), (uint32_t)gy64, 1u };
    BrLaunchSpec s = { id, g, 256u, 28u, 2u, &p };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_qmma_nt(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2QmmaBf16GemmArgs *args) {
    if (!args || !args->m_dim || !args->n_dim) return SPARK_STATUS_INVALID_ARGUMENT;
    if (!args->k_pad64 || (args->k_pad64 & 63u)) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t a, b, c;
        uint32_t m, n, kp;
        float al, be;
        uint32_t pad;
    } p = {
        args->a_bf16, args->b_bf16, args->c_f32,
        args->m_dim, args->n_dim, args->k_pad64, args->alpha, args->beta, 0u
    };
    SparkDeviceGrid g = { br_ceil_div(args->m_dim, 64u), br_ceil_div(args->n_dim, 64u), 1u };
    BrLaunchSpec s = { SKL2_TRAIN_K_QMMA_NT_BF16_F32, g, 128u, 44u, 3u, &p };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_launch_graft(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2GraftGemmArgs *args, uint32_t is_int4) {
    if (!args || !args->m_dim) return SPARK_STATUS_INVALID_ARGUMENT;
    if (!args->n_dim || !args->k_dim) return SPARK_STATUS_INVALID_ARGUMENT;
    if (!is_int4 && args->block_shift_or_signed > 16u) return SPARK_STATUS_INVALID_ARGUMENT;
    uint32_t mid = is_int4 ? 0u : args->x_is_bf16;
    if (is_int4) memcpy(&mid, &args->zero_point, sizeof(mid));
    struct {
        uint64_t x, w, s, y;
        uint32_t m, n, k, bs, mid_w;
        float al, be;
        uint32_t pad;
    } p = {
        args->x_ptr, args->w_ptr, args->scale_ptr, args->y_ptr, args->m_dim, args->n_dim,
        args->k_dim, args->block_shift_or_signed, mid, args->alpha, args->beta, 0u
    };
    Skl2TrainKernelId kid = is_int4 ? SKL2_TRAIN_K_GRAFT_GEMM_INT4_NT_FWD : SKL2_TRAIN_K_GRAFT_GEMM_FP8_NT_FWD;
    SparkDeviceGrid g = { br_ceil_div(args->n_dim, 16u), br_ceil_div(args->m_dim, 32u), 1u };
    BrLaunchSpec s = { kid, g, 256u, 60u, 4u, &p };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_ar_pack(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const BrArQuadArgs *a) {
    if (!a->n_elem || a->pad_elem < a->n_elem) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t s, d;
        uint32_t n, pe;
    } p = { a->src, a->dst, a->n_elem, a->pad_elem };
    uint32_t gx = br_grid_cap((((uint64_t)a->pad_elem - 1ull) >> 2u) + 1ull, 256u);
    BrLaunchSpec s = { SKL2_TRAIN_K_AR_PACK_BF16_SYS, { gx, 1u, 1u }, 256u, 24u, 2u, &p };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_ar_accum(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress acc_bf16x2, SparkDeviceAddress peer_bf16x2, uint32_t n_octs) {
    if (!n_octs) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t a, b;
        uint32_t no, pad;
    } p = { acc_bf16x2, peer_bf16x2, n_octs, 0u };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_AR_ACCUM_BF16_SYS, { br_grid_cap((uint64_t)n_octs, 256u), 1u, 1u }, 256u, 20u, 2u, &p
    };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_ar_unpack(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const BrArQuadArgs *a) {
    if (!a->n_elem) return SPARK_STATUS_INVALID_ARGUMENT;
    struct {
        uint64_t s, d;
        uint32_t n;
        float sc;
    } p = { a->src, a->dst, a->n_elem, a->scale };
    uint32_t gx = br_grid_cap((((uint64_t)a->n_elem - 1ull) >> 2u) + 1ull, 256u);
    BrLaunchSpec s = { SKL2_TRAIN_K_AR_UNPACK_BF16_SYS, { gx, 1u, 1u }, 256u, 24u, 2u, &p };
    return br_launch_raw(bridge, queue, &s);
}

BR_EXPORT(const char *, Skl2TrainKernelName, (Skl2TrainKernelId id), br_kernel_name(id))
BR_EXPORT_VOID(Skl2TrainBridgeClose, (Skl2TrainBridge *bridge), br_bridge_close(bridge))
BR_EXPORT(SparkStatus, Skl2TrainBridgeOpen, (Skl2TrainBridge *bridge, const char *cubin_path),
    br_bridge_open(bridge, cubin_path))
BR_EXPORT(SparkStatus, Skl2TrainValidateArenaBinding, (const Skl2TrainArenaBinding *binding),
    br_arena_valid(binding))
BR_EXPORT(SparkStatus, Skl2TrainLaunchSwigluBwd,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2SwigluBwdArgs *a),
    br_swiglu_bwd(b, q, a))
BR_EXPORT(SparkStatus, Skl2TrainLaunchRopeBwd,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2RopeBwdArgs *a),
    br_rope_bwd(b, q, a))
BR_EXPORT(SparkStatus, Skl2TrainLaunchRmsnormBwd,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2RmsnormBwdArgs *a),
    br_rmsnorm_bwd(b, q, a))
BR_EXPORT(SparkStatus, Skl2TrainLaunchVocabCeKlBwd,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2VocabCeKlArgs *a),
    br_vocab_bwd(b, q, a))
BR_EXPORT(SparkStatus, Skl2TrainLaunchAdamwRepack,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2AdamwStepArgs *a),
    br_adamw_repack(b, q, a))
BR_EXPORT(SparkStatus, Skl2TrainLaunchMoeCombineBwd,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2MoeCombineBwdArgs *a),
    br_moe_combine(b, q, a))
BR_EXPORT(SparkStatus, Skl2TrainLaunchMoeExpertHist,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, SparkDeviceAddress rg, SparkDeviceAddress ec,
        uint32_t tr, uint32_t ex),
    br_moe_hist(b, q, &(BrHistArgs){ rg, ec, tr, ex }))
BR_EXPORT(SparkStatus, Skl2TrainLaunchMoeRouterBiasAuxfree,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, SparkDeviceAddress ec, SparkDeviceAddress bf,
        uint32_t tr, uint32_t ex, float ss, float ca),
    br_moe_bias(b, q, &(BrBiasArgs){ ec, bf, tr, ex, ss, ca }))
BR_EXPORT(SparkStatus, Skl2TrainLaunchFlashMlaFwd,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2FlashMlaBwdArgs *a),
    br_launch_flash_mla(b, q, a, 0u))
BR_EXPORT(SparkStatus, Skl2TrainLaunchFlashMlaBwd,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2FlashMlaBwdArgs *a),
    br_launch_flash_mla(b, q, a, 1u))
BR_EXPORT(SparkStatus, Skl2TrainLaunchGdnKdaBwd,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2GdnKdaBwdArgs *a),
    br_gdn_bwd(b, q, a))
BR_EXPORT(SparkStatus, Skl2TrainLaunchMxfp8TransposeQuant,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2Mxfp8TransposeQuantArgs *a),
    br_trans_quant(b, q, a))
BR_EXPORT(SparkStatus, Skl2TrainLaunchGroupedMoeBwdDx,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2GroupedMmaDesc *d),
    br_moe_input_bwd(b, q, d))
BR_EXPORT(SparkStatus, Skl2TrainLaunchGroupedMoeBwdDw,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2GroupedMmaDesc *d),
    br_moe_weight_bwd(b, q, d))
BR_EXPORT(SparkStatus, Skl2TrainLaunchDeterministicAllreduceF32,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const SparkDeviceAddress *peers, uint32_t deg,
        SparkDeviceAddress dst, uint32_t cnt),
    br_launch_mesh(b, q, &(BrMeshArgs){ peers, dst, deg, 0u, cnt, 0u }))
BR_EXPORT(SparkStatus, Skl2TrainLaunchDeterministicReduceScatterF32,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const SparkDeviceAddress *peers, uint32_t deg,
        uint32_t rank, SparkDeviceAddress dst, uint32_t cnt),
    br_launch_mesh(b, q, &(BrMeshArgs){ peers, dst, deg, rank, cnt, 1u }))
BR_EXPORT(SparkStatus, Skl2TrainLaunchEmbedKtokEngramFwd,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2EmbedKtokEngramArgs *a),
    br_launch_embed(b, q, a, 0u))
BR_EXPORT(SparkStatus, Skl2TrainLaunchEmbedKtokEngramBwd,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2EmbedKtokEngramArgs *a),
    br_launch_embed(b, q, a, 1u))
BR_EXPORT(SparkStatus, Skl2TrainLaunchGradNormSqF32,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, SparkDeviceAddress g, SparkDeviceAddress out,
        uint32_t n),
    br_grad_norm(b, q, g, out, n))
BR_EXPORT(SparkStatus, Skl2TrainLaunchAdamwBf16Shadow,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2AdamwBf16ShadowArgs *a),
    br_adamw_shadow(b, q, a))
BR_EXPORT(SparkStatus, Skl2TrainLaunchGqaSpectreeFwd,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2GqaSpectreeArgs *a),
    br_launch_gqa_tree(b, q, a, 0u))
BR_EXPORT(SparkStatus, Skl2TrainLaunchGqaSpectreeBwdDq,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2GqaSpectreeArgs *a),
    br_launch_gqa_tree(b, q, a, 1u))
BR_EXPORT(SparkStatus, Skl2TrainLaunchGqaSpectreeBwdDkv,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2GqaSpectreeArgs *a),
    br_launch_gqa_tree(b, q, a, 2u))
BR_EXPORT(SparkStatus, Skl2TrainLaunchBf16PackPad64,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, SparkDeviceAddress s, SparkDeviceAddress d,
        uint32_t r, uint32_t k, uint32_t kp),
    br_pack_pad(b, q, &(BrPackPadArgs){ s, d, r, k, kp }))
BR_EXPORT(SparkStatus, Skl2TrainLaunchF32TransPad64Bf16,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, SparkDeviceAddress s, SparkDeviceAddress d,
        uint32_t rk, uint32_t cr, uint32_t kp),
    br_launch_trans(b, q, SKL2_TRAIN_K_F32_TRANS_PAD64_BF16, &(BrTransArgs){ s, d, rk, cr, kp }))
BR_EXPORT(SparkStatus, Skl2TrainLaunchBf16TransPad64,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, SparkDeviceAddress s, SparkDeviceAddress d,
        uint32_t rk, uint32_t cr, uint32_t kp),
    br_launch_trans(b, q, SKL2_TRAIN_K_BF16_TRANS_PAD64, &(BrTransArgs){ s, d, rk, cr, kp }))
BR_EXPORT(SparkStatus, Skl2TrainLaunchQmmaNtBf16F32,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2QmmaBf16GemmArgs *a),
    br_qmma_nt(b, q, a))
BR_EXPORT(SparkStatus, Skl2TrainLaunchGraftGemmFp8NtFwd,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2GraftGemmArgs *a),
    br_launch_graft(b, q, a, 0u))
BR_EXPORT(SparkStatus, Skl2TrainLaunchGraftGemmInt4NtFwd,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, const Skl2GraftGemmArgs *a),
    br_launch_graft(b, q, a, 1u))
BR_EXPORT(SparkStatus, Skl2TrainLaunchArPackF32ToBf16Sys,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, SparkDeviceAddress s, SparkDeviceAddress d,
        uint32_t n, uint32_t pe),
    br_ar_pack(b, q, &(BrArQuadArgs){ s, d, n, pe, 0.0f }))
BR_EXPORT(SparkStatus, Skl2TrainLaunchArAccumBf16Sys,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, SparkDeviceAddress a, SparkDeviceAddress p,
        uint32_t no),
    br_ar_accum(b, q, a, p, no))
BR_EXPORT(SparkStatus, Skl2TrainLaunchArUnpackBf16SysToF32,
    (const Skl2TrainBridge *b, SparkDeviceQueue *q, SparkDeviceAddress s, SparkDeviceAddress d,
        uint32_t n, float sc),
    br_ar_unpack(b, q, &(BrArQuadArgs){ s, d, n, 0u, sc }))

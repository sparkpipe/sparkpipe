#include "spark_megatron_skl2_bridge.h"

#include <stdbool.h>
#include <string.h>

typedef struct {
    Skl2TrainKernelId id;
    SparkDeviceGrid groups;
    uint32_t block_x;
    const void *params;
    uint32_t param_bytes;
} BrLaunchSpec;

typedef struct {
    SparkDeviceAddress src;
    SparkDeviceAddress dst;
    uint32_t rows_k;
    uint32_t cols_r;
    uint32_t k_pad_pairs;
} BrTransArgs;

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

const char *Skl2TrainKernelName(Skl2TrainKernelId id) {
    return ((uint32_t)id < (uint32_t)SKL2_TRAIN_KERNEL_COUNT) ? kTrainKernelNames[id] : NULL;
}

void Skl2TrainBridgeClose(Skl2TrainBridge *bridge) {
    if (bridge == NULL) return;
    for (uint32_t i = 0u; i < (uint32_t)SKL2_TRAIN_KERNEL_COUNT; ++i) {
        if (bridge->kernels[i] != NULL) {
            (void)SparkDeviceKernelDestroy(bridge->kernels[i]);
            bridge->kernels[i] = NULL;
        }
    }
    if (bridge->library != NULL) {
        (void)SparkDeviceLibraryUnload(bridge->library);
        bridge->library = NULL;
    }
}

SparkStatus Skl2TrainBridgeOpen(Skl2TrainBridge *bridge, const char *cubin_path) {
    if (bridge == NULL || cubin_path == NULL || cubin_path[0] == '\0') {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memset(bridge, 0, sizeof(*bridge));
    SparkStatus st = SparkDeviceLibraryLoad(&bridge->library, cubin_path, "skl2_train_kllm01");
    if (st != SPARK_STATUS_OK) return st;
    for (uint32_t i = 0u; i < (uint32_t)SKL2_TRAIN_KERNEL_COUNT; ++i) {
        st = SparkDeviceKernelCreate(&bridge->kernels[i], bridge->library, kTrainKernelNames[i]);
        if (st != SPARK_STATUS_OK) {
            Skl2TrainBridgeClose(bridge);
            return st;
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus Skl2TrainValidateArenaBinding(const Skl2TrainArenaBinding *binding) {
    if (binding == NULL || binding->master_f32 == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    if (binding->numel == 0u || binding->numel > UINT32_MAX) return SPARK_STATUS_INVALID_ARGUMENT;
    if ((binding->arena_flags & SPARK_WEIGHTD_ARENA_TRAINABLE) == 0u) {
        return SPARK_STATUS_UNSUPPORTED;
    }
    if (binding->repack_mode > SKL2_TRAIN_REPACK_MXFP4_E2M1) return SPARK_STATUS_INVALID_ARGUMENT;
    if (binding->repack_mode != SKL2_TRAIN_REPACK_NONE &&
        (binding->live_codes == 0u || binding->live_scales == 0u)) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    return SPARK_STATUS_OK;
}

static bool br_any_zero(const SparkDeviceAddress *addrs, uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i) {
        if (addrs[i] == 0u) return true;
    }
    return false;
}

static uint32_t br_grid_cap(uint32_t items, uint32_t tile) {
    uint32_t g = (uint32_t)(((uint64_t)items + (uint64_t)(tile - 1u)) / (uint64_t)tile);
    return (g > 1024u) ? 1024u : g;
}

static SparkStatus br_launch_raw(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const BrLaunchSpec *spec) {
    if (bridge == NULL || queue == NULL || spec->params == NULL) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if ((uint32_t)spec->id >= (uint32_t)SKL2_TRAIN_KERNEL_COUNT || bridge->kernels[spec->id] == NULL) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (spec->groups.x == 0u || spec->groups.y == 0u || spec->groups.z == 0u) {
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

SparkStatus Skl2TrainLaunchSwigluBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2SwigluBwdArgs *args) {
    if (args == NULL || args->rows == 0u || args->inter_dim == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    SparkDeviceAddress req[3] = { args->gate_up_bf16, args->dout_bf16, args->dgate_up_bf16 };
    uint64_t total = (uint64_t)args->rows * (uint64_t)args->inter_dim;
    if (br_any_zero(req, 3u) || total * 2ull > UINT32_MAX) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t g, d, dg;
    uint32_t r, id;
    } p = {
        args->gate_up_bf16, args->dout_bf16, args->dgate_up_bf16, args->rows, args->inter_dim
    };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_SWIGLU_BWD, { (uint32_t)((total + 255ull) >> 8u), 1u, 1u }, 256u, &p, 32u
    };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchRopeBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2RopeBwdArgs *args) {
    if (args == NULL || args->rows == 0u || args->heads == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    if (args->head_dim < 2u || (args->head_dim & 1u) != 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    SparkDeviceAddress req[4] = { args->dy_bf16, args->positions, args->inv_freq, args->dx_bf16 };
    uint64_t elems = (uint64_t)args->rows * (uint64_t)args->heads * (uint64_t)args->head_dim;
    if (br_any_zero(req, 4u) || elems > UINT32_MAX) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t dy, pos, fr, dx;
    uint32_t r, h, d, pad;
    } p = {
        args->dy_bf16, args->positions, args->inv_freq, args->dx_bf16,
        args->rows, args->heads, args->head_dim, 0u
    };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_ROPE_BWD, { (uint32_t)(((elems >> 1u) + 255ull) >> 8u), 1u, 1u }, 256u, &p, 44u
    };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchRmsnormBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2RmsnormBwdArgs *args) {
    if (args == NULL || args->rows == 0u || args->dim == 0u || args->eps < 0.0f) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    SparkDeviceAddress req[5] = {
        args->x_f32, args->gamma_f32, args->dy_f32, args->dx_f32, args->dgamma_f32
    };
    if (br_any_zero(req, 5u)) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t x, g, dy, dr, dx, dg;
    uint32_t r, d;
    float eps;
    uint32_t pad;
    } p = {
        args->x_f32, args->gamma_f32, args->dy_f32, args->dres_in_f32,
        args->dx_f32, args->dgamma_f32, args->rows, args->dim, args->eps, 0u
    };
    BrLaunchSpec s = { SKL2_TRAIN_K_RMSNORM_BWD, { args->rows, 1u, 1u }, 256u, &p, 60u };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchMoeCombineBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2MoeCombineBwdArgs *args) {
    if (args == NULL || args->tokens == 0u || args->top_k == 0u || args->hidden == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    SparkDeviceAddress req[6] = {
        args->dy_bf16, args->x_exp_bf16, args->route_slot,
        args->route_weight, args->dx_exp_bf16, args->droute_weight_f32
    };
    uint64_t routes = (uint64_t)args->tokens * (uint64_t)args->top_k;
    if (br_any_zero(req, 6u) || routes > UINT32_MAX) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t dy, xe, rs, rw, dx, drw;
    uint32_t t, k, h, pad;
    } p = {
        args->dy_bf16, args->x_exp_bf16, args->route_slot, args->route_weight,
        args->dx_exp_bf16, args->droute_weight_f32, args->tokens, args->top_k, args->hidden, 0u
    };
    BrLaunchSpec s = { SKL2_TRAIN_K_MOE_COMBINE_BWD, { (uint32_t)routes, 1u, 1u }, 256u, &p, 60u };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchMoeExpertHist(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress route_global, SparkDeviceAddress expert_counts, uint32_t total_routes,
    uint32_t experts) {
    if (route_global == 0u || expert_counts == 0u || total_routes == 0u || experts == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct { uint64_t rg, ec;
    uint32_t tr, ex;
    } p = {
        route_global, expert_counts, total_routes, experts
    };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_MOE_HIST,
        { (uint32_t)(((uint64_t)total_routes + 255ull) >> 8u), 1u, 1u }, 256u, &p, 24u
    };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchMoeRouterBiasAuxfree(const Skl2TrainBridge *bridge,
    SparkDeviceQueue *queue, SparkDeviceAddress expert_counts, SparkDeviceAddress bias_f32,
    uint32_t total_routes, uint32_t experts, float step_size, float clamp_abs) {
    if (expert_counts == 0u || bias_f32 == 0u || experts == 0u || clamp_abs < 0.0f) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct { uint64_t ec, bf;
    uint32_t tr, ex;
    float ss, ca;
    } p = {
        expert_counts, bias_f32, total_routes, experts, step_size, clamp_abs
    };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_MOE_BIAS_AUXFREE,
        { (uint32_t)(((uint64_t)experts + 255ull) >> 8u), 1u, 1u }, 256u, &p, 32u
    };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchGdnKdaBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2GdnKdaBwdArgs *args) {
    if (args == NULL || args->seq_len == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    SparkDeviceAddress req[10] = {
        args->q_f32, args->k_f32, args->v_f32, args->g_f32, args->do_f32,
        args->state_buf_f32, args->dq_f32, args->dk_f32, args->dv_f32, args->dg_f32
    };
    if (br_any_zero(req, 10u)) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t q, k, v, g, d, sb, dq, dk, dv, dg;
    uint32_t bh, sl, dv_d, pad;
    } p = {
        args->q_f32, args->k_f32, args->v_f32, args->g_f32, args->do_f32,
        args->state_buf_f32, args->dq_f32, args->dk_f32, args->dv_f32, args->dg_f32,
        args->batch_heads, args->seq_len, args->dv_dim, 0u
    };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_GDN_KDA_BWD, { args->batch_heads, args->dv_dim, 1u }, 32u, &p, 92u
    };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchMxfp8TransposeQuant(const Skl2TrainBridge *bridge,
    SparkDeviceQueue *queue, const Skl2Mxfp8TransposeQuantArgs *args) {
    if (args == NULL || args->rows == 0u || args->cols == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    SparkDeviceAddress req[3] = { args->src_f32, args->dst_codes, args->dst_scales };
    if (br_any_zero(req, 3u)) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t s, dc, ds;
    uint32_t r, c, sl, sh;
    } p = {
        args->src_f32, args->dst_codes, args->dst_scales,
        args->rows, args->cols, args->seed_lo, args->seed_hi
    };
    SparkDeviceGrid g = {
        (uint32_t)(((uint64_t)args->cols + 31ull) >> 5u),
        (uint32_t)(((uint64_t)args->rows + 31ull) >> 5u), 1u
    };
    BrLaunchSpec s = { SKL2_TRAIN_K_MXFP8_TRANSPOSE_QUANT, g, 256u, &p, 40u };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchVocabCeKlBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2VocabCeKlArgs *args) {
    if (args == NULL || args->rows == 0u || args->vocab == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t z, t, ti, tp, dz, lo;
    uint32_t r, v, tk;
    float ace, akl, gs;
    } p = {
        args->logits_f32, args->targets, args->teacher_idx, args->teacher_prob,
        args->dlogits_f32, args->loss_out, args->rows, args->vocab,
        args->teacher_k, args->alpha_ce, args->alpha_kl, args->grad_scale
    };
    BrLaunchSpec s = { SKL2_TRAIN_K_VOCAB_CE_KL_BWD, { args->rows, 1u, 1u }, 256u, &p, 72u };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchAdamwRepack(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2AdamwStepArgs *args) {
    if (args == NULL) return SPARK_STATUS_INVALID_ARGUMENT;
    SparkStatus st = Skl2TrainValidateArenaBinding(&args->arena);
    if (st != SPARK_STATUS_OK) return st;
    struct { uint64_t mw, g, m, v, lc, ls;
    uint32_t n;
    float lr, b1, b2, bc1, bc2, eps, wd, gs;
    uint32_t rm;
    } p = {
        args->arena.master_f32, args->grad_f32, args->exp_avg, args->exp_avg_sq,
        args->arena.live_codes, args->arena.live_scales, (uint32_t)args->arena.numel,
        args->lr, args->beta1, args->beta2, args->bc1_inv, args->bc2_inv,
        args->eps, args->weight_decay, args->grad_scale, args->arena.repack_mode
    };
    uint32_t blks32 = (uint32_t)((args->arena.numel + 31ull) >> 5u);
    BrLaunchSpec s = { SKL2_TRAIN_K_ADAMW_REPACK, { (blks32 + 7u) >> 3u, 1u, 1u }, 256u, &p, 88u };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchFlashMlaFwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2FlashMlaBwdArgs *args) {
    if (args == NULL || args->seq_q == 0u || args->heads == 0u || args->kv_heads == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct { uint64_t q, k, v, o, lse;
    uint32_t sq, sk, h, kh;
    float sc;
    uint32_t c;
    } p = {
        args->q_f32, args->k_f32, args->v_f32, args->o_f32, args->lse_f32,
        args->seq_q, args->seq_kv, args->heads, args->kv_heads, args->scale, args->causal
    };
    BrLaunchSpec s = { SKL2_TRAIN_K_FLASH_MLA_FWD, { args->seq_q, args->heads, 1u }, 64u, &p, 64u };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchFlashMlaBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2FlashMlaBwdArgs *args) {
    if (args == NULL || args->seq_q == 0u || args->heads == 0u || args->kv_heads == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct { uint64_t q, k, v, o, lse, d, dq, dk, dv;
    uint32_t sq, sk, h, kh;
    float sc;
    uint32_t c;
    } p = {
        args->q_f32, args->k_f32, args->v_f32, args->o_f32, args->lse_f32,
        args->do_f32, args->dq_f32, args->dk_f32, args->dv_f32,
        args->seq_q, args->seq_kv, args->heads, args->kv_heads, args->scale, args->causal
    };
    BrLaunchSpec s = { SKL2_TRAIN_K_FLASH_MLA_BWD, { args->seq_q, args->heads, 1u }, 64u, &p, 96u };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchGroupedMoeBwdDx(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2GroupedMmaDesc *desc) {
    if (desc == NULL || desc->experts == 0u || desc->k_dim == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if ((desc->n_dim & 31u) != 0u || desc->m_padded == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t dyc, dys, wtc, wts, go, dx;
    uint32_t e, n, k, pad;
    } p = {
        desc->dy_codes, desc->dy_scales, desc->rhs_codes, desc->rhs_scales,
        desc->group_off, desc->out_f32, desc->experts, desc->n_dim, desc->k_dim, 0u
    };
    SparkDeviceGrid g = { (desc->k_dim + 7u) >> 3u, (desc->m_padded + 15u) >> 4u, desc->experts };
    BrLaunchSpec s = { SKL2_TRAIN_K_GROUPED_MOE_BWD_DX, g, 32u, &p, 60u };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchGroupedMoeBwdDw(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2GroupedMmaDesc *desc) {
    if (desc == NULL || desc->experts == 0u || desc->n_dim == 0u || desc->k_dim == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if ((desc->m_padded & 31u) != 0u || desc->split_k == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t dyc, dys, xc, xs, dw;
    uint32_t e, n, k, mp, sk, pad;
    } p = {
        desc->dy_codes, desc->dy_scales, desc->rhs_codes, desc->rhs_scales,
        desc->out_f32, desc->experts, desc->n_dim, desc->k_dim, desc->m_padded, desc->split_k, 0u
    };
    SparkDeviceGrid g = {
        (desc->k_dim + 7u) >> 3u, (desc->n_dim + 15u) >> 4u, desc->experts * desc->split_k
    };
    BrLaunchSpec s = { SKL2_TRAIN_K_GROUPED_MOE_BWD_DW, g, 32u, &p, 60u };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchDeterministicAllreduceF32(const Skl2TrainBridge *bridge,
    SparkDeviceQueue *queue, const SparkDeviceAddress *peer_srcs, uint32_t degree,
    SparkDeviceAddress dst_f32, uint32_t count) {
    if (peer_srcs == NULL || degree == 0u || degree > SKL2_TRAIN_MAX_PEERS) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (dst_f32 == 0u || count == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t peers[SKL2_TRAIN_MAX_PEERS];
    uint64_t dst;
    uint32_t cnt, deg;
    } p;
    memset(&p, 0, sizeof(p));
    memcpy(p.peers, peer_srcs, (size_t)degree * sizeof(uint64_t));
    p.dst = dst_f32;
    p.cnt = count;
    p.deg = degree;
    BrLaunchSpec s = {
        SKL2_TRAIN_K_MESH_ALLREDUCE_F32, { (count + 255u) >> 8u, 1u, 1u }, 256u, &p, 144u
    };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchDeterministicReduceScatterF32(const Skl2TrainBridge *bridge,
    SparkDeviceQueue *queue, const SparkDeviceAddress *peer_srcs, uint32_t degree,
    uint32_t rank, SparkDeviceAddress dst_shard_f32, uint32_t shard_count) {
    if (peer_srcs == NULL || degree == 0u || degree > SKL2_TRAIN_MAX_PEERS) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (rank >= degree || dst_shard_f32 == 0u || shard_count == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct { uint64_t peers[SKL2_TRAIN_MAX_PEERS];
    uint64_t dst;
    uint32_t sc, deg, rnk, pad;
    } p;
    memset(&p, 0, sizeof(p));
    memcpy(p.peers, peer_srcs, (size_t)degree * sizeof(uint64_t));
    p.dst = dst_shard_f32;
    p.sc = shard_count;
    p.deg = degree;
    p.rnk = rank;
    BrLaunchSpec s = {
        SKL2_TRAIN_K_MESH_REDUCE_SCATTER_F32, { (shard_count + 255u) >> 8u, 1u, 1u }, 256u, &p, 148u
    };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_launch_embed(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2EmbedKtokEngramArgs *args, bool is_bwd) {
    if (args == NULL || args->n_rows == 0u || args->d_model == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    SparkDeviceAddress req[4] = { args->tok_ids, args->ktok_meta, args->io_x_f32, args->tab_tok };
    if (br_any_zero(req, 4u)) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t p0, p1, p2, p3, p4, p5;
    uint32_t nr, dm, km, em;
    float ks, es;
    } p = {
        args->tok_ids, args->ktok_meta,
        is_bwd ? args->io_x_f32 : args->tab_tok,
        is_bwd ? args->tab_tok : args->tab_ktok,
        is_bwd ? args->tab_ktok : args->tab_engram,
        is_bwd ? args->tab_engram : args->io_x_f32,
        args->n_rows, args->d_model, args->k_half_mask, args->e_mask,
        args->ktok_scale, args->engram_scale
    };
    Skl2TrainKernelId kid = is_bwd
        ? SKL2_TRAIN_K_EMBED_KTOK_ENGRAM_BWD
        : SKL2_TRAIN_K_EMBED_KTOK_ENGRAM_FWD;
    BrLaunchSpec s = { kid, { args->n_rows, (args->d_model + 255u) >> 8u, 1u }, 256u, &p, 72u };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchEmbedKtokEngramFwd(const Skl2TrainBridge *bridge,
    SparkDeviceQueue *queue, const Skl2EmbedKtokEngramArgs *args) {
    return br_launch_embed(bridge, queue, args, false);
}

SparkStatus Skl2TrainLaunchEmbedKtokEngramBwd(const Skl2TrainBridge *bridge,
    SparkDeviceQueue *queue, const Skl2EmbedKtokEngramArgs *args) {
    return br_launch_embed(bridge, queue, args, true);
}

SparkStatus Skl2TrainLaunchGradNormSqF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress grad_f32, SparkDeviceAddress out_sq_f32, uint32_t numel) {
    if (grad_f32 == 0u || out_sq_f32 == 0u || numel == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t g, out;
    uint32_t n, pad;
    } p = { grad_f32, out_sq_f32, numel, 0u };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_GRAD_NORM_SQ_F32,
        { (uint32_t)(((uint64_t)numel + 1023ull) >> 10u), 1u, 1u }, 256u, &p, 20u
    };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchAdamwBf16Shadow(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2AdamwBf16ShadowArgs *args) {
    if (args == NULL || args->numel == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    SparkDeviceAddress req[4] = { args->master_w, args->grad_f32, args->exp_avg, args->exp_avg_sq };
    if (br_any_zero(req, 4u)) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t mw, g, m, v, bf;
    uint32_t n;
    float lr, b1, b2, bc1, bc2, eps, wd, gs, pad;
    } p = {
        args->master_w, args->grad_f32, args->exp_avg, args->exp_avg_sq, args->live_bf16x2,
        args->numel, args->lr, args->beta1, args->beta2, args->bc1_inv, args->bc2_inv,
        args->eps, args->weight_decay, args->grad_scale, 0.0f
    };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_ADAMW_BF16_SHADOW,
        { (uint32_t)(((uint64_t)args->numel + 1023ull) >> 10u), 1u, 1u }, 256u, &p, 76u
    };
    return br_launch_raw(bridge, queue, &s);
}

static bool br_gqa_valid(const Skl2GqaSpectreeArgs *a) {
    if (a == NULL || a->batch_size == 0u || a->q_len == 0u) return false;
    if (a->kv_len == 0u || a->heads == 0u || a->kv_heads == 0u) return false;
    return a->mode == 0u || a->tree_mask != 0u;
}

SparkStatus Skl2TrainLaunchGqaSpectreeFwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2GqaSpectreeArgs *args) {
    if (!br_gqa_valid(args)) return SPARK_STATUS_INVALID_ARGUMENT;
    SparkDeviceAddress req[5] = { args->q_f32, args->k_f32, args->v_f32, args->o_f32, args->lse_f32 };
    if (br_any_zero(req, 5u)) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t q, k, v, tm, o, lse;
    uint32_t ql, kl, h, kh, gs, pl, md;
    float sc;
    } p = {
        args->q_f32, args->k_f32, args->v_f32, args->tree_mask, args->o_f32, args->lse_f32,
        args->q_len, args->kv_len, args->heads, args->kv_heads,
        args->gqa_shift, args->prefix_len, args->mode, args->scale
    };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_GQA_SPECTREE_FWD,
        { (args->q_len + 7u) >> 3u, args->heads, args->batch_size }, 256u, &p, 80u
    };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchGqaSpectreeBwdDq(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2GqaSpectreeArgs *args) {
    if (!br_gqa_valid(args)) return SPARK_STATUS_INVALID_ARGUMENT;
    SparkDeviceAddress req[8] = {
        args->q_f32, args->k_f32, args->v_f32, args->o_f32,
        args->lse_f32, args->do_f32, args->dq_f32, args->ddelta_f32
    };
    if (br_any_zero(req, 8u)) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t q, k, v, tm, o, lse, d, dq, dd;
    uint32_t ql, kl, h, kh, gs, pl, md;
    float sc;
    } p = {
        args->q_f32, args->k_f32, args->v_f32, args->tree_mask, args->o_f32, args->lse_f32,
        args->do_f32, args->dq_f32, args->ddelta_f32, args->q_len, args->kv_len, args->heads,
        args->kv_heads, args->gqa_shift, args->prefix_len, args->mode, args->scale
    };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_GQA_SPECTREE_BWD_DQ,
        { (args->q_len + 7u) >> 3u, args->heads, args->batch_size }, 256u, &p, 104u
    };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchGqaSpectreeBwdDkv(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2GqaSpectreeArgs *args) {
    if (!br_gqa_valid(args)) return SPARK_STATUS_INVALID_ARGUMENT;
    SparkDeviceAddress req[8] = {
        args->q_f32, args->k_f32, args->v_f32, args->do_f32,
        args->lse_f32, args->ddelta_f32, args->dk_f32, args->dv_f32
    };
    if (br_any_zero(req, 8u)) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t q, k, v, d, lse, dd, tm, dk, dv;
    uint32_t ql, kl, h, kh, gs, pl, md;
    float sc;
    } p = {
        args->q_f32, args->k_f32, args->v_f32, args->do_f32, args->lse_f32, args->ddelta_f32,
        args->tree_mask, args->dk_f32, args->dv_f32, args->q_len, args->kv_len, args->heads,
        args->kv_heads, args->gqa_shift, args->prefix_len, args->mode, args->scale
    };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_GQA_SPECTREE_BWD_DKV,
        { (args->kv_len + 7u) >> 3u, args->kv_heads, args->batch_size }, 256u, &p, 104u
    };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchBf16PackPad64(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress src_f32, SparkDeviceAddress dst_bf16x2, uint32_t rows, uint32_t k_dim,
    uint32_t k_pad_pairs) {
    if (src_f32 == 0u || dst_bf16x2 == 0u || rows == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    if (k_dim == 0u || ((uint64_t)k_pad_pairs << 1u) < k_dim) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t s, d;
    uint32_t r, k, kp, pad;
    } p = {
        src_f32, dst_bf16x2, rows, k_dim, k_pad_pairs, 0u
    };
    SparkDeviceGrid g = {
        (uint32_t)((((uint64_t)k_pad_pairs << 1u) + 511ull) >> 9u),
        (rows > 65535u) ? 65535u : rows, 1u
    };
    BrLaunchSpec s = { SKL2_TRAIN_K_BF16_PACK_PAD64, g, 128u, &p, 28u };
    return br_launch_raw(bridge, queue, &s);
}

static SparkStatus br_launch_trans(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    Skl2TrainKernelId id, const BrTransArgs *a) {
    if (a->src == 0u || a->dst == 0u || a->rows_k == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    if (a->cols_r == 0u || ((uint64_t)a->k_pad_pairs << 1u) < a->rows_k) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct { uint64_t s, d;
    uint32_t rk, cr, kp, pad;
    } p = {
        a->src, a->dst, a->rows_k, a->cols_r, a->k_pad_pairs, 0u
    };
    SparkDeviceGrid g = {
        (uint32_t)(((uint64_t)a->cols_r + 31ull) >> 5u),
        (uint32_t)((((uint64_t)a->k_pad_pairs << 1u) + 31ull) >> 5u), 1u
    };
    BrLaunchSpec s = { id, g, 256u, &p, 28u };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchF32TransPad64Bf16(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress src_f32, SparkDeviceAddress dst_bf16x2, uint32_t src_rows_k,
    uint32_t src_cols_r, uint32_t k_pad_pairs) {
    BrTransArgs a = { src_f32, dst_bf16x2, src_rows_k, src_cols_r, k_pad_pairs };
    return br_launch_trans(bridge, queue, SKL2_TRAIN_K_F32_TRANS_PAD64_BF16, &a);
}

SparkStatus Skl2TrainLaunchBf16TransPad64(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress src_bf16, SparkDeviceAddress dst_bf16x2, uint32_t src_rows_k,
    uint32_t src_cols_r, uint32_t k_pad_pairs) {
    BrTransArgs a = { src_bf16, dst_bf16x2, src_rows_k, src_cols_r, k_pad_pairs };
    return br_launch_trans(bridge, queue, SKL2_TRAIN_K_BF16_TRANS_PAD64, &a);
}

SparkStatus Skl2TrainLaunchQmmaNtBf16F32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2QmmaBf16GemmArgs *args) {
    if (args == NULL || args->m_dim == 0u || args->n_dim == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (args->k_pad64 == 0u || (args->k_pad64 & 63u) != 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    SparkDeviceAddress req[3] = { args->a_bf16, args->b_bf16, args->c_f32 };
    if (br_any_zero(req, 3u)) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t a, b, c;
    uint32_t m, n, kp;
    float al, be;
    uint32_t pad;
    } p = {
        args->a_bf16, args->b_bf16, args->c_f32,
        args->m_dim, args->n_dim, args->k_pad64, args->alpha, args->beta, 0u
    };
    SparkDeviceGrid g = { (args->m_dim + 63u) >> 6u, (args->n_dim + 63u) >> 6u, 1u };
    BrLaunchSpec s = { SKL2_TRAIN_K_QMMA_NT_BF16_F32, g, 128u, &p, 44u };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchGraftGemmFp8NtFwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const Skl2GraftGemmArgs *args) {
    if (args == NULL || args->m_dim == 0u || args->n_dim == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (args->k_dim == 0u || args->block_shift_or_signed > 16u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    SparkDeviceAddress req[4] = { args->x_ptr, args->w_ptr, args->scale_ptr, args->y_ptr };
    if (br_any_zero(req, 4u)) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t x, w, s, y;
    uint32_t m, n, k, bs, xb;
    float al, be;
    uint32_t pad;
    } p = {
        args->x_ptr, args->w_ptr, args->scale_ptr, args->y_ptr, args->m_dim, args->n_dim,
        args->k_dim, args->block_shift_or_signed, args->x_is_bf16, args->alpha, args->beta, 0u
    };
    SparkDeviceGrid g = { (args->n_dim + 15u) >> 4u, (args->m_dim + 31u) >> 5u, 1u };
    BrLaunchSpec s = { SKL2_TRAIN_K_GRAFT_GEMM_FP8_NT_FWD, g, 256u, &p, 60u };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchGraftGemmInt4NtFwd(const Skl2TrainBridge *bridge,
    SparkDeviceQueue *queue, const Skl2GraftGemmArgs *args) {
    if (args == NULL || args->m_dim == 0u || args->n_dim == 0u || args->k_dim == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    SparkDeviceAddress req[4] = { args->x_ptr, args->w_ptr, args->scale_ptr, args->y_ptr };
    if (br_any_zero(req, 4u)) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t x, w, s, y;
    uint32_t m, n, k, sg;
    float zp, al, be;
    uint32_t pad;
    } p = {
        args->x_ptr, args->w_ptr, args->scale_ptr, args->y_ptr, args->m_dim, args->n_dim,
        args->k_dim, args->block_shift_or_signed, args->zero_point, args->alpha, args->beta, 0u
    };
    SparkDeviceGrid g = { (args->n_dim + 15u) >> 4u, (args->m_dim + 31u) >> 5u, 1u };
    BrLaunchSpec s = { SKL2_TRAIN_K_GRAFT_GEMM_INT4_NT_FWD, g, 256u, &p, 60u };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchArPackF32ToBf16Sys(const Skl2TrainBridge *bridge,
    SparkDeviceQueue *queue, SparkDeviceAddress src_f32, SparkDeviceAddress dst_bf16,
    uint32_t n_elem, uint32_t pad_elem) {
    if (src_f32 == 0u || dst_bf16 == 0u || n_elem == 0u || pad_elem < n_elem) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct { uint64_t s, d;
    uint32_t n, pe;
    } p = { src_f32, dst_bf16, n_elem, pad_elem };
    uint32_t gx = br_grid_cap((uint32_t)(((uint64_t)pad_elem + 3ull) >> 2u), 256u);
    BrLaunchSpec s = { SKL2_TRAIN_K_AR_PACK_BF16_SYS, { gx, 1u, 1u }, 256u, &p, 24u };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchArAccumBf16Sys(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress acc_bf16x2, SparkDeviceAddress peer_bf16x2, uint32_t n_octs) {
    if (acc_bf16x2 == 0u || peer_bf16x2 == 0u || n_octs == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t a, b;
    uint32_t no, pad;
    } p = { acc_bf16x2, peer_bf16x2, n_octs, 0u };
    BrLaunchSpec s = {
        SKL2_TRAIN_K_AR_ACCUM_BF16_SYS, { br_grid_cap(n_octs, 256u), 1u, 1u }, 256u, &p, 20u
    };
    return br_launch_raw(bridge, queue, &s);
}

SparkStatus Skl2TrainLaunchArUnpackBf16SysToF32(const Skl2TrainBridge *bridge,
    SparkDeviceQueue *queue, SparkDeviceAddress src_bf16, SparkDeviceAddress dst_f32,
    uint32_t n_elem, float scale) {
    if (src_bf16 == 0u || dst_f32 == 0u || n_elem == 0u) return SPARK_STATUS_INVALID_ARGUMENT;
    struct { uint64_t s, d;
    uint32_t n;
    float sc;
    } p = { src_bf16, dst_f32, n_elem, scale };
    uint32_t gx = br_grid_cap((uint32_t)(((uint64_t)n_elem + 3ull) >> 2u), 256u);
    BrLaunchSpec s = { SKL2_TRAIN_K_AR_UNPACK_BF16_SYS, { gx, 1u, 1u }, 256u, &p, 24u };
    return br_launch_raw(bridge, queue, &s);
}

#include "spark_megatron_skl2_bridge.h"

#include <string.h>

static const char *const kTrainKernelNames[SKL2_TRAIN_KERNEL_COUNT] = {
    "swiglu_bwd_bf16",
    "rope_bwd_exact",
    "fused_residual_rmsnorm_bwd_f32",
    "fused_chunked_vocab_ce_kl_bwd",
    "adamw_master_f32_repack_mxfp",
    "moe_combine_unpermute_bwd",
    "moe_expert_count_hist_256",
    "moe_router_bias_update_auxfree",
    "flash_mla_fwd_train",
    "flash_mla_bwd_dkv_dq",
    "recurrent_gdn_kda_bwd",
    "mxfp8_transpose_quant_k128",
    "grouped_moe_bwd_dx_mxfp8",
    "grouped_moe_bwd_dw_splitk",
    "mesh_allreduce_sum_f32",
    "mesh_reduce_scatter_sum_f32",
    "tiled_gemm_f32_nt",
    "tiled_gemm_f32_nn",
    "tiled_gemm_f32_tn",
    "pack_pad64_f32_to_bf16",
    "transpose_pad64_bf16",
    "token_embed_bwd_atomic_f32",
    "grad_norm_sq_f32",
    "vec_axpby_f32"
};

const char *Skl2TrainKernelName(Skl2TrainKernelId id)
{
    if ((uint32_t)id >= (uint32_t)SKL2_TRAIN_KERNEL_COUNT) {
        return NULL;
    }
    return kTrainKernelNames[id];
}

void Skl2TrainBridgeClose(Skl2TrainBridge *bridge)
{
    if (bridge == NULL) {
        return;
    }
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

SparkStatus Skl2TrainBridgeOpen(Skl2TrainBridge *bridge, const char *cubin_path)
{
    if (bridge == NULL || cubin_path == NULL || cubin_path[0] == '\0') {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memset(bridge, 0, sizeof(*bridge));
    SparkStatus st = SparkDeviceLibraryLoad(&bridge->library, cubin_path, "skl2_train");
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    for (uint32_t i = 0u; i < (uint32_t)SKL2_TRAIN_KERNEL_COUNT; ++i) {
        st = SparkDeviceKernelCreate(&bridge->kernels[i], bridge->library, kTrainKernelNames[i]);
        if (st != SPARK_STATUS_OK) {
            Skl2TrainBridgeClose(bridge);
            return st;
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus Skl2TrainValidateArenaBinding(const Skl2TrainArenaBinding *binding)
{
    if (binding == NULL || binding->master_f32 == 0u || binding->numel == 0u || binding->numel > UINT32_MAX) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if ((binding->arena_flags & SPARK_WEIGHTD_ARENA_TRAINABLE) == 0u) {
        return SPARK_STATUS_UNSUPPORTED;
    }
    if (binding->repack_mode > SKL2_TRAIN_REPACK_MXFP4_E2M1) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (binding->repack_mode != SKL2_TRAIN_REPACK_NONE && (binding->live_codes == 0u || binding->live_scales == 0u)) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus Skl2TrainLaunchRaw(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    Skl2TrainKernelId id, SparkDeviceGrid groups, uint32_t block_x, const void *params, uint32_t param_bytes)
{
    if (bridge == NULL || queue == NULL || params == NULL || (uint32_t)id >= (uint32_t)SKL2_TRAIN_KERNEL_COUNT) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (bridge->kernels[id] == NULL || groups.x == 0u || groups.y == 0u || groups.z == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    SparkDeviceLaunch launch;
    memset(&launch, 0, sizeof(launch));
    launch.groups = groups;
    launch.threads.x = block_x;
    launch.threads.y = 1u;
    launch.threads.z = 1u;
    launch.constant_bytes = param_bytes;
    launch.constants = params;
    launch.dependent = 1u;
    return SparkDeviceKernelLaunch(queue, bridge->kernels[id], &launch);
}

SparkStatus Skl2TrainLaunchSwigluBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2SwigluBwdArgs *args)
{
    if (args == NULL || args->gate_up_bf16 == 0u || args->dout_bf16 == 0u || args->dgate_up_bf16 == 0u ||
        args->rows == 0u || args->inter_dim == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    uint64_t total = (uint64_t)args->rows * (uint64_t)args->inter_dim;
    if (total * 2ull > UINT32_MAX) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t gate_up_bf16, dout_bf16, dgate_up_bf16;
        uint32_t rows, inter_dim;
    } p = { args->gate_up_bf16, args->dout_bf16, args->dgate_up_bf16, args->rows, args->inter_dim };
    SparkDeviceGrid g = { (uint32_t)((total + 255ull) >> 8u), 1u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_SWIGLU_BWD, g, 256u, &p, 32u);
}

SparkStatus Skl2TrainLaunchRopeBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2RopeBwdArgs *args)
{
    if (args == NULL || args->dy_bf16 == 0u || args->positions == 0u || args->inv_freq == 0u || args->dx_bf16 == 0u ||
        args->rows == 0u || args->heads == 0u || args->head_dim < 2u || (args->head_dim & 1u) != 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    uint64_t elems = (uint64_t)args->rows * (uint64_t)args->heads * (uint64_t)args->head_dim;
    if (elems > UINT32_MAX) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t dy_bf16, positions, inv_freq, dx_bf16;
        uint32_t rows, heads, head_dim, pad0;
    } p = { args->dy_bf16, args->positions, args->inv_freq, args->dx_bf16, args->rows, args->heads, args->head_dim, 0u };
    SparkDeviceGrid g = { (uint32_t)(((elems >> 1u) + 255ull) >> 8u), 1u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_ROPE_BWD, g, 256u, &p, 44u);
}

SparkStatus Skl2TrainLaunchRmsnormBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2RmsnormBwdArgs *args)
{
    if (args == NULL || args->x_f32 == 0u || args->gamma_f32 == 0u || args->dy_f32 == 0u ||
        args->dx_f32 == 0u || args->dgamma_f32 == 0u || args->rows == 0u || args->dim == 0u || args->eps < 0.0f) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t x_f32, gamma_f32, dy_f32, dres_in_f32, dx_f32, dgamma_f32;
        uint32_t rows, dim;
        float eps;
        uint32_t pad0;
    } p = {
        args->x_f32, args->gamma_f32, args->dy_f32, args->dres_in_f32, args->dx_f32, args->dgamma_f32,
        args->rows, args->dim, args->eps, 0u
    };
    SparkDeviceGrid g = { args->rows, 1u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_RMSNORM_BWD, g, 256u, &p, 60u);
}

SparkStatus Skl2TrainLaunchMoeCombineBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2MoeCombineBwdArgs *args)
{
    if (args == NULL || args->dy_bf16 == 0u || args->x_exp_bf16 == 0u || args->route_slot == 0u ||
        args->route_weight == 0u || args->dx_exp_bf16 == 0u || args->droute_weight_f32 == 0u ||
        args->tokens == 0u || args->top_k == 0u || args->hidden == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    uint64_t routes = (uint64_t)args->tokens * (uint64_t)args->top_k;
    if (routes > UINT32_MAX) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t dy_bf16, x_exp_bf16, route_slot, route_weight, dx_exp_bf16, droute_weight_f32;
        uint32_t tokens, top_k, hidden, pad0;
    } p = {
        args->dy_bf16, args->x_exp_bf16, args->route_slot, args->route_weight,
        args->dx_exp_bf16, args->droute_weight_f32, args->tokens, args->top_k, args->hidden, 0u
    };
    SparkDeviceGrid g = { (uint32_t)routes, 1u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_MOE_COMBINE_BWD, g, 256u, &p, 60u);
}

SparkStatus Skl2TrainLaunchMoeExpertHist(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress route_global, SparkDeviceAddress expert_counts, uint32_t total_routes, uint32_t experts)
{
    if (route_global == 0u || expert_counts == 0u || total_routes == 0u || experts == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t route_global, expert_counts;
        uint32_t total_routes, experts;
    } p = { route_global, expert_counts, total_routes, experts };
    SparkDeviceGrid g = { (uint32_t)(((uint64_t)total_routes + 255ull) >> 8u), 1u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_MOE_HIST, g, 256u, &p, 24u);
}

SparkStatus Skl2TrainLaunchMoeRouterBiasAuxfree(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress expert_counts, SparkDeviceAddress bias_f32, uint32_t total_routes, uint32_t experts,
    float step_size, float clamp_abs)
{
    if (expert_counts == 0u || bias_f32 == 0u || experts == 0u || clamp_abs < 0.0f) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t expert_counts, bias_f32;
        uint32_t total_routes, experts;
        float step_size, clamp_abs;
    } p = { expert_counts, bias_f32, total_routes, experts, step_size, clamp_abs };
    SparkDeviceGrid g = { (uint32_t)(((uint64_t)experts + 255ull) >> 8u), 1u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_MOE_BIAS_AUXFREE, g, 256u, &p, 32u);
}

SparkStatus Skl2TrainLaunchGdnKdaBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2GdnKdaBwdArgs *args)
{
    if (args == NULL || args->q_f32 == 0u || args->k_f32 == 0u || args->v_f32 == 0u || args->g_f32 == 0u ||
        args->do_f32 == 0u || args->state_buf_f32 == 0u || args->dq_f32 == 0u || args->dk_f32 == 0u ||
        args->dv_f32 == 0u || args->dg_f32 == 0u || args->batch_heads == 0u || args->seq_len == 0u || args->dv_dim == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t q_f32, k_f32, v_f32, g_f32, do_f32, state_buf_f32, dq_f32, dk_f32, dv_f32, dg_f32;
        uint32_t batch_heads, seq_len, dv_dim, pad0;
    } p = {
        args->q_f32, args->k_f32, args->v_f32, args->g_f32, args->do_f32, args->state_buf_f32,
        args->dq_f32, args->dk_f32, args->dv_f32, args->dg_f32,
        args->batch_heads, args->seq_len, args->dv_dim, 0u
    };
    SparkDeviceGrid g = { args->batch_heads, args->dv_dim, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_GDN_KDA_BWD, g, 32u, &p, 92u);
}

SparkStatus Skl2TrainLaunchMxfp8TransposeQuant(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2Mxfp8TransposeQuantArgs *args)
{
    if (args == NULL || args->src_f32 == 0u || args->dst_codes == 0u || args->dst_scales == 0u ||
        args->rows == 0u || args->cols == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t src_f32, dst_codes, dst_scales;
        uint32_t rows, cols, seed_lo, seed_hi;
    } p = { args->src_f32, args->dst_codes, args->dst_scales, args->rows, args->cols, args->seed_lo, args->seed_hi };
    SparkDeviceGrid g = { (uint32_t)(((uint64_t)args->cols + 31ull) >> 5u), (uint32_t)(((uint64_t)args->rows + 31ull) >> 5u), 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_MXFP8_TRANSPOSE_QUANT, g, 256u, &p, 40u);
}

SparkStatus Skl2TrainLaunchVocabCeKlBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2VocabCeKlArgs *args)
{
    if (args == NULL || args->rows == 0u || args->vocab == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t logits_f32, targets, teacher_idx, teacher_prob, dlogits_f32, loss_out;
        uint32_t rows, vocab, teacher_k;
        float alpha_ce, alpha_kl, grad_scale;
    } p = {
        args->logits_f32, args->targets, args->teacher_idx, args->teacher_prob, args->dlogits_f32, args->loss_out,
        args->rows, args->vocab, args->teacher_k, args->alpha_ce, args->alpha_kl, args->grad_scale
    };
    SparkDeviceGrid g = { args->rows, 1u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_VOCAB_CE_KL_BWD, g, 256u, &p, (uint32_t)sizeof(p));
}

SparkStatus Skl2TrainLaunchAdamwRepack(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2AdamwStepArgs *args)
{
    if (args == NULL) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    SparkStatus st = Skl2TrainValidateArenaBinding(&args->arena);
    if (st != SPARK_STATUS_OK) {
        return st;
    }
    struct {
        uint64_t master_w, grad_f32, exp_avg, exp_avg_sq, live_codes, live_scales;
        uint32_t numel;
        float lr, beta1, beta2, bc1_inv, bc2_inv, eps, weight_decay, grad_scale;
        uint32_t repack_mode;
    } p = {
        args->arena.master_f32, args->grad_f32, args->exp_avg, args->exp_avg_sq,
        args->arena.live_codes, args->arena.live_scales, (uint32_t)args->arena.numel,
        args->lr, args->beta1, args->beta2, args->bc1_inv, args->bc2_inv,
        args->eps, args->weight_decay, args->grad_scale, args->arena.repack_mode
    };
    uint32_t blks32 = (uint32_t)((args->arena.numel + 31ull) >> 5u);
    SparkDeviceGrid g = { (blks32 + 7u) >> 3u, 1u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_ADAMW_REPACK, g, 256u, &p, (uint32_t)sizeof(p));
}

SparkStatus Skl2TrainLaunchFlashMlaFwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2FlashMlaBwdArgs *args)
{
    if (args == NULL || args->seq_q == 0u || args->heads == 0u || args->kv_heads == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t q_f32, k_f32, v_f32, o_f32, lse_f32;
        uint32_t seq_q, seq_kv, heads, kv_heads;
        float scale;
        uint32_t causal;
    } p = {
        args->q_f32, args->k_f32, args->v_f32, args->o_f32, args->lse_f32,
        args->seq_q, args->seq_kv, args->heads, args->kv_heads, args->scale, args->causal
    };
    SparkDeviceGrid g = { args->seq_q, args->heads, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_FLASH_MLA_FWD, g, 64u, &p, 64u);
}

SparkStatus Skl2TrainLaunchFlashMlaBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2FlashMlaBwdArgs *args)
{
    if (args == NULL || args->seq_q == 0u || args->heads == 0u || args->kv_heads == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t q_f32, k_f32, v_f32, o_f32, lse_f32, do_f32, dq_f32, dk_f32, dv_f32;
        uint32_t seq_q, seq_kv, heads, kv_heads;
        float scale;
        uint32_t causal;
    } p = {
        args->q_f32, args->k_f32, args->v_f32, args->o_f32, args->lse_f32,
        args->do_f32, args->dq_f32, args->dk_f32, args->dv_f32,
        args->seq_q, args->seq_kv, args->heads, args->kv_heads, args->scale, args->causal
    };
    SparkDeviceGrid g = { args->seq_q, args->heads, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_FLASH_MLA_BWD, g, 64u, &p, (uint32_t)sizeof(p));
}

SparkStatus Skl2TrainLaunchGroupedMoeBwdDx(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2GroupedMmaDesc *desc)
{
    if (desc == NULL || desc->experts == 0u || desc->k_dim == 0u || (desc->n_dim & 31u) != 0u || desc->m_padded == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t dy_codes, dy_scales, wt_codes, wt_scales, group_off, dx_f32;
        uint32_t experts, n_dim, k_dim, pad0;
    } p = {
        desc->dy_codes, desc->dy_scales, desc->rhs_codes, desc->rhs_scales, desc->group_off, desc->out_f32,
        desc->experts, desc->n_dim, desc->k_dim, 0u
    };
    SparkDeviceGrid g = { (desc->k_dim + 7u) >> 3u, (desc->m_padded + 15u) >> 4u, desc->experts };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_GROUPED_MOE_BWD_DX, g, 32u, &p, 60u);
}

SparkStatus Skl2TrainLaunchGroupedMoeBwdDw(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2GroupedMmaDesc *desc)
{
    if (desc == NULL || desc->experts == 0u || desc->n_dim == 0u || desc->k_dim == 0u || (desc->m_padded & 31u) != 0u || desc->split_k == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t dyt_codes, dyt_scales, xt_codes, xt_scales, dw_f32;
        uint32_t experts, n_dim, k_dim, m_padded, split_k, pad0;
    } p = {
        desc->dy_codes, desc->dy_scales, desc->rhs_codes, desc->rhs_scales, desc->out_f32,
        desc->experts, desc->n_dim, desc->k_dim, desc->m_padded, desc->split_k, 0u
    };
    SparkDeviceGrid g = { (desc->k_dim + 7u) >> 3u, (desc->n_dim + 15u) >> 4u, desc->experts * desc->split_k };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_GROUPED_MOE_BWD_DW, g, 32u, &p, 60u);
}

SparkStatus Skl2TrainLaunchDeterministicAllreduceF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const SparkDeviceAddress *peer_srcs, uint32_t degree, SparkDeviceAddress dst_f32, uint32_t count)
{
    if (peer_srcs == NULL || degree == 0u || degree > SKL2_TRAIN_MAX_PEERS || dst_f32 == 0u || count == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t peers[SKL2_TRAIN_MAX_PEERS];
        uint64_t dst_f32;
        uint32_t count, degree;
    } p;
    memset(&p, 0, sizeof(p));
    memcpy(p.peers, peer_srcs, (size_t)degree * sizeof(uint64_t));
    p.dst_f32 = dst_f32;
    p.count = count;
    p.degree = degree;
    SparkDeviceGrid g = { (count + 255u) >> 8u, 1u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_MESH_ALLREDUCE_F32, g, 256u, &p, (uint32_t)sizeof(p));
}

SparkStatus Skl2TrainLaunchDeterministicReduceScatterF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const SparkDeviceAddress *peer_srcs, uint32_t degree, uint32_t rank, SparkDeviceAddress dst_shard_f32, uint32_t shard_count)
{
    if (peer_srcs == NULL || degree == 0u || degree > SKL2_TRAIN_MAX_PEERS || rank >= degree || dst_shard_f32 == 0u || shard_count == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t peers[SKL2_TRAIN_MAX_PEERS];
        uint64_t dst_shard_f32;
        uint32_t shard_count, degree, rank, pad0;
    } p;
    memset(&p, 0, sizeof(p));
    memcpy(p.peers, peer_srcs, (size_t)degree * sizeof(uint64_t));
    p.dst_shard_f32 = dst_shard_f32;
    p.shard_count = shard_count;
    p.degree = degree;
    p.rank = rank;
    SparkDeviceGrid g = { (shard_count + 255u) >> 8u, 1u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_MESH_REDUCE_SCATTER_F32, g, 256u, &p, 148u);
}

SparkStatus Skl2TrainLaunchTiledGemmF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    uint32_t trans_a, uint32_t trans_b, const Skl2TiledGemmF32Args *args)
{
    if (args == NULL || args->a_f32 == 0u || args->b_f32 == 0u || args->c_f32 == 0u ||
        args->m_dim == 0u || args->n_dim == 0u || args->k_dim == 0u || (trans_a != 0u && trans_b != 0u)) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    Skl2TrainKernelId id = trans_b != 0u ? SKL2_TRAIN_K_TILED_GEMM_F32_NT
                         : (trans_a != 0u ? SKL2_TRAIN_K_TILED_GEMM_F32_TN : SKL2_TRAIN_K_TILED_GEMM_F32_NN);
    struct {
        uint64_t a_f32, b_f32, c_f32;
        uint32_t m_dim, n_dim, k_dim;
        float alpha, beta;
        uint32_t pad0;
    } p = { args->a_f32, args->b_f32, args->c_f32, args->m_dim, args->n_dim, args->k_dim, args->alpha, args->beta, 0u };
    SparkDeviceGrid g = { (args->n_dim + 31u) >> 5u, (args->m_dim + 31u) >> 5u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, id, g, 256u, &p, 44u);
}

SparkStatus Skl2TrainLaunchPackPad64F32ToBf16(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress src_f32, SparkDeviceAddress dst_bf16x2, uint32_t rows, uint32_t k_dim, uint32_t k_pad_pairs)
{
    if (src_f32 == 0u || dst_bf16x2 == 0u || rows == 0u || k_dim == 0u || k_pad_pairs == 0u || (k_pad_pairs << 1u) < k_dim) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t src_f32, dst_bf16x2;
        uint32_t rows, k_dim, k_pad_pairs, pad0;
    } p = { src_f32, dst_bf16x2, rows, k_dim, k_pad_pairs, 0u };
    uint32_t quads = (k_pad_pairs + 1u) >> 1u;
    SparkDeviceGrid g = { (quads + 127u) >> 7u, rows < 1024u ? rows : 1024u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_PACK_PAD64_F32_TO_BF16, g, 128u, &p, 28u);
}

SparkStatus Skl2TrainLaunchTransposePad64Bf16(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress src_bf16, SparkDeviceAddress dst_bf16x2, uint32_t src_rows_k, uint32_t src_cols_r, uint32_t k_pad_pairs)
{
    if (src_bf16 == 0u || dst_bf16x2 == 0u || src_rows_k == 0u || src_cols_r == 0u || k_pad_pairs == 0u || (k_pad_pairs << 1u) < src_rows_k) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t src_bf16, dst_bf16x2;
        uint32_t src_rows_k, src_cols_r, k_pad_pairs, pad0;
    } p = { src_bf16, dst_bf16x2, src_rows_k, src_cols_r, k_pad_pairs, 0u };
    SparkDeviceGrid g = { (src_cols_r + 31u) >> 5u, ((k_pad_pairs << 1u) + 31u) >> 5u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_TRANSPOSE_PAD64_BF16, g, 256u, &p, 28u);
}

SparkStatus Skl2TrainLaunchTokenEmbedBwdF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2TokenEmbedBwdArgs *args)
{
    if (args == NULL || args->tok_ids == 0u || args->dy_f32 == 0u || args->dw_tok_f32 == 0u ||
        args->rows == 0u || args->dim == 0u || args->vocab == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t tok_ids, dy_f32, dw_tok_f32;
        uint32_t rows, dim, vocab, pad0;
    } p = { args->tok_ids, args->dy_f32, args->dw_tok_f32, args->rows, args->dim, args->vocab, 0u };
    SparkDeviceGrid g = { args->rows, (args->dim + 255u) >> 8u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_TOKEN_EMBED_BWD_F32, g, 256u, &p, 36u);
}

SparkStatus Skl2TrainLaunchGradNormSqF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress grad_f32, SparkDeviceAddress out_sq_f32, uint32_t count)
{
    if (grad_f32 == 0u || out_sq_f32 == 0u || count == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t grad_f32, out_sq_f32;
        uint32_t count, pad0;
    } p = { grad_f32, out_sq_f32, count, 0u };
    uint32_t quads = (count + 3u) >> 2u;
    SparkDeviceGrid g = { (quads + 255u) >> 8u, 1u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_GRAD_NORM_SQ_F32, g, 256u, &p, 20u);
}

SparkStatus Skl2TrainLaunchVecAxpbyF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress x_f32, SparkDeviceAddress y_f32, SparkDeviceAddress z_f32, uint32_t count, float alpha, float beta)
{
    if (x_f32 == 0u || z_f32 == 0u || (beta != 0.0f && y_f32 == 0u) || count == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    struct {
        uint64_t x_f32, y_f32, z_f32;
        uint32_t count;
        float alpha, beta;
        uint32_t pad0;
    } p = { x_f32, y_f32, z_f32, count, alpha, beta, 0u };
    SparkDeviceGrid g = { (count + 255u) >> 8u, 1u, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_VEC_AXPBY_F32, g, 256u, &p, 36u);
}

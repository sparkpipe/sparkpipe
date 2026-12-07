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
    "mesh_reduce_scatter_sum_f32"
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
    SparkStatus st = SparkDeviceLibraryLoad(&bridge->library, cubin_path, "skl2_train_kllm01");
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
        uint32_t causal, pad0;
    } p = {
        args->q_f32, args->k_f32, args->v_f32, args->o_f32, args->lse_f32,
        args->seq_q, args->seq_kv, args->heads, args->kv_heads, args->scale, args->causal, 0u
    };
    SparkDeviceGrid g = { args->seq_q, args->heads, 1u };
    return Skl2TrainLaunchRaw(bridge, queue, SKL2_TRAIN_K_FLASH_MLA_FWD, g, 64u, &p, 68u);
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

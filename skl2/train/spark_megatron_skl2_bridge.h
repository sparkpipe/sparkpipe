#ifndef SPARKPIPE_SPARK_MEGATRON_SKL2_BRIDGE_H
#define SPARKPIPE_SPARK_MEGATRON_SKL2_BRIDGE_H

#include <stddef.h>
#include <stdint.h>
#include "sparkpipe/spark_device.h"
#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_WEIGHTD_ARENA_TRAINABLE 0x00000100u
#define SKL2_TRAIN_MAX_PEERS 16u
#define SKL2_TRAIN_REPACK_NONE 0u
#define SKL2_TRAIN_REPACK_MXFP8_E4M3 1u
#define SKL2_TRAIN_REPACK_MXFP4_E2M1 2u

typedef enum Skl2TrainKernelId {
    SKL2_TRAIN_K_SWIGLU_BWD = 0, SKL2_TRAIN_K_ROPE_BWD = 1, SKL2_TRAIN_K_RMSNORM_BWD = 2,
    SKL2_TRAIN_K_VOCAB_CE_KL_BWD = 3, SKL2_TRAIN_K_ADAMW_REPACK = 4, SKL2_TRAIN_K_MOE_COMBINE_BWD = 5,
    SKL2_TRAIN_K_MOE_HIST = 6, SKL2_TRAIN_K_MOE_BIAS_AUXFREE = 7, SKL2_TRAIN_K_FLASH_MLA_FWD = 8,
    SKL2_TRAIN_K_FLASH_MLA_BWD = 9, SKL2_TRAIN_K_GDN_KDA_BWD = 10, SKL2_TRAIN_K_MXFP8_TRANSPOSE_QUANT = 11,
    SKL2_TRAIN_K_GROUPED_MOE_BWD_DX = 12, SKL2_TRAIN_K_GROUPED_MOE_BWD_DW = 13,
    SKL2_TRAIN_K_MESH_ALLREDUCE_F32 = 14, SKL2_TRAIN_K_MESH_REDUCE_SCATTER_F32 = 15,
    SKL2_TRAIN_K_EMBED_KTOK_ENGRAM_FWD = 16, SKL2_TRAIN_K_EMBED_KTOK_ENGRAM_BWD = 17,
    SKL2_TRAIN_K_GRAD_NORM_SQ_F32 = 18, SKL2_TRAIN_K_ADAMW_BF16_SHADOW = 19,
    SKL2_TRAIN_K_GQA_SPECTREE_FWD = 20, SKL2_TRAIN_K_GQA_SPECTREE_BWD_DQ = 21,
    SKL2_TRAIN_K_GQA_SPECTREE_BWD_DKV = 22, SKL2_TRAIN_K_BF16_PACK_PAD64 = 23,
    SKL2_TRAIN_K_F32_TRANS_PAD64_BF16 = 24, SKL2_TRAIN_K_BF16_TRANS_PAD64 = 25,
    SKL2_TRAIN_K_QMMA_NT_BF16_F32 = 26, SKL2_TRAIN_K_GRAFT_GEMM_FP8_NT_FWD = 27,
    SKL2_TRAIN_K_GRAFT_GEMM_INT4_NT_FWD = 28, SKL2_TRAIN_K_AR_PACK_BF16_SYS = 29,
    SKL2_TRAIN_K_AR_ACCUM_BF16_SYS = 30, SKL2_TRAIN_K_AR_UNPACK_BF16_SYS = 31,
    SKL2_TRAIN_KERNEL_COUNT = 32
} Skl2TrainKernelId;

typedef struct Skl2TrainArenaBinding {
    SparkDeviceAddress master_f32, live_codes, live_scales;
    uint64_t numel;
    uint32_t arena_flags, repack_mode;
} Skl2TrainArenaBinding;
typedef struct Skl2SwigluBwdArgs {
    SparkDeviceAddress gate_up_bf16, dout_bf16, dgate_up_bf16;
    uint32_t rows, inter_dim;
} Skl2SwigluBwdArgs;
typedef struct Skl2RopeBwdArgs {
    SparkDeviceAddress dy_bf16, positions, inv_freq, dx_bf16;
    uint32_t rows, heads, head_dim;
} Skl2RopeBwdArgs;
typedef struct Skl2RmsnormBwdArgs {
    SparkDeviceAddress x_f32, gamma_f32, dy_f32, dres_in_f32, dx_f32, dgamma_f32;
    uint32_t rows, dim;
    float eps;
} Skl2RmsnormBwdArgs;
typedef struct Skl2MoeCombineBwdArgs {
    SparkDeviceAddress dy_bf16, x_exp_bf16, route_slot, route_weight, dx_exp_bf16, droute_weight_f32;
    uint32_t tokens, top_k, hidden;
} Skl2MoeCombineBwdArgs;
typedef struct Skl2GdnKdaBwdArgs {
    SparkDeviceAddress q_f32, k_f32, v_f32, g_f32, do_f32, state_buf_f32, dq_f32, dk_f32, dv_f32, dg_f32;
    uint32_t batch_heads, seq_len, dv_dim;
} Skl2GdnKdaBwdArgs;
typedef struct Skl2Mxfp8TransposeQuantArgs {
    SparkDeviceAddress src_f32, dst_codes, dst_scales;
    uint32_t rows, cols, seed_lo, seed_hi;
} Skl2Mxfp8TransposeQuantArgs;
typedef struct Skl2GroupedMmaDesc {
    SparkDeviceAddress dy_codes, dy_scales, rhs_codes, rhs_scales, group_off, out_f32;
    uint32_t experts, n_dim, k_dim, m_padded, split_k;
} Skl2GroupedMmaDesc;
typedef struct Skl2VocabCeKlArgs {
    SparkDeviceAddress logits_f32, targets, teacher_idx, teacher_prob, dlogits_f32, loss_out;
    uint32_t rows, vocab, teacher_k;
    float alpha_ce, alpha_kl, grad_scale;
} Skl2VocabCeKlArgs;
typedef struct Skl2AdamwStepArgs {
    Skl2TrainArenaBinding arena;
    SparkDeviceAddress grad_f32, exp_avg, exp_avg_sq;
    float lr, beta1, beta2, bc1_inv, bc2_inv, eps, weight_decay, grad_scale;
} Skl2AdamwStepArgs;
typedef struct Skl2FlashMlaBwdArgs {
    SparkDeviceAddress q_f32, k_f32, v_f32, o_f32, lse_f32, do_f32, dq_f32, dk_f32, dv_f32;
    uint32_t seq_q, seq_kv, heads, kv_heads;
    float scale;
    uint32_t causal;
} Skl2FlashMlaBwdArgs;
typedef struct Skl2EmbedKtokEngramArgs {
    SparkDeviceAddress tok_ids, ktok_meta, io_x_f32, tab_tok, tab_ktok, tab_engram;
    uint32_t n_rows, d_model, k_half_mask, e_mask;
    float ktok_scale, engram_scale;
} Skl2EmbedKtokEngramArgs;
typedef struct Skl2AdamwBf16ShadowArgs {
    SparkDeviceAddress master_w, grad_f32, exp_avg, exp_avg_sq, live_bf16x2;
    uint32_t numel;
    float lr, beta1, beta2, bc1_inv, bc2_inv, eps, weight_decay, grad_scale;
} Skl2AdamwBf16ShadowArgs;
typedef struct Skl2GqaSpectreeArgs {
    SparkDeviceAddress q_f32, k_f32, v_f32, tree_mask, o_f32, lse_f32, do_f32, dq_f32, dk_f32, dv_f32, ddelta_f32;
    uint32_t batch_size, q_len, kv_len, heads, kv_heads, gqa_shift, prefix_len, mode;
    float scale;
} Skl2GqaSpectreeArgs;
typedef struct Skl2QmmaBf16GemmArgs {
    SparkDeviceAddress a_bf16, b_bf16, c_f32;
    uint32_t m_dim, n_dim, k_pad64;
    float alpha, beta;
} Skl2QmmaBf16GemmArgs;
typedef struct Skl2GraftGemmArgs {
    SparkDeviceAddress x_ptr, w_ptr, scale_ptr, y_ptr;
    uint32_t m_dim, n_dim, k_dim, block_shift_or_signed, x_is_bf16;
    float zero_point, alpha, beta;
} Skl2GraftGemmArgs;
typedef struct Skl2TrainBridge {
    SparkDeviceLibrary *library;
    SparkDeviceKernel *kernels[SKL2_TRAIN_KERNEL_COUNT];
} Skl2TrainBridge;

const char *Skl2TrainKernelName(Skl2TrainKernelId id);
SparkStatus Skl2TrainBridgeOpen(Skl2TrainBridge *bridge, const char *cubin_path);
void Skl2TrainBridgeClose(Skl2TrainBridge *bridge);
SparkStatus Skl2TrainValidateArenaBinding(const Skl2TrainArenaBinding *binding);
SparkStatus Skl2TrainLaunchSwigluBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2SwigluBwdArgs *args);
SparkStatus Skl2TrainLaunchRopeBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2RopeBwdArgs *args);
SparkStatus Skl2TrainLaunchRmsnormBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2RmsnormBwdArgs *args);
SparkStatus Skl2TrainLaunchVocabCeKlBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2VocabCeKlArgs *args);
SparkStatus Skl2TrainLaunchAdamwRepack(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2AdamwStepArgs *args);
SparkStatus Skl2TrainLaunchMoeCombineBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2MoeCombineBwdArgs *args);
SparkStatus Skl2TrainLaunchMoeExpertHist(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	SparkDeviceAddress route_global, SparkDeviceAddress expert_counts, uint32_t total_routes, uint32_t experts);
SparkStatus Skl2TrainLaunchMoeRouterBiasAuxfree(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	SparkDeviceAddress expert_counts, SparkDeviceAddress bias_f32, uint32_t total_routes, uint32_t experts,
	float step_size, float clamp_abs);
SparkStatus Skl2TrainLaunchFlashMlaFwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2FlashMlaBwdArgs *args);
SparkStatus Skl2TrainLaunchFlashMlaBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2FlashMlaBwdArgs *args);
SparkStatus Skl2TrainLaunchGdnKdaBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2GdnKdaBwdArgs *args);
SparkStatus Skl2TrainLaunchMxfp8TransposeQuant(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2Mxfp8TransposeQuantArgs *args);
SparkStatus Skl2TrainLaunchGroupedMoeBwdDx(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2GroupedMmaDesc *desc);
SparkStatus Skl2TrainLaunchGroupedMoeBwdDw(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2GroupedMmaDesc *desc);
SparkStatus Skl2TrainLaunchDeterministicAllreduceF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const SparkDeviceAddress *peer_srcs, uint32_t degree, SparkDeviceAddress dst_f32, uint32_t count);
SparkStatus Skl2TrainLaunchDeterministicReduceScatterF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const SparkDeviceAddress *peer_srcs, uint32_t degree, uint32_t rank, SparkDeviceAddress dst_shard_f32,
	uint32_t shard_count);
SparkStatus Skl2TrainLaunchEmbedKtokEngramFwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2EmbedKtokEngramArgs *args);
SparkStatus Skl2TrainLaunchEmbedKtokEngramBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2EmbedKtokEngramArgs *args);
SparkStatus Skl2TrainLaunchGradNormSqF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	SparkDeviceAddress grad_f32, SparkDeviceAddress out_sq_f32, uint32_t numel);
SparkStatus Skl2TrainLaunchAdamwBf16Shadow(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2AdamwBf16ShadowArgs *args);
SparkStatus Skl2TrainLaunchGqaSpectreeFwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2GqaSpectreeArgs *args);
SparkStatus Skl2TrainLaunchGqaSpectreeBwdDq(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2GqaSpectreeArgs *args);
SparkStatus Skl2TrainLaunchGqaSpectreeBwdDkv(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2GqaSpectreeArgs *args);
SparkStatus Skl2TrainLaunchBf16PackPad64(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	SparkDeviceAddress src_f32, SparkDeviceAddress dst_bf16x2, uint32_t rows, uint32_t k_dim, uint32_t k_pad_pairs);
SparkStatus Skl2TrainLaunchF32TransPad64Bf16(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	SparkDeviceAddress src_f32, SparkDeviceAddress dst_bf16x2, uint32_t src_rows_k, uint32_t src_cols_r,
	uint32_t k_pad_pairs);
SparkStatus Skl2TrainLaunchBf16TransPad64(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	SparkDeviceAddress src_bf16, SparkDeviceAddress dst_bf16x2, uint32_t src_rows_k, uint32_t src_cols_r,
	uint32_t k_pad_pairs);
SparkStatus Skl2TrainLaunchQmmaNtBf16F32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2QmmaBf16GemmArgs *args);
SparkStatus Skl2TrainLaunchGraftGemmFp8NtFwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2GraftGemmArgs *args);
SparkStatus Skl2TrainLaunchGraftGemmInt4NtFwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	const Skl2GraftGemmArgs *args);
SparkStatus Skl2TrainLaunchArPackF32ToBf16Sys(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	SparkDeviceAddress src_f32, SparkDeviceAddress dst_bf16, uint32_t n_elem, uint32_t pad_elem);
SparkStatus Skl2TrainLaunchArAccumBf16Sys(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	SparkDeviceAddress acc_bf16x2, SparkDeviceAddress peer_bf16x2, uint32_t n_octs);
SparkStatus Skl2TrainLaunchArUnpackBf16SysToF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
	SparkDeviceAddress src_bf16, SparkDeviceAddress dst_f32, uint32_t n_elem, float scale);

#ifdef __cplusplus
}
#endif
#endif

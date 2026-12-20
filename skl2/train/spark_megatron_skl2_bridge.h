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
    SKL2_TRAIN_K_SWIGLU_BWD = 0,
    SKL2_TRAIN_K_ROPE_BWD = 1,
    SKL2_TRAIN_K_RMSNORM_BWD = 2,
    SKL2_TRAIN_K_VOCAB_CE_KL_BWD = 3,
    SKL2_TRAIN_K_ADAMW_REPACK = 4,
    SKL2_TRAIN_K_MOE_COMBINE_BWD = 5,
    SKL2_TRAIN_K_MOE_HIST = 6,
    SKL2_TRAIN_K_MOE_BIAS_AUXFREE = 7,
    SKL2_TRAIN_K_FLASH_MLA_FWD = 8,
    SKL2_TRAIN_K_FLASH_MLA_BWD = 9,
    SKL2_TRAIN_K_GDN_KDA_BWD = 10,
    SKL2_TRAIN_K_MXFP8_TRANSPOSE_QUANT = 11,
    SKL2_TRAIN_K_GROUPED_MOE_BWD_DX = 12,
    SKL2_TRAIN_K_GROUPED_MOE_BWD_DW = 13,
    SKL2_TRAIN_K_MESH_ALLREDUCE_F32 = 14,
    SKL2_TRAIN_K_MESH_REDUCE_SCATTER_F32 = 15,
    SKL2_TRAIN_K_TILED_GEMM_F32_NT = 16,
    SKL2_TRAIN_K_TILED_GEMM_F32_NN = 17,
    SKL2_TRAIN_K_TILED_GEMM_F32_TN = 18,
    SKL2_TRAIN_K_PACK_PAD64_F32_TO_BF16 = 19,
    SKL2_TRAIN_K_TRANSPOSE_PAD64_BF16 = 20,
    SKL2_TRAIN_K_TOKEN_EMBED_BWD_F32 = 21,
    SKL2_TRAIN_K_GRAD_NORM_SQ_F32 = 22,
    SKL2_TRAIN_K_VEC_AXPBY_F32 = 23,
    SKL2_TRAIN_KERNEL_COUNT = 24
} Skl2TrainKernelId;

typedef struct Skl2TrainArenaBinding {
    SparkDeviceAddress master_f32;
    SparkDeviceAddress live_codes;
    SparkDeviceAddress live_scales;
    uint64_t numel;
    uint32_t arena_flags;
    uint32_t repack_mode;
} Skl2TrainArenaBinding;

typedef struct Skl2SwigluBwdArgs {
    SparkDeviceAddress gate_up_bf16;
    SparkDeviceAddress dout_bf16;
    SparkDeviceAddress dgate_up_bf16;
    uint32_t rows;
    uint32_t inter_dim;
} Skl2SwigluBwdArgs;

typedef struct Skl2RopeBwdArgs {
    SparkDeviceAddress dy_bf16;
    SparkDeviceAddress positions;
    SparkDeviceAddress inv_freq;
    SparkDeviceAddress dx_bf16;
    uint32_t rows;
    uint32_t heads;
    uint32_t head_dim;
} Skl2RopeBwdArgs;

typedef struct Skl2RmsnormBwdArgs {
    SparkDeviceAddress x_f32;
    SparkDeviceAddress gamma_f32;
    SparkDeviceAddress dy_f32;
    SparkDeviceAddress dres_in_f32;
    SparkDeviceAddress dx_f32;
    SparkDeviceAddress dgamma_f32;
    uint32_t rows;
    uint32_t dim;
    float eps;
} Skl2RmsnormBwdArgs;

typedef struct Skl2MoeCombineBwdArgs {
    SparkDeviceAddress dy_bf16;
    SparkDeviceAddress x_exp_bf16;
    SparkDeviceAddress route_slot;
    SparkDeviceAddress route_weight;
    SparkDeviceAddress dx_exp_bf16;
    SparkDeviceAddress droute_weight_f32;
    uint32_t tokens;
    uint32_t top_k;
    uint32_t hidden;
} Skl2MoeCombineBwdArgs;

typedef struct Skl2GdnKdaBwdArgs {
    SparkDeviceAddress q_f32;
    SparkDeviceAddress k_f32;
    SparkDeviceAddress v_f32;
    SparkDeviceAddress g_f32;
    SparkDeviceAddress do_f32;
    SparkDeviceAddress state_buf_f32;
    SparkDeviceAddress dq_f32;
    SparkDeviceAddress dk_f32;
    SparkDeviceAddress dv_f32;
    SparkDeviceAddress dg_f32;
    uint32_t batch_heads;
    uint32_t seq_len;
    uint32_t dv_dim;
} Skl2GdnKdaBwdArgs;

typedef struct Skl2Mxfp8TransposeQuantArgs {
    SparkDeviceAddress src_f32;
    SparkDeviceAddress dst_codes;
    SparkDeviceAddress dst_scales;
    uint32_t rows;
    uint32_t cols;
    uint32_t seed_lo;
    uint32_t seed_hi;
} Skl2Mxfp8TransposeQuantArgs;

typedef struct Skl2GroupedMmaDesc {
    SparkDeviceAddress dy_codes;
    SparkDeviceAddress dy_scales;
    SparkDeviceAddress rhs_codes;
    SparkDeviceAddress rhs_scales;
    SparkDeviceAddress group_off;
    SparkDeviceAddress out_f32;
    uint32_t experts;
    uint32_t n_dim;
    uint32_t k_dim;
    uint32_t m_padded;
    uint32_t split_k;
} Skl2GroupedMmaDesc;

typedef struct Skl2VocabCeKlArgs {
    SparkDeviceAddress logits_f32;
    SparkDeviceAddress targets;
    SparkDeviceAddress teacher_idx;
    SparkDeviceAddress teacher_prob;
    SparkDeviceAddress dlogits_f32;
    SparkDeviceAddress loss_out;
    uint32_t rows;
    uint32_t vocab;
    uint32_t teacher_k;
    float alpha_ce;
    float alpha_kl;
    float grad_scale;
} Skl2VocabCeKlArgs;

typedef struct Skl2AdamwStepArgs {
    Skl2TrainArenaBinding arena;
    SparkDeviceAddress grad_f32;
    SparkDeviceAddress exp_avg;
    SparkDeviceAddress exp_avg_sq;
    float lr;
    float beta1;
    float beta2;
    float bc1_inv;
    float bc2_inv;
    float eps;
    float weight_decay;
    float grad_scale;
} Skl2AdamwStepArgs;

typedef struct Skl2FlashMlaBwdArgs {
    SparkDeviceAddress q_f32;
    SparkDeviceAddress k_f32;
    SparkDeviceAddress v_f32;
    SparkDeviceAddress o_f32;
    SparkDeviceAddress lse_f32;
    SparkDeviceAddress do_f32;
    SparkDeviceAddress dq_f32;
    SparkDeviceAddress dk_f32;
    SparkDeviceAddress dv_f32;
    uint32_t seq_q;
    uint32_t seq_kv;
    uint32_t heads;
    uint32_t kv_heads;
    float scale;
    uint32_t causal;
} Skl2FlashMlaBwdArgs;

typedef struct Skl2TiledGemmF32Args {
    SparkDeviceAddress a_f32;
    SparkDeviceAddress b_f32;
    SparkDeviceAddress c_f32;
    uint32_t m_dim;
    uint32_t n_dim;
    uint32_t k_dim;
    float alpha;
    float beta;
} Skl2TiledGemmF32Args;

typedef struct Skl2TokenEmbedBwdArgs {
    SparkDeviceAddress tok_ids;
    SparkDeviceAddress dy_f32;
    SparkDeviceAddress dw_tok_f32;
    uint32_t rows;
    uint32_t dim;
    uint32_t vocab;
} Skl2TokenEmbedBwdArgs;

typedef struct Skl2TrainBridge {
    SparkDeviceLibrary *library;
    SparkDeviceKernel *kernels[SKL2_TRAIN_KERNEL_COUNT];
} Skl2TrainBridge;

const char *Skl2TrainKernelName(Skl2TrainKernelId id);
SparkStatus Skl2TrainBridgeOpen(Skl2TrainBridge *bridge, const char *cubin_path);
void Skl2TrainBridgeClose(Skl2TrainBridge *bridge);
SparkStatus Skl2TrainValidateArenaBinding(const Skl2TrainArenaBinding *binding);

SparkStatus Skl2TrainLaunchSwigluBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2SwigluBwdArgs *args);
SparkStatus Skl2TrainLaunchRopeBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2RopeBwdArgs *args);
SparkStatus Skl2TrainLaunchRmsnormBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2RmsnormBwdArgs *args);
SparkStatus Skl2TrainLaunchVocabCeKlBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2VocabCeKlArgs *args);
SparkStatus Skl2TrainLaunchAdamwRepack(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2AdamwStepArgs *args);
SparkStatus Skl2TrainLaunchMoeCombineBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2MoeCombineBwdArgs *args);
SparkStatus Skl2TrainLaunchMoeExpertHist(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress route_global, SparkDeviceAddress expert_counts, uint32_t total_routes, uint32_t experts);
SparkStatus Skl2TrainLaunchMoeRouterBiasAuxfree(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress expert_counts, SparkDeviceAddress bias_f32, uint32_t total_routes, uint32_t experts, float step_size, float clamp_abs);
SparkStatus Skl2TrainLaunchFlashMlaFwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2FlashMlaBwdArgs *args);
SparkStatus Skl2TrainLaunchFlashMlaBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2FlashMlaBwdArgs *args);
SparkStatus Skl2TrainLaunchGdnKdaBwd(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2GdnKdaBwdArgs *args);
SparkStatus Skl2TrainLaunchMxfp8TransposeQuant(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2Mxfp8TransposeQuantArgs *args);
SparkStatus Skl2TrainLaunchGroupedMoeBwdDx(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2GroupedMmaDesc *desc);
SparkStatus Skl2TrainLaunchGroupedMoeBwdDw(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2GroupedMmaDesc *desc);
SparkStatus Skl2TrainLaunchDeterministicAllreduceF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const SparkDeviceAddress *peer_srcs, uint32_t degree, SparkDeviceAddress dst_f32, uint32_t count);
SparkStatus Skl2TrainLaunchDeterministicReduceScatterF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    const SparkDeviceAddress *peer_srcs, uint32_t degree, uint32_t rank, SparkDeviceAddress dst_shard_f32, uint32_t shard_count);
SparkStatus Skl2TrainLaunchTiledGemmF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    uint32_t trans_a, uint32_t trans_b, const Skl2TiledGemmF32Args *args);
SparkStatus Skl2TrainLaunchPackPad64F32ToBf16(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress src_f32, SparkDeviceAddress dst_bf16x2, uint32_t rows, uint32_t k_dim, uint32_t k_pad_pairs);
SparkStatus Skl2TrainLaunchTransposePad64Bf16(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress src_bf16, SparkDeviceAddress dst_bf16x2, uint32_t src_rows_k, uint32_t src_cols_r, uint32_t k_pad_pairs);
SparkStatus Skl2TrainLaunchTokenEmbedBwdF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue, const Skl2TokenEmbedBwdArgs *args);
SparkStatus Skl2TrainLaunchGradNormSqF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress grad_f32, SparkDeviceAddress out_sq_f32, uint32_t count);
SparkStatus Skl2TrainLaunchVecAxpbyF32(const Skl2TrainBridge *bridge, SparkDeviceQueue *queue,
    SparkDeviceAddress x_f32, SparkDeviceAddress y_f32, SparkDeviceAddress z_f32, uint32_t count, float alpha, float beta);

#ifdef __cplusplus
}
#endif

#endif

#ifndef SPARKPIPE_SPARK_SKL2_PILLARS_H
#define SPARKPIPE_SPARK_SKL2_PILLARS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum
{
    SKL2_PILLAR_OK = 0,
    SKL2_PILLAR_ERR_ARG = -1,
    SKL2_PILLAR_ERR_CUDA_TAINT = -2,
    SKL2_PILLAR_ERR_SPILL = -3,
    SKL2_PILLAR_ERR_SSA = -4,
    SKL2_PILLAR_ERR_ISA = -5,
    SKL2_PILLAR_ERR_BARRIER = -6,
    SKL2_PILLAR_ERR_PARITY = -7,
    SKL2_PILLAR_ERR_ABI = -8,
    SKL2_PILLAR_ERR_BOUNDS = -9,
    SKL2_PILLAR_ERR_QUANT = -10,
    SKL2_PILLAR_ERR_GRAPH = -11,
    SKL2_PILLAR_ERR_PROGRESS = -12,
    SKL2_PILLAR_ERR_MDL = -13,
    SKL2_PILLAR_ERR_TRAIN = -14
};

enum
{
    SKL2_SG_PTR = 1u,
    SKL2_SG_U32 = 2u,
    SKL2_SG_U64 = 3u,
    SKL2_SG_I32 = 4u,
    SKL2_SG_F32 = 5u,
    SKL2_SG_U16 = 6u,
    SKL2_SG_U8 = 7u,
    SKL2_SG_BLOB = 8u
};

enum
{
    SKL2_IR_NOP = 0u,
    SKL2_IR_IADD3 = 1u,
    SKL2_IR_FMA = 2u,
    SKL2_IR_LDG = 3u,
    SKL2_IR_STG = 4u,
    SKL2_IR_BAR_SYNC = 5u
};

typedef struct Skl2RegallocBudget
{
    uint32_t lmem_bytes;
    uint32_t spill_rw[2];
    uint32_t gpr_budget[2];
    uint32_t smem_budget[2];
    uint32_t metal_smem_spills;
} Skl2RegallocBudget;

typedef struct Skl2SsaUseSite
{
    uint32_t reg_id;
    uint32_t def_site[2];
    uint32_t use_site[2];
    uint16_t reg_class;
} Skl2SsaUseSite;

typedef struct Skl2CfgGraph
{
    uint32_t num_blocks;
    uint32_t num_regs;
    const uint32_t *dom_mask;
    const uint64_t *use_mask;
    const uint64_t *def_mask;
    const uint32_t *succ_mask;
} Skl2CfgGraph;

typedef struct Skl2IrInsn
{
    uint32_t ir_op;
    uint32_t regs[3];
    uint32_t pred[2];
    uint32_t sched[5];
    uint16_t isa_ver;
} Skl2IrInsn;

typedef struct Skl2SassWord128
{
    uint64_t lo;
    uint64_t hi;
    uint16_t sm_arch;
    uint8_t stall_cycles;
    uint8_t yield_flag;
} Skl2SassWord128;

typedef struct Skl2BarrierSite
{
    uint32_t block_and_depth[2];
    uint32_t masks_and_step[3];
    uint16_t arch_tag;
} Skl2BarrierSite;

typedef struct Skl2SmemInterval
{
    uint32_t region_and_write[3];
    uint32_t step_range[2];
    uint8_t bank_phase;
    uint16_t bank_stride;
} Skl2SmemInterval;

typedef struct Skl2ParitySpec
{
    const float *ref_f32;
    const float *cand_f32;
    const uint32_t *ref_u32;
    const uint32_t *cand_u32;
    size_t count;
    float abs_tol;
    float rel_tol;
    uint32_t max_ulp;
    uint32_t is_integer_mode;
} Skl2ParitySpec;

typedef struct Skl2SgArgSlot
{
    uint64_t ptr_or_val;
    uint32_t attr[3];
    uint16_t abi_slot;
    uint8_t addr_space;
} Skl2SgArgSlot;

typedef struct Skl2LaunchSigDesc
{
    const Skl2SgArgSlot *args;
    uint32_t counts[2];
    uint32_t grid[3];
    uint32_t block[3];
} Skl2LaunchSigDesc;

typedef struct Skl2TailPredPlan
{
    uint32_t geom[3];
    uint64_t inbound_mask;
    uint32_t clamped_indices[64];
} Skl2TailPredPlan;

typedef struct Skl2QuantGemmSpec
{
    const float *act_f32;
    const int8_t *weight_q;
    const uint8_t *scale_ue8m0;
    float *out_f32;
    uint32_t shape_mnk[3];
    int32_t zero_point;
} Skl2QuantGemmSpec;

typedef struct Skl2GraphPtrPatch
{
    uint32_t slot_index;
    uint64_t new_device_ptr;
    uint32_t align_mask;
    uint16_t expert_rank;
} Skl2GraphPtrPatch;

typedef struct Skl2GraphArenaCtx
{
    uint64_t *graph_slots;
    uint32_t slot_count;
    uint64_t arena_span[2];
    uint64_t gen_pair[2];
} Skl2GraphArenaCtx;

typedef struct Skl2PersistentQueue
{
    uint32_t ring[4];
    uint32_t flags[2];
    uint64_t epoch_seq;
    uint8_t drain_mode;
} Skl2PersistentQueue;

typedef struct Skl2SpecTreeM16
{
    uint32_t node_count;
    int32_t parent_idx[16];
    uint32_t draft_tok[16];
    uint32_t target_tok[16];
    uint32_t accepted_path[16];
    uint32_t accepted_len;
    uint32_t committed_bonus_tok;
} Skl2SpecTreeM16;

typedef struct Skl2AstMdlInput
{
    const uint32_t *canon_node_kinds;
    size_t node_count;
    uint32_t comment_count;
    uint32_t dup_window_hits;
    uint32_t removed_dead_bytes;
} Skl2AstMdlInput;

typedef struct Skl2TrainDispatchSpec
{
    uint64_t master_ptr;
    uint32_t cfg[6];
    uint16_t stream_domain;
    uint64_t step_seed;
} Skl2TrainDispatchSpec;

typedef struct Skl2AdjointProbe
{
    uint32_t op_kind;
    uint32_t length;
    const double *primals;
    const double *tangents;
    const double *cotangents;
    double rel_tol;
} Skl2AdjointProbe;

typedef struct Kllm6UpcycleBank
{
    const float *base_logits;
    const float *domain_deltas;
    float *alpha_dom;
    float *out_logits;
    uint32_t num_domains;
    uint32_t vocab_size;
} Kllm6UpcycleBank;

typedef struct Skl2FlashKlSpec
{
    const float *logits_f32;
    const uint32_t *teacher_idx;
    const float *teacher_prob;
    float *dlogits_f32;
    uint32_t counts[3];
    float weights[3];
} Skl2FlashKlSpec;

int32_t skl2_zero_cuda_elf(const uint8_t *image, size_t image_bytes);
int32_t skl2_zero_spill_check(const Skl2RegallocBudget *budget);
int32_t skl2_ssa_dom_check(const Skl2CfgGraph *cfg, const Skl2SsaUseSite *uses, size_t use_count);
int32_t skl2c_liveness_analyze(const Skl2CfgGraph *cfg, uint64_t *live_in, uint64_t *live_out);
int32_t skl2c_isel_lower(const Skl2IrInsn *ir, uint32_t *out_hw_opc);
int32_t skl2c_encode_insn(const Skl2IrInsn *ir, Skl2SassWord128 *out_word);
int32_t skl2_barrier_uniform(const Skl2BarrierSite *sites, size_t site_count);
int32_t skl2_smem_alias_check(
    const Skl2SmemInterval *ivs,
    size_t iv_count,
    const uint32_t *bar_steps,
    size_t bar_count);
int32_t skl2_parity_verify_kernel(const Skl2ParitySpec *spec, double *out_pass_rate);
int32_t skl2_launch_validate_sig(const Skl2LaunchSigDesc *desc);
int32_t skl2_tail_pred_lower(Skl2TailPredPlan *plan);
int32_t skl2_reduce_deterministic(const float *lane_vals, size_t count, float *out_sum);
int32_t skl2_quant_gemm_launch(const Skl2QuantGemmSpec *spec);
int32_t skl2_graph_patch_ptrs(
    Skl2GraphArenaCtx *ctx,
    const Skl2GraphPtrPatch *patches,
    size_t patch_count);
int32_t skl2_persistent_queue_step(Skl2PersistentQueue *q, uint32_t *out_work_item);
int32_t skl2_spec_tree_verify(Skl2SpecTreeM16 *tree);
int32_t skl2_ast_mdl_score(const Skl2AstMdlInput *inp, uint64_t *out_mdl_score);
int32_t spark_megatron_skl2_dispatch(const Skl2TrainDispatchSpec *spec, uint32_t *out_grid_x);
int32_t skl2_bwd_adjoint_check(const Skl2AdjointProbe *probe, double *out_rel_err);
int32_t kllm_upcycle_zero_drift(Kllm6UpcycleBank *bank, double *out_kl_div);
int32_t skl2_flash_kl_step(const Skl2FlashKlSpec *spec, float *out_loss);

#define skl2_verify_zero_cuda_elf(img, n) skl2_zero_cuda_elf((img), (n))
#define skl2c_regalloc_verify_zero_spill(b) skl2_zero_spill_check((b))
#define skl2c_ssa_verify_dominance(c, u, n) skl2_ssa_dom_check((c), (u), (n))
#define skl2c_barrier_verify_uniform(s, n) skl2_barrier_uniform((s), (n))
#define skl2c_smem_alias_check(i, ni, b, nb) skl2_smem_alias_check((i), (ni), (b), (nb))
#define skl2c_lower_tail_predicates(p) skl2_tail_pred_lower((p))
#define skl2_graph_patch_expert_ptrs(c, p, n) skl2_graph_patch_ptrs((c), (p), (n))
#define skl2_spec_verify_tree_m16(t) skl2_spec_tree_verify((t))
#define skl2c_ast_mdl_score(i, o) skl2_ast_mdl_score((i), (o))
#define skl2_train_verify_backward_adjoint(p, e) skl2_bwd_adjoint_check((p), (e))
#define kllm6_upcycle_init_zero_drift(b, k) kllm_upcycle_zero_drift((b), (k))
#define skl2_flash_kl_forward_backward(s, l) skl2_flash_kl_step((s), (l))

#ifdef __cplusplus
}
#endif

#endif

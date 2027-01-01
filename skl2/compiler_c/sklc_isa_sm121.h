#ifndef SKLC_ISA_SM121_H
#define SKLC_ISA_SM121_H
#include "skl2_common.h"

enum {
    ISA_RZ = 0xFFu,
    ISA_URZ = 0xFFu,
    ISA_PT = 7u,
    ISA_SR_LANEID = 0x00u,
    ISA_SR_TID_X = 0x21u,
    ISA_SR_TID_Y = 0x22u,
    ISA_SR_CTAID_X = 0x25u,
    ISA_SR_CTAID_Y = 0x26u,
    ISA_SR_CTAID_Z = 0x27u,
    ISA_SR_SWINHI = 0x2Fu,
    ISA_SR_GLOBALTIMERLO = 0x52u,
    ISA_SR_GLOBALTIMERHI = 0x53u,
    ISA_SR_CGA_CTAID = 0x88u,
    ISA_C0_GLOBAL_DESC = 0x358u,
    ISA_C0_NTID_X = 0x360u,
    ISA_C0_NTID_Y = 0x364u,
    ISA_C0_NCTAID_X = 0x370u,
    ISA_C0_NCTAID_Y = 0x374u,
    ISA_C0_PARAM_BASE = 0x380u,
    ISA_CMP_LT = 1u,
    ISA_CMP_EQ = 2u,
    ISA_CMP_LE = 3u,
    ISA_CMP_GT = 4u,
    ISA_CMP_NE = 5u,
    ISA_CMP_GE = 6u,
    ISA_CMP_NEU = 13u,
    ISA_MUFU_COS = 0x0000u,
    ISA_MUFU_SIN = 0x0400u,
    ISA_MUFU_EX2 = 0x0800u,
    ISA_MUFU_LG2 = 0x0C00u,
    ISA_MUFU_RCP = 0x1000u,
    ISA_MUFU_RSQ = 0x1400u,
    ISA_LDG_W_U8 = 0x1100u,
    ISA_LDG_W_U16 = 0x1500u,
    ISA_LDG_W_32 = 0x1900u,
    ISA_LDG_W_64 = 0x1B00u,
    ISA_LDG_W_128 = 0x1D00u,
    ISA_CACHE_DEFAULT = 0x0C1E0000u,
    ISA_CACHE_EF = 0x0C0E0000u,
    ISA_CACHE_CONSTANT = 0x0C1E8000u,
    ISA_CACHE_STRONG_GPU = 0x0C1EE000u,
    ISA_CACHE_STRONG_SYS = 0x0C1F4000u,
    ISA_STG_W_U8 = 0x1100u,
    ISA_STG_W_U16 = 0x1500u,
    ISA_STG_W_32 = 0x1900u,
    ISA_STG_W_64 = 0x1B00u,
    ISA_STG_W_128 = 0x1D00u,
    ISA_STG_CACHE_DEFAULT = 0x0C100000u,
    ISA_STG_CACHE_EF = 0x0C000000u,
    ISA_STG_CACHE_STRONG_GPU = 0x0C10E000u,
    ISA_STG_CACHE_STRONG_SYS = 0x0C114000u,
    ISA_MEMBAR_SC_GPU = 0x00002000u,
    ISA_MEMBAR_SC_SYS = 0x00003000u,
    ISA_MEMBAR_ALL_GPU = 0x0000A000u,
    ISA_MEMBAR_ALL_SYS = 0x0000B000u,
    ISA_ATOMG_ADD_GPU = 0x081EF100u,
    ISA_ATOMG_MAX_GPU = 0x091EF100u,
    ISA_ATOMG_EXCH_GPU = 0x0C1EF100u,
    ISA_ATOMG_ADD_64_GPU = 0x081EF500u,
    ISA_ATOMG_MAX_64_GPU = 0x091EF500u,
    ISA_LDG256_POL_EF = 0x08021900u,
    ISA_LDG256_POL_DEFAULT = 0x08121900u,
    ISA_LDG256_POL_EL = 0x08221900u,
    ISA_LDG256_POL_STRONG_SYS = 0x08135900u
};

typedef struct RegSet {
    uint64_t w[4];
} RegSet;

typedef enum PipeKind {
    PIPE_GEN = 0,
    PIPE_FP32,
    PIPE_INT64,
    PIPE_LOP3,
    PIPE_MMA
} PipeKind;

typedef enum OpKind {
    OP_LABEL = 0,
    OP_NOP,
    OP_EXIT,
    OP_BRA,
    OP_BAR_SYNC,
    OP_WARPSYNC_ALL,
    OP_BSSY,
    OP_BSYNC,
    OP_ACQBULK,
    OP_PREEXIT,
    OP_S2R,
    OP_S2UR,
    OP_LDC,
    OP_LDCU,
    OP_MOV_R,
    OP_MOV_I,
    OP_MOV_U,
    OP_CS2R_GT,
    OP_VOTE_ANY,
    OP_POPC,
    OP_BREV,
    OP_FLO_U32_SH,
    OP_NANOSLEEP,
    OP_UMOV_I,
    OP_ULEA_SHL,
    OP_IADD3_R,
    OP_IADD3_I,
    OP_IADD64,
    OP_IMAD_I,
    OP_IMAD_R,
    OP_IMAD_WIDE_I,
    OP_IMAD_WIDE_R,
    OP_SHF_R_I,
    OP_SHF_R_R,
    OP_SHF_L_I,
    OP_SHF_L_R,
    OP_LOP3_I,
    OP_LOP3_R,
    OP_PRMT_I,
    OP_ISETP_R,
    OP_ISETP_I,
    OP_FSETP_R,
    OP_FSETP_I,
    OP_SEL_I,
    OP_SEL_R,
    OP_I2FP_U32,
    OP_FFMA_R,
    OP_FFMA_I,
    OP_FADD_R,
    OP_FADD_I,
    OP_FMUL_R,
    OP_FMUL_I,
    OP_FMNMX_R,
    OP_MUFU,
    OP_F2FP_BF16_PACK,
    OP_F2FP_E4M3_PACK,
    OP_F2FP_E2M1_UNPACK,
    OP_F2FP_E4M3_UNPACK,
    OP_HADD2_F32_HALF,
    OP_HMUL2_BF16_I,
    OP_HMUL2_BF16_R,
    OP_SHFL_BFLY,
    OP_SHFL_DOWN,
    OP_SHFL_UP,
    OP_SHFL_IDX,
    OP_LDG,
    OP_LDG256,
    OP_STG,
    OP_STG256,
    OP_LDS_W,
    OP_STS,
    OP_LDSM_X4,
    OP_LDSM_X2,
    OP_HMMA,
    OP_QMMA_SF,
    OP_OMMA_SF,
    OP_LDGSTS128,
    OP_LDGSTS32,
    OP_LDGDEPBAR,
    OP_DEPBAR_LE,
    OP_MEMBAR,
    OP_ERRBAR,
    OP_CGAERRBAR,
    OP_UCGABAR_ARV,
    OP_UCGABAR_WAIT,
    OP_LD_GEN32,
    OP_CCTL_IVALL,
    OP_ATOMG_U32,
    OP_ATOMG_CAS_U64,
    OP_UMOV_R,
    OP_R2UR,
    OP_UIADD3_R,
    OP_UIADD3_I,
    OP_UIMAD_R,
    OP_UIMAD_I,
    OP_USHF_L_I,
    OP_USHF_R_I,
    OP_ULOP3_R,
    OP_ULOP3_I,
    OP_UISETP_R,
    OP_UISETP_I,
    OP_F2FP_E2M1_PACK,
    OP_ATOMG_FP,
    OP_REDG_FP,
    OP_UTMALDG_2D,
    OP_SYNCS_EXCH64,
    OP_SYNCS_ARRIVE_TX,
    OP_SYNCS_TRYWAIT
} OpKind;

typedef struct CodeOp {
    OpKind kind;
    PipeKind pipe;
    int8_t forced_wr;
    int32_t offset, flags, pred_neg;
    double fval;
    uint32_t a, b, c, d, e, f, imm, pred, batch_id;
    RegSet reads, writes, mem_addr_reads;
    uint64_t ureads, uwrites;
    sk_ch *label, *target_label;
    uint8_t preads, pwrites, var_lat, is_branch, is_exit, is_bar, is_store,
        need_rd, min_stall, fixed_lat, forced_wait, wr, rd, wait, stall, yield_flag;
} CodeOp;

uint32_t isa_f32_bits(double value);
Skl2Insn isa_nop_pad(void);
Skl2Insn isa_bra_self(void);
Skl2Insn isa_encode_op(const CodeOp *op, int64_t delta, uint32_t reuse);

typedef CodeOp *sk_opp;
typedef const CodeOp *sk_copp;
typedef CodeOp **sk_oppp;
typedef CodeOp *sk_opp;
typedef const CodeOp *sk_copp;
typedef CodeOp **sk_oppp;
typedef CodeOp *sk_opp;
typedef const CodeOp *sk_copp;
typedef CodeOp **sk_oppp;
#endif

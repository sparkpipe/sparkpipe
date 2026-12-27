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

typedef struct {
    uint64_t u[12];
    double f;
} SklcIsaArgs;
uint32_t isa_f32_bits(double value);
uint64_t isa_ctrl_pack(const uint32_t *c);
#define isa_ctrl_bits(s, y, wr, rd, w, r) \
    isa_ctrl_pack((const uint32_t[]){ (s), (uint32_t)(y), (wr), (rd), (w), (r) })
Skl2Insn sklc_isa_emit(uint32_t op, const SklcIsaArgs *in);
#define ISA_E(id, ...) sklc_isa_emit((id), &(SklcIsaArgs){ { __VA_ARGS__ }, 0.0 })
#define ISA_EF(id, fv, ...) sklc_isa_emit((id), &(SklcIsaArgs){ { __VA_ARGS__ }, (fv) })

#define isa_encode_nop(p0, p1, p2) ISA_E(0u, (p0), (uint64_t)(int32_t)(p1), (p2))
#define isa_encode_exit(p0, p1, p2, p3, p4) \
    ISA_E(1u, (p0), (uint64_t)(int32_t)(p1), (p2), (uint64_t)(int32_t)(p3), (p4))
#define isa_encode_bra(p0, p1, p2, p3, p4, p5) \
    ISA_E(2u, (uint64_t)(int64_t)(p0), (p1), (uint64_t)(int32_t)(p2), (p3), (uint64_t)(int32_t)(p4), (p5))
#define isa_encode_bra_u(p0, p1, p2, p3, p4, p5) \
    ISA_E(3u, (uint64_t)(int64_t)(p0), (p1), (uint64_t)(int32_t)(p2), (p3), (uint64_t)(int32_t)(p4), (p5))
#define isa_encode_bar_sync(p0, p1, p2) ISA_E(4u, (p0), (p1), (p2))
#define isa_encode_warpsync_all(p0, p1) ISA_E(5u, (p0), (p1))
#define isa_encode_bssy(p0, p1, p2, p3) ISA_E(6u, (uint64_t)(int64_t)(p0), (p1), (p2), (p3))
#define isa_encode_bsync(p0, p1, p2) ISA_E(7u, (p0), (p1), (p2))
#define isa_encode_acqbulk(p0, p1) ISA_E(8u, (p0), (p1))
#define isa_encode_preexit(p0, p1) ISA_E(9u, (p0), (p1))
#define isa_encode_s2r(p0, p1, p2, p3, p4) ISA_E(10u, (p0), (p1), (p2), (p3), (p4))
#define isa_encode_s2ur(p0, p1, p2, p3, p4) ISA_E(11u, (p0), (p1), (p2), (p3), (p4))
#define isa_encode_ldc(p0, p1, p2, p3, p4, p5, p6, p7) ISA_E(12u, (p0), (p1), (p2), (p3), (p4), (p5), (p6), (p7))
#define isa_encode_ldcu(p0, p1, p2, p3, p4, p5) ISA_E(13u, (p0), (p1), (p2), (p3), (p4), (p5))
#define isa_encode_mov_r(p0, p1, p2, p3, p4, p5) ISA_E(14u, (p0), (p1), (p2), (uint64_t)(int32_t)(p3), (p4), (p5))
#define isa_encode_mov_i(p0, p1, p2, p3, p4, p5) ISA_E(15u, (p0), (p1), (p2), (uint64_t)(int32_t)(p3), (p4), (p5))
#define isa_encode_mov_u(p0, p1, p2, p3, p4, p5) ISA_E(16u, (p0), (p1), (p2), (uint64_t)(int32_t)(p3), (p4), (p5))
#define isa_encode_cs2r(p0, p1, p2, p3) ISA_E(17u, (p0), (p1), (p2), (p3))
#define isa_encode_vote_any(p0, p1, p2, p3, p4) ISA_E(18u, (p0), (p1), (uint64_t)(int32_t)(p2), (p3), (p4))
#define isa_encode_popc(p0, p1, p2, p3, p4) ISA_E(19u, (p0), (p1), (p2), (p3), (p4))
#define isa_encode_brev(p0, p1, p2, p3, p4) ISA_E(20u, (p0), (p1), (p2), (p3), (p4))
#define isa_encode_flo_u32_sh(p0, p1, p2, p3, p4) ISA_E(21u, (p0), (p1), (p2), (p3), (p4))
#define isa_encode_nanosleep(p0, p1, p2) ISA_E(22u, (p0), (p1), (p2))
#define isa_encode_umov_i(p0, p1, p2, p3) ISA_E(23u, (p0), (p1), (p2), (p3))
#define isa_encode_umov_r(p0, p1, p2, p3) ISA_E(24u, (p0), (p1), (p2), (p3))
#define isa_encode_r2ur(p0, p1, p2, p3, p4, p5) ISA_E(25u, (p0), (p1), (p2), (uint64_t)(int32_t)(p3), (p4), (p5))
#define isa_encode_ulea_shl(p0, p1, p2, p3, p4, p5) ISA_E(26u, (p0), (p1), (p2), (p3), (p4), (p5))
#define isa_encode_uiadd3_r(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9) \
    ISA_E(27u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), \
        (uint64_t)(int32_t)(p5), (p6), (uint64_t)(int32_t)(p7), (p8), (p9))
#define isa_encode_uiadd3_i(p0, p1, p2, p3, p4, p5, p6, p7, p8) \
    ISA_E(28u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), (p5), (uint64_t)(int32_t)(p6), (p7), (p8))
#define isa_encode_uimad_r(p0, p1, p2, p3, p4, p5) ISA_E(29u, (p0), (p1), (p2), (p3), (p4), (p5))
#define isa_encode_uimad_i(p0, p1, p2, p3, p4, p5) ISA_E(30u, (p0), (p1), (p2), (p3), (p4), (p5))
#define isa_encode_ushf_l_i(p0, p1, p2, p3, p4, p5) ISA_E(31u, (p0), (p1), (p2), (p3), (p4), (p5))
#define isa_encode_ushf_r_i(p0, p1, p2, p3, p4, p5) \
    ISA_E(32u, (p0), (p1), (p2), (uint64_t)(int32_t)(p3), (p4), (p5))
#define isa_encode_ulop3_r(p0, p1, p2, p3, p4, p5, p6) ISA_E(33u, (p0), (p1), (p2), (p3), (p4), (p5), (p6))
#define isa_encode_ulop3_i(p0, p1, p2, p3, p4, p5, p6) ISA_E(34u, (p0), (p1), (p2), (p3), (p4), (p5), (p6))
#define isa_encode_uisetp_r(p0, p1, p2, p3, p4, p5, p6) \
    ISA_E(35u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), (p5), (p6))
#define isa_encode_uisetp_i(p0, p1, p2, p3, p4, p5, p6) \
    ISA_E(36u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), (p5), (p6))
#define isa_encode_iadd3_r(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10) \
    ISA_E(37u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), \
        (uint64_t)(int32_t)(p5), (p6), (uint64_t)(int32_t)(p7), (p8), (p9), (p10))
#define isa_encode_iadd3_i(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9) \
    ISA_E(38u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), (p5), (uint64_t)(int32_t)(p6), (p7), (p8), (p9))
#define isa_encode_iadd64(p0, p1, p2, p3, p4, p5, p6) \
    ISA_E(39u, (p0), (p1), (p2), (uint64_t)(int32_t)(p3), (uint64_t)(int32_t)(p4), (p5), (p6))
#define isa_encode_imad_i(p0, p1, p2, p3, p4, p5, p6) ISA_E(40u, (p0), (p1), (p2), (p3), (p4), (p5), (p6))
#define isa_encode_imad_r(p0, p1, p2, p3, p4, p5, p6) ISA_E(41u, (p0), (p1), (p2), (p3), (p4), (p5), (p6))
#define isa_encode_imad_wide_i(p0, p1, p2, p3, p4, p5, p6) ISA_E(42u, (p0), (p1), (p2), (p3), (p4), (p5), (p6))
#define isa_encode_imad_wide_r(p0, p1, p2, p3, p4, p5, p6) ISA_E(43u, (p0), (p1), (p2), (p3), (p4), (p5), (p6))
#define isa_encode_shf_r_u32_hi_i(p0, p1, p2, p3, p4, p5, p6) \
    ISA_E(44u, (p0), (p1), (p2), (p3), (p4), (uint64_t)(int32_t)(p5), (p6))
#define isa_encode_shf_r_u32_hi_r(p0, p1, p2, p3, p4, p5, p6) \
    ISA_E(45u, (p0), (p1), (p2), (p3), (p4), (uint64_t)(int32_t)(p5), (p6))
#define isa_encode_shf_l_i(p0, p1, p2, p3, p4, p5, p6, p7) \
    ISA_E(46u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), (p5), (p6), (p7))
#define isa_encode_shf_l_r(p0, p1, p2, p3, p4, p5, p6) ISA_E(47u, (p0), (p1), (p2), (p3), (p4), (p5), (p6))
#define isa_encode_lop3_i(p0, p1, p2, p3, p4, p5, p6, p7, p8) \
    ISA_E(48u, (p0), (p1), (p2), (p3), (p4), (p5), (p6), (p7), (p8))
#define isa_encode_lop3_r(p0, p1, p2, p3, p4, p5, p6, p7, p8) \
    ISA_E(49u, (p0), (p1), (p2), (p3), (p4), (p5), (p6), (p7), (p8))
#define isa_encode_prmt_i(p0, p1, p2, p3, p4, p5, p6) ISA_E(50u, (p0), (p1), (p2), (p3), (p4), (p5), (p6))
#define isa_encode_isetp_r(p0, p1, p2, p3, p4, p5, p6, p7) \
    ISA_E(51u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), (p5), (p6), (p7))
#define isa_encode_isetp_i(p0, p1, p2, p3, p4, p5, p6, p7) \
    ISA_E(52u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), (p5), (p6), (p7))
#define isa_encode_fsetp_r(p0, p1, p2, p3, p4, p5, p6) ISA_E(53u, (p0), (p1), (p2), (p3), (p4), (p5), (p6))
#define isa_encode_fsetp_i(p0, p1, p2, p3, p4, p5, p6) ISA_EF(54u, (p2), (p0), (p1), 0u, (p3), (p4), (p5), (p6))
#define isa_encode_sel_i(p0, p1, p2, p3, p4, p5, p6, p7) \
    ISA_E(55u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), (p5), (p6), (p7))
#define isa_encode_sel_r(p0, p1, p2, p3, p4, p5, p6, p7) \
    ISA_E(56u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), (p5), (p6), (p7))
#define isa_encode_i2fp_u32(p0, p1, p2, p3) ISA_E(57u, (p0), (p1), (p2), (p3))
#define isa_encode_ffma_r(p0, p1, p2, p3, p4, p5, p6, p7, p8) \
    ISA_E(58u, (p0), (p1), (p2), (p3), (p4), (uint64_t)(int32_t)(p5), (p6), (p7), (p8))
#define isa_encode_ffma_i(p0, p1, p2, p3, p4, p5, p6, p7, p8) \
    ISA_EF(59u, (p2), (p0), (p1), 0u, (p3), (p4), (uint64_t)(int32_t)(p5), (p6), (p7), (p8))
#define isa_encode_fadd_r(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10) \
    ISA_E(60u, (p0), (p1), (p2), (uint64_t)(int32_t)(p3), (uint64_t)(int32_t)(p4), \
        (uint64_t)(int32_t)(p5), (p6), (uint64_t)(int32_t)(p7), (p8), (p9), (p10))
#define isa_encode_fadd_i(p0, p1, p2, p3, p4, p5, p6, p7, p8) \
    ISA_EF(61u, (p2), (p0), (p1), 0u, (uint64_t)(int32_t)(p3), (p4), (uint64_t)(int32_t)(p5), (p6), (p7), (p8))
#define isa_encode_fmul_r(p0, p1, p2, p3, p4, p5, p6, p7) \
    ISA_E(62u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), (p5), (p6), (p7))
#define isa_encode_fmul_i(p0, p1, p2, p3, p4, p5, p6, p7, p8) \
    ISA_EF(63u, (p2), (p0), (p1), 0u, (p3), (uint64_t)(int32_t)(p4), (uint64_t)(int32_t)(p5), (p6), (p7), (p8))
#define isa_encode_fmnmx_r(p0, p1, p2, p3, p4, p5, p6, p7, p8) \
    ISA_E(64u, (p0), (p1), (p2), (uint64_t)(int32_t)(p3), \
        (uint64_t)(int32_t)(p4), (uint64_t)(int32_t)(p5), (p6), (p7), (p8))
#define isa_encode_mufu(p0, p1, p2, p3, p4, p5) ISA_E(65u, (p0), (p1), (p2), (p3), (p4), (p5))
#define isa_encode_f2fp_bf16_pack(p0, p1, p2, p3, p4, p5) ISA_E(66u, (p0), (p1), (p2), (p3), (p4), (p5))
#define isa_encode_f2fp_e4m3_pack(p0, p1, p2, p3, p4, p5) ISA_E(67u, (p0), (p1), (p2), (p3), (p4), (p5))
#define isa_encode_f2fp_e2m1_pack(p0, p1, p2, p3, p4, p5) ISA_E(68u, (p0), (p1), (p2), (p3), (p4), (p5))
#define isa_encode_f2fp_e2m1_unpack(p0, p1, p2, p3, p4) ISA_E(69u, (p0), (p1), (p2), (p3), (p4))
#define isa_encode_f2fp_e4m3_unpack(p0, p1, p2, p3, p4, p5) \
    ISA_E(70u, (p0), (p1), (uint64_t)(int32_t)(p2), (p3), (p4), (p5))
#define isa_encode_hadd2_f32_half(p0, p1, p2, p3, p4, p5) \
    ISA_E(71u, (p0), (p1), (uint64_t)(int32_t)(p2), (p3), (p4), (p5))
#define isa_encode_hmul2_bf16_i(p0, p1, p2, p3, p4, p5) ISA_E(72u, (p0), (p1), (p2), (p3), (p4), (p5))
#define isa_encode_hmul2_bf16_r(p0, p1, p2, p3, p4, p5) ISA_E(73u, (p0), (p1), (p2), (p3), (p4), (p5))
#define isa_encode_shfl_bfly(p0, p1, p2, p3, p4, p5, p6) ISA_E(74u, (p0), (p1), (p2), (p3), (p4), (p5), (p6))
#define isa_encode_shfl_down(p0, p1, p2, p3, p4, p5, p6) ISA_E(75u, (p0), (p1), (p2), (p3), (p4), (p5), (p6))
#define isa_encode_shfl_up(p0, p1, p2, p3, p4, p5, p6) ISA_E(76u, (p0), (p1), (p2), (p3), (p4), (p5), (p6))
#define isa_encode_shfl_idx(p0, p1, p2, p3, p4, p5, p6) ISA_E(77u, (p0), (p1), (p2), (p3), (p4), (p5), (p6))
#define isa_encode_ldg(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11) \
    ISA_E(78u, (p0), (p1), (p2), (p3), (p4), (uint64_t)(int32_t)(p5), \
        (p6), (uint64_t)(int32_t)(p7), (p8), (p9), (p10), (p11))
#define isa_encode_ldg256(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10) \
    ISA_E(79u, (p0), (p1), (p2), (p3), (p4), (p5), (uint64_t)(int32_t)(p6), (p7), (p8), (p9), (p10))
#define isa_encode_stg(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10) \
    ISA_E(80u, (p0), (p1), (p2), (p3), (p4), \
        (uint64_t)(int32_t)(p5), (p6), (uint64_t)(int32_t)(p7), (p8), (p9), (p10))
#define isa_encode_stg256(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9) \
    ISA_E(81u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), (p5), (uint64_t)(int32_t)(p6), (p7), (p8), (p9))
#define isa_encode_lds_w(p0, p1, p2, p3, p4, p5, p6, p7, p8) \
    ISA_E(82u, (p0), (p1), (p2), (uint64_t)(int32_t)(p3), (p4), (p5), (p6), (p7), (p8))
#define isa_encode_sts(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10) \
    ISA_E(83u, (p0), (p1), (uint64_t)(int32_t)(p2), (p3), (uint64_t)(int32_t)(p4), \
        (uint64_t)(int32_t)(p5), (uint64_t)(int32_t)(p6), (p7), (p8), (p9), (p10))
#define isa_encode_ldsm_x4(p0, p1, p2, p3, p4, p5, p6, p7) \
    ISA_E(84u, (p0), (p1), (uint64_t)(int32_t)(p2), (uint64_t)(int32_t)(p3), (p4), (p5), (p6), (p7))
#define isa_encode_ldsm_x2(p0, p1, p2, p3, p4, p5, p6) \
    ISA_E(85u, (p0), (p1), (uint64_t)(int32_t)(p2), (p3), (p4), (p5), (p6))
#define isa_encode_hmma_16816_f32_bf16(p0, p1, p2, p3, p4, p5, p6) \
    ISA_E(86u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), (p5), (p6))
#define isa_encode_qmma_sf(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9) \
    ISA_E(87u, (p0), (p1), (p2), (p3), (p4), (p5), (p6), (uint64_t)(int32_t)(p7), (p8), (p9))
#define isa_encode_omma_sf_mxf4(p0, p1, p2, p3, p4, p5, p6, p7, p8) \
    ISA_E(88u, (p0), (p1), (p2), (p3), (p4), (p5), (p6), (p7), (p8))
#define isa_encode_ldgsts128(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9) \
    ISA_E(89u, (p0), (p1), (p2), (uint64_t)(int32_t)(p3), (p4), (uint64_t)(int32_t)(p5), (p6), (p7), (p8), (p9))
#define isa_encode_ldgsts32(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9) \
    ISA_E(90u, (p0), (p1), (p2), (uint64_t)(int32_t)(p3), (p4), (uint64_t)(int32_t)(p5), (p6), (p7), (p8), (p9))
#define isa_encode_ldgdepbar(p0, p1, p2) ISA_E(91u, (p0), (p1), (p2))
#define isa_encode_depbar_le(p0, p1, p2) ISA_E(92u, (p0), (p1), (p2))
#define isa_encode_membar(p0, p1, p2) ISA_E(93u, (p0), (p1), (p2))
#define isa_encode_errbar(p0, p1) ISA_E(94u, (p0), (p1))
#define isa_encode_cgaerrbar(p0, p1) ISA_E(95u, (p0), (p1))
#define isa_encode_ucgabar_arv(p0, p1) ISA_E(96u, (p0), (p1))
#define isa_encode_ucgabar_wait(p0, p1) ISA_E(97u, (p0), (p1))
#define isa_encode_ld_generic_32(p0, p1, p2, p3, p4, p5, p6) ISA_E(98u, (p0), (p1), (p2), (p3), (p4), (p5), (p6))
#define isa_encode_cctl_ivall(p0, p1) ISA_E(99u, (p0), (p1))
#define isa_encode_atomg_u32(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10) \
    ISA_E(100u, (p0), (p1), (p2), (p3), (p4), (p5), (uint64_t)(int32_t)(p6), (p7), (p8), (p9), (p10))
#define isa_encode_atomg_cas_u64(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10) \
    ISA_E(101u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), \
        (p5), (uint64_t)(int32_t)(p6), (p7), (p8), (p9), (p10))
#define isa_encode_atomg_fp_add(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10) \
    ISA_E(102u, (p0), (p1), (p2), (p3), (uint64_t)(int32_t)(p4), \
        (p5), (uint64_t)(int32_t)(p6), (p7), (p8), (p9), (p10))
#define isa_encode_redg_fp_add(p0, p1, p2, p3, p4, p5, p6, p7, p8) \
    ISA_E(103u, (p0), (p1), (p2), (uint64_t)(int32_t)(p3), (p4), (uint64_t)(int32_t)(p5), (p6), (p7), (p8))
#define isa_encode_utmaldg_2d(p0, p1, p2, p3, p4, p5, p6) \
    ISA_E(104u, (p0), (p1), (p2), (uint64_t)(int32_t)(p3), (p4), (p5), (p6))
#define isa_encode_syncs_exch64(p0, p1, p2, p3, p4) ISA_E(105u, (p0), (p1), (p2), (p3), (p4))
#define isa_encode_syncs_arrive_tx(p0, p1, p2, p3, p4, p5, p6) \
    ISA_E(106u, (p0), (p1), (p2), (uint64_t)(int32_t)(p3), (p4), (p5), (p6))
#define isa_encode_syncs_trywait(p0, p1, p2, p3, p4, p5, p6) ISA_E(107u, (p0), (p1), (p2), (p3), (p4), (p5), (p6))

#endif

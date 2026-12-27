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

uint32_t isa_f32_bits(double value);
uint64_t isa_ctrl_bits(uint32_t stall, int32_t yield_flag, uint32_t wr, uint32_t rd, uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_nop(uint32_t stall, int32_t yield_flag, uint32_t wait);
Skl2Insn isa_encode_exit(uint32_t pred, int32_t neg, uint32_t stall, int32_t yield_flag, uint32_t wait);
Skl2Insn isa_encode_bra(int64_t delta_bytes, uint32_t pred, int32_t neg, uint32_t stall, int32_t yield_flag,
    uint32_t wait);
Skl2Insn isa_encode_bra_u(int64_t delta_bytes, uint32_t upred, int32_t uneg, uint32_t stall, int32_t yield_flag,
    uint32_t wait);
Skl2Insn isa_encode_bar_sync(uint32_t bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_warpsync_all(uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_bssy(int64_t delta_bytes, uint32_t bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_bsync(uint32_t bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_acqbulk(uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_preexit(uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_s2r(uint32_t rd, uint32_t sr, uint32_t wr, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_s2ur(uint32_t urd, uint32_t sr, uint32_t wr, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_ldc(uint32_t rd, uint32_t ra, uint32_t offset, uint32_t width, uint32_t wr, uint32_t rd_bar,
    uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_ldcu(uint32_t urd, uint32_t offset, uint32_t width, uint32_t wr, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_mov_r(uint32_t rd, uint32_t rb, uint32_t pred, int32_t neg, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_mov_i(uint32_t rd, uint32_t imm32, uint32_t pred, int32_t neg, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_mov_u(uint32_t rd, uint32_t urb, uint32_t pred, int32_t neg, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_cs2r(uint32_t rd, uint32_t sr, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_vote_any(uint32_t rd, uint32_t pp, int32_t neg_p, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_popc(uint32_t rd, uint32_t rb, uint32_t wr, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_brev(uint32_t rd, uint32_t rb, uint32_t wr, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_flo_u32_sh(uint32_t rd, uint32_t rb, uint32_t wr, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_nanosleep(uint32_t imm32, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_umov_i(uint32_t urd, uint32_t imm32, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_umov_r(uint32_t urd, uint32_t urb, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_r2ur(uint32_t urd, uint32_t ra, uint32_t pred, int32_t neg, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_ulea_shl(uint32_t urd, uint32_t ura, uint32_t urb, uint32_t shift, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_uiadd3_r(uint32_t urd, uint32_t ura, uint32_t urb, uint32_t urc, int32_t neg_a, int32_t neg_b,
    uint32_t upred, int32_t uneg, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_uiadd3_i(uint32_t urd, uint32_t ura, uint32_t imm32, uint32_t urc, int32_t neg_a, uint32_t upred,
    int32_t uneg, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_uimad_r(uint32_t urd, uint32_t ura, uint32_t urb, uint32_t urc, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_uimad_i(uint32_t urd, uint32_t ura, uint32_t imm32, uint32_t urc, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_ushf_l_i(uint32_t urd, uint32_t ura, uint32_t shift, uint32_t urc, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_ushf_r_i(uint32_t urd, uint32_t shift, uint32_t urc, int32_t is_signed, uint32_t stall,
    uint32_t wait);
Skl2Insn isa_encode_ulop3_r(uint32_t urd, uint32_t ura, uint32_t urb, uint32_t urc, uint32_t lut, uint32_t stall,
    uint32_t wait);
Skl2Insn isa_encode_ulop3_i(uint32_t urd, uint32_t ura, uint32_t imm32, uint32_t urc, uint32_t lut, uint32_t stall,
    uint32_t wait);
Skl2Insn isa_encode_uisetp_r(uint32_t upd, uint32_t ura, uint32_t urb, uint32_t cmp_op, int32_t is_unsigned,
    uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_uisetp_i(uint32_t upd, uint32_t ura, uint32_t imm32, uint32_t cmp_op, int32_t is_unsigned,
    uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_iadd3_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, int32_t neg_a, int32_t neg_b,
    uint32_t pred, int32_t neg, uint32_t stall, uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_iadd3_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t rc, int32_t neg_a, uint32_t pred,
    int32_t neg, uint32_t stall, uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_iadd64(uint32_t rd, uint32_t ra, uint32_t rb, int32_t neg_a, int32_t neg_b, uint32_t stall,
    uint32_t wait);
Skl2Insn isa_encode_i2fp_u32(uint32_t rd, uint32_t rb, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_imad_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t rc, uint32_t stall, uint32_t wait,
    uint32_t reuse);
Skl2Insn isa_encode_imad_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t stall, uint32_t wait,
    uint32_t reuse);
Skl2Insn isa_encode_imad_wide_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t rc, uint32_t stall, uint32_t wait,
    uint32_t reuse);
Skl2Insn isa_encode_imad_wide_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t stall, uint32_t wait,
    uint32_t reuse);
Skl2Insn isa_encode_shf_r_u32_hi_i(uint32_t rd, uint32_t shift, uint32_t rc, uint32_t stall, uint32_t wait,
    int32_t is_signed, uint32_t reuse);
Skl2Insn isa_encode_shf_r_u32_hi_r(uint32_t rd, uint32_t rshift, uint32_t rc, uint32_t stall, uint32_t wait,
    int32_t is_signed, uint32_t reuse);
Skl2Insn isa_encode_shf_l_i(uint32_t rd, uint32_t ra, uint32_t shift, uint32_t rc, int32_t hi, uint32_t stall,
    uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_shf_l_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t stall, uint32_t wait,
    uint32_t reuse);
Skl2Insn isa_encode_lop3_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t rc, uint32_t lut, uint32_t pd,
    uint32_t stall, uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_lop3_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t lut, uint32_t pd,
    uint32_t stall, uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_prmt_i(uint32_t rd, uint32_t ra, uint32_t sel16, uint32_t rc, uint32_t stall, uint32_t wait,
    uint32_t reuse);
Skl2Insn isa_encode_hadd2_f32_half(uint32_t rd, uint32_t rb, int32_t hi_half, uint32_t stall, uint32_t wait,
    uint32_t reuse);
Skl2Insn isa_encode_isetp_r(uint32_t pd, uint32_t ra, uint32_t rb, uint32_t cmp_op, int32_t is_unsigned,
    uint32_t stall, uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_isetp_i(uint32_t pd, uint32_t ra, uint32_t imm32, uint32_t cmp_op, int32_t is_unsigned,
    uint32_t stall, uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_fsetp_r(uint32_t pd, uint32_t ra, uint32_t rb, uint32_t cmp_op, uint32_t stall, uint32_t wait,
    uint32_t reuse);
Skl2Insn isa_encode_fsetp_i(uint32_t pd, uint32_t ra, double fval, uint32_t cmp_op, uint32_t stall, uint32_t wait,
    uint32_t reuse);
Skl2Insn isa_encode_sel_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t sp, int32_t neg_sp, uint32_t stall,
    uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_sel_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t sp, int32_t neg_sp, uint32_t stall,
    uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_ffma_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t pred, int32_t neg,
    uint32_t stall, uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_ffma_i(uint32_t rd, uint32_t ra, double fval, uint32_t rc, uint32_t pred, int32_t neg,
    uint32_t stall, uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_fadd_r(uint32_t rd, uint32_t ra, uint32_t rb, int32_t neg_a, int32_t neg_b, int32_t abs_a,
    uint32_t pred, int32_t neg, uint32_t stall, uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_fadd_i(uint32_t rd, uint32_t ra, double fval, int32_t abs_a, uint32_t pred, int32_t neg,
    uint32_t stall, uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_fmul_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t pred, int32_t neg, uint32_t stall,
    uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_fmul_i(uint32_t rd, uint32_t ra, double fval, uint32_t pred, int32_t neg, int32_t rz,
    uint32_t stall, uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_fmnmx_r(uint32_t rd, uint32_t ra, uint32_t rb, int32_t is_max, int32_t abs_a, int32_t abs_b,
    uint32_t stall, uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_mufu(uint32_t rd, uint32_t rb, uint32_t op, uint32_t wr, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_f2fp_bf16_pack(uint32_t rd, uint32_t rhi, uint32_t rlo, uint32_t stall, uint32_t wait,
    uint32_t reuse);
Skl2Insn isa_encode_f2fp_e4m3_pack(uint32_t rd, uint32_t rhi, uint32_t rlo, uint32_t stall, uint32_t wait,
    uint32_t reuse);
Skl2Insn isa_encode_f2fp_e2m1_pack(uint32_t rd, uint32_t rhi, uint32_t rlo, uint32_t stall, uint32_t wait,
    uint32_t reuse);
Skl2Insn isa_encode_f2fp_e2m1_unpack(uint32_t rd, uint32_t rb, uint32_t stall, uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_f2fp_e4m3_unpack(uint32_t rd, uint32_t rb, int32_t hi_half, uint32_t stall, uint32_t wait,
    uint32_t reuse);
Skl2Insn isa_encode_hmul2_bf16_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t stall, uint32_t wait,
    uint32_t reuse);
Skl2Insn isa_encode_hmul2_bf16_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t stall, uint32_t wait, uint32_t reuse);
Skl2Insn isa_encode_shfl_bfly(uint32_t rd, uint32_t ra, uint32_t lane_xor, uint32_t clamp, uint32_t wr, uint32_t stall,
    uint32_t wait);
Skl2Insn isa_encode_shfl_down(uint32_t rd, uint32_t ra, uint32_t delta, uint32_t clamp, uint32_t wr, uint32_t stall,
    uint32_t wait);
Skl2Insn isa_encode_shfl_up(uint32_t rd, uint32_t ra, uint32_t delta, uint32_t clamp, uint32_t wr, uint32_t stall,
    uint32_t wait);
Skl2Insn isa_encode_shfl_idx(uint32_t rd, uint32_t ra, uint32_t lane_reg, uint32_t clamp, uint32_t wr, uint32_t stall,
    uint32_t wait);
Skl2Insn isa_encode_ldg(uint32_t rd, uint32_t raddr, uint32_t ur_desc, uint32_t width_bits, uint32_t cache,
    int32_t offset, uint32_t pred, int32_t neg, uint32_t wr, uint32_t rd_bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_ldg256(uint32_t rd_lo, uint32_t rd_hi, uint32_t raddr, uint32_t ur_desc, uint32_t pol_bits,
    uint32_t pred, int32_t neg, uint32_t wr, uint32_t rd_bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_stg(uint32_t raddr, uint32_t rval, uint32_t ur_desc, uint32_t width_bits, uint32_t cache,
    int32_t offset, uint32_t pred, int32_t neg, uint32_t rd_bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_stg256(uint32_t raddr, uint32_t rval_lo, uint32_t rval_hi, uint32_t ur_desc, int32_t strong_sys,
    uint32_t pred, int32_t neg, uint32_t rd_bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_lds_w(uint32_t rd, uint32_t raddr, uint32_t ur_base, int32_t offset, uint32_t wbits, uint32_t wr,
    uint32_t rd_bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_sts(uint32_t raddr, uint32_t rval, int32_t offset, uint32_t pred, int32_t neg, int32_t w128,
    int32_t w64, uint32_t ur_base, uint32_t rd_bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_ldsm_x4(uint32_t rd, uint32_t ra, int32_t trans, int32_t offset, uint32_t wr, uint32_t rd_bar,
    uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_ldsm_x2(uint32_t rd, uint32_t ra, int32_t offset, uint32_t wr, uint32_t rd_bar, uint32_t stall,
    uint32_t wait);
Skl2Insn isa_encode_hmma_16816_f32_bf16(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, int32_t tf32,
    uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_qmma_sf(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t rsa, uint32_t rsb,
    uint32_t ur_sel, int32_t e2m1_b, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_omma_sf_mxf4(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t rsa, uint32_t rsb,
    uint32_t ur_sel, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_ld_generic_32(uint32_t rd, uint32_t raddr, uint32_t ur_desc, uint32_t wr, uint32_t rd_bar,
    uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_ldgsts128(uint32_t r_smem, uint32_t r_gaddr, uint32_t ur_desc, int32_t offset, uint32_t pred,
    int32_t neg, uint32_t zfill_pred, uint32_t rd_bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_ldgsts32(uint32_t r_smem, uint32_t r_gaddr, uint32_t ur_desc, int32_t offset, uint32_t pred,
    int32_t neg, uint32_t zfill_pred, uint32_t rd_bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_ldgdepbar(uint32_t wr, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_depbar_le(uint32_t count, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_membar(uint32_t mode, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_errbar(uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_cgaerrbar(uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_cctl_ivall(uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_ucgabar_arv(uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_ucgabar_wait(uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_atomg_u32(uint32_t rd, uint32_t raddr, uint32_t rval, uint32_t ur_desc, uint32_t op_bits,
    uint32_t pred, int32_t neg, uint32_t wr, uint32_t rd_bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_atomg_cas_u64(uint32_t rd, uint32_t raddr, uint32_t rcmp, uint32_t rval, int32_t offset,
    uint32_t pred, int32_t neg, uint32_t wr, uint32_t rd_bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_atomg_fp_add(uint32_t rd, uint32_t raddr, uint32_t rval, uint32_t ur_desc, int32_t is_bf16x2,
    uint32_t pred, int32_t neg, uint32_t wr, uint32_t rd_bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_redg_fp_add(uint32_t raddr, uint32_t rval, uint32_t ur_desc, int32_t is_bf16x2, uint32_t pred,
    int32_t neg, uint32_t rd_bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_utmaldg_2d(uint32_t ur_sm4, uint32_t ur_tmap2, uint32_t pred, int32_t neg, uint32_t rd_bar,
    uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_syncs_exch64(uint32_t ur_mb, uint32_t ur_val2, uint32_t rd_bar, uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_syncs_arrive_tx(uint32_t ur_mb, uint32_t r_tx, uint32_t pred, int32_t neg, uint32_t rd_bar,
    uint32_t stall, uint32_t wait);
Skl2Insn isa_encode_syncs_trywait(uint32_t pd, uint32_t ur_mb, uint32_t r_par31, uint32_t wr, uint32_t rd_bar,
    uint32_t stall, uint32_t wait);

#endif

#include "sklc_isa_sm121.h"

static uint64_t pred_bits(uint32_t pred, int neg)
{
    return ((uint64_t)(neg ? 1u : 0u) << 3u) | (uint64_t)(pred & 0x7u);
}

uint32_t isa_f32_bits(double value)
{
    float f = (float)value;
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    return bits;
}

uint64_t isa_ctrl_bits(uint32_t stall, int yield_flag, uint32_t wr, uint32_t rd, uint32_t wait, uint32_t reuse)
{
    if (stall == 0u || stall > 11u) yield_flag = 1;
    return (((uint64_t)(stall & 0xFu)) << 41u) |
           (((uint64_t)(yield_flag ? 0u : 1u)) << 45u) |
           (((uint64_t)(wr & 0x7u)) << 46u) |
           (((uint64_t)(rd & 0x7u)) << 49u) |
           (((uint64_t)(wait & 0x3Fu)) << 52u) |
           (((uint64_t)(reuse & 0xFu)) << 58u);
}

static Skl2Insn mk_insn(uint64_t lo, uint64_t hi)
{
    Skl2Insn r = { lo, hi };
    return r;
}

Skl2Insn isa_encode_nop(uint32_t stall, int yield_flag, uint32_t wait)
{
    return mk_insn(0x7918ull, isa_ctrl_bits(stall, yield_flag, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_exit(uint32_t pred, int neg, uint32_t stall, int yield_flag, uint32_t wait)
{
    return mk_insn(0x94Dull | (pred_bits(pred, neg) << 12u),
                   0x0000000003800000ull | isa_ctrl_bits(stall, yield_flag, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_bra(int64_t delta_bytes, uint32_t pred, int neg, uint32_t stall, int yield_flag, uint32_t wait)
{
    uint64_t off4 = (uint64_t)(delta_bytes >> 2);
    uint64_t lo = 0x947ull | (pred_bits(pred, neg) << 12u) | ((off4 & 0xFFull) << 16u) | (((off4 >> 8u) & 0x3FFFFFFFull) << 34u);
    uint64_t hi = 0x0000000003800000ull | ((off4 >> 38u) & 0x3FFFFull) | isa_ctrl_bits(stall, yield_flag, 7u, 7u, wait, 0u);
    return mk_insn(lo, hi);
}

Skl2Insn isa_encode_bar_sync(uint32_t bar, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7B1Dull | (((uint64_t)(bar & 0xFu)) << 24u), isa_ctrl_bits(stall, 1, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_warpsync_all(uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7948ull, 0x0000000003800000ull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_bssy(int64_t delta_bytes, uint32_t bar, uint32_t stall, uint32_t wait)
{
    uint64_t d = (uint64_t)delta_bytes & 0xFFFFFFFFull;
    return mk_insn(0x7945ull | (((uint64_t)(bar & 0xFu)) << 16u) | (d << 32u),
                   0x0000000003800200ull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_bsync(uint32_t bar, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7941ull | (((uint64_t)(bar & 0xFu)) << 16u),
                   0x0000000003800200ull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_acqbulk(uint32_t stall, uint32_t wait)
{
    return mk_insn(0x782Eull, isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_preexit(uint32_t stall, uint32_t wait)
{
    return mk_insn(0x782Dull, isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_s2r(uint32_t rd, uint32_t sr, uint32_t wr, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7919ull | (((uint64_t)(rd & 0xFFu)) << 16u),
                   (((uint64_t)(sr & 0xFFu)) << 8u) | isa_ctrl_bits(stall, 0, wr, 7u, wait, 0u));
}

Skl2Insn isa_encode_s2ur(uint32_t urd, uint32_t sr, uint32_t wr, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x79C3ull | (((uint64_t)(urd & 0xFFu)) << 16u),
                   (((uint64_t)(sr & 0xFFu)) << 8u) | isa_ctrl_bits(stall, 0, wr, 7u, wait, 0u));
}

Skl2Insn isa_encode_ldc(uint32_t rd, uint32_t offset, uint32_t width, uint32_t wr, uint32_t stall, uint32_t wait)
{
    uint64_t sz_bits = (width == 64u) ? 0x0A00ull : 0x0800ull;
    uint64_t lo = 0x7B82ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (0xFFull << 24u) | ((((uint64_t)(offset >> 2u)) & 0xFFFFull) << 40u);
    return mk_insn(lo, sz_bits | isa_ctrl_bits(stall, 0, wr, 7u, wait, 0u));
}

Skl2Insn isa_encode_ldcu(uint32_t urd, uint32_t offset, uint32_t width, uint32_t wr, uint32_t stall, uint32_t wait)
{
    uint64_t sz_bits = (width == 128u) ? 0x0C00ull : ((width == 64u) ? 0x0A00ull : 0x0800ull);
    uint64_t enc_off = ((((uint64_t)(offset >> 3u)) & 0xFFFFull) << 1u) | ((uint64_t)((offset >> 2u) & 1u));
    uint64_t lo = 0x77ACull | (((uint64_t)(urd & 0xFFu)) << 16u) | (0xFFull << 24u) | (enc_off << 39u);
    return mk_insn(lo, 0x08000000ull | sz_bits | isa_ctrl_bits(stall, 0, wr, 7u, wait, 0u));
}

Skl2Insn isa_encode_mov_r(uint32_t rd, uint32_t rb, uint32_t pred, int neg, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x202ull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   0x0000000000000F00ull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_mov_i(uint32_t rd, uint32_t imm32, uint32_t pred, int neg, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x802ull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)imm32) << 32u),
                   0x0000000000000F00ull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_mov_u(uint32_t rd, uint32_t urb, uint32_t pred, int neg, uint32_t stall, uint32_t wait)
{
    return mk_insn(0xC02ull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(urb & 0xFFu)) << 32u),
                   0x0000000008000F00ull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_cs2r_globaltimer(uint32_t rd, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7805ull | (((uint64_t)(rd & 0xFFu)) << 16u),
                   0x00015200ull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_vote_any(uint32_t rd, uint32_t pp, int neg_p, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7806ull | (((uint64_t)(rd & 0xFFu)) << 16u),
                   0x000E0100ull | (((uint64_t)(neg_p ? 1u : 0u)) << 26u) | (((uint64_t)(pp & 0x7u)) << 23u) |
                   isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_popc(uint32_t rd, uint32_t rb, uint32_t wr, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7309ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   isa_ctrl_bits(stall, 0, wr, 7u, wait, 0u));
}

Skl2Insn isa_encode_brev(uint32_t rd, uint32_t rb, uint32_t wr, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7301ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   isa_ctrl_bits(stall, 0, wr, 7u, wait, 0u));
}

Skl2Insn isa_encode_flo_u32_sh(uint32_t rd, uint32_t rb, uint32_t wr, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7300ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   0x000E0400ull | isa_ctrl_bits(stall, 0, wr, 7u, wait, 0u));
}

Skl2Insn isa_encode_nanosleep(uint32_t imm32, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x795Dull | (((uint64_t)imm32) << 32u),
                   0x03800000ull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_umov_i(uint32_t urd, uint32_t imm32, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7882ull | (((uint64_t)(urd & 0xFFu)) << 16u) | (((uint64_t)imm32) << 32u),
                   isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_ulea_shl(uint32_t urd, uint32_t ura, uint32_t urb, uint32_t shift, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7291ull | (((uint64_t)(urd & 0xFFu)) << 16u) | (((uint64_t)(ura & 0xFFu)) << 24u) | (((uint64_t)(urb & 0xFFu)) << 32u),
                   0x0F8E00FFull | (((uint64_t)(shift & 0x1Fu)) << 11u) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_iadd3_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, int neg_a, int neg_b, uint32_t pred, int neg, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x210ull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rd & 0xFFu)) << 16u) |
                  (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)(rb & 0xFFu)) << 32u) | (neg_b ? (1ull << 63u) : 0ull);
    uint64_t hi = 0x07FFE000ull | (uint64_t)(rc & 0xFFu) | (neg_a ? (1ull << 8u) : 0ull) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u);
    return mk_insn(lo, hi);
}

Skl2Insn isa_encode_iadd3_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t rc, int neg_a, uint32_t pred, int neg, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x810ull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rd & 0xFFu)) << 16u) |
                  (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)imm32) << 32u);
    uint64_t hi = 0x07FFE000ull | (uint64_t)(rc & 0xFFu) | (neg_a ? (1ull << 8u) : 0ull) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u);
    return mk_insn(lo, hi);
}

Skl2Insn isa_encode_iadd64(uint32_t rd, uint32_t ra, uint32_t rb, int neg_a, int neg_b, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x7235ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) |
                  (((uint64_t)(rb & 0xFFu)) << 32u) | (neg_b ? (1ull << 63u) : 0ull);
    uint64_t hi = 0x078E0200ull | (neg_a ? (1ull << 8u) : 0ull) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u);
    return mk_insn(lo, hi);
}

Skl2Insn isa_encode_imad_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t rc, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7824ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)imm32) << 32u),
                   0x078E0000ull | (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_imad_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7224ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   0x078E0000ull | (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_imad_wide_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t rc, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7825ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)imm32) << 32u),
                   0x078E0000ull | (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_imad_wide_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7225ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   0x078E0000ull | (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_shf_r_u32_hi_i(uint32_t rd, uint32_t shift, uint32_t rc, uint32_t stall, uint32_t wait, int is_signed)
{
    return mk_insn(0x7819ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (0xFFull << 24u) | (((uint64_t)shift) << 32u),
                   (is_signed ? 0x00011400ull : 0x00011600ull) | (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_shf_r_u32_hi_r(uint32_t rd, uint32_t rshift, uint32_t rc, uint32_t stall, uint32_t wait, int is_signed)
{
    return mk_insn(0x7219ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (0xFFull << 24u) | (((uint64_t)(rshift & 0xFFu)) << 32u),
                   (is_signed ? 0x00011400ull : 0x00011600ull) | (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_shf_l_i(uint32_t rd, uint32_t ra, uint32_t shift, uint32_t rc, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7819ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)shift) << 32u),
                   0x00000600ull | (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_shf_l_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7219ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   0x00000600ull | (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_lop3_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t rc, uint32_t lut, uint32_t pd, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x7812ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)imm32) << 32u);
    uint64_t hi = 0x07800000ull | (((uint64_t)(pd & 0x7u)) << 17u) | (((uint64_t)(lut & 0xFFu)) << 8u) |
                  (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u);
    return mk_insn(lo, hi);
}

Skl2Insn isa_encode_lop3_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t lut, uint32_t pd, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x7212ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)(rb & 0xFFu)) << 32u);
    uint64_t hi = 0x07800000ull | (((uint64_t)(pd & 0x7u)) << 17u) | (((uint64_t)(lut & 0xFFu)) << 8u) |
                  (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u);
    return mk_insn(lo, hi);
}

Skl2Insn isa_encode_prmt_i(uint32_t rd, uint32_t ra, uint32_t sel16, uint32_t rc, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7816ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)(sel16 & 0xFFFFu)) << 32u),
                   (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_isetp_r(uint32_t pd, uint32_t ra, uint32_t rb, uint32_t cmp_op, int is_unsigned, int is64, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x720Cull | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)(rb & 0xFFu)) << 32u);
    uint64_t hi = 0x03F00070ull | (is64 ? (1ull << 16u) : 0ull) | (((uint64_t)(pd & 0x7u)) << 17u) |
                  (((uint64_t)(cmp_op & 0x7u)) << 12u) | ((is_unsigned ? 0ull : 1ull) << 9u) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u);
    return mk_insn(lo, hi);
}

Skl2Insn isa_encode_isetp_i(uint32_t pd, uint32_t ra, uint32_t imm32, uint32_t cmp_op, int is_unsigned, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x780Cull | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)imm32) << 32u);
    uint64_t hi = 0x03F00070ull | (((uint64_t)(pd & 0x7u)) << 17u) | (((uint64_t)(cmp_op & 0x7u)) << 12u) |
                  ((is_unsigned ? 0ull : 1ull) << 9u) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u);
    return mk_insn(lo, hi);
}

Skl2Insn isa_encode_fsetp_r(uint32_t pd, uint32_t ra, uint32_t rb, uint32_t cmp_op, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x720Bull | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   0x03F00000ull | (((uint64_t)(pd & 0x7u)) << 17u) | (((uint64_t)(cmp_op & 0xFu)) << 12u) |
                   isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_fsetp_i(uint32_t pd, uint32_t ra, double fval, uint32_t cmp_op, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x780Bull | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)isa_f32_bits(fval)) << 32u),
                   0x03F00000ull | (((uint64_t)(pd & 0x7u)) << 17u) | (((uint64_t)(cmp_op & 0xFu)) << 12u) |
                   isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_sel_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t sp, int neg_sp, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7807ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)imm32) << 32u),
                   (((uint64_t)(neg_sp ? 1u : 0u)) << 26u) | (((uint64_t)(sp & 0x7u)) << 23u) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_sel_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t sp, int neg_sp, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7207ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   (((uint64_t)(neg_sp ? 1u : 0u)) << 26u) | (((uint64_t)(sp & 0x7u)) << 23u) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_i2fp_u32(uint32_t rd, uint32_t rb, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7245ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   0x00201000ull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_ffma_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t pred, int neg, uint32_t stall, uint32_t wait, uint32_t reuse)
{
    return mk_insn(0x223ull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rd & 0xFFu)) << 16u) |
                   (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, reuse));
}

Skl2Insn isa_encode_ffma_i(uint32_t rd, uint32_t ra, double fval, uint32_t rc, uint32_t pred, int neg, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x823ull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rd & 0xFFu)) << 16u) |
                   (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)isa_f32_bits(fval)) << 32u),
                   (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_fadd_r(uint32_t rd, uint32_t ra, uint32_t rb, int neg_a, int neg_b, int abs_a, uint32_t pred, int neg, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x221ull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rd & 0xFFu)) << 16u) |
                  (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)(rb & 0xFFu)) << 32u) | (neg_b ? (1ull << 63u) : 0ull);
    uint64_t hi = (neg_a ? (1ull << 8u) : 0ull) | (abs_a ? (1ull << 9u) : 0ull) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u);
    return mk_insn(lo, hi);
}

Skl2Insn isa_encode_fadd_i(uint32_t rd, uint32_t ra, double fval, int abs_a, uint32_t pred, int neg, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x421ull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rd & 0xFFu)) << 16u) |
                   (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)isa_f32_bits(fval)) << 32u),
                   (abs_a ? (1ull << 9u) : 0ull) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_fmul_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t pred, int neg, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x220ull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rd & 0xFFu)) << 16u) |
                   (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   0x00400000ull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_fmul_i(uint32_t rd, uint32_t ra, double fval, uint32_t pred, int neg, int rz, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x820ull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rd & 0xFFu)) << 16u) |
                   (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)isa_f32_bits(fval)) << 32u),
                   (rz ? 0x0040C000ull : 0x00400000ull) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_fmnmx_r(uint32_t rd, uint32_t ra, uint32_t rb, int is_max, int abs_a, int abs_b, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x7209ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) |
                  (((uint64_t)(rb & 0xFFu)) << 32u) | (abs_b ? (1ull << 62u) : 0ull);
    uint64_t hi = (is_max ? 0x07800000ull : 0x03800000ull) | (abs_a ? (1ull << 9u) : 0ull) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u);
    return mk_insn(lo, hi);
}

Skl2Insn isa_encode_mufu(uint32_t rd, uint32_t rb, uint32_t op, uint32_t wr, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7308ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   (uint64_t)op | isa_ctrl_bits(stall, 0, wr, 7u, wait, 0u));
}

Skl2Insn isa_encode_f2fp_bf16_pack(uint32_t rd, uint32_t rhi, uint32_t rlo, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x723Eull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(rhi & 0xFFu)) << 24u) | (((uint64_t)(rlo & 0xFFu)) << 32u),
                   0x000010FFull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_f2fp_e4m3_pack(uint32_t rd, uint32_t rhi, uint32_t rlo, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x723Eull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(rhi & 0xFFu)) << 24u) | (((uint64_t)(rlo & 0xFFu)) << 32u),
                   0x048070FFull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_f2fp_e2m1_unpack(uint32_t rd, uint32_t rb, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x723Eull | (((uint64_t)(rd & 0xFFu)) << 16u) | (0xFFull << 24u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   0x020402FFull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_f2fp_e4m3_unpack(uint32_t rd, uint32_t rb, int hi_half, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x723Eull | (((uint64_t)(rd & 0xFFu)) << 16u) | (0xFFull << 24u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   (hi_half ? 0x030006FFull : 0x020006FFull) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_hadd2_f32_half(uint32_t rd, uint32_t rb, int hi_half, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7230ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (0xFFull << 24u) |
                   (((uint64_t)(rb & 0xFFu)) << 32u) | ((hi_half ? 0x30ull : 0x20ull) << 56u),
                   0x00004100ull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_shfl_bfly(uint32_t rd, uint32_t ra, uint32_t lane_xor, uint32_t clamp, uint32_t wr, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7F89ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) |
                   (((uint64_t)(clamp & 0x1Fu)) << 40u) | (((uint64_t)(lane_xor & 0x1Fu)) << 53u) | (0x3ull << 58u),
                   0x000E0000ull | isa_ctrl_bits(stall, 0, wr, 7u, wait, 0u));
}

Skl2Insn isa_encode_shfl_down(uint32_t rd, uint32_t ra, uint32_t delta, uint32_t clamp, uint32_t wr, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7F89ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) |
                   (((uint64_t)(clamp & 0x1Fu)) << 40u) | (((uint64_t)(delta & 0x1Fu)) << 53u) | (0x2ull << 58u),
                   0x000E0000ull | isa_ctrl_bits(stall, 0, wr, 7u, wait, 0u));
}

Skl2Insn isa_encode_shfl_up(uint32_t rd, uint32_t ra, uint32_t delta, uint32_t clamp, uint32_t wr, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7F89ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) |
                   (((uint64_t)(clamp & 0x1Fu)) << 40u) | (((uint64_t)(delta & 0x1Fu)) << 53u) | (0x1ull << 58u),
                   0x000E0000ull | isa_ctrl_bits(stall, 0, wr, 7u, wait, 0u));
}

Skl2Insn isa_encode_shfl_idx(uint32_t rd, uint32_t ra, uint32_t lane_reg, uint32_t clamp, uint32_t wr, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7589ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) |
                   (((uint64_t)(lane_reg & 0xFFu)) << 32u) | (((uint64_t)(clamp & 0x1Fu)) << 40u),
                   0x000E0000ull | isa_ctrl_bits(stall, 0, wr, 7u, wait, 0u));
}

Skl2Insn isa_encode_ldg(uint32_t rd, uint32_t raddr, uint32_t ur_desc, uint32_t width_bits, uint32_t cache, int32_t offset, uint32_t pred, int neg, uint32_t wr, uint32_t rd_bar, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x981ull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rd & 0xFFu)) << 16u) |
                  (((uint64_t)(raddr & 0xFFu)) << 24u) | (((uint64_t)(ur_desc & 0xFFu)) << 32u) |
                  (((uint64_t)((uint32_t)offset & 0xFFFFFFu)) << 40u);
    return mk_insn(lo, (uint64_t)cache | (uint64_t)width_bits | isa_ctrl_bits(stall, 0, wr, rd_bar, wait, 0u));
}

Skl2Insn isa_encode_ldg256(uint32_t rd_lo, uint32_t rd_hi, uint32_t raddr, uint32_t ur_desc, uint32_t pol_bits, uint32_t pred, int neg, uint32_t wr, uint32_t rd_bar, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x97Eull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rd_lo & 0xFFu)) << 16u) |
                  (((uint64_t)(raddr & 0xFFu)) << 24u) | (((uint64_t)(ur_desc & 0xFFu)) << 32u) | (0xFEull << 56u);
    return mk_insn(lo, (uint64_t)pol_bits | (uint64_t)(rd_hi & 0xFFu) | isa_ctrl_bits(stall, 0, wr, rd_bar, wait, 0u));
}

Skl2Insn isa_encode_stg(uint32_t raddr, uint32_t rval, uint32_t ur_desc, uint32_t width_bits, uint32_t cache, int32_t offset, uint32_t pred, int neg, uint32_t rd_bar, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x986ull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(raddr & 0xFFu)) << 24u) |
                  (((uint64_t)(rval & 0xFFu)) << 32u) | (((uint64_t)((uint32_t)offset & 0xFFFFFFu)) << 40u);
    return mk_insn(lo, (uint64_t)cache | (uint64_t)width_bits | (uint64_t)(ur_desc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, rd_bar, wait, 0u));
}

Skl2Insn isa_encode_stg256(uint32_t raddr, uint32_t rval_lo, uint32_t rval_hi, uint32_t ur_desc, int strong_sys, uint32_t pred, int neg, uint32_t rd_bar, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x97Full | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rval_hi & 0xFFu)) << 16u) |
                  (((uint64_t)(raddr & 0xFFu)) << 24u) | (((uint64_t)(rval_lo & 0xFFu)) << 32u) | (0xF8ull << 56u);
    return mk_insn(lo, (strong_sys ? 0x0F135800ull : 0x0F121800ull) | (uint64_t)(ur_desc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, rd_bar, wait, 0u));
}

Skl2Insn isa_encode_lds_w(uint32_t rd, uint32_t raddr, uint32_t ur_base, int32_t offset, uint32_t wbits, uint32_t wr, uint32_t rd_bar, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x7984ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(raddr & 0xFFu)) << 24u) |
                  (((uint64_t)(ur_base & 0xFFu)) << 32u) | (((uint64_t)((uint32_t)offset & 0xFFFFFFu)) << 40u);
    return mk_insn(lo, (uint64_t)wbits | isa_ctrl_bits(stall, 0, wr, rd_bar, wait, 0u));
}

Skl2Insn isa_encode_sts(uint32_t raddr, uint32_t rval, int32_t offset, uint32_t pred, int neg, int w128, int w64, uint32_t ur_base, uint32_t rd_bar, uint32_t stall, uint32_t wait)
{
    uint64_t sz = w128 ? 0x00000C00ull : (w64 ? 0x00000A00ull : 0x00000800ull);
    uint64_t opc = ur_base != ISA_URZ ? 0x988ull : 0x388ull;
    uint64_t lo = opc | (pred_bits(pred, neg) << 12u) | (((uint64_t)(raddr & 0xFFu)) << 24u) |
                  (((uint64_t)(rval & 0xFFu)) << 32u) | (((uint64_t)((uint32_t)offset & 0xFFFFFFu)) << 40u);
    uint64_t hi_u = ur_base != ISA_URZ ? (0x08000000ull | (uint64_t)(ur_base & 0xFFu)) : 0ull;
    return mk_insn(lo, hi_u | sz | isa_ctrl_bits(stall, 0, 7u, rd_bar, wait, 0u));
}

Skl2Insn isa_encode_ldsm_x4(uint32_t rd, uint32_t ra, int trans, int32_t offset, uint32_t wr, uint32_t rd_bar, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x783Bull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) |
                   (((uint64_t)((uint32_t)offset & 0xFFFFFFu)) << 40u),
                   (trans ? 0x00004200ull : 0x00000200ull) | isa_ctrl_bits(stall, 0, wr, rd_bar, wait, 0u));
}

Skl2Insn isa_encode_ldsm_x2(uint32_t rd, uint32_t ra, int32_t offset, uint32_t wr, uint32_t rd_bar, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x783Bull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) |
                   (((uint64_t)((uint32_t)offset & 0xFFFFFFu)) << 40u),
                   0x00000100ull | isa_ctrl_bits(stall, 0, wr, rd_bar, wait, 0u));
}

Skl2Insn isa_encode_hmma_16816_f32_bf16(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, int tf32, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x723Cull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) | (((uint64_t)(rb & 0xFFu)) << 32u),
                   (tf32 ? 0x00081000ull : 0x00041800ull) | (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_qmma_sf(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t rsa, uint32_t rsb, uint32_t ur_sel, int e2m1_b, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x747Aull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) |
                  (((uint64_t)(rb & 0xFFu)) << 32u) | (((uint64_t)(rsa & 0xFFu)) << 40u) |
                  (((uint64_t)(rsb & 0xFFu)) << 52u) | (((uint64_t)(ur_sel & 0x7u)) << 60u);
    uint64_t hi = (e2m1_b ? 0x00208000ull : 0ull) | (((uint64_t)((ur_sel >> 3u) & 0x1Fu)) << 9u) |
                  (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u);
    return mk_insn(lo, hi);
}

Skl2Insn isa_encode_omma_sf_mxf4(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t rsa, uint32_t rsb, uint32_t ur_sel, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x747Full | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(ra & 0xFFu)) << 24u) |
                  (((uint64_t)(rb & 0xFFu)) << 32u) | (((uint64_t)(rsa & 0xFFu)) << 40u) |
                  (((uint64_t)(rsb & 0xFFu)) << 52u) | (((uint64_t)(ur_sel & 0x7u)) << 60u);
    uint64_t hi = 0x00080000ull | (((uint64_t)((ur_sel >> 3u) & 0x1Fu)) << 9u) |
                  (uint64_t)(rc & 0xFFu) | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u);
    return mk_insn(lo, hi);
}

Skl2Insn isa_encode_ldgsts128(uint32_t r_smem, uint32_t r_gaddr, uint32_t ur_desc, int32_t offset, uint32_t pred, int neg, uint32_t zfill_pred, uint32_t rd_bar, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x0FAEull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(r_smem & 0xFFu)) << 16u) |
                  (((uint64_t)(r_gaddr & 0xFFu)) << 24u) | (((uint64_t)(uint32_t)offset) << 32u);
    uint64_t hi = 0x08181800ull | (((uint64_t)(zfill_pred & 7u)) << 23u) | (uint64_t)(ur_desc & 0xFFu) |
                  isa_ctrl_bits(stall, 0, 7u, rd_bar, wait, 0u);
    return mk_insn(lo, hi);
}

Skl2Insn isa_encode_ldgsts32(uint32_t r_smem, uint32_t r_gaddr, uint32_t ur_desc, int32_t offset, uint32_t pred, int neg, uint32_t zfill_pred, uint32_t rd_bar, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x0FAEull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(r_smem & 0xFFu)) << 16u) |
                  (((uint64_t)(r_gaddr & 0xFFu)) << 24u) | (((uint64_t)(uint32_t)offset) << 32u);
    uint64_t hi = 0x081A1000ull | (((uint64_t)(zfill_pred & 7u)) << 23u) | (uint64_t)(ur_desc & 0xFFu) |
                  isa_ctrl_bits(stall, 0, 7u, rd_bar, wait, 0u);
    return mk_insn(lo, hi);
}

Skl2Insn isa_encode_ldgdepbar(uint32_t wr, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x79AFull, isa_ctrl_bits(stall, 0, wr, 7u, wait, 0u));
}

Skl2Insn isa_encode_depbar_le(uint32_t count, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x791Aull | (0x8000ull << 32u) | (((uint64_t)(count & 0x3Fu)) << 38u),
                   isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_membar(uint32_t mode, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7992ull, (uint64_t)mode | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_errbar(uint32_t stall, uint32_t wait)
{
    return mk_insn(0x79ABull, isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_cgaerrbar(uint32_t stall, uint32_t wait)
{
    return mk_insn(0x75ABull, isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_ucgabar_arv(uint32_t stall, uint32_t wait)
{
    return mk_insn(0x79C7ull, 0x08000000ull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_ucgabar_wait(uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7DC7ull, 0x08000000ull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_ld_generic_32(uint32_t rd, uint32_t raddr, uint32_t ur_desc, uint32_t wr, uint32_t rd_bar, uint32_t stall, uint32_t wait)
{
    return mk_insn(0x7980ull | (((uint64_t)(rd & 0xFFu)) << 16u) | (((uint64_t)(raddr & 0xFFu)) << 24u) | (((uint64_t)(ur_desc & 0xFFu)) << 32u),
                   0x0C101900ull | isa_ctrl_bits(stall, 0, wr, rd_bar, wait, 0u));
}

Skl2Insn isa_encode_cctl_ivall(uint32_t stall, uint32_t wait)
{
    return mk_insn(0x00000000FF00798Full, 0x02000000ull | isa_ctrl_bits(stall, 0, 7u, 7u, wait, 0u));
}

Skl2Insn isa_encode_atomg_u32(uint32_t rd, uint32_t raddr, uint32_t rval, uint32_t ur_desc, uint32_t op_bits, uint32_t pred, int neg, uint32_t wr, uint32_t rd_bar, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x9A8ull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rd & 0xFFu)) << 16u) |
                  (((uint64_t)(raddr & 0xFFu)) << 24u) | (((uint64_t)(rval & 0xFFu)) << 32u) | (1ull << 63u);
    return mk_insn(lo, (uint64_t)op_bits | (uint64_t)(ur_desc & 0xFFu) | isa_ctrl_bits(stall, 0, wr, rd_bar, wait, 0u));
}

Skl2Insn isa_encode_atomg_cas_u64(uint32_t rd, uint32_t raddr, uint32_t rcmp, uint32_t rval, int32_t offset, uint32_t pred, int neg, uint32_t wr, uint32_t rd_bar, uint32_t stall, uint32_t wait)
{
    uint64_t lo = 0x03A9ull | (pred_bits(pred, neg) << 12u) | (((uint64_t)(rd & 0xFFu)) << 16u) |
                  (((uint64_t)(raddr & 0xFFu)) << 24u) | (((uint64_t)(rcmp & 0xFFu)) << 32u) |
                  (((uint64_t)((uint32_t)offset & 0xFFFFFFu)) << 40u);
    return mk_insn(lo, 0x001EE500ull | (uint64_t)(rval & 0xFFu) | isa_ctrl_bits(stall, 0, wr, rd_bar, wait, 0u));
}

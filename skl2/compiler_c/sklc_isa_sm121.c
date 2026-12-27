#include "sklc_isa_sm121.h"

#define B8(v, s) (((uint64_t)((v) & 0xFFu)) << (s))
#define B16(v, s) (((uint64_t)((uint32_t)(v) & 0xFFFFu)) << (s))
#define B24(v, s) (((uint64_t)((uint32_t)(v) & 0xFFFFFFu)) << (s))
#define PRED(p, n) (pred_bits((p), (n)) << 12u)
#define CTRL(st, wr, rd, w) isa_ctrl_bits((st), 0, (wr), (rd), (w), 0u)
#define CR(st, w, r) isa_ctrl_bits((st), 0, 7u, 7u, (w), (r))
#define C0(st, w) CR((st), (w), 0u)

static uint64_t pred_bits(uint32_t pred, int32_t neg)
{
    return ((uint64_t)(neg ? 1u : 0u) << 3u) | (uint64_t)(pred & 0x7u);
}

static Skl2Insn mk(uint64_t lo, uint64_t hi)
{
    Skl2Insn r = { lo, hi };
    return r;
}

uint32_t isa_f32_bits(double value)
{
    float f = (float)value;
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    return bits;
}

uint64_t isa_ctrl_bits(uint32_t stall, int32_t yield_flag, uint32_t wr, uint32_t rd, uint32_t wait, uint32_t reuse)
{
    if (stall == 0u || stall > 11u) {
        yield_flag = 1;
    }
    return (((uint64_t)(stall & 0xFu)) << 41u) | (((uint64_t)(yield_flag ? 0u : 1u)) << 45u)
        | (((uint64_t)(wr & 0x7u)) << 46u) | (((uint64_t)(rd & 0x7u)) << 49u)
        | (((uint64_t)(wait & 0x3Fu)) << 52u) | (((uint64_t)(reuse & 0xFu)) << 58u);
}

static Skl2Insn enc_s2(uint64_t opc, uint32_t d, uint32_t sr, uint32_t wr, uint32_t st, uint32_t w)
{
    return mk(opc | B8(d, 16), B8(sr, 8) | CTRL(st, wr, 7u, w));
}

static Skl2Insn enc_mov(uint64_t opc, uint64_t hi, uint32_t rd, uint64_t op2, uint32_t pred, int32_t neg, uint32_t st,
    uint32_t w)
{
    return mk(opc | PRED(pred, neg) | B8(rd, 16) | (op2 << 32u), hi | C0(st, w));
}

static Skl2Insn enc_rr(uint64_t opc, uint64_t hi, uint32_t rd, uint32_t rb, uint32_t wr, uint32_t st, uint32_t w)
{
    return mk(opc | B8(rd, 16) | B8(rb, 32), hi | CTRL(st, wr, 7u, w));
}

static Skl2Insn enc_iadd3(uint64_t opc, uint32_t rd, uint32_t ra, uint64_t op2, uint32_t rc, int32_t neg_a,
    int32_t neg_b, uint32_t pred, int32_t neg, uint32_t st, uint32_t w, uint32_t r)
{
    uint64_t lo = opc | PRED(pred, neg) | B8(rd, 16) | B8(ra, 24) | (op2 << 32u) | (neg_b ? (1ull << 63u) : 0ull);
    uint64_t hi = 0x07FFE000ull | B8(rc, 0) | (neg_a ? (1ull << 8u) : 0ull) | isa_ctrl_bits(st, 0, 7u, 7u, w, r);
    return mk(lo, hi);
}

static Skl2Insn enc_imad(uint64_t opc, uint32_t rd, uint32_t ra, uint64_t op2, uint32_t rc, uint32_t st, uint32_t w,
    uint32_t r)
{
    return mk(opc | B8(rd, 16) | B8(ra, 24) | (op2 << 32u),
        0x078E0000ull | B8(rc, 0) | isa_ctrl_bits(st, 0, 7u, 7u, w, r));
}

static Skl2Insn enc_shf(uint64_t opc, uint32_t rd, uint32_t ra, uint64_t op2, uint64_t hi, uint32_t rc, uint32_t st,
    uint32_t w, uint32_t r)
{
    return mk(opc | B8(rd, 16) | B8(ra, 24) | (op2 << 32u), hi | B8(rc, 0) | isa_ctrl_bits(st, 0, 7u, 7u, w, r));
}

static Skl2Insn enc_lop3(uint64_t opc, uint32_t rd, uint32_t ra, uint64_t op2, uint32_t rc, uint32_t lut, uint32_t pd,
    uint32_t st, uint32_t w, uint32_t r)
{
    uint64_t hi = 0x07800000ull | (((uint64_t)(pd & 0x7u)) << 17u) | B8(lut, 8) | B8(rc, 0)
        | isa_ctrl_bits(st, 0, 7u, 7u, w, r);
    return mk(opc | B8(rd, 16) | B8(ra, 24) | (op2 << 32u), hi);
}

static Skl2Insn enc_isetp(uint64_t opc, uint32_t pd, uint32_t ra, uint64_t op2, uint32_t cmp_op, int32_t is_u,
    uint32_t st, uint32_t w, uint32_t r)
{
    uint64_t hi = 0x03F00070ull | (((uint64_t)(pd & 0x7u)) << 17u) | (((uint64_t)(cmp_op & 0x7u)) << 12u)
        | ((is_u ? 0ull : 1ull) << 9u) | isa_ctrl_bits(st, 0, 7u, 7u, w, r);
    return mk(opc | B8(ra, 24) | (op2 << 32u), hi);
}

static Skl2Insn enc_fsetp(uint64_t opc, uint32_t pd, uint32_t ra, uint64_t op2, uint32_t cmp_op, uint32_t st,
    uint32_t w, uint32_t r)
{
    uint64_t hi = 0x03F00000ull | (((uint64_t)(pd & 0x7u)) << 17u) | (((uint64_t)(cmp_op & 0xFu)) << 12u)
        | CR(st, w, r);
    return mk(opc | B8(ra, 24) | (op2 << 32u), hi);
}

static Skl2Insn enc_sel(uint64_t opc, uint32_t rd, uint32_t ra, uint64_t op2, uint32_t sp, int32_t neg_sp, uint32_t st,
    uint32_t w, uint32_t r)
{
    uint64_t hi = (((uint64_t)(neg_sp ? 1u : 0u)) << 26u) | (((uint64_t)(sp & 0x7u)) << 23u) | CR(st, w, r);
    return mk(opc | B8(rd, 16) | B8(ra, 24) | (op2 << 32u), hi);
}

static Skl2Insn enc_ffma(uint64_t opc, uint32_t rd, uint32_t ra, uint64_t op2, uint32_t rc, uint32_t pred, int32_t neg,
    uint32_t st, uint32_t w, uint32_t reuse)
{
    return mk(opc | PRED(pred, neg) | B8(rd, 16) | B8(ra, 24) | (op2 << 32u), B8(rc, 0) | CR(st, w, reuse));
}

static Skl2Insn enc_fmul(uint64_t opc, uint32_t rd, uint32_t ra, uint64_t op2, uint64_t hi, uint32_t pred, int32_t neg,
    uint32_t st, uint32_t w, uint32_t r)
{
    return mk(opc | PRED(pred, neg) | B8(rd, 16) | B8(ra, 24) | (op2 << 32u), hi | CR(st, w, r));
}

static Skl2Insn enc_f2fp(uint32_t rd, uint32_t ra, uint32_t rb, uint64_t hi, uint32_t st, uint32_t w, uint32_t r)
{
    return mk(0x723Eull | B8(rd, 16) | B8(ra, 24) | B8(rb, 32), hi | CR(st, w, r));
}

static Skl2Insn enc_shfl(uint32_t rd, uint32_t ra, uint32_t d, uint32_t clamp, uint64_t mode, uint32_t wr, uint32_t st,
    uint32_t w)
{
    uint64_t lo = 0x7F89ull | B8(rd, 16) | B8(ra, 24) | (((uint64_t)(clamp & 0x1Fu)) << 40u)
        | (((uint64_t)(d & 0x1Fu)) << 53u) | (mode << 58u);
    return mk(lo, 0x000E0000ull | CTRL(st, wr, 7u, w));
}

static Skl2Insn enc_ldsm(uint32_t rd, uint32_t ra, int32_t off, uint64_t hi, uint32_t wr, uint32_t rd_bar, uint32_t st,
    uint32_t w)
{
    return mk(0x783Bull | B8(rd, 16) | B8(ra, 24) | B24(off, 40), hi | CTRL(st, wr, rd_bar, w));
}

static Skl2Insn enc_mma_sf(uint64_t opc, uint64_t hi_base, uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc,
    uint32_t rsa, uint32_t rsb, uint32_t ur_sel, uint32_t st, uint32_t w)
{
    uint64_t lo = opc | B8(rd, 16) | B8(ra, 24) | B8(rb, 32) | B8(rsa, 40) | B8(rsb, 52)
        | (((uint64_t)(ur_sel & 0x7u)) << 60u);
    uint64_t hi = hi_base | (((uint64_t)((ur_sel >> 3u) & 0x1Fu)) << 9u) | B8(rc, 0) | C0(st, w);
    return mk(lo, hi);
}

static Skl2Insn enc_ldgsts(uint64_t hi_base, uint32_t r_smem, uint32_t r_gaddr, uint32_t ur_desc, int32_t off,
    uint32_t pred, int32_t neg, uint32_t zfill_pred, uint32_t rd_bar, uint32_t st, uint32_t w)
{
    if (off < -0x800 || off > 0x7FF) {
        abort();
    }
    return mk(0x0FAEull | PRED(pred, neg) | B8(r_smem, 16) | B8(r_gaddr, 24)
        | (((uint64_t)((uint32_t)off & 0xFFFu)) << 32u),
        hi_base | (((uint64_t)(zfill_pred & 7u)) << 23u) | B8(ur_desc, 0) | CTRL(st, 7u, rd_bar, w));
}

Skl2Insn isa_encode_nop(uint32_t st, int32_t yf, uint32_t w)
{
    return mk(0x7918ull, isa_ctrl_bits(st, yf, 7u, 7u, w, 0u));
}

Skl2Insn isa_encode_exit(uint32_t p, int32_t n, uint32_t st, int32_t yf, uint32_t w)
{
    return mk(0x94Dull | PRED(p, n), 0x03800000ull | isa_ctrl_bits(st, yf, 7u, 7u, w, 0u));
}

Skl2Insn isa_encode_bra(int64_t d, uint32_t p, int32_t n, uint32_t st, int32_t yf, uint32_t w)
{
    uint64_t o = (uint64_t)(d >> 2);
    uint64_t lo = 0x947ull | PRED(p, n) | ((o & 0xFFull) << 16u) | (((o >> 8u) & 0x3FFFFFFFull) << 34u);
    uint64_t hi = 0x03800000ull | ((o >> 38u) & 0x3FFFFull) | isa_ctrl_bits(st, yf, 7u, 7u, w, 0u);
    return mk(lo, hi);
}

Skl2Insn isa_encode_bra_u(int64_t d, uint32_t up, int32_t un, uint32_t st, int32_t yf, uint32_t w)
{
    uint64_t o = (uint64_t)(d >> 2);
    uint64_t lo = 0x7547ull | ((o & 0xFFull) << 16u) | (pred_bits(up, un) << 24u) | (1ull << 32u)
        | (((o >> 8u) & 0x3FFFFFFFull) << 34u);
    uint64_t hi = 0x0B800000ull | ((o >> 38u) & 0x3FFFFull) | isa_ctrl_bits(st, yf, 7u, 7u, w, 0u);
    return mk(lo, hi);
}

Skl2Insn isa_encode_bar_sync(uint32_t bar, uint32_t st, uint32_t w)
{
    return mk(0x7B1Dull | (((uint64_t)(bar & 0xFu)) << 24u), isa_ctrl_bits(st, 1, 7u, 7u, w, 0u));
}

Skl2Insn isa_encode_warpsync_all(uint32_t st, uint32_t w)
{
    return mk(0x7948ull, 0x03800000ull | C0(st, w));
}

Skl2Insn isa_encode_bssy(int64_t d, uint32_t bar, uint32_t st, uint32_t w)
{
    uint64_t lo = 0x7945ull | (((uint64_t)(bar & 0xFu)) << 16u) | (((uint64_t)d & 0xFFFFFFFFull) << 32u);
    return mk(lo, 0x03800200ull | C0(st, w));
}

Skl2Insn isa_encode_bsync(uint32_t bar, uint32_t st, uint32_t w)
{
    return mk(0x7941ull | (((uint64_t)(bar & 0xFu)) << 16u), 0x03800200ull | C0(st, w));
}

Skl2Insn isa_encode_acqbulk(uint32_t st, uint32_t w)
{
    return mk(0x782Eull, C0(st, w));
}

Skl2Insn isa_encode_preexit(uint32_t st, uint32_t w)
{
    return mk(0x782Dull, C0(st, w));
}

Skl2Insn isa_encode_s2r(uint32_t rd, uint32_t sr, uint32_t wr, uint32_t st, uint32_t w)
{
    return enc_s2(0x7919ull, rd, sr, wr, st, w);
}

Skl2Insn isa_encode_s2ur(uint32_t urd, uint32_t sr, uint32_t wr, uint32_t st, uint32_t w)
{
    return enc_s2(0x79C3ull, urd, sr, wr, st, w);
}

Skl2Insn isa_encode_ldc(uint32_t rd, uint32_t ra, uint32_t off, uint32_t width, uint32_t wr, uint32_t rd_bar,
    uint32_t st, uint32_t w)
{
    uint64_t lo = 0x7B82ull | B8(rd, 16) | B8(ra, 24) | (((uint64_t)(off & 0xFFFCu)) << 38u);
    return mk(lo, (width == 64u ? 0x0A00ull : 0x0800ull) | CTRL(st, wr, rd_bar, w));
}

Skl2Insn isa_encode_ldcu(uint32_t urd, uint32_t off, uint32_t width, uint32_t wr, uint32_t st, uint32_t w)
{
    uint64_t sz = 0x0800ull;
    if (width == 128u) {
        sz = 0x0C00ull;
    } else if (width == 64u) {
        sz = 0x0A00ull;
    }
    uint64_t eo = ((((uint64_t)(off >> 3u)) & 0xFFFFull) << 1u) | ((uint64_t)((off >> 2u) & 1u));
    return mk(0x77ACull | B8(urd, 16) | (0xFFull << 24u) | (eo << 39u), 0x08000000ull | sz | CTRL(st, wr, 7u, w));
}

Skl2Insn isa_encode_mov_r(uint32_t rd, uint32_t rb, uint32_t p, int32_t n, uint32_t st, uint32_t w)
{
    return enc_mov(0x202ull, 0xF00ull, rd, rb & 0xFFu, p, n, st, w);
}

Skl2Insn isa_encode_mov_i(uint32_t rd, uint32_t imm32, uint32_t p, int32_t n, uint32_t st, uint32_t w)
{
    return enc_mov(0x802ull, 0xF00ull, rd, imm32, p, n, st, w);
}

Skl2Insn isa_encode_mov_u(uint32_t rd, uint32_t urb, uint32_t p, int32_t n, uint32_t st, uint32_t w)
{
    return enc_mov(0xC02ull, 0x08000F00ull, rd, urb & 0xFFu, p, n, st, w);
}

Skl2Insn isa_encode_cs2r(uint32_t rd, uint32_t sr, uint32_t st, uint32_t w)
{
    return mk(0x7805ull | B8(rd, 16), B8(sr, 8) | C0(st, w));
}

Skl2Insn isa_encode_vote_any(uint32_t rd, uint32_t pp, int32_t neg_p, uint32_t st, uint32_t w)
{
    uint64_t hi = 0x000E0100ull | (((uint64_t)(neg_p ? 1u : 0u)) << 26u) | (((uint64_t)(pp & 0x7u)) << 23u)
        | C0(st, w);
    return mk(0x7806ull | B8(rd, 16), hi);
}

Skl2Insn isa_encode_popc(uint32_t rd, uint32_t rb, uint32_t wr, uint32_t st, uint32_t w)
{
    return enc_rr(0x7309ull, 0ull, rd, rb, wr, st, w);
}

Skl2Insn isa_encode_brev(uint32_t rd, uint32_t rb, uint32_t wr, uint32_t st, uint32_t w)
{
    return enc_rr(0x7301ull, 0ull, rd, rb, wr, st, w);
}

Skl2Insn isa_encode_flo_u32_sh(uint32_t rd, uint32_t rb, uint32_t wr, uint32_t st, uint32_t w)
{
    return enc_rr(0x7300ull, 0x000E0400ull, rd, rb, wr, st, w);
}

Skl2Insn isa_encode_nanosleep(uint32_t imm32, uint32_t st, uint32_t w)
{
    return mk(0x795Dull | (((uint64_t)imm32) << 32u), 0x03800000ull | C0(st, w));
}

static Skl2Insn enc_uiadd3(uint64_t opc, uint32_t urd, uint32_t ura, uint64_t op2, uint32_t urc, int32_t na, int32_t nb,
    uint32_t up, int32_t un, uint32_t st, uint32_t w)
{
    uint64_t lo = opc | PRED(up, un) | B8(urd, 16) | B8(ura, 24) | (op2 << 32u) | (nb ? (1ull << 63u) : 0ull);
    uint64_t hi = 0x0FFFE000ull | B8(urc, 0) | (na ? (1ull << 8u) : 0ull) | C0(st, w);
    return mk(lo, hi);
}

static Skl2Insn enc_uimad(uint64_t opc, uint32_t urd, uint32_t ura, uint64_t op2, uint32_t urc, uint32_t st, uint32_t w)
{
    return mk(opc | B8(urd, 16) | B8(ura, 24) | (op2 << 32u), 0x0F8E0200ull | B8(urc, 0) | C0(st, w));
}

static Skl2Insn enc_ulop3(uint64_t opc, uint32_t urd, uint32_t ura, uint64_t op2, uint32_t urc, uint32_t lut,
    uint32_t st, uint32_t w)
{
    return mk(opc | B8(urd, 16) | B8(ura, 24) | (op2 << 32u), 0x0F8E0000ull | B8(lut, 8) | B8(urc, 0) | C0(st, w));
}

static Skl2Insn enc_uisetp(uint64_t opc, uint32_t upd, uint32_t ura, uint64_t op2, uint32_t cmp, int32_t is_u,
    uint32_t st, uint32_t w)
{
    uint64_t hi = 0x0BF00070ull | (((uint64_t)(upd & 0x7u)) << 17u) | (((uint64_t)(cmp & 0x7u)) << 12u)
        | ((is_u ? 0ull : 1ull) << 9u) | C0(st, w);
    return mk(opc | B8(ura, 24) | (op2 << 32u), hi);
}

Skl2Insn isa_encode_umov_i(uint32_t urd, uint32_t imm32, uint32_t st, uint32_t w)
{
    return mk(0x7882ull | B8(urd, 16) | (((uint64_t)imm32) << 32u), C0(st, w));
}

Skl2Insn isa_encode_umov_r(uint32_t urd, uint32_t urb, uint32_t st, uint32_t w)
{
    return mk(0x7C82ull | B8(urd, 16) | B8(urb, 32), 0x08000000ull | C0(st, w));
}

Skl2Insn isa_encode_r2ur(uint32_t urd, uint32_t ra, uint32_t p, int32_t n, uint32_t st, uint32_t w)
{
    return mk(0x2CAull | PRED(p, n) | B8(urd, 16) | B8(ra, 24), 0x000E0000ull | C0(st, w));
}

Skl2Insn isa_encode_ulea_shl(uint32_t urd, uint32_t ura, uint32_t urb, uint32_t sh, uint32_t st, uint32_t w)
{
    return mk(0x7291ull | B8(urd, 16) | B8(ura, 24) | B8(urb, 32),
        0x0F8E00FFull | (((uint64_t)(sh & 0x1Fu)) << 11u) | C0(st, w));
}

Skl2Insn isa_encode_uiadd3_r(uint32_t urd, uint32_t ura, uint32_t urb, uint32_t urc, int32_t na, int32_t nb,
    uint32_t up, int32_t un, uint32_t st, uint32_t w)
{
    return enc_uiadd3(0x290ull, urd, ura, urb & 0xFFu, urc, na, nb, up, un, st, w);
}

Skl2Insn isa_encode_uiadd3_i(uint32_t urd, uint32_t ura, uint32_t imm32, uint32_t urc, int32_t na, uint32_t up,
    int32_t un, uint32_t st, uint32_t w)
{
    return enc_uiadd3(0x890ull, urd, ura, imm32, urc, na, 0, up, un, st, w);
}

Skl2Insn isa_encode_uimad_r(uint32_t urd, uint32_t ura, uint32_t urb, uint32_t urc, uint32_t st, uint32_t w)
{
    return enc_uimad(0x72A4ull, urd, ura, urb & 0xFFu, urc, st, w);
}

Skl2Insn isa_encode_uimad_i(uint32_t urd, uint32_t ura, uint32_t imm32, uint32_t urc, uint32_t st, uint32_t w)
{
    return enc_uimad(0x78A4ull, urd, ura, imm32, urc, st, w);
}

Skl2Insn isa_encode_ushf_l_i(uint32_t urd, uint32_t ura, uint32_t sh, uint32_t urc, uint32_t st, uint32_t w)
{
    return mk(0x7899ull | B8(urd, 16) | B8(ura, 24) | (((uint64_t)(sh & 0x1Fu)) << 32u),
        0x08000600ull | B8(urc, 0) | C0(st, w));
}

Skl2Insn isa_encode_ushf_r_i(uint32_t urd, uint32_t sh, uint32_t urc, int32_t sgn, uint32_t st, uint32_t w)
{
    uint64_t hi = (sgn ? 0x08011400ull : 0x08011600ull) | B8(urc, 0) | C0(st, w);
    return mk(0x7899ull | B8(urd, 16) | (0xFFull << 24u) | (((uint64_t)(sh & 0x1Fu)) << 32u), hi);
}

Skl2Insn isa_encode_ulop3_r(uint32_t urd, uint32_t ura, uint32_t urb, uint32_t urc, uint32_t lut, uint32_t st,
    uint32_t w)
{
    return enc_ulop3(0x7292ull, urd, ura, urb & 0xFFu, urc, lut, st, w);
}

Skl2Insn isa_encode_ulop3_i(uint32_t urd, uint32_t ura, uint32_t imm32, uint32_t urc, uint32_t lut, uint32_t st,
    uint32_t w)
{
    return enc_ulop3(0x7892ull, urd, ura, imm32, urc, lut, st, w);
}

Skl2Insn isa_encode_uisetp_r(uint32_t upd, uint32_t ura, uint32_t urb, uint32_t cmp, int32_t is_u, uint32_t st,
    uint32_t w)
{
    return enc_uisetp(0x728Cull, upd, ura, urb & 0xFFu, cmp, is_u, st, w);
}

Skl2Insn isa_encode_uisetp_i(uint32_t upd, uint32_t ura, uint32_t imm32, uint32_t cmp, int32_t is_u, uint32_t st,
    uint32_t w)
{
    return enc_uisetp(0x788Cull, upd, ura, imm32, cmp, is_u, st, w);
}

Skl2Insn isa_encode_iadd3_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, int32_t na, int32_t nb, uint32_t p,
    int32_t n, uint32_t st, uint32_t w, uint32_t r)
{
    return enc_iadd3(0x210ull, rd, ra, rb & 0xFFu, rc, na, nb, p, n, st, w, r);
}

Skl2Insn isa_encode_iadd3_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t rc, int32_t na, uint32_t p, int32_t n,
    uint32_t st, uint32_t w, uint32_t r)
{
    return enc_iadd3(0x810ull, rd, ra, imm32, rc, na, 0, p, n, st, w, r);
}

Skl2Insn isa_encode_iadd64(uint32_t rd, uint32_t ra, uint32_t rb, int32_t na, int32_t nb, uint32_t st, uint32_t w)
{
    uint64_t lo = 0x7235ull | B8(rd, 16) | B8(ra, 24) | B8(rb, 32) | (nb ? (1ull << 63u) : 0ull);
    return mk(lo, 0x078E0200ull | (na ? (1ull << 8u) : 0ull) | C0(st, w));
}

Skl2Insn isa_encode_imad_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t rc, uint32_t st, uint32_t w, uint32_t r)
{
    return enc_imad(0x7824ull, rd, ra, imm32, rc, st, w, r);
}

Skl2Insn isa_encode_imad_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t st, uint32_t w, uint32_t r)
{
    return enc_imad(0x7224ull, rd, ra, rb & 0xFFu, rc, st, w, r);
}

Skl2Insn isa_encode_imad_wide_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t rc, uint32_t st, uint32_t w,
    uint32_t r)
{
    return enc_imad(0x7825ull, rd, ra, imm32, rc, st, w, r);
}

Skl2Insn isa_encode_imad_wide_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t st, uint32_t w,
    uint32_t r)
{
    return enc_imad(0x7225ull, rd, ra, rb & 0xFFu, rc, st, w, r);
}

Skl2Insn isa_encode_shf_r_u32_hi_i(uint32_t rd, uint32_t sh, uint32_t rc, uint32_t st, uint32_t w, int32_t sgn,
    uint32_t r)
{
    return enc_shf(0x7819ull, rd, 0xFFu, sh, sgn ? 0x00011400ull : 0x00011600ull, rc, st, w, r);
}

Skl2Insn isa_encode_shf_r_u32_hi_r(uint32_t rd, uint32_t rs, uint32_t rc, uint32_t st, uint32_t w, int32_t sgn,
    uint32_t r)
{
    return enc_shf(0x7219ull, rd, 0xFFu, rs & 0xFFu, sgn ? 0x00011400ull : 0x00011600ull, rc, st, w, r);
}

Skl2Insn isa_encode_shf_l_i(uint32_t rd, uint32_t ra, uint32_t sh, uint32_t rc, int32_t hi, uint32_t st, uint32_t w,
    uint32_t r)
{
    return enc_shf(0x7819ull, rd, ra, sh, hi ? 0x00010600ull : 0x00000600ull, rc, st, w, r);
}

Skl2Insn isa_encode_shf_l_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t st, uint32_t w, uint32_t r)
{
    return enc_shf(0x7219ull, rd, ra, rb & 0xFFu, 0x00000600ull, rc, st, w, r);
}

Skl2Insn isa_encode_lop3_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t rc, uint32_t lut, uint32_t pd,
    uint32_t st, uint32_t w, uint32_t r)
{
    return enc_lop3(0x7812ull, rd, ra, imm32, rc, lut, pd, st, w, r);
}

Skl2Insn isa_encode_lop3_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t lut, uint32_t pd, uint32_t st,
    uint32_t w, uint32_t r)
{
    return enc_lop3(0x7212ull, rd, ra, rb & 0xFFu, rc, lut, pd, st, w, r);
}

Skl2Insn isa_encode_prmt_i(uint32_t rd, uint32_t ra, uint32_t sel16, uint32_t rc, uint32_t st, uint32_t w, uint32_t r)
{
    uint64_t lo = 0x7816ull | B8(rd, 16) | B8(ra, 24) | (((uint64_t)(sel16 & 0xFFFFu)) << 32u);
    return mk(lo, B8(rc, 0) | CR(st, w, r));
}

Skl2Insn isa_encode_isetp_r(uint32_t pd, uint32_t ra, uint32_t rb, uint32_t cmp, int32_t is_u, uint32_t st, uint32_t w,
    uint32_t r)
{
    return enc_isetp(0x720Cull, pd, ra, rb & 0xFFu, cmp, is_u, st, w, r);
}

Skl2Insn isa_encode_isetp_i(uint32_t pd, uint32_t ra, uint32_t imm32, uint32_t cmp, int32_t is_u, uint32_t st,
    uint32_t w, uint32_t r)
{
    return enc_isetp(0x780Cull, pd, ra, imm32, cmp, is_u, st, w, r);
}

Skl2Insn isa_encode_fsetp_r(uint32_t pd, uint32_t ra, uint32_t rb, uint32_t cmp, uint32_t st, uint32_t w, uint32_t r)
{
    return enc_fsetp(0x720Bull, pd, ra, rb & 0xFFu, cmp, st, w, r);
}

Skl2Insn isa_encode_fsetp_i(uint32_t pd, uint32_t ra, double fval, uint32_t cmp, uint32_t st, uint32_t w, uint32_t r)
{
    return enc_fsetp(0x780Bull, pd, ra, isa_f32_bits(fval), cmp, st, w, r);
}

Skl2Insn isa_encode_sel_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t sp, int32_t neg_sp, uint32_t st,
    uint32_t w, uint32_t r)
{
    return enc_sel(0x7807ull, rd, ra, imm32, sp, neg_sp, st, w, r);
}

Skl2Insn isa_encode_sel_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t sp, int32_t neg_sp, uint32_t st, uint32_t w,
    uint32_t r)
{
    return enc_sel(0x7207ull, rd, ra, rb & 0xFFu, sp, neg_sp, st, w, r);
}

Skl2Insn isa_encode_i2fp_u32(uint32_t rd, uint32_t rb, uint32_t st, uint32_t w)
{
    return enc_rr(0x7245ull, 0x00201000ull, rd, rb, 7u, st, w);
}

Skl2Insn isa_encode_ffma_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t p, int32_t n, uint32_t st,
    uint32_t w, uint32_t reuse)
{
    return enc_ffma(0x223ull, rd, ra, rb & 0xFFu, rc, p, n, st, w, reuse);
}

Skl2Insn isa_encode_ffma_i(uint32_t rd, uint32_t ra, double fval, uint32_t rc, uint32_t p, int32_t n, uint32_t st,
    uint32_t w, uint32_t reuse)
{
    return enc_ffma(0x823ull, rd, ra, isa_f32_bits(fval), rc, p, n, st, w, reuse);
}

Skl2Insn isa_encode_fadd_r(uint32_t rd, uint32_t ra, uint32_t rb, int32_t na, int32_t nb, int32_t aa, uint32_t p,
    int32_t n, uint32_t st, uint32_t w, uint32_t r)
{
    uint64_t lo = 0x221ull | PRED(p, n) | B8(rd, 16) | B8(ra, 24) | B8(rb, 32) | (nb ? (1ull << 63u) : 0ull);
    uint64_t hi = (na ? (1ull << 8u) : 0ull) | (aa ? (1ull << 9u) : 0ull) | CR(st, w, r);
    return mk(lo, hi);
}

Skl2Insn isa_encode_fadd_i(uint32_t rd, uint32_t ra, double fval, int32_t aa, uint32_t p, int32_t n, uint32_t st,
    uint32_t w, uint32_t r)
{
    uint64_t lo = 0x421ull | PRED(p, n) | B8(rd, 16) | B8(ra, 24) | (((uint64_t)isa_f32_bits(fval)) << 32u);
    return mk(lo, (aa ? (1ull << 9u) : 0ull) | CR(st, w, r));
}

Skl2Insn isa_encode_fmul_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t p, int32_t n, uint32_t st, uint32_t w,
    uint32_t r)
{
    return enc_fmul(0x220ull, rd, ra, rb & 0xFFu, 0x00400000ull, p, n, st, w, r);
}

Skl2Insn isa_encode_fmul_i(uint32_t rd, uint32_t ra, double fval, uint32_t p, int32_t n, int32_t rz, uint32_t st,
    uint32_t w, uint32_t r)
{
    return enc_fmul(0x820ull, rd, ra, isa_f32_bits(fval), rz ? 0x0040C000ull : 0x00400000ull, p, n, st, w, r);
}

Skl2Insn isa_encode_fmnmx_r(uint32_t rd, uint32_t ra, uint32_t rb, int32_t is_max, int32_t aa, int32_t ab, uint32_t st,
    uint32_t w, uint32_t r)
{
    uint64_t lo = 0x7209ull | B8(rd, 16) | B8(ra, 24) | B8(rb, 32) | (ab ? (1ull << 62u) : 0ull);
    uint64_t hi = (is_max ? 0x07800000ull : 0x03800000ull) | (aa ? (1ull << 9u) : 0ull) | CR(st, w, r);
    return mk(lo, hi);
}

Skl2Insn isa_encode_mufu(uint32_t rd, uint32_t rb, uint32_t op, uint32_t wr, uint32_t st, uint32_t w)
{
    return enc_rr(0x7308ull, (uint64_t)op, rd, rb, wr, st, w);
}

Skl2Insn isa_encode_f2fp_bf16_pack(uint32_t rd, uint32_t rhi, uint32_t rlo, uint32_t st, uint32_t w, uint32_t r)
{
    return enc_f2fp(rd, rhi, rlo, 0x000010FFull, st, w, r);
}

Skl2Insn isa_encode_f2fp_e4m3_pack(uint32_t rd, uint32_t rhi, uint32_t rlo, uint32_t st, uint32_t w, uint32_t r)
{
    return enc_f2fp(rd, rhi, rlo, 0x048070FFull, st, w, r);
}

Skl2Insn isa_encode_f2fp_e2m1_pack(uint32_t rd, uint32_t rhi, uint32_t rlo, uint32_t st, uint32_t w, uint32_t r)
{
    return enc_f2fp(rd, rhi, rlo, 0x042070FFull, st, w, r);
}

Skl2Insn isa_encode_f2fp_e2m1_unpack(uint32_t rd, uint32_t rb, uint32_t st, uint32_t w, uint32_t r)
{
    return enc_f2fp(rd, 0xFFu, rb, 0x020402FFull, st, w, r);
}

Skl2Insn isa_encode_f2fp_e4m3_unpack(uint32_t rd, uint32_t rb, int32_t hi, uint32_t st, uint32_t w, uint32_t r)
{
    return enc_f2fp(rd, 0xFFu, rb, hi ? 0x030006FFull : 0x020006FFull, st, w, r);
}

Skl2Insn isa_encode_hadd2_f32_half(uint32_t rd, uint32_t rb, int32_t hi, uint32_t st, uint32_t w, uint32_t r)
{
    uint64_t lo = 0x7230ull | B8(rd, 16) | (0xFFull << 24u) | B8(rb, 32) | ((hi ? 0x30ull : 0x20ull) << 56u);
    return mk(lo, 0x00004100ull | CR(st, w, r));
}

Skl2Insn isa_encode_hmul2_bf16_i(uint32_t rd, uint32_t ra, uint32_t imm32, uint32_t st, uint32_t w, uint32_t r)
{
    return mk(0x7832ull | B8(rd, 16) | B8(ra, 24) | (((uint64_t)imm32) << 32u), 0x00200000ull | CR(st, w, r));
}

Skl2Insn isa_encode_hmul2_bf16_r(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t st, uint32_t w, uint32_t r)
{
    return mk(0x7232ull | B8(rd, 16) | B8(ra, 24) | B8(rb, 32), 0x00200000ull | CR(st, w, r));
}

Skl2Insn isa_encode_shfl_bfly(uint32_t rd, uint32_t ra, uint32_t lx, uint32_t cl, uint32_t wr, uint32_t st, uint32_t w)
{
    return enc_shfl(rd, ra, lx, cl, 0x3ull, wr, st, w);
}

Skl2Insn isa_encode_shfl_down(uint32_t rd, uint32_t ra, uint32_t d, uint32_t cl, uint32_t wr, uint32_t st, uint32_t w)
{
    return enc_shfl(rd, ra, d, cl, 0x2ull, wr, st, w);
}

Skl2Insn isa_encode_shfl_up(uint32_t rd, uint32_t ra, uint32_t d, uint32_t cl, uint32_t wr, uint32_t st, uint32_t w)
{
    return enc_shfl(rd, ra, d, cl, 0x1ull, wr, st, w);
}

Skl2Insn isa_encode_shfl_idx(uint32_t rd, uint32_t ra, uint32_t lr, uint32_t cl, uint32_t wr, uint32_t st, uint32_t w)
{
    uint64_t lo = 0x7589ull | B8(rd, 16) | B8(ra, 24) | B8(lr, 32) | (((uint64_t)(cl & 0x1Fu)) << 40u);
    return mk(lo, 0x000E0000ull | CTRL(st, wr, 7u, w));
}

Skl2Insn isa_encode_ldg(uint32_t rd, uint32_t raddr, uint32_t ur_desc, uint32_t wb, uint32_t cache, int32_t off,
    uint32_t p, int32_t n, uint32_t wr, uint32_t rd_bar, uint32_t st, uint32_t w)
{
    uint64_t lo = 0x981ull | PRED(p, n) | B8(rd, 16) | B8(raddr, 24) | B8(ur_desc, 32) | B24(off, 40);
    return mk(lo, (uint64_t)cache | (uint64_t)wb | CTRL(st, wr, rd_bar, w));
}

Skl2Insn isa_encode_ldg256(uint32_t rd_lo, uint32_t rd_hi, uint32_t raddr, uint32_t ur_desc, uint32_t pol, uint32_t p,
    int32_t n, uint32_t wr, uint32_t rd_bar, uint32_t st, uint32_t w)
{
    uint64_t lo = 0x97Eull | PRED(p, n) | B8(rd_lo, 16) | B8(raddr, 24) | B8(ur_desc, 32) | (0xFEull << 56u);
    return mk(lo, (uint64_t)pol | B8(rd_hi, 0) | CTRL(st, wr, rd_bar, w));
}

Skl2Insn isa_encode_stg(uint32_t raddr, uint32_t rval, uint32_t ur_desc, uint32_t wb, uint32_t cache, int32_t off,
    uint32_t p, int32_t n, uint32_t rd_bar, uint32_t st, uint32_t w)
{
    uint64_t lo = 0x986ull | PRED(p, n) | B8(raddr, 24) | B8(rval, 32) | B24(off, 40);
    return mk(lo, (uint64_t)cache | (uint64_t)wb | B8(ur_desc, 0) | CTRL(st, 7u, rd_bar, w));
}

Skl2Insn isa_encode_stg256(uint32_t raddr, uint32_t rval_lo, uint32_t rval_hi, uint32_t ur_desc, int32_t strong_sys,
    uint32_t p, int32_t n, uint32_t rd_bar, uint32_t st, uint32_t w)
{
    uint64_t lo = 0x97Full | PRED(p, n) | B8(rval_hi, 16) | B8(raddr, 24) | B8(rval_lo, 32) | (0xF8ull << 56u);
    uint64_t hi = (strong_sys ? 0x0F135800ull : 0x0F121800ull) | B8(ur_desc, 0) | CTRL(st, 7u, rd_bar, w);
    return mk(lo, hi);
}

Skl2Insn isa_encode_lds_w(uint32_t rd, uint32_t raddr, uint32_t ur_base, int32_t off, uint32_t wbits, uint32_t wr,
    uint32_t rd_bar, uint32_t st, uint32_t w)
{
    uint64_t lo = 0x7984ull | B8(rd, 16) | B8(raddr, 24) | B8(ur_base, 32) | B24(off, 40);
    return mk(lo, (uint64_t)wbits | CTRL(st, wr, rd_bar, w));
}

Skl2Insn isa_encode_sts(uint32_t raddr, uint32_t rval, int32_t off, uint32_t p, int32_t n, int32_t w128, int32_t w64,
    uint32_t ur_base, uint32_t rd_bar, uint32_t st, uint32_t w)
{
    uint64_t sz = 0x00000800ull;
    if (w128) {
        sz = 0x00000C00ull;
    } else if (w64) {
        sz = 0x00000A00ull;
    }
    uint64_t opc = ur_base != ISA_URZ ? 0x988ull : 0x388ull;
    uint64_t hi_u = ur_base != ISA_URZ ? (0x08000000ull | B8(ur_base, 0)) : 0ull;
    return mk(opc | PRED(p, n) | B8(raddr, 24) | B8(rval, 32) | B24(off, 40), hi_u | sz | CTRL(st, 7u, rd_bar, w));
}

Skl2Insn isa_encode_ldsm_x4(uint32_t rd, uint32_t ra, int32_t tr, int32_t off, uint32_t wr, uint32_t rb, uint32_t st,
    uint32_t w)
{
    return enc_ldsm(rd, ra, off, tr ? 0x00004200ull : 0x00000200ull, wr, rb, st, w);
}

Skl2Insn isa_encode_ldsm_x2(uint32_t rd, uint32_t ra, int32_t off, uint32_t wr, uint32_t rb, uint32_t st, uint32_t w)
{
    return enc_ldsm(rd, ra, off, 0x00000100ull, wr, rb, st, w);
}

Skl2Insn isa_encode_hmma_16816_f32_bf16(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, int32_t tf32, uint32_t st,
    uint32_t w)
{
    uint64_t hi = (tf32 ? 0x00081000ull : 0x00041800ull) | B8(rc, 0) | C0(st, w);
    return mk(0x723Cull | B8(rd, 16) | B8(ra, 24) | B8(rb, 32), hi);
}

Skl2Insn isa_encode_qmma_sf(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t rsa, uint32_t rsb,
    uint32_t ur_sel, int32_t e2m1_b, uint32_t st, uint32_t w)
{
    return enc_mma_sf(0x747Aull, e2m1_b ? 0x00208000ull : 0ull, rd, ra, rb, rc, rsa, rsb, ur_sel, st, w);
}

Skl2Insn isa_encode_omma_sf_mxf4(uint32_t rd, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t rsa, uint32_t rsb,
    uint32_t ur_sel, uint32_t st, uint32_t w)
{
    return enc_mma_sf(0x747Full, 0x00080000ull, rd, ra, rb, rc, rsa, rsb, ur_sel, st, w);
}

Skl2Insn isa_encode_ldgsts128(uint32_t rs, uint32_t rg, uint32_t ud, int32_t off, uint32_t p, int32_t n, uint32_t zp,
    uint32_t rb, uint32_t st, uint32_t w)
{
    return enc_ldgsts(0x08181800ull, rs, rg, ud, off, p, n, zp, rb, st, w);
}

Skl2Insn isa_encode_ldgsts32(uint32_t rs, uint32_t rg, uint32_t ud, int32_t off, uint32_t p, int32_t n, uint32_t zp,
    uint32_t rb, uint32_t st, uint32_t w)
{
    return enc_ldgsts(0x081A1000ull, rs, rg, ud, off, p, n, zp, rb, st, w);
}

Skl2Insn isa_encode_ldgdepbar(uint32_t wr, uint32_t st, uint32_t w)
{
    return mk(0x79AFull, CTRL(st, wr, 7u, w));
}

Skl2Insn isa_encode_depbar_le(uint32_t cnt, uint32_t st, uint32_t w)
{
    return mk(0x791Aull | (0x8000ull << 32u) | (((uint64_t)(cnt & 0x3Fu)) << 38u), C0(st, w));
}

Skl2Insn isa_encode_membar(uint32_t mode, uint32_t st, uint32_t w)
{
    return mk(0x7992ull, (uint64_t)mode | C0(st, w));
}

Skl2Insn isa_encode_errbar(uint32_t st, uint32_t w)
{
    return mk(0x79ABull, C0(st, w));
}

Skl2Insn isa_encode_cgaerrbar(uint32_t st, uint32_t w)
{
    return mk(0x75ABull, C0(st, w));
}

Skl2Insn isa_encode_ucgabar_arv(uint32_t st, uint32_t w)
{
    return mk(0x79C7ull, 0x08000000ull | C0(st, w));
}

Skl2Insn isa_encode_ucgabar_wait(uint32_t st, uint32_t w)
{
    return mk(0x7DC7ull, 0x08000000ull | C0(st, w));
}

Skl2Insn isa_encode_ld_generic_32(uint32_t rd, uint32_t raddr, uint32_t ur_desc, uint32_t wr, uint32_t rb, uint32_t st,
    uint32_t w)
{
    return mk(0x7980ull | B8(rd, 16) | B8(raddr, 24) | B8(ur_desc, 32), 0x0C101900ull | CTRL(st, wr, rb, w));
}

Skl2Insn isa_encode_cctl_ivall(uint32_t st, uint32_t w)
{
    return mk(0x00000000FF00798Full, 0x02000000ull | C0(st, w));
}

Skl2Insn isa_encode_atomg_u32(uint32_t rd, uint32_t raddr, uint32_t rval, uint32_t ur_desc, uint32_t op_bits,
    uint32_t p, int32_t n, uint32_t wr, uint32_t rd_bar, uint32_t st, uint32_t w)
{
    uint64_t lo = 0x9A8ull | PRED(p, n) | B8(rd, 16) | B8(raddr, 24) | B8(rval, 32) | (1ull << 63u);
    return mk(lo, (uint64_t)op_bits | B8(ur_desc, 0) | CTRL(st, wr, rd_bar, w));
}

Skl2Insn isa_encode_atomg_cas_u64(uint32_t rd, uint32_t raddr, uint32_t rcmp, uint32_t rval, int32_t off, uint32_t p,
    int32_t n, uint32_t wr, uint32_t rd_bar, uint32_t st, uint32_t w)
{
    uint64_t lo = 0x03A9ull | PRED(p, n) | B8(rd, 16) | B8(raddr, 24) | B8(rcmp, 32) | B16(off, 40);
    return mk(lo, 0x001EE500ull | B8(rval, 0) | CTRL(st, wr, rd_bar, w));
}

Skl2Insn isa_encode_atomg_fp_add(uint32_t rd, uint32_t raddr, uint32_t rval, uint32_t ur_desc, int32_t is_bf16x2,
    uint32_t p, int32_t n, uint32_t wr, uint32_t rd_bar, uint32_t st, uint32_t w)
{
    uint64_t lo = 0x9A3ull | PRED(p, n) | B8(rd, 16) | B8(raddr, 24) | B8(rval, 32) | (1ull << 63u);
    uint64_t hi = (is_bf16x2 ? 0x0C1EE700ull : 0x0C1EF300ull) | B8(ur_desc, 0) | CTRL(st, wr, rd_bar, w);
    return mk(lo, hi);
}

Skl2Insn isa_encode_redg_fp_add(uint32_t raddr, uint32_t rval, uint32_t ur_desc, int32_t is_bf16x2, uint32_t p,
    int32_t n, uint32_t rd_bar, uint32_t st, uint32_t w)
{
    uint64_t lo = 0x9A6ull | PRED(p, n) | B8(raddr, 24) | B8(rval, 32);
    uint64_t hi = (is_bf16x2 ? 0x0C12E700ull : 0x0C12F300ull) | B8(ur_desc, 0) | CTRL(st, 7u, rd_bar, w);
    return mk(lo, hi);
}

Skl2Insn isa_encode_utmaldg_2d(uint32_t ur_sm4, uint32_t ur_tmap2, uint32_t p, int32_t n, uint32_t rd_bar, uint32_t st,
    uint32_t w)
{
    return mk(0x5B4ull | PRED(p, n) | B8(ur_tmap2, 24) | B8(ur_sm4, 32), 0x08008000ull | CTRL(st, 7u, rd_bar, w));
}

Skl2Insn isa_encode_syncs_exch64(uint32_t ur_mb, uint32_t ur_val2, uint32_t rd_bar, uint32_t st, uint32_t w)
{
    uint64_t lo = 0x75B2ull | (0xFFull << 16u) | B8(ur_mb, 24) | B8(ur_val2, 32);
    return mk(lo, 0x08000100ull | CTRL(st, 7u, rd_bar, w));
}

Skl2Insn isa_encode_syncs_arrive_tx(uint32_t ur_mb, uint32_t r_tx, uint32_t p, int32_t n, uint32_t rd_bar, uint32_t st,
    uint32_t w)
{
    uint64_t lo = 0x9A7ull | PRED(p, n) | (0xFFull << 16u) | (0xFFull << 24u) | B8(r_tx, 32);
    return mk(lo, 0x08000000ull | B8(ur_mb, 0) | CTRL(st, 7u, rd_bar, w));
}

Skl2Insn isa_encode_syncs_trywait(uint32_t pd, uint32_t ur_mb, uint32_t r_par31, uint32_t wr, uint32_t rd_bar,
    uint32_t st, uint32_t w)
{
    uint64_t lo = 0x75A7ull | B8(pd & 7u, 16) | (0xFFull << 24u) | B8(r_par31, 32);
    return mk(lo, 0x08001100ull | B8(ur_mb, 0) | CTRL(st, wr, rd_bar, w));
}

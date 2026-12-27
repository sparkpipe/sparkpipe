#include "sklc_isa_sm121.h"

#define B8(v, s) (((uint64_t)((v) & 0xFFu)) << (s))
#define B16(v, s) (((uint64_t)((uint32_t)(v) & 0xFFFFu)) << (s))
#define B24(v, s) (((uint64_t)((uint32_t)(v) & 0xFFFFFFu)) << (s))
#define PRED(p, n) (pred_bits((p), (n)) << 12u)
#define CTRL(st, wr, rd, w) isa_ctrl_bits((st), 0, (wr), (rd), (w), 0u)
#define CR(st, w, r) isa_ctrl_bits((st), 0, 7u, 7u, (w), (r))
#define C0(st, w) CR((st), (w), 0u)

#define HU(i) ((uint32_t)a_[(i)])
#define HI(i) ((int32_t)a_[(i)])
#define HS(i) ((int64_t)a_[(i)])
#define U_(i) ((uint32_t)in->u[(i)])
#define I_(i) ((int32_t)in->u[(i)])
#define S_(i) ((int64_t)in->u[(i)])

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

uint64_t isa_ctrl_pack(const uint32_t *c_)
{
    uint32_t stall = (uint32_t)c_[0];
    int32_t yield_flag = (int32_t)c_[1];
    uint32_t wr = (uint32_t)c_[2];
    uint32_t rd = (uint32_t)c_[3];
    uint32_t wait = (uint32_t)c_[4];
    uint32_t reuse = (uint32_t)c_[5];
    if (stall == 0u || stall > 11u) {
        yield_flag = 1;
    }
    return (((uint64_t)(stall & 0xFu)) << 41u) | (((uint64_t)(yield_flag ? 0u : 1u)) << 45u)
        | (((uint64_t)(wr & 0x7u)) << 46u) | (((uint64_t)(rd & 0x7u)) << 49u)
        | (((uint64_t)(wait & 0x3Fu)) << 52u) | (((uint64_t)(reuse & 0xFu)) << 58u);
}

static Skl2Insn isa_hlp_sr(const uint64_t *a_)
{
    return mk(a_[0] | B8(HU(1), 16), B8(HU(2), 8) | CTRL(HU(4), HU(3), 7u, HU(5)));
}

static Skl2Insn isa_hlp_mov(const uint64_t *a_)
{
    return mk(a_[0] | PRED(HU(4), HI(5)) | B8(HU(2), 16) | (a_[3] << 32u), a_[1] | C0(HU(6), HU(7)));
}

static Skl2Insn isa_hlp_rr(const uint64_t *a_)
{
    return mk(a_[0] | B8(HU(2), 16) | B8(HU(3), 32), a_[1] | CTRL(HU(5), HU(4), 7u, HU(6)));
}

static Skl2Insn isa_hlp_iadd(const uint64_t *a_)
{
    uint64_t lo = a_[0] | PRED(HU(7), HI(8)) | B8(HU(1), 16) | B8(HU(2), 24) | (a_[3] << 32u) | (HI(6)
        ? (1ull << 63u) : 0ull);
    uint64_t hi = 0x07FFE000ull | B8(HU(4), 0) | (HI(5) ? (1ull << 8u) : 0ull) | isa_ctrl_bits(HU(9), 0, 7u,
        7u, HU(10), HU(11));
    return mk(lo, hi);
}

static Skl2Insn isa_hlp_imad(const uint64_t *a_)
{
    return mk(a_[0] | B8(HU(1), 16) | B8(HU(2), 24) | (a_[3] << 32u), 0x078E0000ull | B8(HU(4), 0)
        | isa_ctrl_bits(HU(5), 0, 7u, 7u, HU(6), HU(7)));
}

static Skl2Insn isa_hlp_shf(const uint64_t *a_)
{
    return mk(a_[0] | B8(HU(1), 16) | B8(HU(2), 24) | (a_[3] << 32u), a_[4] | B8(HU(5), 0)
        | isa_ctrl_bits(HU(6), 0, 7u, 7u, HU(7), HU(8)));
}

static Skl2Insn isa_hlp_lop(const uint64_t *a_)
{
    uint64_t hi = 0x07800000ull | (((uint64_t)(HU(6) & 0x7u)) << 17u) | B8(HU(5), 8) | B8(HU(4), 0)
        | isa_ctrl_bits(HU(7), 0, 7u, 7u, HU(8), HU(9));
    return mk(a_[0] | B8(HU(1), 16) | B8(HU(2), 24) | (a_[3] << 32u), hi);
}

static Skl2Insn isa_hlp_isetp(const uint64_t *a_)
{
    uint64_t hi = 0x03F00070ull | (((uint64_t)(HU(1) & 0x7u)) << 17u) | (((uint64_t)(HU(4) & 0x7u)) << 12u)
        | ((HI(5) ? 0ull : 1ull) << 9u) | isa_ctrl_bits(HU(6), 0, 7u, 7u, HU(7), HU(8));
    return mk(a_[0] | B8(HU(2), 24) | (a_[3] << 32u), hi);
}

static Skl2Insn isa_hlp_fsetp(const uint64_t *a_)
{
    uint64_t hi = 0x03F00000ull | (((uint64_t)(HU(1) & 0x7u)) << 17u) | (((uint64_t)(HU(4) & 0xFu)) << 12u)
        | CR(HU(5), HU(6), HU(7));
    return mk(a_[0] | B8(HU(2), 24) | (a_[3] << 32u), hi);
}

static Skl2Insn isa_hlp_sel(const uint64_t *a_)
{
    uint64_t hi = (((uint64_t)(HI(5) ? 1u : 0u)) << 26u) | (((uint64_t)(HU(4) & 0x7u)) << 23u) | CR(HU(6),
        HU(7), HU(8));
    return mk(a_[0] | B8(HU(1), 16) | B8(HU(2), 24) | (a_[3] << 32u), hi);
}

static Skl2Insn isa_hlp_ffma(const uint64_t *a_)
{
    return mk(a_[0] | PRED(HU(5), HI(6)) | B8(HU(1), 16) | B8(HU(2), 24) | (a_[3] << 32u), B8(HU(4), 0)
        | CR(HU(7), HU(8), HU(9)));
}

static Skl2Insn isa_hlp_fmul(const uint64_t *a_)
{
    return mk(a_[0] | PRED(HU(5), HI(6)) | B8(HU(1), 16) | B8(HU(2), 24) | (a_[3] << 32u), a_[4] | CR(HU(7),
        HU(8), HU(9)));
}

static Skl2Insn isa_hlp_fpack(const uint64_t *a_)
{
    return mk(0x723Eull | B8(HU(0), 16) | B8(HU(1), 24) | B8(HU(2), 32), a_[3] | CR(HU(4), HU(5), HU(6)));
}

static Skl2Insn isa_hlp_shfl(const uint64_t *a_)
{
    uint64_t lo = 0x7F89ull | B8(HU(0), 16) | B8(HU(1), 24) | (((uint64_t)(HU(3) & 0x1Fu)) << 40u)
        | (((uint64_t)(HU(2) & 0x1Fu)) << 53u) | (a_[4] << 58u);
    return mk(lo, 0x000E0000ull | CTRL(HU(6), HU(5), 7u, HU(7)));
}

static Skl2Insn isa_hlp_ldsm(const uint64_t *a_)
{
    return mk(0x783Bull | B8(HU(0), 16) | B8(HU(1), 24) | B24(HI(2), 40), a_[3] | CTRL(HU(6), HU(4), HU(5),
        HU(7)));
}

static Skl2Insn isa_hlp_qmma(const uint64_t *a_)
{
    uint64_t lo = a_[0] | B8(HU(2), 16) | B8(HU(3), 24) | B8(HU(4), 32) | B8(HU(6), 40) | B8(HU(7), 52)
        | (((uint64_t)(HU(8) & 0x7u)) << 60u);
    uint64_t hi = a_[1] | (((uint64_t)((HU(8) >> 3u) & 0x1Fu)) << 9u) | B8(HU(5), 0) | C0(HU(9), HU(10));
    return mk(lo, hi);
}

static Skl2Insn isa_hlp_async(const uint64_t *a_)
{
    if (HI(4) < -0x800 || HI(4) > 0x7FF) { abort();
    } return mk(0x0FAEull | PRED(HU(5), HI(6)) | B8(HU(1), 16) | B8(HU(2), 24)
        | (((uint64_t)((uint32_t)HI(4) & 0xFFFu)) << 32u), a_[0] | (((uint64_t)(HU(7) & 7u)) << 23u)
        | B8(HU(3), 0) | CTRL(HU(9), 7u, HU(8), HU(10)));
}

static Skl2Insn isa_hlp_uadd(const uint64_t *a_)
{
    uint64_t fwd[12] = { a_[0], a_[1], a_[2], a_[3], a_[4], a_[5], a_[6], a_[7], a_[8], a_[9], a_[10], 0u };
    Skl2Insn r = isa_hlp_iadd(fwd);
    r.hi ^= (0x07FFE000ull ^ 0x0FFFE000ull);
    return r;
}

static Skl2Insn isa_hlp_umad(const uint64_t *a_)
{
    return mk(a_[0] | B8(HU(1), 16) | B8(HU(2), 24) | (a_[3] << 32u), 0x0F8E0200ull | B8(HU(4), 0) | C0(HU(5),
        HU(6)));
}

static Skl2Insn isa_hlp_ulop(const uint64_t *a_)
{
    return mk(a_[0] | B8(HU(1), 16) | B8(HU(2), 24) | (a_[3] << 32u), 0x0F8E0000ull | B8(HU(5), 8) | B8(HU(4),
        0) | C0(HU(6), HU(7)));
}

static Skl2Insn isa_hlp_usetp(const uint64_t *a_)
{
    uint64_t hi = 0x0BF00070ull | (((uint64_t)(HU(1) & 0x7u)) << 17u) | (((uint64_t)(HU(4) & 0x7u)) << 12u)
        | ((HI(5) ? 0ull : 1ull) << 9u) | C0(HU(6), HU(7));
    return mk(a_[0] | B8(HU(2), 24) | (a_[3] << 32u), hi);
}

#define enc_s2(a0, a1, a2, a3, a4, a5) isa_hlp_sr((const uint64_t[]){ (a0), (a1), (a2), (a3), (a4), (a5) })
#define enc_mov(a0, a1, a2, a3, a4, a5, a6, a7) \
    isa_hlp_mov((const uint64_t[]){ (a0), (a1), (a2), (a3), \
        (a4), (uint64_t)(int32_t)(a5), (a6), (a7) })
#define enc_rr(a0, a1, a2, a3, a4, a5, a6) \
    isa_hlp_rr((const uint64_t[]){ (a0), (a1), (a2), \
        (a3), (a4), (a5), (a6) })
#define enc_iadd3(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11) \
    isa_hlp_iadd((const uint64_t[]){ (a0), (a1), (a2), (a3), (a4), (uint64_t)(int32_t)(a5), \
        (uint64_t)(int32_t)(a6), (a7), (uint64_t)(int32_t)(a8), (a9), (a10), (a11) })
#define enc_imad(a0, a1, a2, a3, a4, a5, a6, a7) \
    isa_hlp_imad((const uint64_t[]){ (a0), (a1), (a2), (a3), \
        (a4), (a5), (a6), (a7) })
#define enc_shf(a0, a1, a2, a3, a4, a5, a6, a7, a8) \
    isa_hlp_shf((const uint64_t[]){ (a0), (a1), (a2), (a3), \
        (a4), (a5), (a6), (a7), (a8) })
#define enc_lop3(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9) \
    isa_hlp_lop((const uint64_t[]){ (a0), (a1), (a2), (a3), (a4), \
        (a5), (a6), (a7), (a8), (a9) })
#define enc_isetp(a0, a1, a2, a3, a4, a5, a6, a7, a8) \
    isa_hlp_isetp((const uint64_t[]){ (a0), (a1), (a2), (a3), \
        (a4), (uint64_t)(int32_t)(a5), (a6), (a7), (a8) })
#define enc_fsetp(a0, a1, a2, a3, a4, a5, a6, a7) \
    isa_hlp_fsetp((const uint64_t[]){ (a0), (a1), (a2), (a3), \
        (a4), (a5), (a6), (a7) })
#define enc_sel(a0, a1, a2, a3, a4, a5, a6, a7, a8) \
    isa_hlp_sel((const uint64_t[]){ (a0), (a1), (a2), (a3), \
        (a4), (uint64_t)(int32_t)(a5), (a6), (a7), (a8) })
#define enc_ffma(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9) \
    isa_hlp_ffma((const uint64_t[]){ (a0), (a1), (a2), (a3), (a4), \
        (a5), (uint64_t)(int32_t)(a6), (a7), (a8), (a9) })
#define enc_fmul(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9) \
    isa_hlp_fmul((const uint64_t[]){ (a0), (a1), (a2), (a3), (a4), \
        (a5), (uint64_t)(int32_t)(a6), (a7), (a8), (a9) })
#define enc_f2fp(a0, a1, a2, a3, a4, a5, a6) \
    isa_hlp_fpack((const uint64_t[]){ (a0), (a1), (a2), \
        (a3), (a4), (a5), (a6) })
#define enc_shfl(a0, a1, a2, a3, a4, a5, a6, a7) \
    isa_hlp_shfl((const uint64_t[]){ (a0), (a1), (a2), (a3), \
        (a4), (a5), (a6), (a7) })
#define enc_ldsm(a0, a1, a2, a3, a4, a5, a6, a7) \
    isa_hlp_ldsm((const uint64_t[]){ (a0), (a1), (uint64_t)(int32_t)(a2), (a3), \
        (a4), (a5), (a6), (a7) })
#define enc_mma_sf(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10) \
    isa_hlp_qmma((const uint64_t[]){ (a0), (a1), (a2), (a3), (a4), \
        (a5), (a6), (a7), (a8), (a9), (a10) })
#define enc_ldgsts(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10) \
    isa_hlp_async((const uint64_t[]){ (a0), (a1), (a2), (a3), (uint64_t)(int32_t)(a4), \
        (a5), (uint64_t)(int32_t)(a6), (a7), (a8), (a9), (a10) })
#define enc_uiadd3(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10) \
    isa_hlp_uadd((const uint64_t[]){ (a0), (a1), (a2), (a3), (a4), \
        (uint64_t)(int32_t)(a5), (uint64_t)(int32_t)(a6), (a7), (uint64_t)(int32_t)(a8), (a9), (a10) })
#define enc_uimad(a0, a1, a2, a3, a4, a5, a6) \
    isa_hlp_umad((const uint64_t[]){ (a0), (a1), (a2), \
        (a3), (a4), (a5), (a6) })
#define enc_ulop3(a0, a1, a2, a3, a4, a5, a6, a7) \
    isa_hlp_ulop((const uint64_t[]){ (a0), (a1), (a2), (a3), \
        (a4), (a5), (a6), (a7) })
#define enc_uisetp(a0, a1, a2, a3, a4, a5, a6, a7) \
    isa_hlp_usetp((const uint64_t[]){ (a0), (a1), (a2), (a3), \
        (a4), (uint64_t)(int32_t)(a5), (a6), (a7) })

static Skl2Insn isa_op_alpha(const SklcIsaArgs *in)
{
    return mk(0x7918ull, isa_ctrl_bits(U_(0), I_(1), 7u, 7u, U_(2), 0u));
}

static Skl2Insn isa_op_bravo(const SklcIsaArgs *in)
{
    return mk(0x94Dull | PRED(U_(0), I_(1)), 0x03800000ull | isa_ctrl_bits(U_(2), I_(3), 7u, 7u, U_(4), 0u));
}

static Skl2Insn isa_op_charlie(const SklcIsaArgs *in)
{
    uint64_t o = (uint64_t)(S_(0) >> 2);
    uint64_t lo = 0x947ull | PRED(U_(1), I_(2)) | ((o & 0xFFull) << 16u) | (((o >> 8u) & 0x3FFFFFFFull) << 34u);
    uint64_t hi = 0x03800000ull | ((o >> 38u) & 0x3FFFFull) | isa_ctrl_bits(U_(3), I_(4), 7u, 7u, U_(5), 0u);
    return mk(lo, hi);
}

static Skl2Insn isa_op_delta(const SklcIsaArgs *in)
{
    uint64_t o = (uint64_t)(S_(0) >> 2);
    uint64_t lo = 0x7547ull | ((o & 0xFFull) << 16u) | (pred_bits(U_(1), I_(2)) << 24u) | (1ull << 32u)
        | (((o >> 8u) & 0x3FFFFFFFull) << 34u);
    uint64_t hi = 0x0B800000ull | ((o >> 38u) & 0x3FFFFull) | isa_ctrl_bits(U_(3), I_(4), 7u, 7u, U_(5), 0u);
    return mk(lo, hi);
}

static Skl2Insn isa_op_echo(const SklcIsaArgs *in)
{
    return mk(0x7B1Dull | (((uint64_t)(U_(0) & 0xFu)) << 24u), isa_ctrl_bits(U_(1), 1, 7u, 7u, U_(2), 0u));
}

static Skl2Insn isa_op_foxtrot(const SklcIsaArgs *in)
{
    return mk(0x7948ull, 0x03800000ull | C0(U_(0), U_(1)));
}

static Skl2Insn isa_op_golf(const SklcIsaArgs *in)
{
    uint64_t lo = 0x7945ull | (((uint64_t)(U_(1) & 0xFu)) << 16u) | (((uint64_t)S_(0) & 0xFFFFFFFFull) << 32u);
    return mk(lo, 0x03800200ull | C0(U_(2), U_(3)));
}

static Skl2Insn isa_op_hotel(const SklcIsaArgs *in)
{
    return mk(0x7941ull | (((uint64_t)(U_(0) & 0xFu)) << 16u), 0x03800200ull | C0(U_(1), U_(2)));
}

static Skl2Insn isa_op_india(const SklcIsaArgs *in)
{
    return mk(0x782Eull, C0(U_(0), U_(1)));
}

static Skl2Insn isa_op_juliet(const SklcIsaArgs *in)
{
    return mk(0x782Dull, C0(U_(0), U_(1)));
}

static Skl2Insn isa_op_kilo(const SklcIsaArgs *in)
{
    return enc_s2(0x7919ull, U_(0), U_(1), U_(2), U_(3), U_(4));
}

static Skl2Insn isa_op_lima(const SklcIsaArgs *in)
{
    return enc_s2(0x79C3ull, U_(0), U_(1), U_(2), U_(3), U_(4));
}

static Skl2Insn isa_fn_alpha(const SklcIsaArgs *in)
{
    uint64_t lo = 0x7B82ull | B8(U_(0), 16) | B8(U_(1), 24) | (((uint64_t)(U_(2) & 0xFFFCu)) << 38u);
    return mk(lo, (U_(3) == 64u ? 0x0A00ull : 0x0800ull) | CTRL(U_(6), U_(4), U_(5), U_(7)));
}

static Skl2Insn isa_fn_bravo(const SklcIsaArgs *in)
{
    uint64_t sz = 0x0800ull;
    if (U_(2) == 128u) { sz = 0x0C00ull;
    } else if (U_(2) == 64u) { sz = 0x0A00ull;
    } uint64_t eo = ((((uint64_t)(U_(1) >> 3u)) & 0xFFFFull) << 1u) | ((uint64_t)((U_(1) >> 2u) & 1u));
    return mk(0x77ACull | B8(U_(0), 16) | (0xFFull << 24u) | (eo << 39u), 0x08000000ull | sz | CTRL(U_(4),
        U_(3), 7u, U_(5)));
}

static Skl2Insn isa_fn_charlie(const SklcIsaArgs *in)
{
    return enc_mov(0x202ull, 0xF00ull, U_(0), U_(1) & 0xFFu, U_(2), I_(3), U_(4), U_(5));
}

static Skl2Insn isa_fn_delta(const SklcIsaArgs *in)
{
    return enc_mov(0x802ull, 0xF00ull, U_(0), U_(1), U_(2), I_(3), U_(4), U_(5));
}

static Skl2Insn isa_fn_echo(const SklcIsaArgs *in)
{
    return enc_mov(0xC02ull, 0x08000F00ull, U_(0), U_(1) & 0xFFu, U_(2), I_(3), U_(4), U_(5));
}

static Skl2Insn isa_fn_foxtrot(const SklcIsaArgs *in)
{
    return mk(0x7805ull | B8(U_(0), 16), B8(U_(1), 8) | C0(U_(2), U_(3)));
}

static Skl2Insn isa_fn_golf(const SklcIsaArgs *in)
{
    uint64_t hi = 0x000E0100ull | (((uint64_t)(I_(2) ? 1u : 0u)) << 26u)
        | (((uint64_t)(U_(1) & 0x7u)) << 23u) | C0(U_(3), U_(4));
    return mk(0x7806ull | B8(U_(0), 16), hi);
}

static Skl2Insn isa_fn_hotel(const SklcIsaArgs *in)
{
    return enc_rr(0x7309ull, 0ull, U_(0), U_(1), U_(2), U_(3), U_(4));
}

static Skl2Insn isa_fn_india(const SklcIsaArgs *in)
{
    return enc_rr(0x7301ull, 0ull, U_(0), U_(1), U_(2), U_(3), U_(4));
}

static Skl2Insn isa_fn_juliet(const SklcIsaArgs *in)
{
    return enc_rr(0x7300ull, 0x000E0400ull, U_(0), U_(1), U_(2), U_(3), U_(4));
}

static Skl2Insn isa_fn_kilo(const SklcIsaArgs *in)
{
    return mk(0x795Dull | (((uint64_t)U_(0)) << 32u), 0x03800000ull | C0(U_(1), U_(2)));
}

static Skl2Insn isa_fn_lima(const SklcIsaArgs *in)
{
    return mk(0x7882ull | B8(U_(0), 16) | (((uint64_t)U_(1)) << 32u), C0(U_(2), U_(3)));
}

static Skl2Insn isa_em_alpha(const SklcIsaArgs *in)
{
    return mk(0x7C82ull | B8(U_(0), 16) | B8(U_(1), 32), 0x08000000ull | C0(U_(2), U_(3)));
}

static Skl2Insn isa_em_bravo(const SklcIsaArgs *in)
{
    return mk(0x2CAull | PRED(U_(2), I_(3)) | B8(U_(0), 16) | B8(U_(1), 24), 0x000E0000ull | C0(U_(4), U_(5)));
}

static Skl2Insn isa_em_charlie(const SklcIsaArgs *in)
{
    return mk(0x7291ull | B8(U_(0), 16) | B8(U_(1), 24) | B8(U_(2), 32), 0x0F8E00FFull
        | (((uint64_t)(U_(3) & 0x1Fu)) << 11u) | C0(U_(4), U_(5)));
}

static Skl2Insn isa_em_delta(const SklcIsaArgs *in)
{
    return enc_uiadd3(0x290ull, U_(0), U_(1), U_(2) & 0xFFu, U_(3), I_(4), I_(5), U_(6), I_(7), U_(8), U_(9));
}

static Skl2Insn isa_em_echo(const SklcIsaArgs *in)
{
    return enc_uiadd3(0x890ull, U_(0), U_(1), U_(2), U_(3), I_(4), 0, U_(5), I_(6), U_(7), U_(8));
}

static Skl2Insn isa_em_foxtrot(const SklcIsaArgs *in)
{
    return enc_uimad(0x72A4ull, U_(0), U_(1), U_(2) & 0xFFu, U_(3), U_(4), U_(5));
}

static Skl2Insn isa_em_golf(const SklcIsaArgs *in)
{
    return enc_uimad(0x78A4ull, U_(0), U_(1), U_(2), U_(3), U_(4), U_(5));
}

static Skl2Insn isa_em_hotel(const SklcIsaArgs *in)
{
    return mk(0x7899ull | B8(U_(0), 16) | B8(U_(1), 24) | (((uint64_t)(U_(2) & 0x1Fu)) << 32u), 0x08000600ull
        | B8(U_(3), 0) | C0(U_(4), U_(5)));
}

static Skl2Insn isa_em_india(const SklcIsaArgs *in)
{
    uint64_t hi = (I_(3) ? 0x08011400ull : 0x08011600ull) | B8(U_(2), 0) | C0(U_(4), U_(5));
    return mk(0x7899ull | B8(U_(0), 16) | (0xFFull << 24u) | (((uint64_t)(U_(1) & 0x1Fu)) << 32u), hi);
}

static Skl2Insn isa_em_juliet(const SklcIsaArgs *in)
{
    return enc_ulop3(0x7292ull, U_(0), U_(1), U_(2) & 0xFFu, U_(3), U_(4), U_(5), U_(6));
}

static Skl2Insn isa_em_kilo(const SklcIsaArgs *in)
{
    return enc_ulop3(0x7892ull, U_(0), U_(1), U_(2), U_(3), U_(4), U_(5), U_(6));
}

static Skl2Insn isa_em_lima(const SklcIsaArgs *in)
{
    return enc_uisetp(0x728Cull, U_(0), U_(1), U_(2) & 0xFFu, U_(3), I_(4), U_(5), U_(6));
}

static Skl2Insn isa_gn_alpha(const SklcIsaArgs *in)
{
    return enc_uisetp(0x788Cull, U_(0), U_(1), U_(2), U_(3), I_(4), U_(5), U_(6));
}

static Skl2Insn isa_gn_bravo(const SklcIsaArgs *in)
{
    return enc_iadd3(0x210ull, U_(0), U_(1), U_(2) & 0xFFu, U_(3), I_(4), I_(5), U_(6), I_(7), U_(8), U_(9),
        U_(10));
}

static Skl2Insn isa_gn_charlie(const SklcIsaArgs *in)
{
    return enc_iadd3(0x810ull, U_(0), U_(1), U_(2), U_(3), I_(4), 0, U_(5), I_(6), U_(7), U_(8), U_(9));
}

static Skl2Insn isa_gn_delta(const SklcIsaArgs *in)
{
    uint64_t lo = 0x7235ull | B8(U_(0), 16) | B8(U_(1), 24) | B8(U_(2), 32) | (I_(4) ? (1ull << 63u) : 0ull);
    return mk(lo, 0x078E0200ull | (I_(3) ? (1ull << 8u) : 0ull) | C0(U_(5), U_(6)));
}

static Skl2Insn isa_gn_echo(const SklcIsaArgs *in)
{
    return enc_imad(0x7824ull, U_(0), U_(1), U_(2), U_(3), U_(4), U_(5), U_(6));
}

static Skl2Insn isa_gn_foxtrot(const SklcIsaArgs *in)
{
    return enc_imad(0x7224ull, U_(0), U_(1), U_(2) & 0xFFu, U_(3), U_(4), U_(5), U_(6));
}

static Skl2Insn isa_gn_golf(const SklcIsaArgs *in)
{
    return enc_imad(0x7825ull, U_(0), U_(1), U_(2), U_(3), U_(4), U_(5), U_(6));
}

static Skl2Insn isa_gn_hotel(const SklcIsaArgs *in)
{
    return enc_imad(0x7225ull, U_(0), U_(1), U_(2) & 0xFFu, U_(3), U_(4), U_(5), U_(6));
}

static Skl2Insn isa_gn_india(const SklcIsaArgs *in)
{
    return enc_shf(0x7819ull, U_(0), 0xFFu, U_(1), I_(5) ? 0x00011400ull : 0x00011600ull, U_(2), U_(3), U_(4),
        U_(6));
}

static Skl2Insn isa_gn_juliet(const SklcIsaArgs *in)
{
    return enc_shf(0x7219ull, U_(0), 0xFFu, U_(1) & 0xFFu, I_(5) ? 0x00011400ull : 0x00011600ull, U_(2), U_(3),
        U_(4), U_(6));
}

static Skl2Insn isa_gn_kilo(const SklcIsaArgs *in)
{
    return enc_shf(0x7819ull, U_(0), U_(1), U_(2), I_(4) ? 0x00010600ull : 0x00000600ull, U_(3), U_(5), U_(6),
        U_(7));
}

static Skl2Insn isa_gn_lima(const SklcIsaArgs *in)
{
    return enc_shf(0x7219ull, U_(0), U_(1), U_(2) & 0xFFu, 0x00000600ull, U_(3), U_(4), U_(5), U_(6));
}

static Skl2Insn isa_mk_alpha(const SklcIsaArgs *in)
{
    return enc_lop3(0x7812ull, U_(0), U_(1), U_(2), U_(3), U_(4), U_(5), U_(6), U_(7), U_(8));
}

static Skl2Insn isa_mk_bravo(const SklcIsaArgs *in)
{
    return enc_lop3(0x7212ull, U_(0), U_(1), U_(2) & 0xFFu, U_(3), U_(4), U_(5), U_(6), U_(7), U_(8));
}

#include "sklc_isa_sm121_mem.h"

typedef Skl2Insn (*SklcIsaFn)(const SklcIsaArgs *);
static const SklcIsaFn kIsaFns[] = {
    isa_op_alpha, isa_op_bravo, isa_op_charlie, isa_op_delta, isa_op_echo, isa_op_foxtrot,
    isa_op_golf, isa_op_hotel, isa_op_india, isa_op_juliet, isa_op_kilo, isa_op_lima,
    isa_fn_alpha, isa_fn_bravo, isa_fn_charlie, isa_fn_delta, isa_fn_echo, isa_fn_foxtrot,
    isa_fn_golf, isa_fn_hotel, isa_fn_india, isa_fn_juliet, isa_fn_kilo, isa_fn_lima,
    isa_em_alpha, isa_em_bravo, isa_em_charlie, isa_em_delta, isa_em_echo, isa_em_foxtrot,
    isa_em_golf, isa_em_hotel, isa_em_india, isa_em_juliet, isa_em_kilo, isa_em_lima,
    isa_gn_alpha, isa_gn_bravo, isa_gn_charlie, isa_gn_delta, isa_gn_echo, isa_gn_foxtrot,
    isa_gn_golf, isa_gn_hotel, isa_gn_india, isa_gn_juliet, isa_gn_kilo, isa_gn_lima,
    isa_mk_alpha, isa_mk_bravo, isa_mk_charlie, isa_mk_delta, isa_mk_echo, isa_mk_foxtrot,
    isa_mk_golf, isa_mk_hotel, isa_mk_india, isa_mk_juliet, isa_mk_kilo, isa_mk_lima,
    isa_ix_alpha, isa_ix_bravo, isa_ix_charlie, isa_ix_delta, isa_ix_echo, isa_ix_foxtrot,
    isa_ix_golf, isa_ix_hotel, isa_ix_india, isa_ix_juliet, isa_ix_kilo, isa_ix_lima,
    isa_kx_alpha, isa_kx_bravo, isa_kx_charlie, isa_kx_delta, isa_kx_echo, isa_kx_foxtrot,
    isa_kx_golf, isa_kx_hotel, isa_kx_india, isa_kx_juliet, isa_kx_kilo, isa_kx_lima,
    isa_rx_alpha, isa_rx_bravo, isa_rx_charlie, isa_rx_delta, isa_rx_echo, isa_rx_foxtrot,
    isa_rx_golf, isa_rx_hotel, isa_rx_india, isa_rx_juliet, isa_rx_kilo, isa_rx_lima,
    isa_tx_alpha, isa_tx_bravo, isa_tx_charlie, isa_tx_delta, isa_tx_echo, isa_tx_foxtrot,
    isa_tx_golf, isa_tx_hotel, isa_tx_india, isa_tx_juliet, isa_tx_kilo, isa_tx_lima
};

Skl2Insn sklc_isa_emit(uint32_t op, const SklcIsaArgs *in)
{
    return kIsaFns[op](in);
}

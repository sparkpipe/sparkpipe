#include "sklc_isa_sm121.h"

#define BM(v, m, s) (((uint64_t)((uint32_t)(v) & (m))) << (s))
#define B1(v, s) BM(v, 1u, s)
#define B2(v, s) BM(v, 3u, s)
#define B3(v, s) BM(v, 7u, s)
#define B4(v, s) BM(v, 0xFu, s)
#define B8(v, s) (((uint64_t)((v) & 0xFFu)) << (s))
#define B32(v, s) (((uint64_t)(uint32_t)(v)) << (s))
#define B16(v, s) (((uint64_t)((uint32_t)(v) & 0xFFFFu)) << (s))
#define B24(v, s) (((uint64_t)((uint32_t)(v) & 0xFFFFFFu)) << (s))
#define OA16(o) B8((o)->a, 16)
#define OB24(o) B8((o)->b, 24)
#define OB32(o) B8((o)->b, 32)
#define OC32(o) B8((o)->c, 32)
#define OIM32(o) B32((o)->imm, 32)
#define MI0(c, lo, hi) mk_insn((lo), (hi) | (c)->c0)
#define MIR(c, lo, hi) mk_insn((lo), (hi) | (c)->cr)
#define MIW(c, lo, hi) mk_insn((lo), (hi) | (c)->cwr)
#define MIRD(c, lo, hi) mk_insn((lo), (hi) | (c)->crd)
#define OC0(o) B8((o)->c, 0)
#define OD0(o) B8((o)->d, 0)
static uint64_t ab_lo(uint64_t base, sk_copp o)
{
    return base | OA16(o) | OB24(o);
}

typedef struct {
    const CodeOp *o;
    int64_t delta;
    uint32_t st, w;
    uint64_t c0, cr, cwr, crw, crd, pr;
} IsaCtx;
typedef const IsaCtx *sk_cisactx_p;

static uint64_t flag_u64(int32_t cond, uint64_t val)
{
    return cond ? val : 0ull;
}

static uint64_t pick_u64(int32_t cond, uint64_t tv, uint64_t fv)
{
    return cond ? tv : fv;
}

static uint64_t pred_bits(uint32_t pred, int32_t neg)
{
    return (flag_u64(neg, 1ull) << 3u) | SK_U64(pred & 0x7u);
}

static Skl2Insn mk_insn(uint64_t lo, uint64_t hi)
{
    Skl2Insn r = { lo, hi };
    return r;
}

uint32_t isa_f32_bits(double value)
{
    float f = (float)value;
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof bits);
    return bits;
}

static uint64_t pack_ctrl(uint32_t st, int32_t yf, uint32_t wr, uint32_t rd, uint32_t w)
{
    if (!st || st > 11u)
        yf = 1;
    return B4(st, 41u) | (pick_u64(yf, 0ull, 1ull) << 45u) | B3(wr, 46u)
        | B3(rd, 49u) | BM(w, 0x3Fu, 52u);
}

static Skl2Insn enc_nop_default(sk_cisactx_p c)
{
    return mk_insn(0x7918ull, pack_ctrl(c->st, 1, 7u, 7u, c->w));
}

static Skl2Insn enc_bra_disp(int64_t delta, uint32_t pred, int32_t neg, uint64_t c0)
{
    uint64_t u = SK_U64(delta >> 2), dlo = ((u & 0xFFull) << 16u) | (((u >> 8u) & 0x3FFFFFFFull) << 34u),
        dhi = (u >> 38u) & 0x3FFFFull;
    if (pred >= 8u)
        return mk_insn(0x7547ull | dlo | ((pred_bits(pred - 8u, neg) << 24u) | (1ull << 32u)), 0x0B800000ull | dhi
            | c0);
    return mk_insn(0x947ull | (pred_bits(pred, neg) << 12u) | dlo, 0x03800000ull | dhi | c0);
}

Skl2Insn isa_nop_pad(void)
{
    return mk_insn(0x7918ull, pack_ctrl(0u, 1, 7u, 7u, 0u));
}

Skl2Insn isa_bra_self(void)
{
    return enc_bra_disp(-16, ISA_PT, 0, pack_ctrl(0u, 0, 7u, 7u, 0u));
}


static Skl2Insn enc_grp_ctrl(sk_cisactx_p c)
{
    uint64_t c0_ = c->c0;
    sk_copp o = c->o;
    switch (o->kind) {
    case OP_NOP:
        return mk_insn(0x7918ull, pack_ctrl(c->st, o->yield_flag, 7u, 7u, c->w));
    case OP_EXIT:
        return mk_insn(0x94Dull | c->pr, 0x03800000ull | c0_);
    case OP_BAR_SYNC:
        return mk_insn(0x7B1Dull | B4(o->a, 24u), pack_ctrl(c->st, 1, 7u, 7u, c->w));
    case OP_BRA:
        return enc_bra_disp(c->delta, o->pred, o->pred_neg, c0_);
    case OP_WARPSYNC_ALL:
        return mk_insn(0x7948ull, 0x03800000ull | c0_);
    case OP_BSSY:
        return mk_insn(0x7945ull | B4(o->a, 16u)
            | B32(c->delta, 32), 0x03800200ull | c0_);
    case OP_BSYNC:
        return mk_insn(0x7941ull | B4(o->a, 16u), 0x03800200ull | c0_);
    case OP_ACQBULK:
        return mk_insn(0x782Eull, c0_);
    case OP_PREEXIT:
        return mk_insn(0x782Dull, c0_);
    default:
        return enc_nop_default(c);
    }
}

static Skl2Insn enc_grp_bar(sk_cisactx_p c)
{
    uint64_t c0_ = c->c0;
    sk_copp o = c->o;
    switch (o->kind) {
    case OP_NANOSLEEP:
        return mk_insn(0x795Dull | OIM32(o), 0x03800000ull | c0_);
    case OP_LDGDEPBAR:
        return mk_insn(0x79AFull, pack_ctrl(c->st, 0, 0u, 7u, c->w));
    case OP_DEPBAR_LE:
        return mk_insn(0x791Aull | (0x8000ull << 32u) | BM(o->a, 0x3Fu, 38u), c0_);
    case OP_MEMBAR:
        return mk_insn(0x7992ull, (uint64_t)o->a | c0_);
    case OP_ERRBAR:
        return mk_insn(0x79ABull, c0_);
    case OP_CGAERRBAR:
        return mk_insn(0x75ABull, c0_);
    case OP_UCGABAR_ARV:
        return mk_insn(0x79C7ull, 0x08000000ull | c0_);
    case OP_UCGABAR_WAIT:
        return mk_insn(0x7DC7ull, 0x08000000ull | c0_);
    case OP_CCTL_IVALL:
        return mk_insn(0x00000000FF00798Full, 0x02000000ull | c0_);
    default:
        return enc_nop_default(c);
    }
}

static Skl2Insn enc_grp_sys(sk_cisactx_p c)
{
    uint64_t c0_ = c->c0;
    sk_copp o = c->o;
    switch (o->kind) {
    case OP_CS2R_GT:
        return mk_insn(0x7805ull | OA16(o), B8(o->b, 8) | c0_);
    case OP_S2R:
        return MIW(c, (0x7919ull | OA16(o)), (B8(o->b, 8)));
    case OP_S2UR:
        return MIW(c, (0x79C3ull | OA16(o)), (B8(o->b, 8)));
    case OP_VOTE_ANY:
        return mk_insn(0x7806ull | OA16(o), 0x000E0100ull | B3(o->b, 23u) | c0_);
    case OP_LDC:
        return mk_insn(0x7B82ull | OA16(o) | B8(o->d, 24) | (SK_U64(o->b & 0xFFFCu) << 38u),
            pick_u64(o->c == 64u, 0x0A00ull, 0x0800ull) | c->crw);
    case OP_LDCU: {
        uint64_t sz = o->c == 128u ? 0x0C00ull : (o->c == 64u ? 0x0A00ull : 0x0800ull),
            eo = ((SK_U64(o->b >> 3u) & 0xFFFFull) << 1u) | (SK_U64((o->b >> 2u) & 1u));
        return MIW(c, (0x77ACull | OA16(o) | (0xFFull << 24u) | (eo << 39u)), (0x08000000ull | sz));
    }
    case OP_MOV_R:
        return mk_insn(0x202ull | c->pr | OA16(o) | OB32(o), 0xF00ull | c0_);
    case OP_MOV_I:
        return mk_insn(0x802ull | c->pr | OA16(o) | OIM32(o), 0xF00ull | c0_);
    case OP_MOV_U:
        return mk_insn(0xC02ull | c->pr | OA16(o) | OB32(o), 0x08000F00ull | c0_);
    default:
        return enc_nop_default(c);
    }
}

static Skl2Insn enc_grp_unary(sk_cisactx_p c)
{
    uint64_t cwr_ = c->cwr, c0_ = c->c0;
    sk_copp o = c->o;
    switch (o->kind) {
    case OP_POPC:
        return mk_insn(0x7309ull | OA16(o) | OB32(o), cwr_);
    case OP_BREV:
        return mk_insn(0x7301ull | OA16(o) | OB32(o), cwr_);
    case OP_FLO_U32_SH:
        return mk_insn(0x7300ull | OA16(o) | OB32(o), 0x000E0400ull | cwr_);
    case OP_I2FP_U32:
        return mk_insn(0x7245ull | OA16(o) | OB32(o), 0x00201000ull | c0_);
    case OP_MUFU:
        return mk_insn(0x7308ull | OA16(o) | OB32(o), (uint64_t)o->c | cwr_);
    case OP_UMOV_I:
        return mk_insn(0x7882ull | OA16(o) | OIM32(o), c0_);
    case OP_UMOV_R:
        return mk_insn(0x7C82ull | OA16(o) | OB32(o), 0x08000000ull | c0_);
    case OP_R2UR:
        return mk_insn(ab_lo(0x2CAull | c->pr, o), 0x000E0000ull | c0_);
    case OP_ULEA_SHL:
        return mk_insn(ab_lo(0x7291ull, o) | OC32(o),
            0x0F8E00FFull | (SK_U64(o->d & 0x1Fu) << 11u) | c0_);
    default:
        return enc_nop_default(c);
    }
}

static Skl2Insn enc_uiadd3_op(sk_cisactx_p c, int32_t is_imm)
{
    sk_copp o = c->o;
    uint32_t up = o->pred >= 8u ? (o->pred - 8u) : ISA_PT;
    int32_t un = o->pred >= 8u ? o->pred_neg : 0;
    uint64_t opc = pick_u64(is_imm, 0x890ull, 0x290ull), op2 = is_imm ? (uint64_t)o->imm : SK_U64(o->c & 0xFFu);
    uint32_t urc = is_imm ? o->c : o->d;
    uint64_t nb = is_imm ? 0ull : flag_u64(o->flags & 2, 1ull << 63u),
        lo = opc | (pred_bits(up, un) << 12u) | OA16(o) | OB24(o) | (op2 << 32u) | nb,
        hi = 0x0FFFE000ull | B8(urc, 0) | flag_u64(o->flags & 1, 1ull << 8u) | c->c0;
    return mk_insn(lo, hi);
}

static Skl2Insn enc_uisetp_op(sk_cisactx_p c, uint64_t opc, uint64_t op2, uint32_t cmp)
{
    sk_copp o = c->o;
    uint64_t hi = 0x0BF00070ull | B3(o->a, 17u)
        | B3(cmp, 12u) | (pick_u64(o->flags, 0ull, 1ull) << 9u) | c->c0;
    return mk_insn(opc | OB24(o) | (op2 << 32u), hi);
}

static Skl2Insn enc_grp_ualu(sk_cisactx_p c)
{
    uint64_t c0_ = c->c0;
    sk_copp o = c->o;
    switch (o->kind) {
    case OP_UIADD3_R:
        return enc_uiadd3_op(c, 0);
    case OP_UIADD3_I:
        return enc_uiadd3_op(c, 1);
    case OP_UIMAD_R:
        return mk_insn(ab_lo(0x72A4ull, o) | OC32(o), 0x0F8E0200ull | OD0(o) | c0_);
    case OP_UIMAD_I:
        return mk_insn(ab_lo(0x78A4ull, o) | OIM32(o),
            0x0F8E0200ull | OC0(o) | c0_);
    case OP_USHF_L_I:
        return mk_insn(ab_lo(0x7899ull, o) | (SK_U64(o->imm & 0x1Fu) << 32u),
            0x08000600ull | OC0(o) | c0_);
    case OP_USHF_R_I:
        return mk_insn(0x7899ull | OA16(o) | (0xFFull << 24u) | (SK_U64(o->b & 0x1Fu) << 32u),
            pick_u64(o->flags, 0x08011400ull, 0x08011600ull) | OC0(o) | c0_);
    case OP_ULOP3_R:
        return mk_insn(ab_lo(0x7292ull, o) | OC32(o),
            0x0F8E0000ull | B8(o->e, 8) | OD0(o) | c0_);
    case OP_ULOP3_I:
        return mk_insn(ab_lo(0x7892ull, o) | OIM32(o),
            0x0F8E0000ull | B8(o->d, 8) | OC0(o) | c0_);
    case OP_UISETP_R:
        return enc_uisetp_op(c, 0x728Cull, o->c & 0xFFu, o->d);
    case OP_UISETP_I:
        return enc_uisetp_op(c, 0x788Cull, o->imm, o->c);
    default:
        return enc_nop_default(c);
    }
}

static Skl2Insn enc_iadd3_op(sk_cisactx_p c, int32_t is_imm)
{
    sk_copp o = c->o;
    uint64_t opc = pick_u64(is_imm, 0x810ull, 0x210ull), op2 = is_imm ? (uint64_t)o->imm : SK_U64(o->c & 0xFFu);
    uint32_t rc = is_imm ? o->c : o->d;
    uint64_t nb = is_imm ? 0ull : flag_u64(o->flags & 2, 1ull << 63u),
        lo = opc | c->pr | OA16(o) | OB24(o) | (op2 << 32u) | nb,
        hi = 0x07FFE000ull | B8(rc, 0) | flag_u64(o->flags & 1, 1ull << 8u) | c->cr;
    return mk_insn(lo, hi);
}

static Skl2Insn enc_grp_ialu(sk_cisactx_p c)
{
    uint64_t cr_ = c->cr;
    sk_copp o = c->o;
    switch (o->kind) {
    case OP_IADD3_R:
        return enc_iadd3_op(c, 0);
    case OP_IADD3_I:
        return enc_iadd3_op(c, 1);
    case OP_IADD64:
        return MI0(c, ab_lo(0x7235ull, o) | OC32(o) | flag_u64(o->flags & 2, 1ull << 63u), 0x078E0200ull
            | flag_u64(o->flags & 1, 1ull << 8u));
    case OP_IMAD_I:
        return mk_insn(ab_lo(0x7824ull, o) | OIM32(o),
            0x078E0000ull | OC0(o) | cr_);
    case OP_IMAD_R:
        return mk_insn(ab_lo(0x7224ull, o) | OC32(o),
            0x078E0000ull | OD0(o) | cr_);
    case OP_IMAD_WIDE_I:
        return mk_insn(ab_lo(0x7825ull, o) | OIM32(o),
            0x078E0000ull | OC0(o) | cr_);
    case OP_IMAD_WIDE_R:
        return mk_insn(ab_lo(0x7225ull, o) | OC32(o),
            0x078E0000ull | OD0(o) | cr_);
    default:
        return enc_nop_default(c);
    }
}

static Skl2Insn enc_shfl_mode(sk_cisactx_p c, uint32_t clamp, uint64_t mode)
{
    sk_copp o = c->o;
    uint64_t lo = ab_lo(0x7F89ull, o) | (SK_U64(clamp & 0x1Fu) << 40u)
        | (SK_U64(o->c & 0x1Fu) << 53u) | (mode << 58u);
    return MIW(c, lo, 0x000E0000ull);
}

static Skl2Insn enc_grp_shf_bit(sk_cisactx_p c)
{
    uint64_t cr_ = c->cr;
    sk_copp o = c->o;
    switch (o->kind) {
    case OP_SHF_R_I:
        return mk_insn(0x7819ull | OA16(o) | (0xFFull << 24u) | B32(o->b, 32),
            pick_u64(o->flags, 0x00011400ull, 0x00011600ull) | OC0(o) | cr_);
    case OP_SHF_R_R:
        return mk_insn(0x7219ull | OA16(o) | (0xFFull << 24u) | OB32(o),
            pick_u64(o->flags, 0x00011400ull, 0x00011600ull) | OC0(o) | cr_);
    case OP_SHF_L_I:
        return mk_insn(ab_lo(0x7819ull, o) | OIM32(o),
            pick_u64(o->flags, 0x00010600ull, 0x00000600ull) | OC0(o) | cr_);
    case OP_SHF_L_R:
        return mk_insn(ab_lo(0x7219ull, o) | OC32(o),
            0x00000600ull | OD0(o) | cr_);
    case OP_LOP3_I:
        return mk_insn(ab_lo(0x7812ull, o) | OIM32(o),
            0x07800000ull | (7ull << 17u) | B8(o->d, 8) | OC0(o) | cr_);
    case OP_LOP3_R:
        return mk_insn(ab_lo(0x7212ull, o) | OC32(o),
            0x07800000ull | (7ull << 17u) | B8(o->e, 8) | OD0(o) | cr_);
    case OP_PRMT_I:
        return mk_insn(ab_lo(0x7816ull, o) | (SK_U64(o->imm & 0xFFFFu) << 32u),
            OC0(o) | cr_);
    default:
        return enc_nop_default(c);
    }
}

static Skl2Insn enc_grp_iset_shfl(sk_cisactx_p c)
{
    uint64_t cr_ = c->cr;
    sk_copp o = c->o;
    switch (o->kind) {
    case OP_ISETP_R:
        return mk_insn(0x720Cull | OB24(o) | OC32(o), 0x03F00070ull
            | B3(o->a, 17u) | B3(o->d, 12u)
            | (pick_u64(o->flags, 0ull, 1ull) << 9u) | cr_);
    case OP_ISETP_I:
        return mk_insn(0x780Cull | OB24(o) | OIM32(o), 0x03F00070ull
            | B3(o->a, 17u) | B3(o->c, 12u)
            | (pick_u64(o->flags, 0ull, 1ull) << 9u) | cr_);
    case OP_SEL_I:
        return mk_insn(ab_lo(0x7807ull, o) | OIM32(o),
            flag_u64(o->flags, 1ull << 26u) | B3(o->c, 23u) | cr_);
    case OP_SEL_R:
        return mk_insn(ab_lo(0x7207ull, o) | OC32(o),
            flag_u64(o->flags, 1ull << 26u) | B3(o->d, 23u) | cr_);
    case OP_SHFL_BFLY:
        return enc_shfl_mode(c, 0x1Fu, 0x3ull);
    case OP_SHFL_DOWN:
        return enc_shfl_mode(c, 0x1Fu, 0x2ull);
    case OP_SHFL_UP:
        return enc_shfl_mode(c, 0x00u, 0x1ull);
    case OP_SHFL_IDX:
        return MIW(c, (ab_lo(0x7589ull, o) | OC32(o) | (0x1Full << 40u)), 0x000E0000ull);
    default:
        return enc_nop_default(c);
    }
}

static Skl2Insn enc_fsetp_op(sk_cisactx_p c, uint64_t opc, uint64_t op2, uint32_t cmp)
{
    sk_copp o = c->o;
    uint64_t hi = 0x03F00000ull | B3(o->a, 17u)
        | B4(cmp, 12u) | c->cr;
    return mk_insn(opc | OB24(o) | (op2 << 32u), hi);
}

static Skl2Insn enc_grp_falu(sk_cisactx_p c)
{
    uint64_t cr_ = c->cr, pr_ = c->pr;
    sk_copp o = c->o;
    uint64_t fb = (uint64_t)isa_f32_bits(o->fval);
    switch (o->kind) {
    case OP_FSETP_R:
        return enc_fsetp_op(c, 0x720Bull, o->c & 0xFFu, o->d);
    case OP_FSETP_I:
        return enc_fsetp_op(c, 0x780Bull, fb, o->c);
    case OP_FFMA_R:
        return mk_insn(ab_lo(0x223ull | pr_, o) | OC32(o), OD0(o) | cr_);
    case OP_FFMA_I:
        return mk_insn(ab_lo(0x823ull | pr_, o) | (fb << 32u), OC0(o) | cr_);
    case OP_FADD_R:
        return mk_insn(ab_lo(0x221ull | pr_, o) | OC32(o)
            | flag_u64(o->flags & 2, 1ull << 63u),
            flag_u64(o->flags & 1, 1ull << 8u) | flag_u64(o->flags & 4, 1ull << 9u) | cr_);
    case OP_FADD_I:
        return mk_insn(ab_lo(0x421ull | pr_, o) | (fb << 32u),
            flag_u64(o->flags & 4, 1ull << 9u) | cr_);
    case OP_FMUL_R:
        return mk_insn(ab_lo(0x220ull | pr_, o) | OC32(o), 0x00400000ull | cr_);
    case OP_FMUL_I:
        return mk_insn(ab_lo(0x820ull | pr_, o) | (fb << 32u),
            pick_u64(o->flags, 0x0040C000ull, 0x00400000ull) | cr_);
    case OP_FMNMX_R:
        return mk_insn(ab_lo(0x7209ull, o) | OC32(o)
            | flag_u64(o->flags & 4, 1ull << 62u),
            pick_u64(o->flags & 1, 0x07800000ull, 0x03800000ull) | flag_u64(o->flags & 2, 1ull << 9u) | cr_);
    default:
        return enc_nop_default(c);
    }
}

static Skl2Insn enc_f2fp_op(uint32_t rd, uint32_t ra, uint32_t rb, uint64_t hi, uint64_t cr)
{
    return mk_insn(0x723Eull | B8(rd, 16) | B8(ra, 24) | B8(rb, 32), hi | cr);
}

static Skl2Insn enc_mma_sf_op(sk_cisactx_p c, uint64_t opc, uint64_t hi_base)
{
    sk_copp o = c->o;
    uint64_t lo = opc | OA16(o) | OB24(o) | OC32(o) | B8(o->e, 40) | B8(o->f, 52)
        | B3(o->imm, 60u);
    uint64_t hi = hi_base | ((SK_U64((o->imm >> 3u) & 0x1Fu)) << 9u) | OD0(o) | c->c0;
    return mk_insn(lo, hi);
}

static Skl2Insn enc_grp_half_mma(sk_cisactx_p c)
{
    uint64_t cr_ = c->cr;
    sk_copp o = c->o;
    switch (o->kind) {
    case OP_F2FP_BF16_PACK:
        return enc_f2fp_op(o->a, o->b, o->c, 0x000010FFull, cr_);
    case OP_F2FP_E4M3_PACK:
        return enc_f2fp_op(o->a, o->b, o->c, 0x048070FFull, cr_);
    case OP_F2FP_E2M1_PACK:
        return enc_f2fp_op(o->a, o->b, o->c, 0x042070FFull, cr_);
    case OP_F2FP_E2M1_UNPACK:
        return enc_f2fp_op(o->a, 0xFFu, o->b, 0x020402FFull, cr_);
    case OP_F2FP_E4M3_UNPACK:
        return enc_f2fp_op(o->a, 0xFFu, o->b, pick_u64(o->flags, 0x030006FFull, 0x020006FFull), cr_);
    case OP_HADD2_F32_HALF:
        return mk_insn(0x7230ull | OA16(o) | (0xFFull << 24u) | OB32(o)
            | (pick_u64(o->flags, 0x30ull, 0x20ull) << 56u), 0x00004100ull | cr_);
    case OP_HMUL2_BF16_I:
        return mk_insn(ab_lo(0x7832ull, o) | OIM32(o),
            0x00200000ull | cr_);
    case OP_HMUL2_BF16_R:
        return mk_insn(ab_lo(0x7232ull, o) | OC32(o), 0x00200000ull | cr_);
    case OP_HMMA:
        return MI0(c, ab_lo(0x723Cull, o) | OC32(o), pick_u64(o->flags, 0x00081000ull, 0x00041800ull) | OD0(o));
    case OP_QMMA_SF:
        return enc_mma_sf_op(c, 0x747Aull, flag_u64(o->flags, 0x00208000ull));
    case OP_OMMA_SF:
        return enc_mma_sf_op(c, 0x747Full, 0x00080000ull);
    default:
        return enc_nop_default(c);
    }
}

static Skl2Insn enc_sts_op(sk_cisactx_p c)
{
    sk_copp o = c->o;
    uint64_t sz = 0x00000800ull;
    if (o->flags == 2)
        sz = 0x00000C00ull;
    else if (o->flags == 1)
        sz = 0x00000A00ull;
    uint64_t opc = pick_u64(o->c != ISA_URZ, 0x988ull, 0x388ull),
        hi_u = flag_u64(o->c != ISA_URZ, 0x08000000ull | OC0(o));
    return MIRD(c, (opc | c->pr | B8(o->a, 24) | OB32(o) | B24(o->offset, 40)), (hi_u | sz));
}

static Skl2Insn enc_ldgsts_op(sk_cisactx_p c, uint64_t hi_base)
{
    sk_copp o = c->o;
    if (o->offset < -0x800 || o->offset > 0x7FF)
        abort();
    uint64_t lo = ab_lo(0x0FAEull | c->pr, o)
        | ((SK_U64((uint32_t)o->offset & 0xFFFu)) << 32u);
    return MIRD(c, lo, (hi_base | B3(o->d, 23u) | OC0(o)));
}

static Skl2Insn enc_ldsm_op(sk_cisactx_p c, uint64_t hi_mode)
{
    sk_copp o = c->o;
    return mk_insn((ab_lo(0x783Bull, o) | B24(o->offset, 40)), hi_mode | c->crw);
}

static Skl2Insn enc_grp_mem(sk_cisactx_p c)
{
    uint64_t pr_ = c->pr, crw_ = c->crw;
    sk_copp o = c->o;
    switch (o->kind) {
    case OP_LDG:
        return mk_insn(ab_lo(0x981ull | pr_, o) | OC32(o) | B24(o->offset, 40),
            (uint64_t)o->e | (uint64_t)o->d | crw_);
    case OP_LDG256:
        return mk_insn(0x97Eull | pr_ | OA16(o) | B8(o->c, 24) | B8(o->d, 32) | (0xFEull << 56u),
            (uint64_t)o->e | B8(o->b, 0) | crw_);
    case OP_STG:
        return MIRD(c, (0x986ull | pr_ | B8(o->a, 24) | OB32(o) | B24(o->offset, 40)), ((uint64_t)o->e | (uint64_t)o->d
            | OC0(o)));
    case OP_STG256:
        return MIRD(c, (0x97Full | pr_ | B8(o->c, 16) | B8(o->a, 24) | OB32(o) | (0xF8ull << 56u)), (pick_u64(o->flags,
            0x0F135800ull, 0x0F121800ull) | OD0(o)));
    case OP_LDS_W:
        return mk_insn(ab_lo(0x7984ull, o) | OC32(o) | B24(o->offset, 40),
            (uint64_t)o->d | crw_);
    case OP_STS:
        return enc_sts_op(c);
    case OP_LDSM_X4:
        return enc_ldsm_op(c, pick_u64(o->flags, 0x00004200ull, 0x00000200ull));
    case OP_LDSM_X2:
        return enc_ldsm_op(c, 0x00000100ull);
    case OP_LDGSTS128:
        return enc_ldgsts_op(c, 0x08181800ull);
    case OP_LDGSTS32:
        return enc_ldgsts_op(c, 0x081A1000ull);
    case OP_LD_GEN32:
        return mk_insn(ab_lo(0x7980ull, o) | OC32(o), 0x0C101900ull | crw_);
    default:
        return enc_nop_default(c);
    }
}

static Skl2Insn enc_grp_atom_sync(sk_cisactx_p c)
{
    uint64_t crw_ = c->crw, crd_ = c->crd, pr_ = c->pr;
    sk_copp o = c->o;
    switch (o->kind) {
    case OP_ATOMG_U32:
        return mk_insn(ab_lo(0x9A8ull | pr_, o) | OC32(o) | (1ull << 63u),
            (uint64_t)o->e | OD0(o) | crw_);
    case OP_ATOMG_CAS_U64:
        return mk_insn(ab_lo(0x03A9ull | pr_, o) | OC32(o) | B16(o->offset, 40),
            0x001EE500ull | OD0(o) | crw_);
    case OP_ATOMG_FP:
        return mk_insn(ab_lo(0x9A3ull | pr_, o) | OC32(o) | (1ull << 63u),
            pick_u64((int32_t)o->e, 0x0C1EE700ull, 0x0C1EF300ull) | OD0(o) | crw_);
    case OP_REDG_FP:
        return mk_insn(0x9A6ull | pr_ | B8(o->a, 24) | OB32(o),
            pick_u64((int32_t)o->e, 0x0C12E700ull, 0x0C12F300ull) | OC0(o) | crd_);
    case OP_UTMALDG_2D:
        return mk_insn(0x5B4ull | pr_ | OB24(o) | B8(o->a, 32), 0x08008000ull | crd_);
    case OP_SYNCS_EXCH64:
        return mk_insn(0x75B2ull | (0xFFull << 16u) | B8(o->a, 24) | OB32(o), 0x08000100ull | crd_);
    case OP_SYNCS_ARRIVE_TX:
        return mk_insn(0x9A7ull | pr_ | (0xFFull << 16u) | (0xFFull << 24u) | OB32(o),
            0x08000000ull | B8(o->a, 0) | crd_);
    case OP_SYNCS_TRYWAIT:
        return mk_insn(0x75A7ull | B8(o->a & 7u, 16) | (0xFFull << 24u) | OB32(o),
            0x08001100ull | OC0(o) | crw_);
    default:
        return enc_nop_default(c);
    }
}

typedef Skl2Insn (*IsaGrpFn)(sk_cisactx_p );

static sk_cu8 kGrp[OP_SYNCS_TRYWAIT + 1] = {
    [OP_NOP] = 1, [OP_EXIT] = 1, [OP_BAR_SYNC] = 1, [OP_BRA] = 1, [OP_WARPSYNC_ALL] = 1,
    [OP_BSSY] = 1, [OP_BSYNC] = 1, [OP_ACQBULK] = 1, [OP_PREEXIT] = 1,
    [OP_NANOSLEEP] = 2, [OP_LDGDEPBAR] = 2, [OP_DEPBAR_LE] = 2, [OP_MEMBAR] = 2,
    [OP_ERRBAR] = 2, [OP_CGAERRBAR] = 2, [OP_UCGABAR_ARV] = 2, [OP_UCGABAR_WAIT] = 2, [OP_CCTL_IVALL] = 2,
    [OP_CS2R_GT] = 3, [OP_S2R] = 3, [OP_S2UR] = 3, [OP_VOTE_ANY] = 3, [OP_LDC] = 3, [OP_LDCU] = 3,
    [OP_MOV_R] = 3, [OP_MOV_I] = 3, [OP_MOV_U] = 3,
    [OP_POPC] = 4, [OP_BREV] = 4, [OP_FLO_U32_SH] = 4, [OP_I2FP_U32] = 4, [OP_MUFU] = 4,
    [OP_UMOV_I] = 4, [OP_UMOV_R] = 4, [OP_R2UR] = 4, [OP_ULEA_SHL] = 4,
    [OP_UIADD3_R] = 5, [OP_UIADD3_I] = 5, [OP_UIMAD_R] = 5, [OP_UIMAD_I] = 5,
    [OP_USHF_L_I] = 5, [OP_USHF_R_I] = 5, [OP_ULOP3_R] = 5, [OP_ULOP3_I] = 5,
    [OP_UISETP_R] = 5, [OP_UISETP_I] = 5,
    [OP_IADD3_R] = 6, [OP_IADD3_I] = 6, [OP_IADD64] = 6, [OP_IMAD_I] = 6, [OP_IMAD_R] = 6,
    [OP_IMAD_WIDE_I] = 6, [OP_IMAD_WIDE_R] = 6,
    [OP_SHF_R_I] = 7, [OP_SHF_R_R] = 7, [OP_SHF_L_I] = 7, [OP_SHF_L_R] = 7,
    [OP_LOP3_I] = 7, [OP_LOP3_R] = 7, [OP_PRMT_I] = 7,
    [OP_ISETP_R] = 8, [OP_ISETP_I] = 8, [OP_SEL_I] = 8, [OP_SEL_R] = 8,
    [OP_SHFL_BFLY] = 8, [OP_SHFL_DOWN] = 8, [OP_SHFL_UP] = 8, [OP_SHFL_IDX] = 8,
    [OP_FSETP_R] = 9, [OP_FSETP_I] = 9, [OP_FFMA_R] = 9, [OP_FFMA_I] = 9,
    [OP_FADD_R] = 9, [OP_FADD_I] = 9, [OP_FMUL_R] = 9, [OP_FMUL_I] = 9, [OP_FMNMX_R] = 9,
    [OP_F2FP_BF16_PACK] = 10, [OP_F2FP_E4M3_PACK] = 10, [OP_F2FP_E2M1_PACK] = 10,
    [OP_F2FP_E2M1_UNPACK] = 10, [OP_F2FP_E4M3_UNPACK] = 10, [OP_HADD2_F32_HALF] = 10,
    [OP_HMUL2_BF16_I] = 10, [OP_HMUL2_BF16_R] = 10, [OP_HMMA] = 10, [OP_QMMA_SF] = 10, [OP_OMMA_SF] = 10,
    [OP_LDG] = 11, [OP_LDG256] = 11, [OP_STG] = 11, [OP_STG256] = 11, [OP_LDS_W] = 11, [OP_STS] = 11,
    [OP_LDSM_X4] = 11, [OP_LDSM_X2] = 11, [OP_LDGSTS128] = 11, [OP_LDGSTS32] = 11, [OP_LD_GEN32] = 11,
    [OP_ATOMG_U32] = 12, [OP_ATOMG_CAS_U64] = 12, [OP_ATOMG_FP] = 12, [OP_REDG_FP] = 12,
    [OP_UTMALDG_2D] = 12, [OP_SYNCS_EXCH64] = 12, [OP_SYNCS_ARRIVE_TX] = 12, [OP_SYNCS_TRYWAIT] = 12
};
static const IsaGrpFn kFns[13] = {
    enc_nop_default, enc_grp_ctrl, enc_grp_bar, enc_grp_sys, enc_grp_unary, enc_grp_ualu,
    enc_grp_ialu, enc_grp_shf_bit, enc_grp_iset_shfl, enc_grp_falu, enc_grp_half_mma,
    enc_grp_mem, enc_grp_atom_sync
};


Skl2Insn isa_encode_op(sk_copp op, int64_t delta, uint32_t reuse)
{
    uint8_t wait_ = op->wait;
    uint32_t st = op->stall < op->min_stall ? op->min_stall : op->stall;
    uint64_t c0 = pack_ctrl(st, 0, 7u, 7u, wait_);
    IsaCtx c = {
        op, delta, st, wait_, c0,
        c0 | B4(reuse, 58u),
        pack_ctrl(st, 0, op->wr, 7u, wait_),
        pack_ctrl(st, 0, op->wr, op->rd, wait_),
        pack_ctrl(st, 0, 7u, op->rd, wait_),
        pred_bits(op->pred, op->pred_neg) << 12u
    };
    return kFns[((uint32_t)op->kind <= (uint32_t)OP_SYNCS_TRYWAIT ? kGrp[op->kind] : 0u)](&c);
}

#pragma once

typedef struct
{
    OpKind kind;
    uint32_t urd, ua, ub, uc, extra;
    int32_t flags;
    uint8_t is_imm;
} SklcUopSpec;

static sk_opp emit_uop(sk_kcp kc, const SklcUopSpec *s)
{
    sk_opp u = emit_ab(kc, s->kind, s->urd, s->ua);
    if (s->is_imm)
    {
        u->imm = s->ub;
        u->c = s->uc;
        u->d = s->extra;
    }
    else
    {
        u->c = s->ub;
        u->d = s->uc;
        u->e = s->extra;
        OP_ADD_URD(u, s->ub);
    }
    u->flags = s->flags;
    u->fixed_lat = 6u;
    OP_ADD_URD(u, s->ua);
    OP_ADD_URD(u, s->uc);
    OP_ADD_UWR(u, s->urd);
    return u;
}

static sk_opp emit_ushf_r_i(sk_kcp kc, uint32_t urd, uint32_t sh, uint32_t uc, int32_t sgn)
{
    sk_opp u = emit_abc(kc, OP_USHF_R_I, urd, sh, uc);
    u->flags = sgn;
    u->fixed_lat = 6u;
    OP_ADD_URD(u, uc);
    OP_ADD_UWR(u, urd);
    return u;
}

#define emit_uiadd3_r(kc, urd, ua, ub, uc, fl) \
    emit_uop(kc, &(SklcUopSpec){OP_UIADD3_R, urd, ua, ub, uc, 0u, fl, 0u})
#define emit_uiadd3_i(kc, urd, ua, imm, uc, fl) \
    emit_uop(kc, &(SklcUopSpec){OP_UIADD3_I, urd, ua, imm, uc, 0u, fl, 1u})
#define emit_uimad_r(kc, urd, ua, ub, uc) \
    emit_uop(kc, &(SklcUopSpec){OP_UIMAD_R, urd, ua, ub, uc, 0u, 0, 0u})
#define emit_uimad_i(kc, urd, ua, imm, uc) \
    emit_uop(kc, &(SklcUopSpec){OP_UIMAD_I, urd, ua, imm, uc, 0u, 0, 1u})
#define emit_ushf_l_i(kc, urd, ua, sh, uc) \
    emit_uop(kc, &(SklcUopSpec){OP_USHF_L_I, urd, ua, sh, uc, 0u, 0, 1u})
#define emit_ulop3_r(kc, urd, ua, ub, uc, lut) \
    emit_uop(kc, &(SklcUopSpec){OP_ULOP3_R, urd, ua, ub, uc, lut, 0, 0u})
#define emit_ulop3_i(kc, urd, ua, imm, uc, lut) \
    emit_uop(kc, &(SklcUopSpec){OP_ULOP3_I, urd, ua, imm, uc, lut, 0, 1u})

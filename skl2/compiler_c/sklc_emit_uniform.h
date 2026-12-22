#pragma once

typedef struct
{
    OpKind kind;
    uint32_t urd;
    uint32_t ua;
    uint32_t ub;
    uint32_t uc;
    uint32_t extra;
    int32_t flags;
    uint8_t is_imm;
} SklcUopSpec;

static CodeOp *emit_uop(KernelCompiler *kc, const SklcUopSpec *s)
{
    CodeOp *u = emit_op(kc, s->kind);
    u->a = s->urd;
    u->b = s->ua;
    if ( s->is_imm != 0u )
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
        op_add_ur(&u->ureads, s->ub);
    }
    u->flags = s->flags;
    u->fixed_lat = 6u;
    op_add_ur(&u->ureads, s->ua);
    op_add_ur(&u->ureads, s->uc);
    op_add_ur(&u->uwrites, s->urd);
    return(u);
}

static CodeOp *emit_ushf_r_i(KernelCompiler *kc, uint32_t urd, uint32_t sh, uint32_t uc, int32_t sgn)
{
    CodeOp *u = emit_op(kc, OP_USHF_R_I);
    u->a = urd;
    u->b = sh;
    u->c = uc;
    u->flags = sgn;
    u->fixed_lat = 6u;
    op_add_ur(&u->ureads, uc);
    op_add_ur(&u->uwrites, urd);
    return(u);
}

#define emit_uiadd3_r(kc, urd, ua, ub, uc, fl) \
    emit_uop((kc), &(SklcUopSpec){OP_UIADD3_R, (urd), (ua), (ub), (uc), 0u, (fl), 0u})
#define emit_uiadd3_i(kc, urd, ua, imm, uc, fl) \
    emit_uop((kc), &(SklcUopSpec){OP_UIADD3_I, (urd), (ua), (imm), (uc), 0u, (fl), 1u})
#define emit_uimad_r(kc, urd, ua, ub, uc) \
    emit_uop((kc), &(SklcUopSpec){OP_UIMAD_R, (urd), (ua), (ub), (uc), 0u, 0, 0u})
#define emit_uimad_i(kc, urd, ua, imm, uc) \
    emit_uop((kc), &(SklcUopSpec){OP_UIMAD_I, (urd), (ua), (imm), (uc), 0u, 0, 1u})
#define emit_ushf_l_i(kc, urd, ua, sh, uc) \
    emit_uop((kc), &(SklcUopSpec){OP_USHF_L_I, (urd), (ua), (sh), (uc), 0u, 0, 1u})
#define emit_ulop3_r(kc, urd, ua, ub, uc, lut) \
    emit_uop((kc), &(SklcUopSpec){OP_ULOP3_R, (urd), (ua), (ub), (uc), (lut), 0, 0u})
#define emit_ulop3_i(kc, urd, ua, imm, uc, lut) \
    emit_uop((kc), &(SklcUopSpec){OP_ULOP3_I, (urd), (ua), (imm), (uc), (lut), 0, 1u})

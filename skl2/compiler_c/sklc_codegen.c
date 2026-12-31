#include "sklc_isa_sm121.h"
#include <pthread.h>
#include "sklc_cg_types.h"
#include "sklc_cg_emit.h"
#include "sklc_cg_scope.h"
#include "sklc_cg_const.h"
#include "sklc_cg_param.h"
#include "sklc_cg_branch.h"
#include "sklc_cg_ifconv.h"
#include "sklc_cg_wuni.h"
#include "sklc_cg_if.h"
#include "sklc_cg_smem.h"
#include "sklc_cg_cmp.h"
#include "sklc_emit_uniform.h"
#include "sklc_cg_bin.h"
#include "sklc_cg_cvt.h"
#include "sklc_cg_ureg.h"
#include "sklc_cg_tma.h"
#include "sklc_cg_call.h"
#include "sklc_cg_expr.h"
#include "sklc_cg_stmt.h"
#include "sklc_cg_loop.h"
#include "sklc_cg_pipe.h"
#include "sklc_cg_sched_blk.h"
#include "sklc_cg_fuse.h"
#include "sklc_cg_peep_sel.h"
#include "sklc_cg_peep_alu.h"
#include "sklc_cg_wide.h"
#include "sklc_cg_dom_cse.h"
#include "sklc_cg_webs.h"
#include "sklc_cg_blk_opt.h"
#include "sklc_cg_live.h"
#include "sklc_cg_reg_comp.h"
#define encode_one_op isa_encode_op
#include "sklc_cg_hoist_c.h"
#include "sklc_cg_hoist_dom.h"
#include "sklc_cg_bar.h"
#include "sklc_cg_war.h"
#include "sklc_cg_bounds.h"
#include "sklc_cg_dedup.h"
#include "sklc_cg_slack.h"
#include "sklc_cg_ualu_low.h"
#include "sklc_cg_sched_enc.h"

typedef struct UniCand {
    uint8_t kind, width, is_p, in_lp;
    uint32_t key, score;
} UniCand;
typedef const UniCand *sk_cunicand_p;

typedef struct UniPlanCtx {
    KernelCompiler *kc;
    UniCand c[160];
    uint32_t n, loop_d, umul, cur_uw, peak_uw, peak_req, u64_w;
} UniPlanCtx;
typedef UniPlanCtx *sk_uniplanctx_p;

static void uni_plan_add(sk_uniplanctx_p uc, const uint8_t kw_p[3], uint32_t key, uint32_t sc)
{
    uint8_t kd = kw_p[0], w = kw_p[1], is_p = kw_p[2], lp = uc->loop_d > 0u ? 1u : 0u;
    for (uint32_t i = 0u; i < uc->n; ++i) {
        if (uc->c[i].kind == kd && uc->c[i].key == key && uc->c[i].width == w) {
            uc->c[i].in_lp |= lp;
            uc->c[i].score += (is_p && !lp) ? 1u : sc;
            return;
        }
    }
    if (uc->n < 160u)
        uc->c[uc->n++] = (UniCand){ kd, w, is_p, lp, key, sc };
}


static void uni_plan_zero_arg_call(sk_uniplanctx_p uc, sk_cstr name, uint32_t lw)
{
    static const struct {
        sk_ch *k;
        uint32_t id;
        uint8_t kd;
    } kU[] = {
        { "ctaid_x", ISA_SR_CTAID_X, 2u }, { "ctaid_y", ISA_SR_CTAID_Y, 2u },
        { "ctaid_z", ISA_SR_CTAID_Z, 2u }, { "ntid_x", ISA_C0_NTID_X, 1u },
        { "ntid_y", ISA_C0_NTID_Y, 1u }, { "grid_x", ISA_C0_NCTAID_X, 1u },
        { "grid_y", ISA_C0_NCTAID_Y, 1u }
    };
    for (size_t i = 0u; i < sizeof kU / sizeof kU[0]; ++i) {
        if (skl2_streq(name, kU[i].k)) {
            uint8_t kw_p[3] = { kU[i].kd, 1u, 0u };
            uni_plan_add(uc, kw_p, kU[i].id, (uc->loop_d > 0u ? lw + 4u : 4u) * uc->umul);
            return;
        }
    }
}

static void uni_plan_const_param_call(sk_uniplanctx_p uc, sk_cexp e)
{
    uint8_t nr = SK_SVEQ(e, "param_u64") ? 2u : 1u;
    sk_pslp ps = SK_MG(uc->kc->param_offsets, EA0(e)->sval);
    Skl2MetaVal omv;
    try_val_int(uc->kc, EA1(e), &omv);
    uint32_t coff = ps->c_off + (uint32_t)omv.ival, base_w = uc->loop_d >= 2u ? 32u : (uc->loop_d == 1u ? 14u : 4u);
    if (coff < 0x8000u && (coff & (nr * 4u - 1u)) == 0u) {
        uint8_t kw_p[3] = { 1u, nr, 0u };
        uni_plan_add(uc, kw_p, coff, base_w * uc->umul);
    }
}

static void uni_plan_expr_cb(sk_cexp e, sk_vp ctx)
{
    sk_uniplanctx_p uc = (sk_uniplanctx_p)ctx;
    sk_kernelcompil_p kc = uc->kc;
    uint32_t lw = uc->loop_d >= 2u ? 24u : 2u;
    if (uc->loop_d == 1u)
        lw = 10u;
    if (e->kind == EXPR_IDENT && SK_MH(kc->param_offsets, e->sval)) {
        sk_pslp ps = SK_MG(uc->kc->param_offsets, (e->sval));
        uint8_t nr = type_regs(ps->vtype);
        int32_t reg_ok = uc->kc->kdef->regs >= 56u || ps->is_ptr || ps->pbytes == 4u;
        int32_t shape_ok = !SK_VTEQ(ps, "blob") && (nr == 1u || nr == 2u) && ps->pbytes
            == (uint32_t)nr * 4u;
        if (reg_ok && shape_ok && ps->c_off < 0x8000u && (ps->c_off & (ps->pbytes - 1u)) == 0u) {
            uint8_t kw_p[3] = { 1u, nr, 1u };
            uni_plan_add(uc, kw_p, ps->c_off, lw);
        }
    } else if (e->kind == EXPR_CALL && is_const_param_call(kc, e)) {
        uni_plan_const_param_call(uc, e);
    } else if (e->kind == EXPR_CALL && !e->arg_count) {
        uni_plan_zero_arg_call(uc, e->sval, lw);
    }
}

static void uni_plan_track_ureg_decl(sk_uniplanctx_p uc, sk_cstp st)
{
    if ((st->kind != STMT_DECL && st->kind != STMT_FOR) || !st->storage || !skl2_streq(st->storage, "ureg"))
        return;
    int32_t scalar_t = SK_VTU32(st) || SK_VTI32(st) || strcmp(st->vtype, "u64")
        == 0;
    if (!scalar_t)
        return;
    uint8_t nr = type_regs(st->vtype), sc_u = 4u;
    if (nr > 1u)
        sc_u = (st->e1 && st->e1->kind == EXPR_TERNARY) ? 15u : 9u;
    int32_t unass = st->kind == STMT_DECL && st->e1 && !SK_MH(uc->kc->assigned_vars, st->name);
    if (unass && try_direct_uni_ur(uc->kc, st->e1, nr, 0) >= 0)
        return;
    uc->cur_uw += nr;
    if (uc->cur_uw > uc->peak_uw)
        uc->peak_uw = uc->cur_uw;
    if (uc->cur_uw + sc_u > uc->peak_req)
        uc->peak_req = uc->cur_uw + sc_u;
    if (nr == 2u && sc_u > uc->u64_w)
        uc->u64_w = sc_u;
}

static void uni_plan_stmts(sk_uniplanctx_p uc, sk_cslp sl);

static void uni_plan_unroll_body(sk_uniplanctx_p uc, sk_cstp st)
{
    Skl2MetaVal a0, a1;
    uint32_t sv = uc->umul;
    if (try_val_int(uc->kc, st->e1, &a0) && try_val_int(uc->kc, st->e2, &a1) && a1.ival > a0.ival) {
        uint32_t c = (uint32_t)(a1.ival - a0.ival);
        uc->umul = sv * (c > 4u ? 4u : c);
        if (uc->umul > 8u)
            uc->umul = 8u;
    }
    uni_plan_stmts(uc, &st->body);
    uc->umul = sv;
}

static void uni_plan_stmts(sk_uniplanctx_p uc, sk_cslp sl)
{
    uint32_t base_uw = uc->cur_uw;
    for (size_t i = 0u; i < sl->len; ++i) {
        sk_cstp st = sl->items[i];
        int32_t is_lp = st->kind == STMT_FOR || st->kind == STMT_WHILE || st->kind == STMT_PIPELINE_FOR;
        uint32_t for_uw = uc->cur_uw;
        uni_plan_track_ureg_decl(uc, st);
        if (is_lp)
            uc->loop_d++;
        skl2_walk_stmt_exprs(st, 0, uni_plan_expr_cb, uc);
        if (st->kind == STMT_UNROLL)
            uni_plan_unroll_body(uc, st);
        else if (st->kind == STMT_IF || st->kind == STMT_IF_CONSTEXPR) {
            uni_plan_stmts(uc, &st->body);
            uni_plan_stmts(uc, &st->else_body);
        } else if (skl2_stmt_has_body(st->kind)) {
            uni_plan_stmts(uc, &st->body);
        }
        if (st->kind == STMT_FOR)
            uc->cur_uw = for_uw;
        if (is_lp)
            uc->loop_d--;
    }
    uc->cur_uw = base_uw;
}

static void kc_init_compiler_state(sk_kernelcompil_p kc, sk_arp a, sk_erp err,
    sk_clkp kdef, sk_cmpp consts)
{
    memset(kc, 0, sizeof *kc);
    kc->a = a;
    kc->err = err;
    kc->kdef = kdef;
    kc->file = kdef->file;
    kc->cur_line = kdef->line;
    kc->ctx_sgn = -1;
    skl2_map_init(&kc->consts);
    for (size_t i = 0u; i < consts->len; ++i)
        SK_MS(kc->consts, consts->order[i], skl2_map_get(consts, consts->order[i]));
    SK_ZERO(kc->alloc);
    kc->alloc.max_regs = SKL2_REG_LIMIT;
    if (kdef->regs >= 4u && kdef->regs - 2u < SKL2_REG_LIMIT)
        kc->alloc.max_regs = kdef->regs - 2u;
    push_scope(kc);
    skl2_map_init(&kc->smem);
    skl2_map_init(&kc->cached_sr);
    skl2_map_init(&kc->param_offsets);
    skl2_map_init(&kc->param_loaded);
    skl2_map_init(&kc->assigned_vars);
    kc->smem_bytes = kdef->has_cluster ? 0x400u : 0u;
    int32_t has_qomma = body_has_call(&kdef->body, "qmma_mxf8_e4m3", "omma_mxf4")
        || body_has_call(&kdef->body, "qmma_mxf8_e2m1", "qmma_mxf8_e4m3");
    kc->ur_desc = 4u;
    kc->ur_mma_sel = 6u;
    kc->ur_cga = kdef->has_cluster ? 8u : ISA_URZ;
    kc->ur_min_prol = has_qomma ? 24u : 6u;
    if (!has_qomma && kdef->has_cluster)
        kc->ur_min_prol = 9u;
    kc->ur_pinned = 0x3Full | ((kdef->has_cluster || has_qomma) ? 0x180ull : 0x80ull);
    kc->ur_used = kc->ur_pinned;
    kc->ur_ever = kc->ur_pinned;
}

static void kc_build_param_table(sk_kernelcompil_p kc)
{
    sk_clkp kdef = kc->kdef;
    kc->param_count = kdef->param_count;
    size_t pcap = kdef->param_count > 0u ? kdef->param_count : 1u;
    kc->param_meta = skl2_arena_alloc(kc->a, pcap * sizeof(Skl2ParamMeta));
    uint32_t off = 0u;
    for (size_t i = 0u; i < kdef->param_count; ++i) {
        sk_clparp p = &kdef->params[i];
        sk_ch *pkind = p->type, *vtype = p->type;
        uint32_t nr = type_regs(p->type), palign = 4u, pbytes = nr * 4u;
        if (p->is_blob) {
            pkind = "b8";
            palign = p->blob_align;
            pbytes = p->blob_bytes;
            vtype = "blob";
        } else if (p->is_ptr) {
            pkind = "ptr";
            palign = 8u;
            pbytes = 8u;
            vtype = "u64";
        } else if (skl2_streq((p->type), "u8") || skl2_streq((p->type), "u16")) {
            pbytes = p->type[1] == '8' ? 1u : 2u;
            palign = pbytes;
        }
        else
            palign = pbytes > 16u ? 16u : pbytes;
        off = (off + palign - 1u) / palign * palign;
        if ((uint64_t)ISA_C0_PARAM_BASE + (uint64_t)off + (uint64_t)pbytes > 0x10000ull)
            skl2_fail(kc->err, "E_ELF", kc->file, kc->cur_line,
                "kernel '%s' parameter bank exceeds 64 KiB", kdef->name);
        sk_pslp ps = skl2_arena_alloc(kc->a, sizeof(ParamSlot));
        ps->c_off = ISA_C0_PARAM_BASE + off;
        ps->vtype = vtype;
        ps->pbytes = pbytes;
        ps->is_ptr = (uint8_t)p->is_ptr;
        SK_MS(kc->param_offsets, p->name, ps);
        kc->param_meta[i] = (Skl2ParamMeta){ p->name, pkind, palign, pbytes, off };
        off += pbytes;
    }
    kc->param_total_bytes = off;
}


typedef struct KernelUseMaps {
    Skl2Map first_param, last_param, first_sr, last_sr, last_var;
} KernelUseMaps;

static void kc_scan_stmt_lifetimes(sk_ckcp kc, KernelUseMaps *um)
{
    skl2_map_init(&um->first_param);
    skl2_map_init(&um->last_param);
    skl2_map_init(&um->first_sr);
    skl2_map_init(&um->last_sr);
    skl2_map_init(&um->last_var);
    for (size_t idx = 0u; idx < kc->kdef->body.len; ++idx) {
        Skl2Map ui, us;
        skl2_map_init(&ui);
        skl2_map_init(&us);
        collect_stmt_uses(kc->kdef->body.items[idx], &ui, &us);
        sk_vp tag = (sk_vp)(uintptr_t)(idx + 1u);
        for (size_t i = 0u; i < ui.len; ++i) {
            sk_cstr nm = ui.order[i];
            if (SK_MH(kc->param_offsets, nm)) {
                if (!SK_MH(um->first_param, nm))
                    SK_MS(um->first_param, nm, tag);
                SK_MS(um->last_param, nm, tag);
            }
            else
                SK_MS(um->last_var, nm, tag);
        }
        for (size_t i = 0u; i < us.len; ++i) {
            if (!SK_MH(um->first_sr, us.order[i]))
                SK_MS(um->first_sr, us.order[i], tag);
            SK_MS(um->last_sr, us.order[i], tag);
        }
        SK_MF(ui);
        SK_MF(us);
    }
}

static uint32_t uni_cand_rank_val(uint32_t regs, sk_cunicand_p x)
{
    if (regs > 168u && x->in_lp)
        return (uint32_t)x->width * 1024u + x->score;
    return (x->score * 2u) / x->width;
}

static int32_t uni_cand_precedes(uint32_t regs, sk_cunicand_p y, sk_cunicand_p x)
{
    if (y->in_lp != x->in_lp)
        return y->in_lp > x->in_lp;
    uint32_t yv = uni_cand_rank_val(regs, y), xv = uni_cand_rank_val(regs, x);
    return yv > xv || (yv == xv && y->width >= x->width);
}

static void kc_pack_loop_cand_widths(sk_uniplanctx_p up, uint32_t fit_n, uint32_t lp_n)
{
    for (uint32_t i = 1u; i < lp_n; ++i) {
        uint32_t lo = i < fit_n ? 0u : fit_n, j = i;
        UniCand x = up->c[i];
        while (j > lo && up->c[j - 1u].width < x.width) {
            up->c[j] = up->c[j - 1u];
            --j;
        }
        up->c[j] = x;
    }
}

static void kc_order_uni_cands(sk_ckcp kc, sk_uniplanctx_p up, uint8_t lres)
{
    for (uint32_t i = 1u; i < up->n; ++i) {
        UniCand x = up->c[i];
        uint32_t j = i;
        while (j > 0u && !uni_cand_precedes(kc->kdef->regs, &up->c[j - 1u], &x)) {
            up->c[j] = up->c[j - 1u];
            --j;
        }
        up->c[j] = x;
    }
    uint32_t av_ur = (uint32_t)(63 - kc->ur_min_prol - __builtin_popcountll(kc->ur_used >> kc->ur_min_prol)),
        fit_n = 0u, lp_n = 0u, uw_sum = 0u;
    while (lp_n < up->n && up->c[lp_n].in_lp) {
        if (lp_n == fit_n && uw_sum + up->c[lp_n].width + lres <= av_ur)
            uw_sum += up->c[fit_n++].width;
        lp_n++;
    }
    if (kc->kdef->regs <= 168u)
        kc_pack_loop_cand_widths(up, fit_n, lp_n);
}

static void kc_plan_uniform_regs(sk_kernelcompil_p kc)
{
    if (kc->kdef->regs < 16u)
        return;
    if (body_has_call(&kc->kdef->body, "utmaldg_1d", "utmaldg_2d")
        || body_has_call(&kc->kdef->body, "mbar_init", "utmaldg_3d"))
        kc_ensure_tma_urs(kc);
    UniPlanCtx up;
    SK_ZERO(up);
    up.kc = kc;
    up.umul = 1u;
    uni_plan_stmts(&up, &kc->kdef->body);
    kc->ur_scratch = up.u64_w ? up.u64_w : (up.peak_uw ? 4u : 0u);
    uint8_t pr = (uint8_t)(up.peak_req > 40u ? 40u : up.peak_req), lres = pr;
    if (kc->kdef->regs > 168u)
        lres = up.u64_w ? (uint8_t)(up.u64_w + 2u) : (up.peak_uw ? 5u : 0u);
    uint8_t nres = pr > lres ? pr : lres;
    kc_order_uni_cands(kc, &up, lres);
    for (uint32_t i = 0u; i < up.n; ++i) {
        kc->ur_reserve = up.c[i].in_lp ? lres : nres;
        kc_get_uni(kc, up.c[i].kind, up.c[i].key, up.c[i].width);
    }
    kc->ur_reserve = nres;
}

static void kc_preload_stmt_inputs(sk_kernelcompil_p kc, size_t idx, const KernelUseMaps *um)
{
    sk_clkp kdef = kc->kdef;
    for (size_t p = 0u; p < kdef->param_count; ++p) {
        if (kdef->params[p].is_blob || (uintptr_t)SK_MG(um->first_param, kdef->params[p].name) != idx + 1u)
            continue;
        sk_pslp ps = SK_MG(kc->param_offsets, kdef->params[p].name);
        int32_t can_uni = kdef->regs >= 56u && ps->pbytes >= 4u && ps->pbytes <= 8u && ps->c_off < 0x8000u;
        if (!can_uni || kc_get_uni(kc, 1u, ps->c_off, type_regs(ps->vtype)) < 0)
            get_param(kc, kdef->params[p].name, NULL);
    }
    for (size_t s = 0u; s < sizeof kSrCalls / sizeof kSrCalls[0]; ++s) {
        int32_t eager = kdef->regs < 56u || s == 3u || s == 4u || s == 9u;
        if (eager && (uintptr_t)SK_MG(um->first_sr, kSrCalls[s]) == idx + 1u)
            get_sr(kc, kSrCalls[s], NULL);
    }
}

static void kc_compile_body_stmts(sk_kernelcompil_p kc, KernelUseMaps *um)
{
    for (size_t idx = 0u; idx < kc->kdef->body.len; ++idx) {
        kc_preload_stmt_inputs(kc, idx, um);
        sk_cstp st = kc->kdef->body.items[idx];
        if (st->kind == STMT_DECL) {
            kc->cur_stmts = &kc->kdef->body;
            kc->cur_stmt_idx = idx;
            kc->cur_decl_last = (size_t)(uintptr_t)SK_MG(um->last_var, st->name);
        }
        compile_stmt(kc, st);
        kc->cur_stmts = NULL;
        prune_dead_map(kc, &kc->param_loaded, &um->last_param, idx + 1u, 0);
        prune_dead_map(kc, &kc->cached_sr, &um->last_sr, idx + 1u, 0);
        prune_dead_map(kc, &kc->scopes[0], &um->last_var, idx + 1u, 1);
    }
    kc->ur_reserve = 0u;
    SK_MF(um->first_param);
    SK_MF(um->last_param);
    SK_MF(um->first_sr);
    SK_MF(um->last_sr);
    SK_MF(um->last_var);
}

static void kc_emit_hoisted_uni_loads(sk_kernelcompil_p kc)
{
    if (!kc->uni_count && !kc->mma_sel_count)
        return;
    sk_opp ums[80];
    size_t un = 0u;
    for (uint8_t k = 0u; k < kc->uni_count; ++k) {
        const UniSlot *us = &kc->uni_slots[k];
        sk_opp uo = alloc_code_op(kc->a, us->kind == 1u ? OP_LDCU : OP_S2UR);
        uo->a = us->ur;
        uo->b = us->key;
        uo->c = (uint32_t)us->width * 32u;
        uo->var_lat = 1u;
        for (uint8_t w = 0u; w < us->width; ++w)
            op_add_ur(&uo->uwrites, (uint32_t)us->ur + w);
        ums[un++] = uo;
    }
    for (uint8_t k = 0u; k < kc->mma_sel_count; ++k) {
        uint32_t u = kc->mma_sel_urs[k];
        sk_opp um = alloc_code_op(kc->a, OP_UMOV_I);
        um->a = u;
        um->imm = kc->mma_sel_imms[k];
        um->fixed_lat = 6u;
        op_add_ur(&um->uwrites, u);
        ums[un++] = um;
    }
    insert_ops_at(kc, kc->prologue_end_op, ums, un);
}

static sk_kip kc_finalize_kernel_image(sk_kernelcompil_p kc, Skl2Insn *insns, size_t insn_count)
{
    sk_clkp kdef_ = kc->kdef;
    uint64_t u_live = (1ull << kc->ur_desc) | (1ull << (kc->ur_desc + 1u));
    int32_t max_r = -1;
    uint32_t reg_count = kc_used_regs(kc, &max_r);
    for (size_t i = 0u; i < kc->op_len; ++i)
        u_live |= (kc->ops[i]->ureads | kc->ops[i]->uwrites) & ((1ull << 63u) - 1ull);
    if (kc->strict_reg_budget && reg_count > kdef_->regs) {
        kc->cur_line = kdef_->line;
        skl2_fail(kc->err, "E_REG_SPILL", kc->file, kc->cur_line,
            "kernel %s requires %u registers (peak R%d), exceeding declared budget %u",
            kdef_->name, reg_count, max_r, kdef_->regs);
    }
    sk_kip img = skl2_arena_alloc(kc->a, sizeof(Skl2KernelImage));
    img->name = kdef_->name;
    img->insns = insns;
    img->insn_count = insn_count;
    img->params = kc->param_meta;
    img->param_count = kc->param_count;
    img->param_bytes = kc->param_total_bytes;
    img->registers = reg_count > 16u ? reg_count : 16u;
    img->uregisters = (uint32_t)(64 - __builtin_clzll(u_live));
    img->max_threads = kdef_->block;
    img->barriers = kc->barriers;
    img->smem_bytes = kc->smem_bytes;
    img->stack_bytes = 0u;
    img->has_cluster = kdef_->has_cluster;
    for (int32_t i = 0; i < 3; ++i)
        img->cluster[i] = kdef_->cluster[i];
    return img;
}

static void kc_free_compiler_state(sk_kernelcompil_p kc)
{
    skl2_xfree(kc->ops);
    while (kc->scope_depth > 0u)
        SK_MF(kc->scopes[--kc->scope_depth]);
    SK_MF(kc->consts);
    SK_MF(kc->smem);
    SK_MF(kc->cached_sr);
    SK_MF(kc->param_offsets);
    SK_MF(kc->param_loaded);
    SK_MF(kc->assigned_vars);
}

static sk_kip compile_one_kernel(sk_arp a, sk_erp err, sk_clkp kdef,
    sk_cmpp consts, int32_t strict_reg_budget)
{
    KernelCompiler kc;
    kc_init_compiler_state(&kc, a, err, kdef, consts);
    kc.strict_reg_budget = strict_reg_budget;
    kc_build_param_table(&kc);
    sk_opp lddesc = emit_op((&kc), OP_LDCU);
    lddesc->a = kc.ur_desc;
    lddesc->b = ISA_C0_GLOBAL_DESC;
    lddesc->c = 64u;
    op_add_ur(&lddesc->uwrites, kc.ur_desc);
    op_add_ur(&lddesc->uwrites, kc.ur_desc + 1u);
    lddesc->var_lat = 1u;
    if (kc.kdef->has_cluster) {
        sk_opp s2u = emit_op((&kc), OP_S2UR);
        s2u->a = kc.ur_cga;
        s2u->b = ISA_SR_CGA_CTAID;
        op_add_ur(&s2u->uwrites, kc.ur_cga);
        s2u->var_lat = 1u;
        sk_opp ul = emit_op((&kc), OP_ULEA_SHL);
        ul->a = kc.ur_cga;
        ul->b = kc.ur_cga;
        ul->c = ISA_URZ;
        ul->d = 24u;
        OP_UR1(ul, kc.ur_cga);
        op_add_ur(&ul->uwrites, kc.ur_cga);
        ul->fixed_lat = 6u;
    }
    kc.prologue_end_op = kc.op_len;
    kc.has_preexit = kc.kdef->pdl || body_has_call(&kc.kdef->body, "preexit", "pdl_release");
    if (kc.has_preexit)
        kc.epilogue_label = new_label((&kc), "EPILOGUE");
    collect_assigned_stmts(&kc.kdef->body, &kc.assigned_vars);
    KernelUseMaps um;
    kc_scan_stmt_lifetimes(&kc, &um);
    kc_plan_uniform_regs(&kc);
    kc_compile_body_stmts(&kc, &um);
    if (kc.uses_dyn_smem)
        kc.smem_bytes = (kc.smem_bytes + 15u) & ~15u;
    if (kc.has_preexit) {
        emit_label(&kc, kc.epilogue_label);
        EBAR0(&kc, OP_PREEXIT, 0u, 8u);
    }
    emit_op(&kc, OP_EXIT)->is_exit = 1u;
    kc_emit_hoisted_uni_loads(&kc);
    size_t insn_count = 0u;
    Skl2Insn *insns = schedule_and_encode(&kc, &insn_count);
    sk_kip img = kc_finalize_kernel_image(&kc, insns, insn_count);
    kc_free_compiler_state(&kc);
    return img;
}

typedef struct ParCompileShared {
    const Skl2LoweredProg *prog;
    int32_t strict_reg_budget;
    size_t next_idx, fail_idx;
    Skl2KernelImage **raw_imgs;
    Skl2Err fail_err;
    pthread_mutex_t mu;
} ParCompileShared;

typedef struct ParCompileWorker {
    ParCompileShared *sh;
    Skl2Arena arena;
} ParCompileWorker;

static sk_vp compile_worker_main(sk_vp arg)
{
    ParCompileWorker *w = (ParCompileWorker *)arg;
    ParCompileShared *sh = w->sh;
    skl2_arena_init(&w->arena);
    for (;;) {
        size_t cur_fail = __atomic_load_n(&sh->fail_idx, __ATOMIC_RELAXED),
            idx = __atomic_fetch_add(&sh->next_idx, 1u, __ATOMIC_RELAXED);
        if (idx >= sh->prog->kernel_count || idx >= cur_fail)
            break;
        Skl2Err werr;
        SK_ZERO(werr);
        werr.has_jmp = 1;
        if (setjmp(werr.jmp) != 0) {
            pthread_mutex_lock(&sh->mu);
            if (idx < sh->fail_idx) {
                sh->fail_idx = idx;
                sh->fail_err = werr;
                __atomic_store_n(&sh->fail_idx, idx, __ATOMIC_RELAXED);
            }
            pthread_mutex_unlock(&sh->mu);
            break;
        }
        sh->raw_imgs[idx] = compile_one_kernel(&w->arena, &werr, sh->prog->kernels[idx],
            &sh->prog->consts, sh->strict_reg_budget);
    }
    return NULL;
}

static sk_kip clone_img_to_arena(sk_arp a, sk_ckip src)
{
    size_t param_count_ = src->param_count, insn_count_ = src->insn_count;
    sk_kip dst = skl2_arena_alloc(a, sizeof(Skl2KernelImage));
    *dst = *src;
    dst->insns = skl2_arena_alloc(a, (insn_count_ > 0u ? insn_count_ : 1u) * sizeof(Skl2Insn));
    if (insn_count_ > 0u)
        memcpy(dst->insns, src->insns, insn_count_ * sizeof(Skl2Insn));
    dst->params = skl2_arena_alloc(a, (param_count_ > 0u ? param_count_ : 1u) * sizeof(Skl2ParamMeta));
    if (param_count_ > 0u)
        memcpy(dst->params, src->params, param_count_ * sizeof(Skl2ParamMeta));
    return dst;
}

enum { K_COMPILE_WORKERS = 8 };

static size_t spawn_compile_workers(ParCompileShared *sh, ParCompileWorker ws[K_COMPILE_WORKERS + 1],
    pthread_t th[K_COMPILE_WORKERS], uint8_t live[K_COMPILE_WORKERS])
{
    pthread_attr_t attr;
    int32_t has_attr = pthread_attr_init(&attr) == 0;
    if (has_attr)
        pthread_attr_setstacksize(&attr, 8u * 1024u * 1024u);
    size_t nw = sh->prog->kernel_count < (size_t)K_COMPILE_WORKERS
        ? sh->prog->kernel_count : (size_t)K_COMPILE_WORKERS;
    size_t sp = 0u;
    for (size_t t = 0u; t < nw; ++t) {
        ws[t].sh = sh;
        live[t] = (uint8_t)(pthread_create(&th[t], has_attr ? &attr : NULL, compile_worker_main, &ws[t]) == 0);
        sp += live[t];
    }
    if (has_attr)
        pthread_attr_destroy(&attr);
    if (sp < nw) {
        ws[nw].sh = sh;
        compile_worker_main(&ws[nw]);
    }
    for (size_t t = 0u; t < nw; ++t) {
        if (live[t])
            pthread_join(th[t], NULL);
    }
    return nw;
}

sk_kipp sklc_compile_program(sk_arp a, sk_erp err, sk_clprp prog,
    int32_t strict_reg_budget, sk_szp out_count)
{
    size_t kernel_count_ = prog->kernel_count;
    sk_kipp imgs = skl2_arena_alloc(a, (kernel_count_ > 0u ? kernel_count_
        : 1u) * sizeof(sk_kip));
    if (kernel_count_ < 8u) {
        for (size_t i = 0u; i < kernel_count_; ++i)
            imgs[i] = compile_one_kernel(a, err, prog->kernels[i], &prog->consts, strict_reg_budget);
        *out_count = kernel_count_;
        return imgs;
    }
    sk_kipp raw = skl2_xcalloc(kernel_count_, sizeof(sk_kip));
    ParCompileShared sh = {
        prog, strict_reg_budget, 0u, kernel_count_, raw, { 0 }, PTHREAD_MUTEX_INITIALIZER
    };
    ParCompileWorker ws[K_COMPILE_WORKERS + 1];
    memset(ws, 0, sizeof ws);
    pthread_t th[K_COMPILE_WORKERS];
    uint8_t live[K_COMPILE_WORKERS];
    size_t nw = spawn_compile_workers(&sh, ws, th, live);
    pthread_mutex_destroy(&sh.mu);
    if (sh.fail_idx >= kernel_count_) {
        for (size_t i = 0u; i < kernel_count_; ++i)
            imgs[i] = clone_img_to_arena(a, raw[i]);
    }
    for (size_t t = 0u; t <= nw; ++t)
        skl2_arena_free(&ws[t].arena);
    skl2_xfree(raw);
    if (sh.fail_idx < kernel_count_)
        skl2_fail(err, sh.fail_err.code, sh.fail_err.file, sh.fail_err.line, "%s", sh.fail_err.msg);
    *out_count = kernel_count_;
    return imgs;
}

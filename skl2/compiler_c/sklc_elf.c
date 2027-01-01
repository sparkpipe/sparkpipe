#include "sklc_isa_sm121.h"
#include "sparkpipe/spark_skl2_bundle.h"


_Static_assert(sizeof(SparkSkl2BundleHeader) == 168u, "SparkSkl2BundleHeader layout");

typedef struct ElfStrTab {
    Skl2Buf buf;
    Skl2Map map;
} ElfStrTab;

typedef struct ElfSec {
    uint32_t idx, name_off, type, link, info;
    uint64_t flags, size, align, entsize, offset;
    Skl2Buf data;
} ElfSec;

typedef struct ElfSecSpec {
    sk_cstr name;
    uint32_t type;
    uint64_t flags;
    sk_cvp data;
    size_t dlen;
    uint32_t link, info;
    uint64_t align, entsize, nobits_size;
} ElfSecSpec;

typedef struct ElfSymSpec {
    uint32_t name;
    uint8_t info, other;
    uint16_t shndx;
    uint64_t val, sz;
} ElfSymSpec;

typedef struct ElfPhdrSpec {
    uint32_t ptype, pflags;
    uint64_t poff, filesz, memsz, palign;
} ElfPhdrSpec;

typedef struct PrepKernel {
    sk_ct35 *k;
    Skl2Buf code;
    sk_u32p exit_offs;
    size_t exit_count;
    uint32_t const0_size, info_k_idx, text_idx, smem_idx, const0_idx, const0_sym, func_sym;
} PrepKernel;
typedef PrepKernel *sk_prepkernel_p;

typedef struct CubinBuildCtx {
    sk_erp err;
    uint32_t e_flags, sm_num;
    sk_cstr canon_arch;
    ElfStrTab shstr, strtab;
    ElfSec *secs;
    size_t slen, scap;
    uint32_t shstr_idx, strtab_idx, symtab_idx, nvinfo_idx, local_count;
    Skl2Buf sym_locals, sym_globals, nvinfo_global;
    PrepKernel *prep;
    size_t count;
} CubinBuildCtx;
typedef CubinBuildCtx *sk_cubinbuildct_p;

static void fmt_sec_name(sk_erp err, sk_str buf, size_t cap, sk_cstr pfx, sk_cstr name)
{
    int32_t n = (int32_t)snprintf(buf, cap, "%s%s", pfx, name);
    if (n < 0 || (size_t)n >= cap)
        skl2_fail(err, "E_ELF", "<elf>", 1, "section name too long: %s%s", pfx, name);
}

static void strtab_init(ElfStrTab *t)
{
    skl2_buf_init(&t->buf);
    SK_MI(t->map);
    skl2_buf_push_u8(&t->buf, 0u);
    SK_MS(t->map, "", (sk_vp)(uintptr_t)1u);
}

static uint32_t strtab_add(ElfStrTab *t, sk_cstr s)
{
    uintptr_t ex = (uintptr_t)SK_MG(t->map, s);
    if (ex)
        return SK_U32(ex - 1u);
    uint32_t off = (uint32_t)t->buf.len;
    size_t n = strlen(s);
    skl2_buf_push(&t->buf, s, n);
    skl2_buf_push_u8(&t->buf, 0u);
    sk_str copy = skl2_xmalloc(n + 1u);
    memcpy(copy, s, n + 1u);
    SK_MS(t->map, copy, (sk_vp)(uintptr_t)(off + 1u));
    return off;
}

static void strtab_free_keys(ElfStrTab *t)
{
    for (size_t i = 0u; i < t->map.len; ++i) {
        if (t->map.order[i][0] != '\0')
            skl2_xfree((sk_vp)t->map.order[i]);
    }
    skl2_buf_free(&t->buf);
    SK_MF(t->map);
}

static size_t align_buf(sk_bfp b, size_t align)
{
    size_t off = align <= 1u ? b->len : (b->len + align - 1u) / align * align;
    if (off > b->len)
        skl2_buf_push_zeros(b, off - b->len);
    return off;
}

static void nvinfo_hdr(sk_bfp b, uint8_t fmt, uint8_t attr, uint16_t val)
{
    skl2_buf_push_u8(b, fmt);
    skl2_buf_push_u8(b, attr);
    skl2_buf_push_u16(b, val);
}

static void nvinfo_byte(sk_bfp b, uint8_t attr, uint8_t val)
{
    nvinfo_hdr(b, 2u, attr, val);
}

static void nvinfo_hword(sk_bfp b, uint8_t attr, uint16_t val)
{
    nvinfo_hdr(b, 3u, attr, val);
}


static void nvinfo_u32s(sk_bfp b, uint8_t attr, sk_cu32p vals, size_t n)
{
    if (n > 0x3FFFu)
        abort();
    nvinfo_hdr(b, 4u, attr, (uint16_t)(n * 4u));
    for (size_t i = 0u; i < n; ++i)
        skl2_buf_push_u32(b, vals[i]);
}

static void nvinfo_u32(sk_bfp b, uint8_t attr, uint32_t v)
{
    nvinfo_u32s(b, attr, &v, 1u);
}

static void nvinfo_2u32(sk_bfp b, uint8_t attr, uint32_t a, uint32_t c)
{
    uint32_t v[2] = { a, c };
    nvinfo_u32s(b, attr, v, 2u);
}

static void push_insn(sk_bfp b, Skl2Insn in)
{
    skl2_buf_push_u64(b, in.lo);
    skl2_buf_push_u64(b, in.hi);
}

static void push_sym(sk_bfp b, const ElfSymSpec *sym)
{
    skl2_buf_push_u32(b, sym->name);
    skl2_buf_push_u8(b, sym->info);
    skl2_buf_push_u8(b, sym->other);
    skl2_buf_push_u16(b, sym->shndx);
    skl2_buf_push_u64(b, sym->val);
    skl2_buf_push_u64(b, sym->sz);
}

static void push_shdr(sk_bfp b, const ElfSec *sec)
{
    if (!sec) {
        skl2_buf_push_zeros(b, 64u);
        return;
    }
    skl2_buf_push_u32(b, sec->name_off);
    skl2_buf_push_u32(b, sec->type);
    skl2_buf_push_u64(b, sec->flags);
    skl2_buf_push_u64(b, 0u);
    skl2_buf_push_u64(b, sec->offset);
    skl2_buf_push_u64(b, sec->size);
    skl2_buf_push_u32(b, sec->link);
    skl2_buf_push_u32(b, sec->info);
    skl2_buf_push_u64(b, sec->align);
    skl2_buf_push_u64(b, sec->entsize);
}

static void push_phdr(sk_bfp b, const ElfPhdrSpec *ph)
{
    skl2_buf_push_u32(b, ph->ptype);
    skl2_buf_push_u32(b, ph->pflags);
    skl2_buf_push_u64(b, ph->poff);
    skl2_buf_push_u64(b, 0u);
    skl2_buf_push_u64(b, 0u);
    skl2_buf_push_u64(b, ph->filesz);
    skl2_buf_push_u64(b, ph->memsz);
    skl2_buf_push_u64(b, ph->palign);
}

int32_t sklc_arch_info(sk_cstr arch, sk_u32p out_flags, sk_cstrp out_canon, sk_u32p out_sm)
{
    static const struct {
        sk_ch *alias, *canon;
        uint32_t flags, sm;
    } kArch[12] = {
        { "sm121", "sm_121a", 0x06007902u, 121u },
        { "sm121a", "sm_121a", 0x06007902u, 121u },
        { "sm_121", "sm_121a", 0x06007902u, 121u },
        { "sm_121a", "sm_121a", 0x06007902u, 121u },
        { "sm120", "sm_120a", 0x06007802u, 120u },
        { "sm120a", "sm_120a", 0x06007802u, 120u },
        { "sm_120", "sm_120a", 0x06007802u, 120u },
        { "sm_120a", "sm_120a", 0x06007802u, 120u },
        { "metal", "metal4.0", 0u, 40u },
        { "metal4", "metal4.0", 0u, 40u },
        { "metal4.0", "metal4.0", 0u, 40u },
        { "metal.apple10", "metal4.0", 0u, 40u }
    };
    if (!arch)
        return 0;
    for (size_t i = 0u; i < 12u; ++i) {
        if (!skl2_streq(arch, kArch[i].alias))
            continue;
        if (out_flags)
            *out_flags = kArch[i].flags;
        if (out_canon)
            *out_canon = kArch[i].canon;
        if (out_sm)
            *out_sm = kArch[i].sm;
        return 1;
    }
    return 0;
}

static void push_nv_note(sk_bfp out, uint32_t type, sk_cvp desc, size_t dlen)
{
    static sk_ch kVendor[12] = "NVIDIA Corp";
    skl2_buf_push_u32(out, (uint32_t)sizeof kVendor);
    skl2_buf_push_u32(out, (uint32_t)dlen);
    skl2_buf_push_u32(out, type);
    skl2_buf_push(out, kVendor, sizeof kVendor);
    skl2_buf_push(out, desc, dlen);
}

static void build_tkinfo_note(sk_cstr canon_arch, sk_bfp out)
{
    char opts[64];
    snprintf(opts, sizeof opts, "-arch %s -m 64 ", canon_arch);
    sk_cstr strs[4] = {
        "sklc",
        "Cuda compilation tools, release 13.0, V13.0.88",
        "Build sklc-4.0",
        opts
    };
    size_t lens[4];
    uint32_t off = 1u;
    Skl2Buf desc;
    skl2_buf_init(&desc);
    for (size_t i = 0u; i < 4u; ++i)
        lens[i] = strlen(strs[i]) + 1u;
    skl2_buf_push_u32(&desc, 2u);
    skl2_buf_push_u32(&desc, 0u);
    for (size_t i = 0u; i < 4u; ++i) {
        skl2_buf_push_u32(&desc, off);
        off += (uint32_t)lens[i];
    }
    skl2_buf_push_u8(&desc, 0u);
    for (size_t i = 0u; i < 4u; ++i)
        skl2_buf_push(&desc, strs[i], lens[i]);
    while ((desc.len & 3u))
        skl2_buf_push_u8(&desc, 0u);
    push_nv_note(out, 2000u, desc.data, desc.len);
    skl2_buf_free(&desc);
}



static uint32_t add_sec(sk_cubinbuildct_p ctx, const ElfSecSpec *sp)
{
    if (ctx->slen >= ctx->scap) {
        size_t ncap = ctx->scap > 0u ? ctx->scap + ctx->scap : 32u;
        ctx->secs = skl2_xrealloc(ctx->secs, ncap * sizeof(ElfSec));
        ctx->scap = ncap;
    }
    uint32_t idx = SK_U32(ctx->slen + 1u);
    ElfSec *s = &ctx->secs[ctx->slen++];
    memset(s, 0, sizeof *s);
    s->idx = idx;
    s->name_off = strtab_add(&ctx->shstr, sp->name);
    s->type = sp->type;
    s->flags = sp->flags;
    skl2_buf_init(&s->data);
    if (sp->dlen > 0u)
        skl2_buf_push(&s->data, sp->data, sp->dlen);
    s->size = sp->type == 8u ? sp->nobits_size : (uint64_t)sp->dlen;
    s->link = sp->link;
    s->info = sp->info;
    s->align = sp->align;
    s->entsize = sp->entsize;
    return idx;
}

static void sec_set(ElfSec *s, sk_cbfp src)
{
    skl2_buf_push(&s->data, src->data, src->len);
    s->size = src->len;
}


static uint32_t add_cubin_compat_sec(sk_cubinbuildct_p ctx)
{
    Skl2Buf compat;
    skl2_buf_init(&compat);
    nvinfo_byte(&compat, 0x09u, 1u);
    nvinfo_byte(&compat, 0x02u, 1u);
    nvinfo_byte(&compat, 0x05u, 5u);
    nvinfo_hword(&compat, 0x07u, 0x0101u);
    nvinfo_byte(&compat, 0x03u, 0u);
    nvinfo_byte(&compat, 0x06u, 1u);
    uint64_t z8 = ctx->sm_num == 120u ? 0x50ull : 0ull;
    {
        uint16_t in_len_ = (uint16_t)sizeof z8;
        nvinfo_hdr((&compat), 4u, 0x0Bu, in_len_);
        skl2_buf_push((&compat), (&z8), in_len_);
    }
    uint32_t compat_idx = add_sec(ctx, &(ElfSecSpec){
        ".nv.compat", 0x70000086u, 0u, compat.data, compat.len, 0u, 0u, 4u, 0u, 0u
    });
    skl2_buf_free(&compat);
    return compat_idx;
}

static void init_cubin_base_secs(sk_cubinbuildct_p ctx)
{
    strtab_init(&ctx->shstr);
    strtab_init(&ctx->strtab);
    ctx->shstr_idx = add_sec(ctx, &(ElfSecSpec){ ".shstrtab", 3u, 0u, NULL, 0u, 0u, 0u, 1u, 0u, 0u });
    ctx->strtab_idx = add_sec(ctx, &(ElfSecSpec){ ".strtab", 3u, 0u, NULL, 0u, 0u, 0u, 1u, 0u, 0u });
    ctx->symtab_idx = add_sec(ctx, &(ElfSecSpec){
        ".symtab", 2u, 0u, NULL, 0u, ctx->strtab_idx, 1u, 8u, 24u, 0u
    });
    Skl2Buf tkb, cub;
    skl2_buf_init(&tkb);
    skl2_buf_init(&cub);
    build_tkinfo_note(ctx->canon_arch, &tkb);
    {
Skl2Buf _i92_desc;
    skl2_buf_init(&_i92_desc);
    skl2_buf_push_u16(&_i92_desc, 2u);
    skl2_buf_push_u16(&_i92_desc, (uint16_t)(ctx->sm_num));
    skl2_buf_push_u32(&_i92_desc, 130u);
    push_nv_note((&cub), 1000u, _i92_desc.data, _i92_desc.len);
    skl2_buf_free(&_i92_desc);
}
    uint32_t tk_idx = add_sec(ctx, &(ElfSecSpec){
        ".note.nv.tkinfo", 7u, 0x02000000u, tkb.data, tkb.len, 0u, 0u, 4u, 0u, 0u
    });
    uint32_t cu_idx = add_sec(ctx, &(ElfSecSpec){
        ".note.nv.cuinfo", 7u, 0x01000040u, cub.data, cub.len, tk_idx, 0u, 4u, 0u, 0u
    });
    ctx->nvinfo_idx = add_sec(ctx, &(ElfSecSpec){
        ".nv.info", 0x70000000u, 0u, NULL, 0u, ctx->symtab_idx, 0u, 4u, 0u, 0u
    });
    ctx->secs[cu_idx - 1u].info = add_cubin_compat_sec(ctx);
    skl2_buf_free(&tkb);
    skl2_buf_free(&cub);
    skl2_buf_init(&ctx->sym_locals);
    skl2_buf_init(&ctx->sym_globals);
    skl2_buf_init(&ctx->nvinfo_global);
    push_sym(&ctx->sym_locals, &(ElfSymSpec){ 0u, 0u, 0u, 0u, 0u, 0u });
    ctx->local_count = 1u;
}

static void prep_cubin_kernels(sk_cubinbuildct_p ctx, Skl2KernelImage *const *images)
{
    char sname[512];
    ctx->prep = SK_ZNEW(ctx->count, PrepKernel);
    for (size_t i = 0u; i < ctx->count; ++i) {
        sk_ckip k = images[i];
        sk_prepkernel_p pk = &ctx->prep[i];
        pk->k = k;
        skl2_buf_init(&pk->code);
        pk->exit_offs = skl2_xmalloc(k->insn_count * sizeof(uint32_t));
        for (size_t j = 0u; j < k->insn_count; ++j) {
            if ((k->insns[j].lo & 0xFFFull) == 0x94Dull)
                pk->exit_offs[pk->exit_count++] = SK_U32(j * 16u);
            push_insn(&pk->code, k->insns[j]);
        }
        push_insn(&pk->code, isa_bra_self());
        while ((pk->code.len % 128u) != 0u)
            push_insn(&pk->code, isa_nop_pad());
        pk->const0_size = ISA_C0_PARAM_BASE + k->param_bytes;
        fmt_sec_name(ctx->err, sname, sizeof sname, ".nv.info.", k->name);
        pk->info_k_idx = add_sec(ctx, &(ElfSecSpec){
            sname, 0x70000000u, 0x40u, NULL, 0u, ctx->symtab_idx, 0u, 4u, 0u, 0u
        });
    }
}

static void emit_cubin_const_syms(sk_cubinbuildct_p ctx)
{
    char sname[512];
    for (size_t i = 0u; i < ctx->count; ++i) {
        sk_prepkernel_p pk = &ctx->prep[i];
        fmt_sec_name(ctx->err, sname, sizeof sname, ".nv.constant0.", pk->k->name);
        sk_u8p zbuf = SK_Z1(pk->const0_size);
        pk->const0_idx = add_sec(ctx, &(ElfSecSpec){
            sname, 1u, 0x2u | 0x40u,
            zbuf, pk->const0_size, 0u, pk->text_idx, 4u, 0u, 0u
        });
        skl2_xfree(zbuf);
        pk->const0_sym = ctx->local_count++;
        push_sym(&ctx->sym_locals, &(ElfSymSpec){
            strtab_add(&ctx->strtab, sname), 0x03u, 0u, (uint16_t)pk->const0_idx, 0u, 0u
        });
    }
    for (size_t i = 0u; i < ctx->count; ++i) {
        sk_prepkernel_p pk = &ctx->prep[i];
        pk->func_sym = ctx->local_count + (uint32_t)i;
        push_sym(&ctx->sym_globals, &(ElfSymSpec){
            strtab_add(&ctx->strtab, pk->k->name), 0x12u, 0x10u,
            (uint16_t)pk->text_idx, 0u, (uint64_t)pk->code.len
        });
        ctx->secs[pk->text_idx - 1u].info = pk->func_sym;
    }
}

static void emit_cubin_kernel_secs(sk_cubinbuildct_p ctx)
{
    char sname[512];
    for (size_t i = 0u; i < ctx->count; ++i) {
        sk_prepkernel_p pk = &ctx->prep[i];
        fmt_sec_name(ctx->err, sname, sizeof sname, ".text.", pk->k->name);
        pk->text_idx = add_sec(ctx, &(ElfSecSpec){
            sname, 1u, 0x2u | 0x4u,
            pk->code.data, pk->code.len, ctx->symtab_idx, 0u, 128u, 0u, 0u
        });
        ctx->secs[pk->info_k_idx - 1u].info = pk->text_idx;
        push_sym(&ctx->sym_locals, &(ElfSymSpec){
            strtab_add(&ctx->strtab, sname), 0x03u, 0u, (uint16_t)pk->text_idx, 0u, 0u
        });
        ctx->local_count++;
    }
    for (size_t i = 0u; i < ctx->count; ++i) {
        sk_prepkernel_p pk = &ctx->prep[i];
        if (pk->k->smem_bytes > 0u) {
            fmt_sec_name(ctx->err, sname, sizeof sname, ".nv.shared.", pk->k->name);
            pk->smem_idx = add_sec(ctx, &(ElfSecSpec){
                sname, 8u, 0x1u | 0x2u | 0x40u,
                NULL, 0u, 0u, pk->text_idx, 16u, 0u, pk->k->smem_bytes
            });
        }
    }
    emit_cubin_const_syms(ctx);
}

static void emit_kernel_param_nvinfo(sk_ckip k, sk_bfp info_k)
{
    for (size_t o = k->param_count; o > 0u; --o) {
        size_t ord = o - 1u;
        sk_cpmp pm = &k->params[ord];
        uint32_t is_ptr = skl2_streq(pm->kind, "ptr") ? 5u : 0u,
            fw = ((pm->bytes & 0x3FFFu) << 18u) | (0x1Fu << 12u) | ((is_ptr & 0xFu) << 8u);
        nvinfo_hdr(info_k, 4u, 0x17u, 12u);
        skl2_buf_push_u32(info_k, 0u);
        skl2_buf_push_u16(info_k, (uint16_t)ord);
        skl2_buf_push_u16(info_k, (uint16_t)pm->offset);
        skl2_buf_push_u32(info_k, fw);
    }
}

static void emit_kernel_nvinfo(sk_cubinbuildct_p ctx, const PrepKernel *pk)
{
    size_t exit_count_ = pk->exit_count;
    sk_ckip k = pk->k;
    nvinfo_2u32(&ctx->nvinfo_global, 0x2Fu, pk->func_sym, k->registers);
    nvinfo_2u32(&ctx->nvinfo_global, 0x11u, pk->func_sym, k->stack_bytes);
    nvinfo_2u32(&ctx->nvinfo_global, 0x12u, pk->func_sym, k->stack_bytes);
    Skl2Buf info_k;
    skl2_buf_init(&info_k);
    nvinfo_u32(&info_k, 0x37u, 130u);
    emit_kernel_param_nvinfo(k, &info_k);
    if (k->has_cluster) {
        nvinfo_hdr(&info_k, 1u, 0x3Eu, 0u);
        nvinfo_u32s(&info_k, 0x3Du, k->cluster, 3u);
    }
    nvinfo_hword(&info_k, 0x50u, 0u);
    nvinfo_hword(&info_k, 0x1Bu, 0x00FFu);
    if (k->barriers > 0u)
        nvinfo_byte(&info_k, 0x4Cu, (uint8_t)k->barriers);
    nvinfo_hword(&info_k, 0x5Fu, 0x0101u);
    nvinfo_byte(&info_k, 0x4Au, 0u);
    if (exit_count_ > 0x3FFFu)
        skl2_fail(ctx->err, "E_ELF", "<elf>", 1, "kernel %s exit offset count %zu exceeds .nv.info limit",
            k->name, exit_count_);
    if (exit_count_ > 0u)
        nvinfo_u32s(&info_k, 0x1Cu, pk->exit_offs, exit_count_);
    uint32_t mt[3] = { k->max_threads, 1u, 1u };
    nvinfo_u32s(&info_k, 0x05u, mt, 3u);
    nvinfo_hword(&info_k, 0x19u, (uint16_t)k->param_bytes);
    nvinfo_hdr(&info_k, 4u, 0x0Au, 8u);
    skl2_buf_push_u32(&info_k, pk->const0_sym);
    skl2_buf_push_u16(&info_k, (uint16_t)ISA_C0_PARAM_BASE);
    skl2_buf_push_u16(&info_k, (uint16_t)k->param_bytes);
    nvinfo_u32(&info_k, 0x36u, 0u);
    sec_set(&ctx->secs[pk->info_k_idx - 1u], &info_k);
    skl2_buf_free(&info_k);
}

static void finalize_cubin_tables(sk_cubinbuildct_p ctx)
{
    for (size_t i = 0u; i < ctx->count; ++i)
        emit_kernel_nvinfo(ctx, &ctx->prep[i]);
    sec_set(&ctx->secs[ctx->nvinfo_idx - 1u], &ctx->nvinfo_global);
    skl2_buf_free(&ctx->nvinfo_global);
    ElfSec *symsec = &ctx->secs[ctx->symtab_idx - 1u];
    skl2_buf_push(&symsec->data, ctx->sym_locals.data, ctx->sym_locals.len);
    skl2_buf_push(&symsec->data, ctx->sym_globals.data, ctx->sym_globals.len);
    symsec->size = ctx->sym_locals.len + ctx->sym_globals.len;
    symsec->info = ctx->local_count;
    skl2_buf_free(&ctx->sym_locals);
    skl2_buf_free(&ctx->sym_globals);
    sec_set(&ctx->secs[ctx->strtab_idx - 1u], &ctx->strtab.buf);
    sec_set(&ctx->secs[ctx->shstr_idx - 1u], &ctx->shstr.buf);
}

typedef struct CubinPhdrSpans {
    int32_t has_text, has_smem, has_const;
    uint64_t t0, t1, smem_off, smem_max, c0, c1;
} CubinPhdrSpans;

static void record_cubin_phdr_sec(const ElfSec *s, CubinPhdrSpans *sp)
{
    uint64_t offset_ = s->offset, size_ = s->size;
    if ((s->flags & 0x4u)) {
        if (!sp->has_text) {
            sp->t0 = offset_;
            sp->has_text = 1;
        }
        sp->t1 = offset_ + size_;
        return;
    }
    if (s->type == 8u) {
        if (!sp->has_smem) {
            sp->smem_off = offset_;
            sp->has_smem = 1;
        }
        if (size_ > sp->smem_max)
            sp->smem_max = size_;
        return;
    }
    if ((s->flags & 0x2u)) {
        if (!sp->has_const) {
            sp->c0 = offset_;
            sp->has_const = 1;
        }
        sp->c1 = offset_ + size_;
    }
}

static uint16_t emit_cubin_phdrs(const CubinBuildCtx *ctx, sk_bfp out_cubin, size_t phoff)
{
    CubinPhdrSpans sp = { 0 };
    for (size_t i = 0u; i < ctx->slen; ++i)
        record_cubin_phdr_sec(&ctx->secs[i], &sp);
    uint16_t phnum = (uint16_t)(2 + sp.has_text + sp.has_smem + sp.has_const);
    uint64_t ph_bytes = (uint64_t)phnum * 56u;
    push_phdr(out_cubin, &(ElfPhdrSpec){ 6u, 4u, (uint64_t)phoff, ph_bytes, ph_bytes, 8u });
    push_phdr(out_cubin, &(ElfPhdrSpec){ 1u, 4u, (uint64_t)phoff, ph_bytes, ph_bytes, 8u });
    if (sp.has_text) {
        uint64_t t_sz = sp.t1 - sp.t0;
        push_phdr(out_cubin, &(ElfPhdrSpec){ 1u, 4u | 1u, sp.t0, t_sz, t_sz, 128u });
    }
    if (sp.has_smem) {
        push_phdr(out_cubin, &(ElfPhdrSpec){ 1u, 4u | 2u, sp.smem_off, 0u, sp.smem_max, 16u });
    }
    if (sp.has_const) {
        push_phdr(out_cubin, &(ElfPhdrSpec){ 1u, 4u, sp.c0, sp.c1 - sp.c0, sp.c1 - sp.c0, 8u });
    }
    return phnum;
}

static void write_cubin_binary(sk_cubinbuildct_p ctx, sk_bfp out_cubin)
{
    size_t slen_ = ctx->slen;
    if (slen_ + 1u > 0xFFFFu)
        skl2_fail(ctx->err, "E_ELF", "<elf>", 1, "section count %zu exceeds ELF16 limit", slen_ + 1u);
    skl2_buf_push_zeros(out_cubin, 64u);
    for (size_t i = 0u; i < slen_; ++i) {
        ctx->secs[i].offset = (uint64_t)align_buf(out_cubin, (size_t)ctx->secs[i].align);
        if (ctx->secs[i].type != 8u && ctx->secs[i].data.len > 0u)
            skl2_buf_push(out_cubin, ctx->secs[i].data.data, ctx->secs[i].data.len);
    }
    size_t shoff = align_buf(out_cubin, sizeof(uint64_t));
    push_shdr(out_cubin, NULL);
    for (size_t i = 0u; i < slen_; ++i)
        push_shdr(out_cubin, &ctx->secs[i]);
    size_t phoff = align_buf(out_cubin, sizeof(uint64_t));
    uint16_t phnum = emit_cubin_phdrs(ctx, out_cubin, phoff);
    static sk_cu8 kIdent[16] = {
        0x7Fu, 'E', 'L', 'F', 2u, 1u, 1u, 0x41u, 8u
    };
    Skl2Buf ehdr;
    skl2_buf_init(&ehdr);
    skl2_buf_push(&ehdr, kIdent, sizeof kIdent);
    skl2_buf_push_u16(&ehdr, 2u);
    skl2_buf_push_u16(&ehdr, 190u);
    skl2_buf_push_u32(&ehdr, 1u);
    skl2_buf_push_u64(&ehdr, 0u);
    skl2_buf_push_u64(&ehdr, (uint64_t)phoff);
    skl2_buf_push_u64(&ehdr, (uint64_t)shoff);
    skl2_buf_push_u32(&ehdr, ctx->e_flags);
    skl2_buf_push_u16(&ehdr, 64u);
    skl2_buf_push_u16(&ehdr, 56u);
    skl2_buf_push_u16(&ehdr, phnum);
    skl2_buf_push_u16(&ehdr, 64u);
    skl2_buf_push_u16(&ehdr, (uint16_t)(slen_ + 1u));
    skl2_buf_push_u16(&ehdr, (uint16_t)ctx->shstr_idx);
    memcpy(out_cubin->data, ehdr.data, ehdr.len);
    skl2_buf_free(&ehdr);
}


void sklc_build_cubin(sk_erp err, Skl2KernelImage *const *images, size_t count, sk_cstr arch, sk_bfp out_cubin)
{
    CubinBuildCtx ctx;
    SK_ZERO(ctx);
    ctx.err = err;
    ctx.count = count;
    char sname[512];
    if (!sklc_arch_info(arch, &ctx.e_flags, &ctx.canon_arch, &ctx.sm_num))
        skl2_fail(ctx.err, "E_ARCH", "<cli>", 1, "unsupported arch: %s", arch);
    if (ctx.count > (0xFFFFu - 8u) / 4u)
        skl2_fail(ctx.err, "E_ELF", "<elf>", 1, "kernel count %zu exceeds ELF16 section limit", ctx.count);
    for (size_t i = 0u; i < ctx.count; ++i) {
        sk_ckip k = images[i];
        if (((uint64_t)ISA_C0_PARAM_BASE + (uint64_t)k->param_bytes) > 0x10000ull || k->param_count > 0xFFFFu
            || k->barriers > 0xFFu)
            skl2_fail(ctx.err, "E_ELF", "<elf>", 1, "kernel %s exceeds ELF metadata bounds", k->name);
        fmt_sec_name(ctx.err, sname, sizeof sname, ".nv.constant0.", k->name);
        for (size_t p = 0u; p < k->param_count; ++p) {
            if (k->params[p].bytes > 0x3FFFu || k->params[p].offset > 0xFFFFu)
                skl2_fail(ctx.err, "E_ELF", "<elf>", 1, "kernel %s param %s exceeds ELF bounds",
                    k->name, k->params[p].name);
        }
    }
    init_cubin_base_secs(&ctx);
    prep_cubin_kernels(&ctx, images);
    emit_cubin_kernel_secs(&ctx);
    finalize_cubin_tables(&ctx);
    write_cubin_binary(&ctx, out_cubin);
    for (size_t i = 0u; i < ctx.count; ++i) {
        skl2_buf_free(&ctx.prep[i].code);
        skl2_xfree(ctx.prep[i].exit_offs);
    }
    skl2_xfree(ctx.prep);
    for (size_t i = 0u; i < ctx.slen; ++i)
        skl2_buf_free(&ctx.secs[i].data);
    skl2_xfree(ctx.secs);
    strtab_free_keys(&ctx.shstr);
    strtab_free_keys(&ctx.strtab);
}

static size_t skip_itanium_prefix(sk_cstr name, size_t len)
{
    size_t idx = 2u;
    if (idx < len && name[idx] == 'N') {
        idx++;
        while (idx < len && strchr("rVKRO", name[idx]) != NULL)
            idx++;
    }
    return idx;
}

static void parse_itanium_leaf(sk_cstr name, size_t len, sk_cstrp out_base, sk_szp out_blen)
{
    size_t idx = skip_itanium_prefix(name, len);
    while (idx < len) {
        if (name[idx] == 'L') {
            idx++;
            continue;
        }
        if (!isdigit((uint8_t)name[idx]))
            break;
        size_t end = idx;
        while (end < len && isdigit((uint8_t)name[end]))
            end++;
        size_t cnt = (size_t)strtoull(name + idx, NULL, 10);
        if (!cnt || len - end < cnt)
            break;
        *out_base = name + end;
        *out_blen = cnt;
        idx = end + cnt;
    }
}

void sklc_nvrm_short_name(sk_cstr name, char out[65])
{
    size_t len = strlen(name);
    if (len <= 64u) {
        memcpy(out, name, len + 1u);
        return;
    }
    sk_cstr base = name;
    size_t blen = len;
    if (len > 2u && name[0] == '_' && name[1] == 'Z')
        parse_itanium_leaf(name, len, &base, &blen);
    char hex[SKL2_SHA256_HEX_LEN];
    skl2_sha256_hex(name, len, hex);
    size_t plen = blen < 51u ? blen : 51u;
    memcpy(out, base, plen);
    out[plen] = '_';
    memcpy(out + plen + 1u, hex, sizeof(char[12]));
    out[plen + 13u] = '\0';
}



static void append_kernel_manifest(sk_bfp out_manifest, sk_ckip k)
{
    sk_cstr name_ = k->name;
    char sn[65];
    sklc_nvrm_short_name(name_, sn);
    skl2_buf_printf(out_manifest,
        "kernel %s short %s registers %u barriers %u stack %u spill_stores 0 spill_loads 0 smem %u\n",
        name_, sn, k->registers, k->barriers, k->stack_bytes, k->smem_bytes);
    for (size_t p = 0u; p < k->param_count; ++p) {
        sk_cpmp pm = &k->params[p];
        skl2_buf_printf(out_manifest, "param %s %zu %s align %u bytes %u offset %u\n",
            name_, p, pm->kind, pm->align, pm->bytes, pm->offset);
    }
    skl2_buf_printf(out_manifest, "bound %s maxntid %u 1 1\n", name_, k->max_threads);
    if (k->has_cluster)
        skl2_buf_printf(out_manifest, "bound %s explicitcluster\nbound %s reqnctapercluster %u %u %u\n",
            name_, name_, k->cluster[0], k->cluster[1], k->cluster[2]);
}

void sklc_build_manifest_req(sk_ct51 *r, sk_bfp out_manifest)
{
    sk_cstr canon = "sm_121a";
    sklc_arch_info(r->arch, NULL, &canon, NULL);
    char src_sha[SKL2_SHA256_HEX_LEN];
    char cub_sha[SKL2_SHA256_HEX_LEN];
    sk_cu8 *sb = r->source_bytes ? r->source_bytes : (sk_cu8 *)"", *cb = r->cubin ? r->cubin : (sk_cu8 *)"";
    skl2_sha256_hex(sb, r->source_len, src_sha);
    skl2_sha256_hex(cb, r->cubin_len, cub_sha);
    skl2_buf_printf(out_manifest, "nvcc sklc-4.0\nflags --arch %s\nsource %s %s\ncubin %s %zu\n",
        canon, r->source_label, src_sha, cub_sha, r->cubin_len);
    sk_kipp sorted = skl2_xmalloc((r->count > 0u ? r->count : 1u) * sizeof(sk_kip));
    for (size_t i = 0u; i < r->count; ++i)
        sorted[i] = r->images[i];
    {
for (size_t _i102_i = 1u; _i102_i < (r->count); ++_i102_i) {
        sk_kip _i102_cur = sorted[_i102_i];
        size_t _i102_j = _i102_i;
        while (_i102_j > 0u && strcmp(sorted[_i102_j - 1u]->name, _i102_cur->name) > 0) {
            sorted[_i102_j] = sorted[_i102_j - 1u];
            --_i102_j;
        }
        sorted[_i102_j] = _i102_cur;
    }
}
    for (size_t i = 0u; i < r->count; ++i)
        append_kernel_manifest(out_manifest, sorted[i]);
    skl2_xfree(sorted);
}

static void push_checked_str(sk_erp err, sk_bfp b, sk_cstr s, size_t n)
{
    sk_cstr val = s ? s : "";
    if (n > 64u || strlen(val) >= n)
        skl2_fail(err, "E_ELF", "<elf>", 1, "bundle header field truncated: %s", val);
    char tmp[64] = { 0 };
    snprintf(tmp, n, "%s", val);
    skl2_buf_push(b, tmp, n);
}

static void build_bundle_kt(sk_erp err, sk_ct52 *r, sk_bfp kt) {
    int32_t bad_cnt = !r->count || r->count > SPARK_SKL2_BUNDLE_MAX_KERNELS;
    if (bad_cnt || !r->manifest_len || !r->cubin_len || r->manifest_len == SIZE_MAX)
        skl2_fail(err, "E_ELF", "<elf>", 1, "bundle kernel/payload counts out of bounds");
    skl2_buf_init(kt);
    for (size_t i = 0u; i < r->count; ++i) {
        skl2_buf_push(kt, r->images[i]->name, strlen(r->images[i]->name));
        skl2_buf_push_u8(kt, 0u);
    }
    if (kt->len > UINT32_MAX) {
        skl2_buf_free(kt);
        skl2_fail(err, "E_ELF", "<elf>", 1, "bundle section size overflow");
    }
}

void sklc_emit_bundle_req(sk_erp err, sk_ct52 *r, sk_bfp out_bundle)
{
    sk_cstr canon = "sm_121a";
    if (!sklc_arch_info(r->arch, NULL, &canon, NULL))
        skl2_fail(err, "E_ARCH", "<cli>", 1, "unsupported arch: %s", r->arch);
    Skl2Buf kt;
    build_bundle_kt(err, r, &kt);
    static sk_cu8 kMagic[SPARK_SKL2_BUNDLE_MAGIC_LEN] = { 'S', 'K', 'L', '2', 'B', 'I', 'N', '\0' };
    size_t base_off = out_bundle->len;
    skl2_buf_push(out_bundle, kMagic, sizeof kMagic);
    skl2_buf_push_u32(out_bundle, SPARK_SKL2_BUNDLE_VERSION);
    skl2_buf_push_u32(out_bundle, (uint32_t)sizeof(SparkSkl2BundleHeader));
    push_checked_str(err, out_bundle, canon, SPARK_SKL2_BUNDLE_ARCH_LEN);
    push_checked_str(err, out_bundle, r->prim_name, SPARK_SKL2_BUNDLE_NAME_LEN);
    push_checked_str(err, out_bundle, r->prim_version, SPARK_SKL2_BUNDLE_VER_LEN);
    skl2_buf_push_zeros(out_bundle, SPARK_SHA256_DIGEST_BYTES);
    skl2_buf_push_u32(out_bundle, (uint32_t)r->count);
    skl2_buf_push_u32(out_bundle, (uint32_t)kt.len);
    skl2_buf_push_u64(out_bundle, (uint64_t)r->manifest_len + 1u);
    skl2_buf_push_u64(out_bundle, (uint64_t)r->cubin_len);
    skl2_buf_push(out_bundle, kt.data, kt.len);
    skl2_buf_push(out_bundle, r->manifest, r->manifest_len);
    skl2_buf_push_u8(out_bundle, 0u);
    skl2_buf_push(out_bundle, r->cubin, r->cubin_len);
    SparkSha256Context sha;
    uint8_t digest[SPARK_SHA256_DIGEST_BYTES];
    SparkSha256Initialize(&sha);
    SparkSha256Update(&sha, out_bundle->data + base_off, out_bundle->len - base_off);
    SparkSha256Finalize(&sha, digest);
    memcpy(out_bundle->data + base_off + offsetof(SparkSkl2BundleHeader, sha256), digest, sizeof digest);
    skl2_buf_free(&kt);
}

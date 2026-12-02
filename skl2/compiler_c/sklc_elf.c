#include "sklc_isa_sm121.h"

enum {
    ELF_CLASS_64 = 2u, ELF_DATA_LE = 1u, ELF_OSABI_CUDA = 0x41u, ELF_ABIVERSION_BLACKWELL = 8u,
    ELF_ET_EXEC = 2u, ELF_EM_CUDA = 190u,
    ELF_SHT_NULL = 0u, ELF_SHT_PROGBITS = 1u, ELF_SHT_SYMTAB = 2u, ELF_SHT_STRTAB = 3u,
    ELF_SHT_NOTE = 7u, ELF_SHT_NOBITS = 8u, ELF_SHT_CUDA_INFO = 0x70000000u, ELF_SHT_CUDA_COMPAT = 0x70000086u,
    ELF_SHF_WRITE = 0x1u, ELF_SHF_ALLOC = 0x2u, ELF_SHF_EXECINSTR = 0x4u, ELF_SHF_INFO_LINK = 0x40u,
    ELF_SHF_NV_CUINFO = 0x01000040u, ELF_SHF_NV_TKINFO = 0x02000000u,
    ELF_PT_LOAD = 1u, ELF_PT_PHDR = 6u, ELF_PF_X = 1u, ELF_PF_W = 2u, ELF_PF_R = 4u,
    ELF_EHDR_SIZE = 64u, ELF_SHDR_SIZE = 64u, ELF_PHDR_SIZE = 56u, ELF_SYM_SIZE = 24u,
    BUNDLE_MAGIC_LEN = 8u, BUNDLE_VERSION = 1u, BUNDLE_ARCH_LEN = 16u,
    BUNDLE_NAME_LEN = 64u, BUNDLE_VER_LEN = 16u, BUNDLE_HDR_BYTES = 168u
};

typedef struct ElfStrTab { Skl2Buf buf; Skl2Map map; } ElfStrTab;

typedef struct ElfSec {
    uint32_t idx, name_off, type, link, info;
    uint64_t flags, size, align, entsize, offset;
    Skl2Buf data;
} ElfSec;

typedef struct PrepKernel {
    const Skl2KernelImage *k;
    Skl2Buf code;
    uint32_t *exit_offs;
    size_t exit_count;
    uint32_t const0_size, info_k_idx, text_idx, smem_idx, const0_idx, const0_sym, func_sym;
} PrepKernel;

static void *elf_xmalloc(size_t n) {
    void *p = malloc(n);
    if (p == NULL) { fprintf(stderr, "skl2c: out of memory\n"); exit(1); }
    return p;
}
static void *elf_xcalloc(size_t cnt, size_t sz) {
    void *p = calloc(cnt, sz);
    if (p == NULL) { fprintf(stderr, "skl2c: out of memory\n"); exit(1); }
    return p;
}
static void fmt_sec_name(Skl2Err *err, char *buf, size_t cap, const char *pfx, const char *name) {
    int n = snprintf(buf, cap, "%s%s", pfx, name);
    if (n < 0 || (size_t)n >= cap) skl2_fail(err, "E_ELF", "<elf>", 1, "section name too long: %s%s", pfx, name);
}

static void strtab_init(ElfStrTab *t) {
    skl2_buf_init(&t->buf); skl2_map_init(&t->map);
    skl2_buf_push_u8(&t->buf, 0u);
    skl2_map_set(&t->map, "", (void *)(uintptr_t)1u);
}

static uint32_t strtab_add(ElfStrTab *t, const char *s) {
    uintptr_t ex = (uintptr_t)skl2_map_get(&t->map, s);
    if (ex != 0u) return (uint32_t)(ex - 1u);
    uint32_t off = (uint32_t)t->buf.len;
    size_t n = strlen(s);
    skl2_buf_push(&t->buf, s, n);
    skl2_buf_push_u8(&t->buf, 0u);
    char *copy = (char *)elf_xmalloc(n + 1u);
    memcpy(copy, s, n + 1u);
    skl2_map_set(&t->map, copy, (void *)(uintptr_t)(off + 1u));
    return off;
}

static void strtab_free_keys(ElfStrTab *t) {
    for (size_t i = 0u; i < t->map.len; ++i)
        if (t->map.order[i][0] != '\0') free((void *)t->map.order[i]);
    skl2_buf_free(&t->buf);
    skl2_map_free(&t->map);
}

static size_t align_buf(Skl2Buf *b, size_t align) {
    size_t off = align <= 1u ? b->len : (b->len + align - 1u) / align * align;
    if (off > b->len) skl2_buf_push_zeros(b, off - b->len);
    return off;
}

static void nvinfo_hdr(Skl2Buf *b, uint8_t fmt, uint8_t attr, uint16_t val) {
    skl2_buf_push_u8(b, fmt); skl2_buf_push_u8(b, attr); skl2_buf_push_u16(b, val);
}

static void nvinfo_byte(Skl2Buf *b, uint8_t attr, uint8_t val) { nvinfo_hdr(b, 2u, attr, val); }
static void nvinfo_hword(Skl2Buf *b, uint8_t attr, uint16_t val) { nvinfo_hdr(b, 3u, attr, val); }
static void nvinfo_val(Skl2Buf *b, uint8_t attr, const void *data, uint16_t len) { nvinfo_hdr(b, 4u, attr, len); skl2_buf_push(b, data, len); }

static void nvinfo_u32s(Skl2Buf *b, uint8_t attr, const uint32_t *vals, size_t n) {
    nvinfo_hdr(b, 4u, attr, (uint16_t)(n * 4u));
    for (size_t i = 0u; i < n; ++i) skl2_buf_push_u32(b, vals[i]);
}

static void nvinfo_u32(Skl2Buf *b, uint8_t attr, uint32_t v) { nvinfo_u32s(b, attr, &v, 1u); }

static void nvinfo_2u32(Skl2Buf *b, uint8_t attr, uint32_t a, uint32_t c) {
    uint32_t v[2] = { a, c };
    nvinfo_u32s(b, attr, v, 2u);
}

static void push_insn(Skl2Buf *b, Skl2Insn in) { skl2_buf_push_u64(b, in.lo); skl2_buf_push_u64(b, in.hi); }

static void push_sym(Skl2Buf *b, uint32_t name, uint8_t info, uint8_t other, uint16_t shndx, uint64_t val, uint64_t sz) {
    skl2_buf_push_u32(b, name); skl2_buf_push_u8(b, info); skl2_buf_push_u8(b, other);
    skl2_buf_push_u16(b, shndx); skl2_buf_push_u64(b, val); skl2_buf_push_u64(b, sz);
}

static void push_shdr(Skl2Buf *b, uint32_t name, uint32_t type, uint64_t flags, uint64_t addr, uint64_t off, uint64_t sz, uint32_t link, uint32_t info, uint64_t align, uint64_t esz) {
    skl2_buf_push_u32(b, name); skl2_buf_push_u32(b, type); skl2_buf_push_u64(b, flags);
    skl2_buf_push_u64(b, addr); skl2_buf_push_u64(b, off); skl2_buf_push_u64(b, sz);
    skl2_buf_push_u32(b, link); skl2_buf_push_u32(b, info); skl2_buf_push_u64(b, align); skl2_buf_push_u64(b, esz);
}

static void push_phdr(Skl2Buf *b, uint32_t ptype, uint32_t pflags, uint64_t poff, uint64_t filesz, uint64_t memsz) {
    skl2_buf_push_u32(b, ptype); skl2_buf_push_u32(b, pflags); skl2_buf_push_u64(b, poff);
    skl2_buf_push_u64(b, 0u); skl2_buf_push_u64(b, 0u); skl2_buf_push_u64(b, filesz);
    skl2_buf_push_u64(b, memsz); skl2_buf_push_u64(b, 8u);
}

static int arch_info(const char *arch, uint32_t *out_flags, const char **out_canon, uint32_t *out_sm) {
    static const struct { const char *a, *b, *c, *d, *canon; uint32_t flags, sm; } kArch[] = {
        { "sm121", "sm121a", "sm_121", "sm_121a", "sm_121a", 0x06007902u, 121u },
        { "sm120", "sm120a", "sm_120", "sm_120a", "sm_120a", 0x06007802u, 120u }
    };
    for (size_t i = 0u; i < 2u; ++i) {
        if (strcmp(arch, kArch[i].a) == 0 || strcmp(arch, kArch[i].b) == 0 ||
            strcmp(arch, kArch[i].c) == 0 || strcmp(arch, kArch[i].d) == 0) {
            *out_flags = kArch[i].flags; *out_canon = kArch[i].canon; *out_sm = kArch[i].sm;
            return 1;
        }
    }
    return 0;
}

static void push_nv_note(Skl2Buf *out, uint32_t type, const void *desc, size_t dlen) {
    static const char kVendor[12] = "NVIDIA Corp";
    skl2_buf_push_u32(out, (uint32_t)sizeof(kVendor));
    skl2_buf_push_u32(out, (uint32_t)dlen);
    skl2_buf_push_u32(out, type);
    skl2_buf_push(out, kVendor, sizeof(kVendor));
    skl2_buf_push(out, desc, dlen);
}

static void build_tkinfo_note(const char *canon_arch, Skl2Buf *out) {
    char opts[64];
    snprintf(opts, sizeof(opts), "-arch %s -m 64 ", canon_arch);
    const char *strs[4] = { "sklc", "Cuda compilation tools, release 13.0, V13.0.88", "Build sklc-4.0", opts };
    size_t lens[4];
    for (size_t i = 0u; i < 4u; ++i) lens[i] = strlen(strs[i]) + 1u;
    Skl2Buf desc; skl2_buf_init(&desc);
    skl2_buf_push_u32(&desc, 2u); skl2_buf_push_u32(&desc, 0u);
    uint32_t off = 1u;
    for (size_t i = 0u; i < 4u; ++i) { skl2_buf_push_u32(&desc, off); off += (uint32_t)lens[i]; }
    skl2_buf_push_u8(&desc, 0u);
    for (size_t i = 0u; i < 4u; ++i) skl2_buf_push(&desc, strs[i], lens[i]);
    while ((desc.len & 3u) != 0u) skl2_buf_push_u8(&desc, 0u);
    push_nv_note(out, 2000u, desc.data, desc.len);
    skl2_buf_free(&desc);
}

static void build_cuinfo_note(uint32_t sm_num, Skl2Buf *out) {
    Skl2Buf desc; skl2_buf_init(&desc);
    skl2_buf_push_u16(&desc, 2u); skl2_buf_push_u16(&desc, (uint16_t)sm_num); skl2_buf_push_u32(&desc, 130u);
    push_nv_note(out, 1000u, desc.data, desc.len);
    skl2_buf_free(&desc);
}

static uint32_t add_sec(ElfSec **secs, size_t *len, size_t *cap, ElfStrTab *shstr, const char *name,
                        uint32_t type, uint64_t flags, const void *data, size_t dlen,
                        uint32_t link, uint32_t info, uint64_t align, uint64_t entsize, uint64_t nobits_size) {
    if (*len >= *cap) {
        size_t ncap = *cap > 0u ? *cap + *cap : 32u;
        ElfSec *ns = (ElfSec *)realloc(*secs, ncap * sizeof(ElfSec));
        if (ns == NULL) { fprintf(stderr, "skl2c: out of memory\n"); exit(1); }
        *secs = ns; *cap = ncap;
    }
    uint32_t idx = (uint32_t)(*len + 1u);
    ElfSec *s = &(*secs)[(*len)++];
    memset(s, 0, sizeof(*s));
    s->idx = idx; s->name_off = strtab_add(shstr, name); s->type = type; s->flags = flags;
    skl2_buf_init(&s->data);
    if (dlen > 0u) skl2_buf_push(&s->data, data, dlen);
    s->size = type == ELF_SHT_NOBITS ? nobits_size : (uint64_t)dlen;
    s->link = link; s->info = info; s->align = align; s->entsize = entsize;
    return idx;
}

static void sec_set(ElfSec *s, const Skl2Buf *src) {
    skl2_buf_push(&s->data, src->data, src->len);
    s->size = src->len;
}

void sklc_build_cubin(Skl2Err *err, Skl2KernelImage *const *images, size_t count, const char *arch, Skl2Buf *out_cubin) {
    uint32_t e_flags = 0u, sm_num = 0u;
    const char *canon_arch = NULL;
    if (!arch_info(arch, &e_flags, &canon_arch, &sm_num))
        skl2_fail(err, "E_ARCH", "<cli>", 1, "unsupported arch: %s", arch);

    ElfStrTab shstr, strtab;
    strtab_init(&shstr); strtab_init(&strtab);
    ElfSec *secs = NULL;
    size_t slen = 0u, scap = 0u;

    uint32_t shstr_idx = add_sec(&secs, &slen, &scap, &shstr, ".shstrtab", ELF_SHT_STRTAB, 0u, NULL, 0u, 0u, 0u, 1u, 0u, 0u);
    uint32_t strtab_idx = add_sec(&secs, &slen, &scap, &shstr, ".strtab", ELF_SHT_STRTAB, 0u, NULL, 0u, 0u, 0u, 1u, 0u, 0u);
    uint32_t symtab_idx = add_sec(&secs, &slen, &scap, &shstr, ".symtab", ELF_SHT_SYMTAB, 0u, NULL, 0u, strtab_idx, 1u, 8u, ELF_SYM_SIZE, 0u);

    Skl2Buf tkb, cub, compat;
    skl2_buf_init(&tkb); skl2_buf_init(&cub); skl2_buf_init(&compat);
    build_tkinfo_note(canon_arch, &tkb);
    build_cuinfo_note(sm_num, &cub);
    uint32_t tkinfo_idx = add_sec(&secs, &slen, &scap, &shstr, ".note.nv.tkinfo", ELF_SHT_NOTE, ELF_SHF_NV_TKINFO, tkb.data, tkb.len, 0u, 0u, 4u, 0u, 0u);
    uint32_t cuinfo_idx = add_sec(&secs, &slen, &scap, &shstr, ".note.nv.cuinfo", ELF_SHT_NOTE, ELF_SHF_NV_CUINFO, cub.data, cub.len, tkinfo_idx, 0u, 4u, 0u, 0u);
    uint32_t nvinfo_idx = add_sec(&secs, &slen, &scap, &shstr, ".nv.info", ELF_SHT_CUDA_INFO, 0u, NULL, 0u, symtab_idx, 0u, 4u, 0u, 0u);

    nvinfo_byte(&compat, 0x09u, 1u); nvinfo_byte(&compat, 0x02u, 1u); nvinfo_byte(&compat, 0x05u, 5u);
    nvinfo_hword(&compat, 0x07u, 0x0101u); nvinfo_byte(&compat, 0x03u, 0u); nvinfo_byte(&compat, 0x06u, 1u);
    uint64_t z8 = 0u;
    nvinfo_val(&compat, 0x0Bu, &z8, (uint16_t)sizeof(z8));
    secs[cuinfo_idx - 1u].info = add_sec(&secs, &slen, &scap, &shstr, ".nv.compat", ELF_SHT_CUDA_COMPAT, 0u, compat.data, compat.len, 0u, 0u, 4u, 0u, 0u);
    skl2_buf_free(&tkb); skl2_buf_free(&cub); skl2_buf_free(&compat);

    Skl2Buf sym_locals, sym_globals, nvinfo_global;
    skl2_buf_init(&sym_locals); skl2_buf_init(&sym_globals); skl2_buf_init(&nvinfo_global);
    push_sym(&sym_locals, 0u, 0u, 0u, 0u, 0u, 0u);
    uint32_t local_count = 1u;

    PrepKernel *prep = (PrepKernel *)elf_xcalloc(count > 0u ? count : 1u, sizeof(PrepKernel));
    char sname[512];
    for (size_t i = 0u; i < count; ++i) {
        const Skl2KernelImage *k = images[i];
        if (k->param_bytes > 0xFFFFu || k->param_count > 0xFFFFu || k->barriers > 0xFFu)
            skl2_fail(err, "E_ELF", "<elf>", 1, "kernel %s exceeds ELF metadata bounds", k->name);
        prep[i].k = k;
        skl2_buf_init(&prep[i].code);
        prep[i].exit_offs = (uint32_t *)elf_xmalloc((k->insn_count > 0u ? k->insn_count : 1u) * sizeof(uint32_t));
        for (size_t j = 0u; j < k->insn_count; ++j) {
            if ((k->insns[j].lo & 0xFFFull) == 0x94Dull) prep[i].exit_offs[prep[i].exit_count++] = (uint32_t)(j * 16u);
            push_insn(&prep[i].code, k->insns[j]);
        }
        push_insn(&prep[i].code, isa_encode_bra(-16, ISA_PT, 0, 0u, 1, 0u));
        while ((prep[i].code.len % 128u) != 0u) push_insn(&prep[i].code, isa_encode_nop(0u, 1, 0u));
        prep[i].const0_size = ISA_C0_PARAM_BASE + k->param_bytes;
        fmt_sec_name(err, sname, sizeof(sname), ".nv.info.", k->name);
        prep[i].info_k_idx = add_sec(&secs, &slen, &scap, &shstr, sname, ELF_SHT_CUDA_INFO, ELF_SHF_INFO_LINK, NULL, 0u, symtab_idx, 0u, 4u, 0u, 0u);
    }
    for (size_t i = 0u; i < count; ++i) {
        fmt_sec_name(err, sname, sizeof(sname), ".text.", prep[i].k->name);
        prep[i].text_idx = add_sec(&secs, &slen, &scap, &shstr, sname, ELF_SHT_PROGBITS, ELF_SHF_ALLOC | ELF_SHF_EXECINSTR,
                                   prep[i].code.data, prep[i].code.len, symtab_idx, 0u, 128u, 0u, 0u);
        secs[prep[i].info_k_idx - 1u].info = prep[i].text_idx;
        push_sym(&sym_locals, strtab_add(&strtab, sname), 0x03u, 0u, (uint16_t)prep[i].text_idx, 0u, 0u);
        local_count++;
    }
    for (size_t i = 0u; i < count; ++i) {
        if (prep[i].k->smem_bytes > 0u) {
            fmt_sec_name(err, sname, sizeof(sname), ".nv.shared.", prep[i].k->name);
            prep[i].smem_idx = add_sec(&secs, &slen, &scap, &shstr, sname, ELF_SHT_NOBITS, ELF_SHF_WRITE | ELF_SHF_ALLOC | ELF_SHF_INFO_LINK,
                                       NULL, 0u, 0u, prep[i].text_idx, 16u, 0u, prep[i].k->smem_bytes);
        }
    }
    for (size_t i = 0u; i < count; ++i) {
        fmt_sec_name(err, sname, sizeof(sname), ".nv.constant0.", prep[i].k->name);
        uint8_t *zbuf = (uint8_t *)elf_xcalloc(prep[i].const0_size > 0u ? prep[i].const0_size : 1u, 1u);
        prep[i].const0_idx = add_sec(&secs, &slen, &scap, &shstr, sname, ELF_SHT_PROGBITS, ELF_SHF_ALLOC | ELF_SHF_INFO_LINK,
                                     zbuf, prep[i].const0_size, 0u, prep[i].text_idx, 4u, 0u, 0u);
        free(zbuf);
        prep[i].const0_sym = local_count++;
        push_sym(&sym_locals, strtab_add(&strtab, sname), 0x03u, 0u, (uint16_t)prep[i].const0_idx, 0u, 0u);
    }
    for (size_t i = 0u; i < count; ++i) {
        prep[i].func_sym = local_count + (uint32_t)i;
        push_sym(&sym_globals, strtab_add(&strtab, prep[i].k->name), 0x12u, 0x10u, (uint16_t)prep[i].text_idx, 0u, (uint64_t)prep[i].code.len);
        secs[prep[i].text_idx - 1u].info = prep[i].func_sym;
    }

    for (size_t i = 0u; i < count; ++i) {
        const Skl2KernelImage *k = prep[i].k;
        uint32_t fsym = prep[i].func_sym;
        nvinfo_2u32(&nvinfo_global, 0x2Fu, fsym, k->registers);
        nvinfo_2u32(&nvinfo_global, 0x11u, fsym, k->stack_bytes);
        nvinfo_2u32(&nvinfo_global, 0x12u, fsym, k->stack_bytes);

        Skl2Buf info_k; skl2_buf_init(&info_k);
        nvinfo_u32(&info_k, 0x37u, 130u);
        for (size_t o = k->param_count; o > 0u; --o) {
            size_t ord = o - 1u;
            const Skl2ParamMeta *pm = &k->params[ord];
            if (pm->bytes > 0x3FFFu || pm->offset > 0xFFFFu)
                skl2_fail(err, "E_ELF", "<elf>", 1, "kernel %s param %s exceeds ELF bounds", k->name, pm->name);
            uint32_t is_ptr = strcmp(pm->kind, "ptr") == 0 ? 5u : 0u;
            uint32_t fw = ((pm->bytes & 0x3FFFu) << 18u) | (0x1Fu << 12u) | ((is_ptr & 0xFu) << 8u);
            nvinfo_hdr(&info_k, 4u, 0x17u, 12u);
            skl2_buf_push_u32(&info_k, 0u); skl2_buf_push_u16(&info_k, (uint16_t)ord);
            skl2_buf_push_u16(&info_k, (uint16_t)pm->offset); skl2_buf_push_u32(&info_k, fw);
        }
        if (k->has_cluster) {
            nvinfo_hdr(&info_k, 1u, 0x3Eu, 0u);
            nvinfo_u32s(&info_k, 0x3Du, k->cluster, 3u);
        }
        nvinfo_hword(&info_k, 0x50u, 0u);
        nvinfo_hword(&info_k, 0x1Bu, 0x00FFu);
        if (k->barriers > 0u) nvinfo_byte(&info_k, 0x4Cu, (uint8_t)k->barriers);
        nvinfo_hword(&info_k, 0x5Fu, 0x0101u);
        nvinfo_byte(&info_k, 0x4Au, 0u);
        if (prep[i].exit_count > 0u) nvinfo_u32s(&info_k, 0x1Cu, prep[i].exit_offs, prep[i].exit_count);
        uint32_t mt[3] = { k->max_threads, 1u, 1u };
        nvinfo_u32s(&info_k, 0x05u, mt, 3u);
        nvinfo_hword(&info_k, 0x19u, (uint16_t)k->param_bytes);
        nvinfo_hdr(&info_k, 4u, 0x0Au, 8u);
        skl2_buf_push_u32(&info_k, prep[i].const0_sym);
        skl2_buf_push_u16(&info_k, (uint16_t)ISA_C0_PARAM_BASE);
        skl2_buf_push_u16(&info_k, (uint16_t)k->param_bytes);
        nvinfo_u32(&info_k, 0x36u, 0u);
        sec_set(&secs[prep[i].info_k_idx - 1u], &info_k);
        skl2_buf_free(&info_k);
    }

    sec_set(&secs[nvinfo_idx - 1u], &nvinfo_global);
    skl2_buf_free(&nvinfo_global);
    skl2_buf_push(&secs[symtab_idx - 1u].data, sym_locals.data, sym_locals.len);
    skl2_buf_push(&secs[symtab_idx - 1u].data, sym_globals.data, sym_globals.len);
    secs[symtab_idx - 1u].size = sym_locals.len + sym_globals.len;
    secs[symtab_idx - 1u].info = local_count;
    skl2_buf_free(&sym_locals); skl2_buf_free(&sym_globals);
    sec_set(&secs[strtab_idx - 1u], &strtab.buf);
    sec_set(&secs[shstr_idx - 1u], &shstr.buf);

    skl2_buf_push_zeros(out_cubin, ELF_EHDR_SIZE);
    for (size_t i = 0u; i < slen; ++i) {
        secs[i].offset = (uint64_t)align_buf(out_cubin, (size_t)secs[i].align);
        if (secs[i].type != ELF_SHT_NOBITS && secs[i].data.len > 0u)
            skl2_buf_push(out_cubin, secs[i].data.data, secs[i].data.len);
    }
    size_t shoff = align_buf(out_cubin, sizeof(uint64_t));
    push_shdr(out_cubin, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    for (size_t i = 0u; i < slen; ++i)
        push_shdr(out_cubin, secs[i].name_off, secs[i].type, secs[i].flags, 0u, secs[i].offset, secs[i].size,
                  secs[i].link, secs[i].info, secs[i].align, secs[i].entsize);
    size_t phoff = align_buf(out_cubin, sizeof(uint64_t));

    int has_text = 0, has_smem = 0, has_const = 0;
    uint64_t t0 = 0u, t1 = 0u, smem_off = 0u, smem_max = 0u, c0 = 0u, c1 = 0u;
    for (size_t i = 0u; i < slen; ++i) {
        if ((secs[i].flags & ELF_SHF_EXECINSTR) != 0u) {
            if (!has_text) { t0 = secs[i].offset; has_text = 1; }
            t1 = secs[i].offset + secs[i].size;
        }
        if (secs[i].type == ELF_SHT_NOBITS) {
            if (!has_smem) { smem_off = secs[i].offset; has_smem = 1; }
            if (secs[i].size > smem_max) smem_max = secs[i].size;
        }
        if ((secs[i].flags & ELF_SHF_ALLOC) != 0u && (secs[i].flags & ELF_SHF_EXECINSTR) == 0u && secs[i].type != ELF_SHT_NOBITS) {
            if (!has_const) { c0 = secs[i].offset; has_const = 1; }
            c1 = secs[i].offset + secs[i].size;
        }
    }
    uint16_t phnum = (uint16_t)(2 + has_text + has_smem + has_const);
    uint64_t ph_bytes = (uint64_t)phnum * ELF_PHDR_SIZE;
    push_phdr(out_cubin, ELF_PT_PHDR, ELF_PF_R, (uint64_t)phoff, ph_bytes, ph_bytes);
    push_phdr(out_cubin, ELF_PT_LOAD, ELF_PF_R, (uint64_t)phoff, ph_bytes, ph_bytes);
    if (has_text) push_phdr(out_cubin, ELF_PT_LOAD, ELF_PF_R | ELF_PF_X, t0, t1 - t0, t1 - t0);
    if (has_smem) push_phdr(out_cubin, ELF_PT_LOAD, ELF_PF_R | ELF_PF_W, smem_off, 0u, smem_max);
    if (has_const) push_phdr(out_cubin, ELF_PT_LOAD, ELF_PF_R, c0, c1 - c0, c1 - c0);

    if (slen + 1u > 0xFFFFu) skl2_fail(err, "E_ELF", "<elf>", 1, "section count %zu exceeds ELF16 limit", slen + 1u);
    static const uint8_t kIdent[16] = { 0x7Fu, 'E', 'L', 'F', ELF_CLASS_64, ELF_DATA_LE, 1u, ELF_OSABI_CUDA, ELF_ABIVERSION_BLACKWELL };
    Skl2Buf ehdr; skl2_buf_init(&ehdr);
    skl2_buf_push(&ehdr, kIdent, sizeof(kIdent));
    skl2_buf_push_u16(&ehdr, ELF_ET_EXEC); skl2_buf_push_u16(&ehdr, ELF_EM_CUDA); skl2_buf_push_u32(&ehdr, 1u);
    skl2_buf_push_u64(&ehdr, 0u); skl2_buf_push_u64(&ehdr, (uint64_t)phoff); skl2_buf_push_u64(&ehdr, (uint64_t)shoff);
    skl2_buf_push_u32(&ehdr, e_flags); skl2_buf_push_u16(&ehdr, ELF_EHDR_SIZE); skl2_buf_push_u16(&ehdr, ELF_PHDR_SIZE);
    skl2_buf_push_u16(&ehdr, phnum); skl2_buf_push_u16(&ehdr, ELF_SHDR_SIZE);
    skl2_buf_push_u16(&ehdr, (uint16_t)(slen + 1u)); skl2_buf_push_u16(&ehdr, (uint16_t)shstr_idx);
    memcpy(out_cubin->data, ehdr.data, ehdr.len);
    skl2_buf_free(&ehdr);

    for (size_t i = 0u; i < count; ++i) { skl2_buf_free(&prep[i].code); free(prep[i].exit_offs); }
    free(prep);
    for (size_t i = 0u; i < slen; ++i) skl2_buf_free(&secs[i].data);
    free(secs);
    strtab_free_keys(&shstr); strtab_free_keys(&strtab);
}

void sklc_nvrm_short_name(const char *name, char out[65]) {
    size_t len = strlen(name);
    if (len <= 64u) { memcpy(out, name, len + 1u); return; }
    const char *base = name;
    size_t blen = len;
    if (len > 2u && name[0] == '_' && name[1] == 'Z') {
        size_t idx = 2u;
        if (idx < len && name[idx] == 'N') {
            idx++;
            while (idx < len && strchr("rVKRO", name[idx]) != NULL) idx++;
        }
        while (idx < len) {
            if (name[idx] == 'L') { idx++; continue; }
            if (!isdigit((unsigned char)name[idx])) break;
            size_t end = idx;
            while (end < len && isdigit((unsigned char)name[end])) end++;
            size_t cnt = (size_t)strtoull(name + idx, NULL, 10);
            if (cnt == 0u || len - end < cnt) break;
            base = name + end; blen = cnt; idx = end + cnt;
        }
    }
    char hex[SKL2_SHA256_HEX_LEN];
    skl2_sha256_hex(name, len, hex);
    snprintf(out, 65u, "%.*s_%.12s", (int)(blen < 51u ? blen : 51u), base, hex);
}

static int cmp_img_name(const void *a, const void *b) {
    return strcmp((*(const Skl2KernelImage *const *)a)->name, (*(const Skl2KernelImage *const *)b)->name);
}

void sklc_build_manifest(Skl2KernelImage *const *images, size_t count, const uint8_t *cubin, size_t cubin_len,
                         const char *source_label, const uint8_t *source_bytes, size_t source_len, const char *arch, Skl2Buf *out_manifest) {
    uint32_t fl = 0u, sm = 0u;
    const char *canon = "sm_121a";
    (void)arch_info(arch, &fl, &canon, &sm);
    char src_sha[SKL2_SHA256_HEX_LEN], cub_sha[SKL2_SHA256_HEX_LEN];
    skl2_sha256_hex(source_bytes != NULL ? source_bytes : (const uint8_t *)"", source_len, src_sha);
    skl2_sha256_hex(cubin != NULL ? cubin : (const uint8_t *)"", cubin_len, cub_sha);
    skl2_buf_printf(out_manifest, "nvcc sklc-4.0\nflags --arch %s\nsource %s %s\ncubin %s %zu\n",
                    canon, source_label, src_sha, cub_sha, cubin_len);
    Skl2KernelImage **sorted = (Skl2KernelImage **)elf_xmalloc((count > 0u ? count : 1u) * sizeof(Skl2KernelImage *));
    for (size_t i = 0u; i < count; ++i) sorted[i] = images[i];
    if (count > 1u) qsort(sorted, count, sizeof(Skl2KernelImage *), cmp_img_name);
    for (size_t i = 0u; i < count; ++i) {
        const Skl2KernelImage *k = sorted[i];
        char sn[65];
        sklc_nvrm_short_name(k->name, sn);
        skl2_buf_printf(out_manifest, "kernel %s short %s registers %u barriers %u stack %u spill_stores 0 spill_loads 0 smem %u\n",
                        k->name, sn, k->registers, k->barriers, k->stack_bytes, k->smem_bytes);
        for (size_t p = 0u; p < k->param_count; ++p)
            skl2_buf_printf(out_manifest, "param %s %zu %s align %u bytes %u offset %u\n",
                            k->name, p, k->params[p].kind, k->params[p].align, k->params[p].bytes, k->params[p].offset);
        skl2_buf_printf(out_manifest, "bound %s maxntid %u 1 1\n", k->name, k->max_threads);
        if (k->has_cluster)
            skl2_buf_printf(out_manifest, "bound %s explicitcluster\nbound %s reqnctapercluster %u %u %u\n",
                            k->name, k->name, k->cluster[0], k->cluster[1], k->cluster[2]);
    }
    free(sorted);
}

static void push_fixed_str(Skl2Err *err, Skl2Buf *b, const char *s, size_t n) {
    char tmp[64];
    if (n > sizeof(tmp)) skl2_fail(err, "E_ELF", "<elf>", 1, "fixed string field %zu exceeds buffer", n);
    memset(tmp, 0, n);
    int w = snprintf(tmp, n, "%s", s != NULL ? s : "");
    if (w < 0 || (size_t)w >= n) skl2_fail(err, "E_ELF", "<elf>", 1, "bundle header field truncated: %s", s != NULL ? s : "");
    skl2_buf_push(b, tmp, n);
}

void sklc_emit_bundle(Skl2Err *err, Skl2KernelImage *const *images, size_t count, const uint8_t *cubin, size_t cubin_len,
                      const char *manifest, size_t manifest_len, const char *arch, const char *prim_name, const char *prim_version, Skl2Buf *out_bundle) {
    uint32_t fl = 0u, sm = 0u;
    const char *canon = "sm_121a";
    if (!arch_info(arch, &fl, &canon, &sm))
        skl2_fail(err, "E_ARCH", "<cli>", 1, "unsupported arch: %s", arch);
    Skl2Buf kt; skl2_buf_init(&kt);
    for (size_t i = 0u; i < count; ++i) {
        skl2_buf_push(&kt, images[i]->name, strlen(images[i]->name));
        skl2_buf_push_u8(&kt, 0u);
    }
    Skl2Sha256 sha;
    uint8_t digest[SKL2_SHA256_BYTES];
    skl2_sha256_init(&sha);
    if (kt.len > 0u) skl2_sha256_update(&sha, kt.data, kt.len);
    if (manifest_len > 0u) skl2_sha256_update(&sha, manifest, manifest_len);
    if (cubin_len > 0u) skl2_sha256_update(&sha, cubin, cubin_len);
    skl2_sha256_final(&sha, digest);

    static const uint8_t kMagic[BUNDLE_MAGIC_LEN] = { 'S', 'K', 'L', '2', 'B', 'I', 'N', '\0' };
    skl2_buf_push(out_bundle, kMagic, sizeof(kMagic));
    skl2_buf_push_u32(out_bundle, BUNDLE_VERSION);
    skl2_buf_push_u32(out_bundle, BUNDLE_HDR_BYTES);
    push_fixed_str(err, out_bundle, canon, BUNDLE_ARCH_LEN);
    push_fixed_str(err, out_bundle, prim_name, BUNDLE_NAME_LEN);
    push_fixed_str(err, out_bundle, prim_version, BUNDLE_VER_LEN);
    skl2_buf_push(out_bundle, digest, sizeof(digest));
    skl2_buf_push_u32(out_bundle, (uint32_t)count);
    skl2_buf_push_u32(out_bundle, (uint32_t)kt.len);
    skl2_buf_push_u64(out_bundle, (uint64_t)manifest_len);
    skl2_buf_push_u64(out_bundle, (uint64_t)cubin_len);
    if (kt.len > 0u) skl2_buf_push(out_bundle, kt.data, kt.len);
    if (manifest_len > 0u) skl2_buf_push(out_bundle, manifest, manifest_len);
    if (cubin_len > 0u) skl2_buf_push(out_bundle, cubin, cubin_len);
    skl2_buf_free(&kt);
}

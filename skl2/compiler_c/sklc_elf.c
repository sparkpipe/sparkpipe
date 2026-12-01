#include "sklc_isa_sm121.h"

enum
{
    ELF_CLASS_64 = 2u,
    ELF_DATA_LE = 1u,
    ELF_OSABI_CUDA = 0x41u,
    ELF_ABIVERSION_BLACKWELL = 8u,
    ELF_ET_EXEC = 2u,
    ELF_EM_CUDA = 190u,

    ELF_SHT_NULL = 0u,
    ELF_SHT_PROGBITS = 1u,
    ELF_SHT_SYMTAB = 2u,
    ELF_SHT_STRTAB = 3u,
    ELF_SHT_NOTE = 7u,
    ELF_SHT_NOBITS = 8u,
    ELF_SHT_CUDA_INFO = 0x70000000u,
    ELF_SHT_CUDA_COMPAT = 0x70000086u,

    ELF_SHF_WRITE = 0x1u,
    ELF_SHF_ALLOC = 0x2u,
    ELF_SHF_EXECINSTR = 0x4u,
    ELF_SHF_INFO_LINK = 0x40u,
    ELF_SHF_NV_CUINFO = 0x01000040u,
    ELF_SHF_NV_TKINFO = 0x02000000u,

    ELF_PT_LOAD = 1u,
    ELF_PT_PHDR = 6u,
    ELF_PF_X = 1u,
    ELF_PF_W = 2u,
    ELF_PF_R = 4u,

    ELF_EHDR_SIZE = 64u,
    ELF_SHDR_SIZE = 64u,
    ELF_PHDR_SIZE = 56u,
    ELF_SYM_SIZE = 24u,

    BUNDLE_MAGIC_LEN = 8u,
    BUNDLE_VERSION = 1u,
    BUNDLE_ARCH_LEN = 16u,
    BUNDLE_NAME_LEN = 64u,
    BUNDLE_VER_LEN = 16u,
    BUNDLE_HDR_BYTES = 168u
};

typedef struct ElfStrTab
{
    Skl2Buf buf;
    Skl2Map map;
} ElfStrTab;

static void strtab_init(ElfStrTab *t)
{
    skl2_buf_init(&t->buf);
    skl2_map_init(&t->map);
    skl2_buf_push_u8(&t->buf, 0u);
    skl2_map_set(&t->map, "", (void *)(uintptr_t)1u);
}

static void strtab_free(ElfStrTab *t)
{
    skl2_buf_free(&t->buf);
    skl2_map_free(&t->map);
}

static uint32_t strtab_add(ElfStrTab *t, const char *s)
{
    uintptr_t ex = (uintptr_t)skl2_map_get(&t->map, s);
    if (ex != 0u) return (uint32_t)(ex - 1u);
    uint32_t off = (uint32_t)t->buf.len;
    size_t n = strlen(s);
    skl2_buf_push(&t->buf, s, n);
    skl2_buf_push_u8(&t->buf, 0u);
    char *copy = (char *)malloc(n + 1u);
    memcpy(copy, s, n + 1u);
    skl2_map_set(&t->map, copy, (void *)(uintptr_t)(off + 1u));
    return off;
}

static void strtab_free_keys(ElfStrTab *t)
{
    for (size_t i = 0u; i < t->map.len; ++i)
    {
        if (t->map.order[i][0] != '\0') free((void *)t->map.order[i]);
    }
    strtab_free(t);
}

static size_t align_up_sz(size_t val, size_t align)
{
    if (align <= 1u) return val;
    return (val + align - 1u) / align * align;
}

static void nvinfo_byte(Skl2Buf *b, uint8_t attr, uint8_t val)
{
    skl2_buf_push_u8(b, 2u);
    skl2_buf_push_u8(b, attr);
    skl2_buf_push_u16(b, (uint16_t)val);
}

static void nvinfo_hword(Skl2Buf *b, uint8_t attr, uint16_t val)
{
    skl2_buf_push_u8(b, 3u);
    skl2_buf_push_u8(b, attr);
    skl2_buf_push_u16(b, val);
}

static void nvinfo_val(Skl2Buf *b, uint8_t attr, const void *data, uint16_t len)
{
    skl2_buf_push_u8(b, 4u);
    skl2_buf_push_u8(b, attr);
    skl2_buf_push_u16(b, len);
    skl2_buf_push(b, data, len);
}

static void nvinfo_u32(Skl2Buf *b, uint8_t attr, uint32_t v)
{
    uint8_t raw[sizeof(uint32_t)];
    raw[0] = (uint8_t)(v & 0xFFu); raw[1] = (uint8_t)((v >> 8u) & 0xFFu);
    raw[2] = (uint8_t)((v >> 16u) & 0xFFu); raw[3] = (uint8_t)((v >> 24u) & 0xFFu);
    nvinfo_val(b, attr, raw, (uint16_t)sizeof(raw));
}

static void nvinfo_2u32(Skl2Buf *b, uint8_t attr, uint32_t a, uint32_t c)
{
    Skl2Buf tmp; skl2_buf_init(&tmp);
    skl2_buf_push_u32(&tmp, a); skl2_buf_push_u32(&tmp, c);
    nvinfo_val(b, attr, tmp.data, (uint16_t)tmp.len);
    skl2_buf_free(&tmp);
}

static void push_sym(Skl2Buf *b, uint32_t st_name, uint8_t st_info, uint8_t st_other, uint16_t st_shndx, uint64_t st_value, uint64_t st_size)
{
    skl2_buf_push_u32(b, st_name);
    skl2_buf_push_u8(b, st_info);
    skl2_buf_push_u8(b, st_other);
    skl2_buf_push_u16(b, st_shndx);
    skl2_buf_push_u64(b, st_value);
    skl2_buf_push_u64(b, st_size);
}

static void push_shdr(Skl2Buf *b, uint32_t name_off, uint32_t type, uint64_t flags, uint64_t addr, uint64_t offset, uint64_t size, uint32_t link, uint32_t info, uint64_t align, uint64_t entsize)
{
    skl2_buf_push_u32(b, name_off);
    skl2_buf_push_u32(b, type);
    skl2_buf_push_u64(b, flags);
    skl2_buf_push_u64(b, addr);
    skl2_buf_push_u64(b, offset);
    skl2_buf_push_u64(b, size);
    skl2_buf_push_u32(b, link);
    skl2_buf_push_u32(b, info);
    skl2_buf_push_u64(b, align);
    skl2_buf_push_u64(b, entsize);
}

static void push_phdr(Skl2Buf *b, uint32_t ptype, uint32_t pflags, uint64_t poff, uint64_t vaddr, uint64_t paddr, uint64_t filesz, uint64_t memsz, uint64_t align)
{
    skl2_buf_push_u32(b, ptype);
    skl2_buf_push_u32(b, pflags);
    skl2_buf_push_u64(b, poff);
    skl2_buf_push_u64(b, vaddr);
    skl2_buf_push_u64(b, paddr);
    skl2_buf_push_u64(b, filesz);
    skl2_buf_push_u64(b, memsz);
    skl2_buf_push_u64(b, align);
}

static int arch_info(const char *arch, uint32_t *out_flags, const char **out_canon, uint32_t *out_sm)
{
    if (strcmp(arch, "sm121") == 0 || strcmp(arch, "sm121a") == 0 || strcmp(arch, "sm_121") == 0 || strcmp(arch, "sm_121a") == 0)
    {
        *out_flags = 0x06007902u; *out_canon = "sm_121a"; *out_sm = 121u; return 1;
    }
    if (strcmp(arch, "sm120") == 0 || strcmp(arch, "sm120a") == 0 || strcmp(arch, "sm_120") == 0 || strcmp(arch, "sm_120a") == 0)
    {
        *out_flags = 0x06007802u; *out_canon = "sm_120a"; *out_sm = 120u; return 1;
    }
    return 0;
}

static void build_tkinfo_note(const char *canon_arch, Skl2Buf *out)
{
    const char *tool = "sklc";
    const char *ver = "Cuda compilation tools, release 13.0, V13.0.88";
    const char *bld = "Build sklc-4.0";
    char opts[64];
    snprintf(opts, sizeof(opts), "-arch %s -m 64 ", canon_arch);
    size_t lt = strlen(tool) + 1u;
    size_t lv = strlen(ver) + 1u;
    size_t lb = strlen(bld) + 1u;
    size_t lo = strlen(opts) + 1u;
    Skl2Buf desc; skl2_buf_init(&desc);
    skl2_buf_push_u32(&desc, 2u);
    skl2_buf_push_u32(&desc, 0u);
    skl2_buf_push_u32(&desc, 1u);
    skl2_buf_push_u32(&desc, (uint32_t)(1u + lt));
    skl2_buf_push_u32(&desc, (uint32_t)(1u + lt + lv));
    skl2_buf_push_u32(&desc, (uint32_t)(1u + lt + lv + lb));
    skl2_buf_push_u8(&desc, 0u);
    skl2_buf_push(&desc, tool, lt);
    skl2_buf_push(&desc, ver, lv);
    skl2_buf_push(&desc, bld, lb);
    skl2_buf_push(&desc, opts, lo);
    while ((desc.len & 3u) != 0u) skl2_buf_push_u8(&desc, 0u);
    static const char kVendor[12] = "NVIDIA Corp";
    skl2_buf_push_u32(out, (uint32_t)sizeof(kVendor));
    skl2_buf_push_u32(out, (uint32_t)desc.len);
    skl2_buf_push_u32(out, 2000u);
    skl2_buf_push(out, kVendor, sizeof(kVendor));
    skl2_buf_push(out, desc.data, desc.len);
    skl2_buf_free(&desc);
}

static void build_cuinfo_note(uint32_t sm_num, Skl2Buf *out)
{
    Skl2Buf desc; skl2_buf_init(&desc);
    skl2_buf_push_u16(&desc, 2u);
    skl2_buf_push_u16(&desc, (uint16_t)sm_num);
    skl2_buf_push_u32(&desc, 130u);
    static const char kVendor[12] = "NVIDIA Corp";
    skl2_buf_push_u32(out, (uint32_t)sizeof(kVendor));
    skl2_buf_push_u32(out, (uint32_t)desc.len);
    skl2_buf_push_u32(out, 1000u);
    skl2_buf_push(out, kVendor, sizeof(kVendor));
    skl2_buf_push(out, desc.data, desc.len);
    skl2_buf_free(&desc);
}

typedef struct ElfSec
{
    uint32_t idx;
    uint32_t name_off;
    uint32_t type;
    uint64_t flags;
    Skl2Buf data;
    uint64_t size;
    uint32_t link;
    uint32_t info;
    uint64_t align;
    uint64_t entsize;
    uint64_t offset;
} ElfSec;

typedef struct PrepKernel
{
    const Skl2KernelImage *k;
    Skl2Buf code;
    uint32_t *exit_offs;
    size_t exit_count;
    uint32_t const0_size;
    uint32_t info_k_idx;
    uint32_t text_idx;
    uint32_t smem_idx;
    uint32_t const0_idx;
    uint32_t const0_sym;
    uint32_t func_sym;
} PrepKernel;

static uint32_t add_sec(ElfSec **secs, size_t *len, size_t *cap, ElfStrTab *shstr, const char *name,
                        uint32_t type, uint64_t flags, const void *data, size_t dlen,
                        uint32_t link, uint32_t info, uint64_t align, uint64_t entsize, uint64_t nobits_size)
{
    if (*len >= *cap)
    {
        size_t ncap = *cap > 0u ? *cap + *cap : 32u;
        ElfSec *ns = (ElfSec *)realloc(*secs, ncap * sizeof(ElfSec));
        if (ns == NULL) { fprintf(stderr, "skl2c: out of memory\n"); exit(1); }
        *secs = ns;
        *cap = ncap;
    }
    uint32_t idx = (uint32_t)(*len + 1u);
    ElfSec *s = &(*secs)[(*len)++];
    memset(s, 0, sizeof(*s));
    s->idx = idx;
    s->name_off = strtab_add(shstr, name);
    s->type = type;
    s->flags = flags;
    skl2_buf_init(&s->data);
    if (dlen > 0u) skl2_buf_push(&s->data, data, dlen);
    s->size = type == ELF_SHT_NOBITS ? nobits_size : (uint64_t)dlen;
    s->link = link;
    s->info = info;
    s->align = align;
    s->entsize = entsize;
    return idx;
}

void sklc_build_cubin(Skl2Err *err, Skl2KernelImage *const *images, size_t count, const char *arch, Skl2Buf *out_cubin)
{
    uint32_t e_flags = 0u, sm_num = 0u;
    const char *canon_arch = NULL;
    if (!arch_info(arch, &e_flags, &canon_arch, &sm_num))
        skl2_fail(err, "E_ARCH", "<cli>", 1, "unsupported arch: %s", arch);

    ElfStrTab shstr, strtab;
    strtab_init(&shstr);
    strtab_init(&strtab);
    ElfSec *secs = NULL;
    size_t slen = 0u, scap = 0u;

    uint32_t shstr_idx = add_sec(&secs, &slen, &scap, &shstr, ".shstrtab", ELF_SHT_STRTAB, 0u, NULL, 0u, 0u, 0u, 1u, 0u, 0u);
    uint32_t strtab_idx = add_sec(&secs, &slen, &scap, &shstr, ".strtab", ELF_SHT_STRTAB, 0u, NULL, 0u, 0u, 0u, 1u, 0u, 0u);
    uint32_t symtab_idx = add_sec(&secs, &slen, &scap, &shstr, ".symtab", ELF_SHT_SYMTAB, 0u, NULL, 0u, strtab_idx, 1u, 8u, ELF_SYM_SIZE, 0u);

    Skl2Buf tkb, cub;
    skl2_buf_init(&tkb); skl2_buf_init(&cub);
    build_tkinfo_note(canon_arch, &tkb);
    build_cuinfo_note(sm_num, &cub);
    uint32_t tkinfo_idx = add_sec(&secs, &slen, &scap, &shstr, ".note.nv.tkinfo", ELF_SHT_NOTE, ELF_SHF_NV_TKINFO, tkb.data, tkb.len, 0u, 0u, 4u, 0u, 0u);
    uint32_t cuinfo_idx = add_sec(&secs, &slen, &scap, &shstr, ".note.nv.cuinfo", ELF_SHT_NOTE, ELF_SHF_NV_CUINFO, cub.data, cub.len, tkinfo_idx, 0u, 4u, 0u, 0u);
    skl2_buf_free(&tkb); skl2_buf_free(&cub);

    uint32_t nvinfo_idx = add_sec(&secs, &slen, &scap, &shstr, ".nv.info", ELF_SHT_CUDA_INFO, 0u, NULL, 0u, symtab_idx, 0u, 4u, 0u, 0u);
    Skl2Buf compat; skl2_buf_init(&compat);
    nvinfo_byte(&compat, 0x09u, 1u);
    nvinfo_byte(&compat, 0x02u, 1u);
    nvinfo_byte(&compat, 0x05u, 5u);
    nvinfo_hword(&compat, 0x07u, 0x0101u);
    nvinfo_byte(&compat, 0x03u, 0u);
    nvinfo_byte(&compat, 0x06u, 1u);
    uint64_t z8 = 0u;
    nvinfo_val(&compat, 0x0Bu, &z8, (uint16_t)sizeof(z8));
    secs[cuinfo_idx - 1u].info = add_sec(&secs, &slen, &scap, &shstr, ".nv.compat", ELF_SHT_CUDA_COMPAT, 0u, compat.data, compat.len, 0u, 0u, 4u, 0u, 0u);
    skl2_buf_free(&compat);

    Skl2Buf sym_locals, sym_globals;
    skl2_buf_init(&sym_locals); skl2_buf_init(&sym_globals);
    push_sym(&sym_locals, 0u, 0u, 0u, 0u, 0u, 0u);
    uint32_t local_count = 1u;

    PrepKernel *prep = (PrepKernel *)calloc(count > 0u ? count : 1u, sizeof(PrepKernel));
    char sname[512];
    for (size_t i = 0u; i < count; ++i)
    {
        const Skl2KernelImage *k = images[i];
        prep[i].k = k;
        skl2_buf_init(&prep[i].code);
        prep[i].exit_offs = (uint32_t *)malloc((k->insn_count > 0u ? k->insn_count : 1u) * sizeof(uint32_t));
        for (size_t j = 0u; j < k->insn_count; ++j)
        {
            if ((k->insns[j].lo & 0xFFFull) == 0x94Dull)
                prep[i].exit_offs[prep[i].exit_count++] = (uint32_t)(j * 16u);
            skl2_buf_push_u64(&prep[i].code, k->insns[j].lo);
            skl2_buf_push_u64(&prep[i].code, k->insns[j].hi);
        }
        Skl2Insn bra = isa_encode_bra(-16, ISA_PT, 0, 0u, 1, 0u);
        skl2_buf_push_u64(&prep[i].code, bra.lo);
        skl2_buf_push_u64(&prep[i].code, bra.hi);
        while ((prep[i].code.len % 128u) != 0u)
        {
            Skl2Insn nop = isa_encode_nop(0u, 1, 0u);
            skl2_buf_push_u64(&prep[i].code, nop.lo);
            skl2_buf_push_u64(&prep[i].code, nop.hi);
        }
        prep[i].const0_size = ISA_C0_PARAM_BASE + k->param_bytes;
        snprintf(sname, sizeof(sname), ".nv.info.%s", k->name);
        prep[i].info_k_idx = add_sec(&secs, &slen, &scap, &shstr, sname, ELF_SHT_CUDA_INFO, ELF_SHF_INFO_LINK, NULL, 0u, symtab_idx, 0u, 4u, 0u, 0u);
    }
    for (size_t i = 0u; i < count; ++i)
    {
        snprintf(sname, sizeof(sname), ".text.%s", prep[i].k->name);
        prep[i].text_idx = add_sec(&secs, &slen, &scap, &shstr, sname, ELF_SHT_PROGBITS, ELF_SHF_ALLOC | ELF_SHF_EXECINSTR,
                                   prep[i].code.data, prep[i].code.len, symtab_idx, 0u, 128u, 0u, 0u);
        secs[prep[i].info_k_idx - 1u].info = prep[i].text_idx;
        push_sym(&sym_locals, strtab_add(&strtab, sname), 0x03u, 0u, (uint16_t)prep[i].text_idx, 0u, 0u);
        local_count++;
    }
    for (size_t i = 0u; i < count; ++i)
    {
        if (prep[i].k->smem_bytes > 0u)
        {
            snprintf(sname, sizeof(sname), ".nv.shared.%s", prep[i].k->name);
            prep[i].smem_idx = add_sec(&secs, &slen, &scap, &shstr, sname, ELF_SHT_NOBITS, ELF_SHF_WRITE | ELF_SHF_ALLOC | ELF_SHF_INFO_LINK,
                                       NULL, 0u, 0u, prep[i].text_idx, 16u, 0u, prep[i].k->smem_bytes);
        }
    }
    for (size_t i = 0u; i < count; ++i)
    {
        snprintf(sname, sizeof(sname), ".nv.constant0.%s", prep[i].k->name);
        uint8_t *zbuf = (uint8_t *)calloc(prep[i].const0_size > 0u ? prep[i].const0_size : 1u, 1u);
        prep[i].const0_idx = add_sec(&secs, &slen, &scap, &shstr, sname, ELF_SHT_PROGBITS, ELF_SHF_ALLOC | ELF_SHF_INFO_LINK,
                                     zbuf, prep[i].const0_size, 0u, prep[i].text_idx, 4u, 0u, 0u);
        free(zbuf);
        prep[i].const0_sym = local_count;
        push_sym(&sym_locals, strtab_add(&strtab, sname), 0x03u, 0u, (uint16_t)prep[i].const0_idx, 0u, 0u);
        local_count++;
    }
    uint32_t global_count = 0u;
    for (size_t i = 0u; i < count; ++i)
    {
        prep[i].func_sym = local_count + global_count;
        push_sym(&sym_globals, strtab_add(&strtab, prep[i].k->name), 0x12u, 0x10u, (uint16_t)prep[i].text_idx, 0u, (uint64_t)prep[i].code.len);
        secs[prep[i].text_idx - 1u].info = prep[i].func_sym;
        global_count++;
    }

    Skl2Buf nvinfo_global;
    skl2_buf_init(&nvinfo_global);
    for (size_t i = 0u; i < count; ++i)
    {
        const Skl2KernelImage *k = prep[i].k;
        uint32_t fsym = prep[i].func_sym;
        nvinfo_2u32(&nvinfo_global, 0x2Fu, fsym, k->registers);
        nvinfo_2u32(&nvinfo_global, 0x11u, fsym, k->stack_bytes);
        nvinfo_2u32(&nvinfo_global, 0x12u, fsym, k->stack_bytes);

        Skl2Buf info_k; skl2_buf_init(&info_k);
        nvinfo_u32(&info_k, 0x37u, 130u);
        for (size_t o = k->param_count; o > 0u; --o)
        {
            size_t ord = o - 1u;
            const Skl2ParamMeta *pm = &k->params[ord];
            uint32_t is_ptr = strcmp(pm->kind, "ptr") == 0 ? 5u : 0u;
            uint32_t fw = ((pm->bytes & 0x3FFFu) << 18u) | (0x1Fu << 12u) | ((is_ptr & 0xFu) << 8u);
            Skl2Buf pt; skl2_buf_init(&pt);
            skl2_buf_push_u32(&pt, 0u);
            skl2_buf_push_u16(&pt, (uint16_t)ord);
            skl2_buf_push_u16(&pt, (uint16_t)pm->offset);
            skl2_buf_push_u32(&pt, fw);
            nvinfo_val(&info_k, 0x17u, pt.data, (uint16_t)pt.len);
            skl2_buf_free(&pt);
        }
        if (k->has_cluster)
        {
            skl2_buf_push_u8(&info_k, 1u);
            skl2_buf_push_u8(&info_k, 0x3Eu);
            skl2_buf_push_u16(&info_k, 0u);
            Skl2Buf ct; skl2_buf_init(&ct);
            skl2_buf_push_u32(&ct, k->cluster[0]);
            skl2_buf_push_u32(&ct, k->cluster[1]);
            skl2_buf_push_u32(&ct, k->cluster[2]);
            nvinfo_val(&info_k, 0x3Du, ct.data, (uint16_t)ct.len);
            skl2_buf_free(&ct);
        }
        nvinfo_hword(&info_k, 0x50u, 0u);
        nvinfo_hword(&info_k, 0x1Bu, 0x00FFu);
        if (k->barriers > 0u) nvinfo_byte(&info_k, 0x4Cu, (uint8_t)k->barriers);
        nvinfo_hword(&info_k, 0x5Fu, 0x0101u);
        nvinfo_byte(&info_k, 0x4Au, 0u);
        if (prep[i].exit_count > 0u)
        {
            Skl2Buf et; skl2_buf_init(&et);
            for (size_t e = 0u; e < prep[i].exit_count; ++e) skl2_buf_push_u32(&et, prep[i].exit_offs[e]);
            nvinfo_val(&info_k, 0x1Cu, et.data, (uint16_t)et.len);
            skl2_buf_free(&et);
        }
        Skl2Buf mt; skl2_buf_init(&mt);
        skl2_buf_push_u32(&mt, k->max_threads); skl2_buf_push_u32(&mt, 1u); skl2_buf_push_u32(&mt, 1u);
        nvinfo_val(&info_k, 0x05u, mt.data, (uint16_t)mt.len);
        skl2_buf_free(&mt);
        nvinfo_hword(&info_k, 0x19u, (uint16_t)k->param_bytes);
        Skl2Buf pb; skl2_buf_init(&pb);
        skl2_buf_push_u32(&pb, prep[i].const0_sym);
        skl2_buf_push_u16(&pb, (uint16_t)ISA_C0_PARAM_BASE);
        skl2_buf_push_u16(&pb, (uint16_t)k->param_bytes);
        nvinfo_val(&info_k, 0x0Au, pb.data, (uint16_t)pb.len);
        skl2_buf_free(&pb);
        nvinfo_u32(&info_k, 0x36u, 0u);
        skl2_buf_push(&secs[prep[i].info_k_idx - 1u].data, info_k.data, info_k.len);
        secs[prep[i].info_k_idx - 1u].size = info_k.len;
        skl2_buf_free(&info_k);
    }

    skl2_buf_push(&secs[nvinfo_idx - 1u].data, nvinfo_global.data, nvinfo_global.len);
    secs[nvinfo_idx - 1u].size = nvinfo_global.len;
    skl2_buf_free(&nvinfo_global);

    skl2_buf_push(&secs[symtab_idx - 1u].data, sym_locals.data, sym_locals.len);
    skl2_buf_push(&secs[symtab_idx - 1u].data, sym_globals.data, sym_globals.len);
    secs[symtab_idx - 1u].size = sym_locals.len + sym_globals.len;
    secs[symtab_idx - 1u].info = local_count;
    skl2_buf_free(&sym_locals); skl2_buf_free(&sym_globals);

    skl2_buf_push(&secs[strtab_idx - 1u].data, strtab.buf.data, strtab.buf.len);
    secs[strtab_idx - 1u].size = strtab.buf.len;
    skl2_buf_push(&secs[shstr_idx - 1u].data, shstr.buf.data, shstr.buf.len);
    secs[shstr_idx - 1u].size = shstr.buf.len;

    skl2_buf_push_zeros(out_cubin, ELF_EHDR_SIZE);
    for (size_t i = 0u; i < slen; ++i)
    {
        size_t off = align_up_sz(out_cubin->len, (size_t)secs[i].align);
        if (off > out_cubin->len) skl2_buf_push_zeros(out_cubin, off - out_cubin->len);
        secs[i].offset = (uint64_t)off;
        if (secs[i].type != ELF_SHT_NOBITS && secs[i].data.len > 0u)
            skl2_buf_push(out_cubin, secs[i].data.data, secs[i].data.len);
    }
    size_t shoff = align_up_sz(out_cubin->len, sizeof(uint64_t));
    if (shoff > out_cubin->len) skl2_buf_push_zeros(out_cubin, shoff - out_cubin->len);
    push_shdr(out_cubin, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    for (size_t i = 0u; i < slen; ++i)
        push_shdr(out_cubin, secs[i].name_off, secs[i].type, secs[i].flags, 0u, secs[i].offset, secs[i].size,
                  secs[i].link, secs[i].info, secs[i].align, secs[i].entsize);
    size_t phoff = align_up_sz(out_cubin->len, sizeof(uint64_t));
    if (phoff > out_cubin->len) skl2_buf_push_zeros(out_cubin, phoff - out_cubin->len);

    int has_text = 0, has_smem = 0, has_const = 0;
    uint64_t t0 = 0u, t1 = 0u, smem_off = 0u, smem_max = 0u, c0 = 0u, c1 = 0u;
    for (size_t i = 0u; i < slen; ++i)
    {
        if ((secs[i].flags & ELF_SHF_EXECINSTR) != 0u)
        {
            if (!has_text) { t0 = secs[i].offset; has_text = 1; }
            t1 = secs[i].offset + secs[i].size;
        }
        if (secs[i].type == ELF_SHT_NOBITS)
        {
            if (!has_smem) { smem_off = secs[i].offset; has_smem = 1; }
            if (secs[i].size > smem_max) smem_max = secs[i].size;
        }
        if ((secs[i].flags & ELF_SHF_ALLOC) != 0u && (secs[i].flags & ELF_SHF_EXECINSTR) == 0u && secs[i].type != ELF_SHT_NOBITS)
        {
            if (!has_const) { c0 = secs[i].offset; has_const = 1; }
            c1 = secs[i].offset + secs[i].size;
        }
    }
    uint16_t phnum = (uint16_t)(2 + has_text + has_smem + has_const);
    uint64_t ph_bytes = (uint64_t)phnum * ELF_PHDR_SIZE;
    push_phdr(out_cubin, ELF_PT_PHDR, ELF_PF_R, (uint64_t)phoff, 0u, 0u, ph_bytes, ph_bytes, 8u);
    push_phdr(out_cubin, ELF_PT_LOAD, ELF_PF_R, (uint64_t)phoff, 0u, 0u, ph_bytes, ph_bytes, 8u);
    if (has_text) push_phdr(out_cubin, ELF_PT_LOAD, ELF_PF_R | ELF_PF_X, t0, 0u, 0u, t1 - t0, t1 - t0, 8u);
    if (has_smem) push_phdr(out_cubin, ELF_PT_LOAD, ELF_PF_R | ELF_PF_W, smem_off, 0u, 0u, 0u, smem_max, 8u);
    if (has_const) push_phdr(out_cubin, ELF_PT_LOAD, ELF_PF_R, c0, 0u, 0u, c1 - c0, c1 - c0, 8u);

    Skl2Buf ehdr; skl2_buf_init(&ehdr);
    static const uint8_t kIdent[16] = {
        0x7Fu, 'E', 'L', 'F', ELF_CLASS_64, ELF_DATA_LE, 1u, ELF_OSABI_CUDA, ELF_ABIVERSION_BLACKWELL,
        0u, 0u, 0u, 0u, 0u, 0u, 0u
    };
    skl2_buf_push(&ehdr, kIdent, sizeof(kIdent));
    skl2_buf_push_u16(&ehdr, ELF_ET_EXEC);
    skl2_buf_push_u16(&ehdr, ELF_EM_CUDA);
    skl2_buf_push_u32(&ehdr, 1u);
    skl2_buf_push_u64(&ehdr, 0u);
    skl2_buf_push_u64(&ehdr, (uint64_t)phoff);
    skl2_buf_push_u64(&ehdr, (uint64_t)shoff);
    skl2_buf_push_u32(&ehdr, e_flags);
    skl2_buf_push_u16(&ehdr, ELF_EHDR_SIZE);
    skl2_buf_push_u16(&ehdr, ELF_PHDR_SIZE);
    skl2_buf_push_u16(&ehdr, phnum);
    skl2_buf_push_u16(&ehdr, ELF_SHDR_SIZE);
    skl2_buf_push_u16(&ehdr, (uint16_t)(slen + 1u));
    skl2_buf_push_u16(&ehdr, (uint16_t)shstr_idx);
    memcpy(out_cubin->data, ehdr.data, ehdr.len);
    skl2_buf_free(&ehdr);

    for (size_t i = 0u; i < count; ++i) { skl2_buf_free(&prep[i].code); free(prep[i].exit_offs); }
    free(prep);
    for (size_t i = 0u; i < slen; ++i) skl2_buf_free(&secs[i].data);
    free(secs);
    strtab_free_keys(&shstr);
    strtab_free_keys(&strtab);
}

void sklc_nvrm_short_name(const char *name, char out[65])
{
    size_t len = strlen(name);
    if (len <= 64u)
    {
        memcpy(out, name, len + 1u);
        return;
    }
    const char *base = name;
    size_t blen = len;
    if (len > 2u && name[0] == '_' && name[1] == 'Z')
    {
        size_t idx = 2u;
        if (idx < len && name[idx] == 'N')
        {
            idx++;
            while (idx < len && strchr("rVKRO", name[idx]) != NULL) idx++;
        }
        while (idx < len)
        {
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
    size_t pfx = blen < 51u ? blen : 51u;
    snprintf(out, 65u, "%.*s_%.12s", (int)pfx, base, hex);
}

static int cmp_img_name(const void *a, const void *b)
{
    const Skl2KernelImage *ia = *(const Skl2KernelImage *const *)a;
    const Skl2KernelImage *ib = *(const Skl2KernelImage *const *)b;
    return strcmp(ia->name, ib->name);
}

void sklc_build_manifest(Skl2KernelImage *const *images, size_t count, const uint8_t *cubin, size_t cubin_len,
                         const char *source_label, const uint8_t *source_bytes, size_t source_len, const char *arch, Skl2Buf *out_manifest)
{
    uint32_t fl = 0u, sm = 0u;
    const char *canon = "sm_121a";
    (void)arch_info(arch, &fl, &canon, &sm);
    char src_sha[SKL2_SHA256_HEX_LEN], cub_sha[SKL2_SHA256_HEX_LEN];
    skl2_sha256_hex(source_bytes != NULL ? source_bytes : (const uint8_t *)"", source_len, src_sha);
    skl2_sha256_hex(cubin != NULL ? cubin : (const uint8_t *)"", cubin_len, cub_sha);
    skl2_buf_printf(out_manifest, "nvcc sklc-4.0\nflags --arch %s\nsource %s %s\ncubin %s %zu\n",
                    canon, source_label, src_sha, cub_sha, cubin_len);
    Skl2KernelImage **sorted = (Skl2KernelImage **)malloc((count > 0u ? count : 1u) * sizeof(Skl2KernelImage *));
    for (size_t i = 0u; i < count; ++i) sorted[i] = images[i];
    if (count > 1u) qsort(sorted, count, sizeof(Skl2KernelImage *), cmp_img_name);
    for (size_t i = 0u; i < count; ++i)
    {
        const Skl2KernelImage *k = sorted[i];
        char sn[65];
        sklc_nvrm_short_name(k->name, sn);
        skl2_buf_printf(out_manifest, "kernel %s short %s registers %u barriers %u stack %u spill_stores 0 spill_loads 0 smem %u\n",
                        k->name, sn, k->registers, k->barriers, k->stack_bytes, k->smem_bytes);
        for (size_t p = 0u; p < k->param_count; ++p)
        {
            skl2_buf_printf(out_manifest, "param %s %zu %s align %u bytes %u offset %u\n",
                            k->name, p, k->params[p].kind, k->params[p].align, k->params[p].bytes, k->params[p].offset);
        }
        skl2_buf_printf(out_manifest, "bound %s maxntid %u 1 1\n", k->name, k->max_threads);
        if (k->has_cluster)
        {
            skl2_buf_printf(out_manifest, "bound %s explicitcluster\nbound %s reqnctapercluster %u %u %u\n",
                            k->name, k->name, k->cluster[0], k->cluster[1], k->cluster[2]);
        }
    }
    free(sorted);
}

void sklc_emit_bundle(Skl2Err *err, Skl2KernelImage *const *images, size_t count, const uint8_t *cubin, size_t cubin_len,
                      const char *manifest, size_t manifest_len, const char *arch, const char *prim_name, const char *prim_version, Skl2Buf *out_bundle)
{
    uint32_t fl = 0u, sm = 0u;
    const char *canon = "sm_121a";
    if (!arch_info(arch, &fl, &canon, &sm))
        skl2_fail(err, "E_ARCH", "<cli>", 1, "unsupported arch: %s", arch);
    Skl2Buf kt;
    skl2_buf_init(&kt);
    for (size_t i = 0u; i < count; ++i)
    {
        size_t n = strlen(images[i]->name);
        skl2_buf_push(&kt, images[i]->name, n);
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
    char arch_f[BUNDLE_ARCH_LEN];
    char pname_f[BUNDLE_NAME_LEN];
    char pver_f[BUNDLE_VER_LEN];
    memset(arch_f, 0, sizeof(arch_f));
    memset(pname_f, 0, sizeof(pname_f));
    memset(pver_f, 0, sizeof(pver_f));
    snprintf(arch_f, sizeof(arch_f), "%s", canon);
    snprintf(pname_f, sizeof(pname_f), "%s", prim_name != NULL ? prim_name : "");
    snprintf(pver_f, sizeof(pver_f), "%s", prim_version != NULL ? prim_version : "");

    skl2_buf_push(out_bundle, kMagic, sizeof(kMagic));
    skl2_buf_push_u32(out_bundle, BUNDLE_VERSION);
    skl2_buf_push_u32(out_bundle, BUNDLE_HDR_BYTES);
    skl2_buf_push(out_bundle, arch_f, sizeof(arch_f));
    skl2_buf_push(out_bundle, pname_f, sizeof(pname_f));
    skl2_buf_push(out_bundle, pver_f, sizeof(pver_f));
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

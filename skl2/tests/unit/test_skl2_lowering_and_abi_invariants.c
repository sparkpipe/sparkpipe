#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#include "sklc_isa_sm121.h"
#include "sparkpipe/spark_skl2_bundle.h"
#include <assert.h>
#include <sys/stat.h>
#include <unistd.h>

static int ck_err(const char *src, const char *code) {
    Skl2Arena a; Skl2Err e;
    skl2_arena_init(&a); memset(&e, 0, sizeof(e)); e.has_jmp = 1;
    if (setjmp(e.jmp) != 0) {
        int ok = strcmp(e.code, code) == 0 && e.line >= 1;
        skl2_arena_free(&a);
        return ok;
    }
    Skl2Unit *u = skl2_parse_file(&a, &e, src, "t.skl2");
    skl2_check_anti_slop(&a, &e, u, 0);
    Skl2LoweredProg *p = skl2_lower_unit(&a, &e, u, NULL, NULL, 0);
    size_t n = 0u;
    (void)sklc_compile_program(&a, &e, p, 1, &n);
    skl2_arena_free(&a);
    return 0;
}

static Skl2KernelImage *comp1(Skl2Arena *a, Skl2Err *e, const char *src, Skl2Unit **out_u) {
    memset(e, 0, sizeof(*e)); e->has_jmp = 1;
    if (setjmp(e->jmp) != 0) {
        fprintf(stderr, "unexpected compile failure [%s]: %s\n", e->code, e->msg);
        assert(0);
    }
    Skl2Unit *u = skl2_parse_file(a, e, src, "t.skl2");
    skl2_check_anti_slop(a, e, u, 0);
    Skl2LoweredProg *p = skl2_lower_unit(a, e, u, NULL, NULL, 0);
    size_t n = 0u;
    Skl2KernelImage **imgs = sklc_compile_program(a, e, p, 1, &n);
    assert(imgs != NULL && n == 1u);
    if (out_u != NULL) *out_u = u;
    return imgs[0];
}

static void test_skl2_i16_break(void) {
    assert(ck_err("kernel[32,32] k(global u32* o) { break; stg32(o, 1); }", "E_BREAK"));
    assert(ck_err("kernel[32,32] k(global u32* o, global u32* s, u32 n) { pipeline for (reg u32 i = 0; i < n; i += 1) { reg u32 x = ldg32_stream(ptr_add(s, i, 4)); if (x == 0) { break; } stg32(ptr_add(o, i, 4), x); } }", "E_PIPELINE_BREAK"));
}

static void test_skl2_i17_sync_depth(void) {
    char buf[4096];
    int n = snprintf(buf, sizeof(buf),
        "macro m5(p, a) { if (a > 50) { stg32(p, a); if (a > 51) { stg32(p, a); if (a > 52) { stg32(p, a); if (a > 53) { stg32(p, a); reg u32 z = a + 1; stg32(p, z); } } } } }\n"
        "macro m4(p, a) { if (a > 40) { stg32(p, a); if (a > 41) { stg32(p, a); if (a > 42) { stg32(p, a); if (a > 43) { stg32(p, a); m5(p, a); } } } } }\n"
        "macro m3(p, a) { if (a > 30) { stg32(p, a); if (a > 31) { stg32(p, a); if (a > 32) { stg32(p, a); if (a > 33) { stg32(p, a); m4(p, a); } } } } }\n"
        "macro m2(p, a) { if (a > 20) { stg32(p, a); if (a > 21) { stg32(p, a); if (a > 22) { stg32(p, a); if (a > 23) { stg32(p, a); m3(p, a); } } } } }\n"
        "macro m1(p, a) { if (a > 10) { stg32(p, a); if (a > 11) { stg32(p, a); if (a > 12) { stg32(p, a); if (a > 13) { stg32(p, a); m2(p, a); } } } } }\n"
        "kernel[32, 32] too_deep(global u32* o, u32 a) { reg u32 v = a + lane_id(); m1(o, v); }\n");
    assert(n > 0 && (size_t)n < sizeof(buf));
    assert(ck_err(buf, "E_SYNC_DEPTH"));
}

static void test_skl2_i18_bssy_bsync(void) {
    Skl2Arena a; Skl2Err e; skl2_arena_init(&a);
    Skl2KernelImage *img = comp1(&a, &e, "kernel[32,32] k(global u32* o, global u32* s) { reg u32 l = lane_id(); if (l < 16) { stg32(o, ldg32_stream(s)); } else { stg32(ptr_add(o, 1, 4), l); } }", NULL);
    size_t bssy = 0u, bsync = 0u;
    for (size_t i = 0u; i < img->insn_count; ++i) {
        uint64_t op16 = img->insns[i].lo & 0xFFFFull;
        if (op16 == 0x7945ull) bssy++;
        else if (op16 == 0x7941ull) bsync++;
    }
    assert(bssy >= 1u && bssy == bsync);
    skl2_arena_free(&a);
}

static void test_skl2_i19_smem_war(void) {
    assert(ck_err("kernel[64, 32] w(global u32* dst, global u32* src) { shared f32 sr[8]; reg u32 tid = tid_x(); reg u32 wid = warp_id(); reg u32 lane = lane_id(); reg f32 a = u32_as_f32(ldg32_persist(ptr_add(src, tid, 4))); if (lane == 0) { sts32(sr, wid, a); } barrier(); reg f32 sa = lds32(sr, 0) + lds32(sr, 1); reg f32 b = a - sa; if (lane == 0) { sts32(sr, wid, b); } barrier(); if (tid == 0) { stg32(dst, f32_as_u32(lds32(sr, 0))); } }", "E_SMEM_WAR"));
}

static void test_skl2_i20_pdl(void) {
    assert(ck_err("@pdl\nkernel[32,32] k(global u32* d) { stg32(d, 1); acqbulk(); preexit(); }", "E_PDL_HAZARD"));
    Skl2Arena a; Skl2Err e; skl2_arena_init(&a);
    Skl2KernelImage *img = comp1(&a, &e, "@pdl\nkernel[32,32] k(global u32* d, global u32* s) { acqbulk(); stg32(d, ldg32_stream(s)); preexit(); }", NULL);
    int has_acq = 0, has_pre = 0;
    for (size_t i = 0u; i < img->insn_count; ++i) {
        if ((img->insns[i].lo & 0xFFFFull) == 0x782Eull) has_acq = 1;
        if ((img->insns[i].lo & 0xFFFFull) == 0x782Dull) has_pre = 1;
    }
    assert(has_acq && has_pre);
    skl2_arena_free(&a);
}

static void test_skl2_i21_spill(void) {
    assert(ck_err("kernel[128, 16] k(global u32* d, global u32* s) { reg u32 t = tid_x(); reg u32x8 a = ldg256_stream(ptr_add(s, t, 32)); reg u32x8 b = ldg256_stream(ptr_add(s, t+1, 32)); reg u32x8 c = ldg256_stream(ptr_add(s, t+2, 32)); stg32(d, a[0]+b[0]+c[0]); }", "E_REG_SPILL"));
}

static void test_skl2_i22_align(void) {
    Skl2Arena a; Skl2Err e; skl2_arena_init(&a);
    Skl2KernelImage *img = comp1(&a, &e, "kernel[32,32] k(global u32* d, global u32* s) { reg u32x4 v = ldg128_stream(s); stg128(d, v); }", NULL);
    for (size_t i = 0u; i < img->insn_count; ++i)
        if ((img->insns[i].lo & 0xFFFull) == 0x981ull && (img->insns[i].hi & 0x1F00ull) == 0x1D00ull)
            assert((((img->insns[i].lo >> 16u) & 0xFFull) % 4ull) == 0ull);
    skl2_arena_free(&a);
}

static void test_skl2_i23_loop(void) {
    Skl2Arena a; Skl2Err e; skl2_arena_init(&a);
    Skl2KernelImage *img = comp1(&a, &e, "kernel[32,32] k(global u32* d, global u32* s, u32 n) { reg u32 acc = 0; for (reg u32 i = 0; i < n; i += 1) { acc = acc + ldg32_stream(ptr_add(s, i, 4)); } stg32(d, acc); }", NULL);
    assert(img->stack_bytes == 0u);
    skl2_arena_free(&a);
}

static void test_skl2_i24_sentinel(void) {
    assert(ISA_RZ == 0xFFu && ISA_URZ == 0xFFu && ISA_PT == 7u);
}

static void test_skl2_i25_mov(void) {
    Skl2Insn m = isa_encode_mov_i(12u, 0xDEADBEEFu, ISA_PT, 0, 1u, 0u);
    assert(((m.lo >> 16u) & 0xFFull) == 12ull && ((m.lo >> 32u) & 0xFFFFFFFFull) == 0xDEADBEEFull);
}

static void test_skl2_i26_yield(void) {
    assert(((isa_ctrl_bits(0u, 0, 7u, 7u, 0u, 0u) >> 45u) & 1ull) == 0ull);
    assert(((isa_ctrl_bits(12u, 0, 7u, 7u, 0u, 0u) >> 45u) & 1ull) == 0ull);
}

static void test_skl2_i27_scoreboard(void) {
    Skl2Insn l = isa_encode_ldg(4u, 2u, 4u, ISA_LDG_W_32, ISA_CACHE_DEFAULT, 0, ISA_PT, 0, 2u, 7u, 1u, 0u);
    assert(((l.hi >> 46u) & 7ull) == 2ull);
}

static void test_skl2_i28_stall(void) {
    Skl2Insn b = isa_encode_bra(16, 0u, 0, 5u, 0, 0u);
    assert(((b.hi >> 41u) & 0xFull) == 5ull);
}

static void test_skl2_i29_cubin_pad(void) {
    Skl2Arena a; Skl2Err e; skl2_arena_init(&a);
    Skl2KernelImage *img = comp1(&a, &e, "kernel[32,32] k(global u32* o) { stg32(o, 1); }", NULL);
    Skl2Buf cb; skl2_buf_init(&cb);
    sklc_build_cubin(&e, &img, 1u, "sm121", &cb);
    assert(cb.len >= 192u);
    skl2_buf_free(&cb); skl2_arena_free(&a);
}

static void test_skl2_i30_lop3(void) {
    Skl2Arena a; Skl2Err e; skl2_arena_init(&a);
    Skl2KernelImage *img = comp1(&a, &e, "kernel[32,32] k(global u32* o, u32 a, u32 b, u32 c) { stg32(o, (a & b) ^ c); }", NULL);
    int has_lop3 = 0;
    for (size_t i = 0u; i < img->insn_count; ++i)
        if ((img->insns[i].lo & 0xFFFFull) == 0x7212ull || (img->insns[i].lo & 0xFFFFull) == 0x7812ull) has_lop3 = 1;
    assert(has_lop3);
    skl2_arena_free(&a);
}

static void test_skl2_i31_params(void) {
    Skl2Arena a; Skl2Err e; skl2_arena_init(&a);
    Skl2KernelImage *img = comp1(&a, &e, "kernel[32,32] k(global u32* o, u8 a, u64 b, u16 c) { stg32(o, a + u64_lo(b) + c); }", NULL);
    assert(img->param_count == 4u && ISA_C0_PARAM_BASE == 0x380u);
    for (size_t i = 0u; i < img->param_count; ++i) assert((img->params[i].offset % img->params[i].align) == 0u);
    skl2_arena_free(&a);
}

static void test_skl2_i32_arch(void) {
    uint32_t fl = 0u, sm = 0u; const char *cn = NULL;
    assert(sklc_arch_info("sm_121a", &fl, &cn, &sm) && fl == 0x06007902u && sm == 121u);
    assert(!sklc_arch_info("sm_90a", &fl, &cn, &sm));
}

static void test_skl2_i33_short_name(void) {
    char sn[65];
    sklc_nvrm_short_name("extremely_long_kernel_identifier_exceeding_sixty_four_bytes_for_nvrm_driver_limit_check", sn);
    assert(strlen(sn) <= 64u);
}

static void test_skl2_i34_c99_headers(void) {
    Skl2Arena a; Skl2Err e; Skl2Unit *u = NULL;
    skl2_arena_init(&a);
    Skl2KernelImage *img = comp1(&a, &e, "kernel[32,32] k(global u32* o, u32 n) { stg32(o, n + 1); }", &u);
    Skl2Buf hdr; skl2_buf_init(&hdr);
    skl2_emit_c_header(&a, &e, &img, 1u, NULL, "sm_121a", u, &hdr);
    char d[64]; snprintf(d, sizeof(d), "/tmp/skl2_hdr_XXXXXX");
    assert(mkdtemp(d) != NULL);
    char hp[128], cmd[512];
    snprintf(hp, sizeof(hp), "%s/k.h", d);
    FILE *fp = fopen(hp, "wb"); assert(fp != NULL);
    assert(fwrite(hdr.data, 1u, hdr.len, fp) == hdr.len);
    fclose(fp);
    snprintf(cmd, sizeof(cmd), "cc -std=c11 -Wall -Wextra -Werror -pedantic -Iinclude -fsyntax-only -x c %s", hp);
    assert(system(cmd) == 0);
    unlink(hp); rmdir(d);
    skl2_buf_free(&hdr); skl2_arena_free(&a);
}

static void test_skl2_i35_policy(void) {
    assert(ck_err("primitive std.d @v1 { concept = d; variant a { kernel = k; } policy { when bad_v <= 8 => a; default => a; } }\nkernel[32,32] k(global u32* o) { stg32(o, 1); }", "E_POLICY_EXPR"));
}

static void test_skl2_i36_lockfile(void) {
    Skl2Arena a; Skl2Err e; Skl2Buf lj;
    const char *s = "concept d { params = [\"o\"]; }\nprimitive std.d @v1 { concept = d; variant a { kernel = k; } policy { default => a; } }\nmodel M @v1 { hidden = 512; use std.d@v1; }\nkernel[32,32] k(global u32* o) { stg32(o, 1); }";
    skl2_arena_init(&a); memset(&e, 0, sizeof(e)); e.has_jmp = 1; skl2_buf_init(&lj);
    if (setjmp(e.jmp) != 0) assert(0);
    Skl2Unit *u = skl2_parse_file(&a, &e, s, "l.skl2");
    skl2_build_lockfile_json(&a, &e, u, NULL, 0u, &lj);
    char *sha = strstr((char *)lj.data, "\"sha256\"");
    assert(sha != NULL);
    char *q = strchr(sha + 8, '"');
    assert(q != NULL && q[1] != '\0');
    q[1] = (q[1] == '0') ? '1' : '0';
    volatile int caught = 0;
    if (setjmp(e.jmp) == 0) { skl2_verify_lockfile(&a, &e, u, (const char *)lj.data); }
    else { caught = strcmp(e.code, "E_LOCK_MISMATCH") == 0; }
    assert(caught == 1);
    skl2_buf_free(&lj); skl2_arena_free(&a);
}

int main(void) {
    test_skl2_i16_break(); test_skl2_i17_sync_depth(); test_skl2_i18_bssy_bsync();
    test_skl2_i19_smem_war(); test_skl2_i20_pdl(); test_skl2_i21_spill();
    test_skl2_i22_align(); test_skl2_i23_loop(); test_skl2_i24_sentinel();
    test_skl2_i25_mov(); test_skl2_i26_yield(); test_skl2_i27_scoreboard();
    test_skl2_i28_stall(); test_skl2_i29_cubin_pad(); test_skl2_i30_lop3();
    test_skl2_i31_params(); test_skl2_i32_arch(); test_skl2_i33_short_name();
    test_skl2_i34_c99_headers(); test_skl2_i35_policy(); test_skl2_i36_lockfile();
    printf("PASS test_skl2_lowering_and_abi_invariants\n");
    return 0;
}

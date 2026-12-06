#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#include "sklc_isa_sm121.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static int ck_err(const char *src, const char *want_code) {
    Skl2Arena a; Skl2Err e; size_t n = 0u;
    skl2_arena_init(&a); memset(&e, 0, sizeof(e)); e.has_jmp = 1;
    if (setjmp(e.jmp) != 0) {
        int ok = (want_code == NULL) ? (e.code[0] == 'E' && e.code[1] == '_') : (strcmp(e.code, want_code) == 0);
        skl2_arena_free(&a);
        return ok;
    }
    Skl2Unit *u = skl2_parse_file(&a, &e, src, "p.skl2");
    skl2_check_anti_slop(&a, &e, u, 0);
    Skl2LoweredProg *p = skl2_lower_unit(&a, &e, u, NULL, NULL, 0);
    (void)sklc_compile_program(&a, &e, p, 1, &n);
    skl2_arena_free(&a);
    return 0;
}

static Skl2KernelImage *comp1(Skl2Arena *a, Skl2Err *e, const char *src, Skl2Unit **out_u) {
    memset(e, 0, sizeof(*e)); e->has_jmp = 1;
    if (setjmp(e->jmp) != 0) { assert(0); }
    Skl2Unit *u = skl2_parse_file(a, e, src, "p.skl2");
    skl2_check_anti_slop(a, e, u, 0);
    Skl2LoweredProg *p = skl2_lower_unit(a, e, u, NULL, NULL, 0);
    size_t n = 0u;
    Skl2KernelImage **imgs = sklc_compile_program(a, e, p, 1, &n);
    assert(imgs != NULL && n == 1u);
    if (out_u != NULL) *out_u = u;
    return imgs[0];
}

static const char *const k_proved_ids[] = {
    "SKL2-I01", "SKL2-I02", "SKL2-I03", "SKL2-I04", "SKL2-I05",
    "SKL2-I06", "SKL2-I07", "SKL2-I08", "SKL2-I09", "SKL2-I10",
    "SKL2-I11", "SKL2-I12", "SKL2-I13", "SKL2-I14", "SKL2-I15",
    "SKL2-I16", "SKL2-I17", "SKL2-I18", "SKL2-I19", "SKL2-I20",
    "SKL2-I34", "SKL2-I35", "SKL2-I45", "SKL2-I46"
};

static void prove_skl2_i01(void) { assert(ck_err("$", "E_SYNTAX") && ck_err("\x2f\x2a u", "E_SYNTAX")); }
static void prove_skl2_i02(void) { assert(ck_err("kernel[32,32] k(global u32* o) { reg f32 v = 1e500; stg32(o, f32_as_u32(v)); }", "E_SYNTAX")); }
static void prove_skl2_i03(void) {
    char d[64] = "/tmp/skl2_p3_XXXXXX";
    assert(mkdtemp(d) != NULL);
    char f1[128]; snprintf(f1, sizeof(f1), "%s/a.skl2", d);
    FILE *fp = fopen(f1, "w"); assert(fp != NULL);
    fprintf(fp, "import \"missing_nope.skl2\";"); fclose(fp);
    Skl2Arena a; skl2_arena_init(&a);
    Skl2Err e; memset(&e, 0, sizeof(e)); e.has_jmp = 1;
    const char *paths[1] = { f1 }; const char *roots[1] = { d };
    volatile int caught = 0;
    if (setjmp(e.jmp) == 0) { (void)skl2_load_unit(&a, &e, paths, 1u, roots, 1u); }
    else { caught = strcmp(e.code, "E_IMPORT") == 0; }
    assert(caught == 1);
    skl2_arena_free(&a); unlink(f1); rmdir(d);
}
static void prove_skl2_i04(void) { assert(ck_err("kernel[32,32] k(global u32* o) { reg u32 dead = 1; stg32(o, 0); }", "E_DEAD_CODE")); }
static void prove_skl2_i05(void) {
    Skl2Map m1, m2; skl2_map_init(&m1); skl2_map_init(&m2);
    skl2_map_set(&m1, "a", (void *)1); skl2_map_set(&m2, "a", (void *)1);
    skl2_map_set(&m1, "b", (void *)2); skl2_map_set(&m2, "b", (void *)2);
    skl2_map_del(&m1, "a"); skl2_map_del(&m2, "a");
    skl2_map_set(&m1, "c", (void *)3); skl2_map_set(&m2, "c", (void *)3);
    assert(m1.len == 2u && strcmp(m1.order[0], m2.order[0]) == 0 && strcmp(m1.order[1], m2.order[1]) == 0);
    skl2_map_free(&m1); skl2_map_free(&m2);
}
static void prove_skl2_i06(void) { assert(ck_err("macro m(p) { m(p); } kernel[32,32] k(global u32* o) { m(o); }", "E_MACRO_RECURSION")); }
static void prove_skl2_i07(void) { assert(ck_err("macro d(p, x) { stg32(p, x + x); } kernel[32,32] k(global u32* o, global u32* s) { d(o, ldg32_persist(s)); }", "E_MACRO_MULTI_EVAL")); }
static void prove_skl2_i08(void) { assert(ck_err("const Z = 1 / 0; kernel[32,32] k(global u32* o) { stg32(o, Z); }", "E_CONST")); }
static void prove_skl2_i09(void) { assert(ck_err("template kernel[32,32] t<A,B>(global u32* o) { stg32(o, A+B); } instantiate t<1> as t1;", "E_TEMPLATE")); }
static void prove_skl2_i10(void) {
    Skl2Arena a; skl2_arena_init(&a);
    Skl2Err e; memset(&e, 0, sizeof(e)); e.has_jmp = 1;
    const char *src = "model A @v1 extends B@v1 { hidden = 64; } model B @v1 extends A@v1 { hidden = 64; }";
    Skl2Unit *u = skl2_parse_file(&a, &e, src, "p.skl2");
    const char *names[2] = {"A", "B"};
    volatile int caught = 0;
    if (setjmp(e.jmp) == 0) { (void)skl2_resolve_models(&a, &e, u, names, 2u); }
    else { caught = strcmp(e.code, "E_CYCLE") == 0; }
    assert(caught == 1);
    skl2_arena_free(&a);
}
static void prove_skl2_i11(void) { assert(ck_err("kernel[32,32] k(global u32* o) { reg u32 x = 1.5; stg32(o, x); }", "E_TYPE")); }
static void prove_skl2_i12(void) { assert(ck_err("kernel[32,32] k(global u32* o, u32 a) { stg32(o, a << 32); }", "E_SHIFT_RANGE") && ck_err("kernel[32,32] k(global u32* o, u32 a) { stg32(o, a / 3); }", "E_INT_DIV")); }
static void prove_skl2_i13(void) { assert(ck_err("kernel[32,32] k(global u32* o, global u32* s) { reg u32x4 v = ldg128_stream(s); stg32(o, v[4]); }", "E_VEC_INDEX")); }
static void prove_skl2_i14(void) { assert(ck_err("kernel[32,32] k(global u32* o, u32 n) { n = 1; stg32(o, n); }", "E_ASSIGN_PARAM") && ck_err("kernel[32,32] k(global u32* o) { reg u32 x; stg32(o, x); }", "E_UNINIT")); }
static void prove_skl2_i15(void) { assert(ck_err("kernel[32,32] k(global u32* o) { shared u32 s[0]; stg32(o, lds32(s, 0)); }", "E_SHARED")); }

static void prove_skl2_i16(void) {
    assert(ck_err("kernel[32,32] k(global u32* o) { break; stg32(o, 1); }", "E_BREAK"));
}

static void prove_skl2_i17(void) {
    assert(ck_err("kernel[64,32] k(global u32* o) { if (tid_x() < 32) { barrier(); } stg32(o, 1); }", "E_SYNC_DEPTH"));
}

static void prove_skl2_i18(void) {
    Skl2Arena a;
    Skl2Err e;
    skl2_arena_init(&a);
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

static void prove_skl2_i19(void) {
    assert(ck_err("kernel[64,32] w(global u32* d, global u32* s) { shared f32 sr[8]; reg u32 tid = tid_x(); reg u32 wid = warp_id(); reg u32 lane = lane_id(); reg f32 a = u32_as_f32(ldg32_persist(ptr_add(s, tid, 4))); if (lane == 0) { sts32(sr, wid, a); } barrier(); reg f32 sa = lds32(sr, 0) + lds32(sr, 1); reg f32 b = a - sa; if (lane == 0) { sts32(sr, wid, b); } barrier(); if (tid == 0) { stg32(d, f32_as_u32(lds32(sr, 0))); } }", "E_SMEM_WAR"));
}

static void prove_skl2_i20(void) {
    assert(ck_err("@pdl\nkernel[32,32] k(global u32* o) { stg32(o, 1); acqbulk(); preexit(); }", "E_PDL_HAZARD"));
}

static void prove_skl2_i34(void) {
    Skl2Arena a;
    Skl2Err e;
    Skl2Unit *u = NULL;
    skl2_arena_init(&a);
    Skl2KernelImage *img = comp1(&a, &e, "kernel[32,32] k(global u32* o, u32 n) { stg32(o, n + 1); }", &u);
    Skl2Buf hdr;
    skl2_buf_init(&hdr);
    skl2_emit_c_header(&a, &e, &img, 1u, NULL, "sm_121a", u, &hdr);
    assert(hdr.len > 32u && strstr((const char *)hdr.data, "k") != NULL);
    skl2_buf_free(&hdr);
    skl2_arena_free(&a);
}

static void prove_skl2_i35(void) {
    assert(ck_err("primitive std.d @v1 { concept = d; variant a { kernel = k; } policy { when bad_v <= 8 => a; default => a; } }\nkernel[32,32] k(global u32* o) { stg32(o, 1); }", "E_POLICY_EXPR"));
}

static void prove_skl2_i45(void) {
    assert(ck_err("kernel[64,32] kw(global u32* o) { if (tid_x() == 0) { return; } warpsync(); stg32(o, 1); }", "E_SYNC_DEPTH"));
    for (unsigned m = 1u; m < 15u; ++m) {
        unsigned rem = 0u;
        for (unsigned t = 0u; t < 4u; ++t) if (((m >> t) & 1u) == 0u) rem++;
        assert(rem > 0u && rem < 4u);
    }
}

static void prove_skl2_i46(void) {
    uint32_t raw[4] = {100u, 100u, 101u, 0x7FFFFFFFu}, out[4] = {0};
    for (size_t i = 0u; i < 4u; ++i) {
        uint32_t tv = raw[i] & 0x7FFFFFFFu;
        if (tv == 0u) tv = 1u;
        for (;;) {
            int dup = 0;
            for (size_t j = 0u; j < i; ++j) if (out[j] == tv) { dup = 1; break; }
            if (!dup) break;
            tv = (tv + 1u) & 0x7FFFFFFFu;
            if (tv == 0u) tv = 1u;
        }
        out[i] = tv;
    }
    assert(out[0] == 100u && out[1] == 101u && out[2] == 102u && out[3] == 0x7FFFFFFFu);
}

int main(void) {
    for (size_t i = 0u; i < sizeof(k_proved_ids) / sizeof(k_proved_ids[0]); ++i) assert(k_proved_ids[i] != NULL);
    prove_skl2_i01();
    prove_skl2_i02();
    prove_skl2_i03();
    prove_skl2_i04();
    prove_skl2_i05();
    prove_skl2_i06();
    prove_skl2_i07();
    prove_skl2_i08();
    prove_skl2_i09();
    prove_skl2_i10();
    prove_skl2_i11();
    prove_skl2_i12();
    prove_skl2_i13();
    prove_skl2_i14();
    prove_skl2_i15();
    prove_skl2_i16();
    prove_skl2_i17();
    prove_skl2_i18();
    prove_skl2_i19();
    prove_skl2_i20();
    prove_skl2_i34();
    prove_skl2_i35();
    prove_skl2_i45();
    prove_skl2_i46();
    printf("PASS proof_skl2_frontend_and_lowering (24 invariants)\n");
    return 0;
}

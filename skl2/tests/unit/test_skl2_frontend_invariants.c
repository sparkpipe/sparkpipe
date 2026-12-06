#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#include "sklc_isa_sm121.h"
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

static void ck_ok(const char *src) {
    Skl2Arena a; Skl2Err e;
    skl2_arena_init(&a); memset(&e, 0, sizeof(e)); e.has_jmp = 1;
    if (setjmp(e.jmp) != 0) {
        fprintf(stderr, "unexpected error[%s]: %s\n", e.code, e.msg);
        assert(0);
    }
    Skl2Unit *u = skl2_parse_file(&a, &e, src, "t.skl2");
    skl2_check_anti_slop(&a, &e, u, 0);
    Skl2LoweredProg *p = skl2_lower_unit(&a, &e, u, NULL, NULL, 0);
    size_t n = 0u;
    Skl2KernelImage **imgs = sklc_compile_program(&a, &e, p, 1, &n);
    assert(imgs != NULL && n >= 1u);
    skl2_arena_free(&a);
}

static void test_skl2_i01_lexer(void) {
    assert(ck_err("kernel[32,32] k(global u32* o) { stg32(o, \"unterm); }", "E_SYNTAX"));
    assert(ck_err("\x2f\x2a unclosed", "E_SYNTAX"));
    assert(ck_err("$", "E_SYNTAX"));
}

static void test_skl2_i02_literals(void) {
    assert(ck_err("kernel[32,32] k(global u32* o) { reg f32 v = 1e500; stg32(o, f32_as_u32(v)); }", "E_SYNTAX"));
    ck_ok("kernel[32,32] k(global u32* o) { stg32(o, 0xFFu); }");
}

static void test_skl2_i03_imports(void) {
    char d[64]; snprintf(d, sizeof(d), "/tmp/skl2_imp_XXXXXX");
    assert(mkdtemp(d) != NULL);
    char f1[128], f2[128];
    snprintf(f1, sizeof(f1), "%s/a.skl2", d);
    snprintf(f2, sizeof(f2), "%s/b.skl2", d);
    FILE *fp = fopen(f1, "wb"); assert(fp != NULL); fprintf(fp, "import \"b.skl2\";\nkernel[32,32] ka(global u32* o) { stg32(o, 1); }\n"); fclose(fp);
    fp = fopen(f2, "wb"); assert(fp != NULL); fprintf(fp, "import \"a.skl2\";\nkernel[32,32] kb(global u32* o) { stg32(o, 2); }\n"); fclose(fp);
    Skl2Arena a; Skl2Err e;
    const char *paths[1] = { f1 };
    const char *roots[1] = { d };
    skl2_arena_init(&a); memset(&e, 0, sizeof(e)); e.has_jmp = 1;
    if (setjmp(e.jmp) != 0) assert(0);
    Skl2Unit *u = skl2_load_unit(&a, &e, paths, 1u, roots, 1u);
    assert(u != NULL && u->files.len == 2u);
    fp = fopen(f1, "wb"); assert(fp != NULL); fprintf(fp, "import \"missing_nope.skl2\";\n"); fclose(fp);
    volatile int caught = 0;
    if (setjmp(e.jmp) == 0) { (void)skl2_load_unit(&a, &e, paths, 1u, roots, 1u); }
    else { caught = 1; }
    assert(caught == 1 && strcmp(e.code, "E_IMPORT") == 0);
    skl2_arena_free(&a);
    unlink(f1); unlink(f2); rmdir(d);
}

static void test_skl2_i04_anti_slop(void) {
    assert(ck_err("kernel[32,32] k(global u32* o) { reg u32 dead = 1; stg32(o, 1); }", "E_DEAD_CODE"));
    assert(ck_err("kernel[32,32] k(global u32* o) { return; stg32(o, 1); }", "E_DEAD_CODE"));
    assert(ck_err("kernel[32,32] k(global u32* s, global u32* o, u32 n) { reg u32 v = tid_x() < n ? ldg32_persist(s) : 0; stg32(o, v); }", "E_EAGER_TERNARY_MEM"));
}

static void test_skl2_i05_map_order(void) {
    Skl2Map m1, m2; skl2_map_init(&m1); skl2_map_init(&m2);
    skl2_map_set(&m1, "a", (void *)1); skl2_map_set(&m2, "a", (void *)1);
    skl2_map_set(&m1, "b", (void *)2); skl2_map_set(&m2, "b", (void *)2);
    skl2_map_del(&m1, "a"); skl2_map_del(&m2, "a");
    skl2_map_set(&m1, "c", (void *)3); skl2_map_set(&m2, "c", (void *)3);
    assert(m1.len == 2u && m2.len == 2u);
    assert(strcmp(m1.order[0], m2.order[0]) == 0 && strcmp(m1.order[1], m2.order[1]) == 0);
    skl2_map_free(&m1); skl2_map_free(&m2);
}

static void test_skl2_i06_macro_rec(void) {
    assert(ck_err("macro m(p, q) { stg32(p, q); } kernel[32,32] k(global u32* o) { m(o); }", "E_MACRO_ARITY"));
    assert(ck_err("macro r(p) { r(p); } kernel[32,32] k(global u32* o) { r(o); }", "E_MACRO_RECURSION"));
}

static void test_skl2_i07_macro_hygiene(void) {
    assert(ck_err("macro d(p, x) { stg32(p, x + x); } kernel[32,32] k(global u32* s, global u32* o) { d(o, ldg32_persist(s)); }", "E_MACRO_MULTI_EVAL"));
    assert(ck_err("macro inr(p) { stg32(p, t); } macro outr(p) { reg u32 t = 9; inr(p); stg32(p, t); } kernel[32,32] k(global u32* o) { reg u32 t = 1; outr(o); stg32(o, t); }", "E_MACRO_HYGIENE"));
}

static void test_skl2_i08_constexpr(void) {
    assert(ck_err("const Z = 1 / 0; kernel[32,32] k(global u32* o) { stg32(o, Z); }", "E_CONST"));
    assert(ck_err("const A = B; const B = A; kernel[32,32] k(global u32* o) { stg32(o, A); }", "E_CONST"));
    assert(ck_err("const N = 4; kernel[32,32] k(global u32* o) { reg u32 N = 1; stg32(o, N); }", "E_CONST_SHADOW"));
}

static void test_skl2_i09_templates(void) {
    assert(ck_err("template kernel[32,32] t<A,B>(global u32* o) { stg32(o, A+B); } instantiate t<1> as t1;", "E_TEMPLATE"));
    ck_ok("template kernel[32,32] t<A,B>(global u32* o) { stg32(o, A+B); } instantiate t<2,3> as t23;");
}

static void test_skl2_i10_models(void) {
    Skl2Arena a; Skl2Err e;
    const char *ok_m = "concept demo { params = [\"o\"]; }\nprimitive std.demo @v1 { concept = demo; variant a { kernel = k; } policy { default => a; } }\nmodel A @v1 { hidden = 1024; use std.demo@v1; }\nmodel B @v1 extends A@v1 { hidden = 2048; }\nkernel[32,32] k(global u32* o) { stg32(o, 1); }";
    const char *cyc_m = "model A @v1 extends B@v1 { hidden = 1; }\nmodel B @v1 extends A@v1 { hidden = 2; }";
    const char *bad_v = "concept demo { params = [\"o\"]; }\nprimitive std.demo @v1 { concept = demo; variant a { kernel = k; } policy { default => a; } }\nmodel M @v1 { use std.demo@v99; }\nkernel[32,32] k(global u32* o) { stg32(o, 1); }";
    skl2_arena_init(&a); memset(&e, 0, sizeof(e)); e.has_jmp = 1;
    if (setjmp(e.jmp) != 0) assert(0);
    Skl2Unit *u = skl2_parse_file(&a, &e, ok_m, "m.skl2");
    Skl2ModelPlan *mp = skl2_resolve_models(&a, &e, u, NULL, 0u);
    assert(mp != NULL && mp->models.len == 2u);
    volatile int c1 = 0, c2 = 0;
    if (setjmp(e.jmp) == 0) { (void)skl2_resolve_models(&a, &e, skl2_parse_file(&a, &e, cyc_m, "c.skl2"), NULL, 0u); }
    else { c1 = strcmp(e.code, "E_CYCLE") == 0; }
    if (setjmp(e.jmp) == 0) { (void)skl2_resolve_models(&a, &e, skl2_parse_file(&a, &e, bad_v, "v.skl2"), NULL, 0u); }
    else { c2 = strcmp(e.code, "E_VERSION") == 0; }
    assert(c1 == 1 && c2 == 1);
    skl2_arena_free(&a);
}

static void test_skl2_i11_types(void) {
    assert(ck_err("kernel[32,32] k(global u32* o) { reg u32 x = 1.5; stg32(o, x); }", "E_TYPE"));
    assert(ck_err("kernel[32,32] k(global u32* o) { stg32(o); }", "E_ARG_COUNT"));
    assert(ck_err("kernel[32,32] k(global u32* o) { stg32(o, bogus_fn(1)); }", "E_INTRINSIC"));
}

static void test_skl2_i12_shifts_div(void) {
    assert(ck_err("kernel[32,32] k(global u32* o, u32 x) { stg32(o, x << 32); }", "E_SHIFT_RANGE"));
    assert(ck_err("kernel[32,32] k(global u64* o, u64 x) { stg64(o, x << 64); }", "E_SHIFT_RANGE"));
    assert(ck_err("kernel[32,32] k(global u32* o, u32 x) { stg32(o, x / 3); }", "E_INT_DIV"));
}

static void test_skl2_i13_vec_idx(void) {
    assert(ck_err("kernel[32,32] k(global u32* s, global u32* o) { reg u32x4 v = ldg128_stream(s); stg32(o, v[4]); }", "E_VEC_INDEX"));
    assert(ck_err("kernel[32,32] k(global u32* o) { reg u32 a[2]; a[0]=1; a[1]=2; stg32(o, a[2]); }", "E_VEC_INDEX"));
}

static void test_skl2_i14_uninit_param(void) {
    assert(ck_err("kernel[32,32] k(global u32* o, u32 n) { n = 1; stg32(o, n); }", "E_ASSIGN_PARAM"));
    assert(ck_err("kernel[32,32] k(global u32* o) { reg u32 x = 1; reg u32 x = 2; stg32(o, x); }", "E_REDECL"));
    assert(ck_err("kernel[32,32] k(global u32* o) { reg u32 x; stg32(o, x); }", "E_UNINIT"));
}

static void test_skl2_i15_shared_mem(void) {
    assert(ck_err("kernel[32,32] k(global u32* o) { shared u32 s[0]; stg32(o, lds32(s, 0)); }", "E_SHARED"));
    assert(ck_err("kernel[32,32] k(global u32* o) { shared u32 s[40000]; stg32(o, lds32(s, 0)); }", "E_SHARED"));
}

int main(void) {
    test_skl2_i01_lexer(); test_skl2_i02_literals(); test_skl2_i03_imports();
    test_skl2_i04_anti_slop(); test_skl2_i05_map_order(); test_skl2_i06_macro_rec();
    test_skl2_i07_macro_hygiene(); test_skl2_i08_constexpr(); test_skl2_i09_templates();
    test_skl2_i10_models(); test_skl2_i11_types(); test_skl2_i12_shifts_div();
    test_skl2_i13_vec_idx(); test_skl2_i14_uninit_param(); test_skl2_i15_shared_mem();
    printf("PASS test_skl2_frontend_invariants\n");
    return 0;
}

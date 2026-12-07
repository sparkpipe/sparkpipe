#include "sklc_isa_sm121.h"
#include "sparkpipe/spark_skl2_bundle.h"
#include <assert.h>

static int ck_err(const char *src, const char *code) {
    Skl2Arena a; Skl2Err e; int c = 0;
    skl2_arena_init(&a); memset(&e, 0, sizeof e); e.has_jmp = 1;
    if (setjmp(e.jmp) == 0) {
        Skl2Unit *u = skl2_parse_file(&a, &e, src, "t.skl2");
        skl2_check_anti_slop(&a, &e, u, 0);
        Skl2LoweredProg *p = skl2_lower_unit(&a, &e, u, NULL, NULL, 0);
        size_t n = 0; (void)sklc_compile_program(&a, &e, p, 1, &n);
    } else c = 1;
    int ok = c && strcmp(e.code, code) == 0 && e.line >= 1;
    skl2_arena_free(&a); return ok;
}

static void prove_skl2_i05_map_insertion_order(void) {
    Skl2Arena a; Skl2Map m; char k[16];
    skl2_arena_init(&a); skl2_map_init(&m);
    for (int i = 0; i < 160; i++) { snprintf(k, sizeof k, "k%03d", i); skl2_map_set(&m, skl2_arena_strdup(&a, k), (void *)(uintptr_t)(i + 1)); }
    for (int i = 0; i < 160; i += 3) { snprintf(k, sizeof k, "k%03d", i); skl2_map_set(&m, skl2_arena_strdup(&a, k), (void *)(uintptr_t)(i + 1000)); }
    for (int i = 0; i < 50; i++) { snprintf(k, sizeof k, "k%03d", i); skl2_map_del(&m, k); }
    for (int i = 0; i < 40; i++) { snprintf(k, sizeof k, "n%03d", i); skl2_map_set(&m, skl2_arena_strdup(&a, k), (void *)(uintptr_t)(i + 2000)); }
    assert(m.len == 150u);
    assert(strcmp(m.order[0], "k050") == 0 && strcmp(m.order[109], "k159") == 0 && strcmp(m.order[110], "n000") == 0);
    for (size_t i = 0; i < m.len; i++) {
        assert(skl2_map_has(&m, m.order[i]));
        assert(skl2_map_get(&m, m.order[i]) != NULL);
    }
    for (int i = 0; i < 50; i++) { snprintf(k, sizeof k, "k%03d", i); assert(!skl2_map_has(&m, k)); assert(skl2_map_get(&m, k) == NULL); }
    skl2_map_free(&m); skl2_arena_free(&a);
}

static void prove_skl2_i21_zero_spill_register_budget(void) {
    const char *ok = "kernel[128, 32] k(global u32* d, global u32* s, u32 n) { reg u32 t = tid_x(); if (t < n) { reg u32 v = ldg32_stream(ptr_add(s, t, 4)); stg32(ptr_add(d, t, 4), v + 1); } }";
    Skl2Arena a; Skl2Err e;
    skl2_arena_init(&a); memset(&e, 0, sizeof e); e.has_jmp = 1;
    if (setjmp(e.jmp) == 0) {
        Skl2Unit *u = skl2_parse_file(&a, &e, ok, "t.skl2");
        skl2_check_anti_slop(&a, &e, u, 0);
        Skl2LoweredProg *p = skl2_lower_unit(&a, &e, u, NULL, NULL, 0);
        size_t n = 0; Skl2KernelImage **img = sklc_compile_program(&a, &e, p, 1, &n);
        assert(n == 1 && img[0]->stack_bytes == 0u && img[0]->registers <= SKL2_REG_LIMIT);
    }
    skl2_arena_free(&a);
    assert(ck_err("kernel[128, 16] rsp(global u32* dst, global u32* src) { reg u32 t = tid_x(); reg u32x8 a = ldg256_stream(ptr_add(src, t, 32)); reg u32x8 b = ldg256_stream(ptr_add(src, t + 1, 32)); reg u32x8 c = ldg256_stream(ptr_add(src, t + 2, 32)); stg32(ptr_add(dst, t, 4), a[0] + b[0] + c[0]); }", "E_REG_SPILL"));
}

static void prove_skl2_i22_tuple_alignment(void) {
    const char *src = "kernel[128, 32] k(global u32* d, global u32* s, u32 n) { reg u32 t = tid_x(); if (t < n) { reg u64 a = ldg64_stream(ptr_add(s, t, 8)); stg64(ptr_add(d, t, 8), a); reg u32x4 b = ldg128_stream(ptr_add(s, t, 16)); stg128(ptr_add(d, t, 16), b); reg u32x8 c = ldg256_stream(ptr_add(s, t, 32)); stg256(ptr_add(d, t, 32), c); } }";
    Skl2Arena a; Skl2Err e;
    skl2_arena_init(&a); memset(&e, 0, sizeof e); e.has_jmp = 1;
    if (setjmp(e.jmp) == 0) {
        Skl2Unit *u = skl2_parse_file(&a, &e, src, "t.skl2");
        skl2_check_anti_slop(&a, &e, u, 0);
        Skl2LoweredProg *p = skl2_lower_unit(&a, &e, u, NULL, NULL, 0);
        size_t n = 0; Skl2KernelImage **img = sklc_compile_program(&a, &e, p, 1, &n);
        for (size_t i = 0; i < img[0]->insn_count; i++) {
            uint64_t lo = img[0]->insns[i].lo, hi = img[0]->insns[i].hi;
            if ((lo & 0xFFF) == 0x981) {
                if ((hi & 0x1F00) == 0x1B00) assert(((lo >> 16) & 0xFF) % 2 == 0 && ((lo >> 16) & 0xFF) != 0xFF);
                if ((hi & 0x1F00) == 0x1D00) assert(((lo >> 16) & 0xFF) % 4 == 0);
            }
            if ((lo & 0xFFF) == 0x986) {
                if ((hi & 0x1F00) == 0x1B00) assert(((lo >> 16) & 0xFF) % 2 == 0);
                if ((hi & 0x1F00) == 0x1D00) assert(((lo >> 16) & 0xFF) % 4 == 0);
            }
            if ((lo & 0xFFF) == 0x97E) {
                uint32_t r0 = (lo >> 16) & 0xFF, r1 = hi & 0xFF;
                assert(r0 % 4 == 0 && r1 % 4 == 0 && r0 != r1);
            }
        }
    }
    skl2_arena_free(&a);
}

static void prove_skl2_i23_loop_backedge_liveness(void) {
    const char *src = "kernel[128, 32] k(global u32* d, global u32* s, u32 n) { reg u32 t = tid_x(); reg u32 a = 0; reg u32 b = 0; for (reg u32 i = 0; i < n; i += 1) { reg u32 v = ldg32_stream(ptr_add(s, i, 4)); a = a + v; b = b + v + 1; } stg32(ptr_add(d, t, 4), a + b); }";
    Skl2Arena a; Skl2Err e;
    skl2_arena_init(&a); memset(&e, 0, sizeof e); e.has_jmp = 1;
    if (setjmp(e.jmp) == 0) {
        Skl2Unit *u = skl2_parse_file(&a, &e, src, "t.skl2");
        skl2_check_anti_slop(&a, &e, u, 0);
        Skl2LoweredProg *p = skl2_lower_unit(&a, &e, u, NULL, NULL, 0);
        size_t n = 0; Skl2KernelImage **img = sklc_compile_program(&a, &e, p, 1, &n);
        assert(img[0]->stack_bytes == 0u);
        int found = 0;
        for (size_t i = 0; i < img[0]->insn_count; i++) if ((img[0]->insns[i].lo & 0xFFF) == 0x947) found = 1;
        assert(found);
    }
    skl2_arena_free(&a);
}

static void prove_skl2_i31_const_bank_0x380_layout(void) {
    const char *src = "kernel[128, 32] k(global u32* p, u8 a, u16 b, u64 c, f32 v, u32 d) { reg u32 t = tid_x(); stg32(ptr_add(p, t, 4), a + b + u64_lo(c) + f32_as_u32(v) + d); }";
    Skl2Arena a; Skl2Err e;
    skl2_arena_init(&a); memset(&e, 0, sizeof e); e.has_jmp = 1;
    if (setjmp(e.jmp) == 0) {
        Skl2Unit *u = skl2_parse_file(&a, &e, src, "t.skl2");
        skl2_check_anti_slop(&a, &e, u, 0);
        Skl2LoweredProg *p = skl2_lower_unit(&a, &e, u, NULL, NULL, 0);
        size_t n = 0; Skl2KernelImage **img = sklc_compile_program(&a, &e, p, 1, &n);
        assert(ISA_C0_PARAM_BASE == 0x380u);
        assert(img[0]->param_count == 6u);
        for (size_t i = 0; i < img[0]->param_count; i++) {
            assert(img[0]->params[i].offset % img[0]->params[i].align == 0u);
            if (i + 1 < img[0]->param_count) assert(img[0]->params[i].offset + img[0]->params[i].bytes <= img[0]->params[i + 1].offset);
        }
        assert(0x380u + img[0]->param_bytes <= 0x10000u);
    }
    skl2_arena_free(&a);
}

static void prove_skl2_i32_cubin_elf64_integrity(void) {
    uint32_t fl, sm; const char *cn;
    assert(sklc_arch_info("sm120", &fl, &cn, &sm) && fl == 0x06007802u && sm == 120u);
    assert(sklc_arch_info("sm120a", &fl, &cn, &sm) && fl == 0x06007802u && sm == 120u);
    assert(sklc_arch_info("sm_120a", &fl, &cn, &sm) && fl == 0x06007802u && sm == 120u);
    assert(sklc_arch_info("sm121", &fl, &cn, &sm) && fl == 0x06007902u && sm == 121u);
    assert(sklc_arch_info("sm121a", &fl, &cn, &sm) && fl == 0x06007902u && sm == 121u);
    assert(sklc_arch_info("sm_121a", &fl, &cn, &sm) && fl == 0x06007902u && sm == 121u);
    assert(!sklc_arch_info("sm80", &fl, &cn, &sm));
    assert(!sklc_arch_info("sm90", &fl, &cn, &sm));
    assert(!sklc_arch_info("sm100", &fl, &cn, &sm));
    assert(!sklc_arch_info(NULL, &fl, &cn, &sm));
    const char *src = "kernel[128, 32] k(global u32* d, global u32* s, u32 n) { reg u32 t = tid_x(); if (t < n) { reg u32 v = ldg32_stream(ptr_add(s, t, 4)); stg32(ptr_add(d, t, 4), v + 1); } }";
    Skl2Arena a; Skl2Err e;
    skl2_arena_init(&a); memset(&e, 0, sizeof e); e.has_jmp = 1;
    if (setjmp(e.jmp) == 0) {
        Skl2Unit *u = skl2_parse_file(&a, &e, src, "t.skl2");
        skl2_check_anti_slop(&a, &e, u, 0);
        Skl2LoweredProg *p = skl2_lower_unit(&a, &e, u, NULL, NULL, 0);
        size_t n = 0; Skl2KernelImage **img = sklc_compile_program(&a, &e, p, 1, &n);
        Skl2Buf cb; skl2_buf_init(&cb);
        sklc_build_cubin(&e, img, n, "sm121", &cb);
        assert(cb.len >= 64);
        assert(cb.data[0] == 0x7f && cb.data[1] == 'E' && cb.data[2] == 'L' && cb.data[3] == 'F');
        assert(cb.data[4] == 2 && cb.data[5] == 1 && cb.data[6] == 1 && cb.data[7] == 0x41 && cb.data[8] == 8);
        assert(cb.data[16] == 2 && (cb.data[18] | (cb.data[19] << 8)) == 190);
        skl2_buf_free(&cb);
    }
    skl2_arena_free(&a);
}

static void prove_skl2_i33_skl2bin_bundle_and_short_name(void) {
    Skl2Arena a; Skl2Err e; Skl2Buf cb, mf, bd;
    const char *src = "concept demo { params = [\"o\"]; }\nprimitive std.demo @v1 { concept = demo; variant a { kernel = k; } policy { default => a; } }\nmodel M @v1 { hidden = 1024; use std.demo@v1; }\nkernel[32, 32] k(global u32* o) { stg32(o, 1); }";
    skl2_arena_init(&a); memset(&e, 0, sizeof(e)); e.has_jmp = 1;
    skl2_buf_init(&cb); skl2_buf_init(&mf); skl2_buf_init(&bd);
    if (setjmp(e.jmp) != 0) assert(0);
    Skl2Unit *u = skl2_parse_file(&a, &e, src, "t.skl2");
    Skl2LoweredProg *p = skl2_lower_unit(&a, &e, u, NULL, NULL, 1);
    size_t ic = 0; Skl2KernelImage **imgs = sklc_compile_program(&a, &e, p, 1, &ic);
    sklc_build_cubin(&e, imgs, ic, "sm_121", &cb);
    sklc_build_manifest(imgs, ic, cb.data, cb.len, "t.skl2", (const uint8_t*)src, strlen(src), "sm_121", &mf);
    sklc_emit_bundle(&e, imgs, ic, cb.data, cb.len, (const char*)mf.data, mf.len, "sm_121", "std.demo", "v1", &bd);
    assert(sizeof(SparkSkl2BundleHeader) == 168u);
    SparkSkl2Bundle b = {0}; b.raw = bd.data; b.raw_bytes = bd.len;
    memcpy(&b.header, bd.data, sizeof(b.header));
    assert(SparkSkl2BundleVerify(&b) == SPARK_STATUS_OK);
    bd.data[bd.len - 1] ^= 1u;
    assert(SparkSkl2BundleVerify(&b) != SPARK_STATUS_OK);
    char sn[65];
    sklc_nvrm_short_name("short", sn); assert(strlen(sn) <= 64u);
    sklc_nvrm_short_name("_ZN4cuda3std13basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6appendEPKc", sn); assert(strlen(sn) <= 64u);
    skl2_buf_free(&cb); skl2_buf_free(&mf); skl2_buf_free(&bd); skl2_arena_free(&a);
}

static void prove_skl2_i36_lockfile_sensitivity(void) {
    Skl2Arena a; Skl2Err e; Skl2Buf lj;
    const char *s1 = "concept demo { params = [\"o\"]; }\nprimitive std.demo @v1 { concept = demo; variant a { kernel = k; } policy { default => a; } }\nmodel M @v1 { hidden = 1024; use std.demo@v1; }\nkernel[32, 32] k(global u32* o) { stg32(o, 1); }";
    const char *s2 = "concept demo { params = [\"o\"]; }\nprimitive std.demo @v1 { concept = demo; variant a { kernel = k; } policy { default => a; } }\nmodel M @v1 { hidden = 2048; use std.demo@v1; }\nkernel[32, 32] k(global u32* o) { stg32(o, 1); }";
    skl2_arena_init(&a); memset(&e, 0, sizeof(e)); e.has_jmp = 1; skl2_buf_init(&lj);
    if (setjmp(e.jmp) != 0) assert(0);
    Skl2Unit *u1 = skl2_parse_file(&a, &e, s1, "t1.skl2");
    skl2_build_lockfile_json(&a, &e, u1, NULL, 0, &lj);
    skl2_verify_lockfile(&a, &e, u1, (const char*)lj.data);
    Skl2Unit *u2 = skl2_parse_file(&a, &e, s2, "t2.skl2");
    volatile int caught = 0;
    if (setjmp(e.jmp) == 0) { skl2_verify_lockfile(&a, &e, u2, (const char*)lj.data); }
    else { caught = 1; }
    assert(caught == 1 && strcmp(e.code, "E_LOCK_MISMATCH") == 0);
    skl2_buf_free(&lj); skl2_arena_free(&a);
}

int main(void) {
    prove_skl2_i05_map_insertion_order();
    prove_skl2_i21_zero_spill_register_budget();
    prove_skl2_i22_tuple_alignment();
    prove_skl2_i23_loop_backedge_liveness();
    prove_skl2_i31_const_bank_0x380_layout();
    prove_skl2_i32_cubin_elf64_integrity();
    prove_skl2_i33_skl2bin_bundle_and_short_name();
    prove_skl2_i36_lockfile_sensitivity();
    printf("PASS proof_skl2_abi_and_containers\n");
    return 0;
}

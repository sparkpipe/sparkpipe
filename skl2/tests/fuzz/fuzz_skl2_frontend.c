#include "sklc_isa_sm121.h"
#include "sparkpipe/spark_skl2_bundle.h"
#include <assert.h>

static const char *const kSeeds[8] = {
    "kernel[64, 32] s0(global u32* d, global u32* s, u32 n) { reg u32 t = tid_x(); if (t < n) { stg32(ptr_add(d, t, 4), ldg32_stream(ptr_add(s, t, 4)) + 1); } }",
    "kernel[64, 32] s1(global u32* d) { shared u32 sm[64]; reg u32 t = tid_x(); sts32(sm, t, t * 3); barrier(); stg32(ptr_add(d, t, 4), lds32(sm, t ^ 1)); }",
    "macro m_inc(p, v) { stg32(p, v + 5); }\nkernel[32, 32] s2(global u32* d, u32 x) { m_inc(ptr_add(d, tid_x(), 4), x); }",
    "template kernel[32, 32] s3_t<N>(global u32* d) { stg32(ptr_add(d, tid_x(), 4), tid_x() + N); }\ninstantiate s3_t<8> as s3_8;",
    "const C = 16;\nkernel[32, 32] s4(global u32* d) { if constexpr (C == 16) { stg32(d, 0xCAFEu); } else { stg32(d, 0); } }",
    "kernel[32, 32] s5(global u32* d, global u32* s, u32 n) { pipeline for (reg u32 i = 0; i < n; i += 1) { reg u32 v = ldg32_stream(ptr_add(s, i, 4)); stg32(ptr_add(d, i, 4), v ^ 0x55u); } }",
    "@pdl\nkernel[64, 32] s6(global u32* d, global u32* s) { acqbulk(); reg u32 t = tid_x(); reg u32 v = ldg32_stream(ptr_add(s, t, 4)); stg32(ptr_add(d, t, 4), v); preexit(); }",
    "concept dm { params = [\"d\"]; }\nprimitive std.dm @v1 { concept = dm; variant a { kernel = s7; } policy { when batch <= 8 => a; default => a; } }\nmodel M @v1 { hidden = 512; use std.dm@v1; }\nkernel[32, 32] s7(global u32* d) { stg32(d, 7); }"
};

static uint64_t xs64(uint64_t *s) {
    *s ^= *s << 13u; *s ^= *s >> 7u; *s ^= *s << 17u; return *s;
}

static int fuzz_one_ex(const uint8_t *data, size_t size, int *out_compiled) {
    if (size > 4096u) size = 4096u;
    char buf[4097];
    if (size > 0u) memcpy(buf, data, size);
    for (size_t i = 0u; i < size; ++i) if (buf[i] == '\0') buf[i] = ' ';
    buf[size] = '\0';
    Skl2Arena arena; Skl2Err err;
    volatile int ok_c = 0;
    skl2_arena_init(&arena);
    memset(&err, 0, sizeof(err));
    err.has_jmp = 1;
    if (setjmp(err.jmp) == 0) {
        Skl2Unit *u = skl2_parse_file(&arena, &err, buf, "fuzz.skl2");
        skl2_check_anti_slop(&arena, &err, u, 0);
        Skl2LoweredProg *p = skl2_lower_unit(&arena, &err, u, NULL, NULL, 0);
        if (p->kernel_count > 0u) {
            size_t n = 0u;
            Skl2KernelImage **imgs = sklc_compile_program(&arena, &err, p, 1, &n);
            Skl2Buf cb; skl2_buf_init(&cb);
            sklc_build_cubin(&err, imgs, n, "sm121", &cb);
            assert(cb.len >= 64u);
            skl2_buf_free(&cb);
            ok_c = 1;
        }
    } else {
        assert(err.code[0] == 'E' && err.code[1] == '_' && err.line >= 1);
    }
    if (out_compiled != NULL) *out_compiled = ok_c;
    skl2_arena_free(&arena);
    return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    return fuzz_one_ex(data, size, NULL);
}

#ifndef SKL2_LIBFUZZER
static void test_skl2_i01_fuzz_totality(void) {
    static const char *const kToks[] = { "0", "-1", "32", "64", "9223372036854775807", "barrier();", "<< 64", "v[9]" };
    for (size_t i = 0u; i < 8u; ++i) {
        int compiled = 0;
        (void)fuzz_one_ex((const uint8_t *)kSeeds[i], strlen(kSeeds[i]), &compiled);
        assert(compiled == 1);
    }
    uint64_t st = 0x1234567890ABCDEFull;
    size_t ok_cnt = 0u, rej_cnt = 0u;
    for (size_t m = 0u; m < 2000u; ++m) {
        const char *src = kSeeds[xs64(&st) % 8u];
        size_t len = strlen(src);
        char buf[4097];
        memcpy(buf, src, len + 1u);
        uint64_t op = xs64(&st) % 4u;
        if (op == 0u) {
            buf[xs64(&st) % (len + 1u)] = '\0';
        } else if (op == 1u && len > 0u) {
            buf[xs64(&st) % len] ^= (char)(1u + (xs64(&st) % 94u));
        } else if (op == 2u && len > 0u) {
            size_t pos = xs64(&st) % len, del = 1u + (xs64(&st) % 6u);
            if (pos + del > len) del = len - pos;
            memmove(buf + pos, buf + pos + del, len - pos - del + 1u);
        } else {
            const char *ins = kToks[xs64(&st) % 8u];
            size_t pos = xs64(&st) % (len + 1u), il = strlen(ins);
            if (len + il < 4096u) {
                memmove(buf + pos + il, buf + pos, len - pos + 1u);
                memcpy(buf + pos, ins, il);
            }
        }
        int compiled = 0;
        (void)fuzz_one_ex((const uint8_t *)buf, strlen(buf), &compiled);
        if (compiled) ok_cnt++; else rej_cnt++;
    }
    assert(ok_cnt > 0u && rej_cnt > 100u);
    printf("PASS fuzz_skl2_frontend (2000 mutations: ok=%zu rejected=%zu)\n", ok_cnt, rej_cnt);
}

int main(void) {
    test_skl2_i01_fuzz_totality();
    return 0;
}
#endif

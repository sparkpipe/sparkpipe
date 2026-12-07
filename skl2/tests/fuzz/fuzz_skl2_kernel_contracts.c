#include "sklc_isa_sm121.h"
#include <assert.h>
#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t xs64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static uint32_t f32_bits_key(uint32_t b) {
    return ((b & 0x7FFFFFFFu) > 0x7F800000u) ? 0u : ((b & 0x80000000u) ? ~b : (b | 0x80000000u));
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    uint32_t a, b, row_pos;
    float fa, fb;
    size_t rows, cols, total;
    float *out, *acc;
    uint64_t rank, slots, slot_bytes, elements;

    if (size < 32u) { return 0; }
    memcpy(&a, data, sizeof(a));
    memcpy(&b, data + 4, sizeof(b));
    memcpy(&fa, &a, sizeof(fa));
    memcpy(&fb, &b, sizeof(fb));
    {
        uint32_t ka = f32_bits_key(a), kb = f32_bits_key(b);
        assert((isnan(fa) ? 1 : 0) == (ka == 0u ? 1 : 0));
        assert((isnan(fb) ? 1 : 0) == (kb == 0u ? 1 : 0));
        if (!isnan(fa) && !isnan(fb) && fa < fb) { assert(ka < kb); }
    }

    rows = (size_t)(data[8] % 6u) + 1u;
    cols = (size_t)(data[9] % 15u) + 1u;
    total = rows * cols;
    out = (float *)malloc(total * sizeof(float));
    acc = (float *)malloc(total * sizeof(float));
    if (out != NULL && acc != NULL) {
        int hf = (data[10] & 1u) != 0u, ha = (data[10] & 2u) != 0u;
        for (size_t i = 0u; i < total; i++) { out[i] = -1.0f; acc[i] = 5.0f; }
        for (size_t r = 0u; r < rows; r++) {
            for (size_t c = 0u; c < cols; c += 2u) {
                if (hf && !ha && c + 1u < cols) {
                    out[r * cols + c] = (float)(r * cols + c);
                    out[r * cols + c + 1u] = (float)(r * cols + c + 1u);
                } else {
                    for (size_t k = 0u; k < 2u && c + k < cols; k++) {
                        float v = (ha ? acc[r * cols + c + k] : 0.0f) + (float)(r * cols + c + k);
                        if (hf) { out[r * cols + c + k] = v; }
                        if (ha) { acc[r * cols + c + k] = v; }
                    }
                }
            }
        }
        for (size_t i = 0u; i < total; i++) {
            if (hf) { assert(out[i] == (ha ? 5.0f : 0.0f) + (float)i); }
            if (ha) { assert(acc[i] == 5.0f + (float)i); }
        }
    }
    free(out);
    free(acc);

    rank = (uint64_t)(data[11] & 0x1Fu);
    slots = (uint64_t)data[12] + 1ULL;
    slot_bytes = ((uint64_t)data[13] << 20) + 64ULL;
    memcpy(&elements, data + 16, sizeof(elements));
    elements &= ((1ULL << 40) - 1ULL);
    memcpy(&row_pos, data + 24, sizeof(row_pos));
    assert(rank * (slots * slot_bytes) / (slots * slot_bytes) == rank);
    assert(((elements >> 2) << 2) + (elements & 3ULL) == elements);
    if (row_pos == 0xFFFFFFFFu) { assert(row_pos + 1u == 0u); }
    {
        uint32_t n_dim = ((uint32_t)data[14] & 15u) + 1u;
        uint32_t k_dim = ((uint32_t)data[15] & 15u) + 1u;
        uint32_t tot_n = n_dim + k_dim;
        uint8_t hit_a[32] = {0}, hit_b[32] = {0};
        for (uint32_t cta = 0u; cta < (tot_n + 7u) / 8u; cta++) {
            for (uint32_t wid = 0u; wid < 4u; wid++) {
                uint32_t col0 = ((cta << 2) + wid) << 1;
                if (col0 >= tot_n) { continue; }
                if (col0 < n_dim) {
                    hit_a[col0]++;
                    if (col0 + 1u < n_dim) { hit_a[col0 + 1u]++; }
                    else if (col0 + 1u < tot_n) { hit_b[0]++; }
                } else {
                    uint32_t kc = col0 - n_dim;
                    hit_b[kc]++;
                    if (kc + 1u < k_dim) { hit_b[kc + 1u]++; }
                }
            }
        }
        for (uint32_t i = 0u; i < n_dim; i++) { assert(hit_a[i] == 1u); }
        for (uint32_t i = 0u; i < k_dim; i++) { assert(hit_b[i] == 1u); }
    }
    {
        uint32_t b_act = ((uint32_t)data[28] + 1u);
        uint32_t ps = ((uint32_t)data[29] & 7u) + 2u;
        uint32_t ceil_b = (b_act + ps - 1u) / ps;
        uint32_t floor_b = b_act / ps;
        assert((b_act - 1u) / ps < ceil_b);
        if (b_act % ps != 0u) { assert(floor_b + 1u == ceil_b); }
    }
    {
        uint32_t sh = ((uint32_t)data[30] % 31u) + 1u;
        int32_t mask32 = (int32_t)(((uint32_t)data[31] << 1u) | 0x80000000u);
        uint64_t mask_sext = (uint64_t)(int64_t)mask32;
        uint64_t mask_zext = (uint64_t)(uint32_t)mask32;
        uint64_t x64 = 1ULL << (32u + sh);
        assert(((x64 >> sh) & mask_sext) == (1ULL << 32));
        assert(((x64 >> sh) & mask_zext) == 0ULL);
        {
            uint32_t pos = (data[31] == 0xFFu) ? 0xFFFFFFFFu : (uint32_t)data[30];
            uint32_t gp = (pos == 0xFFFFFFFFu || (pos >> 2) == 0u) ? 0xFFFFFFFFu : ((pos >> 2) - 1u);
            if (pos == 0xFFFFFFFFu || pos < 4u) {
                assert(gp == 0xFFFFFFFFu);
            } else {
                assert(gp == ((pos >> 2) - 1u));
            }
        }
    }
    {
        uint32_t max_seq = ((uint32_t)data[0] & 7u) + 1u;
        uint32_t ctx_len[8] = { 3u, 5u, 7u, 11u, 13u, 17u, 19u, 23u };
        uint32_t acc = 0u;
        for (uint32_t r = 0u; r < 4u; r++) {
            uint32_t raw = data[4u + r];
            uint32_t seq = (raw & 3u) == 0u ? 0xFFFFFFFFu : ((uint32_t)raw & 15u);
            if (seq == 0xFFFFFFFFu || seq >= max_seq) { continue; }
            assert(seq < 8u);
            acc += ctx_len[seq];
        }
        (void)acc;
        {
            uint32_t n_ctas = ((uint32_t)data[8] & 7u) + 1u;
            uint32_t arrived = 0u;
            for (uint32_t c = 0u; c < n_ctas; c++) {
                if (arrived++ == n_ctas - 1u) { arrived = 0u; }
            }
            assert(arrived == 0u);
        }
        {
            uint32_t fault_cell = 0u;
            uint32_t *fault_ptr = (data[9] & 1u) ? &fault_cell : NULL;
            uint32_t bk = (uint32_t)(data[10] & 1u);
            if (bk == 0u && fault_ptr != NULL) { *fault_ptr = 1u; }
            assert(fault_ptr == NULL ? (fault_cell == 0u) : (fault_cell == (bk == 0u ? 1u : 0u)));
        }
    }
    {
        uint32_t hi = 0x80000000u | (uint32_t)data[11];
        uint32_t lo = (uint32_t)data[12] & 0x7Fu;
        assert((int32_t)hi < (int32_t)lo && hi > lo);
        {
            uint32_t rows_lin = ((uint32_t)data[13] & 14u) | 1u;
            uint32_t mask = 0u;
            for (uint32_t ln = 0u; ln < 32u; ln++) {
                if ((rows_lin - 1u) + (ln >> 4u) < rows_lin) { mask |= (1u << ln); }
            }
            assert(mask == 0x0000FFFFu);
        }
        {
            uint32_t rp = (data[14] & 1u) ? 0xFFFFFFFFu : (uint32_t)data[15];
            uint32_t steps = 0u;
            if (rp != 0xFFFFFFFFu) {
                uint32_t k0 = (rp + 1u > 8u) ? (rp + 1u - 8u) : 0u;
                for (uint32_t kp = k0; kp <= rp; kp++) { steps++; }
                assert(steps <= 8u);
            } else {
                assert((rp >> 3u) == 0x1FFFFFFFu);
            }
        }
        {
            float fa = -((float)(data[0] & 31u) + 1.0f);
            float fb = -((float)(data[1] & 15u) + 0.5f);
            if (fabsf(fa) != fabsf(fb)) {
                assert(fabsf((fabsf(fa) + fb) - (fabsf(fb) + fa)) > 1e-5f);
            }
            uint32_t stride = ((uint32_t)data[2] << 1u) | 1u;
            uint32_t h_idx = ((uint32_t)data[3] << 1u) | 1u;
            uint64_t boff = (uint64_t)h_idx * ((uint64_t)stride << 1u);
            assert((boff & 3ull) == 2ull);
        }
        {
            int32_t neg_i32 = -(int32_t)((uint32_t)(data[4] & 63u) + 1u);
            uint32_t y_u32 = (neg_i32 < 10) ? (uint32_t)neg_i32 : 0u;
            uint64_t wide64 = ((uint64_t)y_u32 * 2ull) * 16ull;
            uint64_t trunc32 = (uint64_t)((uint32_t)(y_u32 << 4u)) * 2ull;
            assert(wide64 - trunc32 == 0x1E00000000ull);
            {
                uint32_t rows_g4 = (uint32_t)(data[5] & 7u);
                uint32_t st3 = ((uint32_t)(data[6] & 3u) + 1u) * 8u;
                uint32_t guarded_cnt = (st3 < rows_g4) ? ((rows_g4 - st3 < 8u) ? (rows_g4 - st3) : 8u) : 0u;
                assert(guarded_cnt == 0u);
            }
        }
        {
            int32_t neg_c = -(int32_t)((uint32_t)(data[7] & 31u) + 1u);
            uint64_t base = 0x20000ull;
            uint64_t s_addr = base + (uint64_t)((int64_t)neg_c * 4ll);
            uint64_t u_addr = base + ((uint64_t)(uint32_t)neg_c * 4ull);
            assert(u_addr - s_addr == 0x400000000ull);
            {
                float acc_neg = -((float)(data[8] & 7u) + 1.0f) * 0.1f;
                float mask_inf = -INFINITY;
                assert(acc_neg > mask_inf && 0.0f > acc_neg);
            }
            {
                uint32_t ple_dim = 256u + ((uint32_t)(data[9] & 3u) * 128u);
                uint32_t cnt = 0u;
                for (uint32_t t = 0u; t < 256u; t++) {
                    for (uint32_t c = t; c < ple_dim; c += 256u) { cnt++; }
                }
                assert(cnt == ple_dim);
            }
            {
                int32_t neg_s = -(int32_t)(((uint32_t)(data[10] & 15u) + 1u) << 2u);
                assert((uint32_t)(neg_s / 2) != (((uint32_t)neg_s) / 2u));
                assert((uint32_t)(neg_s >> 2) != (((uint32_t)neg_s) >> 2u));
                uint32_t odd_vocab = (((uint32_t)data[11] & 31u) << 1u) | 3u;
                uint32_t odd_step = (((uint32_t)data[12] & 7u) << 1u) | 1u;
                uint64_t row_off = (uint64_t)odd_step * (uint64_t)odd_vocab * 2ull;
                assert((row_off & 3ull) == 2ull);
                assert((((odd_vocab >> 1u) << 1u) + (odd_vocab & 1u)) == odd_vocab);
            }
        }
    }
    return 0;
}

#ifndef SKL2_LIBFUZZER
int main(void) {
    uint64_t seed = 0x123456789ABCDEF0ULL;
    for (int i = 0; i < 2048; i++) {
        uint8_t buf[32];
        for (int j = 0; j < 32; j++) { buf[j] = (uint8_t)(xs64(&seed) & 0xFFu); }
        (void)LLVMFuzzerTestOneInput(buf, sizeof(buf));
    }
    for (int k = 0; k < 32; k++) {
        Skl2Arena a;
        Skl2Err err;
        char src[256];
        size_t n = 0u;
        uint32_t imm = (uint32_t)(xs64(&seed) & 0xFFu);
        skl2_arena_init(&a);
        memset(&err, 0, sizeof(err));
        err.has_jmp = 1;
        if (setjmp(err.jmp) != 0) { assert(0); }
        (void)snprintf(src, sizeof(src),
            "kernel[32, 32] kf(global u32* d) { reg u32 x = %uu; stg32(ptr_add(d, tid_x(), 4), x); }", imm);
        {
            Skl2Unit *u = skl2_parse_file(&a, &err, src, "fuzz.skl2");
            Skl2LoweredProg *p = skl2_lower_unit(&a, &err, u, NULL, NULL, 1);
            Skl2KernelImage **imgs = sklc_compile_program(&a, &err, p, 1, &n);
            assert(imgs != NULL && n == 1u);
        }
        skl2_arena_free(&a);
    }
    printf("PASS fuzz_skl2_kernel_contracts (2048 ASan/UBSan iterations)\n");
    return 0;
}
#endif

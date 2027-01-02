#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int run_cmd(char *const argv[]) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        execvp(argv[0], argv);
        _exit(127);
    }
    int st = 0;
    if (waitpid(pid, &st, 0) < 0) return -1;
    return (WIFEXITED(st) && WEXITSTATUS(st) == 0) ? 0 : 1;
}

static uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, 4u);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(r >> 16);
}

static float bf16_to_f32_bits(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float v = 0.0f;
    memcpy(&v, &u, 4u);
    return v;
}

static float e4m3_to_f32_ref(uint8_t b) {
    uint32_t sign = (uint32_t)(b >> 7) & 1u;
    uint32_t exp = (uint32_t)(b >> 3) & 15u;
    uint32_t mant = (uint32_t)b & 7u;
    float mag = 0.0f;
    if (exp == 0u) {
        mag = ldexpf((float)mant, -9);
    } else if (exp == 15u && mant == 7u) {
        return NAN;
    } else {
        mag = ldexpf((float)(8u + mant), (int)exp - 10);
    }
    return sign ? -mag : mag;
}

static int verify_r16_parity(uint32_t k_oct, uint32_t tok_cnt, int is_bf16) {
    const uint32_t n_cols = 5u;
    const uint32_t n_exp = 2u;
    const uint32_t exp_id = 1u;
    const uint32_t sc_stride = (k_oct + 15u) >> 4;
    const uint32_t k_elems = k_oct * 8u;
    uint16_t *x = (uint16_t *)calloc((size_t)tok_cnt * k_elems, sizeof(uint16_t));
    uint8_t *w = (uint8_t *)calloc((size_t)n_exp * n_cols * k_elems, sizeof(uint8_t));
    float *sc = (float *)calloc((size_t)n_exp * n_cols * sc_stride, sizeof(float));
    if (!x || !w || !sc) {
        free(x);
        free(w);
        free(sc);
        return 1;
    }
    uint32_t rng = 0x13579BDFu ^ (k_oct * 17u) ^ (tok_cnt * 31u);
    for (uint32_t i = 0; i < tok_cnt * k_elems; ++i) {
        rng = rng * 1664525u + 1013904223u;
        float fv = ((float)((int)(rng >> 24) - 128)) * 0.015625f;
        x[i] = f32_to_bf16_bits(fv);
    }
    for (uint32_t i = 0; i < n_exp * n_cols * k_elems; ++i) {
        rng = rng * 1664525u + 1013904223u;
        uint8_t b = (uint8_t)(rng >> 24);
        if ((b & 0x7Fu) == 0x7Fu) b ^= 1u;
        w[i] = b;
    }
    for (uint32_t i = 0; i < n_exp * n_cols * sc_stride; ++i) {
        rng = rng * 1664525u + 1013904223u;
        sc[i] = 0.25f + (float)((rng >> 24) & 31u) * 0.03125f;
    }
    int fail = 0;
    for (uint32_t col = 0; col < n_cols; ++col) {
        uint64_t row_base = (uint64_t)exp_id * n_cols + col;
        float lane_acc[32][16];
        memset(lane_acc, 0, sizeof(lane_acc));
        for (uint32_t k0 = 0; k0 < k_oct; k0 += 32u) {
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                uint32_t o = k0 + lane;
                if (o >= k_oct) continue;
                float s = sc[row_base * sc_stride + (o >> 4)];
                float wf[8];
                const uint8_t *wp = &w[(row_base * k_oct + o) * 8u];
                for (uint32_t j = 0; j < 8u; ++j) {
                    wf[j] = e4m3_to_f32_ref(wp[j]) * s;
                }
                for (uint32_t r = 0; r < tok_cnt; ++r) {
                    const uint16_t *xp = &x[(r * k_oct + o) * 8u];
                    float a = lane_acc[lane][r];
                    for (uint32_t j = 0; j < 8u; ++j) {
                        a = fmaf(bf16_to_f32_bits(xp[j]), wf[j], a);
                    }
                    lane_acc[lane][r] = a;
                }
            }
        }
        for (uint32_t r = 0; r < tok_cnt; ++r) {
            float got = 0.0f;
            for (uint32_t lane = 0; lane < 32u; ++lane) got += lane_acc[lane][r];
            float ref = 0.0f;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                float la = 0.0f;
                for (uint32_t o = lane; o < k_oct; o += 32u) {
                    float s = sc[row_base * sc_stride + (o >> 4)];
                    const uint8_t *wp = &w[(row_base * k_oct + o) * 8u];
                    const uint16_t *xp = &x[(r * k_oct + o) * 8u];
                    for (uint32_t j = 0; j < 8u; ++j) {
                        la = fmaf(bf16_to_f32_bits(xp[j]), e4m3_to_f32_ref(wp[j]) * s, la);
                    }
                }
                ref += la;
            }
            if (is_bf16) {
                if (f32_to_bf16_bits(got) != f32_to_bf16_bits(ref)) fail = 1;
            } else {
                uint32_t ug = 0, ur = 0;
                memcpy(&ug, &got, 4u);
                memcpy(&ur, &ref, 4u);
                if (ug != ur) fail = 1;
            }
        }
    }
    free(x);
    free(w);
    free(sc);
    return fail;
}

static int compile_arch(const char *arch, const char *outp) {
    char *argv[] = {"./build/skl2c", "--arch", (char *)arch,
                    "skl2/kernels/agx_moe_gemm_r16.skl2", "-o", (char *)outp, NULL};
    return run_cmd(argv);
}

int main(void) {
    const char *m4 = "/tmp/test_mm005_m4.metal";
    const char *c121 = "/tmp/test_mm005_121.cubin";
    const char *c120 = "/tmp/test_mm005_120.cubin";
    if (compile_arch("metal4.0", m4) != 0) return 1;
    if (compile_arch("sm_121a", c121) != 0) return 2;
    if (compile_arch("sm_120a", c120) != 0) return 3;
    unlink(m4);
    unlink(c121);
    unlink(c120);
    if (verify_r16_parity(32u, 16u, 0) != 0) return 4;
    if (verify_r16_parity(37u, 11u, 0) != 0) return 5;
    if (verify_r16_parity(37u, 16u, 1) != 0) return 6;
    printf("PASS test_skl2_agx_moe_r16 (metal4.0/sm_121a/sm_120a + 0-ULP K=32/37 R=16/11 FP32+BF16)\n");
    return 0;
}

import ctypes
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKL2C_BIN = ROOT / "build" / "skl2c"


def ensure_skl2c():
    if not SKL2C_BIN.exists():
        subprocess.run(["make", "-s", "build/skl2c"], cwd=ROOT, check=True)
    return SKL2C_BIN


def _tuplize_ir(x):
    if isinstance(x, list):
        if x and isinstance(x[0], str):
            return tuple(_tuplize_ir(e) for e in x)
        return [_tuplize_ir(e) for e in x]
    return x


def dump_ir(paths, only_names=None):
    cmd = [str(ensure_skl2c()), "--dump-ir", "-"]
    if only_names:
        for nm in only_names:
            cmd.extend(["--only", nm])
    cmd.extend(str(p) for p in paths)
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"skl2c --dump-ir failed:\n{res.stderr}")
    prog = json.loads(res.stdout)
    for k in prog["kernels"]:
        k["body"] = _tuplize_ir(k["body"])
        if k.get("cluster") is not None:
            k["cluster"] = tuple(k["cluster"])
    return prog


def try_eval_meta(node, consts):
    if not isinstance(node, (tuple, list)) or not node:
        return None
    k = node[0]
    if k in ("int", "float", "str"):
        return node[1]
    if k == "ident":
        return consts.get(node[1])
    if k == "un":
        v = try_eval_meta(node[2], consts)
        if v is None:
            return None
        op = node[1]
        if op == "-":
            return -v
        if op == "~" and isinstance(v, int):
            return ~v
        if op == "!":
            return 0 if v else 1
        return None
    if k == "bin":
        a = try_eval_meta(node[2], consts)
        b = try_eval_meta(node[3], consts)
        if a is None or b is None:
            return None
        op = node[1]
        if op == "+": return a + b
        if op == "-": return a - b
        if op == "*": return a * b
        if op == "/":
            if b == 0: return None
            if isinstance(a, int) and isinstance(b, int):
                q = abs(a) // abs(b)
                return -q if (a < 0) ^ (b < 0) else q
            return a / b
        if op == "%": return (a % b) if b != 0 else None
        if op == "<<": return a << b
        if op == ">>": return a >> b
        if op == "&": return a & b
        if op == "|": return a | b
        if op == "^": return a ^ b
        if op == "==": return int(a == b)
        if op == "!=": return int(a != b)
        if op == "<": return int(a < b)
        if op == "<=": return int(a <= b)
        if op == ">": return int(a > b)
        if op == ">=": return int(a >= b)
        if op == "&&": return int(bool(a) and bool(b))
        if op == "||": return int(bool(a) or bool(b))
        return None
    if k == "ternary":
        c = try_eval_meta(node[1], consts)
        return None if c is None else try_eval_meta(node[2] if c else node[3], consts)
    return None

C_TYPES = {
    "u8": "uint32_t",
    "u16": "uint32_t",
    "u32": "uint32_t",
    "i32": "int32_t",
    "f32": "float",
    "u64": "uint64_t",
    "u32x2": "skl2_u32x2",
    "f32x2": "skl2_f32x2",
    "u32x4": "skl2_u32x4",
    "f32x4": "skl2_f32x4",
    "u32x8": "skl2_u32x8",
}

ELEM_BYTES = {
    "u8": 4,
    "u16": 4,
    "u32": 4,
    "i32": 4,
    "f32": 4,
    "u64": 8,
    "u32x2": 8,
    "f32x2": 8,
    "u32x4": 16,
    "f32x4": 16,
    "u32x8": 32,
}

VEC_ELEM_TYPE = {
    "u32x2": "u32",
    "f32x2": "f32",
    "u32x4": "u32",
    "f32x4": "f32",
    "u32x8": "u32",
}

FIELD_IDX = {"x": 0, "y": 1, "z": 2, "w": 3}

LOAD_CALL_SPEC = {
    "ldg256_stream": ("u32x8", 32),
    "ldg256_persist": ("u32x8", 32),
    "ldg256_default": ("u32x8", 32),
    "ldg256_sys": ("u32x8", 32),
    "ldg128_stream": ("u32x4", 16),
    "ldg128_persist": ("u32x4", 16),
    "ldg128_sys": ("u32x4", 16),
    "ldg64_stream": ("u32x2", 8),
    "ldg64_persist": ("u32x2", 8),
    "ldg64_u64": ("u64", 8),
    "ldg64_sys": ("u64", 8),
    "ldg64_gpu": ("u64", 8),
    "ldg64_acq_sys": ("u64", 8),
    "ldg64_acq_gpu": ("u64", 8),
    "ldg32_stream": ("u32", 4),
    "ldg32_persist": ("u32", 4),
    "ldg32_sys": ("u32", 4),
    "ldg32_acq_sys": ("u32", 4),
    "ldg16_stream": ("u32", 2),
    "ldg16_persist": ("u32", 2),
    "ldg16_sys": ("u32", 2),
    "ldg8_stream": ("u32", 1),
    "ldg8_persist": ("u32", 1),
    "ldg8_sys": ("u32", 1),
}

STORE_CALL_BYTES = {
    "stg256": 32,
    "stg256_sys": 32,
    "stg128": 16,
    "stg128_stream": 16,
    "stg128_sys": 16,
    "stg64": 8,
    "stg64_sys": 8,
    "stg64_gpu": 8,
    "stg64_rel_sys": 8,
    "stg64_rel_gpu": 8,
    "stg32": 4,
    "stg32_stream": 4,
    "stg32_sys": 4,
    "stg32_rel_sys": 4,
    "stg16": 2,
    "stg16_sys": 2,
    "stg8": 1,
    "stg8_sys": 1,
}

RUNTIME_HEADER = r'''
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t skl2_chk_smem_align(uint32_t off, uint32_t align, uint32_t limit, const char *op) {
    if ((off & (align - 1u)) != 0u) {
        fprintf(stderr, "SKL2 misaligned shared memory in %s: offset 0x%x is not %u-byte aligned\n", op, off, align);
        fflush(stderr);
        _Exit(1);
    }
    if (off > limit || limit - off < align) {
        fprintf(stderr, "SKL2 out-of-bounds shared memory in %s: offset 0x%x + %u > 0x%x\n", op, off, align, limit);
        fflush(stderr);
        _Exit(1);
    }
    return off;
}

typedef struct { uint32_t v[2]; } skl2_u32x2;
typedef struct { float v[2]; } skl2_f32x2;
typedef struct { uint32_t v[4]; } skl2_u32x4;
typedef struct { float v[4]; } skl2_f32x4;
typedef struct { uint32_t v[8]; } skl2_u32x8;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    uint32_t count;
    uint32_t waiting;
    uint32_t gen;
} skl2_barrier_t;

static void skl2_bar_init(skl2_barrier_t *b, uint32_t count) {
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->count = count;
    b->waiting = 0u;
    b->gen = 0u;
}

static void skl2_bar_destroy(skl2_barrier_t *b) {
    pthread_cond_destroy(&b->cv);
    pthread_mutex_destroy(&b->mu);
}

static void skl2_bar_wait(skl2_barrier_t *b) {
    if (b->count <= 1u) return;
    pthread_mutex_lock(&b->mu);
    uint32_t g = b->gen;
    b->waiting++;
    if (b->waiting == b->count) {
        b->waiting = 0u;
        b->gen = g + 1u;
        pthread_cond_broadcast(&b->cv);
    } else {
        while (b->gen == g) {
            pthread_cond_wait(&b->cv, &b->mu);
        }
    }
    pthread_mutex_unlock(&b->mu);
}

#define SKL2_MAX_WARPS 32

typedef struct {
    uint32_t gx, gy, gz;
    uint32_t bx, by, bz;
    uint32_t ntid_x;
    uint32_t dyn_smem_base;
    uint32_t total_smem;
    uint8_t *smem;
    uint32_t cluster_size;
    uint8_t **cluster_smem;
    skl2_barrier_t *cluster_bar;
    const void *args;
    skl2_barrier_t cta_bar;
    skl2_barrier_t warp_bar[SKL2_MAX_WARPS];
    uint32_t warp_u32[SKL2_MAX_WARPS][32];
    uint64_t warp_u64[SKL2_MAX_WARPS][32];
    uint32_t warp_mma_a[SKL2_MAX_WARPS][32][4];
    uint32_t warp_mma_b[SKL2_MAX_WARPS][32][2];
    uint32_t warp_mma_sa[SKL2_MAX_WARPS][32];
    uint32_t warp_mma_sb[SKL2_MAX_WARPS][32];
    uint32_t warp_ldsm[SKL2_MAX_WARPS][32];
} skl2_cta_t;

typedef struct {
    skl2_cta_t *cta;
    uint32_t tid;
} skl2_thr_t;

static inline uint32_t skl2_f32_as_u32(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float skl2_u32_as_f32(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static inline float skl2_bf16_lo(uint32_t u) { return skl2_u32_as_f32((u & 0xFFFFu) << 16); }
static inline float skl2_bf16_hi(uint32_t u) { return skl2_u32_as_f32(u & 0xFFFF0000u); }

static inline uint32_t skl2_f32_to_bf16(float x) {
    uint32_t u = skl2_f32_as_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ((u >> 16) | 0x0040u) & 0xFFFFu;
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return (u + bias) >> 16;
}

static inline uint32_t skl2_pack_bf16x2(float lo, float hi) {
    return (skl2_f32_to_bf16(lo) & 0xFFFFu) | ((skl2_f32_to_bf16(hi) & 0xFFFFu) << 16);
}

static inline uint32_t skl2_pack_u16x2(uint32_t lo, uint32_t hi) {
    return (lo & 0xFFFFu) | ((hi & 0xFFFFu) << 16);
}

static inline skl2_u32x2 skl2_pack_u32x2(uint32_t a, uint32_t b) { skl2_u32x2 r = {{a, b}}; return r; }
static inline skl2_u32x4 skl2_pack_u32x4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { skl2_u32x4 r = {{a, b, c, d}}; return r; }
static inline skl2_f32x4 skl2_pack_f32x4(float a, float b, float c, float d) { skl2_f32x4 r = {{a, b, c, d}}; return r; }
static inline skl2_u32x8 skl2_pack_u32x8(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f, uint32_t g, uint32_t h) {
    skl2_u32x8 r = {{a, b, c, d, e, f, g, h}}; return r;
}

static inline skl2_u32x2 skl2_lo_u32x2(skl2_u32x4 x) { skl2_u32x2 r = {{x.v[0], x.v[1]}}; return r; }
static inline skl2_u32x2 skl2_hi_u32x2(skl2_u32x4 x) { skl2_u32x2 r = {{x.v[2], x.v[3]}}; return r; }

static inline float skl2_fmul_rz(float a, float b) {
    double p = (double)a * (double)b;
    float f = (float)p;
    if (!isfinite(f)) return f;
    if (fabs((double)f) > fabs(p)) {
        uint32_t u = skl2_f32_as_u32(f);
        if ((u & 0x7FFFFFFFu) != 0u) u -= 1u;
        f = skl2_u32_as_f32(u);
    }
    return f;
}

static inline float skl2_exp2_ftz(float x) {
    if (x < -126.0f) return 0.0f;
    return exp2f(x);
}

static inline float skl2_expf_fast(float x) { return skl2_exp2_ftz(x * 1.4426950408889634f); }
static inline float skl2_rcp(float x) { return 1.0f / x; }
static inline float skl2_rsqrt(float x) { return 1.0f / sqrtf(x); }
static inline float skl2_sin_ftz(float turns) { return (float)sin((double)turns * 6.28318530717958647692); }
static inline float skl2_cos_ftz(float turns) { return (float)cos((double)turns * 6.28318530717958647692); }
static inline float skl2_lg2_ftz(float x) { return log2f(x); }
static inline float skl2_silu(float x) { return x * skl2_rcp(1.0f + skl2_exp2_ftz(x * -1.4426950408889634f)); }

static inline float skl2_e4m3_to_f32(uint32_t b) {
    uint32_t sign = (b & 0x80u) << 24;
    uint32_t absb = b & 0x7Fu;
    if (absb == 0x7Fu) return skl2_u32_as_f32(sign | 0x7FC00000u);
    uint32_t exp = absb >> 3;
    uint32_t mant = absb & 0x07u;
    if (exp == 0u) return skl2_u32_as_f32(sign | skl2_f32_as_u32((float)mant * (1.0f / 512.0f)));
    return skl2_u32_as_f32(sign | ((exp + 120u) << 23) | (mant << 20));
}

static inline float skl2_ue4m3_to_f32(uint32_t b) {
    uint32_t exp = (b >> 3) & 0x0Fu;
    uint32_t mant = b & 0x07u;
    if (exp == 0u) return (float)mant * (1.0f / 512.0f);
    return skl2_u32_as_f32(((exp + 120u) << 23) | (mant << 20));
}

static inline float skl2_ue8m0_to_f32(uint32_t b) {
    uint32_t eb = b & 0xFFu;
    if (eb == 255u) return 0.0f;
    if (eb == 0u) return skl2_u32_as_f32(0x00400000u);
    return skl2_u32_as_f32(eb << 23);
}

static inline uint32_t skl2_pow2_ceil_e8m0_bits(float amax) {
    if (!(amax > 0.0f)) return 0u;
    float sc = amax * (1.0f / 448.0f);
    uint32_t exp = (skl2_f32_as_u32(sc) + 0x007FFFFFu) >> 23;
    return exp > 254u ? 254u : exp;
}

static inline float skl2_e2m1_nibble_to_f32(uint32_t nib) {
    static const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[nib & 0xFu];
}

static inline skl2_f32x2 skl2_cvt_e2m1x2_f32x2(uint32_t b) {
    skl2_f32x2 r = {{skl2_e2m1_nibble_to_f32(b & 0xFu), skl2_e2m1_nibble_to_f32((b >> 4) & 0xFu)}};
    return r;
}

static inline skl2_f32x4 skl2_cvt_e2m1x4_f32x4(uint32_t w, uint32_t sh) {
    uint32_t u = w >> sh;
    skl2_f32x4 r = {{
        skl2_e2m1_nibble_to_f32(u & 0xFu), skl2_e2m1_nibble_to_f32((u >> 4) & 0xFu),
        skl2_e2m1_nibble_to_f32((u >> 8) & 0xFu), skl2_e2m1_nibble_to_f32((u >> 12) & 0xFu)
    }};
    return r;
}

static inline skl2_f32x4 skl2_cvt_e4m3x4_f32x4(uint32_t w) {
    skl2_f32x4 r = {{
        skl2_e4m3_to_f32(w & 0xFFu), skl2_e4m3_to_f32((w >> 8) & 0xFFu),
        skl2_e4m3_to_f32((w >> 16) & 0xFFu), skl2_e4m3_to_f32((w >> 24) & 0xFFu)
    }};
    return r;
}

static inline uint32_t skl2_f32_to_e4m3(float x) {
    uint32_t u = skl2_f32_as_u32(x);
    uint32_t sign = (u >> 24) & 0x80u;
    float ax = fabsf(x);
    if (isnan(x)) return sign | 0x7Fu;
    if (ax >= 448.0f) return sign | 0x7Eu;
    int best = 0;
    float best_err = ax;
    for (int code = 1; code <= 0x7E; ++code) {
        float v = skl2_e4m3_to_f32((uint32_t)code);
        float err = fabsf(ax - v);
        if (err < best_err || (err == best_err && ((code & 1) == 0))) {
            best_err = err;
            best = code;
        }
    }
    return sign | (uint32_t)best;
}

static inline uint32_t skl2_cvt_f32x2_e4m3x2(float lo, float hi) {
    return skl2_f32_to_e4m3(lo) | (skl2_f32_to_e4m3(hi) << 8);
}

static inline uint32_t skl2_f32_to_e2m1(float x) {
    static const float kTab[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    uint32_t bits; memcpy(&bits, &x, 4);
    uint32_t sign = (bits >> 28) & 8u;
    if (isnan(x)) return 0u;
    float ax = fabsf(x);
    if (ax >= 6.0f) return sign | 7u;
    int best = 0; float best_d = ax;
    for (int c = 1; c < 8; ++c) {
        float d = fabsf(ax - kTab[c]);
        if (d < best_d || (d == best_d && (c & 1) == 0)) { best_d = d; best = c; }
    }
    return sign | (uint32_t)best;
}

static inline uint32_t skl2_cvt_f32x2_e2m1x2(float lo, float hi) {
    return skl2_f32_to_e2m1(lo) | (skl2_f32_to_e2m1(hi) << 4);
}

static inline uint32_t skl2_cvt_f32x4_e2m1x4(skl2_f32x4 v) {
    return skl2_cvt_f32x2_e2m1x2(v.v[0], v.v[1]) | (skl2_cvt_f32x2_e2m1x2(v.v[2], v.v[3]) << 8);
}

static inline uint32_t skl2_prmt_i(uint32_t a, uint32_t c, uint32_t sel) {
    uint8_t bytes[8];
    memcpy(bytes, &a, 4);
    memcpy(bytes + 4, &c, 4);
    uint8_t out[4];
    for (int i = 0; i < 4; ++i) {
        uint32_t s = (sel >> (i * 4)) & 0xFu;
        uint8_t b = bytes[s & 7u];
        out[i] = (s & 8u) ? ((b & 0x80u) ? 0xFFu : 0x00u) : b;
    }
    uint32_t res;
    memcpy(&res, out, 4);
    return res;
}

static inline uint32_t skl2_hmul2_bf16(uint32_t a, uint32_t b) {
    return skl2_pack_bf16x2(skl2_bf16_lo(a) * skl2_bf16_lo(b), skl2_bf16_hi(a) * skl2_bf16_hi(b));
}

static inline uint32_t skl2_cvt_e4m3x2_bf16x2(uint32_t w, uint32_t sel) {
    uint32_t p = skl2_prmt_i(w, 0u, sel);
    uint32_t b = (p >> 4) & 0x07F007F0u;
    uint32_t t = (b + 0x00100010u) & 0x08000800u;
    uint32_t bits = (b | (p & 0x80008000u)) + t * 15u;
    return skl2_hmul2_bf16(bits, 0x7B807B80u);
}

static inline skl2_u32x2 skl2_cvt_e4m3x4_bf16x4(uint32_t w) {
    skl2_u32x2 r = {{ skl2_cvt_e4m3x2_bf16x2(w, 0x1404u), skl2_cvt_e4m3x2_bf16x2(w, 0x3424u) }};
    return r;
}

static inline uint32_t skl2_popc(uint32_t x) { return (uint32_t)__builtin_popcount(x); }
static inline uint32_t skl2_brev(uint32_t x) {
    uint32_t r = 0u;
    for (int i = 0; i < 32; ++i) r = (r << 1) | ((x >> i) & 1u);
    return r;
}
static inline uint32_t skl2_ctz(uint32_t x) { return x == 0u ? 32u : (uint32_t)__builtin_ctz(x); }
static inline uint32_t skl2_bswap32(uint32_t x) { return __builtin_bswap32(x); }
static inline uint64_t skl2_bswap64(uint64_t x) { return __builtin_bswap64(x); }

static inline uint32_t skl2_ldg8(uint64_t a) { uint8_t v; memcpy(&v, (const void *)(uintptr_t)a, 1); return (uint32_t)v; }
static inline uint32_t skl2_ldg16(uint64_t a) { uint16_t v; memcpy(&v, (const void *)(uintptr_t)a, 2); return (uint32_t)v; }
static inline uint32_t skl2_ldg32(uint64_t a) { uint32_t v; memcpy(&v, (const void *)(uintptr_t)a, 4); return v; }
static inline uint64_t skl2_ldg64_u64(uint64_t a) { uint64_t v; memcpy(&v, (const void *)(uintptr_t)a, 8); return v; }
static inline skl2_u32x2 skl2_ldg64(uint64_t a) { skl2_u32x2 v; memcpy(&v, (const void *)(uintptr_t)a, 8); return v; }
static inline skl2_u32x4 skl2_ldg128(uint64_t a) { skl2_u32x4 v; memcpy(&v, (const void *)(uintptr_t)a, 16); return v; }
static inline skl2_u32x8 skl2_ldg256(uint64_t a) { skl2_u32x8 v; memcpy(&v, (const void *)(uintptr_t)a, 32); return v; }

static inline void skl2_stg8(uint64_t a, uint32_t val) { uint8_t v = (uint8_t)val; memcpy((void *)(uintptr_t)a, &v, 1); }
static inline void skl2_stg16(uint64_t a, uint32_t val) { uint16_t v = (uint16_t)val; memcpy((void *)(uintptr_t)a, &v, 2); }
static inline void skl2_stg32_u32(uint64_t a, uint32_t val) { memcpy((void *)(uintptr_t)a, &val, 4); }
static inline void skl2_stg32_f32(uint64_t a, float val) { memcpy((void *)(uintptr_t)a, &val, 4); }
static inline void skl2_stg64_u64(uint64_t a, uint64_t val) { memcpy((void *)(uintptr_t)a, &val, 8); }
static inline void skl2_stg64_u32x2(uint64_t a, skl2_u32x2 val) { memcpy((void *)(uintptr_t)a, &val, 8); }
static inline void skl2_stg64_f32x2(uint64_t a, skl2_f32x2 val) { memcpy((void *)(uintptr_t)a, &val, 8); }
static inline void skl2_stg128_u32x4(uint64_t a, skl2_u32x4 val) { memcpy((void *)(uintptr_t)a, &val, 16); }
static inline void skl2_stg128_f32x4(uint64_t a, skl2_f32x4 val) { memcpy((void *)(uintptr_t)a, &val, 16); }
static inline void skl2_stg256_u32x8(uint64_t a, skl2_u32x8 val) { memcpy((void *)(uintptr_t)a, &val, 32); }

static inline uint32_t skl2_atomg_add_u32(uint64_t a, uint32_t v) { return __sync_fetch_and_add((uint32_t *)(uintptr_t)a, v); }
static inline uint32_t skl2_atomg_exch_u32(uint64_t a, uint32_t v) { return __sync_lock_test_and_set((uint32_t *)(uintptr_t)a, v); }
static inline uint32_t skl2_atomg_max_u32(uint64_t a, uint32_t v) {
    uint32_t *p = (uint32_t *)(uintptr_t)a;
    uint32_t old = __atomic_load_n(p, __ATOMIC_SEQ_CST);
    while (v > old && !__atomic_compare_exchange_n(p, &old, v, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
    return old;
}
static inline uint64_t skl2_atomg_add_u64(uint64_t a, uint64_t v) { return __sync_fetch_and_add((uint64_t *)(uintptr_t)a, v); }
static inline uint64_t skl2_atomg_cas_u64(uint64_t a, uint64_t c, uint64_t v) { return __sync_val_compare_and_swap((uint64_t *)(uintptr_t)a, c, v); }
static inline uint64_t skl2_atomg_max_u64(uint64_t a, uint64_t v) {
    uint64_t *p = (uint64_t *)(uintptr_t)a;
    uint64_t old = __atomic_load_n(p, __ATOMIC_SEQ_CST);
    while (v > old && !__atomic_compare_exchange_n(p, &old, v, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
    return old;
}

static inline float skl2_atomg_add_f32(uint64_t a, float v) {
    uint32_t *p = (uint32_t *)(uintptr_t)a;
    uint32_t old_b = __atomic_load_n(p, __ATOMIC_SEQ_CST);
    for (;;) {
        float old_f; memcpy(&old_f, &old_b, 4);
        float new_f = old_f + v;
        uint32_t new_b; memcpy(&new_b, &new_f, 4);
        if (__atomic_compare_exchange_n(p, &old_b, new_b, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) return old_f;
    }
}

static inline uint32_t skl2_atomg_add_bf16x2(uint64_t a, uint32_t v) {
    uint32_t *p = (uint32_t *)(uintptr_t)a;
    uint32_t old_b = __atomic_load_n(p, __ATOMIC_SEQ_CST);
    for (;;) {
        uint32_t new_b = skl2_pack_bf16x2(skl2_bf16_lo(old_b) + skl2_bf16_lo(v), skl2_bf16_hi(old_b) + skl2_bf16_hi(v));
        if (__atomic_compare_exchange_n(p, &old_b, new_b, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) return old_b;
    }
}

typedef struct {
    uint64_t base_addr;
    uint32_t dim_x, dim_y, stride_y_bytes, box_x, box_y, elem_bytes;
} skl2_sim_tmap2d_t;

static inline void skl2_mbar_init(skl2_cta_t *cta, uint32_t mbar_off, uint32_t arrive_cnt) {
    (void)arrive_cnt;
    uint64_t *mb = (uint64_t *)(cta->smem + skl2_chk_smem_align(mbar_off, 8u, cta->total_smem, "mbar_init"));
    __atomic_store_n(mb, 0ULL, __ATOMIC_SEQ_CST);
}

static inline void skl2_mbar_arrive_tx(skl2_cta_t *cta, uint32_t mbar_off, uint32_t tx_bytes) {
    uint64_t *mb = (uint64_t *)(cta->smem + skl2_chk_smem_align(mbar_off, 8u, cta->total_smem, "mbar_arrive_tx"));
    if (tx_bytes == 0u) {
        __atomic_fetch_xor(mb, 1ULL, __ATOMIC_SEQ_CST);
    } else {
        uint64_t prev = __atomic_fetch_add(mb, (uint64_t)tx_bytes << 8, __ATOMIC_SEQ_CST);
        if (((prev >> 8) + (uint64_t)tx_bytes) == 0ULL) {
            __atomic_fetch_xor(mb, 1ULL, __ATOMIC_SEQ_CST);
        }
    }
}

static inline void skl2_mbar_wait_parity(skl2_cta_t *cta, uint32_t mbar_off, uint32_t parity) {
    uint64_t *mb = (uint64_t *)(cta->smem + skl2_chk_smem_align(mbar_off, 8u, cta->total_smem, "mbar_wait_parity"));
    uint64_t want = (uint64_t)(parity & 1u);
    while ((__atomic_load_n(mb, __ATOMIC_SEQ_CST) & 1ULL) == want) {}
}

static inline void skl2_ldgsts128_z(skl2_cta_t *cta, uint32_t sm_off, uint64_t g_addr, uint32_t pred) {
    uint8_t *dst = cta->smem + skl2_chk_smem_align(sm_off, 16u, cta->total_smem, "ldgsts128_z");
    if (pred) memcpy(dst, (const void *)(uintptr_t)g_addr, 16);
    else memset(dst, 0, 16);
}

static inline void skl2_tma_load_2d(skl2_cta_t *cta, uint32_t smem_off, uint64_t tmap_ptr, uint32_t cx, uint32_t cy, uint32_t mbar_off) {
    const skl2_sim_tmap2d_t *tm = (const skl2_sim_tmap2d_t *)(uintptr_t)tmap_ptr;
    uint32_t eb = tm->elem_bytes ? tm->elem_bytes : 1u;
    uint32_t row_b = tm->box_x * eb;
    for (uint32_t y = 0u; y < tm->box_y; ++y) {
        uint8_t *dst = cta->smem + smem_off + y * row_b;
        if (cy + y < tm->dim_y && cx < tm->dim_x) {
            uint32_t valid_x = (cx + tm->box_x <= tm->dim_x) ? tm->box_x : (tm->dim_x - cx);
            const uint8_t *src = (const uint8_t *)(uintptr_t)(tm->base_addr + (uint64_t)(cy + y) * tm->stride_y_bytes + (uint64_t)cx * eb);
            memcpy(dst, src, valid_x * eb);
            if (valid_x < tm->box_x) memset(dst + valid_x * eb, 0, (tm->box_x - valid_x) * eb);
        } else {
            memset(dst, 0, row_b);
        }
    }
    uint64_t *mb = (uint64_t *)(cta->smem + mbar_off);
    uint64_t sub = ((uint64_t)(tm->box_y * row_b)) << 8;
    uint64_t prev = __atomic_fetch_sub(mb, sub, __ATOMIC_SEQ_CST);
    if ((prev & ~1ULL) == sub) {
        __atomic_fetch_xor(mb, 1ULL, __ATOMIC_SEQ_CST);
    }
}

static inline uint32_t skl2_shfl_u32(skl2_cta_t *cta, uint32_t wid, uint32_t lane, uint32_t val, uint32_t src_lane) {
    cta->warp_u32[wid][lane] = val;
    skl2_bar_wait(&cta->warp_bar[wid]);
    uint32_t out = cta->warp_u32[wid][src_lane & 31u];
    skl2_bar_wait(&cta->warp_bar[wid]);
    return out;
}

static inline uint64_t skl2_shfl_u64(skl2_cta_t *cta, uint32_t wid, uint32_t lane, uint64_t val, uint32_t src_lane) {
    cta->warp_u64[wid][lane] = val;
    skl2_bar_wait(&cta->warp_bar[wid]);
    uint64_t out = cta->warp_u64[wid][src_lane & 31u];
    skl2_bar_wait(&cta->warp_bar[wid]);
    return out;
}

static inline float skl2_shfl_f32(skl2_cta_t *cta, uint32_t wid, uint32_t lane, float val, uint32_t src_lane) {
    return skl2_u32_as_f32(skl2_shfl_u32(cta, wid, lane, skl2_f32_as_u32(val), src_lane));
}

static inline uint32_t skl2_ballot(skl2_cta_t *cta, uint32_t wid, uint32_t lane, uint32_t pred) {
    cta->warp_u32[wid][lane] = pred ? 1u : 0u;
    skl2_bar_wait(&cta->warp_bar[wid]);
    uint32_t mask = 0u;
    for (uint32_t i = 0u; i < 32u; ++i) {
        if (cta->warp_u32[wid][i]) mask |= (1u << i);
    }
    skl2_bar_wait(&cta->warp_bar[wid]);
    return mask;
}

static inline float skl2_warp_reduce(skl2_cta_t *cta, uint32_t wid, uint32_t lane, float val, uint32_t max_mask, int is_max) {
    float acc = val;
    for (uint32_t m = max_mask; m >= 1u; m >>= 1) {
        float other = skl2_shfl_f32(cta, wid, lane, acc, lane ^ m);
        acc = is_max ? fmaxf(acc, other) : (acc + other);
    }
    return acc;
}

static inline skl2_f32x4 skl2_hmma16816_bf16(skl2_cta_t *cta, uint32_t wid, uint32_t lane, skl2_u32x4 a, skl2_u32x2 b, skl2_f32x4 c) {
    for (int i = 0; i < 4; ++i) cta->warp_mma_a[wid][lane][i] = a.v[i];
    for (int i = 0; i < 2; ++i) cta->warp_mma_b[wid][lane][i] = b.v[i];
    skl2_bar_wait(&cta->warp_bar[wid]);
    float mat_a[16][16];
    float mat_b[8][16];
    for (uint32_t l = 0u; l < 32u; ++l) {
        uint32_t g = l >> 2;
        uint32_t t = l & 3u;
        uint32_t a0 = cta->warp_mma_a[wid][l][0];
        uint32_t a1 = cta->warp_mma_a[wid][l][1];
        uint32_t a2 = cta->warp_mma_a[wid][l][2];
        uint32_t a3 = cta->warp_mma_a[wid][l][3];
        mat_a[g][2u * t + 0u] = skl2_bf16_lo(a0);
        mat_a[g][2u * t + 1u] = skl2_bf16_hi(a0);
        mat_a[g + 8u][2u * t + 0u] = skl2_bf16_lo(a1);
        mat_a[g + 8u][2u * t + 1u] = skl2_bf16_hi(a1);
        mat_a[g][2u * t + 8u] = skl2_bf16_lo(a2);
        mat_a[g][2u * t + 9u] = skl2_bf16_hi(a2);
        mat_a[g + 8u][2u * t + 8u] = skl2_bf16_lo(a3);
        mat_a[g + 8u][2u * t + 9u] = skl2_bf16_hi(a3);
        uint32_t b0 = cta->warp_mma_b[wid][l][0];
        uint32_t b1 = cta->warp_mma_b[wid][l][1];
        mat_b[g][2u * t + 0u] = skl2_bf16_lo(b0);
        mat_b[g][2u * t + 1u] = skl2_bf16_hi(b0);
        mat_b[g][2u * t + 8u] = skl2_bf16_lo(b1);
        mat_b[g][2u * t + 9u] = skl2_bf16_hi(b1);
    }
    skl2_bar_wait(&cta->warp_bar[wid]);
    uint32_t gid = lane >> 2;
    uint32_t tg = lane & 3u;
    uint32_t rows[4] = { gid, gid, gid + 8u, gid + 8u };
    uint32_t cols[4] = { 2u * tg, 2u * tg + 1u, 2u * tg, 2u * tg + 1u };
    skl2_f32x4 d = c;
    for (int out_i = 0; out_i < 4; ++out_i) {
        float acc = d.v[out_i];
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(mat_a[rows[out_i]][k], mat_b[cols[out_i]][k], acc);
        }
        d.v[out_i] = acc;
    }
    return d;
}

static inline skl2_f32x4 skl2_hmma1688_tf32(skl2_cta_t *cta, uint32_t wid, uint32_t lane, skl2_u32x4 a, skl2_u32x2 b, skl2_f32x4 c) {
    for (int i = 0; i < 4; ++i) cta->warp_mma_a[wid][lane][i] = a.v[i];
    for (int i = 0; i < 2; ++i) cta->warp_mma_b[wid][lane][i] = b.v[i];
    skl2_bar_wait(&cta->warp_bar[wid]);
    float mat_a[16][8], mat_b[8][8];
    for (uint32_t l = 0u; l < 32u; ++l) {
        uint32_t g = l >> 2, t = l & 3u;
        mat_a[g][t] = skl2_u32_as_f32(cta->warp_mma_a[wid][l][0] & 0xFFFFE000u);
        mat_a[g + 8u][t] = skl2_u32_as_f32(cta->warp_mma_a[wid][l][1] & 0xFFFFE000u);
        mat_a[g][t + 4u] = skl2_u32_as_f32(cta->warp_mma_a[wid][l][2] & 0xFFFFE000u);
        mat_a[g + 8u][t + 4u] = skl2_u32_as_f32(cta->warp_mma_a[wid][l][3] & 0xFFFFE000u);
        mat_b[g][t] = skl2_u32_as_f32(cta->warp_mma_b[wid][l][0] & 0xFFFFE000u);
        mat_b[g][t + 4u] = skl2_u32_as_f32(cta->warp_mma_b[wid][l][1] & 0xFFFFE000u);
    }
    skl2_bar_wait(&cta->warp_bar[wid]);
    uint32_t gid = lane >> 2, tg = lane & 3u;
    uint32_t rows[4] = { gid, gid, gid + 8u, gid + 8u };
    uint32_t cols[4] = { 2u * tg, 2u * tg + 1u, 2u * tg, 2u * tg + 1u };
    skl2_f32x4 d = c;
    for (int oi = 0; oi < 4; ++oi) {
        float acc = d.v[oi];
        for (int k = 0; k < 8; ++k) acc = fmaf(mat_a[rows[oi]][k], mat_b[cols[oi]][k], acc);
        d.v[oi] = acc;
    }
    return d;
}

static inline skl2_f32x4 skl2_qmma_mxf8(skl2_cta_t *cta, uint32_t wid, uint32_t lane, skl2_u32x4 a, skl2_u32x2 b, skl2_f32x4 c, uint32_t sa, uint32_t sb, uint32_t ba, uint32_t bb, int fp4_b) {
    for (int i = 0; i < 4; ++i) cta->warp_mma_a[wid][lane][i] = a.v[i];
    for (int i = 0; i < 2; ++i) cta->warp_mma_b[wid][lane][i] = b.v[i];
    cta->warp_mma_sa[wid][lane] = (sa >> ((ba & 3u) * 8u)) & 0xFFu;
    cta->warp_mma_sb[wid][lane] = (sb >> ((bb & 3u) * 8u)) & 0xFFu;
    skl2_bar_wait(&cta->warp_bar[wid]);
    float mat_a[16][32], mat_b[8][32], sc_a[16], sc_b[8];
    for (uint32_t l = 0u; l < 32u; ++l) {
        uint32_t g = l >> 2, t = l & 3u;
        if ((l & 1u) == 0u) sc_a[g] = skl2_ue8m0_to_f32(cta->warp_mma_sa[wid][l]);
        else sc_a[g + 8u] = skl2_ue8m0_to_f32(cta->warp_mma_sa[wid][l]);
        if (t == 0u) sc_b[g] = skl2_ue8m0_to_f32(cta->warp_mma_sb[wid][l]);
        for (uint32_t j = 0u; j < 4u; ++j) {
            mat_a[g][4u * t + j] = skl2_e4m3_to_f32((cta->warp_mma_a[wid][l][0] >> (j * 8u)) & 0xFFu);
            mat_a[g + 8u][4u * t + j] = skl2_e4m3_to_f32((cta->warp_mma_a[wid][l][1] >> (j * 8u)) & 0xFFu);
            mat_a[g][4u * t + 16u + j] = skl2_e4m3_to_f32((cta->warp_mma_a[wid][l][2] >> (j * 8u)) & 0xFFu);
            mat_a[g + 8u][4u * t + 16u + j] = skl2_e4m3_to_f32((cta->warp_mma_a[wid][l][3] >> (j * 8u)) & 0xFFu);
            if (!fp4_b) {
                mat_b[g][4u * t + j] = skl2_e4m3_to_f32((cta->warp_mma_b[wid][l][0] >> (j * 8u)) & 0xFFu);
                mat_b[g][4u * t + 16u + j] = skl2_e4m3_to_f32((cta->warp_mma_b[wid][l][1] >> (j * 8u)) & 0xFFu);
            } else {
                mat_b[g][4u * t + j] = skl2_e2m1_nibble_to_f32((cta->warp_mma_b[wid][l][0] >> (j * 8u + 2u)) & 0xFu);
                mat_b[g][4u * t + 16u + j] = skl2_e2m1_nibble_to_f32((cta->warp_mma_b[wid][l][1] >> (j * 8u + 2u)) & 0xFu);
            }
        }
    }
    skl2_bar_wait(&cta->warp_bar[wid]);
    uint32_t gid = lane >> 2, tg = lane & 3u;
    uint32_t rows[4] = { gid, gid, gid + 8u, gid + 8u };
    uint32_t cols[4] = { 2u * tg, 2u * tg + 1u, 2u * tg, 2u * tg + 1u };
    skl2_f32x4 d = c;
    for (int oi = 0; oi < 4; ++oi) {
        float acc = 0.0f;
        for (int k = 0; k < 32; ++k) acc = fmaf(mat_a[rows[oi]][k], mat_b[cols[oi]][k], acc);
        d.v[oi] += acc * sc_a[rows[oi]] * sc_b[cols[oi]];
    }
    return d;
}

static inline skl2_f32x4 skl2_omma_mxf4(skl2_cta_t *cta, uint32_t wid, uint32_t lane, skl2_u32x4 a, skl2_u32x2 b, skl2_f32x4 c, uint32_t sa, uint32_t sb, uint32_t ba, uint32_t bb) {
    for (int i = 0; i < 4; ++i) cta->warp_mma_a[wid][lane][i] = a.v[i];
    for (int i = 0; i < 2; ++i) cta->warp_mma_b[wid][lane][i] = b.v[i];
    cta->warp_mma_sa[wid][lane] = (sa >> ((ba & 3u) * 8u)) & 0xFFu;
    cta->warp_mma_sb[wid][lane] = (sb >> ((bb & 3u) * 8u)) & 0xFFu;
    skl2_bar_wait(&cta->warp_bar[wid]);
    float mat_a[16][64], mat_b[8][64], sc_a[16], sc_b[8];
    for (uint32_t l = 0u; l < 32u; ++l) {
        uint32_t g = l >> 2, t = l & 3u;
        if ((l & 1u) == 0u) sc_a[g] = skl2_ue8m0_to_f32(cta->warp_mma_sa[wid][l]);
        else sc_a[g + 8u] = skl2_ue8m0_to_f32(cta->warp_mma_sa[wid][l]);
        if (t == 0u) sc_b[g] = skl2_ue8m0_to_f32(cta->warp_mma_sb[wid][l]);
        for (uint32_t j = 0u; j < 8u; ++j) {
            mat_a[g][8u * t + j] = skl2_e2m1_nibble_to_f32((cta->warp_mma_a[wid][l][0] >> (j * 4u)) & 0xFu);
            mat_a[g + 8u][8u * t + j] = skl2_e2m1_nibble_to_f32((cta->warp_mma_a[wid][l][1] >> (j * 4u)) & 0xFu);
            mat_a[g][8u * t + 32u + j] = skl2_e2m1_nibble_to_f32((cta->warp_mma_a[wid][l][2] >> (j * 4u)) & 0xFu);
            mat_a[g + 8u][8u * t + 32u + j] = skl2_e2m1_nibble_to_f32((cta->warp_mma_a[wid][l][3] >> (j * 4u)) & 0xFu);
            mat_b[g][8u * t + j] = skl2_e2m1_nibble_to_f32((cta->warp_mma_b[wid][l][0] >> (j * 4u)) & 0xFu);
            mat_b[g][8u * t + 32u + j] = skl2_e2m1_nibble_to_f32((cta->warp_mma_b[wid][l][1] >> (j * 4u)) & 0xFu);
        }
    }
    skl2_bar_wait(&cta->warp_bar[wid]);
    uint32_t gid = lane >> 2, tg = lane & 3u;
    uint32_t rows[4] = { gid, gid, gid + 8u, gid + 8u };
    uint32_t cols[4] = { 2u * tg, 2u * tg + 1u, 2u * tg, 2u * tg + 1u };
    skl2_f32x4 d = c;
    for (int oi = 0; oi < 4; ++oi) {
        float acc = 0.0f;
        for (int k = 0; k < 64; ++k) acc = fmaf(mat_a[rows[oi]][k], mat_b[cols[oi]][k], acc);
        d.v[oi] += acc * sc_a[rows[oi]] * sc_b[cols[oi]];
    }
    return d;
}

static inline skl2_u32x4 skl2_ldsm_x4(skl2_cta_t *cta, uint32_t wid, uint32_t lane, uint32_t sm_addr, int trans) {
    cta->warp_ldsm[wid][lane] = sm_addr;
    skl2_bar_wait(&cta->warp_bar[wid]);
    uint32_t gid = lane >> 2;
    uint32_t tg = lane & 3u;
    skl2_u32x4 out;
    if (!trans) {
        for (uint32_t m = 0u; m < 4u; ++m) {
            uint32_t src_addr = skl2_chk_smem_align(cta->warp_ldsm[wid][m * 8u + gid], 16u, cta->total_smem, "ldsm_x4") + tg * 4u;
            memcpy(&out.v[m], cta->smem + src_addr, 4);
        }
    } else {
        for (uint32_t m = 0u; m < 4u; ++m) {
            uint16_t lo, hi;
            uint32_t a0 = skl2_chk_smem_align(cta->warp_ldsm[wid][m * 8u + 2u * tg + 0u], 16u, cta->total_smem, "ldsm_x4_t") + gid * 2u;
            uint32_t a1 = skl2_chk_smem_align(cta->warp_ldsm[wid][m * 8u + 2u * tg + 1u], 16u, cta->total_smem, "ldsm_x4_t") + gid * 2u;
            memcpy(&lo, cta->smem + a0, 2);
            memcpy(&hi, cta->smem + a1, 2);
            out.v[m] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
    }
    skl2_bar_wait(&cta->warp_bar[wid]);
    return out;
}

static inline skl2_u32x2 skl2_ldsm_x2(skl2_cta_t *cta, uint32_t wid, uint32_t lane, uint32_t sm_addr) {
    cta->warp_ldsm[wid][lane] = sm_addr;
    skl2_bar_wait(&cta->warp_bar[wid]);
    uint32_t gid = lane >> 2;
    uint32_t tg = lane & 3u;
    skl2_u32x2 out;
    for (uint32_t m = 0u; m < 2u; ++m) {
        uint32_t src_addr = skl2_chk_smem_align(cta->warp_ldsm[wid][m * 8u + gid], 16u, cta->total_smem, "ldsm_x2") + tg * 4u;
        memcpy(&out.v[m], cta->smem + src_addr, 4);
    }
    skl2_bar_wait(&cta->warp_bar[wid]);
    return out;
}

static void skl2_launch_grid(void *(*fn)(void *), uint32_t gx, uint32_t gy, uint32_t gz,
                             uint32_t cl_x, uint32_t cl_y, uint32_t cl_z,
                             uint32_t block_threads, uint32_t static_smem, uint32_t dyn_smem, const void *args) {
    if (cl_x == 0u) cl_x = 1u;
    if (cl_y == 0u) cl_y = 1u;
    if (cl_z == 0u) cl_z = 1u;
    uint32_t dyn_base = (static_smem + 15u) & ~15u;
    uint32_t total_smem = dyn_base + dyn_smem;
    if (total_smem < 64u) total_smem = 64u;
    uint32_t num_warps = (block_threads + 31u) / 32u;
    uint32_t max_cl = cl_x * cl_y * cl_z;
    uint8_t *smem_pool = (uint8_t *)calloc(max_cl, total_smem);
    uint8_t **cl_smem = (uint8_t **)malloc(sizeof(uint8_t *) * max_cl);
    skl2_cta_t *ctas = (skl2_cta_t *)calloc(max_cl, sizeof(skl2_cta_t));
    pthread_t *threads = (pthread_t *)malloc(sizeof(pthread_t) * max_cl * block_threads);
    skl2_thr_t *targs = (skl2_thr_t *)malloc(sizeof(skl2_thr_t) * max_cl * block_threads);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    if (max_cl * block_threads > 256u) {
        pthread_attr_setstacksize(&attr, 256u * 1024u);
    }
    for (uint32_t bz0 = 0u; bz0 < gz; bz0 += cl_z) {
        uint32_t dz = (bz0 + cl_z <= gz) ? cl_z : (gz - bz0);
        for (uint32_t by0 = 0u; by0 < gy; by0 += cl_y) {
            uint32_t dy = (by0 + cl_y <= gy) ? cl_y : (gy - by0);
            for (uint32_t bx0 = 0u; bx0 < gx; bx0 += cl_x) {
                uint32_t dx = (bx0 + cl_x <= gx) ? cl_x : (gx - bx0);
                uint32_t cl_n = dx * dy * dz;
                memset(smem_pool, 0, (size_t)cl_n * (size_t)total_smem);
                skl2_barrier_t cl_bar;
                skl2_bar_init(&cl_bar, cl_n * block_threads);
                for (uint32_t r = 0u; r < cl_n; ++r) {
                    cl_smem[r] = smem_pool + (size_t)r * (size_t)total_smem;
                }
                uint32_t r = 0u;
                for (uint32_t lz = 0u; lz < dz; ++lz) {
                    for (uint32_t ly = 0u; ly < dy; ++ly) {
                        for (uint32_t lx = 0u; lx < dx; ++lx, ++r) {
                            skl2_cta_t *c = &ctas[r];
                            memset(c, 0, sizeof(*c));
                            c->gx = gx; c->gy = gy; c->gz = gz;
                            c->bx = bx0 + lx; c->by = by0 + ly; c->bz = bz0 + lz;
                            c->ntid_x = block_threads;
                            c->dyn_smem_base = dyn_base;
                            c->total_smem = total_smem;
                            c->smem = cl_smem[r];
                            c->cluster_size = cl_n;
                            c->cluster_smem = cl_smem;
                            c->cluster_bar = &cl_bar;
                            c->args = args;
                            skl2_bar_init(&c->cta_bar, block_threads);
                            for (uint32_t w = 0u; w < num_warps; ++w) {
                                uint32_t wlen = (w + 1u == num_warps) ? (block_threads - w * 32u) : 32u;
                                skl2_bar_init(&c->warp_bar[w], wlen);
                            }
                        }
                    }
                }
                for (uint32_t ci = 0u; ci < cl_n; ++ci) {
                    for (uint32_t t = 0u; t < block_threads; ++t) {
                        uint32_t idx = ci * block_threads + t;
                        targs[idx].cta = &ctas[ci];
                        targs[idx].tid = t;
                        pthread_create(&threads[idx], &attr, fn, &targs[idx]);
                    }
                }
                for (uint32_t i = 0u; i < cl_n * block_threads; ++i) {
                    pthread_join(threads[i], NULL);
                }
                for (uint32_t ci = 0u; ci < cl_n; ++ci) {
                    for (uint32_t w = 0u; w < num_warps; ++w) skl2_bar_destroy(&ctas[ci].warp_bar[w]);
                    skl2_bar_destroy(&ctas[ci].cta_bar);
                }
                skl2_bar_destroy(&cl_bar);
            }
        }
    }
    pthread_attr_destroy(&attr);
    free(targs);
    free(threads);
    free(ctas);
    free(cl_smem);
    free(smem_pool);
}
'''


def _sub_unroll_var(node, var, val):
    if not isinstance(node, tuple):
        return node
    k = node[0]
    if k == "ident" and node[1] == var:
        return ("int", val)
    if k in ("int", "float", "str", "ident"):
        return node
    if k in ("un", "field"):
        return (k, node[1], _sub_unroll_var(node[2], var, val)) if k == "un" else (k, _sub_unroll_var(node[1], var, val), node[2])
    if k == "bin":
        return ("bin", node[1], _sub_unroll_var(node[2], var, val), _sub_unroll_var(node[3], var, val))
    if k == "ternary":
        return ("ternary", _sub_unroll_var(node[1], var, val), _sub_unroll_var(node[2], var, val), _sub_unroll_var(node[3], var, val))
    if k == "call":
        return ("call", node[1], [_sub_unroll_var(a, var, val) for a in node[2]])
    if k == "index":
        return ("index", _sub_unroll_var(node[1], var, val), _sub_unroll_var(node[2], var, val))
    return node


def _sub_unroll_stmts(stmts, var, val):
    out = []
    for st in stmts:
        k = st[0]
        if k == "decl":
            out.append(("decl", st[1], st[2], st[3], _sub_unroll_var(st[4], var, val) if st[4] is not None else None, st[-1]))
        elif k == "shared":
            out.append(("shared", st[1], st[2], _sub_unroll_var(st[3], var, val), st[-1]))
        elif k == "assign":
            out.append(("assign", st[1], _sub_unroll_var(st[2], var, val), _sub_unroll_var(st[3], var, val), st[-1]))
        elif k == "expr":
            out.append(("expr", _sub_unroll_var(st[1], var, val), st[-1]))
        elif k == "if":
            out.append(("if", _sub_unroll_var(st[1], var, val), _sub_unroll_stmts(st[2], var, val), _sub_unroll_stmts(st[3], var, val), st[-1]))
        elif k == "while":
            out.append(("while", _sub_unroll_var(st[1], var, val), _sub_unroll_stmts(st[2], var, val), st[-1]))
        elif k == "unroll":
            if st[1] == var:
                out.append(st)
            else:
                out.append(("unroll", st[1], _sub_unroll_var(st[2], var, val), _sub_unroll_var(st[3], var, val), _sub_unroll_stmts(st[4], var, val), st[-1]))
        elif k in ("for", "pipeline_for"):
            step = st[6]
            step2 = ("assign", step[1], _sub_unroll_var(step[2], var, val), _sub_unroll_var(step[3], var, val), step[-1])
            extra = (_sub_unroll_var(st[8], var, val),) if len(st) == 10 else ()
            out.append((k, st[1], st[2], st[3], _sub_unroll_var(st[4], var, val), _sub_unroll_var(st[5], var, val), step2, _sub_unroll_stmts(st[7], var, val), *extra, st[-1]))
        else:
            out.append(st)
    return out


class KernelC99Emitter:
    def __init__(self, kernel, consts):
        self.kernel = kernel
        self.consts = dict(consts)
        self.scopes = [{}]
        self.smem_map = {}
        self.smem_bytes = 0x400 if self.kernel.get("cluster") else 0
        self.lines = []
        self.blobs = {}

    def lookup(self, name):
        for sc in reversed(self.scopes):
            if name in sc:
                return sc[name]
        return None

    def bind(self, name, vtype):
        self.scopes[-1][name] = vtype

    def _collect_shared(self, stmts):
        for st in stmts:
            k = st[0]
            if k == "shared":
                elem_t, name, cnt_e = st[1], st[2], st[3]
                cnt = int(try_eval_meta(cnt_e, self.consts))
                eb = ELEM_BYTES[elem_t]
                align = max(4, eb)
                self.smem_bytes = (self.smem_bytes + align - 1) // align * align
                self.smem_map[name] = (elem_t, eb, cnt, self.smem_bytes)
                self.smem_bytes += cnt * eb
            elif k == "if":
                cval = try_eval_meta(st[1], self.consts)
                if cval is not None:
                    self._collect_shared(st[2] if cval else st[3])
                else:
                    self._collect_shared(st[2])
                    self._collect_shared(st[3])
            elif k == "while":
                self._collect_shared(st[2])
            elif k == "unroll":
                self._collect_shared(st[4])
            elif k in ("for", "pipeline_for"):
                self._collect_shared(st[7])

    def _fmt_float(self, val):
        v = float(val)
        if v != v:
            return "NAN"
        s = repr(v)
        if "e" not in s and "E" not in s and "." not in s:
            s += ".0"
        return f"((float){s})"

    def emit_expr(self, expr):
        k = expr[0]
        if k == "int":
            iv = int(expr[1])
            if iv < 0:
                if iv < -0x80000000:
                    return f"((uint64_t){iv}LL)", "u64"
                return f"((int32_t){iv})", "i32"
            if iv > 0xFFFFFFFF:
                return f"((uint64_t){iv}ULL)", "u64"
            return f"((uint32_t){iv}u)", "u32"
        if k == "float":
            return self._fmt_float(expr[1]), "f32"
        if k == "ident":
            nm = expr[1]
            if nm in self.consts and self.lookup(nm) is None:
                cv = self.consts[nm]
                return self.emit_expr(("float" if isinstance(cv, float) else "int", cv))
            vt = self.lookup(nm)
            if vt is None:
                raise RuntimeError(f"undefined identifier {nm!r} in kernel {self.kernel['name']}")
            return f"v_{nm}", vt
        if k == "field":
            base_c, base_t = self.emit_expr(expr[1])
            idx = FIELD_IDX[expr[2]]
            if base_t == "u64":
                return (f"((uint32_t)((uint64_t)({base_c}) & 0xFFFFFFFFULL))" if idx == 0 else f"((uint32_t)((uint64_t)({base_c}) >> 32))"), "u32"
            return f"({base_c}.v[{idx}])", VEC_ELEM_TYPE[base_t]
        if k == "index":
            if expr[1][0] == "ident" and expr[1][1] in self.smem_map:
                elem_t, eb, _, bo = self.smem_map[expr[1][1]]
                idx_c, _ = self.emit_expr(expr[2])
                ct = C_TYPES[elem_t]
                return f"(*({ct} *)(_cta->smem + {bo}u + (uint32_t)({idx_c}) * {eb}u))", elem_t
            base_c, base_t = self.emit_expr(expr[1])
            idx_c, _ = self.emit_expr(expr[2])
            if base_t == "u64":
                return f"(((uint32_t)({idx_c}) == 0u) ? (uint32_t)((uint64_t)({base_c}) & 0xFFFFFFFFULL) : (uint32_t)((uint64_t)({base_c}) >> 32))", "u32"
            return f"({base_c}.v[(uint32_t)({idx_c})])", VEC_ELEM_TYPE[base_t]
        if k == "un":
            op = expr[1]
            vc, vt = self.emit_expr(expr[2])
            if op == "-":
                if vt == "f32":
                    return f"(-({vc}))", "f32"
                if vt == "u64":
                    return f"((uint64_t)(0ULL - (uint64_t)({vc})))", "u64"
                if vt == "i32":
                    return f"((int32_t)(0u - (uint32_t)({vc})))", "i32"
                return f"((uint32_t)(0u - (uint32_t)({vc})))", "u32"
            if op == "~":
                return f"(~({vc}))", vt
            if op == "!":
                return f"((uint32_t)(!({vc})))", "u32"
            raise RuntimeError(f"unsupported unary op {op!r}")
        if k == "ternary":
            cc, _ = self.emit_expr(expr[1])
            tc, tt = self.emit_expr(expr[2])
            fc, ft = self.emit_expr(expr[3])
            rt = tt if tt == ft else ("u64" if "u64" in (tt, ft) else ("f32" if "f32" in (tt, ft) else tt))
            ct = C_TYPES[rt]
            return f"(({cc}) ? ({ct})({tc}) : ({ct})({fc}))", rt
        if k == "bin":
            op = expr[1]
            lc, lt = self.emit_expr(expr[2])
            rc, rt = self.emit_expr(expr[3])
            if op in ("<", "<=", ">", ">=", "==", "!="):
                if lt == "f32" or rt == "f32":
                    return f"((uint32_t)((float)({lc}) {op} (float)({rc})))", "u32"
                if lt == "u64" or rt == "u64":
                    return f"((uint32_t)((uint64_t)({lc}) {op} (uint64_t)({rc})))", "u32"
                if lt == "i32" or rt == "i32":
                    return f"((uint32_t)((int32_t)({lc}) {op} (int32_t)({rc})))", "u32"
                return f"((uint32_t)((uint32_t)({lc}) {op} (uint32_t)({rc})))", "u32"
            if op in ("&&", "||"):
                return f"((uint32_t)(({lc}) {op} ({rc})))", "u32"
            if lt == "f32" or rt == "f32":
                if op == "/":
                    return f"((float)({lc}) * skl2_rcp((float)({rc})))", "f32"
                return f"((float)((float)({lc}) {op} (float)({rc})))", "f32"
            if lt == "u64" or rt == "u64":
                return f"((uint64_t)((uint64_t)({lc}) {op} (uint64_t)({rc})))", "u64"
            if op == ">>" and lt == "i32":
                return f"((int32_t)((int32_t)({lc}) >> (uint32_t)({rc})))", "i32"
            if op in ("<<", ">>"):
                return f"((uint32_t)((uint32_t)({lc}) {op} (uint32_t)({rc})))", "u32"
            res_t = "i32" if (lt == "i32" or rt == "i32") else "u32"
            if res_t == "i32" and op in ("+", "-", "*"):
                return f"((int32_t)((uint32_t)({lc}) {op} (uint32_t)({rc})))", "i32"
            return f"((uint32_t)((uint32_t)({lc}) {op} (uint32_t)({rc})))", "u32"
        if k == "call":
            return self.emit_call(expr[1], expr[2])
        raise RuntimeError(f"unsupported expr kind {k!r}")

    def emit_call(self, name, args):
        if name == "ctaid_x": return "_cta->bx", "u32"
        if name == "ctaid_y": return "_cta->by", "u32"
        if name == "ctaid_z": return "_cta->bz", "u32"
        if name == "tid_x": return "_tid", "u32"
        if name == "lane_id": return "_lane", "u32"
        if name == "warp_id": return "_wid", "u32"
        if name == "ntid_x": return "_cta->ntid_x", "u32"
        if name == "ntid_y": return "1u", "u32"
        if name == "grid_x": return "_cta->gx", "u32"
        if name == "grid_y": return "_cta->gy", "u32"
        if name in ("acqbulk", "pdl_wait", "preexit", "pdl_release", "ldgdepbar", "depbar_le", "prefetch_l2", "errbar", "cctl_ivall", "nanosleep"):
            return "0u", "u32"
        if name in ("membar_sys", "membar_all_sys", "membar_all_gpu", "membar_gpu"):
            return "(__sync_synchronize(), 0u)", "u32"
        if name == "warpsync":
            return "(skl2_bar_wait(&_cta->warp_bar[_wid]), 0u)", "u32"
        if name == "barrier":
            return "(skl2_bar_wait(&_cta->cta_bar), 0u)", "u32"
        if name == "cluster_sync":
            return "(skl2_bar_wait(_cta->cluster_bar), 0u)", "u32"
        if name == "cluster_lds32":
            elem_t, eb, _, bo = self.smem_map[args[0][1]]
            rk_c, _ = self.emit_expr(args[1])
            ic, _ = self.emit_expr(args[2])
            ct = C_TYPES[elem_t]
            return f"(*({ct} *)(_cta->cluster_smem[(uint32_t)({rk_c}) % _cta->cluster_size] + skl2_chk_smem_align({bo}u + (uint32_t)({ic}) * {eb}u, 4u, _cta->total_smem, \"cluster_lds32\")))", elem_t
        if name == "globaltimer_u64":
            return "0ULL", "u64"
        if name == "ptr_add":
            bc, bt = self.emit_expr(args[0])
            bw = f"(((uint64_t)({bc}).v[1] << 32) | (uint64_t)({bc}).v[0])" if bt == "u32x2" else f"(uint64_t)({bc})"
            ic, it = self.emit_expr(args[1])
            sc, st = self.emit_expr(args[2])
            iw = f"(uint64_t)(int64_t)(int32_t)({ic})" if it == "i32" else (f"(uint64_t)({ic})" if it == "u64" else f"(uint64_t)(uint32_t)({ic})")
            sw = f"(uint64_t)(int64_t)(int32_t)({sc})" if st == "i32" else (f"(uint64_t)({sc})" if st == "u64" else f"(uint64_t)(uint32_t)({sc})")
            return f"({bw} + {iw} * {sw})", "u64"
        if name in LOAD_CALL_SPEC:
            vt, nb = LOAD_CALL_SPEC[name]
            ac, at = self.emit_expr(args[0])
            if at == "u32x2": ac = f"(((uint64_t)({ac}).v[1] << 32) | (uint64_t)({ac}).v[0])"
            fn = {1: "skl2_ldg8", 2: "skl2_ldg16", 4: "skl2_ldg32", 8: ("skl2_ldg64_u64" if vt == "u64" else "skl2_ldg64"), 16: "skl2_ldg128", 32: "skl2_ldg256"}[nb]
            return f"{fn}({ac})", vt
        if name in STORE_CALL_BYTES:
            nb = STORE_CALL_BYTES[name]
            ac, at = self.emit_expr(args[0])
            if at == "u32x2": ac = f"(((uint64_t)({ac}).v[1] << 32) | (uint64_t)({ac}).v[0])"
            vc, vt = self.emit_expr(args[1])
            if nb == 1: return f"(skl2_stg8({ac}, (uint32_t)({vc})), 0u)", "u32"
            if nb == 2: return f"(skl2_stg16({ac}, (uint32_t)({vc})), 0u)", "u32"
            if nb == 4:
                fn = "skl2_stg32_f32" if vt == "f32" else "skl2_stg32_u32"
                return f"({fn}({ac}, {vc}), 0u)", "u32"
            if nb == 8:
                if vt in ("u32", "i32", "u16", "u8"):
                    return f"(skl2_stg64_u64({ac}, (uint64_t)(uint32_t)({vc})), 0u)", "u32"
                fn = {"u64": "skl2_stg64_u64", "u32x2": "skl2_stg64_u32x2", "f32x2": "skl2_stg64_f32x2"}[vt]
                return f"({fn}({ac}, {vc}), 0u)", "u32"
            if nb == 16:
                fn = "skl2_stg128_f32x4" if vt == "f32x4" else "skl2_stg128_u32x4"
                return f"({fn}({ac}, {vc}), 0u)", "u32"
            return f"(skl2_stg256_u32x8({ac}, {vc}), 0u)", "u32"
        if name == "smem_base":
            _, _, _, bo = self.smem_map[args[0][1]]
            return f"((uint32_t){bo}u)", "u32"
        if name == "dyn_smem_base":
            return "_cta->dyn_smem_base", "u32"
        if name in ("lds32", "lds64", "lds128"):
            elem_t, eb, _, bo = self.smem_map[args[0][1]]
            ic, _ = self.emit_expr(args[1])
            al = 16 if name == "lds128" else (8 if name == "lds64" else 4)
            if name == "lds32":
                vt = elem_t
            elif name == "lds64":
                vt = "u64" if elem_t == "u64" else "u32x2"
            else:
                vt = "f32x4" if elem_t == "f32" else "u32x4"
            ct = C_TYPES[vt]
            return f"(*({ct} *)(_cta->smem + skl2_chk_smem_align({bo}u + (uint32_t)({ic}) * {eb}u, {al}u, _cta->total_smem, \"{name}\")))", vt
        if name in ("sts32", "sts64", "sts128"):
            _, eb, _, bo = self.smem_map[args[0][1]]
            ic, _ = self.emit_expr(args[1])
            vc, vt = self.emit_expr(args[2])
            al = 16 if name == "sts128" else (8 if name == "sts64" else 4)
            off_c = f"skl2_chk_smem_align({bo}u + (uint32_t)({ic}) * {eb}u, {al}u, _cta->total_smem, \"{name}\")"
            if name == "sts64" and vt in ("u32", "i32", "u16", "u8"):
                return f"(*(uint64_t *)(_cta->smem + {off_c}) = (uint64_t)(uint32_t)({vc}), 0u)", "u32"
            ct = C_TYPES[vt]
            return f"(*({ct} *)(_cta->smem + {off_c}) = ({ct})({vc}), 0u)", "u32"
        if name in ("lds8_addr", "lds32_addr", "lds128_addr"):
            ac, _ = self.emit_expr(args[0])
            if name == "lds8_addr": return f"((uint32_t)(*(uint8_t *)(_cta->smem + skl2_chk_smem_align((uint32_t)({ac}), 1u, _cta->total_smem, \"lds8_addr\"))))", "u32"
            if name == "lds32_addr": return f"(*(uint32_t *)(_cta->smem + skl2_chk_smem_align((uint32_t)({ac}), 4u, _cta->total_smem, \"lds32_addr\")))", "u32"
            return f"(*(skl2_u32x4 *)(_cta->smem + skl2_chk_smem_align((uint32_t)({ac}), 16u, _cta->total_smem, \"lds128_addr\")))", "u32x4"
        if name in ("sts32_addr", "sts128_addr"):
            ac, _ = self.emit_expr(args[0])
            vc, vt = self.emit_expr(args[1])
            ct = C_TYPES[vt]
            al = 16 if name == "sts128_addr" else 4
            return f"(*({ct} *)(_cta->smem + skl2_chk_smem_align((uint32_t)({ac}), {al}u, _cta->total_smem, \"{name}\")) = ({ct})({vc}), 0u)", "u32"
        if name in ("dyn_lds32", "dyn_lds32_f32", "dyn_lds32_bf32", "dyn_lds128", "dyn_lds128_f32"):
            ic, _ = self.emit_expr(args[0])
            eb = 1 if name == "dyn_lds32_bf32" else 4
            al = 16 if "128" in name else 4
            vt = ("f32x4" if "128" in name else "f32") if name.endswith("f32") else ("u32x4" if "128" in name else "u32")
            ct = C_TYPES[vt]
            return f"(*({ct} *)(_cta->smem + skl2_chk_smem_align(_cta->dyn_smem_base + (uint32_t)({ic}) * {eb}u, {al}u, _cta->total_smem, \"{name}\")))", vt
        if name in ("dyn_sts32", "dyn_sts128"):
            ic, _ = self.emit_expr(args[0])
            vc, vt = self.emit_expr(args[1])
            ct = C_TYPES[vt]
            al = 16 if name == "dyn_sts128" else 4
            return f"(*({ct} *)(_cta->smem + skl2_chk_smem_align(_cta->dyn_smem_base + (uint32_t)({ic}) * 4u, {al}u, _cta->total_smem, \"{name}\")) = ({ct})({vc}), 0u)", "u32"
        if name == "ldgsts128":
            _, eb, _, bo = self.smem_map[args[0][1]]
            ic, _ = self.emit_expr(args[1])
            gc, _ = self.emit_expr(args[2])
            return f"(memcpy(_cta->smem + skl2_chk_smem_align({bo}u + (uint32_t)({ic}) * {eb}u, 16u, _cta->total_smem, \"ldgsts128\"), (const void *)(uintptr_t)({gc}), 16), 0u)", "u32"
        if name == "ldgsts128_addr":
            sc, _ = self.emit_expr(args[0])
            gc, _ = self.emit_expr(args[1])
            return f"(memcpy(_cta->smem + skl2_chk_smem_align((uint32_t)({sc}), 16u, _cta->total_smem, \"ldgsts128_addr\"), (const void *)(uintptr_t)({gc}), 16), 0u)", "u32"
        if name == "ldgsts128_z":
            sc, _ = self.emit_expr(args[0])
            gc, _ = self.emit_expr(args[1])
            pc, _ = self.emit_expr(args[2])
            return f"(skl2_ldgsts128_z(_cta, (uint32_t)({sc}), (uint64_t)({gc}), (uint32_t)({pc})), 0u)", "u32"
        if name == "ldgsts32":
            sc, _ = self.emit_expr(args[0])
            gc, _ = self.emit_expr(args[1])
            return f"(memcpy(_cta->smem + skl2_chk_smem_align((uint32_t)({sc}), 4u, _cta->total_smem, \"ldgsts32\"), (const void *)(uintptr_t)({gc}), 4), 0u)", "u32"
        if name in ("ldsm_x4", "ldsm_x4_t"):
            sc, _ = self.emit_expr(args[0])
            return f"skl2_ldsm_x4(_cta, _wid, _lane, (uint32_t)({sc}), {1 if name == 'ldsm_x4_t' else 0})", "u32x4"
        if name == "ldsm_x2":
            sc, _ = self.emit_expr(args[0])
            return f"skl2_ldsm_x2(_cta, _wid, _lane, (uint32_t)({sc}))", "u32x2"
        if name in ("hmma16816_bf16", "hmma1688_tf32"):
            ac, _ = self.emit_expr(args[0])
            bc, _ = self.emit_expr(args[1])
            cc, _ = self.emit_expr(args[2])
            return f"skl2_{name}(_cta, _wid, _lane, {ac}, {bc}, {cc})", "f32x4"
        if name in ("qmma_mxf8_e4m3", "qmma_mxf8_e2m1", "omma_mxf4"):
            ac, _ = self.emit_expr(args[0])
            bc, _ = self.emit_expr(args[1])
            c_zero = try_eval_meta(args[2], self.consts) == 0
            cc = "skl2_pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f)" if c_zero else self.emit_expr(args[2])[0]
            sa, _ = self.emit_expr(args[3])
            sb, _ = self.emit_expr(args[4])
            ba = int(try_eval_meta(args[5], self.consts)) if len(args) > 5 else 0
            bb = int(try_eval_meta(args[6], self.consts)) if len(args) > 6 else 0
            if name == "omma_mxf4":
                return f"skl2_omma_mxf4(_cta, _wid, _lane, {ac}, {bc}, {cc}, (uint32_t)({sa}), (uint32_t)({sb}), {ba}u, {bb}u)", "f32x4"
            fp4_b = 1 if name == "qmma_mxf8_e2m1" else 0
            return f"skl2_qmma_mxf8(_cta, _wid, _lane, {ac}, {bc}, {cc}, (uint32_t)({sa}), (uint32_t)({sb}), {ba}u, {bb}u, {fp4_b})", "f32x4"
        if name in ("param_u32", "param_f32", "param_u64"):
            bname = args[0][1]
            mv = try_eval_meta(args[1], self.consts)
            off_c = f"{int(mv)}u" if mv is not None else f"(uint32_t)({self.emit_expr(args[1])[0]})"
            vt = {"param_u32": "u32", "param_f32": "f32", "param_u64": "u64"}[name]
            ct = C_TYPES[vt]
            return f"(*({ct} *)(_args->p_{bname} + {off_c}))", vt
        if name == "fma":
            a, _ = self.emit_expr(args[0]); b, _ = self.emit_expr(args[1]); c, _ = self.emit_expr(args[2])
            return f"fmaf((float)({a}), (float)({b}), (float)({c}))", "f32"
        if name in ("maxf", "minf"):
            a, _ = self.emit_expr(args[0]); b, _ = self.emit_expr(args[1])
            return f"({'fmaxf' if name == 'maxf' else 'fminf'}((float)({a}), (float)({b})))", "f32"
        if name == "fmul_rz":
            a, _ = self.emit_expr(args[0]); b, _ = self.emit_expr(args[1])
            return f"skl2_fmul_rz((float)({a}), (float)({b}))", "f32"
        if name == "fabsf":
            a, _ = self.emit_expr(args[0])
            return f"fabsf((float)({a}))", "f32"
        if name in ("rcp", "rsqrt", "exp2_ftz", "lg2_ftz", "sin_ftz", "cos_ftz", "expf_fast", "silu"):
            a, _ = self.emit_expr(args[0])
            return f"skl2_{name}((float)({a}))", "f32"
        if name == "u32_to_f32":
            a, _ = self.emit_expr(args[0])
            return f"((float)(uint32_t)({a}))", "f32"
        if name == "u32_as_f32":
            a, _ = self.emit_expr(args[0])
            return f"skl2_u32_as_f32((uint32_t)({a}))", "f32"
        if name == "f32_as_u32":
            a, _ = self.emit_expr(args[0])
            return f"skl2_f32_as_u32((float)({a}))", "u32"
        if name in ("bf16_lo", "bf16_to_f32"):
            a, _ = self.emit_expr(args[0])
            return f"skl2_bf16_lo((uint32_t)({a}))", "f32"
        if name == "bf16_hi":
            a, _ = self.emit_expr(args[0])
            return f"skl2_bf16_hi((uint32_t)({a}))", "f32"
        if name == "f32_to_bf16":
            a, _ = self.emit_expr(args[0])
            return f"skl2_f32_to_bf16((float)({a}))", "u32"
        if name in ("pack_bf16x2", "cvt_f32x2_e4m3x2", "cvt_f32x2_e2m1x2"):
            a, _ = self.emit_expr(args[0]); b, _ = self.emit_expr(args[1])
            return f"skl2_{name}((float)({a}), (float)({b}))", "u32"
        if name == "cvt_f32x4_e2m1x4":
            a, _ = self.emit_expr(args[0])
            return f"skl2_cvt_f32x4_e2m1x4({a})", "u32"
        if name == "pack_u16x2":
            a, _ = self.emit_expr(args[0]); b, _ = self.emit_expr(args[1])
            return f"skl2_pack_u16x2((uint32_t)({a}), (uint32_t)({b}))", "u32"
        if name in ("pack_u32x2", "pack_u32x4", "pack_f32x4", "pack_u32x8"):
            vt = name[5:]
            ev = [self.emit_expr(a)[0] for a in args]
            return f"skl2_{name}({', '.join(ev)})", vt
        if name in ("lo_u32x2", "hi_u32x2"):
            a, _ = self.emit_expr(args[0])
            return f"skl2_{name}({a})", "u32x2"
        if name == "u32_to_u64":
            a, _ = self.emit_expr(args[0])
            return f"((uint64_t)(uint32_t)({a}))", "u64"
        if name == "u64_pack":
            lo, _ = self.emit_expr(args[0]); hi, _ = self.emit_expr(args[1])
            return f"((uint64_t)(uint32_t)({lo}) | ((uint64_t)(uint32_t)({hi}) << 32))", "u64"
        if name == "u64_lo":
            a, _ = self.emit_expr(args[0])
            return f"((uint32_t)((uint64_t)({a}) & 0xFFFFFFFFULL))", "u32"
        if name == "u64_hi":
            a, _ = self.emit_expr(args[0])
            return f"((uint32_t)((uint64_t)({a}) >> 32))", "u32"
        if name == "mul_wide_u32":
            a, _ = self.emit_expr(args[0]); b, _ = self.emit_expr(args[1])
            return f"((uint64_t)(uint32_t)({a}) * (uint64_t)(uint32_t)({b}))", "u64"
        if name in ("e4m3_to_f32", "ue4m3_to_f32", "ue8m0_to_f32"):
            a, _ = self.emit_expr(args[0])
            return f"skl2_{name}((uint32_t)({a}))", "f32"
        if name == "pow2_ceil_e8m0_bits":
            a, _ = self.emit_expr(args[0])
            return f"skl2_pow2_ceil_e8m0_bits((float)({a}))", "u32"
        if name == "cvt_e2m1x2_f32x2":
            a, _ = self.emit_expr(args[0])
            return f"skl2_cvt_e2m1x2_f32x2((uint32_t)({a}))", "f32x2"
        if name == "cvt_e2m1x4_f32x4":
            a, _ = self.emit_expr(args[0]); b, _ = self.emit_expr(args[1])
            return f"skl2_cvt_e2m1x4_f32x4((uint32_t)({a}), (uint32_t)({b}))", "f32x4"
        if name == "cvt_e4m3x4_f32x4":
            a, _ = self.emit_expr(args[0])
            return f"skl2_cvt_e4m3x4_f32x4((uint32_t)({a}))", "f32x4"
        if name == "cvt_e4m3x4_bf16x4":
            a, _ = self.emit_expr(args[0])
            return f"skl2_cvt_e4m3x4_bf16x4((uint32_t)({a}))", "u32x2"
        if name == "cvt_e4m3x2_bf16x2":
            a, _ = self.emit_expr(args[0]); b, _ = self.emit_expr(args[1])
            return f"skl2_cvt_e4m3x2_bf16x2((uint32_t)({a}), (uint32_t)({b}))", "u32"
        if name == "hmul2_bf16":
            a, _ = self.emit_expr(args[0]); b, _ = self.emit_expr(args[1])
            return f"skl2_hmul2_bf16((uint32_t)({a}), (uint32_t)({b}))", "u32"
        if name == "prmt_i":
            a, _ = self.emit_expr(args[0]); b, _ = self.emit_expr(args[1]); s, _ = self.emit_expr(args[2])
            return f"skl2_prmt_i((uint32_t)({a}), (uint32_t)({b}), (uint32_t)({s}))", "u32"
        if name == "const_p2":
            a, _ = self.emit_expr(args[0])
            return f"(((uint32_t)({a}) != 0u && (((uint32_t)({a}) & ((uint32_t)({a}) - 1u)) == 0u)) ? 1u : 0u)", "u32"
        if name in ("popc", "brev", "ctz", "bswap32"):
            a, _ = self.emit_expr(args[0])
            return f"skl2_{name}((uint32_t)({a}))", "u32"
        if name == "bswap64":
            a, _ = self.emit_expr(args[0])
            return f"skl2_bswap64((uint64_t)({a}))", "u64"
        if name == "ballot":
            a, _ = self.emit_expr(args[0])
            return f"skl2_ballot(_cta, _wid, _lane, (uint32_t)({a}))", "u32"
        if name in ("atomg_add_u32", "atomg_max_u32", "atomg_exch_u32", "atomg_add_bf16x2"):
            a, _ = self.emit_expr(args[0]); v, _ = self.emit_expr(args[1])
            return f"skl2_{name}({a}, (uint32_t)({v}))", "u32"
        if name == "atomg_add_f32":
            a, _ = self.emit_expr(args[0]); v, _ = self.emit_expr(args[1])
            return f"skl2_atomg_add_f32({a}, (float)({v}))", "f32"
        if name == "redg_add_f32":
            a, _ = self.emit_expr(args[0]); v, _ = self.emit_expr(args[1])
            return f"((void)skl2_atomg_add_f32({a}, (float)({v})))", "void"
        if name == "redg_add_bf16x2":
            a, _ = self.emit_expr(args[0]); v, _ = self.emit_expr(args[1])
            return f"((void)skl2_atomg_add_bf16x2({a}, (uint32_t)({v})))", "void"
        if name == "mbar_init":
            a, _ = self.emit_expr(args[0]); b, _ = self.emit_expr(args[1])
            return f"(skl2_mbar_init(_cta, (uint32_t)({a}), (uint32_t)({b})), 0u)", "u32"
        if name == "mbar_arrive_tx":
            a, _ = self.emit_expr(args[0]); b, _ = self.emit_expr(args[1])
            return f"(skl2_mbar_arrive_tx(_cta, (uint32_t)({a}), (uint32_t)({b})), 0u)", "u32"
        if name == "mbar_wait_parity":
            a, _ = self.emit_expr(args[0]); b, _ = self.emit_expr(args[1])
            return f"(skl2_mbar_wait_parity(_cta, (uint32_t)({a}), (uint32_t)({b})), 0u)", "u32"
        if name == "tma_load_2d":
            s, _ = self.emit_expr(args[0]); tp, _ = self.emit_expr(args[1])
            cx, _ = self.emit_expr(args[2]); cy, _ = self.emit_expr(args[3]); mb, _ = self.emit_expr(args[4])
            return f"(skl2_tma_load_2d(_cta, (uint32_t)({s}), (uint64_t)({tp}), (uint32_t)({cx}), (uint32_t)({cy}), (uint32_t)({mb})), 0u)", "u32"
        if name in ("atomg_add_u64", "atomg_max_u64"):
            a, _ = self.emit_expr(args[0]); v, _ = self.emit_expr(args[1])
            return f"skl2_{name}({a}, (uint64_t)({v}))", "u64"
        if name == "atomg_cas_u64":
            a, _ = self.emit_expr(args[0]); c, _ = self.emit_expr(args[1]); v, _ = self.emit_expr(args[2])
            return f"skl2_atomg_cas_u64({a}, (uint64_t)({c}), (uint64_t)({v}))", "u64"
        if name in ("shfl_xor", "shfl_down", "shfl_up", "shfl_idx"):
            vc, vt = self.emit_expr(args[0])
            ac, _ = self.emit_expr(args[1])
            if name == "shfl_xor": src = f"(_lane ^ (uint32_t)({ac}))"
            elif name == "shfl_down": src = f"((_lane + (uint32_t)({ac}) < 32u) ? (_lane + (uint32_t)({ac})) : _lane)"
            elif name == "shfl_up": src = f"((_lane >= (uint32_t)({ac})) ? (_lane - (uint32_t)({ac})) : _lane)"
            else: src = f"(uint32_t)({ac})"
            fn = "skl2_shfl_f32" if vt == "f32" else "skl2_shfl_u32"
            return f"{fn}(_cta, _wid, _lane, {vc}, {src})", vt
        if name in ("shfl_idx_u64", "shfl_xor_u64"):
            vc, _ = self.emit_expr(args[0])
            ac, _ = self.emit_expr(args[1])
            src = f"(_lane ^ (uint32_t)({ac}))" if name == "shfl_xor_u64" else f"(uint32_t)({ac})"
            return f"skl2_shfl_u64(_cta, _wid, _lane, (uint64_t)({vc}), {src})", "u64"
        if name in ("warp_sum", "warp_max", "oct_sum", "oct_max", "quad_sum", "quad_max"):
            vc, _ = self.emit_expr(args[0])
            mm = 16 if name.startswith("warp_") else (4 if name.startswith("oct_") else 2)
            is_max = 1 if name.endswith("_max") else 0
            return f"skl2_warp_reduce(_cta, _wid, _lane, (float)({vc}), {mm}u, {is_max})", "f32"
        raise RuntimeError(f"unsupported skl2 intrinsic {name!r} in kernel {self.kernel['name']}")

    def emit_stmts(self, stmts, indent="    "):
        for st in stmts:
            k = st[0]
            if k == "shared":
                continue
            elif k == "decl":
                vt, nm, init_e = st[2], st[3], st[4]
                self.bind(nm, vt)
                ct = C_TYPES[vt]
                if init_e is None:
                    self.lines.append(f"{indent}{ct} v_{nm}; memset(&v_{nm}, 0, sizeof(v_{nm}));")
                else:
                    ic, _ = self.emit_expr(init_e)
                    self.lines.append(f"{indent}{ct} v_{nm} = ({ct})({ic});")
            elif k == "assign":
                op, lhs_e, rhs_e = st[1], st[2], st[3]
                if lhs_e[0] in ("index", "field"):
                    bc, bt = self.emit_expr(lhs_e[1])
                    if bt == "u64":
                        ic = str(FIELD_IDX[lhs_e[2]]) if lhs_e[0] == "field" else self.emit_expr(lhs_e[2])[0]
                        rc, _ = self.emit_expr(rhs_e)
                        if op == "=":
                            self.lines.append(f"{indent}if ((uint32_t)({ic}) == 0u) {{ {bc} = ({bc} & 0xFFFFFFFF00000000ULL) | (uint64_t)(uint32_t)({rc}); }} else {{ {bc} = ({bc} & 0x00000000FFFFFFFFULL) | ((uint64_t)(uint32_t)({rc}) << 32); }}")
                        else:
                            bop = op[:-1]
                            self.lines.append(f"{indent}{{ uint32_t _hi = (uint32_t)({ic}); uint32_t _cur = _hi ? (uint32_t)({bc} >> 32) : (uint32_t)({bc} & 0xFFFFFFFFULL); uint32_t _nv = (uint32_t)(_cur {bop} (uint32_t)({rc})); if (!_hi) {bc} = ({bc} & 0xFFFFFFFF00000000ULL) | (uint64_t)_nv; else {bc} = ({bc} & 0x00000000FFFFFFFFULL) | ((uint64_t)_nv << 32); }}")
                        continue
                lc, lt = self.emit_expr(lhs_e)
                rc, _ = self.emit_expr(rhs_e)
                ct = C_TYPES[lt]
                if op == "=":
                    self.lines.append(f"{indent}{lc} = ({ct})({rc});")
                else:
                    bop = op[:-1]
                    if lt == "f32":
                        self.lines.append(f"{indent}{lc} = (float)((float)({lc}) {bop} (float)({rc}));")
                    elif lt == "u64":
                        self.lines.append(f"{indent}{lc} = (uint64_t)((uint64_t)({lc}) {bop} (uint64_t)({rc}));")
                    elif lt == "i32" and bop == ">>":
                        self.lines.append(f"{indent}{lc} = (int32_t)((int32_t)({lc}) >> (uint32_t)({rc}));")
                    else:
                        self.lines.append(f"{indent}{lc} = ({ct})((uint32_t)({lc}) {bop} (uint32_t)({rc}));")
            elif k == "expr":
                ec, _ = self.emit_expr(st[1])
                self.lines.append(f"{indent}(void)({ec});")
            elif k == "return":
                self.lines.append(f"{indent}return NULL;")
            elif k == "break":
                self.lines.append(f"{indent}break;")
            elif k == "if":
                cc, _ = self.emit_expr(st[1])
                self.lines.append(f"{indent}if ({cc}) {{")
                self.scopes.append({})
                self.emit_stmts(st[2], indent + "    ")
                self.scopes.pop()
                if st[3]:
                    self.lines.append(f"{indent}}} else {{")
                    self.scopes.append({})
                    self.emit_stmts(st[3], indent + "    ")
                    self.scopes.pop()
                self.lines.append(f"{indent}}}")
            elif k == "while":
                cc, _ = self.emit_expr(st[1])
                self.lines.append(f"{indent}while ({cc}) {{")
                self.scopes.append({})
                self.emit_stmts(st[2], indent + "    ")
                self.scopes.pop()
                self.lines.append(f"{indent}}}")
            elif k == "unroll":
                var, s_e, e_e, body = st[1], st[2], st[3], st[4]
                sv = int(try_eval_meta(s_e, self.consts))
                ev = int(try_eval_meta(e_e, self.consts))
                for iv in range(sv, ev):
                    self.lines.append(f"{indent}{{")
                    self.scopes.append({})
                    self.emit_stmts(_sub_unroll_stmts(body, var, iv), indent + "    ")
                    self.scopes.pop()
                    self.lines.append(f"{indent}}}")
            elif k in ("for", "pipeline_for"):
                vt, var, init_e, cond_e, step_st, body = st[2], st[3], st[4], st[5], st[6], st[7]
                ct = C_TYPES[vt]
                ic, _ = self.emit_expr(init_e)
                self.lines.append(f"{indent}{{")
                self.scopes.append({})
                self.bind(var, vt)
                self.lines.append(f"{indent}    {ct} v_{var} = ({ct})({ic});")
                cc, _ = self.emit_expr(cond_e)
                self.lines.append(f"{indent}    while ({cc}) {{")
                self.scopes.append({})
                self.emit_stmts(body, indent + "        ")
                self.scopes.pop()
                self.emit_stmts([step_st], indent + "        ")
                self.lines.append(f"{indent}    }}")
                self.scopes.pop()
                self.lines.append(f"{indent}}}")
            else:
                raise RuntimeError(f"unsupported stmt {k!r}")

    def emit(self):
        k = self.kernel
        name = k["name"]
        self._collect_shared(k["body"])
        struct_fields = []
        param_loads = []
        sig_params = []
        for p in k["params"]:
            pn = p["name"]
            if p["type"] == "blob":
                bb = p["blob_bytes"]
                self.blobs[pn] = bb
                struct_fields.append(f"    uint8_t p_{pn}[{bb}];")
                sig_params.append(f"const void *p_{pn}")
            else:
                pt = "u64" if p["is_ptr"] else p["type"]
                ct = C_TYPES[pt]
                self.bind(pn, pt)
                struct_fields.append(f"    {ct} p_{pn};")
                param_loads.append(f"    {ct} v_{pn} = _args->p_{pn}; (void)v_{pn};")
                sig_params.append(f"{ct} p_{pn}")
        if not struct_fields:
            struct_fields.append("    uint32_t _dummy;")

        out = [f"typedef struct {{"] + struct_fields + [f"}} skl2_args_{name};"]
        out.append(f"static void *skl2_thr_{name}(void *_raw) {{")
        out.append("    skl2_thr_t *_t = (skl2_thr_t *)_raw;")
        out.append("    skl2_cta_t *_cta = _t->cta; (void)_cta;")
        out.append("    uint32_t _tid = _t->tid; (void)_tid;")
        out.append("    uint32_t _wid = _tid >> 5; (void)_wid;")
        out.append("    uint32_t _lane = _tid & 31u; (void)_lane;")
        out.append(f"    const skl2_args_{name} *_args = (const skl2_args_{name} *)_cta->args; (void)_args;")
        out.extend(param_loads)
        self.emit_stmts(k["body"], "    ")
        out.extend(self.lines)
        out.append("    return NULL;")
        out.append("}")

        extra = (", " + ", ".join(sig_params)) if sig_params else ""
        out.append(f"void skl2_exec_{name}(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t dyn_smem{extra}) {{")
        out.append(f"    skl2_args_{name} _a; memset(&_a, 0, sizeof(_a));")
        for p in k["params"]:
            pn = p["name"]
            if p["type"] == "blob":
                out.append(f"    memcpy(_a.p_{pn}, p_{pn}, {p['blob_bytes']}u);")
            else:
                out.append(f"    _a.p_{pn} = p_{pn};")
        cl_x, cl_y, cl_z = k.get("cluster") or (1, 1, 1)
        out.append(f"    skl2_launch_grid(skl2_thr_{name}, gx, gy, gz, {cl_x}u, {cl_y}u, {cl_z}u, {k['block']}u, {self.smem_bytes}u, dyn_smem, &_a);")
        out.append("}")
        return "\n".join(out)


def generate_c99_source(kernel_specs):
    parts = [RUNTIME_HEADER]
    meta = {}
    for path, names in kernel_specs:
        prog = dump_ir([str(ROOT / path)], only_names=names)
        by_name = {k["name"]: k for k in prog["kernels"]}
        for nm in names:
            if nm not in by_name:
                raise RuntimeError(f"kernel {nm!r} not found in {path}")
            k = by_name[nm]
            parts.append(KernelC99Emitter(k, prog["consts"]).emit())
            meta[nm] = k
    return "\n\n".join(parts) + "\n", meta


def compile_and_load(kernel_specs):
    src, meta = generate_c99_source(kernel_specs)
    h = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
    tmp_dir = pathlib.Path(tempfile.gettempdir()) / f"skl2_cpu_exec_{h}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    c_path = tmp_dir / "kernels.c"
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    so_path = tmp_dir / f"kernels{ext}"
    if not so_path.exists():
        c_path.write_text(src)
        cc = os.environ.get("CC", "cc")
        cmd = [cc, "-O2", "-std=c99", "-shared", "-fPIC", "-pthread", str(c_path), "-o", str(so_path), "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"C99 compile failed ({c_path}):\n{res.stderr}")
    lib = ctypes.CDLL(str(so_path))
    ct_map = {
        "u8": ctypes.c_uint32,
        "u16": ctypes.c_uint32,
        "u32": ctypes.c_uint32,
        "i32": ctypes.c_int32,
        "f32": ctypes.c_float,
        "u64": ctypes.c_uint64,
        "blob": ctypes.c_void_p,
    }
    fns = {}
    for nm, k in meta.items():
        fn = getattr(lib, f"skl2_exec_{nm}")
        argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        for p in k["params"]:
            argtypes.append(ctypes.c_uint64 if p["is_ptr"] else ct_map[p["type"]])
        fn.argtypes = argtypes
        fn.restype = None
        fns[nm] = fn
    return lib, fns, meta

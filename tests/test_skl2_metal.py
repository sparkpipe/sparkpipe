#!/usr/bin/env python3
import glob
import hashlib
import os
import re
import struct
import subprocess
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKL2C = os.path.join(REPO_ROOT, "build", "skl2c")

MSL_CPP_SHIM = r"""
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>

#define kernel
#define constant const
#define device
#define threadgroup
#define thread

namespace metal {
using uchar = uint8_t;
using ushort = uint16_t;
using uint = uint32_t;
using ulong = uint64_t;
struct uint2 { uint x, y; uint2() = default; uint2(uint a, uint b) : x(a), y(b) {} };
struct float2 { float x, y; float2() = default; float2(float a, float b) : x(a), y(b) {} };
struct uint3 { uint x, y, z; };
struct uint4 { uint x, y, z, w; uint4() = default; explicit uint4(uint a) : x(a), y(a), z(a), w(a) {} uint4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {} };
struct float4 { float x, y, z, w; float4() = default; float4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {} };

template <typename Dst, typename Src>
inline Dst as_type(Src s) {
    static_assert(sizeof(Dst) == sizeof(Src), "as_type size");
    Dst d;
    std::memcpy(&d, &s, sizeof(Dst));
    return d;
}

using std::fabs;
using std::fma;
using std::fmax;
using std::fmin;
using std::exp2;
using std::log2;
using std::sin;
using std::cos;
using std::isnan;
using std::isfinite;
using std::min;
using std::max;

inline float rsqrt(float x) { return 1.0f / std::sqrt(x); }
inline uint popcount(uint x) { return uint(__builtin_popcount(x)); }
inline uint ctz(uint x) { return x == 0u ? 32u : uint(__builtin_ctz(x)); }
inline uint reverse_bits(uint x) {
    uint r = 0u;
    for (int i = 0; i < 32; ++i) if (x & (1u << i)) r |= (1u << (31 - i));
    return r;
}

enum class mem_flags : uint { mem_none = 0u, mem_device = 1u, mem_threadgroup = 2u };
inline constexpr mem_flags operator|(mem_flags a, mem_flags b) {
    return static_cast<mem_flags>(static_cast<uint>(a) | static_cast<uint>(b));
}
enum memory_order { memory_order_relaxed = 0, memory_order_seq_cst = 5 };
enum thread_scope { thread_scope_device = 1 };

inline void threadgroup_barrier(mem_flags) {}
inline void simdgroup_barrier(mem_flags) {}
inline void atomic_thread_fence(mem_flags, memory_order, thread_scope) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

struct atomic_uint { uint val; };
inline uint atomic_load_explicit(atomic_uint *p, memory_order) {
    return __atomic_load_n(&p->val, __ATOMIC_RELAXED);
}
inline void atomic_store_explicit(atomic_uint *p, uint v, memory_order) {
    __atomic_store_n(&p->val, v, __ATOMIC_RELAXED);
}
inline uint atomic_fetch_add_explicit(atomic_uint *p, uint v, memory_order) {
    return __atomic_fetch_add(&p->val, v, __ATOMIC_RELAXED);
}
inline uint atomic_fetch_sub_explicit(atomic_uint *p, uint v, memory_order) {
    return __atomic_fetch_sub(&p->val, v, __ATOMIC_RELAXED);
}
inline uint atomic_fetch_xor_explicit(atomic_uint *p, uint v, memory_order) {
    return __atomic_fetch_xor(&p->val, v, __ATOMIC_RELAXED);
}
inline uint atomic_exchange_explicit(atomic_uint *p, uint v, memory_order) {
    return __atomic_exchange_n(&p->val, v, __ATOMIC_RELAXED);
}
inline bool atomic_compare_exchange_weak_explicit(atomic_uint *p, uint *exp, uint des, memory_order, memory_order) {
    return __atomic_compare_exchange_n(&p->val, exp, des, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
}
inline uint atomic_fetch_max_explicit(atomic_uint *p, uint v, memory_order) {
    uint old = __atomic_load_n(&p->val, __ATOMIC_RELAXED);
    while (v > old && !__atomic_compare_exchange_n(&p->val, &old, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return old;
}

template <typename T> inline T simd_shuffle(T v, ushort) { return v; }
template <typename T> inline T simd_shuffle_xor(T v, ushort) { return v; }
template <typename T> inline T simd_shuffle_down(T v, ushort) { return v; }
template <typename T> inline T simd_shuffle_up(T v, ushort) { return v; }
inline float simd_sum(float v) { return v * 32.0f; }
inline float simd_max(float v) { return v; }
inline uint simd_or(uint v) { return v; }
}
"""


def strip_msl_for_cpp(msl_src: str) -> str:
    body = msl_src.replace("#include <metal_stdlib>\n", "")
    body = re.sub(r"\[\[[^\]]+\]\]", "", body)
    return MSL_CPP_SHIM + "\n" + body


class TestSkl2Metal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(SKL2C):
            subprocess.run(["make", "-j4", "build/skl2c"], cwd=REPO_ROOT, check=True)

    def test_bundle_format_long_names_and_spill(self):
        long_name = "metal_contract_very_long_kernel_identifier_exceeding_sixty_four_bytes_v1"
        self.assertGreater(len(long_name), 64)
        sample_skl2 = """
kernel[64, 32] test_k(global u32* dst_ptr, global u32* src_ptr, u32 scale_bits, blob[16, 4] meta) {
    shared u32 big_tile[8200];
    reg u32 tid = tid_x();
    sts32(big_tile, tid, ldg32_stream(ptr_add(src_ptr, tid, 4)) + param_u32(meta, 4));
    barrier();
    reg u32 v = lds32(big_tile, tid) ^ scale_bits;
    stg32(ptr_add(dst_ptr, tid, 4), v);
    atomg_add_u32(ptr_add(dst_ptr, 64, 4), 1);
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_p = os.path.join(td, "sample.skl2")
            bnd_p = os.path.join(td, "sample.skl2bin")
            msl_p = os.path.join(td, "sample.metal")
            man_p = os.path.join(td, "sample.manifest")
            with open(src_p, "w", encoding="utf-8") as f:
                f.write(sample_skl2)
            subprocess.run(
                [
                    SKL2C,
                    "--arch",
                    "metal",
                    "--rename",
                    f"test_k={long_name}",
                    "-o",
                    msl_p,
                    "--manifest",
                    man_p,
                    "--emit-bundle",
                    bnd_p,
                    src_p,
                ],
                cwd=REPO_ROOT,
                check=True,
            )
            with open(bnd_p, "rb") as f:
                raw = f.read()
            magic, ver, hdr_bytes, arch, pname, pver, digest, kcnt, kt_bytes, man_bytes, cub_bytes = struct.unpack(
                "<8sII16s64s16s32sIIQQ", raw[:168]
            )
            self.assertEqual(magic, b"SKL2BIN\x00")
            self.assertEqual(ver, 2)
            self.assertEqual(hdr_bytes, 168)
            self.assertEqual(arch.rstrip(b"\x00"), b"metal4.0")
            self.assertEqual(kcnt, 1)
            zeroed = raw[:112] + (b"\x00" * 32) + raw[144:]
            self.assertEqual(hashlib.sha256(zeroed).digest(), digest)

            with open(man_p, "r", encoding="utf-8") as f:
                manifest_txt = f.read()
            self.assertIn("flags --arch metal4.0", manifest_txt)
            self.assertIn(f"kernel {long_name} short ", manifest_txt)
            self.assertIn("smem 32800", manifest_txt)
            with open(msl_p, "r", encoding="utf-8") as f:
                msl_txt = f.read()
            self.assertIn("device uchar *_smem_spill [[buffer(1)]]", msl_txt)

            cpp_p = os.path.join(td, "sample.cpp")
            exe_p = os.path.join(td, "sample_run")
            short_m = re.search(r"kernel \S+ short (\S+)", manifest_txt)
            self.assertIsNotNone(short_m)
            short_fn = short_m.group(1)
            self.assertLessEqual(len(short_fn), 64)

            harness = f"""
int main() {{
    alignas(16) uint32_t src[64], dst[65] = {{0}};
    for (uint32_t i = 0; i < 64; ++i) src[i] = i * 3u + 7u;
    alignas(16) uint8_t pbuf[64] = {{0}};
    uint64_t dst_a = reinterpret_cast<uint64_t>(dst);
    uint64_t src_a = reinterpret_cast<uint64_t>(src);
    uint32_t sc = 0x55AAu, extra = 19u;
    std::memcpy(pbuf + 0, &dst_a, 8);
    std::memcpy(pbuf + 8, &src_a, 8);
    std::memcpy(pbuf + 16, &sc, 4);
    std::memcpy(pbuf + 20 + 4, &extra, 4);
    std::vector<uint8_t> spill(32768, 0);
    for (uint32_t t = 0; t < 64; ++t) {{
        {short_fn}(pbuf, spill.data(), {{0,0,0}}, {{1,1,1}}, t, {{64,1,1}}, t & 31u, t >> 5u);
    }}
    for (uint32_t t = 0; t < 64; ++t) {{
        uint32_t want = ((t * 3u + 7u) + 19u) ^ 0x55AAu;
        if (dst[t] != want) return 10 + int(t);
    }}
    if (dst[64] != 64u) return 99;
    return 0;
}}
"""
            full_cpp = "#include <vector>\n" + strip_msl_for_cpp(msl_txt) + "\n" + harness
            with open(cpp_p, "w", encoding="utf-8") as f:
                f.write(full_cpp)
            subprocess.run(["c++", "-std=c++17", "-O2", "-Werror", cpp_p, "-o", exe_p], check=True)
            subprocess.run([exe_p], check=True)

    def test_all_repo_skl2_kernels_typecheck_as_msl(self):
        kernel_files = sorted(glob.glob(os.path.join(REPO_ROOT, "skl2", "kernels", "*.skl2")))
        self.assertGreaterEqual(len(kernel_files), 20)
        with tempfile.TemporaryDirectory() as td:
            combined_parts = []
            companions = {
                "attn_tp1.skl2": ["attention.skl2"],
                "delta_reg.skl2": ["recurrent.skl2"],
                "head_screen.skl2": ["head.skl2"],
                "norm_fast.skl2": ["norm_rope.skl2"],
                "skinny_swiglu.skl2": ["linear.skl2"],
            }
            for idx, kf in enumerate(kernel_files):
                msl_p = os.path.join(td, f"k_{idx}.metal")
                extra = [os.path.join(REPO_ROOT, "skl2", "kernels", c) for c in companions.get(os.path.basename(kf), [])]
                subprocess.run([SKL2C, "--arch", "metal", "-o", msl_p, *extra, kf], cwd=REPO_ROOT, check=True)
                with open(msl_p, "r", encoding="utf-8") as f:
                    msl_txt = f.read()
                marker = "inline skl2_f32x4 skl2_omma_mxf4("
                pos = msl_txt.find(marker)
                self.assertGreater(pos, 0, kf)
                end_pre = msl_txt.find("\n}\n", pos)
                self.assertGreater(end_pre, pos, kf)
                if idx == 0:
                    combined_parts.append(strip_msl_for_cpp(msl_txt[: end_pre + 3]))
                kernels_only = re.sub(r"\[\[[^\]]+\]\]", "", msl_txt[end_pre + 3 :])
                combined_parts.append(f"namespace ns_{idx} {{\n{kernels_only}\n}}\n")
            cpp_all = os.path.join(td, "all_kernels.cpp")
            with open(cpp_all, "w", encoding="utf-8") as f:
                f.write("".join(combined_parts))
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-fsyntax-only",
                    "-Wall",
                    "-Wno-unused-variable",
                    "-Wno-unused-but-set-variable",
                    "-Wno-unused-value",
                    "-Werror",
                    cpp_all,
                ],
                check=True,
            )

    def test_fp8_fp4_o1_conversion_bit_exact(self):
        sample_skl2 = """
kernel[32, 32] noop_k(global u32* dst_ptr) {
    stg32(dst_ptr, 0);
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_p = os.path.join(td, "noop.skl2")
            msl_p = os.path.join(td, "noop.metal")
            cpp_p = os.path.join(td, "fp_test.cpp")
            exe_p = os.path.join(td, "fp_test")
            with open(src_p, "w", encoding="utf-8") as f:
                f.write(sample_skl2)
            subprocess.run([SKL2C, "--arch", "metal", "-o", msl_p, src_p], cwd=REPO_ROOT, check=True)
            with open(msl_p, "r", encoding="utf-8") as f:
                msl_txt = f.read()
            harness = r"""
static uint32_t ref_f32_to_e4m3(float x) {
    uint32_t u = metal::as_type<uint32_t>(x), sign = (u >> 24u) & 0x80u;
    float ax = std::fabs(x);
    if (std::isnan(x)) return sign | 0x7Fu;
    if (ax >= 448.0f) return sign | 0x7Eu;
    uint32_t best = 0u;
    float best_err = ax;
    for (uint32_t c = 1u; c <= 0x7Eu; ++c) {
        float err = std::fabs(ax - skl2_e4m3_to_f32(c));
        if (err < best_err || (err == best_err && (c & 1u) == 0u)) {
            best_err = err;
            best = c;
        }
    }
    return sign | best;
}

static uint32_t ref_f32_to_e2m1(float x) {
    if (std::isnan(x)) return 0u;
    uint32_t sign = (metal::as_type<uint32_t>(x) >> 28u) & 8u;
    float ax = std::fabs(x);
    if (ax >= 6.0f) return sign | 7u;
    uint32_t best = 0u;
    float best_d = ax;
    for (uint32_t c = 1u; c < 8u; ++c) {
        float d = std::fabs(ax - skl2_e2m1_nib(c));
        if (d < best_d || (d == best_d && (c & 1u) == 0u)) {
            best_d = d;
            best = c;
        }
    }
    return sign | best;
}

int main() {
    auto check_val = [](float x) -> bool {
        if (skl2_f32_to_e4m3(x) != ref_f32_to_e4m3(x)) return false;
        if (skl2_f32_to_e2m1(x) != ref_f32_to_e2m1(x)) return false;
        return true;
    };
    for (uint32_t b = 0u; b < 256u; ++b) {
        uint32_t s = (b & 0x80u) << 24u, ab = b & 0x7Fu, e = ab >> 3u, m = ab & 7u;
        uint32_t want_e4 = (ab == 0x7Fu) ? (s | 0x7FC00000u)
            : (e == 0u ? (s | metal::as_type<uint32_t>(float(m) * (1.0f / 512.0f))) : (s | ((e + 120u) << 23u) | (m << 20u)));
        if (metal::as_type<uint32_t>(skl2_e4m3_to_f32(b)) != want_e4) return 6;
        uint32_t want_ue4 = e == 0u ? metal::as_type<uint32_t>(float(m) * (1.0f / 512.0f)) : (((e + 120u) << 23u) | (m << 20u));
        if (metal::as_type<uint32_t>(skl2_ue4m3_to_f32(b)) != want_ue4) return 7;
    }
    const float ref_e2[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (uint32_t n = 0u; n < 16u; ++n) {
        float want = (n & 8u) != 0u ? -ref_e2[n & 7u] : ref_e2[n & 7u];
        if (metal::as_type<uint32_t>(skl2_e2m1_nib(n)) != metal::as_type<uint32_t>(want)) return 8;
    }
    const uint32_t specials[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x3A7FFFFFu, 0x3A800000u, 0x3A800001u,
        0x3C7FFFFFu, 0x3C800000u, 0x3C800001u,
        0x43DFFFFFu, 0x43E00000u, 0x43E00001u,
        0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00000u, 0x7F800001u, 0xFF800001u
    };
    for (uint32_t bits : specials) {
        if (!check_val(metal::as_type<float>(bits))) return 1;
    }
    for (uint32_t c = 0u; c < 0x7Eu; ++c) {
        float a = skl2_e4m3_to_f32(c);
        float b = skl2_e4m3_to_f32(c + 1u);
        float mid = 0.5f * (a + b);
        for (float v : {a, b, mid, std::nextafter(mid, a), std::nextafter(mid, b),
                        -a, -b, -mid, -std::nextafter(mid, a), -std::nextafter(mid, b)}) {
            if (!check_val(v)) return 2;
        }
    }
    for (uint32_t c = 0u; c < 7u; ++c) {
        float a = skl2_e2m1_nib(c);
        float b = skl2_e2m1_nib(c + 1u);
        float mid = 0.5f * (a + b);
        for (float v : {a, b, mid, std::nextafter(mid, a), std::nextafter(mid, b),
                        -a, -b, -mid, -std::nextafter(mid, a), -std::nextafter(mid, b)}) {
            if (!check_val(v)) return 3;
        }
    }
    for (uint32_t au = 0x3A000000u; au <= 0x44000000u; au += 0x00001000u) {
        if (!check_val(metal::as_type<float>(au))) return 4;
        if (!check_val(metal::as_type<float>(au | 0x80000000u))) return 5;
    }
    skl2_f32x4 c0 = {{1.25f, -0.5f, 2.0f, 0.75f}};
    skl2_u32x4 a_bf = {{skl2_pack_bf16x2(1.0f, -2.0f), skl2_pack_bf16x2(0.5f, 3.0f), skl2_pack_bf16x2(-1.5f, 2.5f), skl2_pack_bf16x2(4.0f, -0.25f)}};
    skl2_u32x2 b_bf = {{skl2_pack_bf16x2(2.0f, 1.5f), skl2_pack_bf16x2(-1.0f, 0.5f)}};
    skl2_f32x4 d_bf = skl2_hmma16816_bf16(5u, a_bf, b_bf, c0);
    float dot_bf0 = 4.0f * (1.0f * 2.0f + (-2.0f) * 1.5f + (-1.5f) * (-1.0f) + 2.5f * 0.5f);
    float dot_bf2 = 4.0f * (0.5f * 2.0f + 3.0f * 1.5f + 4.0f * (-1.0f) + (-0.25f) * 0.5f);
    if (std::fabs(d_bf.v[0] - (c0.v[0] + dot_bf0)) > 1e-5f || std::fabs(d_bf.v[1] - (c0.v[1] + dot_bf0)) > 1e-5f) return 9;
    if (std::fabs(d_bf.v[2] - (c0.v[2] + dot_bf2)) > 1e-5f || std::fabs(d_bf.v[3] - (c0.v[3] + dot_bf2)) > 1e-5f) return 10;
    uint32_t e4_a0 = 0x38403840u, e4_a1 = 0x38384040u, e4_a2 = 0x40384038u, e4_a3 = 0xB8384038u;
    uint32_t e4_b0 = 0x38403840u, e4_b1 = 0x40383840u;
    skl2_u32x4 a_f8 = {{e4_a0, e4_a1, e4_a2, e4_a3}};
    skl2_u32x2 b_f8 = {{e4_b0, e4_b1}};
    skl2_f32x4 d_f8 = skl2_qmma_mxf8(3u, a_f8, b_f8, c0, 0x807F807Fu, 0x7F807F80u, 1u, 0u, false);
    float sc_f8 = skl2_ue8m0_to_f32(0x80u) * skl2_ue8m0_to_f32(0x80u);
    float ref_f8_0 = 0.0f;
    for (uint32_t j = 0u; j < 4u; ++j) {
        ref_f8_0 += skl2_e4m3_to_f32((e4_a0 >> (j * 8u)) & 0xFFu) * skl2_e4m3_to_f32((e4_b0 >> (j * 8u)) & 0xFFu)
                  + skl2_e4m3_to_f32((e4_a2 >> (j * 8u)) & 0xFFu) * skl2_e4m3_to_f32((e4_b1 >> (j * 8u)) & 0xFFu);
    }
    if (std::fabs(d_f8.v[0] - (c0.v[0] + 4.0f * ref_f8_0 * sc_f8)) > 1e-4f) return 11;
    skl2_u32x4 a_f4 = {{0x12345678u, 0x87654321u, 0x01234567u, 0xFEDCBA98u}};
    skl2_u32x2 b_f4 = {{0x22446688u, 0x11335577u}};
    skl2_f32x4 d_f4 = skl2_omma_mxf4(7u, a_f4, b_f4, c0, 0x7F7F7F7Fu, 0x80808080u, 0u, 2u);
    float sc_f4 = skl2_ue8m0_to_f32(0x7Fu) * skl2_ue8m0_to_f32(0x80u);
    float ref_f4_0 = 0.0f;
    for (uint32_t j = 0u; j < 8u; ++j) {
        ref_f4_0 += skl2_e2m1_nib((a_f4.v[0] >> (j * 4u)) & 0xFu) * skl2_e2m1_nib((b_f4.v[0] >> (j * 4u)) & 0xFu)
                  + skl2_e2m1_nib((a_f4.v[2] >> (j * 4u)) & 0xFu) * skl2_e2m1_nib((b_f4.v[1] >> (j * 4u)) & 0xFu);
    }
    if (std::fabs(d_f4.v[0] - (c0.v[0] + 4.0f * ref_f4_0 * sc_f4)) > 1e-4f) return 12;
    return 0;
}
"""
            with open(cpp_p, "w", encoding="utf-8") as f:
                f.write(strip_msl_for_cpp(msl_txt) + "\n" + harness)
            subprocess.run(["c++", "-std=c++17", "-O2", "-Werror", cpp_p, "-o", exe_p], check=True)
            subprocess.run([exe_p], check=True)


    def test_negative_ptr_add_and_mbar_fences(self):
        src = """
const NEG_C = -3;
kernel[64, 32] neg_mbar_k(u64 mid_ptr, u32 sel) {
    shared u32 s_mb[8];
    reg u32 tid = tid_x();
    if (tid == 0) {
        mbar_init(0, 1);
        mbar_arrive_tx(0, 0);
        sts32(s_mb, 4, 1);
    }
    mbar_wait_parity(0, 0);
    if (tid == 0 && lds32(s_mb, 4) == 1) {
        reg i32 dyn = -1;
        stg32(ptr_add(mid_ptr, -2, 4), 111);
        stg32(ptr_add(mid_ptr, NEG_C, 4), 222);
        stg32(ptr_add(mid_ptr, dyn, 4), 333);
        stg32(ptr_add(mid_ptr, (sel != 0) ? -4 : 1, 4), 444);
    }
}
"""
        with tempfile.TemporaryDirectory() as td:
            sk_p = os.path.join(td, "neg_mbar.skl2")
            msl_p = os.path.join(td, "neg_mbar.metal")
            cpp_p = os.path.join(td, "neg_mbar.cpp")
            exe_p = os.path.join(td, "neg_mbar_run")
            with open(sk_p, "w", encoding="utf-8") as f:
                f.write(src)
            subprocess.run([SKL2C, "--arch", "metal", "-o", msl_p, sk_p], check=True)
            with open(msl_p, "r", encoding="utf-8") as f:
                msl_txt = f.read()
            self.assertIn("inline void skl2_mbar_fence()", msl_txt)
            self.assertGreaterEqual(msl_txt.count("skl2_mbar_fence();"), 8)
            harness = """
int main() {
    alignas(16) uint32_t buf[8] = {0};
    alignas(16) uint8_t pbuf[32] = {0};
    uint8_t st[64] = {0};
    uint8_t tg[128] = {0};
    uint8_t ovf[256] = {0};
    uint64_t mid = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&buf[4]));
    uint32_t sel = 1u;
    std::memcpy(pbuf + 0, &mid, 8);
    std::memcpy(pbuf + 8, &sel, 4);
    neg_mbar_k(pbuf, {0,0,0}, {1,1,1}, 0u, {64,1,1}, 0u, 0u);
    if (buf[2] != 111u || buf[1] != 222u || buf[3] != 333u || buf[0] != 444u) return 1;
    sel = 0u;
    std::memcpy(pbuf + 8, &sel, 4);
    neg_mbar_k(pbuf, {0,0,0}, {1,1,1}, 0u, {64,1,1}, 0u, 0u);
    if (buf[5] != 444u) return 2;
    skl2_sm_ctx c = { st, tg, ovf, 128u };
    skl2_mbar_init(c, 0u, 1u);
    skl2_mbar_arrive_tx(c, 0u, 16u);
    skl2_mbar_complete_tx(c, 0u, 16u);
    skl2_mbar_wait_parity(c, 0u, 0u);
    return 0;
}
"""
            with open(cpp_p, "w", encoding="utf-8") as f:
                f.write(strip_msl_for_cpp(msl_txt) + "\n" + harness)
            subprocess.run(["c++", "-std=c++17", "-O2", "-Werror", cpp_p, "-o", exe_p], check=True)
            subprocess.run([exe_p], check=True)

    def test_import_root_fail_closed_and_smem_war_64(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = os.path.join(td, "outside")
            in_dir = os.path.join(td, "inside")
            os.makedirs(out_dir)
            os.makedirs(in_dir)
            sec_p = os.path.join(out_dir, "sec.skl2")
            with open(sec_p, "w", encoding="utf-8") as f:
                f.write("const SECRET_X = 7;\n")
            ent_p = os.path.join(in_dir, "ent.skl2")
            with open(ent_p, "w", encoding="utf-8") as f:
                f.write('import "../outside/sec.skl2";\nkernel[32, 16] k(u64 p) { stg32(p, SECRET_X); }\n')
            res = subprocess.run([SKL2C, "--arch", "metal", "--check", ent_p], capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("E_IMPORT", res.stderr)

            sh_macros = (
                "macro sh1(t) { shared u32 sx[4]; sts32(sx, t & 3, t); }\n"
                "macro sh6(t) { sh1(t); sh1(t); sh1(t); sh1(t); sh1(t); sh1(t); }\n"
                "macro sh36(t) { sh6(t); sh6(t); sh6(t); sh6(t); sh6(t); sh6(t); }\n"
            )
            war40_p = os.path.join(td, "war40.skl2")
            with open(war40_p, "w", encoding="utf-8") as f:
                f.write(
                    sh_macros +
                    "kernel[64, 32] war40(u64 p) {\n"
                    "    reg u32 t = tid_x();\n"
                    "    sh36(t);\n"
                    "    shared u32 s_target[4];\n"
                    "    sts32(s_target, t & 3, t);\n"
                    "    barrier();\n"
                    "    reg u32 v = lds32(s_target, ((t + 32) >> 5) & 3);\n"
                    "    sts32(s_target, (t >> 5) & 3, v + 1);\n"
                    "    stg32(ptr_add(p, t, 4), v);\n}\n"
                )
            r_war = subprocess.run([SKL2C, "--arch", "sm_121", "--check", war40_p], capture_output=True, text=True)
            self.assertNotEqual(r_war.returncode, 0)
            self.assertIn("E_SMEM_WAR", r_war.stderr)

            lim64_p = os.path.join(td, "lim64.skl2")
            with open(lim64_p, "w", encoding="utf-8") as f:
                f.write(
                    sh_macros +
                    "kernel[64, 32] lim64(u64 p) {\n"
                    "    reg u32 t = tid_x();\n"
                    "    sh36(t);\n    sh36(t);\n"
                    "    stg32(p, t);\n}\n"
                )
            r_lim = subprocess.run([SKL2C, "--arch", "sm_121", "--check", lim64_p], capture_output=True, text=True)
            self.assertNotEqual(r_lim.returncode, 0)
            self.assertIn("E_COMPLEXITY", r_lim.stderr)


if __name__ == "__main__":
    unittest.main()

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int run_cmd(char *const argv[]) {
    pid_t pid = fork();
    if (pid < 0)
        return -1;
    if (pid == 0) {
        execvp(argv[0], argv);
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0)
        return -1;
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : -1;
}

static char *read_all(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp)
        return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    size_t n = fread(buf, 1u, (size_t)sz, fp);
    buf[n] = '\0';
    fclose(fp);
    return buf;
}

static void strip_msl_to_cpp(const char *msl, FILE *out) {
    const char *p = msl;
    while (*p) {
        if (strncmp(p, "#include <metal_stdlib>\n", 24u) == 0) {
            p += 24u;
            continue;
        }
        if (strncmp(p, "#include <metal_simdgroup_matrix>\n", 34u) == 0) {
            p += 34u;
            continue;
        }
        if (p[0] == '[' && p[1] == '[') {
            const char *end = strstr(p + 2, "]]");
            if (end) {
                p = end + 2;
                continue;
            }
        }
        if (strncmp(p, "    threadgroup uint4 _smem_sv[", 31u) == 0) {
            fputs("    static uint4 _smem_sv[", out);
            p += 31u;
            continue;
        }
        fputc(*p++, out);
    }
}

static const char kMetalShim[] =
    "#include <atomic>\n#include <cmath>\n#include <cstdint>\n#include <cstring>\n"
    "#include <algorithm>\n#include <thread>\n#include <vector>\n"
    "#define kernel\n#define constant const\n#define device\n#define threadgroup\n#define thread\n"
    "namespace metal {\n"
    "using uchar = uint8_t; using ushort = uint16_t; using uint = uint32_t; using ulong = uint64_t;\n"
    "struct uint2 { uint x, y; uint2() = default; uint2(uint a, uint b) : x(a), y(b) {} };\n"
    "struct float2 { float x, y; float2() = default; float2(float a, float b) : x(a), y(b) {} };\n"
    "struct uint3 { uint x, y, z; };\n"
    "struct uint4 { uint x, y, z, w; uint4() = default;\n"
    "  explicit uint4(uint a) : x(a), y(a), z(a), w(a) {}\n"
    "  uint4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {} };\n"
    "struct float4 { float x, y, z, w; float4() = default;\n"
    "  explicit float4(float a) : x(a), y(a), z(a), w(a) {}\n"
    "  float4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {} };\n"
    "template <typename To, typename From> inline To as_type(From v) {\n"
    "  To o; std::memcpy(&o, &v, sizeof(To)); return o; }\n"
    "inline float fma(float a, float b, float c) { return std::fma(a, b, c); }\n"
    "inline float fmax(float a, float b) { return std::fmax(a, b); }\n"
    "inline float fmin(float a, float b) { return std::fmin(a, b); }\n"
    "inline float rsqrt(float a) { return 1.0f / std::sqrt(a); }\n"
    "inline float exp2(float a) { return std::exp2(a); }\n"
    "inline float log2(float a) { return std::log2(a); }\n"
    "inline float sin(float a) { return std::sin(a); }\n"
    "inline float cos(float a) { return std::cos(a); }\n"
    "inline float tanh(float a) { return std::tanh(a); }\n"
    "inline float sqrt(float a) { return std::sqrt(a); }\n"
    "inline float fabs(float a) { return std::fabs(a); }\n"
    "inline float floor(float a) { return std::floor(a); }\n"
    "inline float ceil(float a) { return std::ceil(a); }\n"
    "inline float rint(float a) { return std::rint(a); }\n"
    "inline bool isnan(float a) { return std::isnan(a); }\n"
    "inline float min(float a, float b) { return a < b ? a : b; }\n"
    "inline float max(float a, float b) { return a > b ? a : b; }\n"
    "inline uint min(uint a, uint b) { return a < b ? a : b; }\n"
    "inline uint max(uint a, uint b) { return a > b ? a : b; }\n"
    "inline int min(int a, int b) { return a < b ? a : b; }\n"
    "inline int max(int a, int b) { return a > b ? a : b; }\n"
    "inline uint popcount(uint v) { return uint(__builtin_popcount(v)); }\n"
    "inline uint clz(uint v) { return v ? uint(__builtin_clz(v)) : 32u; }\n"
    "inline uint ctz(uint v) { return v ? uint(__builtin_ctz(v)) : 32u; }\n"
    "inline uint reverse_bits(uint v) {\n"
    "  uint r = 0; for (int i = 0; i < 32; ++i) r = (r << 1) | ((v >> i) & 1u); return r; }\n"
    "inline uint mulhi(uint a, uint b) { return uint((uint64_t(a) * uint64_t(b)) >> 32); }\n"
    "inline int mulhi(int a, int b) { return int((int64_t(a) * int64_t(b)) >> 32); }\n"
    "enum class mem_flags { mem_none = 0, mem_device = 1, mem_threadgroup = 2,\n"
    "  mem_device_and_threadgroup = 3 };\n"
    "inline mem_flags operator|(mem_flags a, mem_flags b) {\n"
    "  return static_cast<mem_flags>(int(a) | int(b)); }\n"
    "enum memory_order { memory_order_relaxed = 0, memory_order_seq_cst = 5 };\n"
    "enum thread_scope { thread_scope_device = 0 };\n"
    "inline void atomic_thread_fence(mem_flags, memory_order, thread_scope) {\n"
    "  std::atomic_thread_fence(std::memory_order_seq_cst); }\n"
    "struct atomic_uint { uint val; };\n"
    "inline void atomic_store_explicit(atomic_uint *p, uint v, memory_order) {\n"
    "  __atomic_store_n(&p->val, v, __ATOMIC_RELAXED); }\n"
    "inline uint atomic_load_explicit(atomic_uint *p, memory_order) {\n"
    "  return __atomic_load_n(&p->val, __ATOMIC_RELAXED); }\n"
    "inline uint atomic_fetch_add_explicit(atomic_uint *p, uint v, memory_order) {\n"
    "  return __atomic_fetch_add(&p->val, v, __ATOMIC_RELAXED); }\n"
    "inline uint atomic_fetch_sub_explicit(atomic_uint *p, uint v, memory_order) {\n"
    "  return __atomic_fetch_sub(&p->val, v, __ATOMIC_RELAXED); }\n"
    "inline uint atomic_fetch_xor_explicit(atomic_uint *p, uint v, memory_order) {\n"
    "  return __atomic_fetch_xor(&p->val, v, __ATOMIC_RELAXED); }\n"
    "inline uint atomic_exchange_explicit(atomic_uint *p, uint v, memory_order) {\n"
    "  return __atomic_exchange_n(&p->val, v, __ATOMIC_RELAXED); }\n"
    "inline bool atomic_compare_exchange_weak_explicit(\n"
    "  atomic_uint *p, uint *e, uint d, memory_order, memory_order) {\n"
    "  return __atomic_compare_exchange_n(&p->val, e, d, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED); }\n"
    "inline uint atomic_fetch_max_explicit(atomic_uint *p, uint v, memory_order) {\n"
    "  uint o = __atomic_load_n(&p->val, __ATOMIC_RELAXED);\n"
    "  while (v > o && !__atomic_compare_exchange_n(&p->val, &o, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}\n"
    "  return o; }\n"
    "struct BarrierN {\n"
    "  std::atomic<int> arrived{0}; std::atomic<int> gen{0};\n"
    "  void wait(int n) {\n"
    "    int g = gen.load(std::memory_order_acquire);\n"
    "    if (arrived.fetch_add(1, std::memory_order_acq_rel) == n - 1) {\n"
    "      arrived.store(0, std::memory_order_relaxed); gen.fetch_add(1, std::memory_order_release);\n"
    "    } else { while (gen.load(std::memory_order_acquire) == g) {} }\n"
    "  }\n"
    "};\n"
    "struct CtaSync { BarrierN cta; BarrierN warp[4]; float warp_buf[4][32]{}; };\n"
    "static CtaSync g_cta;\nthread_local uint g_tid = 0u;\n"
    "inline void threadgroup_barrier(mem_flags) { g_cta.cta.wait(128); }\n"
    "inline void simdgroup_barrier(mem_flags) { g_cta.warp[g_tid >> 5u].wait(32); }\n"
    "template <typename T> inline T simd_shuffle(T v, ushort) { return v; }\n"
    "template <typename T> inline T simd_shuffle_xor(T v, ushort) { return v; }\n"
    "template <typename T> inline T simd_shuffle_down(T v, ushort) { return v; }\n"
    "template <typename T> inline T simd_shuffle_up(T v, ushort) { return v; }\n"
    "inline float simd_sum(float v) {\n"
    "  uint w = g_tid >> 5u, l = g_tid & 31u; g_cta.warp_buf[w][l] = v; g_cta.warp[w].wait(32);\n"
    "  float s = 0.0f; for (uint i = 0; i < 32u; ++i) s += g_cta.warp_buf[w][i];\n"
    "  g_cta.warp[w].wait(32); return s; }\n"
    "inline float simd_max(float v) { return v; }\n"
    "inline uint simd_or(uint v) { return v; }\n"
    "}\n";

static const char kHarness[] =
    "#undef thread\n"
    "static int run_case(uint N, uint K_OCT) {\n"
    "  constexpr uint E = 2, M_SRC = 3, M_ROUTES = 6, R_DIV = 2, ROW_TBL_U32 = 6;\n"
    "  uint SC_STR_32 = (K_OCT + 3u) >> 2u, SC_STR_128 = (K_OCT + 15u) >> 4u;\n"
    "  std::vector<uint32_t> x_bf16(M_SRC * K_OCT * 4u), w_bf16(E * N * K_OCT * 4u);\n"
    "  std::vector<uint32_t> w_fp8(E * N * K_OCT * 2u), w_fp4(E * N * K_OCT);\n"
    "  std::vector<uint8_t> sc_mxfp8(E * N * SC_STR_32), sc_mxfp4(E * N * SC_STR_32);\n"
    "  std::vector<float> sc_b128(E * N * SC_STR_128);\n"
    "  alignas(16) uint32_t route_buf[16] = {0, 0, 3, 1, 3, 3, 4, 1, 5, 0, 3, 2, 0, 0, 0, 0};\n"
    "  std::vector<float> out_bf(M_ROUTES * N, 0.0f);\n"
    "  std::vector<uint16_t> out_mx8(M_ROUTES * N, 0u), out_mx4(M_ROUTES * N, 0u), out_b128(M_ROUTES * N, 0u);\n"
    "  uint8_t e4[8] = {0x38u, 0xB8u, 0x40u, 0x30u, 0x34u, 0xB0u, 0x3Cu, 0xBCu};\n"
    "  for (uint m = 0; m < M_SRC; ++m)\n"
    "    for (uint o = 0; o < K_OCT; ++o)\n"
    "      for (uint j = 0; j < 4; ++j)\n"
    "        x_bf16[(m * K_OCT + o) * 4u + j] = skl2_pack_bf16x2(\n"
    "          0.25f * float(int((m + o + j) & 7u) - 3), 0.25f * float(int((m * 2u + o + j) & 7u) - 4));\n"
    "  for (uint e = 0; e < E; ++e)\n"
    "    for (uint n = 0; n < N; ++n) {\n"
    "      for (uint s = 0; s < SC_STR_32; ++s) {\n"
    "        sc_mxfp8[(e * N + n) * SC_STR_32 + s] = uint8_t(126u + ((e + n + s) & 3u));\n"
    "        sc_mxfp4[(e * N + n) * SC_STR_32 + s] = uint8_t(126u + ((e * 2u + n + s) & 3u));\n"
    "      }\n"
    "      for (uint s = 0; s < SC_STR_128; ++s)\n"
    "        sc_b128[(e * N + n) * SC_STR_128 + s] = 0.25f * float(1u + ((e + n + s) & 3u));\n"
    "      for (uint o = 0; o < K_OCT; ++o) {\n"
    "        for (uint j = 0; j < 4; ++j)\n"
    "          w_bf16[((e * N + n) * K_OCT + o) * 4u + j] = skl2_pack_bf16x2(\n"
    "            0.5f * float(int((e + n + o + j) & 3u) - 1), -0.25f * float(int((e + n + j) & 3u)));\n"
    "        uint32_t p0 = 0, p1 = 0, p4 = 0;\n"
    "        for (uint i = 0; i < 4; ++i) {\n"
    "          p0 |= uint32_t(e4[(e + n + o + i) & 7u]) << (i * 8u);\n"
    "          p1 |= uint32_t(e4[(e + n + o + i + 3u) & 7u]) << (i * 8u);\n"
    "        }\n"
    "        for (uint i = 0; i < 8; ++i) p4 |= ((e + n + o + i) & 15u) << (i * 4u);\n"
    "        w_fp8[((e * N + n) * K_OCT + o) * 2u] = p0;\n"
    "        w_fp8[((e * N + n) * K_OCT + o) * 2u + 1u] = p1;\n"
    "        w_fp4[(e * N + n) * K_OCT + o] = p4;\n"
    "      }\n"
    "    }\n"
    "  auto run_cta = [&](auto fn, uint32_t gy) {\n"
    "    std::vector<std::thread> ts;\n"
    "    for (uint t = 0; t < 128u; ++t) ts.emplace_back([&, t]() { metal::g_tid = t; fn(t, gy); });\n"
    "    for (auto &th : ts) th.join();\n"
    "  };\n"
    "  auto launch = [&](auto kfn, void *out_p, uint32_t is_bf, void *w_p, void *sc_p) {\n"
    "    alignas(16) uint8_t pb[72] = {0};\n"
    "    uint64_t a0 = reinterpret_cast<uintptr_t>(out_p), a1 = reinterpret_cast<uintptr_t>(x_bf16.data());\n"
    "    uint64_t a2 = reinterpret_cast<uintptr_t>(w_p), a3 = reinterpret_cast<uintptr_t>(sc_p);\n"
    "    uint64_t a4 = reinterpret_cast<uintptr_t>(route_buf);\n"
    "    uint32_t d0 = 0u, rt = ROW_TBL_U32, rdiv = R_DIV;\n"
    "    std::memcpy(pb, &a0, 8); std::memcpy(pb + 8, &a1, 8); std::memcpy(pb + 16, &a2, 8);\n"
    "    std::memcpy(pb + 24, &a3, 8); std::memcpy(pb + 32, &a4, 8);\n"
    "    std::memcpy(pb + 40, &d0, 4); std::memcpy(pb + 44, &N, 4); std::memcpy(pb + 48, &K_OCT, 4);\n"
    "    std::memcpy(pb + 52, &rt, 4); std::memcpy(pb + 56, &rdiv, 4); std::memcpy(pb + 60, &K_OCT, 4);\n"
    "    std::memcpy(pb + 64, &N, 4); std::memcpy(pb + 68, &is_bf, 4);\n"
    "    for (uint g = 0; g < 2; ++g)\n"
    "      run_cta([&](uint t, uint gy) { kfn(pb, {0, gy, 0}, {1, 2, 1}, t, {128, 1, 1}, t & 31u, t >> 5u); }, g);\n"
    "  };\n"
    "  launch(agx_moe_bfloat_tile, out_bf.data(), 0u, w_bf16.data(), nullptr);\n"
    "  launch(agx_moe_e4m3_tile, out_mx8.data(), 1u, w_fp8.data(), sc_mxfp8.data());\n"
    "  launch(agx_moe_mxfp4_tile, out_mx4.data(), 1u, w_fp4.data(), sc_mxfp4.data());\n"
    "  launch(agx_moe_fp8_b128_tile, out_b128.data(), 1u, w_fp8.data(), sc_b128.data());\n"
    "  for (uint g = 0; g < 2; ++g) {\n"
    "    uint e = route_buf[g * 3], off = route_buf[g * 3 + 1], cnt = route_buf[g * 3 + 2];\n"
    "    for (uint r = 0; r < cnt; ++r) {\n"
    "      uint route = route_buf[ROW_TBL_U32 + off + r], src_row = route / R_DIV;\n"
    "      for (uint n = 0; n < N; ++n) {\n"
    "        float r_bf = 0.0f, r_mx8 = 0.0f, r_f4 = 0.0f, r_b128 = 0.0f;\n"
    "        for (uint o = 0; o < K_OCT; ++o) {\n"
    "          float lb = 0.0f, lmx8 = 0.0f, l4 = 0.0f, lb128 = 0.0f;\n"
    "          for (uint j = 0; j < 4; ++j) {\n"
    "            uint32_t xv = x_bf16[(src_row * K_OCT + o) * 4u + j];\n"
    "            uint32_t wv = w_bf16[((e * N + n) * K_OCT + o) * 4u + j];\n"
    "            lb = std::fma(skl2_bf16_lo(xv), skl2_bf16_lo(wv), lb);\n"
    "            lb = std::fma(skl2_bf16_hi(xv), skl2_bf16_hi(wv), lb);\n"
    "          }\n"
    "          float smx8 = skl2_ue8m0_to_f32(sc_mxfp8[(e * N + n) * SC_STR_32 + (o >> 2)]);\n"
    "          float sb128 = sc_b128[(e * N + n) * SC_STR_128 + (o >> 4)];\n"
    "          for (uint p = 0; p < 2; ++p) {\n"
    "            uint32_t wp = w_fp8[((e * N + n) * K_OCT + o) * 2u + p];\n"
    "            uint32_t x0 = x_bf16[(src_row * K_OCT + o) * 4u + p * 2u];\n"
    "            uint32_t x1 = x_bf16[(src_row * K_OCT + o) * 4u + p * 2u + 1u];\n"
    "            lmx8 = std::fma(skl2_bf16_lo(x0), skl2_e4m3_to_f32(wp & 255u) * smx8, lmx8);\n"
    "            lmx8 = std::fma(skl2_bf16_hi(x0), skl2_e4m3_to_f32((wp >> 8) & 255u) * smx8, lmx8);\n"
    "            lmx8 = std::fma(skl2_bf16_lo(x1), skl2_e4m3_to_f32((wp >> 16) & 255u) * smx8, lmx8);\n"
    "            lmx8 = std::fma(skl2_bf16_hi(x1), skl2_e4m3_to_f32((wp >> 24) & 255u) * smx8, lmx8);\n"
    "            lb128 = std::fma(skl2_bf16_lo(x0), skl2_e4m3_to_f32(wp & 255u) * sb128, lb128);\n"
    "            lb128 = std::fma(skl2_bf16_hi(x0), skl2_e4m3_to_f32((wp >> 8) & 255u) * sb128, lb128);\n"
    "            lb128 = std::fma(skl2_bf16_lo(x1), skl2_e4m3_to_f32((wp >> 16) & 255u) * sb128, lb128);\n"
    "            lb128 = std::fma(skl2_bf16_hi(x1), skl2_e4m3_to_f32((wp >> 24) & 255u) * sb128, lb128);\n"
    "          }\n"
    "          float s4 = skl2_ue8m0_to_f32(sc_mxfp4[(e * N + n) * SC_STR_32 + (o >> 2)]);\n"
    "          uint32_t w1 = w_fp4[(e * N + n) * K_OCT + o];\n"
    "          skl2_f32x4 lo = skl2_cvt_e2m1x4_f32x4(w1, 0u), hi = skl2_cvt_e2m1x4_f32x4(w1, 16u);\n"
    "          uint32_t x0 = x_bf16[(src_row * K_OCT + o) * 4u], x1 = x_bf16[(src_row * K_OCT + o) * 4u + 1u];\n"
    "          uint32_t x2 = x_bf16[(src_row * K_OCT + o) * 4u + 2u], x3 = x_bf16[(src_row * K_OCT + o) * 4u + 3u];\n"
    "          l4 = std::fma(skl2_bf16_lo(x0), lo.v[0] * s4, l4); l4 = std::fma(skl2_bf16_hi(x0), lo.v[1] * s4, l4);\n"
    "          l4 = std::fma(skl2_bf16_lo(x1), lo.v[2] * s4, l4); l4 = std::fma(skl2_bf16_hi(x1), lo.v[3] * s4, l4);\n"
    "          l4 = std::fma(skl2_bf16_lo(x2), hi.v[0] * s4, l4); l4 = std::fma(skl2_bf16_hi(x2), hi.v[1] * s4, l4);\n"
    "          l4 = std::fma(skl2_bf16_lo(x3), hi.v[2] * s4, l4); l4 = std::fma(skl2_bf16_hi(x3), hi.v[3] * s4, l4);\n"
    "          r_bf += lb; r_mx8 += lmx8; r_f4 += l4; r_b128 += lb128;\n"
    "        }\n"
    "        if (out_bf[route * N + n] != r_bf) return 1;\n"
    "        if (out_mx8[route * N + n] != uint16_t(skl2_f32_to_bf16(r_mx8))) return 2;\n"
    "        if (out_mx4[route * N + n] != uint16_t(skl2_f32_to_bf16(r_f4))) return 3;\n"
    "        if (out_b128[route * N + n] != uint16_t(skl2_f32_to_bf16(r_b128))) return 4;\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "  return 0;\n"
    "}\n"
    "int main() {\n"
    "  if (run_case(4u, 32u) != 0) return 1;\n"
    "  if (run_case(3u, 37u) != 0) return 2;\n"
    "  return 0;\n"
    "}\n";

int main(void) {
    char tmp_dir[] = "/tmp/skl2_moe_XXXXXX";
    if (!mkdtemp(tmp_dir))
        return 1;
    char msl_p[256], cpp_p[256], exe_p[256], ptx_p[256];
    snprintf(msl_p, sizeof msl_p, "%s/agx_moe.metal", tmp_dir);
    snprintf(cpp_p, sizeof cpp_p, "%s/agx_moe.cpp", tmp_dir);
    snprintf(exe_p, sizeof exe_p, "%s/agx_moe", tmp_dir);
    snprintf(ptx_p, sizeof ptx_p, "%s/agx_moe.cubin", tmp_dir);

    char *const c_m[] = {"./build/skl2c", "--arch", "metal4.0", "-o", msl_p, "skl2/kernels/agx_moe_gemm.skl2", NULL};
    char *const c_121[] = {"./build/skl2c", "--arch", "sm_121a", "-o", ptx_p, "skl2/kernels/agx_moe_gemm.skl2", NULL};
    char *const c_120[] = {"./build/skl2c", "--arch", "sm_120a", "-o", ptx_p, "skl2/kernels/agx_moe_gemm.skl2", NULL};
    if (run_cmd(c_m) != 0 || run_cmd(c_121) != 0 || run_cmd(c_120) != 0)
        return 2;

    char *msl = read_all(msl_p);
    if (!msl || !strstr(msl, "kernel void agx_moe_bfloat_tile(") ||
        !strstr(msl, "kernel void agx_moe_e4m3_tile(") ||
        !strstr(msl, "kernel void agx_moe_mxfp4_tile(") ||
        !strstr(msl, "kernel void agx_moe_fp8_b128_tile(") || strstr(msl, "_ovf_buf")) {
        free(msl);
        return 3;
    }

    FILE *fp = fopen(cpp_p, "wb");
    if (!fp) {
        free(msl);
        return 4;
    }
    fputs(kMetalShim, fp);
    strip_msl_to_cpp(msl, fp);
    fputs(kHarness, fp);
    fclose(fp);
    free(msl);

    char *const cxx[] = {"c++", "-std=c++17", "-O2", "-Werror", "-pthread", cpp_p, "-o", exe_p, NULL};
    char *const run[] = {exe_p, NULL};
    int rc = (run_cmd(cxx) == 0 && run_cmd(run) == 0) ? 0 : 5;
    unlink(msl_p);
    unlink(cpp_p);
    unlink(exe_p);
    unlink(ptx_p);
    rmdir(tmp_dir);
    if (rc == 0)
        printf("PASS test_skl2_agx_moe_gemm (metal4.0/sm_121a/sm_120a + 0-ULP K=32 & K=37)\n");
    return rc;
}

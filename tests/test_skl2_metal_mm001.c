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
    if (ferror(fp) || n != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    buf[n] = '\0';
    fclose(fp);
    return buf;
}

static int count_substr(const char *hay, const char *ndl) {
    int c = 0;
    size_t nlen = strlen(ndl);
    const char *p = hay;
    while ((p = strstr(p, ndl)) != NULL) {
        ++c;
        p += nlen;
    }
    return c;
}

static void strip_msl_preamble(const char *msl, FILE *out) {
    const char *kern = strstr(msl, "\n[[max_total_threads");
    if (!kern) kern = strstr(msl, "\nkernel void ");
    size_t limit = kern ? (size_t)(kern - msl) : strlen(msl);
    const char *p = msl;
    const char *end_p = msl + limit;
    while (p < end_p) {
        if (strncmp(p, "#include <metal_stdlib>\n", 24u) == 0) {
            p += 24u;
            continue;
        }
        if (strncmp(p, "#include <metal_simdgroup_matrix>\n", 34u) == 0) {
            p += 34u;
            continue;
        }
        fputc(*p++, out);
    }
}

static const char kShim32[] =
    "#include <atomic>\n#include <cmath>\n#include <cstdint>\n#include <cstring>\n"
    "#include <algorithm>\n#include <thread>\n#include <vector>\n"
    "#define kernel\n#define constant const\n#define device\n#define threadgroup\n#define thread\n"
    "namespace metal {\n"
    "using uchar = uint8_t; using ushort = uint16_t; using uint = uint32_t; using ulong = uint64_t;\n"
    "struct bfloat {\n"
    "  uint16_t bits; bfloat() : bits(0) {}\n"
    "  bfloat(float f) { uint32_t u; std::memcpy(&u, &f, 4); bits = uint16_t(u >> 16); }\n"
    "  operator float() const { uint32_t u = uint32_t(bits) << 16; float f; std::memcpy(&f, &u, 4); return f; }\n"
    "};\n"
    "struct bfloat2 { bfloat x, y; };\n"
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
    "struct SgState {\n"
    "  std::atomic<int> arrived{0}; std::atomic<int> gen{0}; int n_lanes = 32; uint shfl[32]{};\n"
    "  void reset(int n) { arrived.store(0); gen.store(0); n_lanes = n; }\n"
    "  void barrier() {\n"
    "    int g = gen.load(std::memory_order_acquire);\n"
    "    if (arrived.fetch_add(1, std::memory_order_acq_rel) == n_lanes - 1) {\n"
    "      arrived.store(0, std::memory_order_relaxed); gen.fetch_add(1, std::memory_order_release);\n"
    "    } else { while (gen.load(std::memory_order_acquire) == g) {} }\n"
    "  }\n"
    "};\n"
    "static SgState g_sg[2];\nthread_local uint g_wid = 0u, g_lane = 0u;\n"
    "inline void threadgroup_barrier(mem_flags) { g_sg[g_wid].barrier(); }\n"
    "inline void simdgroup_barrier(mem_flags) { g_sg[g_wid].barrier(); }\n"
    "inline uint simd_shuffle(uint v, ushort src) {\n"
    "  auto &s = g_sg[g_wid]; s.shfl[g_lane] = v; s.barrier();\n"
    "  uint r = s.shfl[src & 31u]; s.barrier(); return r; }\n"
    "inline float simd_shuffle(float v, ushort src) {\n"
    "  return as_type<float>(simd_shuffle(as_type<uint>(v), src)); }\n"
    "template <typename T> inline T simd_shuffle_xor(T v, ushort m) { return simd_shuffle(v, ushort(g_lane ^ m)); }\n"
    "template <typename T> inline T simd_shuffle_down(T v, ushort d) { return simd_shuffle(v, ushort(g_lane + d)); }\n"
    "template <typename T> inline T simd_shuffle_up(T v, ushort d) { return simd_shuffle(v, ushort(g_lane - d)); }\n"
    "inline float simd_sum(float v) { return v; }\n"
    "inline float simd_max(float v) { return v; }\n"
    "inline uint simd_or(uint v) { return v; }\n"
    "struct simdgroup_bfloat8x8 { bfloat m[8][8]; };\n"
    "struct simdgroup_float8x8 { float m[8][8]; };\n"
    "inline void simdgroup_load(simdgroup_bfloat8x8 &dst, const bfloat *src, uint ld) {\n"
    "  for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) dst.m[i][j] = src[i * ld + j]; }\n"
    "inline void simdgroup_load(simdgroup_float8x8 &dst, const float *src, uint ld) {\n"
    "  for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) dst.m[i][j] = src[i * ld + j]; }\n"
    "inline void simdgroup_store(const simdgroup_float8x8 &src, float *dst, uint ld) {\n"
    "  if (g_lane == 0u) for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) dst[i * ld + j] = src.m[i][j]; }\n"
    "inline void simdgroup_multiply_accumulate(simdgroup_float8x8 &d, const simdgroup_bfloat8x8 &a,\n"
    "  const simdgroup_bfloat8x8 &b, const simdgroup_float8x8 &c) {\n"
    "  for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) {\n"
    "    float acc = c.m[i][j];\n"
    "    for (int k = 0; k < 8; ++k) acc = std::fma(float(a.m[i][k]), float(b.m[k][j]), acc);\n"
    "    d.m[i][j] = acc;\n"
    "  }\n"
    "}\n"
    "}\n";

static const char kHarness[] =
    "#undef thread\n"
    "int main() {\n"
    "  static uint tg_all[640] = {0};\n"
    "  std::atomic<int> fails{0};\n"
    "  metal::g_sg[0].reset(32); metal::g_sg[1].reset(32);\n"
    "  auto run_lane = [&](uint w, uint lane) {\n"
    "    metal::g_wid = w; metal::g_lane = lane;\n"
    "    uint *tg = tg_all + w * 320u;\n"
    "    auto mk_bf = [](float x, float y) { return skl2_pack_bf16x2(x, y); };\n"
    "    float b0 = 0.25f * float((lane + w) & 7u) - 0.75f;\n"
    "    float b1 = 0.25f * float((lane * 3u + 1u) & 7u) - 0.5f;\n"
    "    skl2_u32x4 a_bf = {{mk_bf(b0, b1), mk_bf(-b1, b0), mk_bf(b0 * 0.5f, 0.5f), mk_bf(-0.25f, b1 * 0.5f)}};\n"
    "    skl2_u32x2 b_bf = {{mk_bf(0.5f, -0.25f), mk_bf(b1, -b0)}};\n"
    "    skl2_f32x4 c0 = {{0.125f * float(lane), -0.25f, 0.5f, -0.125f * float(w + 1u)}};\n"
    "    skl2_f32x4 h_ref = skl2_hmma16816_bf16(lane, a_bf, b_bf, c0, nullptr);\n"
    "    skl2_f32x4 h_sg  = skl2_hmma16816_bf16(lane, a_bf, b_bf, c0, tg);\n"
    "    for (int i = 0; i < 4; ++i) if (h_ref.v[i] != h_sg.v[i]) fails.fetch_add(1);\n"
    "    skl2_u32x4 a_fp8 = {{0x38B83034u ^ (lane & 7u), 0x3C38B030u, 0xB8303834u, 0x3438B830u}};\n"
    "    skl2_u32x2 b_fp8 = {{0x3834B830u, 0x303834B8u ^ (lane & 3u)}};\n"
    "    uint sa = 0x7E7F807Du, sb = 0x807E7F7Du;\n"
    "    skl2_f32x4 q_ref = skl2_qmma_mxf8(lane, a_fp8, b_fp8, c0, sa, sb, 0u, 0u, false, nullptr);\n"
    "    skl2_f32x4 q_sg  = skl2_qmma_mxf8(lane, a_fp8, b_fp8, c0, sa, sb, 0u, 0u, false, tg);\n"
    "    for (int i = 0; i < 4; ++i) if (q_ref.v[i] != q_sg.v[i]) fails.fetch_add(1);\n"
    "    skl2_f32x4 q4_ref = skl2_qmma_mxf8(lane, a_fp8, b_fp8, c0, sa, sb, 0u, 0u, true, nullptr);\n"
    "    skl2_f32x4 q4_sg  = skl2_qmma_mxf8(lane, a_fp8, b_fp8, c0, sa, sb, 0u, 0u, true, tg);\n"
    "    for (int i = 0; i < 4; ++i) if (q4_ref.v[i] != q4_sg.v[i]) fails.fetch_add(1);\n"
    "    skl2_u32x4 a_fp4 = {{0x21923412u ^ (lane * 0x01010101u), 0x12349122u, 0x31241291u, 0x92132412u}};\n"
    "    skl2_u32x2 b_fp4 = {{0x12913214u, 0x24129131u ^ (lane & 7u)}};\n"
    "    skl2_f32x4 o_ref = skl2_omma_mxf4(lane, a_fp4, b_fp4, c0, sa, sb, 0u, 0u, nullptr);\n"
    "    skl2_f32x4 o_sg  = skl2_omma_mxf4(lane, a_fp4, b_fp4, c0, sa, sb, 0u, 0u, tg);\n"
    "    for (int i = 0; i < 4; ++i) if (o_ref.v[i] != o_sg.v[i]) fails.fetch_add(1);\n"
    "  };\n"
    "  std::vector<std::thread> ts;\n"
    "  for (uint w = 0; w < 2; ++w) for (uint l = 0; l < 32; ++l) ts.emplace_back(run_lane, w, l);\n"
    "  for (auto &th : ts) th.join();\n"
    "  return fails.load() == 0 ? 0 : 1;\n"
    "}\n";

static int test_divergent_codegen(const char *tmp_dir) {
    char in_p[256], out_p[256];
    snprintf(in_p, sizeof in_p, "%s/div_mma.skl2", tmp_dir);
    snprintf(out_p, sizeof out_p, "%s/div_mma.metal", tmp_dir);
    FILE *fp = fopen(in_p, "wb");
    if (!fp)
        return -1;
    fputs(
        "kernel[64, 32] div_mma(global f32* out) {\n"
        "    reg u32x4 a = pack_u32x4(0x3F803F80u, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u);\n"
        "    reg u32x2 b = pack_u32x2(0x3F803F80u, 0x3F803F80u);\n"
        "    reg f32x4 c = pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f);\n"
        "    reg f32x4 u = hmma16816_bf16(a, b, c);\n"
        "    if (lane_id() < 16u) {\n"
        "        u = hmma16816_bf16(a, b, u);\n"
        "    }\n"
        "    if (lane_id() == 0u) {\n"
        "        return;\n"
        "    }\n"
        "    u = hmma16816_bf16(a, b, u);\n"
        "    stg32(ptr_add(out, lane_id(), 4), u.x);\n"
        "}\n",
        fp);
    fclose(fp);
    char *const cmd[] = {"./build/skl2c", "--arch", "metal4.0", "-o", out_p, in_p, NULL};
    if (run_cmd(cmd) != 0)
        return -1;
    char *msl = read_all(out_p);
    int ok = 0;
    if (msl) {
        const char *body = strstr(msl, "kernel void div_mma");
        if (body && strstr(body, "_mma_nt >= 32u && (_mma_nt & 31u) == 0u") &&
            count_substr(body, ", _mma_tg)") == 1 && count_substr(body, ", nullptr)") == 2)
            ok = 1;
        free(msl);
    }
    unlink(in_p);
    unlink(out_p);
    return ok ? 0 : -1;
}

int main(void) {
    char tmp_dir[] = "/tmp/skl2_mm001_XXXXXX";
    if (!mkdtemp(tmp_dir))
        return 1;
    char msl_p[256], cpp_p[256], exe_p[256];
    snprintf(msl_p, sizeof msl_p, "%s/mma_gemm.metal", tmp_dir);
    snprintf(cpp_p, sizeof cpp_p, "%s/mm001.cpp", tmp_dir);
    snprintf(exe_p, sizeof exe_p, "%s/mm001", tmp_dir);

    char *const c_m[] = {"./build/skl2c", "--arch", "metal4.0", "-o", msl_p, "skl2/kernels/mma_gemm.skl2", NULL};
    if (run_cmd(c_m) != 0)
        return 2;
    char *msl = read_all(msl_p);
    if (!msl || !strstr(msl, "#include <metal_simdgroup_matrix>") ||
        !strstr(msl, "skl2_sg_mma16816_bf16") || !strstr(msl, "simdgroup_multiply_accumulate") ||
        !strstr(msl, "if (tg != nullptr)") || !strstr(msl, "(_mma_nt & 31u) == 0u")) {
        free(msl);
        return 3;
    }

    FILE *fp = fopen(cpp_p, "wb");
    if (!fp) {
        free(msl);
        return 4;
    }
    fputs(kShim32, fp);
    strip_msl_preamble(msl, fp);
    fputc('\n', fp);
    fputs(kHarness, fp);
    fclose(fp);
    free(msl);

    char *const cxx[] = {
        "c++", "-std=c++17", "-O2", "-Werror", "-DSKL2_TEST_SIMDGROUP_MATRIX", "-pthread", cpp_p, "-o", exe_p, NULL
    };
    char *const run[] = {exe_p, NULL};
    int rc = (run_cmd(cxx) == 0 && run_cmd(run) == 0 && test_divergent_codegen(tmp_dir) == 0) ? 0 : 5;
    unlink(msl_p);
    unlink(cpp_p);
    unlink(exe_p);
    rmdir(tmp_dir);
    if (rc == 0)
        printf("PASS test_skl2_metal_mm001 (0-ULP 32-lane parity + divergent/sticky fallback)\n");
    return rc;
}

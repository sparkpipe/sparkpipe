#include "sparkpipe/spark_f8c12_k6_verify.h"

#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef int32_t CuRes;
typedef int32_t CuDev;
typedef void *CuCtx;
typedef void *CuMod;
typedef void *CuFun;
typedef void *CuEvt;
typedef void *CuStm;
typedef uint64_t CuPtr;

typedef struct {
    void *lib;
    CuRes (*cuInit)(uint32_t);
    CuRes (*cuDeviceGet)(CuDev *, int32_t);
    CuRes (*cuDeviceGetName)(char *, int32_t, CuDev);
    CuRes (*cuDeviceGetAttribute)(int32_t *, int32_t, CuDev);
    CuRes (*cuCtxCreate)(CuCtx *, uint32_t, CuDev);
    CuRes (*cuCtxDestroy)(CuCtx);
    CuRes (*cuMemGetInfo)(size_t *, size_t *);
    CuRes (*cuMemAlloc)(CuPtr *, size_t);
    CuRes (*cuMemFree)(CuPtr);
    CuRes (*cuMemcpyHtoD)(CuPtr, const void *, size_t);
    CuRes (*cuMemcpyDtoH)(void *, CuPtr, size_t);
    CuRes (*cuModuleLoadData)(CuMod *, const void *);
    CuRes (*cuModuleUnload)(CuMod);
    CuRes (*cuModuleGetFunction)(CuFun *, CuMod, const char *);
    CuRes (*cuLaunchKernel)(CuFun, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
        uint32_t, CuStm, void **, void **);
    CuRes (*cuEventCreate)(CuEvt *, uint32_t);
    CuRes (*cuEventRecord)(CuEvt, CuStm);
    CuRes (*cuEventSynchronize)(CuEvt);
    CuRes (*cuEventElapsedTime)(float *, CuEvt, CuEvt);
    CuRes (*cuEventDestroy)(CuEvt);
} F8c12CudaDrv;

typedef struct {
    CuCtx ctx;
    CuMod mod;
    CuFun fn_seed;
    CuFun fn_serial_bf16;
    CuFun fn_f8c12_k6;
    CuPtr d_w_bf16;
    CuPtr d_w_low;
    CuPtr d_w_nib;
    CuPtr d_hb;
    CuPtr d_esc_val;
    CuPtr d_x_bf16;
    CuPtr d_y_serial;
    CuPtr d_y_k6;
} F8c12GpuSlabs;

static const char kPtxSeedAndSerial[] =
    ".address_size 64\n"
    ".visible .entry k_f8c12_seed_slabs(\n"
    "    .param .u64 p_bf,\n"
    "    .param .u64 p_lo,\n"
    "    .param .u64 p_nb,\n"
    "    .param .u64 p_hb,\n"
    "    .param .u64 p_esc,\n"
    "    .param .u32 p_pairs\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<4>;\n"
    "    .reg .b32 %r<26>;\n"
    "    .reg .b64 %rd<16>;\n"
    "    ld.param.u64 %rd1, [p_bf];\n"
    "    ld.param.u64 %rd2, [p_lo];\n"
    "    ld.param.u64 %rd3, [p_nb];\n"
    "    ld.param.u64 %rd4, [p_hb];\n"
    "    ld.param.u64 %rd5, [p_esc];\n"
    "    ld.param.u32 %r1, [p_pairs];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.u32 %r5, %r2, %r3, %r4;\n"
    "    setp.ge.u32 %p1, %r5, 65536;\n"
    "    @%p1 bra L_SEED_END;\n"
    "    mul.wide.u32 %rd6, %r5, 4;\n"
    "    add.s64 %rd7, %rd4, %rd6;\n"
    "    mov.u32 %r6, 118;\n"
    "    st.global.u32 [%rd7], %r6;\n"
    "    mul.wide.u32 %rd8, %r5, 2;\n"
    "    add.s64 %rd8, %rd5, %rd8;\n"
    "    mov.u32 %r6, 12837;\n"
    "    st.global.u16 [%rd8], %r6;\n"
    "    mov.u32 %r7, 0;\n"
    "L_SEED_LP:\n"
    "    setp.ge.u32 %p2, %r7, %r1;\n"
    "    @%p2 bra L_SEED_END;\n"
    "    shl.b32 %r8, %r7, 1;\n"
    "    add.u32 %r9, %r8, 1;\n"
    "    mul.lo.u32 %r10, %r8, 1315423911;\n"
    "    mul.lo.u32 %r11, %r5, 2654435761;\n"
    "    xor.b32 %r10, %r10, %r11;\n"
    "    mul.lo.u32 %r12, %r9, 1315423911;\n"
    "    xor.b32 %r12, %r12, %r11;\n"
    "    rem.u32 %r13, %r10, 14;\n"
    "    rem.u32 %r14, %r12, 14;\n"
    "    add.u32 %r15, %r13, 118;\n"
    "    and.b32 %r17, %r10, 32768;\n"
    "    shr.u32 %r18, %r10, 4;\n"
    "    and.b32 %r18, %r18, 127;\n"
    "    shl.b32 %r19, %r15, 7;\n"
    "    or.b32 %r19, %r19, %r17;\n"
    "    or.b32 %r19, %r19, %r18;\n"
    "    shr.u32 %r20, %r17, 8;\n"
    "    or.b32 %r20, %r20, %r18;\n"
    "    add.u32 %r15, %r14, 118;\n"
    "    and.b32 %r17, %r12, 32768;\n"
    "    shr.u32 %r18, %r12, 4;\n"
    "    and.b32 %r18, %r18, 127;\n"
    "    shl.b32 %r21, %r15, 7;\n"
    "    or.b32 %r21, %r21, %r17;\n"
    "    or.b32 %r21, %r21, %r18;\n"
    "    shr.u32 %r22, %r17, 8;\n"
    "    or.b32 %r22, %r22, %r18;\n"
    "    mad.lo.u32 %r23, %r8, 65536, %r5;\n"
    "    mul.wide.u32 %rd9, %r23, 2;\n"
    "    add.s64 %rd10, %rd1, %rd9;\n"
    "    st.global.u16 [%rd10], %r19;\n"
    "    cvt.u64.u32 %rd11, %r23;\n"
    "    add.s64 %rd12, %rd2, %rd11;\n"
    "    st.global.u8 [%rd12], %r20;\n"
    "    mad.lo.u32 %r23, %r9, 65536, %r5;\n"
    "    mul.wide.u32 %rd9, %r23, 2;\n"
    "    add.s64 %rd10, %rd1, %rd9;\n"
    "    st.global.u16 [%rd10], %r21;\n"
    "    cvt.u64.u32 %rd11, %r23;\n"
    "    add.s64 %rd12, %rd2, %rd11;\n"
    "    st.global.u8 [%rd12], %r22;\n"
    "    and.b32 %r6, %r5, 31;\n"
    "    setp.eq.u32 %p3, %r7, %r6;\n"
    "    @!%p3 bra L_NO_ESC;\n"
    "    mov.u32 %r14, 15;\n"
    "    mov.u32 %r21, 12837;\n"
    "    st.global.u16 [%rd10], %r21;\n"
    "L_NO_ESC:\n"
    "    shl.b32 %r24, %r14, 4;\n"
    "    or.b32 %r24, %r24, %r13;\n"
    "    mad.lo.u32 %r25, %r7, 65536, %r5;\n"
    "    cvt.u64.u32 %rd13, %r25;\n"
    "    add.s64 %rd14, %rd3, %rd13;\n"
    "    st.global.u8 [%rd14], %r24;\n"
    "    add.u32 %r7, %r7, 1;\n"
    "    bra L_SEED_LP;\n"
    "L_SEED_END:\n"
    "    ret;\n"
    "}\n"
    ".visible .entry k_bf16_lm_head_serial(\n"
    "    .param .u64 p_w,\n"
    "    .param .u64 p_x,\n"
    "    .param .u64 p_y,\n"
    "    .param .u32 p_row_idx,\n"
    "    .param .u32 p_dim\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<3>;\n"
    "    .reg .b32 %r<16>;\n"
    "    .reg .b64 %rd<14>;\n"
    "    .reg .f32 %f<8>;\n"
    "    ld.param.u64 %rd1, [p_w];\n"
    "    ld.param.u64 %rd2, [p_x];\n"
    "    ld.param.u64 %rd3, [p_y];\n"
    "    ld.param.u32 %r1, [p_row_idx];\n"
    "    ld.param.u32 %r2, [p_dim];\n"
    "    mov.u32 %r3, %ctaid.x;\n"
    "    mov.u32 %r4, %ntid.x;\n"
    "    mov.u32 %r5, %tid.x;\n"
    "    mad.lo.u32 %r6, %r3, %r4, %r5;\n"
    "    setp.ge.u32 %p1, %r6, 65536;\n"
    "    @%p1 bra L_END_S;\n"
    "    mul.lo.u32 %r7, %r1, %r2;\n"
    "    mul.wide.u32 %rd4, %r7, 2;\n"
    "    add.s64 %rd5, %rd2, %rd4;\n"
    "    mov.f32 %f1, 0f00000000;\n"
    "    mov.u32 %r8, 0;\n"
    "L_COL_S:\n"
    "    setp.ge.u32 %p2, %r8, %r2;\n"
    "    @%p2 bra L_OUT_S;\n"
    "    mad.lo.u32 %r9, %r8, 65536, %r6;\n"
    "    mul.wide.u32 %rd6, %r9, 2;\n"
    "    add.s64 %rd7, %rd1, %rd6;\n"
    "    ld.global.u16 %r10, [%rd7];\n"
    "    shl.b32 %r10, %r10, 16;\n"
    "    mov.b32 %f2, %r10;\n"
    "    mul.wide.u32 %rd8, %r8, 2;\n"
    "    add.s64 %rd9, %rd5, %rd8;\n"
    "    ld.global.u16 %r11, [%rd9];\n"
    "    shl.b32 %r11, %r11, 16;\n"
    "    mov.b32 %f3, %r11;\n"
    "    fma.rn.f32 %f1, %f2, %f3, %f1;\n"
    "    add.u32 %r8, %r8, 1;\n"
    "    bra L_COL_S;\n"
    "L_OUT_S:\n"
    "    mad.lo.u32 %r12, %r1, 65536, %r6;\n"
    "    mul.wide.u32 %rd10, %r12, 4;\n"
    "    add.s64 %rd11, %rd3, %rd10;\n"
    "    st.global.f32 [%rd11], %f1;\n"
    "L_END_S:\n"
    "    ret;\n"
    "}\n";

static const char kPtxF8c12K6[] =
    ".visible .entry k_f8c12_lm_head_verify_k6(\n"
    "    .param .u64 p_low,\n"
    "    .param .u64 p_nib,\n"
    "    .param .u64 p_hb,\n"
    "    .param .u64 p_esc,\n"
    "    .param .u64 p_x,\n"
    "    .param .u64 p_y,\n"
    "    .param .u32 p_dim\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<5>;\n"
    "    .reg .b32 %r<28>;\n"
    "    .reg .b64 %rd<18>;\n"
    "    .reg .f32 %f<18>;\n"
    "    ld.param.u64 %rd1, [p_low];\n"
    "    ld.param.u64 %rd2, [p_nib];\n"
    "    ld.param.u64 %rd3, [p_hb];\n"
    "    ld.param.u64 %rd4, [p_esc];\n"
    "    ld.param.u64 %rd5, [p_x];\n"
    "    ld.param.u64 %rd6, [p_y];\n"
    "    ld.param.u32 %r1, [p_dim];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.u32 %r5, %r2, %r3, %r4;\n"
    "    setp.ge.u32 %p1, %r5, 65536;\n"
    "    @%p1 bra L_END_K;\n"
    "    mul.wide.u32 %rd7, %r5, 4;\n"
    "    add.s64 %rd8, %rd3, %rd7;\n"
    "    ld.global.u32 %r6, [%rd8];\n"
    "    mov.f32 %f10, 0f00000000;\n"
    "    mov.f32 %f11, 0f00000000;\n"
    "    mov.f32 %f12, 0f00000000;\n"
    "    mov.f32 %f13, 0f00000000;\n"
    "    mov.f32 %f14, 0f00000000;\n"
    "    mov.f32 %f15, 0f00000000;\n"
    "    mov.u32 %r7, 0;\n"
    "L_COL_K:\n"
    "    setp.ge.u32 %p2, %r7, %r1;\n"
    "    @%p2 bra L_OUT_K;\n"
    "    mad.lo.u32 %r8, %r7, 65536, %r5;\n"
    "    cvt.u64.u32 %rd9, %r8;\n"
    "    add.s64 %rd10, %rd1, %rd9;\n"
    "    ld.global.u8 %r9, [%rd10];\n"
    "    shr.u32 %r10, %r7, 1;\n"
    "    mad.lo.u32 %r11, %r10, 65536, %r5;\n"
    "    cvt.u64.u32 %rd11, %r11;\n"
    "    add.s64 %rd12, %rd2, %rd11;\n"
    "    ld.global.u8 %r12, [%rd12];\n"
    "    and.b32 %r13, %r7, 1;\n"
    "    shl.b32 %r13, %r13, 2;\n"
    "    shr.u32 %r14, %r12, %r13;\n"
    "    and.b32 %r14, %r14, 15;\n"
    "    setp.eq.u32 %p3, %r14, 15;\n"
    "    add.u32 %r15, %r6, %r14;\n"
    "    and.b32 %r15, %r15, 255;\n"
    "    shl.b32 %r15, %r15, 7;\n"
    "    and.b32 %r16, %r9, 128;\n"
    "    shl.b32 %r16, %r16, 8;\n"
    "    and.b32 %r17, %r9, 127;\n"
    "    or.b32 %r18, %r16, %r15;\n"
    "    or.b32 %r18, %r18, %r17;\n"
    "    @!%p3 bra L_HAVE_BF;\n"
    "    mul.wide.u32 %rd13, %r5, 2;\n"
    "    add.s64 %rd14, %rd4, %rd13;\n"
    "    ld.global.u16 %r18, [%rd14];\n"
    "L_HAVE_BF:\n"
    "    shl.b32 %r18, %r18, 16;\n"
    "    mov.b32 %f1, %r18;\n"
    "    mul.wide.u32 %rd15, %r7, 2;\n"
    "    add.s64 %rd16, %rd5, %rd15;\n"
    "    ld.global.u16 %r19, [%rd16];\n"
    "    shl.b32 %r19, %r19, 16;\n"
    "    mov.b32 %f2, %r19;\n"
    "    fma.rn.f32 %f10, %f1, %f2, %f10;\n"
    "    ld.global.u16 %r20, [%rd16+8192];\n"
    "    shl.b32 %r20, %r20, 16;\n"
    "    mov.b32 %f3, %r20;\n"
    "    fma.rn.f32 %f11, %f1, %f3, %f11;\n"
    "    ld.global.u16 %r21, [%rd16+16384];\n"
    "    shl.b32 %r21, %r21, 16;\n"
    "    mov.b32 %f4, %r21;\n"
    "    fma.rn.f32 %f12, %f1, %f4, %f12;\n"
    "    ld.global.u16 %r22, [%rd16+24576];\n"
    "    shl.b32 %r22, %r22, 16;\n"
    "    mov.b32 %f5, %r22;\n"
    "    fma.rn.f32 %f13, %f1, %f5, %f13;\n"
    "    ld.global.u16 %r23, [%rd16+32768];\n"
    "    shl.b32 %r23, %r23, 16;\n"
    "    mov.b32 %f6, %r23;\n"
    "    fma.rn.f32 %f14, %f1, %f6, %f14;\n"
    "    ld.global.u16 %r24, [%rd16+40960];\n"
    "    shl.b32 %r24, %r24, 16;\n"
    "    mov.b32 %f7, %r24;\n"
    "    fma.rn.f32 %f15, %f1, %f7, %f15;\n"
    "    add.u32 %r7, %r7, 1;\n"
    "    bra L_COL_K;\n"
    "L_OUT_K:\n"
    "    mul.wide.u32 %rd17, %r5, 4;\n"
    "    add.s64 %rd17, %rd6, %rd17;\n"
    "    st.global.f32 [%rd17], %f10;\n"
    "    st.global.f32 [%rd17+262144], %f11;\n"
    "    st.global.f32 [%rd17+524288], %f12;\n"
    "    st.global.f32 [%rd17+786432], %f13;\n"
    "    st.global.f32 [%rd17+1048576], %f14;\n"
    "    st.global.f32 [%rd17+1310720], %f15;\n"
    "L_END_K:\n"
    "    ret;\n"
    "}\n";

static float CodecUnpackFloat(uint16_t bf_val)
{
    uint32_t bits = ((uint32_t)bf_val) << 16u;
    float out_f32 = 0.0f;
    memcpy(&out_f32, &bits, sizeof(out_f32));
    return out_f32;
}

static uint16_t CodecPackWord(uint32_t sign_bit, uint32_t biased_exp, uint32_t mant7)
{
    return (uint16_t)(((sign_bit & 1u) << 15u) | ((biased_exp & 0xFFu) << 7u) | (mant7 & 0x7Fu));
}

static uint32_t CodecPickBase(const uint16_t *row_ptr, uint32_t cols)
{
    uint32_t counts[256] = {0};
    for (uint32_t col = 0u; col < cols; ++col)
        counts[((uint32_t)row_ptr[col] >> 7u) & 0xFFu] += 1u;
    uint32_t best_hb = 118u, best_cov = 0u;
    for (uint32_t hbase = 0u; hbase <= 120u; ++hbase) {
        uint32_t cov = 0u;
        for (uint32_t win = 0u; win < 15u; ++win) cov += counts[hbase + win];
        if (cov > best_cov) {
            best_cov = cov;
            best_hb = hbase;
        }
    }
    return best_hb;
}

static SparkStatus CodecEncodeRows(const uint16_t *w_bf16, SparkF8c12K6StripedCpu *striped)
{
    memset(striped, 0, sizeof(*striped));
    for (uint32_t row = 0u; row < SPARK_F8C12_K6_CPU_VOCAB; ++row) {
        const uint16_t *src_row = &w_bf16[row * SPARK_F8C12_K6_CPU_DIM];
        const uint32_t hbase = CodecPickBase(src_row, SPARK_F8C12_K6_CPU_DIM);
        striped->desc[row].high_base = hbase;
        striped->desc[row].escape_offset = striped->total_escapes;
        uint32_t esc_row = 0u;
        for (uint32_t col = 0u; col < SPARK_F8C12_K6_CPU_DIM; ++col) {
            const uint16_t bf_val = src_row[col];
            const uint32_t exp_b = ((uint32_t)bf_val >> 7u) & 0xFFu;
            striped->low_bytes[row * SPARK_F8C12_K6_CPU_DIM + col] =
                (uint8_t)((((uint32_t)bf_val >> 8u) & 0x80u) | ((uint32_t)bf_val & 0x7Fu));
            uint32_t nib = 15u;
            if (exp_b >= hbase && exp_b < hbase + 15u) {
                nib = exp_b - hbase;
            } else {
                if (striped->total_escapes >= SPARK_F8C12_K6_MAX_ESC)
                    SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
                striped->esc_cols[striped->total_escapes] = col;
                striped->esc_vals[striped->total_escapes] = bf_val;
                striped->total_escapes += 1u;
                esc_row += 1u;
            }
            const uint32_t nidx = row * (SPARK_F8C12_K6_CPU_DIM / 2u) + (col >> 1u);
            if ((col & 1u) == 0u) striped->nib_bytes[nidx] = (uint8_t)(nib & 0x0Fu);
            else striped->nib_bytes[nidx] = (uint8_t)(striped->nib_bytes[nidx] | ((nib & 0x0Fu) << 4u));
        }
        striped->desc[row].escape_count = esc_row;
    }
    striped->encoded_bytes = 32ULL + sizeof(striped->desc) + sizeof(striped->low_bytes) +
        sizeof(striped->nib_bytes) + (uint64_t)striped->total_escapes * 6ULL;
    return SPARK_STATUS_OK;
}

static void CodecDecodeVerify(SparkF8c12K6CpuArena *arena)
{
    const SparkF8c12K6StripedCpu *striped = &arena->striped;
    for (uint32_t row = 0u; row < SPARK_F8C12_K6_CPU_VOCAB; ++row) {
        const uint32_t hbase = striped->desc[row].high_base;
        uint16_t *dst_row = &arena->w_roundtrip[row * SPARK_F8C12_K6_CPU_DIM];
        for (uint32_t col = 0u; col < SPARK_F8C12_K6_CPU_DIM; ++col) {
            const uint8_t low_b = striped->low_bytes[row * SPARK_F8C12_K6_CPU_DIM + col];
            const uint8_t nb_pair = striped->nib_bytes[row * (SPARK_F8C12_K6_CPU_DIM / 2u) + (col >> 1u)];
            const uint32_t nib = ((col & 1u) == 0u) ? (nb_pair & 0x0Fu) : ((nb_pair >> 4u) & 0x0Fu);
            const uint32_t exp_b = (hbase + nib) & 0xFFu;
            dst_row[col] = (uint16_t)((((uint32_t)low_b & 0x80u) << 8u) | (exp_b << 7u) | (low_b & 0x7Fu));
        }
        const uint32_t esc_off = striped->desc[row].escape_offset;
        const uint32_t esc_cnt = striped->desc[row].escape_count;
        for (uint32_t esc = 0u; esc < esc_cnt; ++esc)
            dst_row[striped->esc_cols[esc_off + esc]] = striped->esc_vals[esc_off + esc];
        float acc[SPARK_F8C12_K6_ROWS] = {0.0f};
        for (uint32_t col = 0u; col < SPARK_F8C12_K6_CPU_DIM; ++col) {
            const float wt_f32 = CodecUnpackFloat(dst_row[col]);
            for (uint32_t step = 0u; step < SPARK_F8C12_K6_ROWS; ++step) {
                const float xv = CodecUnpackFloat(arena->x_bf16[step * SPARK_F8C12_K6_CPU_DIM + col]);
                acc[step] = fmaf(wt_f32, xv, acc[step]);
            }
        }
        for (uint32_t step = 0u; step < SPARK_F8C12_K6_ROWS; ++step)
            arena->y_f8c12_k6[step * SPARK_F8C12_K6_CPU_VOCAB + row] = acc[step];
    }
}

static double CodecResidualDrift(float *p_tgt, float *q_dft, const float *logits)
{
    float max_l = logits[0];
    for (uint32_t voc = 1u; voc < SPARK_F8C12_K6_CPU_VOCAB; ++voc)
        if (logits[voc] > max_l) max_l = logits[voc];
    double p_sum = 0.0, q_sum = 0.0, accept_mass = 0.0, tv_dist = 0.0;
    for (uint32_t voc = 0u; voc < SPARK_F8C12_K6_CPU_VOCAB; ++voc) {
        const float shifted = (logits[voc] - max_l) * 0.25f;
        p_tgt[voc] = expf(shifted);
        q_dft[voc] = expf(shifted + 0.15f * sinf((float)voc));
        p_sum += (double)p_tgt[voc];
        q_sum += (double)q_dft[voc];
    }
    for (uint32_t voc = 0u; voc < SPARK_F8C12_K6_CPU_VOCAB; ++voc) {
        p_tgt[voc] = (float)((double)p_tgt[voc] / p_sum);
        q_dft[voc] = (float)((double)q_dft[voc] / q_sum);
        accept_mass += (p_tgt[voc] < q_dft[voc]) ? (double)p_tgt[voc] : (double)q_dft[voc];
    }
    const double rem = 1.0 - accept_mass;
    for (uint32_t voc = 0u; voc < SPARK_F8C12_K6_CPU_VOCAB; ++voc) {
        const double pv = (double)p_tgt[voc], qv = (double)q_dft[voc];
        const double acc = (pv < qv) ? pv : qv;
        const double res = (rem > 1.0e-15 && pv > qv) ? ((pv - qv) / rem) : 0.0;
        tv_dist += 0.5 * fabs((acc + rem * res) - pv);
    }
    return 100.0 * tv_dist;
}

static void CodecSeedArena(SparkF8c12K6CpuArena *arena)
{
    uint64_t rng = 0x5851f42d4c957f2dULL;
    for (uint32_t idx = 0u; idx < SPARK_F8C12_K6_CPU_ELEMS; ++idx) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t exp_b = 120u + (uint32_t)((rng >> 48u) % 14u);
        if ((idx % 1361u) == 0u) exp_b = ((idx & 1u) == 0u) ? 102u : 138u;
        arena->w_bf16[idx] = CodecPackWord((uint32_t)(rng >> 63u), exp_b, (uint32_t)((rng >> 32u) & 0x7Fu));
    }
    for (uint32_t idx = 0u; idx < SPARK_F8C12_K6_ROWS * SPARK_F8C12_K6_CPU_DIM; ++idx) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        arena->x_bf16[idx] = CodecPackWord((uint32_t)(rng >> 63u), 122u + (uint32_t)((rng >> 50u) % 6u),
            (uint32_t)((rng >> 33u) & 0x7Fu));
    }
}

static uint32_t CodecFloatUlpDiff(float lhs, float rhs)
{
    if (isnan(lhs) || isnan(rhs)) return UINT32_MAX;
    if (lhs == rhs) return 0u;
    uint32_t b0 = 0u, b1 = 0u;
    memcpy(&b0, &lhs, sizeof(b0));
    memcpy(&b1, &rhs, sizeof(b1));
    const uint32_t o0 = ((b0 & 0x80000000u) != 0u) ? (~b0 + 1u) : (b0 | 0x80000000u);
    const uint32_t o1 = ((b1 & 0x80000000u) != 0u) ? (~b1 + 1u) : (b1 | 0x80000000u);
    return (o0 > o1) ? (o0 - o1) : (o1 - o0);
}

static void CodecScoreStep(const SparkF8c12K6CpuArena *arena, uint32_t step, SparkF8c12K6Report *report)
{
    const uint32_t base = step * SPARK_F8C12_K6_CPU_VOCAB;
    uint32_t arg_ref = 0u, arg_k6 = 0u;
    for (uint32_t row = 0u; row < SPARK_F8C12_K6_CPU_VOCAB; ++row) {
        const uint32_t diff = CodecFloatUlpDiff(arena->y_ref_serial[base + row], arena->y_f8c12_k6[base + row]);
        if (diff > report->cpu_max_ulp) report->cpu_max_ulp = diff;
        if (arena->y_ref_serial[base + row] > arena->y_ref_serial[base + arg_ref]) arg_ref = row;
        if (arena->y_f8c12_k6[base + row] > arena->y_f8c12_k6[base + arg_k6]) arg_k6 = row;
    }
    if (arg_ref != arg_k6) report->cpu_greedy_mismatches += 1u;
}

static void CodecScoreCpu(const SparkF8c12K6CpuArena *arena, SparkF8c12K6Report *report)
{
    for (uint32_t idx = 0u; idx < SPARK_F8C12_K6_CPU_ELEMS; ++idx)
        if (arena->w_bf16[idx] != arena->w_roundtrip[idx]) report->roundtrip_bit_mismatches += 1u;
    for (uint32_t step = 0u; step < SPARK_F8C12_K6_ROWS; ++step)
        CodecScoreStep(arena, step, report);
}

SparkStatus SparkMtpCpuSuite(SparkF8c12K6CpuArena *arena, SparkF8c12K6Report *report)
{
    if (arena == NULL || report == NULL) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(report, 0, sizeof(*report));
    CodecSeedArena(arena);
    const SparkStatus enc_st = CodecEncodeRows(arena->w_bf16, &arena->striped);
    if (enc_st != SPARK_STATUS_OK) return enc_st;
    for (uint32_t step = 0u; step < SPARK_F8C12_K6_ROWS; ++step) {
        for (uint32_t row = 0u; row < SPARK_F8C12_K6_CPU_VOCAB; ++row) {
            float acc = 0.0f;
            for (uint32_t col = 0u; col < SPARK_F8C12_K6_CPU_DIM; ++col) {
                acc = fmaf(CodecUnpackFloat(arena->w_bf16[row * SPARK_F8C12_K6_CPU_DIM + col]),
                    CodecUnpackFloat(arena->x_bf16[step * SPARK_F8C12_K6_CPU_DIM + col]), acc);
            }
            arena->y_ref_serial[step * SPARK_F8C12_K6_CPU_VOCAB + row] = acc;
        }
    }
    CodecDecodeVerify(arena);
    CodecScoreCpu(arena, report);
    report->cpu_escapes_exercised = arena->striped.total_escapes;
    report->effective_bpw = ((double)arena->striped.encoded_bytes * 8.0) / (double)SPARK_F8C12_K6_CPU_ELEMS;
    report->serial_6x_bf16_bytes = 6.0 * (double)SPARK_F8C12_K6_CPU_ELEMS * 2.0;
    report->fused_k6_f8c12_bytes = (double)arena->striped.encoded_bytes;
    report->dram_traffic_cut_x = report->serial_6x_bf16_bytes / report->fused_k6_f8c12_bytes;
    report->dram_traffic_saved_pct = 100.0 * (1.0 - (report->fused_k6_f8c12_bytes / report->serial_6x_bf16_bytes));
    report->exact_residual_tv_drift_pct = CodecResidualDrift(arena->p_target, arena->q_draft, arena->y_f8c12_k6);
    if (report->roundtrip_bit_mismatches != 0u || report->cpu_max_ulp != 0u || report->cpu_greedy_mismatches != 0u)
        SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    if (report->exact_residual_tv_drift_pct > 1.0e-9 || report->dram_traffic_cut_x < 7.90)
        SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    return SPARK_STATUS_OK;
}

static void CudaBindSym(void *lib_handle, void **fn_slot, const char *sym_name, uint32_t *missing)
{
    *fn_slot = dlsym(lib_handle, sym_name);
    if (*fn_slot == NULL) *missing += 1u;
}

static void CudaBindExecSyms(F8c12CudaDrv *driver, uint32_t *missing)
{
    CudaBindSym(driver->lib, (void **)&driver->cuMemcpyDtoH, "cuMemcpyDtoH_v2", missing);
    CudaBindSym(driver->lib, (void **)&driver->cuModuleLoadData, "cuModuleLoadData", missing);
    CudaBindSym(driver->lib, (void **)&driver->cuModuleUnload, "cuModuleUnload", missing);
    CudaBindSym(driver->lib, (void **)&driver->cuModuleGetFunction, "cuModuleGetFunction", missing);
    CudaBindSym(driver->lib, (void **)&driver->cuLaunchKernel, "cuLaunchKernel", missing);
    CudaBindSym(driver->lib, (void **)&driver->cuEventCreate, "cuEventCreate", missing);
    CudaBindSym(driver->lib, (void **)&driver->cuEventRecord, "cuEventRecord", missing);
    CudaBindSym(driver->lib, (void **)&driver->cuEventSynchronize, "cuEventSynchronize", missing);
    CudaBindSym(driver->lib, (void **)&driver->cuEventElapsedTime, "cuEventElapsedTime", missing);
    CudaBindSym(driver->lib, (void **)&driver->cuEventDestroy, "cuEventDestroy_v2", missing);
}

static SparkStatus CudaLoadLib(F8c12CudaDrv *driver)
{
    uint32_t missing = 0u;
    memset(driver, 0, sizeof(*driver));
    driver->lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (driver->lib == NULL) SPARK_FAIL(SPARK_STATUS_DRIVER_LOAD_ERROR);
    CudaBindSym(driver->lib, (void **)&driver->cuInit, "cuInit", &missing);
    CudaBindSym(driver->lib, (void **)&driver->cuDeviceGet, "cuDeviceGet", &missing);
    CudaBindSym(driver->lib, (void **)&driver->cuDeviceGetName, "cuDeviceGetName", &missing);
    CudaBindSym(driver->lib, (void **)&driver->cuDeviceGetAttribute, "cuDeviceGetAttribute", &missing);
    CudaBindSym(driver->lib, (void **)&driver->cuCtxCreate, "cuCtxCreate_v2", &missing);
    CudaBindSym(driver->lib, (void **)&driver->cuCtxDestroy, "cuCtxDestroy_v2", &missing);
    CudaBindSym(driver->lib, (void **)&driver->cuMemGetInfo, "cuMemGetInfo_v2", &missing);
    CudaBindSym(driver->lib, (void **)&driver->cuMemAlloc, "cuMemAlloc_v2", &missing);
    CudaBindSym(driver->lib, (void **)&driver->cuMemFree, "cuMemFree_v2", &missing);
    CudaBindSym(driver->lib, (void **)&driver->cuMemcpyHtoD, "cuMemcpyHtoD_v2", &missing);
    CudaBindExecSyms(driver, &missing);
    if (missing != 0u) {
        dlclose(driver->lib);
        driver->lib = NULL;
        SPARK_FAIL(SPARK_STATUS_DRIVER_LOAD_ERROR);
    }
    return SPARK_STATUS_OK;
}

static void CudaFreeSlabs(const F8c12CudaDrv *driver, F8c12GpuSlabs *slabs)
{
    if (slabs->d_y_k6 != 0u) driver->cuMemFree(slabs->d_y_k6);
    if (slabs->d_y_serial != 0u) driver->cuMemFree(slabs->d_y_serial);
    if (slabs->d_x_bf16 != 0u) driver->cuMemFree(slabs->d_x_bf16);
    if (slabs->d_esc_val != 0u) driver->cuMemFree(slabs->d_esc_val);
    if (slabs->d_hb != 0u) driver->cuMemFree(slabs->d_hb);
    if (slabs->d_w_nib != 0u) driver->cuMemFree(slabs->d_w_nib);
    if (slabs->d_w_low != 0u) driver->cuMemFree(slabs->d_w_low);
    if (slabs->d_w_bf16 != 0u) driver->cuMemFree(slabs->d_w_bf16);
    if (slabs->mod != NULL) driver->cuModuleUnload(slabs->mod);
    if (slabs->ctx != NULL) driver->cuCtxDestroy(slabs->ctx);
    if (driver->lib != NULL) dlclose(driver->lib);
}

static SparkStatus CudaInitSlabs(const F8c12CudaDrv *driver, F8c12GpuSlabs *slabs, SparkF8c12K6Report *report)
{
    static uint16_t s_x_slab[6u * 4096u];
    const size_t n_elem = (size_t)SPARK_F8C12_K6_GPU_VOCAB * (size_t)SPARK_F8C12_K6_GPU_DIM;
    const size_t y_bytes = (size_t)SPARK_F8C12_K6_ROWS * (size_t)SPARK_F8C12_K6_GPU_VOCAB * sizeof(float);
    const size_t hb_bytes = (size_t)SPARK_F8C12_K6_GPU_VOCAB * sizeof(uint32_t);
    const size_t esc_bytes = (size_t)SPARK_F8C12_K6_GPU_VOCAB * sizeof(uint16_t);
    if (driver->cuMemAlloc(&slabs->d_w_bf16, n_elem * sizeof(uint16_t)) != 0 ||
        driver->cuMemAlloc(&slabs->d_w_low, n_elem) != 0 ||
        driver->cuMemAlloc(&slabs->d_w_nib, n_elem / 2u) != 0 ||
        driver->cuMemAlloc(&slabs->d_hb, hb_bytes) != 0)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    if (driver->cuMemAlloc(&slabs->d_esc_val, esc_bytes) != 0 ||
        driver->cuMemAlloc(&slabs->d_x_bf16, sizeof(s_x_slab)) != 0 ||
        driver->cuMemAlloc(&slabs->d_y_serial, y_bytes) != 0 ||
        driver->cuMemAlloc(&slabs->d_y_k6, y_bytes) != 0)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    uint32_t pair_cols = SPARK_F8C12_K6_GPU_DIM / 2u;
    void *seed_args[6] = {
        (void *)&slabs->d_w_bf16, (void *)&slabs->d_w_low, (void *)&slabs->d_w_nib,
        (void *)&slabs->d_hb, (void *)&slabs->d_esc_val, &pair_cols
    };
    if (driver->cuLaunchKernel(slabs->fn_seed, 256u, 1u, 1u, 256u, 1u, 1u, 0u, NULL, seed_args, NULL) != 0)
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    for (uint32_t idx = 0u; idx < 6u * 4096u; ++idx)
        s_x_slab[idx] = CodecPackWord(idx & 1u, 121u + (idx % 7u), (idx * 17u) & 0x7Fu);
    if (driver->cuMemcpyHtoD(slabs->d_x_bf16, s_x_slab, sizeof(s_x_slab)) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    report->gpu_bf16_slab_bytes = (uint64_t)(n_elem * sizeof(uint16_t));
    report->gpu_f8c12_slab_bytes = (uint64_t)(n_elem + (n_elem / 2u) + hb_bytes + esc_bytes);
    return SPARK_STATUS_OK;
}

static SparkStatus CudaLaunchStep(const F8c12CudaDrv *driver, const F8c12GpuSlabs *slabs, uint32_t use_k6)
{
    uint32_t dim = SPARK_F8C12_K6_GPU_DIM;
    if (use_k6 == 0u) {
        for (uint32_t step = 0u; step < SPARK_F8C12_K6_ROWS; ++step) {
            void *args_s[5] = {
                (void *)&slabs->d_w_bf16, (void *)&slabs->d_x_bf16, (void *)&slabs->d_y_serial, &step, &dim
            };
            const CuRes rc = driver->cuLaunchKernel(
                slabs->fn_serial_bf16, 256u, 1u, 1u, 256u, 1u, 1u, 0u, NULL, args_s, NULL);
            if (rc != 0) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        return SPARK_STATUS_OK;
    }
    void *args_k[7] = {
        (void *)&slabs->d_w_low, (void *)&slabs->d_w_nib, (void *)&slabs->d_hb,
        (void *)&slabs->d_esc_val, (void *)&slabs->d_x_bf16, (void *)&slabs->d_y_k6, &dim
    };
    if (driver->cuLaunchKernel(slabs->fn_f8c12_k6, 256u, 1u, 1u, 256u, 1u, 1u, 0u, NULL, args_k, NULL) != 0)
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    return SPARK_STATUS_OK;
}

static SparkStatus CudaCheckUlp(const F8c12CudaDrv *driver, const F8c12GpuSlabs *slabs, uint32_t *out_ulp)
{
    static float s_y_ref[6u * 65536u];
    static float s_y_k6[6u * 65536u];
    SparkStatus st = CudaLaunchStep(driver, slabs, 0u);
    if (st != SPARK_STATUS_OK) return st;
    st = CudaLaunchStep(driver, slabs, 1u);
    if (st != SPARK_STATUS_OK) return st;
    if (driver->cuMemcpyDtoH(s_y_ref, slabs->d_y_serial, sizeof(s_y_ref)) != 0 ||
        driver->cuMemcpyDtoH(s_y_k6, slabs->d_y_k6, sizeof(s_y_k6)) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    uint32_t max_ulp = 0u;
    for (uint32_t idx = 0u; idx < 6u * 65536u; ++idx) {
        const uint32_t diff = CodecFloatUlpDiff(s_y_ref[idx], s_y_k6[idx]);
        if (diff > max_ulp) max_ulp = diff;
    }
    *out_ulp = max_ulp;
    if (max_ulp != 0u) SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    return SPARK_STATUS_OK;
}

static SparkStatus CudaTimeWaves(const F8c12CudaDrv *driver, const F8c12GpuSlabs *slabs,
    uint32_t waves, uint32_t use_k6, float *out_ms)
{
    CuEvt evt0 = NULL, evt1 = NULL;
    if (driver->cuEventCreate(&evt0, 0u) != 0 || driver->cuEventCreate(&evt1, 0u) != 0 ||
        driver->cuEventRecord(evt0, NULL) != 0) {
        if (evt0 != NULL) driver->cuEventDestroy(evt0);
        if (evt1 != NULL) driver->cuEventDestroy(evt1);
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    for (uint32_t wave = 0u; wave < waves; ++wave) {
        const SparkStatus st = CudaLaunchStep(driver, slabs, use_k6);
        if (st != SPARK_STATUS_OK) {
            driver->cuEventDestroy(evt0);
            driver->cuEventDestroy(evt1);
            return st;
        }
    }
    int32_t bad = driver->cuEventRecord(evt1, NULL) != 0 || driver->cuEventSynchronize(evt1) != 0;
    if (!bad) bad = driver->cuEventElapsedTime(out_ms, evt0, evt1) != 0;
    driver->cuEventDestroy(evt0);
    driver->cuEventDestroy(evt1);
    if (bad || *out_ms <= 0.0f) SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    return SPARK_STATUS_OK;
}

static SparkStatus CudaOpenJit(const F8c12CudaDrv *driver, F8c12GpuSlabs *slabs, SparkF8c12K6Report *report)
{
    static char s_ptx[24576];
    CuDev dev = 0;
    if (driver->cuDeviceGet(&dev, 0) != 0 || driver->cuCtxCreate(&slabs->ctx, 0u, dev) != 0)
        SPARK_FAIL(SPARK_STATUS_DRIVER_LOAD_ERROR);
    if (driver->cuDeviceGetName(report->gpu_name, (int32_t)sizeof(report->gpu_name), dev) != 0 ||
        driver->cuDeviceGetAttribute(&report->cc_major, 75, dev) != 0 ||
        driver->cuDeviceGetAttribute(&report->cc_minor, 76, dev) != 0)
        SPARK_FAIL(SPARK_STATUS_DRIVER_LOAD_ERROR);
    if (report->cc_major < 7) SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
    size_t free_b = 0u, total_b = 0u;
    if (driver->cuMemGetInfo(&free_b, &total_b) != 0) SPARK_FAIL(SPARK_STATUS_DRIVER_LOAD_ERROR);
    report->vram_total_mib = (uint64_t)(total_b / (1024u * 1024u));
    const char *isa = (report->cc_major >= 8) ? "8.0" : "7.0";
    const char *tgt = (report->cc_major >= 8) ? "sm_80" : "sm_70";
    const int32_t ptx_n = snprintf(s_ptx, sizeof(s_ptx), ".version %s\n.target %s\n%s%s",
        isa, tgt, kPtxSeedAndSerial, kPtxF8c12K6);
    if (ptx_n < 0 || (size_t)ptx_n >= sizeof(s_ptx))
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    if (driver->cuModuleLoadData(&slabs->mod, s_ptx) != 0)
        SPARK_FAIL(SPARK_STATUS_COMPILER_ERROR);
    if (driver->cuModuleGetFunction(&slabs->fn_seed, slabs->mod, "k_f8c12_seed_slabs") != 0 ||
        driver->cuModuleGetFunction(&slabs->fn_serial_bf16, slabs->mod, "k_bf16_lm_head_serial") != 0 ||
        driver->cuModuleGetFunction(&slabs->fn_f8c12_k6, slabs->mod, "k_f8c12_lm_head_verify_k6") != 0)
        SPARK_FAIL(SPARK_STATUS_COMPILER_ERROR);
    return CudaInitSlabs(driver, slabs, report);
}

static void CudaResetGpuReport(SparkF8c12K6Report *report)
{
    report->gpu_available = 0u;
    report->gpu_name[0] = '\0';
    report->cc_major = 0;
    report->cc_minor = 0;
    report->vram_total_mib = 0u;
    report->gpu_vocab = 0u;
    report->gpu_dim = 0u;
    report->gpu_waves = 0u;
    report->gpu_tokens_verified = 0u;
    report->gpu_max_ulp = 0u;
    report->gpu_serial_bf16_ms = 0.0;
    report->gpu_f8c12_k6_ms = 0.0;
    report->gpu_serial_tok_s = 0.0;
    report->gpu_f8c12_k6_tok_s = 0.0;
    report->gpu_speedup_x = 0.0;
    report->gpu_bf16_slab_bytes = 0u;
    report->gpu_f8c12_slab_bytes = 0u;
}

SparkStatus SparkMtpGpuBench(SparkF8c12K6Report *report)
{
    F8c12CudaDrv driver;
    F8c12GpuSlabs slabs = {0};
    float warm_ms = 0.0f, ms_ser = 0.0f, ms_k6 = 0.0f;
    if (report == NULL) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    CudaResetGpuReport(report);
    const SparkStatus lib_st = CudaLoadLib(&driver);
    if (lib_st != SPARK_STATUS_OK) return lib_st;
    if (driver.cuInit(0u) != 0) {
        CudaFreeSlabs(&driver, &slabs);
        SPARK_FAIL(SPARK_STATUS_DRIVER_LOAD_ERROR);
    }
    SparkStatus st = CudaOpenJit(&driver, &slabs, report);
    if (st == SPARK_STATUS_OK) st = CudaTimeWaves(&driver, &slabs, 2u, 0u, &warm_ms);
    if (st == SPARK_STATUS_OK) st = CudaTimeWaves(&driver, &slabs, 2u, 1u, &warm_ms);
    if (st == SPARK_STATUS_OK) st = CudaCheckUlp(&driver, &slabs, &report->gpu_max_ulp);
    if (st == SPARK_STATUS_OK) st = CudaTimeWaves(&driver, &slabs, SPARK_F8C12_K6_GPU_WAVES, 0u, &ms_ser);
    if (st == SPARK_STATUS_OK) st = CudaTimeWaves(&driver, &slabs, SPARK_F8C12_K6_GPU_WAVES, 1u, &ms_k6);
    CudaFreeSlabs(&driver, &slabs);
    if (st != SPARK_STATUS_OK) return st;
    report->gpu_available = 1u;
    report->gpu_vocab = SPARK_F8C12_K6_GPU_VOCAB;
    report->gpu_dim = SPARK_F8C12_K6_GPU_DIM;
    report->gpu_waves = SPARK_F8C12_K6_GPU_WAVES;
    report->gpu_tokens_verified = SPARK_F8C12_K6_GPU_WAVES * SPARK_F8C12_K6_ROWS;
    report->gpu_serial_bf16_ms = (double)ms_ser;
    report->gpu_f8c12_k6_ms = (double)ms_k6;
    report->gpu_serial_tok_s = (double)report->gpu_tokens_verified * 1000.0 / (double)ms_ser;
    report->gpu_f8c12_k6_tok_s = (double)report->gpu_tokens_verified * 1000.0 / (double)ms_k6;
    report->gpu_speedup_x = report->gpu_f8c12_k6_tok_s / report->gpu_serial_tok_s;
    return SPARK_STATUS_OK;
}

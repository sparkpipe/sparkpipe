#ifndef SPARKPIPE_SPARK_F8C12_K6_VERIFY_H
#define SPARKPIPE_SPARK_F8C12_K6_VERIFY_H

#include "sparkpipe/spark_status.h"
#include "sparkpipe/spark_error_site.h"

#include <stddef.h>
#include <stdint.h>

#define SPARK_F8C12_K6_ROWS 6u
#define SPARK_F8C12_K6_CPU_VOCAB 64u
#define SPARK_F8C12_K6_CPU_DIM 4096u
#define SPARK_F8C12_K6_CPU_ELEMS (SPARK_F8C12_K6_CPU_VOCAB * SPARK_F8C12_K6_CPU_DIM)
#define SPARK_F8C12_K6_MAX_ESC 2048u

#define SPARK_F8C12_K6_GPU_VOCAB 65536u
#define SPARK_F8C12_K6_GPU_DIM 4096u
#define SPARK_F8C12_K6_GPU_WAVES 16u

typedef struct {
    uint32_t high_base;
    uint32_t escape_offset;
    uint32_t escape_count;
    uint32_t reserved;
} SparkF8c12K6RowMeta;

typedef struct {
    SparkF8c12K6RowMeta desc[SPARK_F8C12_K6_CPU_VOCAB];
    uint8_t low_bytes[SPARK_F8C12_K6_CPU_ELEMS];
    uint8_t nib_bytes[SPARK_F8C12_K6_CPU_ELEMS / 2u];
    uint32_t esc_cols[SPARK_F8C12_K6_MAX_ESC];
    uint16_t esc_vals[SPARK_F8C12_K6_MAX_ESC];
    uint32_t total_escapes;
    uint64_t encoded_bytes;
} SparkF8c12K6StripedCpu;

typedef struct {
    uint16_t w_bf16[SPARK_F8C12_K6_CPU_ELEMS];
    uint16_t w_roundtrip[SPARK_F8C12_K6_CPU_ELEMS];
    uint16_t x_bf16[SPARK_F8C12_K6_ROWS * SPARK_F8C12_K6_CPU_DIM];
    float y_ref_serial[SPARK_F8C12_K6_ROWS * SPARK_F8C12_K6_CPU_VOCAB];
    float y_f8c12_k6[SPARK_F8C12_K6_ROWS * SPARK_F8C12_K6_CPU_VOCAB];
    float p_target[SPARK_F8C12_K6_CPU_VOCAB];
    float q_draft[SPARK_F8C12_K6_CPU_VOCAB];
    SparkF8c12K6StripedCpu striped;
} SparkF8c12K6CpuArena;

typedef struct {
    uint32_t roundtrip_bit_mismatches;
    uint32_t cpu_max_ulp;
    uint32_t cpu_greedy_mismatches;
    uint32_t cpu_escapes_exercised;
    double effective_bpw;
    double serial_6x_bf16_bytes;
    double fused_k6_f8c12_bytes;
    double dram_traffic_cut_x;
    double dram_traffic_saved_pct;
    double exact_residual_tv_drift_pct;
    uint32_t gpu_available;
    char gpu_name[128];
    int32_t cc_major;
    int32_t cc_minor;
    uint64_t vram_total_mib;
    uint32_t gpu_vocab;
    uint32_t gpu_dim;
    uint32_t gpu_waves;
    uint32_t gpu_tokens_verified;
    uint32_t gpu_max_ulp;
    double gpu_serial_bf16_ms;
    double gpu_f8c12_k6_ms;
    double gpu_serial_tok_s;
    double gpu_f8c12_k6_tok_s;
    double gpu_speedup_x;
    uint64_t gpu_bf16_slab_bytes;
    uint64_t gpu_f8c12_slab_bytes;
} SparkF8c12K6Report;

SparkStatus SparkMtpCpuSuite(SparkF8c12K6CpuArena *arena, SparkF8c12K6Report *report);
SparkStatus SparkMtpGpuBench(SparkF8c12K6Report *report);

#endif

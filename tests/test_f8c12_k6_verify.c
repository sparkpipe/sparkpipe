#include "sparkpipe/spark_f8c12_k6_verify.h"

#include <inttypes.h>
#include <stdio.h>

static SparkF8c12K6CpuArena g_f8c12_k6_arena;

static void PrintMtpJson(const SparkF8c12K6Report *report)
{
    printf("{\n");
    printf("  \"roundtrip_bit_mismatches\": %u,\n", report->roundtrip_bit_mismatches);
    printf("  \"cpu_max_ulp\": %u,\n", report->cpu_max_ulp);
    printf("  \"cpu_greedy_mismatches\": %u,\n", report->cpu_greedy_mismatches);
    printf("  \"cpu_escapes_exercised\": %u,\n", report->cpu_escapes_exercised);
    printf("  \"effective_bpw\": %.4f,\n", report->effective_bpw);
    printf("  \"dram_traffic_cut_x\": %.4f,\n", report->dram_traffic_cut_x);
    printf("  \"dram_traffic_saved_pct\": %.2f,\n", report->dram_traffic_saved_pct);
    printf("  \"exact_residual_tv_drift_pct\": %.8f,\n", report->exact_residual_tv_drift_pct);
    printf("  \"gpu_available\": %u,\n", report->gpu_available);
    printf("  \"gpu_name\": \"%s\",\n", report->gpu_name);
    printf("  \"compute_capability\": \"%d.%d\",\n", report->cc_major, report->cc_minor);
    printf("  \"vram_total_mib\": %" PRIu64 ",\n", report->vram_total_mib);
    printf("  \"gpu_vocab\": %u,\n", report->gpu_vocab);
    printf("  \"gpu_dim\": %u,\n", report->gpu_dim);
    printf("  \"gpu_tokens_verified\": %u,\n", report->gpu_tokens_verified);
    printf("  \"gpu_max_ulp\": %u,\n", report->gpu_max_ulp);
    printf("  \"gpu_serial_bf16_ms\": %.3f,\n", report->gpu_serial_bf16_ms);
    printf("  \"gpu_f8c12_k6_ms\": %.3f,\n", report->gpu_f8c12_k6_ms);
    printf("  \"gpu_serial_tok_s\": %.2f,\n", report->gpu_serial_tok_s);
    printf("  \"gpu_f8c12_k6_tok_s\": %.2f,\n", report->gpu_f8c12_k6_tok_s);
    printf("  \"gpu_speedup_x\": %.3f,\n", report->gpu_speedup_x);
    printf("  \"gpu_bf16_slab_bytes\": %" PRIu64 ",\n", report->gpu_bf16_slab_bytes);
    printf("  \"gpu_f8c12_slab_bytes\": %" PRIu64 "\n", report->gpu_f8c12_slab_bytes);
    printf("}\n");
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;
    SparkF8c12K6Report report;
    if (SparkMtpCpuSuite(NULL, &report) != SPARK_STATUS_INVALID_ARGUMENT ||
        SparkMtpGpuBench(NULL) != SPARK_STATUS_INVALID_ARGUMENT) {
        fprintf(stderr, "FAIL: fail-closed SPARK_FAIL contract broken\n");
        return 1;
    }
    if (SparkMtpCpuSuite(&g_f8c12_k6_arena, &report) != SPARK_STATUS_OK) {
        fprintf(stderr, "FAIL: CPU F8C12 K=6 suite fail-closed\n");
        return 2;
    }
    {
        const SparkStatus gpu_st = SparkMtpGpuBench(&report);
        if (gpu_st != SPARK_STATUS_OK && gpu_st != SPARK_STATUS_DRIVER_LOAD_ERROR) {
            fprintf(stderr, "FAIL: GPU F8C12 K=6 bench fail-closed\n");
            return 3;
        }
    }
    PrintMtpJson(&report);
    return 0;
}

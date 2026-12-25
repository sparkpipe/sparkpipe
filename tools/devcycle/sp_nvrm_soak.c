#define _GNU_SOURCE
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "sparkpipe/spark_device.h"

#define SOAK_MAX_QUEUES 4
#define SOAK_MAX_SLOTS 8
#define SOAK_MAX_THREADS 64
#define SOAK_CPU_ARENA_ELEMS 65536u
#define SOAK_MAX_INIT_ELEMS 67108864ull

static volatile sig_atomic_t g_stop_requested = 0;
static _Alignas(64) double g_cpu_arenas[SOAK_MAX_THREADS][SOAK_CPU_ARENA_ELEMS];
static uint16_t g_host_matrix_a[SOAK_MAX_INIT_ELEMS];
static uint16_t g_host_matrix_b[SOAK_MAX_INIT_ELEMS];

static void handle_stop_signal(int32_t signal_number) {
    (void)signal_number;
    g_stop_requested = 1;
}

static uint64_t monotonic_nanoseconds(void) {
    struct timespec timestamp;
    clock_gettime(CLOCK_MONOTONIC, &timestamp);
    return (uint64_t)timestamp.tv_sec * 1000000000ull + (uint64_t)timestamp.tv_nsec;
}

static int32_t should_stop_burn(uint64_t deadline_ns) {
    if (g_stop_requested) {
        return 1;
    }
    return monotonic_nanoseconds() >= deadline_ns ? 1 : 0;
}

typedef struct CpuBurnWorker {
    int32_t thread_index;
    int32_t core_count;
    uint64_t deadline_ns;
    uint64_t iterations;
    double accumulator_sink;
} CpuBurnWorker;

static void pin_worker_to_core(int32_t thread_index, int32_t core_count) {
#ifdef __linux__
    cpu_set_t cpuset;
    int32_t modulus = core_count > 0 ? core_count : 20;
    CPU_ZERO(&cpuset);
    CPU_SET(thread_index % modulus, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#else
    (void)thread_index;
    (void)core_count;
#endif
}

static void run_cpu_fma_sweep(double *arena, size_t *cursor_io, double *sums_io) {
    size_t cursor = *cursor_io;
    double sum0 = sums_io[0];
    double sum1 = sums_io[1];
    for (int32_t step = 0; step < 32768; step++) {
        double val0 = arena[cursor];
        double val1 = arena[cursor + 1u];
        sum0 = fma(val0, 1.0000003, sum0 * 0.9999999);
        sum1 = fma(val1, 0.9999997, sum1 * 0.9999999);
        arena[cursor] = val0 * 0.9999998 + 0.0000002;
        arena[cursor + 1u] = val1 * 0.9999998 + 0.0000002;
        cursor = (cursor + 4u) & (SOAK_CPU_ARENA_ELEMS - 1u);
    }
    *cursor_io = cursor;
    sums_io[0] = sum0;
    sums_io[1] = sum1;
}

static void *run_cpu_burn_worker(void *argument) {
    CpuBurnWorker *worker = (CpuBurnWorker *)argument;
    double *arena = g_cpu_arenas[worker->thread_index];
    pin_worker_to_core(worker->thread_index, worker->core_count);
    for (size_t idx = 0; idx < SOAK_CPU_ARENA_ELEMS; idx++) {
        size_t seed = (idx + (size_t)worker->thread_index) & 255u;
        arena[idx] = 1.0000001 + (double)seed * 0.0009765625;
    }
    double base = (double)worker->thread_index;
    double sums[2] = {0.1 + base, 0.2 + base};
    size_t cursor = 0;
    uint64_t pass_count = 0;
    while (!should_stop_burn(worker->deadline_ns)) {
        run_cpu_fma_sweep(arena, &cursor, sums);
        pass_count++;
    }
    worker->iterations = pass_count;
    worker->accumulator_sink = sums[0] + sums[1] + arena[0];
    return NULL;
}

static uint16_t float_to_bf16_bits(float value) {
    uint32_t bits = 0u;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

typedef struct DenseBf16GemmParams {
    uint64_t matrix_a;
    uint64_t matrix_b;
    uint64_t matrix_c;
    uint32_t dim_m;
    uint32_t dim_k;
    uint32_t dim_n;
} DenseBf16GemmParams;

typedef struct SoakConfigArgs {
    const char *cubin_path;
    const char *kernel_name;
    double duration_seconds;
    int32_t cpu_threads;
    int32_t queue_count;
    int32_t slot_count;
    uint32_t matrix_dim;
    uint32_t batch_launches;
} SoakConfigArgs;

static int32_t clamp_i32(int32_t value, int32_t lower_bound, int32_t upper_bound) {
    if (value < lower_bound) {
        return lower_bound;
    }
    if (value > upper_bound) {
        return upper_bound;
    }
    return value;
}

static void apply_cli_pair(const char *flag, const char *val, SoakConfigArgs *cfg) {
    if (strcmp(flag, "--cubin") == 0) {
        cfg->cubin_path = val;
        return;
    }
    if (strcmp(flag, "--kernel") == 0) {
        cfg->kernel_name = val;
        return;
    }
    if (strcmp(flag, "--duration") == 0) {
        cfg->duration_seconds = strtod(val, NULL);
        return;
    }
    if (strcmp(flag, "--dim") == 0) {
        cfg->matrix_dim = (uint32_t)strtoul(val, NULL, 10);
        return;
    }
    if (strcmp(flag, "--batch") == 0) {
        cfg->batch_launches = (uint32_t)strtoul(val, NULL, 10);
        return;
    }
    if (strcmp(flag, "--threads") == 0) {
        cfg->cpu_threads = (int32_t)strtol(val, NULL, 10);
        return;
    }
    if (strcmp(flag, "--queues") == 0) {
        cfg->queue_count = (int32_t)strtol(val, NULL, 10);
        return;
    }
    if (strcmp(flag, "--slots") == 0) {
        cfg->slot_count = (int32_t)strtol(val, NULL, 10);
    }
}

static void parse_soak_cli(int32_t argc, char **argv, SoakConfigArgs *cfg) {
    cfg->cubin_path = "/tmp/soak_mma_gemm.cubin";
    cfg->kernel_name = "std_gemm_bf16_128x128";
    cfg->duration_seconds = 10.0;
    cfg->cpu_threads = 20;
    cfg->queue_count = 2;
    cfg->slot_count = 4;
    cfg->matrix_dim = 4096u;
    cfg->batch_launches = 32u;
    for (int32_t idx = 1; idx + 1 < argc; idx += 2) {
        apply_cli_pair(argv[idx], argv[idx + 1], cfg);
    }
    cfg->cpu_threads = clamp_i32(cfg->cpu_threads, 0, SOAK_MAX_THREADS);
    cfg->queue_count = clamp_i32(cfg->queue_count, 1, SOAK_MAX_QUEUES);
    cfg->slot_count = clamp_i32(cfg->slot_count, 1, SOAK_MAX_SLOTS);
    if (cfg->matrix_dim < 128u) {
        cfg->matrix_dim = 128u;
    }
    if (cfg->matrix_dim > 8192u) {
        cfg->matrix_dim = 8192u;
    }
    cfg->matrix_dim = (cfg->matrix_dim / 128u) * 128u;
    if (cfg->batch_launches < 1u) {
        cfg->batch_launches = 1u;
    }
}

typedef struct SoakRuntime {
    SoakConfigArgs cfg;
    const char *active_kernel_name;
    int32_t kernel_kind;
    int32_t actual_slots;
    uint32_t param_bytes;
    uint64_t matrix_bytes;
    uint64_t start_ns;
    uint64_t deadline_ns;
    uint64_t generation;
    uint64_t total_launches;
    int32_t gpu_error;
    int32_t in_flight[SOAK_MAX_QUEUES];
    SparkDeviceLibrary *library;
    SparkDeviceKernel *kernel;
    SparkDeviceQueue *queues[SOAK_MAX_QUEUES];
    SparkDeviceBuffer buf_a[SOAK_MAX_SLOTS];
    SparkDeviceBuffer buf_b[SOAK_MAX_SLOTS];
    SparkDeviceBuffer buf_c[SOAK_MAX_SLOTS];
} SoakRuntime;

static int32_t upload_device_matrix(
    SparkDeviceBuffer *device_buf,
    const void *host_src,
    uint64_t byte_count,
    const char *owner
) {
    SparkDeviceBuffer staging;
    SparkDeviceRange dst_range;
    SparkDeviceRange src_range;
    SparkStatus alloc_dev = SparkDeviceAllocate(
        device_buf, SPARK_DEVICE_SPACE_DEVICE_PRIVATE, byte_count, owner
    );
    if (alloc_dev != SPARK_STATUS_OK) {
        return -1;
    }
    SparkStatus alloc_host = SparkDeviceAllocate(
        &staging, SPARK_DEVICE_SPACE_HOST_PAGEABLE, byte_count, owner
    );
    if (alloc_host != SPARK_STATUS_OK) {
        SparkDeviceFree(device_buf);
        return -1;
    }
    memcpy(staging.host, host_src, (size_t)byte_count);
    dst_range.buffer = device_buf;
    dst_range.offset = 0u;
    src_range.buffer = &staging;
    src_range.offset = 0u;
    SparkStatus status = SparkDeviceCopySync(dst_range, src_range, byte_count);
    SparkDeviceFree(&staging);
    if (status == SPARK_STATUS_OK) {
        return 0;
    }
    SparkDeviceFree(device_buf);
    return -1;
}

static uint32_t advance_xorshift32(uint32_t state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void fill_bf16_pair(uint64_t element_count, uint32_t *prng_io) {
    uint32_t prng = *prng_io;
    for (uint64_t idx = 0; idx < element_count; idx++) {
        prng = advance_xorshift32(prng);
        float val_a = ((float)(prng & 0xffffu) / 65535.0f - 0.5f) * 0.5f;
        prng = advance_xorshift32(prng);
        float val_b = ((float)(prng & 0xffffu) / 65535.0f - 0.5f) * 0.5f;
        g_host_matrix_a[idx] = float_to_bf16_bits(val_a);
        g_host_matrix_b[idx] = float_to_bf16_bits(val_b);
    }
    *prng_io = prng;
}

static int32_t allocate_single_slot(SoakRuntime *rt, int32_t slot) {
    if (upload_device_matrix(&rt->buf_a[slot], g_host_matrix_a, rt->matrix_bytes, "soak_a") != 0) {
        return -1;
    }
    if (upload_device_matrix(&rt->buf_b[slot], g_host_matrix_b, rt->matrix_bytes, "soak_b") != 0) {
        SparkDeviceFree(&rt->buf_a[slot]);
        memset(&rt->buf_a[slot], 0, sizeof(rt->buf_a[slot]));
        return -1;
    }
    SparkStatus status_c = SparkDeviceAllocate(
        &rt->buf_c[slot], SPARK_DEVICE_SPACE_DEVICE_PRIVATE, rt->matrix_bytes, "soak_c"
    );
    if (status_c == SPARK_STATUS_OK) {
        return 0;
    }
    SparkDeviceFree(&rt->buf_b[slot]);
    SparkDeviceFree(&rt->buf_a[slot]);
    memset(&rt->buf_b[slot], 0, sizeof(rt->buf_b[slot]));
    memset(&rt->buf_a[slot], 0, sizeof(rt->buf_a[slot]));
    return -1;
}

static int32_t allocate_working_set_slots(SoakRuntime *rt) {
    uint64_t element_count = (uint64_t)rt->cfg.matrix_dim * (uint64_t)rt->cfg.matrix_dim;
    if (element_count > SOAK_MAX_INIT_ELEMS) {
        return 0;
    }
    rt->matrix_bytes = element_count * 2ull;
    uint32_t prng = 0x9e3779b9u;
    int32_t allocated = 0;
    for (int32_t slot = 0; slot < rt->cfg.slot_count; slot++) {
        fill_bf16_pair(element_count, &prng);
        if (allocate_single_slot(rt, slot) != 0) {
            break;
        }
        allocated++;
    }
    return allocated;
}

static void configure_launch_grid(const SoakRuntime *rt, SparkDeviceLaunch *launch) {
    uint32_t dim = rt->cfg.matrix_dim;
    memset(launch, 0, sizeof(*launch));
    launch->groups.y = 1u;
    launch->groups.z = 1u;
    launch->threads.y = 1u;
    launch->threads.z = 1u;
    if (rt->kernel_kind == 2) {
        launch->groups.x = (dim / 128u) * (dim / 128u);
        launch->threads.x = 256u;
        launch->shared_bytes = 98304u;
        return;
    }
    if (rt->kernel_kind == 1) {
        launch->groups.x = (dim / 128u) * (dim / 64u);
        launch->threads.x = 256u;
        return;
    }
    launch->groups.x = dim / 32u;
    launch->groups.y = dim / 32u;
    launch->threads.x = 128u;
}

static int32_t enqueue_overlapped_batch(
    SoakRuntime *rt,
    int32_t queue_idx,
    uint64_t batch_generation
) {
    int32_t stripes = rt->actual_slots / rt->cfg.queue_count;
    if (stripes < 1) {
        stripes = 1;
    }
    SparkDeviceLaunch launch;
    configure_launch_grid(rt, &launch);
    for (uint32_t item = 0; item < rt->cfg.batch_launches; item++) {
        uint64_t stripe_idx = (batch_generation + item) % (uint64_t)stripes;
        int32_t slot = (queue_idx + rt->cfg.queue_count * (int32_t)stripe_idx) % rt->actual_slots;
        DenseBf16GemmParams params = {
            rt->buf_a[slot].device,
            rt->buf_b[slot].device,
            rt->buf_c[slot].device,
            rt->cfg.matrix_dim,
            rt->cfg.matrix_dim,
            rt->cfg.matrix_dim,
        };
        launch.constants = &params;
        launch.constant_bytes = rt->param_bytes;
        launch.dependent = 0u;
        if (SparkDeviceKernelLaunch(rt->queues[queue_idx], rt->kernel, &launch) != SPARK_STATUS_OK) {
            return -1;
        }
    }
    return 0;
}

static int32_t select_soak_kernel(SoakRuntime *rt) {
    const char *candidates[3] = {
        rt->cfg.kernel_name,
        "qwen_bf16_dense_mma_128x64",
        "mma_bf16_gemm_bf16",
    };
    for (int32_t idx = 0; idx < 3; idx++) {
        if (SparkDeviceKernelCreate(&rt->kernel, rt->library, candidates[idx]) == SPARK_STATUS_OK) {
            rt->active_kernel_name = candidates[idx];
            if (strcmp(candidates[idx], "std_gemm_bf16_128x128") == 0) {
                rt->kernel_kind = 2;
            } else if (strcmp(candidates[idx], "qwen_bf16_dense_mma_128x64") == 0) {
                rt->kernel_kind = 1;
            }
            return 0;
        }
    }
    return -1;
}

static int32_t initialize_gpu_runtime(SoakRuntime *rt) {
    SparkDeviceConfiguration dev_cfg = {0u, 0u};
    SparkDeviceKernelInfo kernel_info;
    if (SparkDeviceInitialize(&dev_cfg) != SPARK_STATUS_OK) {
        return -1;
    }
    if (SparkDeviceLibraryLoad(&rt->library, rt->cfg.cubin_path, "nvrm_soak") != SPARK_STATUS_OK) {
        return -1;
    }
    if (select_soak_kernel(rt) != 0) {
        return -1;
    }
    if (SparkDeviceKernelGetInfo(rt->kernel, &kernel_info) != SPARK_STATUS_OK) {
        return -1;
    }
    rt->param_bytes = kernel_info.parameter_bytes;
    for (int32_t q_idx = 0; q_idx < rt->cfg.queue_count; q_idx++) {
        if (SparkDeviceQueueCreate(&rt->queues[q_idx], "nvrm_soak_async") != SPARK_STATUS_OK) {
            return -1;
        }
    }
    while (rt->actual_slots < 1 && rt->cfg.matrix_dim >= 1024u) {
        rt->actual_slots = allocate_working_set_slots(rt);
        if (rt->actual_slots < 1) {
            rt->cfg.matrix_dim >>= 1;
        }
    }
    return rt->actual_slots < 1 ? -1 : 0;
}

static int32_t step_queue_pipeline(SoakRuntime *rt, int32_t active_q) {
    if (rt->in_flight[active_q]) {
        if (SparkDeviceQueueWait(rt->queues[active_q], 30000000000ull) != SPARK_STATUS_OK) {
            return -1;
        }
        rt->total_launches += rt->cfg.batch_launches;
        rt->in_flight[active_q] = 0;
    }
    if (should_stop_burn(rt->deadline_ns)) {
        return 0;
    }
    if (enqueue_overlapped_batch(rt, active_q, rt->generation++) != 0) {
        return -1;
    }
    rt->in_flight[active_q] = 1;
    return 0;
}

static void run_gpu_pipeline(SoakRuntime *rt) {
    for (int32_t q_idx = 0; q_idx < rt->cfg.queue_count && !should_stop_burn(rt->deadline_ns); q_idx++) {
        if (enqueue_overlapped_batch(rt, q_idx, rt->generation++) != 0) {
            rt->gpu_error = 1;
            return;
        }
        rt->in_flight[q_idx] = 1;
    }
    int32_t active_q = 0;
    while (!rt->gpu_error && !should_stop_burn(rt->deadline_ns)) {
        if (step_queue_pipeline(rt, active_q) != 0) {
            rt->gpu_error = 1;
            break;
        }
        active_q = (active_q + 1) % rt->cfg.queue_count;
    }
    for (int32_t q_idx = 0; q_idx < rt->cfg.queue_count; q_idx++) {
        if (!rt->in_flight[q_idx]) {
            continue;
        }
        if (SparkDeviceQueueWait(rt->queues[q_idx], 30000000000ull) == SPARK_STATUS_OK) {
            rt->total_launches += rt->cfg.batch_launches;
        } else {
            rt->gpu_error = 1;
        }
    }
}

static void cleanup_gpu_runtime(SoakRuntime *rt) {
    for (int32_t slot = 0; slot < rt->actual_slots; slot++) {
        if (rt->buf_c[slot].device) {
            SparkDeviceFree(&rt->buf_c[slot]);
        }
        if (rt->buf_b[slot].device) {
            SparkDeviceFree(&rt->buf_b[slot]);
        }
        if (rt->buf_a[slot].device) {
            SparkDeviceFree(&rt->buf_a[slot]);
        }
    }
    for (int32_t q_idx = 0; q_idx < rt->cfg.queue_count; q_idx++) {
        if (rt->queues[q_idx]) {
            SparkDeviceQueueDestroy(rt->queues[q_idx]);
        }
    }
    if (rt->kernel) {
        SparkDeviceKernelDestroy(rt->kernel);
    }
    if (rt->library) {
        SparkDeviceLibraryUnload(rt->library);
    }
    SparkDeviceShutdown();
}

static void print_soak_summary(const SoakRuntime *rt, uint64_t total_cpu_iters, double sink_sum) {
    const SparkDeviceProperties *props = SparkDeviceGetProperties();
    double elapsed_s = (double)(monotonic_nanoseconds() - rt->start_ns) / 1e9;
    double dim_f = (double)rt->cfg.matrix_dim;
    double flops_per_gemm = 2.0 * dim_f * dim_f * dim_f;
    double bf16_tflops = 0.0;
    if (elapsed_s > 0.0) {
        bf16_tflops = ((double)rt->total_launches * flops_per_gemm / elapsed_s) / 1e12;
    }
    const char *status_str = rt->gpu_error ? "GPU_ERR" : "OK";
    const char *backend_str = props ? props->backend : "nvrm";
    const char *device_str = props ? props->name : "device";
    const char *kernel_str = rt->active_kernel_name ? rt->active_kernel_name : "none";
    uint32_t cu_count = props ? props->compute_units : 0u;
    printf(
        "{\"status\":\"%s\",\"backend\":\"%s\",\"device\":\"%s\",\"kernel\":\"%s\","
        "\"cus\":%" PRIu32 ",\"dim\":%" PRIu32 ",\"queues\":%" PRId32 ",\"slots\":%" PRId32 ","
        "\"batch\":%" PRIu32 ",\"launches\":%" PRIu64 ",\"elapsed_s\":%.3f,"
        "\"bf16_tflops\":%.2f,\"cpu_threads\":%" PRId32 ",\"cpu_iters\":%" PRIu64 ","
        "\"sink\":%.3e}\n",
        status_str, backend_str, device_str, kernel_str,
        cu_count, rt->cfg.matrix_dim, rt->cfg.queue_count, rt->actual_slots,
        rt->cfg.batch_launches, rt->total_launches, elapsed_s,
        bf16_tflops, rt->cfg.cpu_threads, total_cpu_iters, sink_sum
    );
}

int32_t main(int32_t argc, char **argv) {
    SoakRuntime rt;
    memset(&rt, 0, sizeof(rt));
    parse_soak_cli(argc, argv, &rt.cfg);
    signal(SIGTERM, handle_stop_signal);
    signal(SIGINT, handle_stop_signal);
    rt.start_ns = monotonic_nanoseconds();
    rt.deadline_ns = rt.start_ns + (uint64_t)(rt.cfg.duration_seconds * 1e9);

    if (initialize_gpu_runtime(&rt) != 0) {
        const SparkDeviceError *err = SparkDeviceLastError();
        fprintf(stderr, "FAIL nvrm setup: %s\n", err ? err->text : "unknown");
        cleanup_gpu_runtime(&rt);
        return 1;
    }

    pthread_t threads[SOAK_MAX_THREADS];
    CpuBurnWorker workers[SOAK_MAX_THREADS];
    for (int32_t tid = 0; tid < rt.cfg.cpu_threads; tid++) {
        memset(&workers[tid], 0, sizeof(workers[tid]));
        workers[tid].thread_index = tid;
        workers[tid].core_count = rt.cfg.cpu_threads;
        workers[tid].deadline_ns = rt.deadline_ns;
        pthread_create(&threads[tid], NULL, run_cpu_burn_worker, &workers[tid]);
    }

    run_gpu_pipeline(&rt);
    g_stop_requested = 1;

    uint64_t total_cpu_iters = 0;
    double sink_sum = 0.0;
    for (int32_t tid = 0; tid < rt.cfg.cpu_threads; tid++) {
        pthread_join(threads[tid], NULL);
        total_cpu_iters += workers[tid].iterations;
        sink_sum += workers[tid].accumulator_sink;
    }

    print_soak_summary(&rt, total_cpu_iters, sink_sum);
    cleanup_gpu_runtime(&rt);
    return rt.gpu_error ? 2 : 0;
}

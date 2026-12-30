#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "sparkpipe/spark_orchestrator.h"
#ifndef SPARK_TEST_ORCHESTRATOR_RW03_ONLY
#include "test_support.h"
#endif

typedef struct SparkOrchestratorTestCompletionState
{
    atomic_uint_fast32_t completion_count;
    atomic_uint_fast64_t last_request_id;
    atomic_int last_status;
} SparkOrchestratorTestCompletionState;

static void SparkOrchestratorTestCompletion(
    void *completion_context,
    const SparkModelDriverCompletion *completion)
{
    SparkOrchestratorTestCompletionState *state;

    state = (SparkOrchestratorTestCompletionState *)completion_context;
    assert(state != 0);
    assert(completion != 0);
    atomic_store_explicit(&state->last_request_id, completion->request_id, memory_order_relaxed);
    atomic_store_explicit(&state->last_status, (int)completion->status, memory_order_relaxed);
    atomic_fetch_add_explicit(&state->completion_count, 1u, memory_order_release);
}

typedef struct Rw03NodeShared
{
    uint32_t overloaded;
    atomic_uint_fast32_t destroyed;
    atomic_uint_fast32_t completed_before_destroy;
    SparkModelDriverCompletionFunction cb;
    void *cb_ctx;
    uint32_t seen_cache_lane_count;
    const SparkModelDriverCacheLane *seen_cache_lanes;
    uint32_t submits;
} Rw03NodeShared;

typedef struct Rw03AsyncArg
{
    Rw03NodeShared *shared;
    uint64_t req_id;
} Rw03AsyncArg;

static void *Rw03CompleteLater(void *arg)
{
    Rw03AsyncArg *a = (Rw03AsyncArg *)arg;
    struct timespec ts = {0, 15000000L};
    SparkModelDriverCompletion comp;

    nanosleep(&ts, 0);
    assert(atomic_load_explicit(&a->shared->destroyed, memory_order_acquire) == 0u);
    atomic_store_explicit(&a->shared->completed_before_destroy, 1u, memory_order_release);
    memset(&comp, 0, sizeof(comp));
    comp.request_id = a->req_id;
    comp.program_id = 1u;
    comp.status = SPARK_STATUS_OK;
    a->shared->cb(a->shared->cb_ctx, &comp);
    return 0;
}

static void SparkTestOrchestratorRw03(void)
{
    static const char *MockSrc =
        "#include <stdatomic.h>\n"
        "#include <stdint.h>\n"
        "#include <string.h>\n"
        "#include \"sparkpipe/spark_model_driver.h\"\n"
        "#include \"sparkpipe/spark_model_driver_support.h\"\n"
        "typedef struct Rw03NodeShared {\n"
        "    uint32_t overloaded;\n"
        "    atomic_uint_fast32_t destroyed;\n"
        "    atomic_uint_fast32_t completed_before_destroy;\n"
        "    SparkModelDriverCompletionFunction cb;\n"
        "    void *cb_ctx;\n"
        "    uint32_t seen_cache_lane_count;\n"
        "    const SparkModelDriverCacheLane *seen_cache_lanes;\n"
        "    uint32_t submits;\n"
        "} Rw03NodeShared;\n"
        "static SparkStatus mock_submit(void *inst, SparkModelDriverFrame *frame) {\n"
        "    Rw03NodeShared *s = (Rw03NodeShared *)inst;\n"
        "    s->submits += 1u;\n"
        "    if (frame->scalar[0] == 0u) {\n"
        "        SparkModelDriverCompletion c;\n"
        "        memset(&c, 0, sizeof(c));\n"
        "        c.request_id = frame->request_id;\n"
        "        c.program_id = 1u;\n"
        "        c.status = SPARK_STATUS_OK;\n"
        "        s->cb(s->cb_ctx, &c);\n"
        "    }\n"
        "    return SPARK_STATUS_OK;\n"
        "}\n"
        "static const SparkModelDriverProgramProfile g_prof = {\n"
        "    .descriptor_bytes = sizeof(SparkModelDriverProgramProfile),\n"
        "    .profile_flags = 0u,\n"
        "    .max_inflight = 4u\n"
        "};\n"
        "static const SparkModelDriverProgramDescriptor g_prog = {\n"
        "    .program_id = 1u,\n"
        "    .flags = SPARK_MODEL_DRIVER_PROGRAM_FLAG_EXTERNAL_COMPLETION,\n"
        "    .max_inflight = 4u,\n"
        "    .name = \"decode\",\n"
        "    .profile = &g_prof,\n"
        "    .submit = mock_submit\n"
        "};\n"
        "static const SparkModelDriverDescriptor g_desc = {\n"
        "    .abi_version = SPARK_MODEL_DRIVER_ABI_VERSION,\n"
        "    .descriptor_bytes = sizeof(SparkModelDriverDescriptor),\n"
        "    .model_id = \"rw03.model\",\n"
        "    .model_revision = \"1\",\n"
        "    .stage_name = \"stage0\",\n"
        "    .target = \"host.cpu\",\n"
        "    .model_description_sha256 = \"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\",\n"
        "    .compiled_program_sha256 = \"fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210\",\n"
        "    .program_count = 1u,\n"
        "    .module_instance_count = 1u,\n"
        "    .programs = &g_prog\n"
        "};\n"
        "static SparkStatus mock_create(const SparkModelDriverCreateRequest *req, void **out) {\n"
        "    Rw03NodeShared *s = (Rw03NodeShared *)req->node_context;\n"
        "    s->cb = req->completion_function;\n"
        "    s->cb_ctx = req->completion_context;\n"
        "    *out = s;\n"
        "    return SPARK_STATUS_OK;\n"
        "}\n"
        "static void mock_destroy(void *inst) {\n"
        "    Rw03NodeShared *s = (Rw03NodeShared *)inst;\n"
        "    atomic_store_explicit(&s->destroyed, 1u, memory_order_release);\n"
        "}\n"
        "static SparkStatus mock_admit(void *inst, const SparkModelDriverAdmissionRequest *req,\n"
        "    SparkModelDriverAdmissionDecision *dec) {\n"
        "    Rw03NodeShared *s = (Rw03NodeShared *)inst;\n"
        "    SparkModelDriverInitializeAdmissionDecision(dec);\n"
        "    s->seen_cache_lane_count = req->cache_lane_count;\n"
        "    s->seen_cache_lanes = req->cache_lanes;\n"
        "    if (req->cache_lane_count == 0u || req->cache_lanes == 0) {\n"
        "        dec->accepted = 0u;\n"
        "        return SPARK_STATUS_OK;\n"
        "    }\n"
        "    dec->accepted = 1u;\n"
        "    dec->rejection_reason = SPARK_MODEL_DRIVER_ADMISSION_ACCEPTED;\n"
        "    if (s->overloaded == 1u) {\n"
        "        dec->endpoint_cost = UINT64_MAX;\n"
        "        dec->estimated_queue_delay_ns = 100u;\n"
        "    } else if (s->overloaded == 2u) {\n"
        "        dec->endpoint_cost = 10u;\n"
        "        dec->host_staging_bytes = (UINT64_C(1) << 62) + 9u;\n"
        "    } else {\n"
        "        dec->endpoint_cost = 5000u;\n"
        "    }\n"
        "    return SPARK_STATUS_OK;\n"
        "}\n"
        "static SparkStatus mock_snap(void *inst, uint32_t prog_id, SparkModelDriverRuntimeSnapshot *snap) {\n"
        "    (void)inst;\n"
        "    memset(snap, 0, sizeof(*snap));\n"
        "    snap->descriptor_bytes = sizeof(*snap);\n"
        "    snap->program_id = prog_id;\n"
        "    return SPARK_STATUS_OK;\n"
        "}\n"
        "static const SparkModelDriverInterface g_iface = {\n"
        "    .abi_version = SPARK_MODEL_DRIVER_ABI_VERSION,\n"
        "    .interface_bytes = sizeof(SparkModelDriverInterface),\n"
        "    .descriptor = &g_desc,\n"
        "    .create = mock_create,\n"
        "    .destroy = mock_destroy,\n"
        "    .admit = mock_admit,\n"
        "    .snapshot = mock_snap\n"
        "};\n"
        "const SparkModelDriverInterface *SparkModelDriverGetInterface(void) {\n"
        "    return &g_iface;\n"
        "}\n";
    char c_path[128], so_path[128], cmd[384], err[512];
    FILE *fp;
    SparkOrchestratorConfiguration cfg;
    SparkOrchestratorTestCompletionState comp_state;
    SparkOrchestrator *orch = 0;
    Rw03NodeShared n0, n1;
    SparkOrchestratorNodeHandle h_n0, h_n1;
    SparkOrchestratorDriverHandle h_d0, h_d1;
    SparkOrchestratorRouteHandle route;
    SparkModelDriverCacheLane lanes[2];
    SparkModelDriverFrame frame;
    Rw03AsyncArg async_arg;
    pthread_t worker;
    int pid = (int)getpid();

    snprintf(c_path, sizeof(c_path), "/tmp/sp_rw03_mock_%d.c", pid);
    snprintf(so_path, sizeof(so_path), "/tmp/sp_rw03_mock_%d.so", pid);
    snprintf(cmd, sizeof(cmd), "cc -std=c11 -Wall -Wextra -Werror -shared -fPIC -O1 -Iinclude %s -o %s", c_path, so_path);
    fp = fopen(c_path, "w");
    assert(fp != 0);
    assert(fputs(MockSrc, fp) >= 0);
    fclose(fp);
    assert(system(cmd) == 0);

    memset(&cfg, 0, sizeof(cfg));
    memset(&comp_state, 0, sizeof(comp_state));
    memset(&n0, 0, sizeof(n0));
    memset(&n1, 0, sizeof(n1));
    n0.overloaded = 1u;
    n1.overloaded = 0u;
    cfg.node_capacity = 2u;
    cfg.driver_capacity = 2u;
    cfg.route_capacity = 2u;
    cfg.route_endpoint_capacity = 4u;
    cfg.completion_function = SparkOrchestratorTestCompletion;
    cfg.completion_context = &comp_state;

    assert(SparkCreateOrchestrator(&cfg, &orch) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAddNode(orch, "n0", "host.cpu", &n0, &h_n0) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAddNode(orch, "n1", "host.cpu", &n1, &h_n1) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAttachDriver(orch, h_n0, so_path, &h_d0, err, sizeof(err)) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAttachDriver(orch, h_n1, so_path, &h_d1, err, sizeof(err)) == SPARK_STATUS_OK);
    assert(SparkOrchestratorResolveRoute(orch, "rw03.model", "1", "stage0", "decode", &route) == SPARK_STATUS_OK);

    memset(lanes, 0, sizeof(lanes));
    lanes[0].sequence_id = 77u;
    lanes[1].sequence_id = 88u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        memset(&frame, 0, sizeof(frame));
        frame.request_id = 9000u + i;
        frame.cache_lane_count = 2u;
        frame.cache_lanes = lanes;
        if (i == 2u)
            n0.overloaded = 2u;
        assert(SparkOrchestratorSubmit(orch, route, &frame) == SPARK_STATUS_OK);
    }
    assert(n0.seen_cache_lane_count == 2u && n0.seen_cache_lanes == lanes);
    assert(n1.seen_cache_lane_count == 2u && n1.seen_cache_lanes == lanes);
    assert(n0.submits == 0u && n1.submits == 4u);

    memset(&frame, 0, sizeof(frame));
    frame.request_id = 9999u;
    frame.cache_lane_count = 2u;
    frame.cache_lanes = lanes;
    frame.scalar[0] = 1u;
    assert(SparkOrchestratorSubmit(orch, route, &frame) == SPARK_STATUS_OK);
    assert(SparkOrchestratorGetDriverOutstanding(orch, h_d1) == 1u);

    async_arg.shared = &n1;
    async_arg.req_id = 9999u;
    assert(pthread_create(&worker, 0, Rw03CompleteLater, &async_arg) == 0);
    SparkDestroyOrchestrator(orch);
    assert(pthread_join(worker, 0) == 0);
    assert(atomic_load_explicit(&n1.completed_before_destroy, memory_order_acquire) == 1u);
    assert(atomic_load_explicit(&n1.destroyed, memory_order_acquire) == 1u);
    assert(atomic_load_explicit(&comp_state.completion_count, memory_order_acquire) == 5u);
    assert(atomic_load_explicit(&comp_state.last_request_id, memory_order_acquire) == 9999u);
    remove(so_path);
    remove(c_path);
}

static void test_rw03_slab_overflow(void)
{
    SparkOrchestrator *orch = 0;
    SparkOrchestratorConfiguration cfg = {
        .node_capacity = UINT32_MAX, .driver_capacity = UINT32_MAX,
        .route_capacity = UINT32_MAX, .route_endpoint_capacity = UINT32_MAX
    };
    assert(SparkCreateOrchestrator(&cfg, &orch) == SPARK_STATUS_INVALID_ARGUMENT && orch == 0);
}

int main(void)
{
    test_rw03_slab_overflow();
    SparkTestOrchestratorRw03();
#ifdef SPARK_TEST_ORCHESTRATOR_RW03_ONLY
    return 0;
#else
    static const char LibraryRoot[] = "build/test_orchestrator_library";
    static const char CounterPath[] = "build/test_orchestrator_validator_count.txt";
    SparkModulePublishReport publish_report;
    SparkDriverCompileReport cpu_driver_report;
    SparkDriverCompileReport accelerator_driver_report;
    SparkDriverCompileReport mismatched_cpu_driver_report;
    SparkOrchestratorConfiguration configuration;
    SparkOrchestratorTestCompletionState completion_state;
    SparkOrchestrator *orchestrator;
    SparkOrchestratorNodeHandle cpu_node_zero;
    SparkOrchestratorNodeHandle cpu_node_one;
    SparkOrchestratorNodeHandle accelerator_node;
    SparkOrchestratorDriverHandle cpu_driver_zero;
    SparkOrchestratorDriverHandle cpu_driver_one;
    SparkOrchestratorDriverHandle accelerator_driver;
    SparkOrchestratorDriverHandle mismatched_cpu_driver;
    SparkOrchestratorDriverHandle wrong_driver;
    SparkOrchestratorRouteHandle cpu_route;
    SparkOrchestratorRouteHandle accelerator_route;
    SparkModelDriverFrame frame;
    SparkDriverCompileRequest multi_program_compile_request;
    SparkDriverCompileReport multi_program_driver_report;
    SparkOrchestratorDriverHandle multi_program_driver;
    SparkOrchestratorRouteHandle alpha_route;
    SparkOrchestratorRouteHandle beta_route;
    SparkModelDriverFrame alpha_frame;
    SparkModelDriverFrame blocked_alpha_frame;
    SparkModelDriverFrame beta_frame;
    SparkModelDriverCompletion manual_completion;
    char error_buffer[1024];

    assert(system("rm -rf build/test_orchestrator_library build/test_orchestrator_cpu build/test_orchestrator_accelerator build/test_orchestrator_validator_count.txt") == 0);
    assert(SparkTestPublishAddOneModule(LibraryRoot, "host.cpu", CounterPath, &publish_report) == SPARK_STATUS_OK);
    assert(SparkTestPublishDoubleModule(LibraryRoot, "host.cpu", CounterPath, &publish_report) == SPARK_STATUS_OK);
    assert(SparkTestPublishDoubleModule(LibraryRoot, "host.accelerator", CounterPath, &publish_report) == SPARK_STATUS_OK);
    assert(SparkTestReadCounter(CounterPath) == 3u);
    assert(SparkTestCompileDemoStage(LibraryRoot, "cpu_stage", "build/test_orchestrator_cpu", &cpu_driver_report) == SPARK_STATUS_OK);
    assert(SparkTestCompileDemoStage(LibraryRoot, "accelerator_stage", "build/test_orchestrator_accelerator", &accelerator_driver_report) == SPARK_STATUS_OK);

    memset(&configuration, 0, sizeof(configuration));
    memset(&completion_state, 0, sizeof(completion_state));
    configuration.node_capacity = 4u;
    configuration.driver_capacity = 4u;
    configuration.route_capacity = 4u;
    configuration.route_endpoint_capacity = 8u;
    configuration.completion_function = SparkOrchestratorTestCompletion;
    configuration.completion_context = &completion_state;
    orchestrator = 0;
    assert(SparkCreateOrchestrator(&configuration, &orchestrator) == SPARK_STATUS_OK);

    assert(SparkOrchestratorAddNode(orchestrator, "cpu0", "host.cpu", 0, &cpu_node_zero) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAddNode(orchestrator, "cpu1", "host.cpu", 0, &cpu_node_one) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAddNode(orchestrator, "accelerator0", "host.accelerator", 0, &accelerator_node) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAttachDriver(orchestrator, accelerator_node, cpu_driver_report.driver_path, &wrong_driver, error_buffer, sizeof(error_buffer)) == SPARK_STATUS_TARGET_MISMATCH);
    assert(SparkOrchestratorAttachDriver(orchestrator, cpu_node_zero, cpu_driver_report.driver_path, &cpu_driver_zero, error_buffer, sizeof(error_buffer)) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAttachDriver(orchestrator, cpu_node_one, cpu_driver_report.driver_path, &cpu_driver_one, error_buffer, sizeof(error_buffer)) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAttachDriver(orchestrator, accelerator_node, accelerator_driver_report.driver_path, &accelerator_driver, error_buffer, sizeof(error_buffer)) == SPARK_STATUS_OK);

    assert(SparkOrchestratorResolveRoute(orchestrator, "sparkpipe.firmware.demo", "wrong-revision", "cpu_stage", "decode", &cpu_route) == SPARK_STATUS_ROUTE_NOT_FOUND);
    assert(SparkOrchestratorResolveRoute(orchestrator, "sparkpipe.firmware.demo", "1", "cpu_stage", "decode", &cpu_route) == SPARK_STATUS_OK);
    assert(SparkOrchestratorResolveRoute(orchestrator, "sparkpipe.firmware.demo", "1", "accelerator_stage", "decode", &accelerator_route) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAddNode(orchestrator, "late", "host.cpu", 0, &cpu_node_zero) == SPARK_STATUS_BUSY);

    memset(&frame, 0, sizeof(frame));
    frame.request_id = 1001u;
    frame.scalar[0] = 3u;
    assert(SparkOrchestratorSubmit(orchestrator, cpu_route, &frame) == SPARK_STATUS_OK);
    assert(frame.scalar[0] == 8u);
    assert(atomic_load_explicit(&completion_state.completion_count, memory_order_acquire) == 1u);
    assert(atomic_load_explicit(&completion_state.last_request_id, memory_order_acquire) == 1001u);
    assert((SparkStatus)atomic_load_explicit(&completion_state.last_status, memory_order_acquire) == SPARK_STATUS_OK);
    assert(SparkOrchestratorGetDriverOutstanding(orchestrator, cpu_driver_zero) == 0u);
    assert(SparkOrchestratorGetDriverOutstanding(orchestrator, cpu_driver_one) == 0u);

    memset(&frame, 0, sizeof(frame));
    frame.request_id = 1002u;
    frame.scalar[0] = 3u;
    assert(SparkOrchestratorSubmit(orchestrator, accelerator_route, &frame) == SPARK_STATUS_OK);
    assert(frame.scalar[0] == 6u);
    assert(atomic_load_explicit(&completion_state.completion_count, memory_order_acquire) == 2u);
    assert(atomic_load_explicit(&completion_state.last_request_id, memory_order_acquire) == 1002u);
    assert(SparkOrchestratorGetDriverOutstanding(orchestrator, accelerator_driver) == 0u);

    SparkDestroyOrchestrator(orchestrator);

    assert(SparkTestPublishAddTwoAsAddOneModule(LibraryRoot, "host.cpu", CounterPath, &publish_report) == SPARK_STATUS_OK);
    assert(SparkTestCompileDemoStage(LibraryRoot, "cpu_stage", "build/test_orchestrator_cpu_mismatch", &mismatched_cpu_driver_report) == SPARK_STATUS_OK);
    assert(strcmp(cpu_driver_report.compiled_program_sha256, mismatched_cpu_driver_report.compiled_program_sha256) != 0);

    orchestrator = 0;
    assert(SparkCreateOrchestrator(&configuration, &orchestrator) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAddNode(orchestrator, "exact_cpu", "host.cpu", 0, &cpu_node_zero) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAddNode(orchestrator, "mismatched_cpu", "host.cpu", 0, &cpu_node_one) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAttachDriver(orchestrator, cpu_node_zero, cpu_driver_report.driver_path, &cpu_driver_zero, error_buffer, sizeof(error_buffer)) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAttachDriver(orchestrator, cpu_node_one, mismatched_cpu_driver_report.driver_path, &mismatched_cpu_driver, error_buffer, sizeof(error_buffer)) == SPARK_STATUS_OK);
    assert(SparkOrchestratorResolveRoute(orchestrator, "sparkpipe.firmware.demo", "1", "cpu_stage", "decode", &cpu_route) == SPARK_STATUS_HASH_MISMATCH);
    SparkDestroyOrchestrator(orchestrator);

    memset(&multi_program_compile_request, 0, sizeof(multi_program_compile_request));
    memset(&multi_program_driver_report, 0, sizeof(multi_program_driver_report));
    multi_program_compile_request.model_description_path = "examples/model_descriptions/multi_program_demo.json";
    multi_program_compile_request.stage_name = "cpu_stage";
    multi_program_compile_request.module_library_root = LibraryRoot;
    multi_program_compile_request.output_directory = "build/test_orchestrator_multi_program";
    multi_program_compile_request.compiler_path = "cc";
    multi_program_compile_request.sparkpipe_include_directory = "include";
    assert(SparkCompileModelDriver(
               &multi_program_compile_request,
               &multi_program_driver_report,
               error_buffer,
               sizeof(error_buffer)) == SPARK_STATUS_OK);

    memset(&completion_state, 0, sizeof(completion_state));
    orchestrator = 0;
    assert(SparkCreateOrchestrator(&configuration, &orchestrator) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAddNode(orchestrator, "multi_cpu", "host.cpu", 0, &cpu_node_zero) == SPARK_STATUS_OK);
    assert(SparkOrchestratorAttachDriver(
               orchestrator,
               cpu_node_zero,
               multi_program_driver_report.driver_path,
               &multi_program_driver,
               error_buffer,
               sizeof(error_buffer)) == SPARK_STATUS_OK);
    assert(SparkOrchestratorResolveRoute(
               orchestrator,
               "sparkpipe.firmware.multi_program",
               "1",
               "cpu_stage",
               "alpha",
               &alpha_route) == SPARK_STATUS_OK);
    assert(SparkOrchestratorResolveRoute(
               orchestrator,
               "sparkpipe.firmware.multi_program",
               "1",
               "cpu_stage",
               "beta",
               &beta_route) == SPARK_STATUS_OK);

    memset(&alpha_frame, 0, sizeof(alpha_frame));
    alpha_frame.request_id = 2001u;
    alpha_frame.scalar[0] = 2u;
    assert(SparkOrchestratorSubmit(orchestrator, alpha_route, &alpha_frame) == SPARK_STATUS_OK);
    assert(alpha_frame.scalar[0] == 4u);

    memset(&blocked_alpha_frame, 0, sizeof(blocked_alpha_frame));
    blocked_alpha_frame.request_id = 2002u;
    assert(SparkOrchestratorSubmit(orchestrator, alpha_route, &blocked_alpha_frame) == SPARK_STATUS_BUSY);

    memset(&beta_frame, 0, sizeof(beta_frame));
    beta_frame.request_id = 2003u;
    beta_frame.scalar[0] = 3u;
    assert(SparkOrchestratorSubmit(orchestrator, beta_route, &beta_frame) == SPARK_STATUS_OK);
    assert(beta_frame.scalar[0] == 6u);
    assert(SparkOrchestratorGetDriverOutstanding(orchestrator, multi_program_driver) == 2u);

    memset(&manual_completion, 0, sizeof(manual_completion));
    manual_completion.request_id = alpha_frame.request_id;
    manual_completion.program_id = 11u;
    manual_completion.status = SPARK_STATUS_OK;
    assert(alpha_frame.completion_function != 0);
    alpha_frame.completion_function(alpha_frame.completion_context, &manual_completion);
    assert(SparkOrchestratorGetDriverOutstanding(orchestrator, multi_program_driver) == 1u);

    manual_completion.request_id = beta_frame.request_id;
    manual_completion.program_id = 12u;
    assert(beta_frame.completion_function != 0);
    beta_frame.completion_function(beta_frame.completion_context, &manual_completion);
    assert(SparkOrchestratorGetDriverOutstanding(orchestrator, multi_program_driver) == 0u);
    assert(atomic_load_explicit(&completion_state.completion_count, memory_order_acquire) == 2u);

    SparkDestroyOrchestrator(orchestrator);
    return 0;
#endif
}

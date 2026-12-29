#include "sparkpipe/spark_orchestrator.h"
#include "sparkpipe/spark_admission.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_model_description.h"
#include "sparkpipe/spark_model_driver_support.h"

#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "spark_filesystem.h"

typedef struct OrchNode {
    bool active;
    char node_id[SPARK_ORCHESTRATOR_NAME_BYTES];
    char target[SPARK_ORCHESTRATOR_TARGET_BYTES];
    void *node_context;
} OrchNode;

typedef struct OrchCompCtx {
    struct SparkOrchestrator *orchestrator;
    SparkOrchestratorDriverHandle driver_handle;
} OrchCompCtx;

typedef struct OrchDriver {
    atomic_bool active;
    SparkOrchestratorNodeHandle node_handle;
    SparkLoadedModelDriver loaded_driver;
    void *driver_instance;
    atomic_uint_fast64_t outstanding;
    atomic_uint_fast64_t in_cb;
    atomic_uint_fast64_t program_outstanding[
        SPARK_MODEL_DESCRIPTION_MAX_PROGRAMS_PER_STAGE];
    OrchCompCtx completion_context;
} OrchDriver;

typedef struct OrchEndpoint {
    SparkOrchestratorDriverHandle driver_handle;
    uint32_t program_index;
    const SparkModelDriverProgramDescriptor *program;
} OrchEndpoint;

typedef struct OrchRoute {
    bool active;
    char model_id[SPARK_ORCHESTRATOR_NAME_BYTES];
    char model_revision[SPARK_ORCHESTRATOR_NAME_BYTES];
    char stage_name[SPARK_ORCHESTRATOR_NAME_BYTES];
    char program_name[SPARK_ORCHESTRATOR_NAME_BYTES];
    uint32_t first_endpoint, endpoint_count;
    atomic_uint_fast32_t next_endpoint;
} OrchRoute;

struct SparkOrchestrator {
    SparkOrchestratorConfiguration configuration;
    OrchNode *nodes;
    OrchDriver *drivers;
    OrchRoute *routes;
    OrchEndpoint *route_endpoints;
    uint32_t node_count, driver_count, route_count, route_endpoint_count;
    atomic_uint_fast32_t closing;
};

static bool slab_add_span(uint64_t base, uint64_t count, size_t elem, uint64_t *out)
{
    uint64_t raw = 0u, pad = 0u;
    if (__builtin_mul_overflow(count, (uint64_t)elem, &raw) ||
        __builtin_add_overflow(raw, 63u, &pad))
        return false;
    return !__builtin_add_overflow(base, pad & ~63ULL, out);
}

static SparkStatus orchestrator_slab_create(
    const SparkOrchestratorConfiguration *cfg,
    SparkOrchestrator **out)
{
    uint64_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u, total = 0u;
    uint8_t *base;
    SparkOrchestrator *orch;
    if (!slab_add_span(0u, 1u, sizeof(SparkOrchestrator), &o0) ||
        !slab_add_span(o0, cfg->node_capacity, sizeof(OrchNode), &o1) ||
        !slab_add_span(o1, cfg->driver_capacity, sizeof(OrchDriver), &o2))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (!slab_add_span(o2, cfg->route_capacity, sizeof(OrchRoute), &o3) ||
        !slab_add_span(o3, cfg->route_endpoint_capacity, sizeof(OrchEndpoint), &total) ||
        total > (1ULL << 30))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    base = calloc(1u, (size_t)total);
    if (!base) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    orch = (SparkOrchestrator *)base;
    orch->nodes = (OrchNode *)(base + o0);
    orch->drivers = (OrchDriver *)(base + o1);
    orch->routes = (OrchRoute *)(base + o2);
    orch->route_endpoints = (OrchEndpoint *)(base + o3);
    orch->configuration = *cfg;
    atomic_init(&orch->closing, 0u);
    *out = orch;
    return SPARK_STATUS_OK;
}

static void orchestrator_slab_destroy(SparkOrchestrator *orchestrator)
{
    free(orchestrator);
}

static void decrement_if_nonzero(atomic_uint_fast64_t *counter)
{
    uint_fast64_t cur = atomic_load_explicit(counter, memory_order_relaxed);
    while (cur && !atomic_compare_exchange_weak_explicit(
               counter, &cur, cur - 1u, memory_order_seq_cst, memory_order_relaxed)) {
    }
}

static void release_inflight(OrchDriver *drv, uint32_t prog_idx)
{
    decrement_if_nonzero(&drv->program_outstanding[prog_idx]);
    decrement_if_nonzero(&drv->outstanding);
}

static void driver_completion_cb(
    void *completion_context,
    const SparkModelDriverCompletion *completion)
{
    OrchCompCtx *ctx = completion_context;
    SparkOrchestrator *orch;
    OrchDriver *drv;
    const SparkModelDriverDescriptor *desc;
    SparkModelDriverCompletionFunction fn;
    void *fn_ctx;

    if (!ctx || !completion) return;
    orch = ctx->orchestrator;
    if (!orch || ctx->driver_handle >= orch->driver_count) return;
    drv = &orch->drivers[ctx->driver_handle];
    atomic_fetch_add_explicit(&drv->in_cb, 1u, memory_order_seq_cst);
    desc = drv->loaded_driver.interface->descriptor;
    fn = orch->configuration.completion_function;
    fn_ctx = orch->configuration.completion_context;
    if (fn)
        fn(fn_ctx, completion);
    bool matched = false;
    for (uint32_t idx = 0u; idx < desc->program_count; ++idx) {
        if (desc->programs[idx].program_id == completion->program_id) {
            release_inflight(drv, idx);
            matched = true;
            break;
        }
    }
    if (!matched)
        decrement_if_nonzero(&drv->outstanding);
    atomic_fetch_sub_explicit(&drv->in_cb, 1u, memory_order_seq_cst);
}

SparkStatus SparkCreateOrchestrator(
    const SparkOrchestratorConfiguration *cfg,
    SparkOrchestrator **orchestrator)
{
    if (!orchestrator || !cfg || !cfg->node_capacity || !cfg->driver_capacity)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (!cfg->route_capacity || !cfg->route_endpoint_capacity)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *orchestrator = 0;
    return orchestrator_slab_create(cfg, orchestrator);
}

void SparkDestroyOrchestrator(SparkOrchestrator *orchestrator)
{
    if (!orchestrator) return;
    atomic_store_explicit(&orchestrator->closing, 1u, memory_order_seq_cst);
    for (uint32_t idx = orchestrator->driver_count; idx; --idx) {
        OrchDriver *drv = &orchestrator->drivers[idx - 1u];
        if (atomic_load_explicit(&drv->active, memory_order_acquire) && drv->loaded_driver.interface) {
            while (atomic_load_explicit(&drv->outstanding, memory_order_seq_cst) ||
                   atomic_load_explicit(&drv->in_cb, memory_order_seq_cst)) {
                sched_yield();
            }
            drv->loaded_driver.interface->destroy(drv->driver_instance);
            drv->driver_instance = 0;
            SparkUnloadModelDriver(&drv->loaded_driver);
            atomic_store_explicit(&drv->active, false, memory_order_release);
        }
    }
    orchestrator_slab_destroy(orchestrator);
}

static bool non_empty_str(const char *s)
{
    return s && s[0];
}

SparkStatus SparkOrchestratorAddNode(
    SparkOrchestrator *orchestrator,
    const char *node_id,
    const char *target,
    void *node_context,
    SparkOrchestratorNodeHandle *node_handle)
{
    OrchNode *node;
    SparkStatus status;

    if (!orchestrator || !node_handle || !non_empty_str(node_id) || !non_empty_str(target))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (atomic_load_explicit(&orchestrator->closing, memory_order_acquire) || orchestrator->route_count)
        SPARK_FAIL(SPARK_STATUS_BUSY);
    if (orchestrator->node_count >= orchestrator->configuration.node_capacity)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    for (uint32_t idx = 0u; idx < orchestrator->node_count; ++idx)
        if (!strcmp(orchestrator->nodes[idx].node_id, node_id)) SPARK_FAIL(SPARK_STATUS_DUPLICATE);
    node = &orchestrator->nodes[orchestrator->node_count];
    status = SparkCopyString(node->node_id, sizeof(node->node_id), node_id);
    if (status != SPARK_STATUS_OK) return status;
    status = SparkCopyString(node->target, sizeof(node->target), target);
    if (status != SPARK_STATUS_OK) {
        memset(node, 0, sizeof(*node));
        return status;
    }
    node->node_context = node_context;
    node->active = true;
    *node_handle = orchestrator->node_count++;
    return SPARK_STATUS_OK;
}

static SparkStatus init_driver_instance(
    SparkOrchestrator *orch,
    OrchNode *node,
    OrchDriver *drv,
    const SparkOrchestratorAttachArgs *args)
{
    SparkModelDriverCreateRequest req;
    uint32_t prog_count = drv->loaded_driver.interface->descriptor->program_count;
    SparkStatus status;

    if (prog_count > SPARK_MODEL_DESCRIPTION_MAX_PROGRAMS_PER_STAGE) {
        SparkUnloadModelDriver(&drv->loaded_driver);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    for (uint32_t idx = 0u; idx < prog_count; ++idx)
        atomic_init(&drv->program_outstanding[idx], 0u);
    drv->completion_context.orchestrator = orch;
    drv->completion_context.driver_handle = orch->driver_count;
    SparkModelDriverInitializeCreateRequest(&req);
    req.node_id = node->node_id;
    req.node_target = node->target;
    req.node_context = node->node_context;
    req.completion_function = driver_completion_cb;
    req.completion_context = &drv->completion_context;
    status = drv->loaded_driver.interface->create(&req, &drv->driver_instance);
    if (status != SPARK_STATUS_OK) {
        SparkSetError(args->error_buffer, args->error_buffer_bytes,
            "driver instance creation failed with %s", SparkStatusToString(status));
        SparkUnloadModelDriver(&drv->loaded_driver);
        memset(drv, 0, sizeof(*drv));
    }
    return status;
}

SparkStatus SparkOrchestratorBindDriver(
    SparkOrchestrator *orchestrator,
    const SparkOrchestratorAttachArgs *args,
    SparkOrchestratorDriverHandle *driver_handle)
{
    OrchNode *node;
    OrchDriver *drv;
    SparkStatus status;

    if (!orchestrator || !args || !args->driver_path || !driver_handle)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (args->node_handle >= orchestrator->node_count)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (atomic_load_explicit(&orchestrator->closing, memory_order_acquire))
        SPARK_FAIL(SPARK_STATUS_BUSY);
    if (orchestrator->route_count) {
        SparkSetError(args->error_buffer, args->error_buffer_bytes,
            "drivers must be attached before routes are resolved");
        SPARK_FAIL(SPARK_STATUS_BUSY);
    }
    if (orchestrator->driver_count >= orchestrator->configuration.driver_capacity)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    node = &orchestrator->nodes[args->node_handle];
    if (!node->active) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    drv = &orchestrator->drivers[orchestrator->driver_count];
    SparkLoadedModelDriverReset(&drv->loaded_driver);
    status = SparkLoadModelDriver(args->driver_path, node->target,
        &drv->loaded_driver, args->error_buffer, args->error_buffer_bytes);
    if (status != SPARK_STATUS_OK) return status;
    status = init_driver_instance(orchestrator, node, drv, args);
    if (status != SPARK_STATUS_OK) return status;
    drv->node_handle = args->node_handle;
    atomic_init(&drv->outstanding, 0u);
    atomic_init(&drv->in_cb, 0u);
    atomic_store_explicit(&drv->active, true, memory_order_release);
    *driver_handle = orchestrator->driver_count++;
    return SPARK_STATUS_OK;
}

static bool route_matches_key(
    const OrchRoute *route,
    const SparkOrchestratorRouteKey *key)
{
    if (!route->active || strcmp(route->model_id, key->model_id) ||
        strcmp(route->model_revision, key->model_revision)) {
        return false;
    }
    return !strcmp(route->stage_name, key->stage_name) &&
           !strcmp(route->program_name, key->program_name);
}

static OrchRoute *find_existing_route(
    SparkOrchestrator *orch,
    const SparkOrchestratorRouteKey *key,
    SparkOrchestratorRouteHandle *route_handle)
{
    for (uint32_t idx = 0u; idx < orch->route_count; ++idx) {
        if (route_matches_key(&orch->routes[idx], key)) {
            *route_handle = idx;
            return &orch->routes[idx];
        }
    }
    return 0;
}

static bool descriptor_matches_stage(
    const SparkModelDriverDescriptor *desc,
    const SparkOrchestratorRouteKey *key)
{
    if (strcmp(desc->model_id, key->model_id)) return false;
    return !strcmp(desc->model_revision, key->model_revision) &&
           !strcmp(desc->stage_name, key->stage_name);
}

typedef struct RouteScanSummary {
    const char *model_sha;
    const char *program_sha;
    uint32_t endpoint_count;
} RouteScanSummary;

static SparkStatus scan_route_drivers(
    SparkOrchestrator *orch,
    const SparkOrchestratorRouteKey *key,
    RouteScanSummary *out)
{
    memset(out, 0, sizeof(*out));
    for (uint32_t idx = 0u; idx < orch->driver_count; ++idx) {
        OrchDriver *drv = &orch->drivers[idx];
        const SparkModelDriverDescriptor *desc;
        if (!atomic_load_explicit(&drv->active, memory_order_acquire)) continue;
        desc = drv->loaded_driver.interface->descriptor;
        if (!descriptor_matches_stage(desc, key) ||
            !SparkFindLoadedModelDriverProgram(&drv->loaded_driver, key->program_name)) {
            continue;
        }
        if (!out->model_sha) {
            out->model_sha = desc->model_description_sha256;
            out->program_sha = desc->compiled_program_sha256;
        } else if (strcmp(out->model_sha, desc->model_description_sha256) ||
                   strcmp(out->program_sha, desc->compiled_program_sha256)) {
            fprintf(stderr,
                "spark_orchestrator mixed_versions model_id=%s revision=%s stage=%s "
                "program=%s first_model_sha=%s driver_model_sha=%s "
                "first_program_sha=%s driver_program_sha=%s\n",
                key->model_id, key->model_revision, key->stage_name, key->program_name,
                out->model_sha, desc->model_description_sha256,
                out->program_sha, desc->compiled_program_sha256);
            SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
        }
        out->endpoint_count += 1u;
    }
    if (!out->endpoint_count) {
        fprintf(stderr,
            "spark_orchestrator route_not_found model_id=%s revision=%s "
            "stage=%s program=%s drivers=%u\n",
            key->model_id, key->model_revision, key->stage_name,
            key->program_name, orch->driver_count);
        SPARK_FAIL(SPARK_STATUS_ROUTE_NOT_FOUND);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus init_route_record(
    SparkOrchestrator *orch,
    const SparkOrchestratorRouteKey *key,
    OrchRoute *route)
{
    SparkStatus st = SparkCopyString(route->model_id, sizeof(route->model_id), key->model_id);
    if (st == SPARK_STATUS_OK)
        st = SparkCopyString(route->model_revision, sizeof(route->model_revision), key->model_revision);
    if (st == SPARK_STATUS_OK)
        st = SparkCopyString(route->stage_name, sizeof(route->stage_name), key->stage_name);
    if (st == SPARK_STATUS_OK)
        st = SparkCopyString(route->program_name, sizeof(route->program_name), key->program_name);
    if (st != SPARK_STATUS_OK) return st;
    route->first_endpoint = orch->route_endpoint_count;
    route->endpoint_count = 0u;
    atomic_init(&route->next_endpoint, 0u);
    return SPARK_STATUS_OK;
}

static void bind_route_endpoints(
    SparkOrchestrator *orch,
    const SparkOrchestratorRouteKey *key,
    const RouteScanSummary *scan,
    OrchRoute *route)
{
    for (uint32_t idx = 0u; idx < orch->driver_count; ++idx) {
        OrchDriver *drv = &orch->drivers[idx];
        const SparkModelDriverDescriptor *desc;
        const SparkModelDriverProgramDescriptor *prog;
        OrchEndpoint *ep;

        if (!atomic_load_explicit(&drv->active, memory_order_acquire)) continue;
        desc = drv->loaded_driver.interface->descriptor;
        if (!descriptor_matches_stage(desc, key) ||
            strcmp(desc->model_description_sha256, scan->model_sha) ||
            strcmp(desc->compiled_program_sha256, scan->program_sha)) {
            continue;
        }
        prog = SparkFindLoadedModelDriverProgram(&drv->loaded_driver, key->program_name);
        if (!prog) continue;
        ep = &orch->route_endpoints[orch->route_endpoint_count++];
        ep->driver_handle = idx;
        ep->program_index = (uint32_t)(prog - desc->programs);
        ep->program = prog;
        route->endpoint_count += 1u;
    }
}

SparkStatus SparkOrchestratorBindRoute(
    SparkOrchestrator *orchestrator,
    const SparkOrchestratorRouteKey *key,
    SparkOrchestratorRouteHandle *route_handle)
{
    OrchRoute *route;
    RouteScanSummary scan;
    SparkStatus status;

    if (!orchestrator || !route_handle || !key || !non_empty_str(key->model_id))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (!non_empty_str(key->model_revision) || !non_empty_str(key->stage_name) ||
        !non_empty_str(key->program_name)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (atomic_load_explicit(&orchestrator->closing, memory_order_acquire))
        SPARK_FAIL(SPARK_STATUS_BUSY);
    if (find_existing_route(orchestrator, key, route_handle)) return SPARK_STATUS_OK;
    if (orchestrator->route_count >= orchestrator->configuration.route_capacity)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    status = scan_route_drivers(orchestrator, key, &scan);
    if (status != SPARK_STATUS_OK) return status;
    if (scan.endpoint_count >
        orchestrator->configuration.route_endpoint_capacity - orchestrator->route_endpoint_count) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    route = &orchestrator->routes[orchestrator->route_count];
    status = init_route_record(orchestrator, key, route);
    if (status != SPARK_STATUS_OK) return status;
    bind_route_endpoints(orchestrator, key, &scan, route);
    route->active = true;
    *route_handle = orchestrator->route_count++;
    return SPARK_STATUS_OK;
}

static uint64_t admission_decision_cost(const SparkModelDriverAdmissionDecision *d)
{
    uint64_t terms[5] = {
        d->estimated_queue_delay_ns,
        d->estimated_service_time_ns,
        ((uint64_t)d->private_queue_pressure) << 20u,
        d->host_staging_bytes > (UINT64_MAX >> 2u) ? UINT64_MAX : (d->host_staging_bytes << 2u),
        d->device_memcpy_bytes
    };
    uint64_t c = d->endpoint_cost;
    for (uint32_t i = 0u; i < 5u; ++i)
        c = terms[i] > UINT64_MAX - c ? UINT64_MAX : c + terms[i];
    return d->residency_match_score > c ? 0u : c - d->residency_match_score;
}

static bool try_reserve_inflight(
    SparkOrchestrator *orchestrator,
    const OrchEndpoint *endpoint)
{
    OrchDriver *drv = &orchestrator->drivers[endpoint->driver_handle];
    atomic_uint_fast64_t *prog_out = &drv->program_outstanding[endpoint->program_index];
    uint_fast64_t cur = atomic_load_explicit(prog_out, memory_order_relaxed);

    if (atomic_load_explicit(&orchestrator->closing, memory_order_acquire)) return false;
    while (cur < endpoint->program->max_inflight) {
        if (atomic_compare_exchange_weak_explicit(
                prog_out, &cur, cur + 1u, memory_order_acq_rel, memory_order_relaxed)) {
            atomic_fetch_add_explicit(&drv->outstanding, 1u, memory_order_seq_cst);
            if (atomic_load_explicit(&orchestrator->closing, memory_order_seq_cst)) {
                release_inflight(drv, endpoint->program_index);
                return false;
            }
            return true;
        }
    }
    return false;
}

static bool evaluate_endpoint_admission(
    SparkOrchestrator *orch,
    const OrchEndpoint *ep,
    const SparkModelDriverFrame *frame,
    SparkModelDriverAdmissionDecision *decision_out)
{
    OrchDriver *drv = &orch->drivers[ep->driver_handle];
    SparkModelDriverAdmissionRequest req;

    if (atomic_load_explicit(&drv->program_outstanding[ep->program_index],
            memory_order_relaxed) >= ep->program->max_inflight) {
        return false;
    }
    SparkAdmissionRequestFromFrame(ep->program->program_id, frame, frame->cache_lanes, 0u, &req);
    if (!req.new_token_count && !(frame->flags & SPARK_MODEL_DRIVER_FRAME_FLAG_CACHE_PUBLISH))
        req.new_token_count = 1u;
    memset(decision_out, 0, sizeof(*decision_out));
    if (drv->loaded_driver.interface->admit(drv->driver_instance, &req, decision_out)  ||
    	!SparkModelDriverAdmissionDecisionIsValid(decision_out)) {
        return false;
    }
    return decision_out->accepted != 0u;
}

static SparkStatus reserve_route_endpoint(
    SparkOrchestrator *orchestrator,
    OrchRoute *route,
    const SparkModelDriverFrame *frame,
    OrchEndpoint **reserved_endpoint,
    SparkModelDriverAdmissionDecision *reserved_decision)
{
    uint_fast32_t start =
        atomic_fetch_add_explicit(&route->next_endpoint, 1u, memory_order_relaxed);
    uint32_t best_idx = 0u;
    bool best_valid = false;
    uint64_t best_cost = UINT64_MAX;

    memset(reserved_decision, 0, sizeof(*reserved_decision));
    for (uint32_t attempt = 0u; attempt < route->endpoint_count; ++attempt) {
        uint32_t rel_idx = (uint32_t)((start + attempt) % route->endpoint_count);
        OrchEndpoint *ep =
            &orchestrator->route_endpoints[route->first_endpoint + rel_idx];
        SparkModelDriverAdmissionDecision dec;
        uint64_t cost;

        if (!evaluate_endpoint_admission(orchestrator, ep, frame, &dec)) continue;
        cost = admission_decision_cost(&dec);
        if (!best_valid || cost < best_cost) {
            best_idx = rel_idx;
            best_valid = true;
            best_cost = cost;
            *reserved_decision = dec;
        }
    }
    if (!best_valid) SPARK_FAIL(SPARK_STATUS_BUSY);
    *reserved_endpoint =
        &orchestrator->route_endpoints[route->first_endpoint + best_idx];
    if (!try_reserve_inflight(orchestrator, *reserved_endpoint)) {
        *reserved_endpoint = 0;
        SPARK_FAIL(SPARK_STATUS_BUSY);
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkOrchestratorSubmit(
    SparkOrchestrator *orchestrator,
    SparkOrchestratorRouteHandle route_handle,
    SparkModelDriverFrame *frame)
{
    OrchRoute *route;
    SparkModelDriverFrame saved;
    uint32_t limit;

    if (!orchestrator || !frame || route_handle >= orchestrator->route_count)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (atomic_load_explicit(&orchestrator->closing, memory_order_acquire))
        SPARK_FAIL(SPARK_STATUS_BUSY);
    route = &orchestrator->routes[route_handle];
    if (!route->active || !route->endpoint_count) SPARK_FAIL(SPARK_STATUS_ROUTE_NOT_FOUND);
    saved = *frame;
    saved.flags &= ~SPARK_MODEL_DRIVER_FRAME_FLAG_DRIVER_DISPATCH_SLOT_VALID;
    limit = route->endpoint_count + 1u;
    for (uint32_t retry = 0u; retry < limit; ++retry) {
        OrchEndpoint *ep = 0;
        OrchDriver *drv;
        SparkModelDriverAdmissionDecision dec;
        SparkStatus status;

        *frame = saved;
        status = reserve_route_endpoint(orchestrator, route, frame, &ep, &dec);
        if (status != SPARK_STATUS_OK) return status;
        drv = &orchestrator->drivers[ep->driver_handle];
        status = SparkModelDriverApplyAdmissionDecision(&dec, frame);
        if (status == SPARK_STATUS_OK) {
            status = ep->program->submit(drv->driver_instance, frame);
            if (status == SPARK_STATUS_OK) return SPARK_STATUS_OK;
        }
        release_inflight(drv, ep->program_index);
        if (status != SPARK_STATUS_BUSY) return status;
    }
    SPARK_FAIL(SPARK_STATUS_BUSY);
}

uint64_t SparkOrchestratorGetDriverOutstanding(
    const SparkOrchestrator *orchestrator,
    SparkOrchestratorDriverHandle driver_handle)
{
    if (!orchestrator || driver_handle >= orchestrator->driver_count ||
        !atomic_load_explicit(&orchestrator->drivers[driver_handle].active, memory_order_acquire)) {
        return UINT64_MAX;
    }
    return atomic_load_explicit(
        &orchestrator->drivers[driver_handle].outstanding, memory_order_acquire);
}

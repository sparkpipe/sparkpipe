#include "sparkpipe/spark_orchestrator.h"
#include "sparkpipe/spark_error_site.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include "spark_filesystem.h"
#include "sparkpipe/spark_model_driver_support.h"

typedef struct SparkOrchestratorNode {
    bool active;
    char node_id[SPARK_ORCHESTRATOR_NAME_BYTES];
    char target[SPARK_ORCHESTRATOR_TARGET_BYTES];
    void *node_context;
} SparkOrchestratorNode;

typedef struct OrchDoneCtx {
    struct SparkOrchestrator *orchestrator;
    SparkOrchestratorDriverHandle driver_handle;
} OrchDoneCtx;

typedef struct SparkOrchestratorDriver {
    bool active;
    SparkOrchestratorNodeHandle node_handle;
    SparkLoadedModelDriver loaded_driver;
    void *driver_instance;
    atomic_uint_fast64_t outstanding;
    atomic_uint_fast64_t *program_outstanding;
    OrchDoneCtx completion_context;
} SparkOrchestratorDriver;

typedef struct SparkOrchestratorRouteEndpoint {
    SparkOrchestratorDriverHandle driver_handle;
    uint32_t program_index;
    const SparkModelDriverProgramDescriptor *program;
} SparkOrchestratorRouteEndpoint;

typedef struct SparkOrchestratorRoute {
    bool active;
    char model_id[SPARK_ORCHESTRATOR_NAME_BYTES];
    char model_revision[SPARK_ORCHESTRATOR_NAME_BYTES];
    char stage_name[SPARK_ORCHESTRATOR_NAME_BYTES];
    char program_name[SPARK_ORCHESTRATOR_NAME_BYTES];
    uint32_t first_endpoint;
    uint32_t endpoint_count;
    atomic_uint_fast32_t next_endpoint;
} SparkOrchestratorRoute;

typedef struct OrchRouteKey {
    const char *model_id;
    const char *model_revision;
    const char *stage_name;
    const char *program_name;
} OrchRouteKey;

typedef struct OrchShaPair {
    const char *model_sha;
    const char *program_sha;
} OrchShaPair;

struct SparkOrchestrator {
    SparkOrchestratorConfiguration configuration;
    SparkOrchestratorNode *nodes;
    SparkOrchestratorDriver *drivers;
    SparkOrchestratorRoute *routes;
    SparkOrchestratorRouteEndpoint *route_endpoints;
    uint32_t node_count;
    uint32_t driver_count;
    uint32_t route_count;
    uint32_t route_endpoint_count;
};

static void OrchDecCounter(atomic_uint_fast64_t *counter)
{
    uint_fast64_t cur = atomic_load_explicit(counter, memory_order_relaxed);
    while (cur != 0u && !atomic_compare_exchange_weak_explicit(
        counter, &cur, cur - 1u, memory_order_release, memory_order_relaxed)) {
    }
}

static void OrchReleaseSlot(SparkOrchestratorDriver *driver, uint32_t program_index)
{
    OrchDecCounter(&driver->program_outstanding[program_index]);
    OrchDecCounter(&driver->outstanding);
}

static void OrchDriverDone(void *completion_context, const SparkModelDriverCompletion *completion)
{
    OrchDoneCtx *ctx = (OrchDoneCtx *)completion_context;
    SparkOrchestrator *orch;
    SparkOrchestratorDriver *driver;
    const SparkModelDriverDescriptor *desc;
    uint32_t i;
    if (ctx == 0 || completion == 0) return;
    orch = ctx->orchestrator;
    if (orch == 0 || ctx->driver_handle >= orch->driver_count) return;
    driver = &orch->drivers[ctx->driver_handle];
    desc = driver->loaded_driver.interface->descriptor;
    for (i = 0u; i < desc->program_count; ++i) {
        if (desc->programs[i].program_id == completion->program_id) {
            OrchReleaseSlot(driver, i);
            break;
        }
    }
    if (orch->configuration.completion_function != 0)
        orch->configuration.completion_function(orch->configuration.completion_context, completion);
}

SparkStatus SparkCreateOrchestrator(const SparkOrchestratorConfiguration *cfg, SparkOrchestrator **orchestrator)
{
    SparkOrchestrator *orch;
    if (cfg == 0 || orchestrator == 0 || cfg->node_capacity == 0u || cfg->driver_capacity == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (cfg->route_capacity == 0u || cfg->route_endpoint_capacity == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *orchestrator = 0;
    orch = (SparkOrchestrator *)calloc(1u, sizeof(*orch));
    if (orch == 0) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    orch->nodes = (SparkOrchestratorNode *)calloc(cfg->node_capacity, sizeof(*orch->nodes));
    orch->drivers = (SparkOrchestratorDriver *)calloc(cfg->driver_capacity, sizeof(*orch->drivers));
    orch->routes = (SparkOrchestratorRoute *)calloc(cfg->route_capacity, sizeof(*orch->routes));
    orch->route_endpoints = (SparkOrchestratorRouteEndpoint *)calloc(
        cfg->route_endpoint_capacity, sizeof(*orch->route_endpoints));
    if (orch->nodes == 0 || orch->drivers == 0 || orch->routes == 0 || orch->route_endpoints == 0) {
        SparkDestroyOrchestrator(orch);
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    orch->configuration = *cfg;
    *orchestrator = orch;
    return SPARK_STATUS_OK;
}

void SparkDestroyOrchestrator(SparkOrchestrator *orchestrator)
{
    uint32_t i;
    if (orchestrator == 0) return;
    for (i = orchestrator->driver_count; i != 0u; --i) {
        SparkOrchestratorDriver *d = &orchestrator->drivers[i - 1u];
        if (!d->active || d->loaded_driver.interface == 0) continue;
        d->loaded_driver.interface->destroy(d->driver_instance);
        d->driver_instance = 0;
        free(d->program_outstanding);
        d->program_outstanding = 0;
        SparkUnloadModelDriver(&d->loaded_driver);
        d->active = false;
    }
    free(orchestrator->route_endpoints);
    free(orchestrator->routes);
    free(orchestrator->drivers);
    free(orchestrator->nodes);
    free(orchestrator);
}

SparkStatus SparkOrchestratorAddNode(SparkOrchestrator *orchestrator, const char *node_id, const char *target,
    void *node_context, SparkOrchestratorNodeHandle *node_handle)
{
    uint32_t i;
    SparkOrchestratorNode *node;
    SparkStatus status;
    if (orchestrator == 0 || node_id == 0 || target == 0 || node_handle == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (node_id[0] == '\0' || target[0] == '\0') SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (orchestrator->route_count != 0u) SPARK_FAIL(SPARK_STATUS_BUSY);
    if (orchestrator->node_count >= orchestrator->configuration.node_capacity)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    for (i = 0u; i < orchestrator->node_count; ++i)
        if (strcmp(orchestrator->nodes[i].node_id, node_id) == 0) SPARK_FAIL(SPARK_STATUS_DUPLICATE);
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

static SparkStatus OrchCreateInstance(SparkOrchestrator *orch, const SparkOrchestratorNode *node,
    SparkOrchestratorDriver *driver, char *err_buf, uint32_t err_bytes)
{
    SparkModelDriverCreateRequest req;
    SparkStatus status;
    driver->completion_context.orchestrator = orch;
    driver->completion_context.driver_handle = orch->driver_count;
    SparkModelDriverInitializeCreateRequest(&req);
    req.node_id = node->node_id;
    req.node_target = node->target;
    req.node_context = node->node_context;
    req.completion_function = OrchDriverDone;
    req.completion_context = &driver->completion_context;
    status = driver->loaded_driver.interface->create(&req, &driver->driver_instance);
    if (status != SPARK_STATUS_OK) {
        SparkSetError(err_buf, err_bytes, "driver instance creation failed with %s", SparkStatusToString(status));
        free(driver->program_outstanding);
        driver->program_outstanding = 0;
        SparkUnloadModelDriver(&driver->loaded_driver);
        memset(driver, 0, sizeof(*driver));
    }
    return status;
}

SparkStatus SparkOrchestratorAttachDriver(SparkOrchestrator *orchestrator, SparkOrchestratorNodeHandle node_handle,
    const char *driver_path, SparkOrchestratorDriverHandle *driver_handle, char *error_buffer,
    uint32_t error_buffer_bytes)
{
    SparkOrchestratorNode *node;
    SparkOrchestratorDriver *driver;
    SparkStatus status;
    uint32_t i, prog_count;
    if (orchestrator == 0 || driver_path == 0 || driver_handle == 0 || node_handle >= orchestrator->node_count)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (orchestrator->route_count != 0u) {
        SparkSetError(error_buffer, error_buffer_bytes, "drivers must be attached before routes are resolved");
        SPARK_FAIL(SPARK_STATUS_BUSY);
    }
    if (orchestrator->driver_count >= orchestrator->configuration.driver_capacity)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    node = &orchestrator->nodes[node_handle];
    if (!node->active) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    driver = &orchestrator->drivers[orchestrator->driver_count];
    SparkLoadedModelDriverReset(&driver->loaded_driver);
    status = SparkLoadModelDriver(driver_path, node->target, &driver->loaded_driver, error_buffer, error_buffer_bytes);
    if (status != SPARK_STATUS_OK) return status;
    prog_count = driver->loaded_driver.interface->descriptor->program_count;
    driver->program_outstanding = (atomic_uint_fast64_t *)calloc(prog_count, sizeof(*driver->program_outstanding));
    if (driver->program_outstanding == 0) {
        SparkUnloadModelDriver(&driver->loaded_driver);
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    for (i = 0u; i < prog_count; ++i) atomic_init(&driver->program_outstanding[i], 0u);
    status = OrchCreateInstance(orchestrator, node, driver, error_buffer, error_buffer_bytes);
    if (status != SPARK_STATUS_OK) return status;
    driver->node_handle = node_handle;
    atomic_init(&driver->outstanding, 0u);
    driver->active = true;
    *driver_handle = orchestrator->driver_count++;
    return SPARK_STATUS_OK;
}

static bool OrchRouteMatches(const SparkOrchestratorRoute *r, const OrchRouteKey *key)
{
    if (!r->active || strcmp(r->model_id, key->model_id) != 0) return false;
    if (strcmp(r->model_revision, key->model_revision) != 0) return false;
    return strcmp(r->stage_name, key->stage_name) == 0 && strcmp(r->program_name, key->program_name) == 0;
}

static bool OrchDescMatches(const SparkModelDriverDescriptor *d, const OrchRouteKey *key)
{
    return strcmp(d->model_id, key->model_id) == 0 && strcmp(d->model_revision, key->model_revision) == 0 &&
        strcmp(d->stage_name, key->stage_name) == 0;
}

static SparkOrchestratorRoute *OrchFindRoute(
    SparkOrchestrator *orch, const OrchRouteKey *key, SparkOrchestratorRouteHandle *handle)
{
    uint32_t i;
    for (i = 0u; i < orch->route_count; ++i) {
        if (OrchRouteMatches(&orch->routes[i], key)) {
            if (handle != 0) *handle = i;
            return &orch->routes[i];
        }
    }
    return 0;
}

static SparkStatus OrchCountEndpoints(
    SparkOrchestrator *orch, const OrchRouteKey *key, OrchShaPair *sha, uint32_t *count_out)
{
    uint32_t i, count = 0u;
    sha->model_sha = 0;
    sha->program_sha = 0;
    for (i = 0u; i < orch->driver_count; ++i) {
        SparkOrchestratorDriver *drv = &orch->drivers[i];
        const SparkModelDriverDescriptor *desc;
        if (!drv->active) continue;
        desc = drv->loaded_driver.interface->descriptor;
        if (!OrchDescMatches(desc, key)) continue;
        if (SparkFindLoadedDriverProgram(&drv->loaded_driver, key->program_name) == 0) continue;
        if (sha->model_sha == 0) {
            sha->model_sha = desc->model_description_sha256;
            sha->program_sha = desc->compiled_program_sha256;
        } else if (strcmp(sha->model_sha, desc->model_description_sha256) != 0 ||
            strcmp(sha->program_sha, desc->compiled_program_sha256) != 0) {
            fprintf(stderr,
                "spark_orchestrator mixed_versions model_id=%s revision=%s stage=%s program=%s "
                "first_model_sha=%s driver_model_sha=%s first_program_sha=%s driver_program_sha=%s\n",
                key->model_id, key->model_revision, key->stage_name, key->program_name,
                sha->model_sha, desc->model_description_sha256, sha->program_sha, desc->compiled_program_sha256);
            SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
        }
        count += 1u;
    }
    *count_out = count;
    return SPARK_STATUS_OK;
}

static SparkStatus OrchPopulateRoute(SparkOrchestrator *orch, SparkOrchestratorRoute *route,
    const OrchRouteKey *key, const OrchShaPair *sha)
{
    SparkStatus status;
    uint32_t i;
    status = SparkCopyString(route->model_id, sizeof(route->model_id), key->model_id);
    if (status != SPARK_STATUS_OK) return status;
    status = SparkCopyString(route->model_revision, sizeof(route->model_revision), key->model_revision);
    if (status != SPARK_STATUS_OK) return status;
    status = SparkCopyString(route->stage_name, sizeof(route->stage_name), key->stage_name);
    if (status != SPARK_STATUS_OK) return status;
    status = SparkCopyString(route->program_name, sizeof(route->program_name), key->program_name);
    if (status != SPARK_STATUS_OK) return status;
    route->first_endpoint = orch->route_endpoint_count;
    route->endpoint_count = 0u;
    atomic_init(&route->next_endpoint, 0u);
    for (i = 0u; i < orch->driver_count; ++i) {
        SparkOrchestratorDriver *drv = &orch->drivers[i];
        const SparkModelDriverDescriptor *desc;
        const SparkModelDriverProgramDescriptor *prog;
        SparkOrchestratorRouteEndpoint *ep;
        if (!drv->active) continue;
        desc = drv->loaded_driver.interface->descriptor;
        if (!OrchDescMatches(desc, key)) continue;
        if (strcmp(desc->model_description_sha256, sha->model_sha) != 0 ||
            strcmp(desc->compiled_program_sha256, sha->program_sha) != 0) continue;
        prog = SparkFindLoadedDriverProgram(&drv->loaded_driver, key->program_name);
        if (prog == 0) continue;
        ep = &orch->route_endpoints[orch->route_endpoint_count++];
        ep->driver_handle = i;
        ep->program_index = (uint32_t)(prog - desc->programs);
        ep->program = prog;
        route->endpoint_count += 1u;
    }
    return SPARK_STATUS_OK;
}

static bool OrchKeyValid(const OrchRouteKey *key)
{
    if (key->model_id == 0 || key->model_revision == 0 || key->stage_name == 0 || key->program_name == 0)
        return false;
    return key->model_id[0] != '\0' && key->model_revision[0] != '\0' &&
        key->stage_name[0] != '\0' && key->program_name[0] != '\0';
}

SparkStatus SparkOrchestratorResolveRoute(SparkOrchestrator *orchestrator, const char *model_id,
    const char *model_revision, const char *stage_name, const char *program_name,
    SparkOrchestratorRouteHandle *route_handle)
{
    OrchRouteKey key = { model_id, model_revision, stage_name, program_name };
    OrchShaPair sha;
    SparkOrchestratorRoute *route;
    uint32_t endpoint_count = 0u;
    SparkStatus status;
    if (orchestrator == 0 || route_handle == 0 || !OrchKeyValid(&key)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (OrchFindRoute(orchestrator, &key, route_handle) != 0) return SPARK_STATUS_OK;
    if (orchestrator->route_count >= orchestrator->configuration.route_capacity)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    status = OrchCountEndpoints(orchestrator, &key, &sha, &endpoint_count);
    if (status != SPARK_STATUS_OK) return status;
    if (endpoint_count == 0u) {
        fprintf(stderr, "spark_orchestrator route_not_found model_id=%s revision=%s stage=%s program=%s drivers=%u\n",
            model_id, model_revision, stage_name, program_name, orchestrator->driver_count);
        SPARK_FAIL(SPARK_STATUS_ROUTE_NOT_FOUND);
    }
    if (endpoint_count > orchestrator->configuration.route_endpoint_capacity - orchestrator->route_endpoint_count)
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    route = &orchestrator->routes[orchestrator->route_count];
    status = OrchPopulateRoute(orchestrator, route, &key, &sha);
    if (status != SPARK_STATUS_OK) return status;
    route->active = true;
    *route_handle = orchestrator->route_count++;
    return SPARK_STATUS_OK;
}

static void OrchBuildAdmit(const SparkOrchestratorRouteEndpoint *endpoint, const SparkModelDriverFrame *frame,
    SparkModelDriverAdmissionRequest *request)
{
    memset(request, 0, sizeof(*request));
    request->descriptor_bytes = sizeof(*request);
    request->program_id = endpoint->program->program_id;
    request->request_id = frame->request_id;
    request->sequence_id = frame->sequence_id;
    request->sequence_position = frame->sequence_position;
    request->deadline_time_ns = frame->deadline_time_ns;
    request->active_slot_count = frame->active_slot_count;
    request->new_token_count = frame->new_token_count != 0u ? frame->new_token_count : 1u;
    request->priority = frame->priority;
    request->frame_flags = frame->flags;
    request->residency = frame->residency;
}

static uint64_t OrchAdmitCost(const SparkModelDriverAdmissionDecision *decision)
{
    uint64_t cost = decision->endpoint_cost + decision->estimated_queue_delay_ns;
    cost += decision->estimated_service_time_ns + (((uint64_t)decision->private_queue_pressure) << 20u);
    cost += (decision->host_staging_bytes << 2u) + decision->device_memcpy_bytes;
    return decision->residency_match_score > cost ? 0u : cost - decision->residency_match_score;
}

static bool OrchReserveSlot(SparkOrchestrator *orch, const SparkOrchestratorRouteEndpoint *endpoint)
{
    SparkOrchestratorDriver *drv = &orch->drivers[endpoint->driver_handle];
    atomic_uint_fast64_t *slot = &drv->program_outstanding[endpoint->program_index];
    uint_fast64_t cur = atomic_load_explicit(slot, memory_order_relaxed);
    while (cur < endpoint->program->max_inflight) {
        if (atomic_compare_exchange_weak_explicit(
            slot, &cur, cur + 1u, memory_order_acquire, memory_order_relaxed)) {
            atomic_fetch_add_explicit(&drv->outstanding, 1u, memory_order_relaxed);
            return true;
        }
    }
    return false;
}

static bool OrchEvalEndpoint(SparkOrchestrator *orch, const SparkOrchestratorRouteEndpoint *ep,
    const SparkModelDriverFrame *frame, SparkModelDriverAdmissionDecision *dec_out)
{
    SparkOrchestratorDriver *drv = &orch->drivers[ep->driver_handle];
    SparkModelDriverAdmissionRequest req;
    SparkStatus status;
    if (atomic_load_explicit(&drv->program_outstanding[ep->program_index], memory_order_relaxed) >=
        ep->program->max_inflight)
        return false;
    OrchBuildAdmit(ep, frame, &req);
    memset(dec_out, 0, sizeof(*dec_out));
    status = drv->loaded_driver.interface->admit(drv->driver_instance, &req, dec_out);
    return status == SPARK_STATUS_OK &&
        SparkModelDriverAdmissionDecisionIsValid(dec_out) != 0u && dec_out->accepted != 0u;
}

static SparkStatus OrchReserveEp(SparkOrchestrator *orch, SparkOrchestratorRoute *route,
    const SparkModelDriverFrame *frame, SparkOrchestratorRouteEndpoint **ep_out,
    SparkModelDriverAdmissionDecision *dec_out)
{
    uint_fast32_t start = atomic_fetch_add_explicit(&route->next_endpoint, 1u, memory_order_relaxed);
    uint32_t i, best_idx = 0u;
    bool found = false;
    uint64_t best_cost = UINT64_MAX;
    memset(dec_out, 0, sizeof(*dec_out));
    for (i = 0u; i < route->endpoint_count; ++i) {
        uint32_t idx = (uint32_t)((start + i) % route->endpoint_count);
        SparkOrchestratorRouteEndpoint *ep = &orch->route_endpoints[route->first_endpoint + idx];
        SparkModelDriverAdmissionDecision dec;
        uint64_t cost;
        if (!OrchEvalEndpoint(orch, ep, frame, &dec)) continue;
        cost = OrchAdmitCost(&dec);
        if (!found || cost < best_cost) {
            best_idx = idx;
            found = true;
            best_cost = cost;
            *dec_out = dec;
        }
    }
    if (!found) SPARK_FAIL(SPARK_STATUS_BUSY);
    *ep_out = &orch->route_endpoints[route->first_endpoint + best_idx];
    if (!OrchReserveSlot(orch, *ep_out)) {
        *ep_out = 0;
        SPARK_FAIL(SPARK_STATUS_BUSY);
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkOrchestratorSubmit(SparkOrchestrator *orchestrator, SparkOrchestratorRouteHandle route_handle,
    SparkModelDriverFrame *frame)
{
    SparkOrchestratorRoute *route;
    uint32_t retry, base_flags, base_slot;
    uint64_t base_gen, base_c0, base_c1;
    if (orchestrator == 0 || frame == 0 || route_handle >= orchestrator->route_count)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    route = &orchestrator->routes[route_handle];
    if (!route->active || route->endpoint_count == 0u) SPARK_FAIL(SPARK_STATUS_ROUTE_NOT_FOUND);
    base_flags = frame->flags & ~SPARK_MODEL_DRIVER_FRAME_FLAG_DRIVER_DISPATCH_SLOT_VALID;
    base_slot = frame->driver_dispatch_slot;
    base_gen = frame->driver_dispatch_generation;
    base_c0 = frame->driver_dispatch_cookie0;
    base_c1 = frame->driver_dispatch_cookie1;
    for (retry = 0u; retry < route->endpoint_count + 1u; ++retry) {
        SparkOrchestratorRouteEndpoint *ep = 0;
        SparkOrchestratorDriver *drv;
        SparkModelDriverAdmissionDecision dec;
        SparkStatus status;
        frame->flags = base_flags;
        frame->driver_dispatch_slot = base_slot;
        frame->driver_dispatch_generation = base_gen;
        frame->driver_dispatch_cookie0 = base_c0;
        frame->driver_dispatch_cookie1 = base_c1;
        status = OrchReserveEp(orchestrator, route, frame, &ep, &dec);
        if (status != SPARK_STATUS_OK) return status;
        drv = &orchestrator->drivers[ep->driver_handle];
        status = SparkModelDriverApplyAdmissionDecision(&dec, frame);
        if (status != SPARK_STATUS_OK) {
            OrchReleaseSlot(drv, ep->program_index);
            return status;
        }
        status = ep->program->submit(drv->driver_instance, frame);
        if (status == SPARK_STATUS_OK) return SPARK_STATUS_OK;
        OrchReleaseSlot(drv, ep->program_index);
        if (status != SPARK_STATUS_BUSY) return status;
    }
    SPARK_FAIL(SPARK_STATUS_BUSY);
}

uint64_t SparkOrchestratorGetDriverOutstanding(
    const SparkOrchestrator *orchestrator, SparkOrchestratorDriverHandle driver_handle)
{
    if (orchestrator == 0 || driver_handle >= orchestrator->driver_count ||
        !orchestrator->drivers[driver_handle].active)
        return UINT64_MAX;
    return atomic_load_explicit(&orchestrator->drivers[driver_handle].outstanding, memory_order_acquire);
}

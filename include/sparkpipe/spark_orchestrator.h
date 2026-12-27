#ifndef SPARKPIPE_SPARK_ORCHESTRATOR_H
#define SPARKPIPE_SPARK_ORCHESTRATOR_H

#include <stdint.h>

#include "sparkpipe/spark_driver_loader.h"
#include "sparkpipe/spark_model_driver.h"
#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARK_ORCHESTRATOR_NAME_BYTES 128u
#define SPARK_ORCHESTRATOR_TARGET_BYTES 128u

typedef uint32_t SparkOrchestratorNodeHandle;
typedef uint32_t SparkOrchestratorDriverHandle;
typedef uint32_t SparkOrchestratorRouteHandle;

typedef struct SparkOrchestratorConfiguration {
    uint32_t node_capacity;
    uint32_t driver_capacity;
    uint32_t route_capacity;
    uint32_t route_endpoint_capacity;
    SparkModelDriverCompletionFunction completion_function;
    void *completion_context;
} SparkOrchestratorConfiguration;

typedef struct SparkOrchestratorAttachArgs {
    SparkOrchestratorNodeHandle node_handle;
    const char *driver_path;
    char *error_buffer;
    uint32_t error_buffer_bytes;
} SparkOrchestratorAttachArgs;

typedef struct SparkOrchestratorRouteKey {
    const char *model_id;
    const char *model_revision;
    const char *stage_name;
    const char *program_name;
} SparkOrchestratorRouteKey;

typedef struct SparkOrchestrator SparkOrchestrator;

SparkStatus SparkCreateOrchestrator(
    const SparkOrchestratorConfiguration *configuration,
    SparkOrchestrator **orchestrator);
void SparkDestroyOrchestrator(SparkOrchestrator *orchestrator);
SparkStatus SparkOrchestratorAddNode(SparkOrchestrator *orchestrator,
    const char *node_id, const char *target,
    void *node_context, SparkOrchestratorNodeHandle *node_handle);
SparkStatus SparkOrchestratorBindDriver(SparkOrchestrator *orchestrator,
    const SparkOrchestratorAttachArgs *args,
    SparkOrchestratorDriverHandle *driver_handle);
SparkStatus SparkOrchestratorBindRoute(SparkOrchestrator *orchestrator,
    const SparkOrchestratorRouteKey *key,
    SparkOrchestratorRouteHandle *route_handle);
SparkStatus SparkOrchestratorSubmit(SparkOrchestrator *orchestrator,
    SparkOrchestratorRouteHandle route_handle,
    SparkModelDriverFrame *frame);
uint64_t SparkOrchestratorGetDriverOutstanding(
    const SparkOrchestrator *orchestrator,
    SparkOrchestratorDriverHandle driver_handle);

#define SparkOrchestratorAttachDriver(orch, node, path, out_h, err_buf, err_n) \
    SparkOrchestratorBindDriver((orch), \
        &(const SparkOrchestratorAttachArgs){(node), (path), (err_buf), (err_n)}, \
        (out_h))

#define SparkOrchestratorResolveRoute(orch, mid, rev, stg, prog, out_h) \
    SparkOrchestratorBindRoute((orch), \
        &(const SparkOrchestratorRouteKey){(mid), (rev), (stg), (prog)}, \
        (out_h))

#ifdef __cplusplus
}
#endif

#endif

#include <inttypes.h>
static uint32_t RouteIsIdleState(uint32_t state) {
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_IDLE || state == SPARK_MODEL_RESIDENTD_ROUTE_RESERVED) {
        return 1u;
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_RESOLVING || state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER) {
        return 1u;
    }
    return 0u;
}

static uint32_t RouteBudgetReady(const SparkModelResidentdAdapterBudget *budget) {
    if (budget == 0 || budget->allowed == 0u || budget->refused != 0u) {
        return 0u;
    }
    if (budget->serial != 0u && budget->ops != 0u) {
        return 0u;
    }
    return 1u;
}

static uint32_t RouteNeedsWaitCancel(
    const SparkModelResidentdRuntime *runtime, const SparkModelResidentdRoute *route) {
    if (route->transport_cancelled != 0u) {
        return 0u;
    }
    if (route->deadline_expired != 0u || route->abandoned != 0u) {
        return 1u;
    }
    if (runtime->client.fd < 0 || route->client_generation != runtime->client.generation) {
        return 1u;
    }
    return 0u;
}

static SparkStatus RouteCancelWait(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, uint32_t state) {
    uint32_t is_input = state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT ? 1u : 0u;
    const char *wait_name = is_input != 0u ? "input" : "output";
    SparkStatus cancel_status = SPARK_STATUS_OK;
    if (is_input != 0u) {
        cancel_status = SparkHiddenTransportCancel(runtime->input_transport, &route->input_packet);
    } else {
        cancel_status = SparkHiddenTransportCancel(runtime->output_transport, &route->output_packet);
    }
    fprintf(stderr, "ROUTE-TRANSPORT-CANCEL id=%" PRIu64 " wait=%s abandoned=%u deadline=%u status=%s\n",
        route->submission_id, wait_name,
        route->abandoned, route->deadline_expired, SparkStatusToString(cancel_status));
    if (cancel_status == SPARK_STATUS_BUSY) {
        pthread_mutex_lock(&runtime->mutex);
        route->transport_cancelled = 0u;
        pthread_mutex_unlock(&runtime->mutex);
    }
    return cancel_status;
}

static SparkStatus RouteHandleWait(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, uint32_t state) {
    uint32_t cancel = 0u;
    SparkStatus status = SPARK_STATUS_OK;
    pthread_mutex_lock(&runtime->mutex);
    if (route->active != 0u && route->state == state) {
        status = SparkModelResidentdExpireTransportRouteLocked(runtime, route, state);
        if (RouteNeedsWaitCancel(runtime, route) != 0u) {
            route->transport_cancelled = 1u;
            route->deadline_wait_state = state;
            cancel = 1u;
        }
    }
    pthread_mutex_unlock(&runtime->mutex);
    if (cancel != 0u) {
        SparkStatus cancel_status = RouteCancelWait(runtime, route, state);
        if (cancel_status == SPARK_STATUS_BUSY) {
            return SPARK_STATUS_OK;
        }
        if (cancel_status != SPARK_STATUS_OK) {
            SPARK_RETURN(cancel_status);
        }
    }
    if (status != SPARK_STATUS_CAPACITY_EXCEEDED) {
        SPARK_RETURN(status);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus RouteHandlePrep(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    SparkModelResidentdAdapterBudget *budget,
    uint32_t *again) {
    SparkStatus status = SPARK_STATUS_OK;
    if (RouteBudgetReady(budget) == 0u) {
        return SPARK_STATUS_OK;
    }
    status = SparkModelResidentdPrepareContinuation(runtime, route);
    if (status == SPARK_STATUS_BUSY) {
        budget->refused = 1u;
        return SPARK_STATUS_OK;
    }
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    budget->ops++;
    runtime->adapter_op_count++;
    SparkModelResidentdWake(runtime);
    *again = 1u;
    return SPARK_STATUS_OK;
}

static SparkStatus RouteHandleReadyInput(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, uint32_t state, uint32_t *again) {
    uint32_t cancelled = 0u;
    SparkStatus status = SparkModelResidentdCancelReadyRoute(runtime, route, state, &cancelled);
    if (cancelled != 0u) {
        *again = 1u;
        return SPARK_STATUS_OK;
    }
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    status = SparkModelResidentdPostTransport(runtime, route, 1u);
    if (status != SPARK_STATUS_OK && status != SPARK_STATUS_BUSY) {
        SPARK_RETURN(status);
    }
    return SPARK_STATUS_OK;
}

static void RouteRecordSubmitErr(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route, SparkStatus status) {
    pthread_mutex_lock(&runtime->mutex);
    if (route->active != 0u && route->state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_ADAPTER) {
        (void)SparkModelResidentdRemoveCommittedLocked(runtime, route);
        memset(&route->completion, 0, sizeof(route->completion));
        route->completion.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
        route->completion.descriptor_bytes = SPARK_MODEL_SERVING_COMPLETION_BYTES;
        route->completion.status = (uint32_t)status;
        route->completion.submission_id = route->submission.submission_id;
        route->completion.request_id = route->submission.request_id;
        route->completion.sequence_id = route->submission.sequence_id;
        route->completion.sequence_position = route->submission.sequence_position;
        route->completion.control_generation = route->submission.control_generation;
        route->completion.transaction_id = route->submission.transaction_id;
        route->completion.dispatch_generation = route->submission.dispatch_generation;
        route->completion.request_generation = route->submission.request_generation;
        route->completion.step_generation = route->submission.step_generation;
        route->completion.residency = route->submission.residency;
        route->state = SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION;
    }
    pthread_mutex_unlock(&runtime->mutex);
}

static SparkStatus RouteHandleReadyAdapter(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    SparkModelResidentdAdapterBudget *budget,
    uint32_t *again) {
    uint32_t cancelled = 0u;
    uint32_t submitted = 0u;
    SparkStatus status = SparkModelResidentdCancelReadyRoute(
        runtime, route, SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER, &cancelled);
    if (cancelled != 0u) {
        *again = 1u;
        return SPARK_STATUS_OK;
    }
    if (status != SPARK_STATUS_OK) {
        SPARK_RETURN(status);
    }
    if (RouteBudgetReady(budget) == 0u) {
        return SPARK_STATUS_OK;
    }
    status = SparkModelResidentdSubmitAdapter(runtime, route, &submitted);
    if (status == SPARK_STATUS_OK && submitted == 0u) {
        return SPARK_STATUS_OK;
    }
    if (status == SPARK_STATUS_BUSY) {
        budget->refused = 1u;
        return SPARK_STATUS_OK;
    }
    if (status != SPARK_STATUS_OK) {
        RouteRecordSubmitErr(runtime, route, status);
        return SPARK_STATUS_OK;
    }
    budget->ops++;
    runtime->adapter_op_count++;
    SparkModelResidentdWake(runtime);
    *again = 1u;
    return SPARK_STATUS_OK;
}

static SparkStatus RouteHandleReadyOutput(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route) {
    SparkStatus status = SparkModelResidentdPostTransport(runtime, route, 0u);
    if (status != SPARK_STATUS_OK && status != SPARK_STATUS_BUSY) {
        SPARK_RETURN(status);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus RouteHandleReadyDone(
    SparkModelResidentdRuntime *runtime, SparkModelResidentdRoute *route) {
    uint32_t failed = 0u;
    SparkStatus status = SPARK_STATUS_OK;
    pthread_mutex_lock(&runtime->mutex);
    if (route->active != 0u && route->completion.status != (uint32_t)SPARK_STATUS_OK) {
        failed = 1u;
    }
    pthread_mutex_unlock(&runtime->mutex);
    status = SparkModelResidentdFinishRoute(runtime, route);
    if (status == SPARK_STATUS_OK && failed != 0u) {
        status = SparkModelResidentdCheckLaneFatal(runtime);
    }
    SPARK_RETURN(status);
}

static SparkStatus RouteDispatchState(
    SparkModelResidentdRuntime *runtime,
    SparkModelResidentdRoute *route,
    SparkModelResidentdAdapterBudget *budget,
    uint32_t state,
    uint32_t *again) {
    if (RouteIsIdleState(state) != 0u) {
        return SPARK_STATUS_OK;
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_FAILED) {
        return SparkModelResidentdFinalizeFailedRoute(runtime, route);
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_CONTINUATION_PREPARING) {
        return RouteHandlePrep(runtime, route, budget, again);
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_INPUT || state == SPARK_MODEL_RESIDENTD_ROUTE_WAIT_OUTPUT) {
        return RouteHandleWait(runtime, route, state);
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_READY_INPUT) {
        return RouteHandleReadyInput(runtime, route, state, again);
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_READY_ADAPTER) {
        return RouteHandleReadyAdapter(runtime, route, budget, again);
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_READY_OUTPUT) {
        return RouteHandleReadyOutput(runtime, route);
    }
    if (state == SPARK_MODEL_RESIDENTD_ROUTE_READY_COMPLETION) {
        return RouteHandleReadyDone(runtime, route);
    }
    SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
}

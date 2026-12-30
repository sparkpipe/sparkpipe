#include <string.h>
#include "sparkpipe/spark_error_site.h"

#include "sparkpipe/spark_admission.h"

SparkStatus SparkAdmissionRequestFromSubmission(uint32_t program_id,
    const SparkModelServingSubmission *submission, const SparkModelDriverCacheLane *cache_lanes,
    uint32_t admission_flags, SparkModelDriverAdmissionRequest *request)
{
    if (submission == 0 || request == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(request, 0, sizeof(*request));
    request->descriptor_bytes = (uint32_t)sizeof(*request);
    request->program_id = program_id;
    request->submission_id = submission->submission_id;
    request->control_generation = submission->control_generation;
    request->transaction_id = submission->transaction_id;
    request->request_generation = submission->request_generation;
    request->step_generation = submission->step_generation;
    request->request_id = submission->request_id;
    request->sequence_id = submission->sequence_id;
    request->sequence_position = submission->sequence_position;
    request->deadline_time_ns = submission->deadline_time_ns;
    request->active_slot_count = submission->active_sequence_count;
    request->new_token_count = submission->new_token_count;
    request->priority = submission->priority;
    request->frame_flags = SparkModelServingSubmissionFrameFlags(submission);
    request->admission_flags = admission_flags;
    request->cache_lane_count = cache_lanes != 0 ? submission->active_sequence_count : 0u;
    request->cache_lanes = cache_lanes;
    request->residency = submission->residency;
    return SPARK_STATUS_OK;
}

SparkStatus SparkAdmissionRequestFromFrame(uint32_t program_id,
    const SparkModelDriverFrame *frame, const SparkModelDriverCacheLane *cache_lanes,
    uint32_t admission_flags, SparkModelDriverAdmissionRequest *request)
{
    if (frame == 0 || request == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    memset(request, 0, sizeof(*request));
    request->descriptor_bytes = (uint32_t)sizeof(*request);
    request->program_id = program_id;
    request->request_id = frame->request_id;
    request->sequence_id = frame->sequence_id;
    request->sequence_position = frame->sequence_position;
    request->deadline_time_ns = frame->deadline_time_ns;
    request->active_slot_count = frame->active_slot_count;
    request->new_token_count = frame->new_token_count;
    request->priority = frame->priority;
    request->frame_flags = frame->flags;
    request->admission_flags = admission_flags;
    request->cache_lane_count = frame->cache_lane_count;
    request->cache_lanes = cache_lanes != 0 ? cache_lanes : frame->cache_lanes;
    request->residency = frame->residency;
    if (request->cache_lanes != 0 && request->cache_lane_count != 0u) {
        uint64_t id = frame->request_id != 0u ? frame->request_id : 1u;
        uint64_t gen = frame->driver_dispatch_generation != 0u ? frame->driver_dispatch_generation : 1u;
        request->submission_id = frame->driver_dispatch_cookie1 != 0u ? frame->driver_dispatch_cookie1 : id;
        request->transaction_id = frame->driver_dispatch_cookie0 != 0u ? frame->driver_dispatch_cookie0 : id;
        request->control_generation = gen;
        request->request_generation = gen;
        request->step_generation = frame->sequence_position + 1u != 0u ? frame->sequence_position + 1u : 1u;
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkAdmissionEvaluate(const SparkModelDriverInterface *driver_interface,
    void *driver_instance, const SparkModelDriverAdmissionRequest *request, SparkModelDriverAdmissionDecision *decision)
{
    return SparkModelDriverEvaluateAdmission(driver_interface, driver_instance, request, decision);
}

SparkStatus SparkAdmissionEvaluateAndApply(const SparkModelDriverInterface *driver_interface,
    void *driver_instance, const SparkModelDriverAdmissionRequest *request,
    SparkModelDriverFrame *frame, SparkModelDriverAdmissionDecision *decision)
{
    SparkStatus status;

    status = SparkAdmissionEvaluate(driver_interface, driver_instance, request, decision);
    if (status != SPARK_STATUS_OK) return status;
    return SparkModelDriverApplyAdmissionDecision(decision, frame);
}

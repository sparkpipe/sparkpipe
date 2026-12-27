#include <string.h>
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_admission.h"

typedef struct SparkAdmissionCommonSpec {
    uint32_t program_id;
    uint64_t request_id;
    uint64_t sequence_id;
    uint32_t sequence_position;
    uint64_t deadline_time_ns;
    uint32_t active_slot_count;
    uint32_t new_token_count;
    uint32_t priority;
    uint32_t frame_flags;
    uint32_t admission_flags;
    uint32_t cache_lane_count;
    const SparkModelDriverCacheLane *cache_lanes;
    SparkModelDriverResidencyToken residency;
} SparkAdmissionCommonSpec;

static void spark_admission_init_request(
    SparkModelDriverAdmissionRequest *request, const SparkAdmissionCommonSpec *spec)
{
    memset(request, 0, sizeof(*request));
    request->descriptor_bytes = (uint32_t)sizeof(*request);
    request->program_id = spec->program_id;
    request->request_id = spec->request_id;
    request->sequence_id = spec->sequence_id;
    request->sequence_position = spec->sequence_position;
    request->deadline_time_ns = spec->deadline_time_ns;
    request->active_slot_count = spec->active_slot_count;
    request->new_token_count = spec->new_token_count;
    request->priority = spec->priority;
    request->frame_flags = spec->frame_flags;
    request->admission_flags = spec->admission_flags;
    request->cache_lane_count = spec->cache_lane_count;
    request->cache_lanes = spec->cache_lanes;
    request->residency = spec->residency;
}

SparkStatus SparkAdmissionRequestFromSubmission(uint32_t program_id,
    const SparkModelServingSubmission *submission, const SparkModelDriverCacheLane *cache_lanes,
    uint32_t admission_flags, SparkModelDriverAdmissionRequest *request)
{
    SparkAdmissionCommonSpec spec;

    if (submission == 0 || request == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    spec.program_id = program_id;
    spec.request_id = submission->request_id;
    spec.sequence_id = submission->sequence_id;
    spec.sequence_position = submission->sequence_position;
    spec.deadline_time_ns = submission->deadline_time_ns;
    spec.active_slot_count = submission->active_sequence_count;
    spec.new_token_count = submission->new_token_count;
    spec.priority = submission->priority;
    spec.frame_flags = SparkModelServingSubmissionFrameFlags(submission);
    spec.admission_flags = admission_flags;
    spec.cache_lane_count = cache_lanes != 0 ? submission->active_sequence_count : 0u;
    spec.cache_lanes = cache_lanes;
    spec.residency = submission->residency;
    spark_admission_init_request(request, &spec);
    request->submission_id = submission->submission_id;
    request->control_generation = submission->control_generation;
    request->transaction_id = submission->transaction_id;
    request->request_generation = submission->request_generation;
    request->step_generation = submission->step_generation;
    return SPARK_STATUS_OK;
}

SparkStatus SparkAdmissionRequestFromFrame(uint32_t program_id,
    const SparkModelDriverFrame *frame, const SparkModelDriverCacheLane *cache_lanes,
    uint32_t admission_flags, SparkModelDriverAdmissionRequest *request)
{
    SparkAdmissionCommonSpec spec;

    if (frame == 0 || request == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    spec.program_id = program_id;
    spec.request_id = frame->request_id;
    spec.sequence_id = frame->sequence_id;
    spec.sequence_position = frame->sequence_position;
    spec.deadline_time_ns = frame->deadline_time_ns;
    spec.active_slot_count = frame->active_slot_count;
    spec.new_token_count = frame->new_token_count;
    spec.priority = frame->priority;
    spec.frame_flags = frame->flags;
    spec.admission_flags = admission_flags;
    spec.cache_lane_count = frame->cache_lane_count;
    spec.cache_lanes = cache_lanes != 0 ? cache_lanes : frame->cache_lanes;
    spec.residency = frame->residency;
    spark_admission_init_request(request, &spec);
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
    SparkStatus status = SparkAdmissionEvaluate(driver_interface, driver_instance, request, decision);

    if (status != SPARK_STATUS_OK) {
        return status;
    }
    return SparkModelDriverApplyAdmissionDecision(decision, frame);
}

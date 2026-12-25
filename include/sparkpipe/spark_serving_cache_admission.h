#ifndef SPARK_SERVING_CACHE_ADMISSION_H
#define SPARK_SERVING_CACHE_ADMISSION_H

#include <stdint.h>
#include <string.h>

#include "sparkpipe/spark_admission.h"
#include "sparkpipe/spark_error_site.h"

typedef struct SparkServingCacheAdmission {
  uint32_t program_id;
  uint32_t lane_capacity;
  SparkModelDriverCacheLane *lanes;
  const SparkModelDriverInterface *driver;
  void *driver_instance;
  SparkModelServingAdapterValidateSubmissionFunction validate;
  void *adapter_state;
} SparkServingCacheAdmission;

static inline SparkStatus sca_check_build(const SparkServingCacheAdmission *c,
  const SparkModelServingSubmission *sub, const SparkModelDriverAdmissionRequest *req) {
  if (c == 0 || sub == 0 || req == 0) {
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
  }
  if (c->lanes == 0 || c->lane_capacity == 0u || c->program_id == 0u) {
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
  }
  if (sub->lane_count < sub->active_sequence_count) {
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
  }
  return SPARK_STATUS_OK;
}

static inline SparkStatus sca_check_flags(uint32_t flags, uint32_t count) {
  if (flags != SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE
    && flags != SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_COMMIT
    && flags != SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_ABORT) {
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
  }
  if (flags != SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PREPARE && count != 1u) {
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
  }
  return SPARK_STATUS_OK;
}

static inline SparkStatus sca_eval_prefix(const SparkServingCacheAdmission *c,
  const SparkModelServingCacheIdentity *id, uint32_t tok_cnt, uint32_t flags,
  SparkModelDriverAdmissionDecision *dec) {
  SparkModelDriverAdmissionRequest req;
  SparkModelDriverCacheLane lane;
  if (c == 0 || c->driver == 0 || c->program_id == 0u) {
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
  }
  if (id == 0 || tok_cnt == 0u || dec == 0) {
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
  }
  memset(&lane, 0, sizeof(lane));
  lane.flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PREFIX;
  lane.prefix_token_count = tok_cnt;
  memcpy(lane.prefix_identity.sha256, id->sha256, sizeof(lane.prefix_identity.sha256));
  memset(&req, 0, sizeof(req));
  req.descriptor_bytes = (uint32_t)sizeof(req);
  req.program_id = c->program_id;
  req.admission_flags = flags;
  req.cache_lanes = &lane;
  req.cache_lane_count = 1u;
  return SparkAdmissionEvaluate(c->driver, c->driver_instance, &req, dec);
}

static inline SparkStatus SparkServingCacheBuildRequest(const SparkServingCacheAdmission *cache,
  const SparkModelServingSubmission *submission, uint32_t flags,
  SparkModelDriverAdmissionRequest *request) {
  uint32_t count = 0u;
  SparkStatus status = sca_check_build(cache, submission, request);
  if (status != SPARK_STATUS_OK) {
    return status;
  }
  status = SparkModelServingAdapterBuildDriverCacheLanes(
    submission, cache->lanes, cache->lane_capacity, &count);
  if (status != SPARK_STATUS_OK) {
    return status;
  }
  if (count != submission->active_sequence_count) {
    SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
  }
  return SparkAdmissionRequestFromSubmission(cache->program_id, submission, cache->lanes, flags, request);
}

static inline SparkStatus sca_validate_all(const SparkServingCacheAdmission *c,
  const SparkModelServingSubmission *subs, uint32_t count) {
  for (uint32_t i = 0u; i < count; i++) {
    SparkStatus st = c->validate(c->adapter_state, &subs[i]);
    if (st != SPARK_STATUS_OK) {
      return st;
    }
  }
  return SPARK_STATUS_OK;
}

static inline SparkStatus sca_eval_all(const SparkServingCacheAdmission *c,
  const SparkModelServingSubmission *subs, uint32_t count, uint32_t flags) {
  SparkModelDriverAdmissionRequest req;
  SparkModelDriverAdmissionDecision dec;
  for (uint32_t i = 0u; i < count; i++) {
    if (subs[i].work_kind == SPARK_MODEL_SERVING_WORK_KIND_RELEASE) {
      continue;
    }
    SparkStatus st = SparkServingCacheBuildRequest(c, &subs[i], flags, &req);
    if (st != SPARK_STATUS_OK) {
      return st;
    }
    st = SparkAdmissionEvaluate(c->driver, c->driver_instance, &req, &dec);
    if (st != SPARK_STATUS_OK) {
      return st;
    }
  }
  return SPARK_STATUS_OK;
}

static inline SparkStatus sca_check_run(const SparkServingCacheAdmission *c,
  const SparkModelServingSubmission *subs, uint32_t count, uint32_t flags) {
  if (c == 0 || c->validate == 0 || c->driver == 0) {
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
  }
  if (subs == 0 || count == 0u) {
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
  }
  return sca_check_flags(flags, count);
}

static inline SparkStatus SparkServingCacheAdmissionRun(const SparkServingCacheAdmission *cache,
  const SparkModelServingSubmission *submissions, uint32_t count, uint32_t flags) {
  SparkStatus status = sca_check_run(cache, submissions, count, flags);
  if (status != SPARK_STATUS_OK) {
    return status;
  }
  status = sca_validate_all(cache, submissions, count);
  if (status != SPARK_STATUS_OK) {
    return status;
  }
  return sca_eval_all(cache, submissions, count, flags);
}

static inline SparkStatus SparkServingCacheProbeRun(const SparkServingCacheAdmission *cache,
  const SparkModelServingCacheIdentity *identity, uint32_t token_count,
  SparkModelDriverCacheProbe *probe) {
  SparkModelDriverAdmissionDecision decision;
  if (probe == 0) {
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
  }
  SparkStatus status = sca_eval_prefix(
    cache, identity, token_count, SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_PROBE, &decision);
  if (status != SPARK_STATUS_OK) {
    return status;
  }
  if (decision.accepted == 0u) {
    SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
  }
  SparkModelDriverLoadCacheProbe(&decision, probe);
  return SPARK_STATUS_OK;
}

static inline SparkStatus SparkServingCacheHintRun(const SparkServingCacheAdmission *cache,
  const SparkModelServingCacheIdentity *identity, uint32_t token_count) {
  SparkModelDriverAdmissionDecision decision;
  return sca_eval_prefix(
    cache, identity, token_count, SPARK_MODEL_DRIVER_ADMISSION_FLAG_CACHE_HINT, &decision);
}

#endif

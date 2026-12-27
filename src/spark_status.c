#include "sparkpipe/spark_status.h"

#include <stdint.h>

const char *SparkStatusToString(SparkStatus status)
{
	static const char *const kNames[] = {
		"ok",
		"invalid_argument",
		"capacity_exceeded",
		"not_found",
		"io_error",
		"parse_error",
		"schema_error",
		"hash_mismatch",
		"module_not_validated",
		"validation_failed",
		"abi_mismatch",
		"target_mismatch",
		"compiler_error",
		"driver_load_error",
		"route_not_found",
		"busy",
		"duplicate",
		"internal_error",
		"pending",
		"unsupported",
		"no_lane",
		"evict_denied",
	};
	_Static_assert(sizeof(kNames) / sizeof(kNames[0]) == (uint32_t)SPARK_STATUS_MAXIMUM + 1u,
		"SparkStatus table drift");
	const int32_t idx = (int32_t)status;
	return (idx < 0 || idx > (int32_t)SPARK_STATUS_MAXIMUM) ? "unknown_status" : kNames[idx];
}

#ifndef SPARKPIPE_SPARK_HARDWARE_PROBE_COMMON_H
#define SPARKPIPE_SPARK_HARDWARE_PROBE_COMMON_H

#include <stdint.h>

#include "sparkpipe/spark_status.h"

#define SPARK_HARDWARE_PROBE_MAX_IDENTIFIER_BYTES 96u
#define SPARK_HARDWARE_PROBE_SHA256_BYTES 65u

#define SPARK_DECLARE_HARDWARE_PROBE_INTERFACE(Name, RunFn, ReservedField) \
    typedef struct Name { \
        uint32_t abi_version, descriptor_bytes; \
        uint32_t capability_flags, ReservedField; \
        const char *provider_id, *provider_build_identity; \
        RunFn run; \
        uint64_t reserved_u64[4]; \
    } Name

#endif

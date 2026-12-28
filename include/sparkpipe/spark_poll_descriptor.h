#ifndef SPARKPIPE_SPARK_POLL_DESCRIPTOR_H
#define SPARKPIPE_SPARK_POLL_DESCRIPTOR_H

#include <stdint.h>

typedef struct SparkPollDescriptor {
    uint32_t abi_version;
    uint32_t descriptor_bytes;
    int32_t fd;
    uint32_t events;
} SparkPollDescriptor;

#endif

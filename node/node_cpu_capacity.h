#ifndef SPARKPIPE_NODE_CPU_CAPACITY_H
#define SPARKPIPE_NODE_CPU_CAPACITY_H

#include <stdint.h>
#include <stdio.h>

static inline uint32_t node_cpu_capacity(uint32_t cpu)
{
    char path[96];
    uint32_t capacity = 0u;
    FILE *file = 0;
    (void)snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cpu_capacity", cpu);
    file = fopen(path, "r");
    if (file == 0) {
        return 0u;
    }
    if (fscanf(file, "%u", &capacity) != 1) {
        capacity = 0u;
    }
    (void)fclose(file);
    return capacity;
}

#endif

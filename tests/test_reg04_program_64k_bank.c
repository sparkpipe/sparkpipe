#include <assert.h>
#include <stdint.h>
#include <string.h>
#include "runtime/device/device_backend.h"

static uint8_t g_seen[65536];
static uint32_t g_seen_bytes;

SparkStatus SparkDeviceRecordError(SparkStatus s, const char *op, const char *o, int32_t c, const char *t)
{
    (void)op;
    (void)o;
    (void)c;
    (void)t;
    return s;
}

SparkStatus SparkDeviceCopy(SparkDeviceQueue *q, SparkDeviceRange d, SparkDeviceRange s, uint64_t b)
{
    (void)q;
    (void)d;
    (void)s;
    (void)b;
    return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceFill(SparkDeviceQueue *q, SparkDeviceRange d, uint8_t v, uint64_t b)
{
    (void)q;
    (void)d;
    (void)v;
    (void)b;
    return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceQueueHostCallback(SparkDeviceQueue *q, SparkDeviceHostFunction f, void *c)
{
    (void)q;
    (void)f;
    (void)c;
    return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceEventRecord(SparkDeviceEvent *e, SparkDeviceQueue *q)
{
    (void)e;
    (void)q;
    return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceQueueWaitEvent(SparkDeviceQueue *q, SparkDeviceEvent *e)
{
    (void)q;
    (void)e;
    return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceKernelLaunch(SparkDeviceQueue *q, const SparkDeviceKernel *k, const SparkDeviceLaunch *l)
{
    (void)q;
    (void)k;
    g_seen_bytes = l->constant_bytes;
    memcpy(g_seen, l->constants, l->constant_bytes);
    return SPARK_STATUS_OK;
}

static void check_bank(uint32_t cbytes)
{
    static uint8_t init_bank[65537];
    SparkDeviceProgram p = {0};
    SparkDeviceKernel k = {0};
    SparkDeviceNode n = {0};
    SparkDevicePatch patch = {0};
    SparkDevicePlace pl = {0};
    uint64_t placed = 0xdeadbeefcafebabeULL;

    memset(init_bank, 0x11, sizeof(init_bank));
    n.kind = SPARK_DEVICE_NODE_LAUNCH;
    n.kernel = &k;
    n.launch.groups.x = n.launch.groups.y = n.launch.groups.z = 1u;
    n.launch.threads.x = n.launch.threads.y = n.launch.threads.z = 1u;
    n.launch.constants = init_bank;
    n.launch.constant_bytes = cbytes;
    assert(SparkDeviceProgramAppend(&p, &n, "launch") == SPARK_STATUS_OK);
    patch.target = SPARK_DEVICE_PROGRAM_TARGET_CONSTANT;
    patch.offset = cbytes - 8u;
    patch.bytes = 8u;
    if (cbytes <= 65536u) {
        assert(SparkDeviceProgramPlace(&p, &patch, &pl, "test") == SPARK_STATUS_OK);
        assert(p.broken == 0u && p.scratch_bytes == cbytes);
        assert(SparkDeviceProgramAddPlace(&p, &pl) == SPARK_STATUS_OK);
        assert(SparkDeviceProgramReplay(&p, 0, &placed) == SPARK_STATUS_OK);
        assert(g_seen_bytes == cbytes && memcmp(g_seen + cbytes - 8u, &placed, 8u) == 0);
    } else {
        assert(SparkDeviceProgramPlace(&p, &patch, &pl, "test") == SPARK_STATUS_CAPACITY_EXCEEDED);
        assert(p.broken == 1u);
    }
    SparkDeviceProgramFree(&p);
}

int main(void)
{
    check_bank(32768u);
    check_bank(65536u);
    check_bank(65537u);
    return 0;
}

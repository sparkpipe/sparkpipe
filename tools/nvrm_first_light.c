#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_device.h"
#include "runtime/device/nvrm/nvrm_launch.h"
#include "nvrm_release.h"

#define LIGHT_BLOCKS 4u
#define LIGHT_THREADS 128u
#define LIGHT_ROUNDS 16u
#define LIGHT_TIMEOUT_NS 5000000000ull

typedef struct Light
{
	SparkNvrmGpu gpu;
	SparkNvrmProgram program;
	const SparkNvrmCubinKernel *kernel;
	SparkNvrmMemory output;
	SparkNvrmMemory launch;
	SparkNvrmMemory semaphore;
} Light;

typedef struct LightTiming
{
	uint64_t host_ns;
	uint64_t gpu_ns;
} LightTiming;

static int32_t Failed(const char *step)
{
	const SparkDeviceError *error = SparkDeviceLastError();
	printf("FAIL %s: %s [%s, owner %s, code %" PRId32 "]\n",
		step, error->text, error->operation, error->owner, (int32_t)error->backend_code);
	return 1;
}

static void Describe(const SparkNvrmGpu *gpu)
{
	uint32_t index;
	printf("module %s, GPU minor %u instance %u, architecture %#x implementation %#x\n",
		gpu->rm.loaded_version, gpu->minor, gpu->instance,
		gpu->architecture, gpu->implementation);
	printf("classes: compute %#x channel %#x copy %#x usermode %#x\n",
		gpu->compute_class, gpu->gpfifo_class, gpu->copy_class, gpu->usermode_class);
	printf("%u GPCs x %u TPCs x %u SMs, %u SMs enabled, %u warps per SM, "
		"SM version %#x, instruction set version %#x\nuuid ",
		gpu->gpcs, gpu->tpcs_per_gpc, gpu->sms_per_tpc, gpu->sm_count,
		gpu->warps_per_sm, gpu->sm_version, gpu->sass_version);
	for (index = 0u; index < 16u; index++) {
		printf("%02x", gpu->uuid[index]);
	}
	printf("\n");
}

static int32_t Load(Light *light, const char *path)
{
	const uint64_t out_bytes = (uint64_t)LIGHT_BLOCKS * LIGHT_THREADS * sizeof(uint32_t);
	if (SparkNvrmProgramLoadFile(&light->gpu, path, &light->program, "first light") !=
		SPARK_STATUS_OK) {
		return Failed("load the kernel image and its manifest");
	}
	light->kernel = SparkNvrmCubinKernelNamed(&light->program.cubin, "SparkNvrmFirstLight");
	if (light->kernel == 0) {
		printf("FAIL %s holds no SparkNvrmFirstLight kernel\n", path);
		return 1;
	}
	if (SparkNvrmMemoryAllocate(&light->gpu, out_bytes, SPARK_NVRM_MEMORY_HOST,
			&light->output, "output") != SPARK_STATUS_OK ||
		SparkNvrmMemoryAllocate(&light->gpu, SparkNvrmLaunchSlotBytes(light->kernel),
			SPARK_NVRM_MEMORY_HOST, &light->launch, "launch") != SPARK_STATUS_OK ||
		SparkNvrmMemoryAllocate(&light->gpu, SPARK_NVRM_PAGE_BYTES, SPARK_NVRM_MEMORY_HOST,
			&light->semaphore, "semaphore") != SPARK_STATUS_OK) {
		return Failed("allocate launch memory");
	}
	return 0;
}

static void FillRequest(const Light *light, SparkNvrmLaunchRequest *req,
	const uint8_t *args, size_t arg_bytes, uint64_t round)
{
	memset(req, 0, sizeof(*req));
	req->kernel = light->kernel;
	req->grid[0] = LIGHT_BLOCKS;
	req->grid[1] = 1u;
	req->grid[2] = 1u;
	req->block[0] = LIGHT_THREADS;
	req->block[1] = 1u;
	req->block[2] = 1u;
	req->arguments = args;
	req->argument_bytes = (uint32_t)arg_bytes;
	req->slot = light->launch.cpu;
	req->slot_address = light->launch.address;
	req->slot_bytes = (uint32_t)light->launch.bytes;
	req->release_address = light->semaphore.address;
	req->release_payload = round;
}

static int32_t VerifyOutput(const Light *light, uint32_t value)
{
	const volatile uint32_t *words = (const volatile uint32_t *)(void *)light->output.cpu;
	for (uint32_t index = 0u; index < LIGHT_BLOCKS * LIGHT_THREADS; index++) {
		const uint32_t got = words[index];
		if (got != (value ^ index)) {
			printf("FAIL output[%u] is %#x, the kernel writes %#x\n", index, got, value ^ index);
			return 1;
		}
	}
	return 0;
}

static int32_t Launch(Light *light, uint32_t value, uint64_t round, LightTiming *timing)
{
	SparkNvrmChannel *channel = &light->gpu.compute;
	volatile uint64_t *semaphores = (volatile uint64_t *)(void *)light->semaphore.cpu;
	SparkNvrmLaunchRequest request;
	uint8_t arguments[sizeof(uint64_t) + sizeof(uint32_t)];
	const uint64_t output = light->output.address;
	memcpy(arguments, &output, sizeof(output));
	memcpy(arguments + sizeof(output), &value, sizeof(value));
	memset(light->output.cpu, 0xee, (size_t)LIGHT_BLOCKS * LIGHT_THREADS * sizeof(uint32_t));
	FillRequest(light, &request, arguments, sizeof(arguments), round);
	const uint64_t start = SparkMonotonicNs();
	if (SparkNvrmSemaphoreRelease(channel, light->semaphore.address + 32u, round, 1u,
			"first light") != SPARK_STATUS_OK ||
		SparkNvrmLaunchQueue(&light->gpu, channel, &light->program, &request,
			"first light") != SPARK_STATUS_OK ||
		SparkNvrmSemaphoreRelease(channel, light->semaphore.address + 16u, round, 1u,
			"first light") != SPARK_STATUS_OK ||
		SparkNvrmSubmit(&light->gpu, channel, "first light") != SPARK_STATUS_OK) {
		return Failed("submit the launch");
	}
	if (SparkNvrmWaitValue(&semaphores[0], round, LIGHT_TIMEOUT_NS,
			"kernel_launch", "grid release") != SPARK_STATUS_OK) {
		return Failed("wait for the grid's release");
	}
	if (SparkNvrmWaitValue(&semaphores[2], round, LIGHT_TIMEOUT_NS,
			"kernel_launch", "host release") != SPARK_STATUS_OK) {
		return Failed("wait for the channel's release");
	}
	timing->host_ns = SparkMonotonicNs() - start;
	timing->gpu_ns = semaphores[3] - semaphores[5];
	return VerifyOutput(light, value);
}

static void Release(Light *light)
{
	if (light->semaphore.bytes != 0u) {
		SparkNvrmMemoryRelease(&light->gpu, &light->semaphore);
	}
	if (light->launch.bytes != 0u) {
		SparkNvrmMemoryRelease(&light->gpu, &light->launch);
	}
	if (light->output.bytes != 0u) {
		SparkNvrmMemoryRelease(&light->gpu, &light->output);
	}
	SparkNvrmProgramRelease(&light->gpu, &light->program);
	SparkNvrmGpuClose(&light->gpu);
}

static int32_t ParseControlKind(const char *arg, SparkNvrmMemoryKind *out)
{
	if (strcmp(arg, "host") == 0) {
		*out = SPARK_NVRM_MEMORY_HOST;
		return 1;
	}
	if (strcmp(arg, "system") == 0) {
		*out = SPARK_NVRM_MEMORY_SYSTEM;
		return 1;
	}
	return 0;
}

static int32_t ParseArgs(int32_t argc, char **argv, const char **path,
	SparkNvrmMemoryKind *control)
{
	for (int32_t index = 1; index < argc; index++) {
		if (strcmp(argv[index], "--cubin") == 0 && index + 1 < argc) {
			index++;
			*path = argv[index];
		} else if (strcmp(argv[index], "--control") == 0 && index + 1 < argc &&
			ParseControlKind(argv[index + 1], control)) {
			index++;
		} else {
			printf("usage: %s [--cubin PATH] [--control host|system]\n", argv[0]);
			return 2;
		}
	}
	return 0;
}

int main(int argc, char **argv)
{
	static Light light;
	const char *path = "tests/fixtures/nvrm/fixture_kernels.sm_121a.cubin";
	SparkNvrmMemoryKind control = SPARK_NVRM_MEMORY_HOST;
	uint64_t total = 0u;
	uint64_t best = UINT64_MAX;
	uint64_t gpu_total = 0u;
	int32_t parse_rc = ParseArgs((int32_t)argc, argv, &path, &control);
	if (parse_rc != 0) {
		return parse_rc;
	}
	printf("nvrm first light: backend for module %s, kernel image %s, channel control memory %s\n",
		SPARK_NVRM_MODULE_VERSION, path,
		control == SPARK_NVRM_MEMORY_SYSTEM ? "system" : "host");
	if (SparkNvrmGpuOpen(&light.gpu, 0u, control, "first light") != SPARK_STATUS_OK) {
		return Failed("open the GPU");
	}
	Describe(&light.gpu);
	int32_t result = Load(&light, path);
	for (uint64_t round = 1u; result == 0 && round <= LIGHT_ROUNDS; round++) {
		LightTiming timing = { 0u, 0u };
		result = Launch(&light, 0x5a5a0000u + (uint32_t)round, round, &timing);
		total += timing.host_ns;
		gpu_total += timing.gpu_ns;
		best = timing.host_ns < best ? timing.host_ns : best;
	}
	if (result == 0) {
		printf("PASS first light: %u launches of %u x %u threads wrote every word; "
			"host submit to completion %.1f us mean, %.1f us best; "
			"GPU timestamps around the grid %.1f us mean\n",
			LIGHT_ROUNDS, LIGHT_BLOCKS, LIGHT_THREADS,
			(double)total / LIGHT_ROUNDS / 1000.0,
			(double)best / 1000.0, (double)gpu_total / LIGHT_ROUNDS / 1000.0);
	}
	Release(&light);
	return result;
}

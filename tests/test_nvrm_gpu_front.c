#include <pthread.h>
#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_device.h"
#include "runtime/device/nvrm/spark_gpu_nvrm.h"
#include "runtime/device/nvrm/nvrm_occupancy.h"

static int failures;

#define CHECK(condition, what) \
	do { \
		if ( !(condition) ) \
		{ \
			printf("FAIL %s\n",what); \
			failures++; \
		} \
	} while (0)

static void Unregistered(void)
{
}

static void *OtherThread(void *context)
{
	SparkGpuError *seen = (SparkGpuError *)context;
	seen[0] = SparkGpuPeekAtLastError();
	(void)SparkGpuStreamBeginCapture(0,SPARK_GPU_CAPTURE_MODE_THREAD_LOCAL);
	seen[1] = SparkGpuGetLastError();
	return(0);
}

static void TestOccupancy(void)
{
	const SparkNvrmOccupancyLimits limits = {48u, 65536u, 32u, 100u * 1024u, 256u, 128u};
	CHECK(SparkNvrmOccupancy(&limits,128u,32u,0u) == 12u,"128 threads at 32 registers are held to 12 blocks by 48 warps per multiprocessor");
	CHECK(SparkNvrmOccupancy(&limits,256u,64u,0u) == 4u,"256 threads at 64 registers are held to 4 blocks by the register file");
	CHECK(SparkNvrmOccupancy(&limits,256u,40u,0u) == 6u,"40 registers per thread round up to 1280 per warp: 51 warps fit, warps per SM still allow 6");
	CHECK(SparkNvrmOccupancy(&limits,32u,16u,0u) == 32u,"with 32 blocks per multiprocessor allowed, single-warp blocks stop there");
	CHECK(SparkNvrmOccupancy(&limits,128u,32u,33000u) == 3u,"33000 bytes of shared memory round to 33024 and allow 3 blocks in 100 KiB");
	CHECK(SparkNvrmOccupancy(&limits,64u,0u,0u) == 24u,"with no register count only warps and blocks limit the occupancy");
	CHECK(SparkNvrmOccupancy(&limits,2048u,16u,0u) == 0u && SparkNvrmOccupancy(&limits,128u,16u,110000u) == 0u && SparkNvrmOccupancy(&limits,0u,16u,0u) == 0u &&
		SparkNvrmOccupancy(0,128u,16u,0u) == 0u,"a block larger than a multiprocessor, more shared memory than it has, an empty block or no limits give 0");
	{
		const SparkNvrmOccupancyLimits u512 = {48u, 65536u, 32u, 100u * 1024u, 256u, 512u};
		CHECK(SparkNvrmOccupancy(&u512,0xFFFFFFE1u,16u,0u) == 0u &&
			SparkNvrmOccupancy(&u512,128u,0x08000000u,0u) == 0u &&
			SparkNvrmOccupancy(&u512,128u,16u,0xFFFFFF01u) == 0u,
			"near-UINT32_MAX threads, registers, or shared bytes never wrap modulo 2^32 to zero divisors");
	}
}

int main(void)
{
	TestOccupancy();
	const uint32_t grid[3] = {1u, 1u, 1u},block[3] = {32u, 1u, 1u};
	SparkGpuError seen[2] = {SPARK_GPU_ERROR_UNKNOWN, SPARK_GPU_ERROR_UNKNOWN};
	pthread_t other;
	CHECK(SparkGpuGetLastError() == SPARK_GPU_SUCCESS && SparkGpuPeekAtLastError() == SPARK_GPU_SUCCESS,"a thread starts with no last error");
	CHECK(SparkNvrmLaunchPacked((const void *)Unregistered,grid,block,0u,0,0,0,0u,0u) == SPARK_GPU_ERROR_INVALID_VALUE &&
		strstr(SparkDeviceLastError()->text,"no module registered") != 0,"a launch of a function no module registered is refused, saying so");
	CHECK(SparkGpuPeekAtLastError() == SPARK_GPU_ERROR_INVALID_VALUE && SparkGpuPeekAtLastError() == SPARK_GPU_ERROR_INVALID_VALUE,
		"Peek reads the last error without clearing it");
	CHECK(pthread_create(&other,0,OtherThread,seen) == 0 && pthread_join(other,0) == 0 && seen[0] == SPARK_GPU_SUCCESS &&
		seen[1] == SPARK_GPU_ERROR_NOT_SUPPORTED,"each thread keeps its own last error");
	CHECK(SparkGpuGetLastError() == SPARK_GPU_ERROR_INVALID_VALUE && SparkGpuGetLastError() == SPARK_GPU_SUCCESS,
		"Get returns this thread's last error and clears it");
	CHECK(SparkNvrmLaunchPacked((const void *)Unregistered,0,block,0u,0,0,0,0u,0u) == SPARK_GPU_ERROR_INVALID_VALUE &&
		SparkNvrmLaunchPacked((const void *)Unregistered,grid,block,(size_t)UINT32_MAX + 1u,0,0,0,0u,0u) == SPARK_GPU_ERROR_INVALID_VALUE &&
		SparkNvrmLaunchPacked((const void *)Unregistered,grid,block,0u,0,0,0,1u,8u) == SPARK_GPU_ERROR_INVALID_VALUE,
		"a launch without its grid, with more than 4 GiB of shared memory or with parameters but no block is refused");
	CHECK(SparkNvrmLaunchCluster((const void *)Unregistered,grid,block,0u,0u,0u,0,0,0,0u,0u) == SPARK_GPU_ERROR_INVALID_VALUE &&
		strstr(SparkDeviceLastError()->text,"cluster") != 0,"a cluster launch names a cluster of at least one block");
	CHECK(SparkNvrmLaunchCluster((const void *)Unregistered,grid,block,2u,1u,0u,0,0,0,0u,0u) == SPARK_GPU_ERROR_INVALID_VALUE &&
		strstr(SparkDeviceLastError()->text,"no module registered") != 0,"a cluster launch of a function no module registered is refused");
	CHECK(SparkNvrmSharedMemoryOptIn((const void *)Unregistered,1024u) == SPARK_GPU_ERROR_INVALID_VALUE,"shared memory is granted only on an initialized device");
	{
		SparkGpuCaptureStatus status = SPARK_GPU_CAPTURE_STATUS_ACTIVE;
		SparkGpuGraph graph = 0;
		SparkGpuGraphExec exec = 0;
		SparkGpuDeviceProperties properties;
		size_t nodes = 99u;
		int value = 0;
		CHECK(SparkGpuStreamIsCapturing(0,&status) == SPARK_GPU_SUCCESS && status == SPARK_GPU_CAPTURE_STATUS_NONE,
			"the default stream reports not capturing");
		CHECK(SparkGpuStreamIsCapturing(0,0) == SPARK_GPU_ERROR_INVALID_VALUE,
			"a capture query without an output is refused");
		CHECK(SparkGpuStreamBeginCapture(0,SPARK_GPU_CAPTURE_MODE_GLOBAL) == SPARK_GPU_ERROR_NOT_SUPPORTED &&
			SparkGpuStreamEndCapture(0,&graph) == SPARK_GPU_ERROR_INVALID_VALUE,
			"the legacy default stream refuses capture and end-capture without a stream is refused");
		CHECK(SparkGpuGraphInstantiate(&exec,0,0u) == SPARK_GPU_ERROR_INVALID_VALUE &&
			SparkGpuGraphUpload(0,0) == SPARK_GPU_ERROR_INVALID_VALUE &&
			SparkGpuGraphLaunch(0,0) == SPARK_GPU_ERROR_INVALID_VALUE &&
			SparkGpuGraphGetNodes(0,0,&nodes) == SPARK_GPU_ERROR_INVALID_VALUE &&
			SparkGpuGraphExecDestroy(0) == SPARK_GPU_ERROR_INVALID_VALUE &&
			SparkGpuGraphDestroy(0) == SPARK_GPU_ERROR_INVALID_VALUE,
			"null graph handles are refused across the graph API");
		CHECK(SparkGpuGetDeviceCount(0) == SPARK_GPU_ERROR_INVALID_VALUE &&
			SparkGpuGetDeviceProperties(0,0) == SPARK_GPU_ERROR_INVALID_VALUE &&
			SparkGpuGetDeviceProperties(&properties,1) == SPARK_GPU_ERROR_INVALID_DEVICE &&
			SparkGpuDeviceGetAttribute(0,SPARK_GPU_ATTRIBUTE_MULTIPROCESSOR_COUNT,0) == SPARK_GPU_ERROR_INVALID_VALUE,
			"device count, properties and attribute queries validate their arguments");
		CHECK(SparkGpuHostRegister(0,4096u,SPARK_GPU_HOST_REGISTER_READ_ONLY) == SPARK_GPU_ERROR_INVALID_VALUE &&
			SparkGpuHostRegister(&value,4096u,0x100u) == SPARK_GPU_ERROR_INVALID_VALUE,
			"host registration refuses null pointers and unknown flags");
	}
	CHECK(strcmp(SparkGpuGetErrorString(SPARK_GPU_SUCCESS),"no error") == 0 && strcmp(SparkGpuGetErrorString(SPARK_GPU_ERROR_NOT_SUPPORTED),
		"operation not supported") == 0 && strcmp(SparkGpuGetErrorString(12345),"unknown error") == 0,"every error has its string");
	(void)SparkGpuGetLastError();
	if ( failures != 0 )
	{
		printf("\nFAIL (%d)\n",failures);
		return(1);
	}
	printf("PASS the hosted GPU front keeps a last error per thread with CUDA's peek and get semantics and refuses launches it cannot make\n");
	return(0);
}

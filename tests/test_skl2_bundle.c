#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "nvrm_bundle.h"
#include "sparkpipe/spark_skl2_bundle.h"

struct SparkDeviceLibrary
{
	uint64_t cubin_bytes;
	uint64_t manifest_bytes;
	char owner[64];
};

struct SparkDeviceKernel
{
	SparkDeviceLibrary *lib;
	char name[128];
};

static const SparkNvrmMemoryImage *g_staged_img = NULL;
static int g_lib_loads = 0;
static int g_lib_unloads = 0;
static int g_kernel_creates = 0;
static int g_kernel_destroys = 0;
static int g_stream_syncs = 0;

void SparkNvrmMemoryLibrarySet(const SparkNvrmMemoryImage *image)
{
	g_staged_img = image;
}

SparkStatus SparkDeviceLibraryLoad(SparkDeviceLibrary **library, const char *path, const char *owner)
{
	if ( library == NULL || path == NULL || g_staged_img == NULL )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( g_staged_img->cubin_bytes < 4u || memcmp(g_staged_img->cubin, "\x7f" "ELF", 4u) != 0 )
		return SPARK_STATUS_PARSE_ERROR;
	SparkDeviceLibrary *lib = (SparkDeviceLibrary *)calloc(1u, sizeof(*lib));
	assert(lib != NULL);
	lib->cubin_bytes = g_staged_img->cubin_bytes;
	lib->manifest_bytes = g_staged_img->manifest_bytes;
	snprintf(lib->owner, sizeof(lib->owner), "%s", owner != NULL ? owner : "");
	*library = lib;
	g_lib_loads++;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceLibraryUnload(SparkDeviceLibrary *library)
{
	if ( library == NULL )
		return SPARK_STATUS_INVALID_ARGUMENT;
	free(library);
	g_lib_unloads++;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceKernelCreate(SparkDeviceKernel **kernel, SparkDeviceLibrary *library, const char *name)
{
	if ( kernel == NULL || library == NULL || name == NULL )
		return SPARK_STATUS_INVALID_ARGUMENT;
	SparkDeviceKernel *k = (SparkDeviceKernel *)calloc(1u, sizeof(*k));
	assert(k != NULL);
	k->lib = library;
	snprintf(k->name, sizeof(k->name), "%s", name);
	*kernel = k;
	g_kernel_creates++;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceKernelDestroy(SparkDeviceKernel *kernel)
{
	if ( kernel == NULL )
		return SPARK_STATUS_INVALID_ARGUMENT;
	free(kernel);
	g_kernel_destroys++;
	return SPARK_STATUS_OK;
}

SparkGpuError SparkGpuStreamSynchronize(SparkGpuStream stream)
{
	(void)stream;
	g_stream_syncs++;
	return SPARK_GPU_SUCCESS;
}

static void write_file_bytes(const char *path, const uint8_t *data, size_t len)
{
	FILE *f = fopen(path, "wb");
	assert(f != NULL);
	assert(fwrite(data, 1u, len, f) == len);
	fclose(f);
}

int main(void)
{
	const char *b1_path = "/tmp/test_skl2_bundle_v1.skl2bin";
	const char *b2_path = "/tmp/test_skl2_bundle_v2.skl2bin";
	const char *bad_sha_path = "/tmp/test_skl2_bundle_badsha.skl2bin";
	const char *bad_magic_path = "/tmp/test_skl2_bundle_badmagic.skl2bin";
	const char *trunc_path = "/tmp/test_skl2_bundle_trunc.skl2bin";

	int rc1 = system("./build/skl2c --arch sm_121 --only device_tensor_map_build_exact --rename device_tensor_map_build_exact=SparkDeviceTensorMapBuild --emit-bundle /tmp/test_skl2_bundle_v1.skl2bin skl2/kernels/stage_mem.skl2");
	assert(rc1 == 0);
	int rc2 = system("./build/skl2c --arch sm_121 --only device_program_copy_exact --only device_program_fill_exact --rename device_program_copy_exact=SparkDeviceProgramCopy --rename device_program_fill_exact=SparkDeviceProgramFill --emit-bundle /tmp/test_skl2_bundle_v2.skl2bin skl2/kernels/stage_mem.skl2");
	assert(rc2 == 0);

	SparkSkl2Bundle raw1;
	assert(SparkSkl2BundleOpen(b1_path, &raw1) == SPARK_STATUS_OK);
	assert(SparkSkl2BundleVerify(&raw1) == SPARK_STATUS_OK);
	assert(strcmp(raw1.header.arch, "sm_121a") == 0);
	assert(raw1.header.kernel_count == 1u);
	assert(strcmp(raw1.kernel_names[0], "SparkDeviceTensorMapBuild") == 0);
	assert(raw1.cubin_bytes >= 64u);
	assert(memcmp(raw1.cubin, "\x7f" "ELF", 4u) == 0);
	assert(strstr(raw1.manifest, "kernel SparkDeviceTensorMapBuild") != NULL);

	uint8_t *corrupt = (uint8_t *)malloc(raw1.raw_bytes);
	assert(corrupt != NULL);
	memcpy(corrupt, raw1.raw, raw1.raw_bytes);
	corrupt[raw1.raw_bytes - 1u] ^= 0xFFu;
	write_file_bytes(bad_sha_path, corrupt, raw1.raw_bytes);
	SparkSkl2Bundle bad1;
	assert(SparkSkl2BundleOpen(bad_sha_path, &bad1) == SPARK_STATUS_TARGET_MISMATCH);

	memcpy(corrupt, raw1.raw, raw1.raw_bytes);
	corrupt[0] = 'X';
	write_file_bytes(bad_magic_path, corrupt, raw1.raw_bytes);
	assert(SparkSkl2BundleOpen(bad_magic_path, &bad1) == SPARK_STATUS_PARSE_ERROR);

	write_file_bytes(trunc_path, raw1.raw, sizeof(SparkSkl2BundleHeader) - 1u);
	assert(SparkSkl2BundleOpen(trunc_path, &bad1) == SPARK_STATUS_PARSE_ERROR);
	free(corrupt);
	SparkSkl2BundleClose(&raw1);

	SparkNvrmBundleSlot slot;
	assert(SparkNvrmBundleSlotInit(&slot) == SPARK_STATUS_OK);
	assert(SparkNvrmBundleSlotGeneration(&slot) == 0u);
	assert(SparkNvrmBundleSlotActive(&slot) == NULL);

	SparkGpuStream fake_stream = (SparkGpuStream)(uintptr_t)0x1234u;
	assert(SparkNvrmBundleSwap(&slot, b1_path, fake_stream) == SPARK_STATUS_OK);
	assert(SparkNvrmBundleSlotGeneration(&slot) == 1u);
	assert(g_stream_syncs == 1);
	assert(g_lib_loads == 1 && g_lib_unloads == 0);
	assert(g_kernel_creates == 1 && g_kernel_destroys == 0);
	SparkNvrmBundle *act1 = SparkNvrmBundleSlotActive(&slot);
	assert(act1 != NULL);
	assert(SparkNvrmBundleKernel(act1, "SparkDeviceTensorMapBuild") != NULL);
	assert(SparkNvrmBundleKernel(act1, "NonExistent") == NULL);

	assert(SparkNvrmBundleSwap(&slot, bad_sha_path, fake_stream) == SPARK_STATUS_TARGET_MISMATCH);
	assert(SparkNvrmBundleSlotGeneration(&slot) == 1u);
	assert(SparkNvrmBundleSlotActive(&slot) == act1);
	assert(g_stream_syncs == 1);

	assert(SparkNvrmBundleSwap(&slot, b2_path, fake_stream) == SPARK_STATUS_OK);
	assert(SparkNvrmBundleSlotGeneration(&slot) == 2u);
	assert(g_stream_syncs == 2);
	assert(g_lib_loads == 2 && g_lib_unloads == 1);
	assert(g_kernel_creates == 3 && g_kernel_destroys == 1);
	SparkNvrmBundle *act2 = SparkNvrmBundleSlotActive(&slot);
	assert(act2 != NULL && act2 != act1);
	assert(act2->kernel_count == 2u);
	assert(SparkNvrmBundleKernel(act2, "SparkDeviceProgramCopy") != NULL);
	assert(SparkNvrmBundleKernel(act2, "SparkDeviceProgramFill") != NULL);

	SparkNvrmBundleSlotDestroy(&slot);
	assert(g_lib_loads == 2 && g_lib_unloads == 2);
	assert(g_kernel_creates == 3 && g_kernel_destroys == 3);

	unlink(b1_path);
	unlink(b2_path);
	unlink(bad_sha_path);
	unlink(bad_magic_path);
	unlink(trunc_path);

	printf("test_skl2_bundle: PASS (round-trip, SHA-256 verify, corruption refusal, hot-swap gen 0->1->2, clean unload)\n");
	return 0;
}

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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
static int g_force_kernel_busy = 0;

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
	if ( g_force_kernel_busy != 0 )
		return SPARK_STATUS_BUSY;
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
	assert(raw1.header.version == SPARK_SKL2_BUNDLE_VERSION && raw1.header.version == 2u);
	assert(strcmp(raw1.header.arch, "sm_121a") == 0);
	assert(raw1.header.kernel_count == 1u);
	assert(strcmp(raw1.kernel_names[0], "SparkDeviceTensorMapBuild") == 0);
	assert(raw1.cubin_bytes >= 64u);
	assert(memcmp(raw1.cubin, "\x7f" "ELF", 4u) == 0);
	assert(raw1.manifest_bytes + 1u == raw1.header.manifest_bytes);
	assert(strlen(raw1.manifest) == raw1.manifest_bytes);
	assert(strstr(raw1.manifest, "kernel SparkDeviceTensorMapBuild") != NULL);

	uint8_t *exact_mem = (uint8_t *)malloc(raw1.raw_bytes);
	assert(exact_mem != NULL);
	memcpy(exact_mem, raw1.raw, raw1.raw_bytes);
	SparkSkl2Bundle mem1;
	assert(SparkSkl2BundleOpenMemory(exact_mem, raw1.raw_bytes, &mem1) == SPARK_STATUS_OK);
	assert(strlen(mem1.manifest) == mem1.manifest_bytes);
	SparkSkl2BundleClose(&mem1);

	exact_mem[16] = 'X';
	assert(SparkSkl2BundleOpenMemory(exact_mem, raw1.raw_bytes, &mem1) == SPARK_STATUS_TARGET_MISMATCH);
	memcpy(exact_mem, raw1.raw, raw1.raw_bytes);
	exact_mem[32] ^= 0x01u;
	assert(SparkSkl2BundleOpenMemory(exact_mem, raw1.raw_bytes, &mem1) == SPARK_STATUS_TARGET_MISMATCH);
	memcpy(exact_mem, raw1.raw, raw1.raw_bytes);
	memset(exact_mem + 16, 'a', SPARK_SKL2_BUNDLE_ARCH_LEN);
	assert(SparkSkl2BundleOpenMemory(exact_mem, raw1.raw_bytes, &mem1) == SPARK_STATUS_PARSE_ERROR);
	memcpy(exact_mem, raw1.raw, raw1.raw_bytes);
	exact_mem[raw1.header.header_bytes + raw1.header.kernel_table_bytes + raw1.header.manifest_bytes - 1u] = 'X';
	assert(SparkSkl2BundleOpenMemory(exact_mem, raw1.raw_bytes, &mem1) == SPARK_STATUS_PARSE_ERROR);
	free(exact_mem);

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

	const char *ov_dir = "/tmp/test_skl2_bundle_override_dir";
	(void)mkdir(ov_dir, 0755);
	const char *ov_a = "/tmp/test_skl2_bundle_override_dir/AlphaSkl2.skl2bin";
	const char *ov_b = "/tmp/test_skl2_bundle_override_dir/BetaSkl2.skl2bin";
	unlink(ov_a);
	unlink(ov_b);

	const char *names_a[1] = { "SparkDeviceTensorMapBuild" };
	const char *names_b[2] = { "SparkDeviceProgramCopy", "SparkDeviceProgramFill" };

	SparkNvrmBundleRegistryReset();
	unsetenv(SPARK_NVRM_BUNDLE_OVERRIDE_ENV);
	const void *r_key = (const void *)0x1;
	const uint8_t *r_cubin = NULL;
	uint64_t r_cb = 0u, r_mb = 0u;
	const char *r_man = NULL;
	assert(SparkNvrmBundleAcquireEmbedded("AlphaSkl2", "sm_121a", names_a, 1u, &r_key, &r_cubin, &r_cb, &r_man, &r_mb) == NULL);
	assert(r_key == (const void *)0x1);

	assert(SparkNvrmBundleOverrideDir(ov_dir) == SPARK_STATUS_OK);
	assert(strcmp(SparkNvrmBundleOverrideDirGet(), ov_dir) == 0);
	assert(SparkNvrmBundleAcquireEmbedded("AlphaSkl2", "sm_121a", names_a, 1u, &r_key, &r_cubin, &r_cb, &r_man, &r_mb) == NULL);

	SparkSkl2Bundle tmp_b1, tmp_b2;
	assert(SparkSkl2BundleOpen(b1_path, &tmp_b1) == SPARK_STATUS_OK);
	assert(SparkSkl2BundleOpen(b2_path, &tmp_b2) == SPARK_STATUS_OK);
	write_file_bytes(ov_a, tmp_b1.raw, tmp_b1.raw_bytes);
	write_file_bytes(ov_b, tmp_b2.raw, tmp_b2.raw_bytes);

	SparkNvrmBundleSlot *slot_a = NULL, *slot_b = NULL;
	assert(SparkNvrmBundleRegisterPrefix("AlphaSkl2", "sm_121a", names_a, 1u, &slot_a) == SPARK_STATUS_OK);
	assert(SparkNvrmBundleRegisterPrefix("BetaSkl2", "sm_121a", names_b, 2u, &slot_b) == SPARK_STATUS_OK);
	assert(slot_a != NULL && slot_b != NULL);
	assert(SparkNvrmBundleSlotGeneration(slot_a) == 1u);
	assert(SparkNvrmBundleSlotGeneration(slot_b) == 1u);
	assert(SparkNvrmBundleGeneration() == 2u);
	assert(SparkNvrmBundleAcquireLibrary("SparkDeviceTensorMapBuild", NULL) == NULL);
	SparkNvrmBundle *lib_bnd = NULL;
	SparkDeviceLibrary *lib_a = SparkNvrmBundleAcquireLibrary("SparkDeviceTensorMapBuild", &lib_bnd);
	assert(lib_a != NULL && lib_bnd != NULL);
	SparkNvrmBundleRelease(lib_bnd);
	lib_bnd = NULL;
	SparkDeviceLibrary *lib_b = SparkNvrmBundleAcquireLibrary("SparkDeviceProgramFill", &lib_bnd);
	assert(lib_b != NULL && lib_bnd != NULL);

	SparkNvrmBundle *emb_a1 = SparkNvrmBundleAcquireEmbedded("AlphaSkl2", "sm_121a", names_a, 1u, &r_key, &r_cubin, &r_cb, &r_man, &r_mb);
	assert(emb_a1 != NULL);
	const void *key_a_gen1 = r_key;
	assert(r_cubin != NULL && r_cb == tmp_b1.cubin_bytes && r_man != NULL && r_mb == tmp_b1.manifest_bytes);

	assert(SparkNvrmBundleReloadAll(fake_stream) == SPARK_STATUS_OK);
	assert(r_cubin[0] == tmp_b1.cubin[0] && r_man[0] == tmp_b1.manifest[0]);
	assert(SparkNvrmBundleKernel(lib_bnd, "SparkDeviceProgramFill") != NULL);
	SparkNvrmBundleRelease(lib_bnd);
	SparkNvrmBundleRelease(emb_a1);

	assert(SparkNvrmBundleSlotGeneration(slot_a) == 2u);
	assert(SparkNvrmBundleSlotGeneration(slot_b) == 2u);
	assert(SparkNvrmBundleGeneration() == 4u);
	assert(g_stream_syncs == 4);
	SparkNvrmBundle *emb_a2 = SparkNvrmBundleAcquireEmbedded("AlphaSkl2", "sm_121a", names_a, 1u, &r_key, &r_cubin, &r_cb, &r_man, &r_mb);
	assert(emb_a2 != NULL && r_key != key_a_gen1);
	SparkNvrmBundleRelease(emb_a2);

	write_file_bytes(ov_a, tmp_b2.raw, tmp_b2.raw_bytes);
	assert(SparkNvrmBundleReloadAll(fake_stream) == SPARK_STATUS_NOT_FOUND);
	assert(SparkNvrmBundleSlotGeneration(slot_a) == 2u);
	assert(SparkNvrmBundleSlotGeneration(slot_b) == 3u);

	const char *bad_arch_names[1] = { "SparkDeviceTensorMapBuild" };
	SparkNvrmBundleSlot *slot_bad_arch = NULL;
	write_file_bytes(ov_a, tmp_b1.raw, tmp_b1.raw_bytes);
	assert(SparkNvrmBundleRegisterPrefix("WrongArchSkl2", "sm_100a", bad_arch_names, 1u, &slot_bad_arch) == SPARK_STATUS_OK);
	const char *ov_wa = "/tmp/test_skl2_bundle_override_dir/WrongArchSkl2.skl2bin";
	write_file_bytes(ov_wa, tmp_b1.raw, tmp_b1.raw_bytes);
	assert(SparkNvrmBundleReloadAll(fake_stream) == SPARK_STATUS_TARGET_MISMATCH);
	assert(SparkNvrmBundleSlotActive(slot_bad_arch) == NULL);

	uint64_t gen_before_reset1 = SparkNvrmBundleGeneration();
	SparkNvrmBundleRegistryReset();
	uint64_t gen_after_reset1 = SparkNvrmBundleGeneration();
	assert(gen_after_reset1 > gen_before_reset1 && gen_after_reset1 != 0u);
	assert(SparkNvrmBundleAcquireEmbedded("BetaSkl2", "sm_121a", names_b, 2u, &r_key, &r_cubin, &r_cb, &r_man, &r_mb) == NULL);
	assert(setenv(SPARK_NVRM_BUNDLE_OVERRIDE_ENV, ov_dir, 1) == 0);
	assert(strcmp(SparkNvrmBundleOverrideDirGet(), ov_dir) == 0);
	SparkNvrmBundle *emb_b = SparkNvrmBundleAcquireEmbedded("BetaSkl2", "sm_121a", names_b, 2u, &r_key, &r_cubin, &r_cb, &r_man, &r_mb);
	assert(emb_b != NULL && r_cb == tmp_b2.cubin_bytes);
	unsetenv(SPARK_NVRM_BUNDLE_OVERRIDE_ENV);
	uint64_t gen_before_reset2 = SparkNvrmBundleGeneration();
	SparkNvrmBundleRegistryReset();
	assert(SparkNvrmBundleGeneration() > gen_before_reset2);
	assert(r_cubin[0] == tmp_b2.cubin[0] && r_man[0] == tmp_b2.manifest[0]);
	SparkNvrmBundle *by_key = SparkNvrmBundleAcquireByKey(r_key);
	assert(by_key == emb_b);
	SparkNvrmBundleRelease(by_key);
	SparkNvrmBundleRelease(emb_b);

	SparkNvrmBundle busy_b;
	assert(SparkNvrmBundleLoad(b1_path, &busy_b) == SPARK_STATUS_OK);
	g_force_kernel_busy = 1;
	SparkNvrmBundleUnload(&busy_b);
	assert(busy_b.kernels != NULL && busy_b.library != NULL && busy_b.container.cubin != NULL);
	g_force_kernel_busy = 0;
	SparkNvrmBundleUnload(&busy_b);
	assert(busy_b.kernels == NULL && busy_b.library == NULL && busy_b.container.cubin == NULL);

	assert(g_lib_loads == g_lib_unloads);
	assert(g_kernel_creates == g_kernel_destroys);

	SparkSkl2BundleClose(&tmp_b1);
	SparkSkl2BundleClose(&tmp_b2);
	unlink(ov_a);
	unlink(ov_b);
	unlink(ov_wa);
	rmdir(ov_dir);
	unlink(b1_path);
	unlink(b2_path);
	unlink(bad_sha_path);
	unlink(bad_magic_path);
	unlink(trunc_path);

	printf("test_skl2_bundle: PASS (round-trip, SHA-256 verify, corruption refusal, hot-swap gen 0->1->2, override dir + env + ReloadAll + symbol/arch checks, clean unload)\n");
	return 0;
}

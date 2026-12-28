#define _DEFAULT_SOURCE
#include <assert.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "sparkpipe/spark_ck128.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"
#include "sparkpipe/spark_weightd_device.h"
#include "sparkpipe/spark_weightd_spine.h"
#include "sparkpipe/spark_weightd_receipt.h"

enum {
	TEST_SPINE_COUNT = 300,
	TEST_SPAN_BYTES = 512,
	TEST_PACK_BYTES = TEST_SPINE_COUNT * TEST_SPAN_BYTES,
	TEST_CHUNK_BYTES = 2 * 1024 * 1024
};

typedef struct TestPaceCtx {
	uint64_t bytes;
	uint32_t calls;
} TestPaceCtx;

typedef struct TestEnsureCtx {
	uint64_t bytes;
	uint32_t calls;
} TestEnsureCtx;

typedef struct TestSrv {
	SparkWeightdServer *srv;
	volatile sig_atomic_t stop;
} TestSrv;

static SparkStatus test_pace_cb(void *ctx, uint64_t bytes)
{
	TestPaceCtx *p = ctx;
	p->bytes += bytes;
	p->calls++;
	return SPARK_STATUS_OK;
}

static SparkStatus test_ensure_cb(void *ctx, uint64_t offset, uint64_t bytes)
{
	TestEnsureCtx *e = ctx;
	assert(offset + bytes <= TEST_PACK_BYTES);
	e->bytes += bytes;
	e->calls++;
	return SPARK_STATUS_OK;
}

static void *test_srv_main(void *arg)
{
	TestSrv *s = arg;
	(void)SparkWeightdServerRun(s->srv, &s->stop);
	return 0;
}

static void test_multi_batch_spine_stream(void)
{
	char dir_tpl[] = "/var/tmp/sp-w6-spine-XXXXXX";
	char pack_path[256];
	char digest[SPARK_SHA256_HEX_BYTES];
	SparkWeightdSpan spans[TEST_SPINE_COUNT];
	SparkWeightdManifest manifest;
	uint8_t *expected = 0;
	uint8_t *dest = 0;
	TestPaceCtx pace = { 0 };
	TestEnsureCtx ens = { 0 };
	int32_t fd;
	uint32_t i;

	assert(SparkWeightdDeviceOpen() == SPARK_STATUS_OK);
	assert(mkdtemp(dir_tpl) != 0);
	(void)snprintf(pack_path, sizeof(pack_path), "%s/pack.bin", dir_tpl);
	assert(posix_memalign((void **)&expected, 256u, TEST_PACK_BYTES) == 0);
	assert(posix_memalign((void **)&dest, 256u, TEST_PACK_BYTES) == 0);
	for (i = 0u; i < TEST_PACK_BYTES; i++)
		expected[i] = (uint8_t)((i * 37u + 11u) & 0xffu);

	fd = open(pack_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
	assert(fd >= 0);
	assert(write(fd, expected, TEST_PACK_BYTES) == TEST_PACK_BYTES);
	assert(SparkSha256File(pack_path, digest) == SPARK_STATUS_OK);

	memset(&manifest, 0, sizeof(manifest));
	for (i = 0u; i < TEST_SPINE_COUNT; i++) {
		spans[i].offset = (uint64_t)i * TEST_SPAN_BYTES;
		spans[i].bytes = TEST_SPAN_BYTES;
		spans[i].compact_offset = (uint64_t)i * TEST_SPAN_BYTES;
	}
	manifest.spine = spans;
	manifest.spine_count = TEST_SPINE_COUNT;
	manifest.spine_bytes = TEST_PACK_BYTES;
	manifest.spine_allocation_bytes = TEST_PACK_BYTES;

	memset(dest, 0, TEST_PACK_BYTES);
	assert(SparkWeightdSpineLoadEnsured(
		pack_path, fd, &manifest, TEST_PACK_BYTES, digest,
		dest, TEST_PACK_BYTES, test_ensure_cb, &ens) == SPARK_STATUS_OK);
	assert(ens.calls >= TEST_SPINE_COUNT && ens.bytes == TEST_PACK_BYTES);
	assert(memcmp(dest, expected, TEST_PACK_BYTES) == 0);

	memset(dest, 0, TEST_PACK_BYTES);
	assert(SparkWeightdSpinePreload(fd, &manifest, dest, test_pace_cb, &pace) == SPARK_STATUS_OK);
	assert(pace.calls > 0u && pace.bytes == TEST_PACK_BYTES);
	assert(memcmp(dest, expected, TEST_PACK_BYTES) == 0);

	(void)close(fd);
	(void)unlink(pack_path);
	(void)rmdir(dir_tpl);
	free(dest);
	free(expected);
}

static void write_two_expert_pack(const char *pack_path, const char *manifest_path)
{
	const uint64_t spine_bytes = 512u;
	const uint64_t total_bytes = 3u * TEST_CHUNK_BYTES + spine_bytes;
	uint32_t header[4] = { SPARK_WEIGHTD_EXPERT_MANIFEST_MAGIC, 2u, 3u, 0u };
	uint8_t *buf = calloc(1u, TEST_CHUNK_BYTES);
	FILE *pf = fopen(pack_path, "wb");
	FILE *mf = fopen(manifest_path, "wb");
	uint32_t i;

	assert(buf != 0 && pf != 0 && mf != 0);
	assert(fwrite(header, 1u, sizeof(header), mf) == sizeof(header));
	for (i = 0u; i < 3u; i++) {
		uint8_t rec[48] = { 0 };
		uint8_t ck_raw[16];
		uint64_t off = (uint64_t)i * TEST_CHUNK_BYTES;
		uint64_t len = TEST_CHUNK_BYTES;
		SparkCk128Context ck;
		memset(buf, (int)(0x20u + i), TEST_CHUNK_BYTES);
		SparkCk128Initialize(&ck);
		SparkCk128Update(&ck, buf, TEST_CHUNK_BYTES);
		SparkCk128Finalize(&ck, ck_raw);
		memcpy(rec + 4u, &i, 4u);
		memcpy(rec + 16u, &off, 8u);
		memcpy(rec + 24u, &len, 8u);
		memcpy(rec + 32u, ck_raw, 16u);
		assert(fwrite(rec, 1u, sizeof(rec), mf) == sizeof(rec));
		assert(fwrite(buf, 1u, TEST_CHUNK_BYTES, pf) == TEST_CHUNK_BYTES);
	}
	memset(buf, 0x7au, spine_bytes);
	assert(fwrite(buf, 1u, spine_bytes, pf) == spine_bytes);
	assert((uint64_t)ftell(pf) == total_bytes);
	assert(fclose(pf) == 0 && fclose(mf) == 0);
	free(buf);
}

static void test_lazy_pack_slab_and_aliases(void)
{
	char dir_tpl[] = "/var/tmp/sp-w6-lazy-XXXXXX";
	char pack_path[256], manifest_path[272], sock_path[256];
	const uint64_t spine_off = 3u * TEST_CHUNK_BYTES;
	const uint64_t pack_bytes = spine_off + 512u;
	SparkWeightdServerConfig cfg;
	SparkWeightdLazyAttachRequest req;
	SparkWeightdLazyPackOptions opt;
	SparkWeightdLazyPack *pack = 0;
	TestSrv srv = { 0 };
	pthread_t th;
	const void *ro_ptr = 0;
	void *rw_ptr = 0;
	void *mesh_ptr = (void *)(uintptr_t)1;
	uint64_t mesh_bytes = 99u;

	assert(mkdtemp(dir_tpl) != 0);
	(void)snprintf(pack_path, sizeof(pack_path), "%s/pack", dir_tpl);
	(void)snprintf(manifest_path, sizeof(manifest_path), "%s.experts", pack_path);
	(void)snprintf(sock_path, sizeof(sock_path), "%s/wd.sock", dir_tpl);
	write_two_expert_pack(pack_path, manifest_path);

	memset(&cfg, 0, sizeof(cfg));
	cfg.socket_path = sock_path;
	cfg.device_bytes_max = 8ull * TEST_CHUNK_BYTES;
	assert(SparkWeightdServerCreate(&cfg, &srv.srv) == SPARK_STATUS_OK);
	assert(pthread_create(&th, 0, test_srv_main, &srv) == 0);

	memset(&req, 0, sizeof(req));
	req.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
	req.identity.arena_bytes = pack_bytes;
	(void)snprintf(req.identity.model, sizeof(req.identity.model), "w6-lazy-slab");
	assert(SparkSha256File(pack_path, req.identity.pack_sha256) == SPARK_STATUS_OK);
	assert(SparkWeightdIdentityPrepare(&req.identity) == SPARK_STATUS_OK);
	(void)snprintf(req.pack_path, sizeof(req.pack_path), "%s", pack_path);

	memset(&opt, 0, sizeof(opt));
	opt.expert_pool_cap_bytes = 2u * TEST_CHUNK_BYTES;
	opt.timeout_nanoseconds = UINT64_C(30000000000);

	assert(SparkWeightdLazyPackCreate(sock_path, &req, &opt, &pack) == SPARK_STATUS_OK);
	assert(pack != 0 && pack->slab_bytes >= sizeof(*pack));
	assert(SparkWeightdLazyPackSlice(pack, spine_off, 64u, &ro_ptr) == SPARK_STATUS_OK);
	assert(ro_ptr != 0 && ((const uint8_t *)ro_ptr)[0] == 0x7au);
	assert(SparkWeightdLazyPackPrivateSlice(pack, spine_off, 64u, &rw_ptr) == SPARK_STATUS_OK);
	assert(rw_ptr == ro_ptr);
	assert(SparkWeightdLazyPackTakeMeshMapping(pack, &mesh_ptr, &mesh_bytes) == SPARK_STATUS_OK);
	assert(mesh_ptr == 0 && mesh_bytes == 0u);
	assert(SparkWeightdLazyPackDetach(pack, opt.timeout_nanoseconds) == SPARK_STATUS_OK);
	assert(SparkWeightdLazyPackDestroy(pack) == SPARK_STATUS_OK);

	__atomic_store_n(&srv.stop, 1, __ATOMIC_SEQ_CST);
	assert(pthread_join(th, 0) == 0);
	SparkWeightdServerDestroy(srv.srv);
	(void)unlink(pack_path);
	(void)unlink(manifest_path);
	(void)unlink(sock_path);
	(void)rmdir(dir_tpl);
}

static void test_md11_warm_receipt_ck128(void)
{
	char dir_tpl[] = "/var/tmp/sp-md11-spine-XXXXXX";
	char pack_path[256], receipt_path[280];
	char digest[SPARK_SHA256_HEX_BYTES], forged_ck[SPARK_CK128_HEX_BYTES];
	struct stat st_info;
	SparkWeightdSpan spans[4];
	SparkWeightdManifest manifest;
	SparkWeightdReceipt rec1, rec2;
	const char *reason = 0;
	uint8_t *expected = 0, *dest = 0;
	TestEnsureCtx ens = { 0 };
	int32_t fd;
	uint32_t i;

	assert(SparkWeightdDeviceOpen() == SPARK_STATUS_OK);
	assert(mkdtemp(dir_tpl) != 0);
	(void)snprintf(pack_path, sizeof(pack_path), "%s/pack.bin", dir_tpl);
	(void)snprintf(receipt_path, sizeof(receipt_path), "%s.verified", pack_path);
	assert(posix_memalign((void **)&expected, 256u, 4096u) == 0);
	assert(posix_memalign((void **)&dest, 256u, 2048u) == 0);
	for (i = 0u; i < 4096u; i++)
		expected[i] = (uint8_t)((i * 53u + 7u) & 0xffu);

	fd = open(pack_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
	assert(fd >= 0);
	assert(write(fd, expected, 4096u) == 4096);
	assert(SparkSha256File(pack_path, digest) == SPARK_STATUS_OK);
	usleep(1100000);

	memset(&manifest, 0, sizeof(manifest));
	for (i = 0u; i < 4u; i++) {
		spans[i].offset = (uint64_t)i * 1024u + 256u;
		spans[i].bytes = 512u;
		spans[i].compact_offset = (uint64_t)i * 512u;
	}
	manifest.spine = spans;
	manifest.spine_count = 4u;
	manifest.spine_bytes = 2048u;
	manifest.spine_allocation_bytes = 2048u;

	memset(dest, 0, 2048u);
	assert(SparkWeightdSpineLoadEnsured(
		pack_path, fd, &manifest, 4096u, digest,
		dest, 2048u, test_ensure_cb, &ens) == SPARK_STATUS_OK);
	assert(SparkWeightdReceiptLoad(receipt_path, &rec1) == SPARK_STATUS_OK);
	assert(rec1.ck128[0] != 0 && strncmp(rec1.verifier, "client ", 7u) == 0);

	memset(dest, 0, 2048u);
	assert(SparkWeightdSpineLoadEnsured(
		pack_path, fd, &manifest, 4096u, digest,
		dest, 2048u, test_ensure_cb, &ens) == SPARK_STATUS_OK);
	for (i = 0u; i < 4u; i++)
		assert(memcmp(dest + i * 512u, expected + i * 1024u + 256u, 512u) == 0);
	assert(SparkWeightdReceiptLoad(receipt_path, &rec2) == SPARK_STATUS_OK);
	assert(rec2.verified_unix_ns == rec1.verified_unix_ns);

	memcpy(forged_ck, rec1.ck128, sizeof(forged_ck));
	forged_ck[0] = (forged_ck[0] == 'a') ? 'b' : 'a';
	assert(fstat(fd, &st_info) == 0);
	assert(SparkWeightdReceiptRecord(pack_path, fd, &st_info, digest, forged_ck, "client") == SPARK_STATUS_OK);

	assert(SparkWeightdReceiptCheck(pack_path, fd, digest, 0, &reason) == SPARK_STATUS_OK);
	memset(dest, 0, 2048u);
	assert(SparkWeightdSpineLoadEnsured(
		pack_path, fd, &manifest, 4096u, digest,
		dest, 2048u, test_ensure_cb, &ens) == SPARK_STATUS_HASH_MISMATCH);

	(void)close(fd);
	(void)unlink(receipt_path);
	(void)unlink(pack_path);
	(void)rmdir(dir_tpl);
	free(dest);
	free(expected);
}

int main(void)
{
	(void)signal(SIGPIPE, SIG_IGN);
	test_multi_batch_spine_stream();
	test_lazy_pack_slab_and_aliases();
	test_md11_warm_receipt_ck128();
	puts("PASS weightd spine + lazy_pack: 300-span stack-batched spine stream & single-slab lazy pack green");
	return 0;
}

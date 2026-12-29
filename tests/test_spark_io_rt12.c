#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_io.h"

static void test_nemotron_tp2_bf16_row_offset(void)
{
	char dir[] = "/tmp/spark_nem_tp2_XXXXXX";
	char cfg[256], st[256], cmd[640], r0[256], r1[256];
	const char *hdr = "{\"embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]},"
		"\"lm_head.weight\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[32,64]},"
		"\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[64,72]},"
		"\"layers.0.norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[72,80]},"
		"\"layers.0.mixer.up_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[8,4],\"data_offsets\":[80,144]},"
		"\"layers.0.mixer.down_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[4,8],\"data_offsets\":[144,208]}}";
	uint64_t hlen = (uint64_t)strlen(hdr);
	uint16_t raw[104];
	FILE *fp;
	uint8_t b0[8192], b1[8192];
	uint16_t pat_e0[8], pat_e1[8], pat_u0[16], pat_u1[16];
	ssize_t n0, n1;
	int f0, f1;

	if (access("./build/sparkpipe_pack", X_OK) != 0) {
		return;
	}
	assert(mkdtemp(dir) != NULL);
	for (size_t i = 0u; i < 104u; ++i) raw[i] = 0x3c00u;
	for (size_t i = 0u; i < 8u; ++i) { raw[i] = pat_e0[i] = 0x3e11u; raw[8u + i] = pat_e1[i] = 0x4122u; }
	for (size_t i = 0u; i < 16u; ++i) { raw[40u + i] = pat_u0[i] = 0x3d33u; raw[56u + i] = pat_u1[i] = 0x4244u; }

	snprintf(cfg, sizeof(cfg), "%s/config.json", dir);
	fp = fopen(cfg, "wb");
	assert(fp != NULL);
	fputs("{\"hidden_size\":4,\"num_hidden_layers\":1,\"vocab_size\":4,\"hybrid_override_pattern\":\"-\","
		"\"mamba_num_heads\":4,\"mamba_head_dim\":2,\"ssm_state_size\":4,\"n_groups\":2,"
		"\"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":2,\"intermediate_size\":8}", fp);
	fclose(fp);

	snprintf(st, sizeof(st), "%s/model.safetensors", dir);
	fp = fopen(st, "wb");
	assert(fp != NULL);
	assert(fwrite(&hlen, 8u, 1u, fp) == 1u);
	assert(fwrite(hdr, 1u, (size_t)hlen, fp) == (size_t)hlen);
	assert(fwrite(raw, sizeof(raw), 1u, fp) == 1u);
	fclose(fp);

	snprintf(cmd, sizeof(cmd), "./build/sparkpipe_pack pack-nemotron --source %s --out %s --tp 2 >/dev/null", dir, dir);
	assert(system(cmd) == 0);
	snprintf(r0, sizeof(r0), "%s/nemotron_h.tp2.rank00.pack", dir);
	snprintf(r1, sizeof(r1), "%s/nemotron_h.tp2.rank01.pack", dir);
	fp = fopen(r0, "rb"); assert(fp != NULL); n0 = (ssize_t)fread(b0, 1u, sizeof(b0), fp); fclose(fp);
	fp = fopen(r1, "rb"); assert(fp != NULL); n1 = (ssize_t)fread(b1, 1u, sizeof(b1), fp); fclose(fp);
	(void)f0; (void)f1;
	assert(n0 > 64 && n1 > 64 && memcmp(b0, b1, (size_t)n0) != 0);
	assert(memmem(b0, (size_t)n0, pat_e0, sizeof(pat_e0)) != NULL && memmem(b0, (size_t)n0, pat_e1, sizeof(pat_e1)) == NULL);
	assert(memmem(b1, (size_t)n1, pat_e1, sizeof(pat_e1)) != NULL && memmem(b1, (size_t)n1, pat_e0, sizeof(pat_e0)) == NULL);
	assert(memmem(b0, (size_t)n0, pat_u0, sizeof(pat_u0)) != NULL && memmem(b0, (size_t)n0, pat_u1, sizeof(pat_u1)) == NULL);
	assert(memmem(b1, (size_t)n1, pat_u1, sizeof(pat_u1)) != NULL && memmem(b1, (size_t)n1, pat_u0, sizeof(pat_u0)) == NULL);
	(void)unlink(cfg); (void)unlink(st); (void)unlink(r0); (void)unlink(r1); (void)rmdir(dir);
}

static void test_rt12_file_and_pread_bounds(void)
{
	char tmpl[] = "/tmp/spark_io_rt12_XXXXXX";
	int fd = mkstemp(tmpl);
	int pfd[2] = {-1, -1};
	uint8_t payload[8192];
	uint8_t verify[8192];

	assert(fd >= 0);
	(void)unlink(tmpl);
	for (size_t i = 0u; i < sizeof(payload); ++i) {
		payload[i] = (uint8_t)((i * 131u + 17u) & 0xffu);
	}
	memset(verify, 0, sizeof(verify));

	assert(SparkIoPreadAll(-1, verify, 16u, 0u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoPwriteAll(-1, payload, 16u, 0u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoReadAll(-1, verify, 16u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoWriteAll(-1, payload, 16u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoPreadAll(fd, NULL, 16u, 0u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoPwriteAll(fd, NULL, 16u, 0u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoReadAll(fd, NULL, 16u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoWriteAll(fd, NULL, 16u) == SPARK_STATUS_INVALID_ARGUMENT);

	assert(SparkIoReadAll(fd, NULL, 0u) == SPARK_STATUS_OK);
	assert(SparkIoWriteAll(fd, NULL, 0u) == SPARK_STATUS_OK);
	assert(SparkIoPreadAll(fd, NULL, 0u, 0u) == SPARK_STATUS_OK);
	assert(SparkIoPwriteAll(fd, NULL, 0u, 0u) == SPARK_STATUS_OK);

	assert(SparkIoPreadAll(fd, verify, 1u, (uint64_t)INT64_MAX + 1u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoPreadAll(fd, verify, 16u, (uint64_t)INT64_MAX - 8u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoPwriteAll(fd, payload, 1u, (uint64_t)INT64_MAX + 1u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoPwriteAll(fd, payload, 16u, (uint64_t)INT64_MAX - 8u) == SPARK_STATUS_INVALID_ARGUMENT);

	assert(SparkIoPwriteAll(fd, payload, sizeof(payload), 4096u) == SPARK_STATUS_OK);
	assert(SparkIoPreadAll(fd, verify, sizeof(verify), 4096u) == SPARK_STATUS_OK);
	assert(memcmp(payload, verify, sizeof(payload)) == 0);
	assert(SparkIoPreadAll(fd, verify, sizeof(verify), 8192u) == SPARK_STATUS_IO_ERROR);
	(void)close(fd);

	assert(pipe(pfd) == 0);
	memset(verify, 0, sizeof(verify));
	assert(SparkIoWriteAll(pfd[1], payload, 2048u) == SPARK_STATUS_OK);
	(void)close(pfd[1]);
	assert(SparkIoReadAll(pfd[0], verify, 2048u) == SPARK_STATUS_OK);
	assert(memcmp(payload, verify, 2048u) == 0);
	assert(SparkIoReadAll(pfd[0], verify, 1u) == SPARK_STATUS_IO_ERROR);
	(void)close(pfd[0]);
}

static void test_rt12_socket_deadline_bounds(void)
{
	int sfd[2] = {-1, -1};
	uint8_t tx[512];
	uint8_t rx[512];
	uint64_t now;

	assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sfd) == 0);
	for (size_t i = 0u; i < sizeof(tx); ++i) {
		tx[i] = (uint8_t)((i * 53u + 9u) & 0xffu);
	}
	memset(rx, 0, sizeof(rx));
	now = SparkMonotonicNs();
	assert(now > 0u);

	assert(SparkIoRecvAllBefore(-1, rx, 16u, now + UINT64_C(500000000)) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoSendAllBefore(-1, tx, 16u, now + UINT64_C(500000000)) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoRecvAllBefore(sfd[0], NULL, 16u, now + UINT64_C(500000000)) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoSendAllBefore(sfd[0], NULL, 16u, now + UINT64_C(500000000)) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoRecvAllBefore(sfd[0], NULL, 0u, 0u) == SPARK_STATUS_OK);
	assert(SparkIoSendAllBefore(sfd[0], NULL, 0u, 0u) == SPARK_STATUS_OK);

	assert(SparkIoSendAllBefore(sfd[0], tx, sizeof(tx), now + UINT64_C(2000000000)) == SPARK_STATUS_OK);
	assert(SparkIoRecvAllBefore(sfd[1], rx, sizeof(rx), now + UINT64_C(2000000000)) == SPARK_STATUS_OK);
	assert(memcmp(tx, rx, sizeof(tx)) == 0);
	assert(SparkIoRecvAllBefore(sfd[1], rx, 8u, SparkMonotonicNs()) == SPARK_STATUS_BUSY);

	(void)close(sfd[0]);
	(void)close(sfd[1]);
}

int main(void)
{
	test_rt12_file_and_pread_bounds();
	test_rt12_socket_deadline_bounds();
	test_nemotron_tp2_bf16_row_offset();
	printf("PASS test_spark_io_rt12\n");
	return 0;
}

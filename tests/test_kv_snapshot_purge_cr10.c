#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "sparkpipe/spark_kv_snapshot.h"

int main(void)
{
	char tmpl[512];
	const char *td = getenv("TMPDIR");
	snprintf(tmpl, sizeof(tmpl), "%s/spark_cr10_XXXXXX", td && td[0] == '/' ? td : "/var/tmp");
	char *root = mkdtemp(tmpl);
	assert(root != 0);
	char ledger_path[512], store_dir[512], shard_dir[512], lock_path[512], tmp_file[1024];
	snprintf(ledger_path, sizeof(ledger_path), "%s/ledger.bin", root);
	snprintf(store_dir, sizeof(store_dir), "%s/store", root);
	snprintf(shard_dir, sizeof(shard_dir), "%s/store/00", root);
	snprintf(lock_path, sizeof(lock_path), "%s/store/%s", root, SPARK_KV_SNAPSHOT_LOCK_NAME);
	assert(mkdir(store_dir, 0700) == 0);
	assert(mkdir(shard_dir, 0700) == 0);

	SparkKvLedger ledger;
	memset(&ledger, 0, sizeof(ledger));
	assert(SparkKvLedgerOpen(&ledger, ledger_path, 4096u * 1024u) == SPARK_STATUS_OK);

	for (uint32_t i = 0u; i < 6u; i++) {
		char fpath[1024], buf[4096];
		memset(buf, (int)('A' + i), sizeof(buf));
		snprintf(fpath, sizeof(fpath), "%s/%02u%s", shard_dir, i, SPARK_KV_SNAPSHOT_SUFFIX);
		int fd = open(fpath, O_WRONLY | O_CREAT | O_TRUNC, 0600);
		assert(fd >= 0);
		assert(write(fd, buf, sizeof(buf)) == (ssize_t)sizeof(buf));
		close(fd);
	}
	snprintf(tmp_file, sizeof(tmp_file), "%s/%s999", shard_dir, SPARK_KV_SNAPSHOT_TEMPORARY_PREFIX);
	int tfd = open(tmp_file, O_WRONLY | O_CREAT | O_TRUNC, 0600);
	assert(tfd >= 0);
	assert(write(tfd, "stale", 5u) == 5);
	close(tfd);

	struct stat st;
	assert(stat(lock_path, &st) != 0);
	SparkKvSnapshotPurgeResult dir_res = {0};
	assert(SparkKvSnapshotPurgeDirectory(&ledger, store_dir, &dir_res) == SPARK_STATUS_OK);
	assert(stat(lock_path, &st) == 0 && (st.st_mode & 0777) == 0600);
	assert(dir_res.deleted_files == 1u && stat(tmp_file, &st) != 0);

	uint64_t freed = 0u;
	assert(SparkKvSnapshotPurgeOldest(&ledger, store_dir, 4096u, &freed) == SPARK_STATUS_OK);
	assert(freed == 4096u);

	uint32_t remaining = 0u;
	for (uint32_t i = 0u; i < 6u; i++) {
		char fpath[1024];
		snprintf(fpath, sizeof(fpath), "%s/%02u%s", shard_dir, i, SPARK_KV_SNAPSHOT_SUFFIX);
		if (stat(fpath, &st) == 0) {
			remaining++;
			unlink(fpath);
		}
	}
	assert(remaining == 5u);

	SparkKvLedgerClose(&ledger);
	unlink(lock_path);
	rmdir(shard_dir);
	rmdir(store_dir);
	unlink(ledger_path);
	rmdir(root);
	printf("PASS test_kv_snapshot_purge_cr10\n");
	return 0;
}

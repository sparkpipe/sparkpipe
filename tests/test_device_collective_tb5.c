#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "inference/runner/device_collective.h"
#include "sparkpipe/spark_device.h"

#define TEST_RANKS 8u
#define TEST_SMALL_WORDS 1031u
#define TEST_LARGE_WORDS 300000u

typedef struct TestRankArg
{
	uint32_t rank;
	uint32_t words;
	uint16_t base_port;
	const char *const *hosts;
	int ok;
} TestRankArg;

static const char *test_hosts[TEST_RANKS] = {
	"127.0.0.1", "127.0.0.1", "127.0.0.1", "127.0.0.1",
	"127.0.0.1", "127.0.0.1", "127.0.0.1", "127.0.0.1"
};

static const char *test_topology_hosts[TEST_RANKS] = {
	"m5u0", "m5u1", "m5u2", "m5u3", "m5u4", "m5u5", "m5u6", "m5u7"
};

static void *TestRankThread(void *arg_ptr)
{
	TestRankArg *arg = (TestRankArg *)arg_ptr;
	SparkDeviceCollective coll = { 0 };
	SparkDeviceQueue *queue = 0;
	SparkDeviceBuffer local_buf = { 0 }, lanes_buf = { 0 }, stride_buf = { 0 };
	const uint32_t words = arg->words;
	const uint64_t bytes = (uint64_t)words * sizeof(uint32_t);
	arg->ok = 0;
	if ( SparkDeviceQueueCreate(&queue, "tb5 test") != SPARK_STATUS_OK ) return(0);
	if ( SparkDeviceCollectiveTb5Create(&coll, TEST_RANKS, arg->rank, arg->hosts, arg->base_port) != SPARK_STATUS_OK ) goto done;
	if ( SparkDeviceAllocate(&local_buf, SPARK_DEVICE_SPACE_SHARED_COHERENT, bytes, "local") != SPARK_STATUS_OK ) goto done;
	if ( SparkDeviceAllocate(&lanes_buf, SPARK_DEVICE_SPACE_SHARED_COHERENT, bytes * TEST_RANKS, "lanes") != SPARK_STATUS_OK ) goto done;
	if ( SparkDeviceAllocate(&stride_buf, SPARK_DEVICE_SPACE_SHARED_COHERENT, bytes * TEST_RANKS, "stride") != SPARK_STATUS_OK ) goto done;
	for ( uint32_t round = 0u; round < 3u; round++ )
	{
		uint32_t *lp = (uint32_t *)local_buf.host;
		for ( uint32_t i = 0u; i < words; i++ ) lp[i] = (round << 28) | (arg->rank << 20) | (i & 0xfffffu);
		if ( coll.exchange(coll.context, arg->rank, 0, (SparkDeviceRange){ &local_buf, 0u }, 0u, bytes,
			(SparkDeviceRange){ &lanes_buf, 0u }) != SPARK_STATUS_OK ) goto done;
		const uint32_t *out = (const uint32_t *)lanes_buf.host;
		for ( uint32_t r = 0u; r < TEST_RANKS; r++ )
		{
			for ( uint32_t i = 0u; i < words; i++ )
			{
				const uint32_t expect = (round << 28) | (r << 20) | (i & 0xfffffu);
				if ( out[(size_t)r * words + i] != expect )
				{
					fprintf(stderr, "allgather mismatch round=%u rank=%u src=%u idx=%u got=%u expect=%u\n",
						round, arg->rank, r, i, out[(size_t)r * words + i], expect);
					goto done;
				}
			}
		}
		uint32_t *sp = (uint32_t *)stride_buf.host;
		for ( uint32_t dst = 0u; dst < TEST_RANKS; dst++ )
			for ( uint32_t i = 0u; i < words; i++ )
				sp[(size_t)dst * words + i] = (round << 28) | (arg->rank << 24) | (dst << 20) | (i & 0xfffffu);
		if ( coll.exchange(coll.context, arg->rank, queue, (SparkDeviceRange){ &stride_buf, 0u }, bytes, bytes,
			(SparkDeviceRange){ &lanes_buf, 0u }) != SPARK_STATUS_OK ) goto done;
		if ( SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER) != SPARK_STATUS_OK ) goto done;
		for ( uint32_t src = 0u; src < TEST_RANKS; src++ )
		{
			for ( uint32_t i = 0u; i < words; i++ )
			{
				const uint32_t expect = (round << 28) | (src << 24) | (arg->rank << 20) | (i & 0xfffffu);
				if ( out[(size_t)src * words + i] != expect )
				{
					fprintf(stderr, "alltoall mismatch round=%u rank=%u src=%u idx=%u got=%u expect=%u\n",
						round, arg->rank, src, i, out[(size_t)src * words + i], expect);
					goto done;
				}
			}
		}
	}
	arg->ok = 1;
done:
	if ( stride_buf.handle != 0u ) (void)SparkDeviceFree(&stride_buf);
	if ( lanes_buf.handle != 0u ) (void)SparkDeviceFree(&lanes_buf);
	if ( local_buf.handle != 0u ) (void)SparkDeviceFree(&local_buf);
	SparkDeviceCollectiveTb5Destroy(&coll);
	if ( queue != 0 ) (void)SparkDeviceQueueDestroy(queue);
	return(0);
}

static int WriteTopologyFixture(char *path, size_t cap)
{
	snprintf(path, cap, "/tmp/spark_tb5_topo_%d.json", (int)getpid());
	FILE *fp = fopen(path, "wb");
	if ( fp == 0 ) return(0);
	fprintf(fp, "{\"nodes\":[");
	for ( uint32_t i = 0u; i < TEST_RANKS; i++ )
		fprintf(fp, "%s{\"rank\":%u,\"host\":\"m5u%u\",\"lan_ip\":\"198.51.100.%u\"}", i != 0u ? "," : "", i, i, 10u + i);
	fprintf(fp, "],\"tb5_links\":[");
	uint32_t link_id = 0u;
	for ( uint32_t u = 0u; u < TEST_RANKS; u++ )
		for ( uint32_t v = u + 1u; v < TEST_RANKS; v++, link_id++ )
			fprintf(fp, "%s{\"id\":%u,\"a\":{\"host\":\"m5u%u\",\"rdma\":\"rdma_en%u\",\"ip\":\"127.0.0.1\"},"
				"\"b\":{\"host\":\"m5u%u\",\"rdma\":\"rdma_en%u\",\"ip\":\"127.0.0.1\"}}",
				link_id != 0u ? "," : "", link_id, u, v, v, u);
	fprintf(fp, "]}\n");
	fclose(fp);
	return(1);
}

static int RunMeshCase(const char *missing_chord, const char *const *hosts, uint16_t base_port, uint32_t words)
{
	pthread_t threads[TEST_RANKS];
	TestRankArg args[TEST_RANKS];
	if ( missing_chord == 0 )
	{
		if ( unsetenv("SPARK_TB5_MISSING_CHORD") != 0 ) return(0);
	}
	else if ( setenv("SPARK_TB5_MISSING_CHORD", missing_chord, 1) != 0 )
	{
		return(0);
	}
	for ( uint32_t r = 0u; r < TEST_RANKS; r++ )
	{
		args[r] = (TestRankArg){ .rank = r, .words = words, .base_port = base_port, .hosts = hosts, .ok = 0 };
		if ( pthread_create(&threads[r], 0, TestRankThread, &args[r]) != 0 ) return(0);
	}
	int all_ok = 1;
	for ( uint32_t r = 0u; r < TEST_RANKS; r++ )
	{
		(void)pthread_join(threads[r], 0);
		if ( args[r].ok == 0 ) all_ok = 0;
	}
	return(all_ok);
}

int main(void)
{
	char topo_path[256];
	const char *mock_verbs = getenv("SPARK_TB5_VERBS_LIB");
	if ( SparkDeviceInitialize(0) != SPARK_STATUS_OK ) return(1);
	(void)setenv("SPARK_COLLECTIVE_AUTH_KEY", "tb5-test-shared-secret-key", 0);
	(void)setenv("SPARK_TB5_FORCE_TCP", "1", 1);
	const int k8_default_ok = RunMeshCase(0, test_hosts, 41700u, TEST_SMALL_WORDS);
	const int k8_none_ok = k8_default_ok != 0 ? RunMeshCase("none", test_hosts, 41720u, TEST_SMALL_WORDS) : 0;
	const int k8_relay_ok = k8_none_ok != 0 ? RunMeshCase("0:7", test_hosts, 41740u, TEST_SMALL_WORDS) : 0;
	int k8_topo_ok = 0;
	int k8_rdma_ok = 1;
	if ( k8_relay_ok != 0 && WriteTopologyFixture(topo_path, sizeof(topo_path)) != 0 )
	{
		(void)setenv("SPARK_TB5_TOPOLOGY_JSON", topo_path, 1);
		k8_topo_ok = RunMeshCase("none", test_topology_hosts, 41760u, TEST_SMALL_WORDS);
		if ( k8_topo_ok != 0 && mock_verbs != 0 && mock_verbs[0] != '\0' )
		{
			(void)unsetenv("SPARK_TB5_FORCE_TCP");
			k8_rdma_ok = RunMeshCase("none", test_topology_hosts, 41780u, TEST_LARGE_WORDS);
		}
		(void)unsetenv("SPARK_TB5_TOPOLOGY_JSON");
		(void)unlink(topo_path);
	}
	(void)SparkDeviceShutdown();
	if ( k8_default_ok == 0 || k8_none_ok == 0 || k8_relay_ok == 0 || k8_topo_ok == 0 || k8_rdma_ok == 0 ) return(1);
	printf("test_device_collective_tb5: 8-rank full K8 + K8-e relay + /30 topology JSON%s PASS\n",
		(mock_verbs != 0 && mock_verbs[0] != '\0') ? " + multi-wave pre-posted RDMA RC QPs" : "");
	return(0);
}

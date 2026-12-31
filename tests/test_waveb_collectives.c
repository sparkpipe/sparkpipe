#include <arpa/inet.h>
#include <assert.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "inference/runner/device_collective.h"
#include "inference/runner/device_collective_tb5_verbs.h"
#include "inference/runner/device_collective_auth.h"

typedef struct MockTb5State {
	int32_t last_qp_type;
	uint32_t last_send_len;
	uint32_t next_recv_bad_wr;
	uint32_t dev_token;
	uint32_t ctx_token;
	uint32_t pd_token;
	uint32_t cq_token;
	void *devs[2];
	Tb5IbvMr mrs[8];
	uint32_t mr_n;
	Tb5IbvQpHdr qps[8];
	uint32_t qp_n;
} MockTb5State;

static MockTb5State g_mtb5;
static Tb5Context g_tctx;

static void **mock_get_devs(int32_t *num)
{
	void **list = g_mtb5.devs;
	list[0] = &g_mtb5.dev_token;
	list[1] = 0;
	*num = 1;
	return list;
}

static void mock_free_devs(void **list)
{
	(void)list;
}

static const char *mock_dev_name(void *dev)
{
	(void)dev;
	return "mock_rdma0";
}

static void *mock_open_dev(void *dev)
{
	(void)dev;
	return &g_mtb5.ctx_token;
}

static int32_t mock_close_obj(void *obj)
{
	(void)obj;
	return 0;
}

static void *mock_alloc_pd(void *ctx)
{
	(void)ctx;
	return &g_mtb5.pd_token;
}

static Tb5IbvMr *mock_reg_stub_mr(void *pd, void *buf, size_t len, int32_t acc)
{
	Tb5IbvMr *mr = &g_mtb5.mrs[g_mtb5.mr_n++ & 7u];
	(void)pd;
	(void)acc;
	mr->addr = buf;
	mr->length = len;
	mr->lkey = 0x55aau;
	mr->rkey = 0x66bbu;
	return mr;
}

static int32_t mock_dereg_stub_mr(void *mr)
{
	(void)mr;
	return 0;
}

static void *mock_create_cq(void *ctx, int32_t cqe, void *cq_ctx, void *ch, int32_t vec)
{
	(void)ctx;
	(void)cqe;
	(void)cq_ctx;
	(void)ch;
	(void)vec;
	return &g_mtb5.cq_token;
}

static void *mock_create_stub_qp(void *pd, Tb5IbvQpInitAttr *attr)
{
	Tb5IbvQpHdr *qp = &g_mtb5.qps[g_mtb5.qp_n++ & 7u];
	memset(qp, 0, sizeof(*qp));
	qp->pd = pd;
	g_mtb5.last_qp_type = attr->qp_type;
	qp->qp_num = 0x7123u;
	return qp;
}

static int32_t mock_destroy_stub_qp(void *qp)
{
	(void)qp;
	return 0;
}

static int32_t mock_mod_stub_qp(void *qp, Tb5IbvQpAttr *attr, int32_t mask)
{
	(void)qp;
	(void)attr;
	(void)mask;
	return 0;
}

static int32_t mock_query_stub_port(void *ctx, uint8_t port, Tb5IbvPortAttr *pa)
{
	(void)ctx;
	(void)port;
	pa->state = 4;
	pa->lid = 1u;
	pa->active_mtu = 5;
	return 0;
}

static int32_t mock_query_gid(void *ctx, uint8_t port, int32_t idx, Tb5IbvGid *gid)
{
	(void)ctx;
	(void)port;
	(void)idx;
	memset(gid, 0, sizeof(*gid));
	gid->raw[10] = 0xffu;
	gid->raw[11] = 0xffu;
	gid->raw[12] = 127u;
	gid->raw[15] = 1u;
	return 0;
}

static int32_t mock_post_send(void *qp, void *wr_p, void *bad_p)
{
	Tb5IbvSendWr *wr = (Tb5IbvSendWr *)wr_p;
	(void)qp;
	(void)bad_p;
	assert(wr != 0 && wr->num_sge == 1 && wr->sg_list != 0);
	g_mtb5.last_send_len = wr->sg_list[0].length;
	return 0;
}

static int32_t mock_post_recv(void *qp, void *wr, void *bad)
{
	(void)qp;
	(void)wr;
	(void)bad;
	return 0;
}

static int32_t mock_poll_cq(void *cq, int32_t lim, Tb5IbvWc *swc)
{
	(void)cq;
	if (lim <= 0) {
		return 0;
	}
	memset(&swc[0], 0, sizeof(swc[0]));
	swc[0].wr_id = g_mtb5.next_recv_bad_wr != 0u
		? (TB5_RDMA_RECV_TAG | 3u)
		: (TB5_RDMA_RECV_TAG | 0u);
	swc[0].status = 0;
	swc[0].opcode = 3;
	swc[0].byte_len = TB5_RDMA_SLOT;
	return 1;
}

static void fill_mock_tb5_api(Tb5VerbsApi *api)
{
	memset(api, 0, sizeof(*api));
	api->ok = 1u;
	api->fn[0] = (void *)(uintptr_t)mock_get_devs;
	api->fn[1] = (void *)(uintptr_t)mock_free_devs;
	api->fn[2] = (void *)(uintptr_t)mock_dev_name;
	api->fn[3] = (void *)(uintptr_t)mock_open_dev;
	api->fn[4] = (void *)(uintptr_t)mock_close_obj;
	api->fn[5] = (void *)(uintptr_t)mock_alloc_pd;
	api->fn[6] = (void *)(uintptr_t)mock_close_obj;
	api->fn[7] = (void *)(uintptr_t)mock_reg_stub_mr;
	api->fn[8] = (void *)(uintptr_t)mock_dereg_stub_mr;
	api->fn[9] = (void *)(uintptr_t)mock_create_cq;
	api->fn[10] = (void *)(uintptr_t)mock_close_obj;
	api->fn[11] = (void *)(uintptr_t)mock_create_stub_qp;
	api->fn[12] = (void *)(uintptr_t)mock_mod_stub_qp;
	api->fn[13] = (void *)(uintptr_t)mock_destroy_stub_qp;
	api->fn[14] = (void *)(uintptr_t)mock_query_stub_port;
	api->fn[15] = (void *)(uintptr_t)mock_query_gid;
	api->fn[16] = (void *)(uintptr_t)mock_post_send;
	api->fn[17] = (void *)(uintptr_t)mock_post_recv;
	api->fn[18] = (void *)(uintptr_t)mock_poll_cq;
}

static void test_sd03_rdma_safety(void)
{
	Tb5Context *ctx = &g_tctx;
	Tb5RdmaWire loc;
	uint32_t rd = 0u;
	memset(ctx, 0, sizeof(*ctx));
	memset(&g_mtb5, 0, sizeof(g_mtb5));
	fill_mock_tb5_api(&ctx->verbs);
	assert(tb5_init_peer_verbs(ctx, 1u, 0x1234u, &loc) == 1);
	assert(g_mtb5.last_qp_type == TB5_IBV_QPT_RC);
	assert(ntohl(loc.qpn) == 0x7123u);
	for (uint32_t c = 0u; c < TB5_RDMA_DEPTH; c++) {
		for (uint32_t b = 0u; b < TB5_RDMA_SLOT; b += 4096u) {
			assert(ctx->rdma[1].send_buf[c][b] == 0u);
		}
	}
	assert(tb5_post_send_slot(&ctx->verbs, &ctx->rdma[1], 0u, 0u) == -1);
	assert(tb5_post_send_slot(&ctx->verbs, &ctx->rdma[1], 0u, TB5_RDMA_SLOT + 1u) == -1);
	assert(tb5_post_send_slot(&ctx->verbs, &ctx->rdma[1], 0u, 72u) == 0);
	assert(g_mtb5.last_send_len == 72u);
	ctx->rdma[1].cq_slot = 0u;
	g_mtb5.next_recv_bad_wr = 1u;
	assert(tb5_poll_cq_side(&ctx->verbs, &ctx->rdma[1], 1u, 1u, &rd) == SPARK_STATUS_IO_ERROR);
	tb5_free_rdma_peer(&ctx->verbs, &ctx->rdma[1]);
}

typedef struct AuthRankJob {
	uint32_t rank;
	uint16_t base_port;
	int32_t ok;
} AuthRankJob;

static void *run_tcp_rank_thread(void *arg_ptr)
{
	AuthRankJob *job = (AuthRankJob *)arg_ptr;
	static const char *const hosts[2] = {"127.0.0.1", "127.0.0.1"};
	SparkDeviceCollective coll = {0};
	SparkDeviceQueue *queue = 0;
	SparkDeviceBuffer in_buf = {0}, out_buf = {0};
	const uint64_t bytes = 16u * sizeof(uint32_t);
	if (SparkDeviceQueueCreate(&queue, "w10b tcp") != SPARK_STATUS_OK) {
		return 0;
	}
	if (SparkDeviceCollectiveTcpCreate(&coll, 2u, job->rank, hosts, job->base_port) == SPARK_STATUS_OK) {
		if (SparkDeviceAllocate(&in_buf, SPARK_DEVICE_SPACE_SHARED_COHERENT, bytes, "in") == SPARK_STATUS_OK &&
				SparkDeviceAllocate(&out_buf, SPARK_DEVICE_SPACE_SHARED_COHERENT, bytes * 2u, "out") == SPARK_STATUS_OK) {
			uint32_t *src = (uint32_t *)in_buf.host;
			for (uint32_t i = 0u; i < 16u; i++) {
				src[i] = (job->rank << 16) | (i + 7u);
			}
			if (coll.exchange(coll.context, job->rank, queue, (SparkDeviceRange){&in_buf, 0u}, 0u, bytes,
					(SparkDeviceRange){&out_buf, 0u}) == SPARK_STATUS_OK) {
				const uint32_t *dst = (const uint32_t *)out_buf.host;
				assert(coll.exchange(0, job->rank, queue, (SparkDeviceRange){&in_buf, 0u}, 0u, bytes, (SparkDeviceRange){&out_buf, 0u}) == SPARK_STATUS_IO_ERROR);
					assert(coll.exchange(coll.context, job->rank, queue, (SparkDeviceRange){&in_buf, 0u}, UINT64_C(1) << 40u, bytes, (SparkDeviceRange){&out_buf, 0u}) == SPARK_STATUS_INVALID_ARGUMENT);
					job->ok = (dst[0] == 7u && dst[16] == ((1u << 16) | 7u)) ? 1 : 0;
			}
		}
		SparkDeviceFree(&out_buf);
		SparkDeviceFree(&in_buf);
		SparkDeviceCollectiveTcpDestroy(&coll);
	}
	SparkDeviceQueueDestroy(queue);
	return 0;
}

static void *run_rogue_intruder(void *arg_ptr)
{
	uint16_t port = *(const uint16_t *)arg_ptr;
	static const char *const hosts[2] = {"127.0.0.1", "127.0.0.1"};
	DcAuthSpec spoof_spec = {UINT32_C(0xdeadbeef), 2u, 1u, port, 0u, hosts, 0, 0};
	for (uint32_t attempt = 0u; attempt < 4u; attempt++) {
		int32_t fd = socket(AF_INET, SOCK_STREAM, 0);
		struct sockaddr_in addr;
		memset(&addr, 0, sizeof(addr));
		addr.sin_family = AF_INET;
		addr.sin_port = htons(port);
		(void)inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
		if (fd >= 0 && connect(fd, (const struct sockaddr *)&addr, sizeof(addr)) == 0) {
			if ((attempt & 1u) == 0u) {
				uint32_t fake_rank = 1u;
				(void)send(fd, &fake_rank, sizeof(fake_rank), DC_SEND_FLAGS);
			} else {
				assert(dc_auth_dial(fd, &spoof_spec, 0u) != 0);
			}
		}
		if (fd >= 0) {
			close(fd);
		}
		usleep(2000u);
	}
	return 0;
}

static void test_sd04_bootstrap_auth(void)
{
	static const char *const bad_v4[2] = {"0.0.0.0", "127.0.0.1"};
	static const char *const bad_v6[2] = {"::", "::1"};
	SparkDeviceCollective coll = {0};
	uint16_t base_port = (uint16_t)(39200u + ((uint32_t)getpid() % 4000u));
	AuthRankJob jobs[2] = {{0u, base_port, 0}, {1u, base_port, 0}};
	pthread_t th[2], rogue;

	assert(SparkDeviceCollectiveTcpCreate(&coll, 2u, 0u, bad_v4, base_port) != SPARK_STATUS_OK);
	assert(SparkDeviceCollectiveTb5Create(&coll, 2u, 0u, bad_v4, base_port) != SPARK_STATUS_OK);
	assert(SparkDeviceCollectiveTcpCreate(&coll, 2u, 0u, bad_v6, base_port) != SPARK_STATUS_OK);

	setenv("SPARK_COLLECTIVE_AUTH_KEY", "pair3-w10b-shared-secret", 1);
	assert(pthread_create(&th[0], 0, run_tcp_rank_thread, &jobs[0]) == 0);
	usleep(5000u);
	assert(pthread_create(&rogue, 0, run_rogue_intruder, &base_port) == 0);
	(void)pthread_join(rogue, 0);
	assert(pthread_create(&th[1], 0, run_tcp_rank_thread, &jobs[1]) == 0);
	(void)pthread_join(th[0], 0);
	(void)pthread_join(th[1], 0);
	assert(jobs[0].ok == 1 && jobs[1].ok == 1);
	unsetenv("SPARK_COLLECTIVE_AUTH_KEY");
}


static void test_sp3251_crypto_and_acl(void)
{
	static const uint8_t rfc_v2[32] = {
		0x5bu,0xdcu,0xc1u,0x46u,0xbfu,0x60u,0x75u,0x4eu,0x6au,0x04u,0x24u,0x26u,0x08u,0x95u,0x75u,0xc7u,
		0x5au,0x00u,0x3fu,0x08u,0x9du,0x27u,0x39u,0x83u,0x9du,0xecu,0x58u,0xb9u,0x64u,0xecu,0x38u,0x43u};
	static const uint8_t rfc_v6[32] = {
		0x60u,0xe4u,0x31u,0x59u,0x1eu,0xe0u,0xb6u,0x7fu,0x0du,0x8au,0x26u,0xaau,0xcbu,0xf5u,0xb7u,0x7fu,
		0x8eu,0x0bu,0xc6u,0x21u,0x37u,0x28u,0xc5u,0x14u,0x05u,0x46u,0x04u,0x0fu,0x0eu,0xe3u,0x7fu,0x54u};
	static const char msg2[] = "what do ya want for nothing?";
	static const char msg6[] = "Test Using Larger Than Block-Size Key - Hash Key First";
	uint8_t k6[131], out[32], out2[32];
	SparkHmacSha256 st;
	memset(k6, 0xaau, sizeof(k6));
	spark_hmac_sha256("Jefe", 4u, msg2, sizeof(msg2) - 1u, out);
	assert(spark_ct_eq32(out, rfc_v2) == 1u);
	spark_hmac_init(&st, "Jefe", 4u);
	spark_hmac_update(&st, msg2, 10u);
	spark_hmac_update(&st, msg2 + 10u, sizeof(msg2) - 11u);
	spark_hmac_final(&st, out2);
	assert(spark_ct_eq32(out2, rfc_v2) == 1u);
	out2[31] ^= 1u;
	assert(spark_ct_eq32(out2, rfc_v2) == 0u);
	spark_hmac_sha256(k6, sizeof(k6), msg6, sizeof(msg6) - 1u, out);
	assert(spark_ct_eq32(out, rfc_v6) == 1u);

	static const char *const hosts[2] = {"127.0.0.1", "127.0.0.1"};
	DcAuthSpec sp = {0x1234u, 2u, 0u, 39000u, 0u, hosts, 0, 0};
	struct sockaddr_storage ss;
	memset(&ss, 0, sizeof(ss));
	assert(dc_peer_addr_allowed(0, &sp, 1u) == 0u);
	ss.ss_family = AF_UNSPEC;
	assert(dc_peer_addr_allowed(&ss, &sp, 1u) == 0u);
	ss.ss_family = AF_UNIX;
	assert(dc_peer_addr_allowed(&ss, &sp, 1u) == 0u);
	struct sockaddr_in *s4 = (struct sockaddr_in *)&ss;
	memset(&ss, 0, sizeof(ss));
	s4->sin_family = AF_INET;
	assert(dc_peer_addr_allowed(&ss, &sp, 1u) == 0u);
	(void)inet_pton(AF_INET, "127.0.0.2", &s4->sin_addr);
	assert(dc_peer_addr_allowed(&ss, &sp, 1u) == 0u);
	(void)inet_pton(AF_INET, "127.0.0.1", &s4->sin_addr);
	assert(dc_peer_addr_allowed(&ss, &sp, 1u) == 1u);

	char kf[128], sl[128], sec[256];
	size_t slen = 0u;
	SparkDeviceCollective coll = {0};
	snprintf(kf, sizeof(kf), "/tmp/sp3251-key-%d", (int)getpid());
	snprintf(sl, sizeof(sl), "/tmp/sp3251-sym-%d", (int)getpid());
	unlink(kf);
	unlink(sl);
	unsetenv("SPARK_COLLECTIVE_AUTH_KEY");
	unsetenv("SPARK_TB5_AUTH_KEY");
	setenv("SPARK_COLLECTIVE_AUTH_KEY_FILE", kf, 1);
	assert(dc_resolve_secret(sec, &slen) == 0u);
	assert(SparkDeviceCollectiveTcpCreate(&coll, 2u, 0u, hosts, 39100u) == SPARK_STATUS_IO_ERROR);
	int fd = open(kf, O_WRONLY | O_CREAT | O_TRUNC, 0644);
	assert(fd >= 0 && write(fd, "supersecret-sp3251\n", 19u) == 19);
	(void)fchmod(fd, 0644);
	close(fd);
	assert(dc_resolve_secret(sec, &slen) == 0u);
	assert(chmod(kf, 0600) == 0);
	assert(dc_resolve_secret(sec, &slen) == 1u && slen == 18u);
	assert(symlink(kf, sl) == 0);
	setenv("SPARK_COLLECTIVE_AUTH_KEY_FILE", sl, 1);
	assert(dc_resolve_secret(sec, &slen) == 0u);
	unsetenv("SPARK_COLLECTIVE_AUTH_KEY_FILE");
	setenv("SPARK_COLLECTIVE_AUTH_KEY", "", 1);
	assert(dc_resolve_secret(sec, &slen) == 0u);
	unsetenv("SPARK_COLLECTIVE_AUTH_KEY");
	unlink(sl);
	unlink(kf);
}

int main(void)
{
	assert(SparkDeviceInitialize(0) == SPARK_STATUS_OK);
	test_sd03_rdma_safety();
	test_sd04_bootstrap_auth();
	test_sp3251_crypto_and_acl();
	(void)SparkDeviceShutdown();
	fprintf(stderr, "test_waveb_collectives: PASS\n");
	return 0;
}

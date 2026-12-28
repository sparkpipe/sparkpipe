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

#include "../ring/transport/weight_stream.c"
#include "inference/runner/device_collective.h"
#include "inference/runner/device_collective_tb5_verbs.h"
#include "inference/kernels/dspark_draft_stage_common.h"

SparkGpuError SparkGpuMalloc(void **device_ptr, size_t size)
{
	*device_ptr = calloc(1u, size != 0u ? size : 1u);
	return *device_ptr != 0 ? SPARK_GPU_SUCCESS : SPARK_GPU_ERROR_MEMORY_ALLOCATION;
}

SparkGpuError SparkGpuFree(void *device_ptr)
{
	free(device_ptr);
	return SPARK_GPU_SUCCESS;
}

typedef struct MockTb5State {
	int32_t last_qp_type;
	uint32_t last_send_len;
	uint32_t next_recv_bad_wr;
	uint32_t dev_token;
	uint32_t ctx_token;
	uint32_t pd_token;
	uint32_t cq_token;
} MockTb5State;

static MockTb5State g_mtb5;

static void **mock_get_devs(int32_t *num)
{
	void **list = (void **)calloc(2u, sizeof(void *));
	list[0] = &g_mtb5.dev_token;
	*num = 1;
	return list;
}

static void mock_free_devs(void **list)
{
	free(list);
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

static void *mock_reg_stub_mr(void *pd, void *buf, size_t len, int32_t acc)
{
	Tb5StubMr *mr = (Tb5StubMr *)malloc(sizeof(Tb5StubMr));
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
	free(mr);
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

static void *mock_create_stub_qp(void *pd, Tb5StubQpInitAttr *attr)
{
	uint32_t *qp = (uint32_t *)malloc(sizeof(uint32_t));
	(void)pd;
	g_mtb5.last_qp_type = attr->qp_type;
	*qp = 0x7123u;
	return qp;
}

static int32_t mock_destroy_stub_qp(void *qp)
{
	free(qp);
	return 0;
}

static int32_t mock_mod_stub_qp(void *qp, Tb5StubQpAttr *attr, int32_t mask)
{
	(void)qp;
	(void)attr;
	(void)mask;
	return 0;
}

static int32_t mock_query_stub_port(void *ctx, uint8_t port, Tb5StubPortAttr *pa)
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

static int32_t mock_post_send(void *qp, Tb5IbvSendWr *wr, Tb5IbvSendWr **bad)
{
	(void)qp;
	(void)bad;
	assert(wr != 0 && wr->num_sge == 1 && wr->sg_list != 0);
	g_mtb5.last_send_len = wr->sg_list[0].v.length;
	return 0;
}

static int32_t mock_post_recv(void *qp, Tb5IbvRecvWr *wr, Tb5IbvRecvWr **bad)
{
	(void)qp;
	(void)wr;
	(void)bad;
	return 0;
}

static int32_t mock_poll_cq(void *cq, int32_t lim, Tb5StubWc *swc)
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
	return 1;
}

static void fill_mock_tb5_api(Tb5VerbsApi *api)
{
	memset(api, 0, sizeof(*api));
	api->ok = 1u;
	api->stub_abi = 1u;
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
	Tb5Context *ctx = (Tb5Context *)calloc(1u, sizeof(Tb5Context));
	Tb5RdmaWire loc;
	uint32_t rd = 0u;
	void *dirty = malloc(TB5_RDMA_SLOT);
	assert(ctx != 0 && dirty != 0);
	memset(dirty, 0xa5, TB5_RDMA_SLOT);
	free(dirty);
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
	assert(tb5_poll_recv_cq(&ctx->verbs, &ctx->rdma[1], 1u, &rd) == SPARK_STATUS_IO_ERROR);
	tb5_free_rdma_peer(&ctx->verbs, &ctx->rdma[1]);
	free(ctx);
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

static uint8_t g_ws_region[1u << 18];

static SparkStatus ws_test_gather(void *ctx, const void *mine, void *all, uint64_t bpr)
{
	const uint32_t rank = *(const uint32_t *)ctx;
	SparkWeightStreamEndpoint (*tbl)[WEIGHT_STREAM_ROW] = (SparkWeightStreamEndpoint (*)[WEIGHT_STREAM_ROW])all;
	memset(all, 0, (size_t)bpr * 4u);
	memcpy(tbl[rank], mine, (size_t)bpr);
	for (uint32_t p = 0u; p < 4u; p++) {
		if (p != rank) {
			tbl[p][rank].qpn = 0x7000u + p;
			tbl[p][rank].rkey = 0x51u;
			tbl[p][rank].address = 0x1000u;
			tbl[p][rank].gid[10] = 0xffu;
			tbl[p][rank].gid[11] = 0xffu;
			tbl[p][rank].gid[12] = 10u;
			tbl[p][rank].gid[15] = (uint8_t)(1u + p);
		}
	}
	return SPARK_STATUS_OK;
}

static void test_sd08_weight_stream(void)
{
	uint32_t rank = 0u;
	SparkWeightStream *stream = 0;
	SparkWeightStreamConfig cfg;
	WeightStreamCall call;
	WeightStreamArrival a1, a2, a3, unsched, r1, r2;

	spark_stub_ibv_reset();
	memset(&cfg, 0, sizeof(cfg));
	cfg.rank = 0u;
	cfg.ranks = 4u;
	cfg.chunk_bytes = 4096u;
	cfg.depth = 8u;
	cfg.fabric_gid_index = 3u;
	cfg.pair_gid_index = 3u;
	cfg.traffic_class = 106u;
	cfg.fabric_device = "rocep1s0f1";
	cfg.region = g_ws_region;
	cfg.region_bytes = sizeof(g_ws_region);
	cfg.gather = ws_test_gather;
	cfg.gather_context = &rank;
	assert(SparkWeightStreamOpen(&cfg, &stream) == SPARK_STATUS_OK);

	stream->call_epoch = 10u;
	a1 = (WeightStreamArrival){10u, 5u, 0u, 1u, 0u, 0u};
	a2 = (WeightStreamArrival){10u, 261u, 0u, 2u, 0u, 0u};
	a3 = (WeightStreamArrival){10u, 0x3a000005u, 0u, 2u, 0u, 0u};
	unsched = (WeightStreamArrival){10u, 5u, 0u, 3u, 0u, 0u};
	r1 = (WeightStreamArrival){10u, 5u, 0u, 1u, 1u, 0u};
	r2 = (WeightStreamArrival){10u, 5u, 0u, 1u, 1u, 0u};
	assert(ws_stash_early(stream, &a1) == SPARK_STATUS_OK);
	assert(ws_stash_early(stream, &a2) == SPARK_STATUS_OK);
	assert(ws_stash_early(stream, &a3) == SPARK_STATUS_OK);
	assert(ws_stash_early(stream, &unsched) == SPARK_STATUS_OK);
	assert(ws_stash_early(stream, &r1) == SPARK_STATUS_OK);
	assert(ws_stash_early(stream, &r2) == SPARK_STATUS_OK);

	memset(&call, 0, sizeof(call));
	call.tag = 5u;
	call.peer_exp[0][1] = 1u;
	call.peer_exp[0][2] = 1u;
	assert(ws_drain_early(stream, &call) == SPARK_STATUS_OK);
	assert(call.got[0] == 1u);
	assert(call.peer_got[0][1] == 1u);
	assert(call.peer_got[0][2] == 0u);
	assert(call.ready[0] == (1u << 1));
	assert(stream->early_count == 4u);

	{
		uint32_t repost[SPARK_WEIGHT_STREAM_MAX_RANKS] = {0};
		struct ibv_wc wc;
		SparkStatus st;
		memset(&wc, 0, sizeof(wc));
		wc.status = IBV_WC_SUCCESS;
		wc.opcode = IBV_WC_RECV_RDMA_WITH_IMM;
		wc.imm_data = htonl(777u);
		wc.qp_num = stream->links[0].qps[1]->qp_num;
		stream->early_count = WEIGHT_STREAM_EARLY_CAP;
		memset(&call, 0, sizeof(call));
		call.tag = 999u;
		st = ws_handle_wc(stream, &call, 0u, &wc, repost);
		assert(st == SPARK_STATUS_CAPACITY_EXCEEDED);
		assert(repost[1] == 1u);
		assert(ws_repost_link_qps(&stream->links[0], stream->config.ranks, repost) == SPARK_STATUS_OK);
	}

	SparkWeightStreamClose(stream);
}

static SparkStatus fm09_copy_paged_rows(
	DsparkPagedSequence *dst, const DsparkPagedSequence *src, uint64_t at, uint64_t stop, void *ctx)
{
	uint32_t *calls = (uint32_t *)ctx;
	(void)dst;
	(void)src;
	assert(stop > at);
	(*calls)++;
	return SPARK_STATUS_OK;
}

static SparkStatus fm09_copy_ring_slots(
	DsparkRingSequence *dst, const DsparkRingSequence *src, uint32_t slot, uint32_t count, void *ctx)
{
	uint32_t *calls = (uint32_t *)ctx;
	(void)dst;
	(void)src;
	(void)slot;
	assert(count > 0u);
	(*calls)++;
	return SPARK_STATUS_OK;
}

static void test_fm09_ring_first_gt_zero(DsparkRingPool *rpool)
{
	uint32_t long_comm[20];
	SparkDraftServerRequest req;
	uint32_t copy_calls = 0u;
	for (uint32_t i = 0u; i < 20u; i++) {
		long_comm[i] = 100u + i;
	}
	DsparkRingReset(16u, &rpool->sequences[0]);
	rpool->sequences[0].live = 1u;
	rpool->sequences[0].id = 10u;
	rpool->sequences[0].last_used = 99u;
	for (uint32_t p = 4u; p < 20u; p++) {
		rpool->sequences[0].positions[p % 16u] = (int64_t)p;
		rpool->sequences[0].tokens[p % 16u] = (p == 5u) ? 9999u : long_comm[p];
	}
	DsparkRingReset(16u, &rpool->sequences[2]);
	rpool->sequences[2].live = 1u;
	rpool->sequences[2].id = 20u;
	memset(&req, 0, sizeof(req));
	req.sequence_id = 20u;
	req.position = 20u;
	req.committed_token_ids = long_comm;
	req.committed_token_count = 20u;
	assert(DsparkRingFillFromDonors(rpool, &rpool->sequences[2], &req, 4u, fm09_copy_ring_slots, &copy_calls) == SPARK_STATUS_OK);
	assert(copy_calls == 0u);
	assert(rpool->sequences[2].positions[4u % 16u] == -1);
	assert(rpool->sequences[2].positions[7u % 16u] == -1);
}

static void test_fm09_donor_fill(void)
{
	DsparkPagedPool *pool = (DsparkPagedPool *)calloc(1u, sizeof(DsparkPagedPool));
	DsparkPagedSequence *donor_ret, *donor_gap, *dst;
	uint32_t committed[12] = {10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u, 19u, 20u, 21u};
	SparkDraftServerRequest req;
	uint32_t copy_calls = 0u;
	DsparkRingPool rpool = {0};
	uint16_t *rcaches = 0;

	assert(pool != 0);
	DsparkPagedPoolConfig(pool, 4u, 8u, 64u, 80u, 8u, 8192u);
	assert(pool->sequences_max == DSPARK_PAGED_MAX_SEQ);
	assert(pool->slab_base != 0);

	donor_ret = DsparkPagedFind(pool, 1001u, 1u);
	assert(DsparkPagedEnsurePages(pool, donor_ret, 8u, 0) == SPARK_STATUS_OK);
	for (uint32_t i = 0u; i < 8u; i++) {
		donor_ret->held[i] = 1u;
		donor_ret->tokens[i] = committed[i];
	}
	donor_ret->held_end = 8u;
	donor_ret->retired = 1u;

	donor_gap = DsparkPagedFind(pool, 1002u, 1u);
	assert(DsparkPagedEnsurePages(pool, donor_gap, 8u, 0) == SPARK_STATUS_OK);
	for (uint32_t i = 0u; i < 8u; i++) {
		donor_gap->tokens[i] = committed[i];
		donor_gap->held[i] = (i == 5u) ? 0u : 1u;
	}
	donor_gap->held_end = 8u;

	dst = DsparkPagedFind(pool, 2001u, 1u);
	assert(DsparkPagedEnsurePages(pool, dst, 2u, 0) == SPARK_STATUS_OK);
	dst->held[0] = 1u;
	dst->tokens[0] = committed[0];
	dst->held_end = 1u;

	memset(&req, 0, sizeof(req));
	req.sequence_id = 2001u;
	req.position = 8u;
	req.committed_token_ids = committed;
	req.committed_token_count = 8u;

	assert(DsparkPagedTokensMatch(pool, dst, &req) == 1u);
	assert(dst->verified == 0u);

	assert(DsparkPagedFillFromDonors(pool, dst, &req, fm09_copy_paged_rows, &copy_calls) == SPARK_STATUS_OK);
	assert(copy_calls == 1u);
	assert(dst->held_end == 5u);
	assert(DsparkPagedSpanHeld(pool, dst, 0u, 5u) == 1u);
	assert(DsparkPagedSpanHeld(pool, dst, 0u, 6u) == 0u);
	assert(dst->held[5] == 0u && dst->held[6] == 0u);

	dst->tokens[3] = 999u;
	assert(DsparkPagedTokensMatch(pool, dst, &req) == 0u);
	DsparkPagedFreeAll(pool);
	free(pool);

	assert(DsparkRingPoolInit(&rpool, 16u, 8u, 4096u, 32u, &rcaches));
	DsparkRingReset(16u, &rpool.sequences[0]);
	rpool.sequences[0].live = 1u;
	rpool.sequences[0].id = 1u;
	for (uint32_t i = 0u; i < 6u; i++) {
		if (i != 4u) {
			rpool.sequences[0].positions[i] = (int64_t)i;
			rpool.sequences[0].tokens[i] = committed[i];
		}
	}
	DsparkRingReset(16u, &rpool.sequences[1]);
	rpool.sequences[1].live = 1u;
	rpool.sequences[1].id = 2u;
	copy_calls = 0u;
	req.position = 6u;
	assert(DsparkRingFillFromDonors(&rpool, &rpool.sequences[1], &req, 0u, fm09_copy_ring_slots, &copy_calls) == SPARK_STATUS_OK);
	assert(rpool.sequences[1].positions[3] == 3);
	assert(rpool.sequences[1].positions[4] == -1);
	assert(rpool.sequences[1].positions[5] == -1);
	test_fm09_ring_first_gt_zero(&rpool);
	(void)SparkGpuFree(rcaches);
	DsparkRingPoolDestroy(&rpool);
}

int main(void)
{
	assert(SparkDeviceInitialize(0) == SPARK_STATUS_OK);
	test_sd03_rdma_safety();
	test_sd04_bootstrap_auth();
	test_sd08_weight_stream();
	test_fm09_donor_fill();
	(void)SparkDeviceShutdown();
	printf("test_wave10b_sd03_04_08_fm09: PASS\n");
	return 0;
}

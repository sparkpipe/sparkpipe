#include <arpa/inet.h>
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <infiniband/verbs.h>

#include "../ring/transport/weight_stream.c"

#define LINKS_RANKS 4u
#define LINKS_FABRIC "rocep1s0f1"
#define LINKS_PAIR "rocep1s0f0"

static uint32_t links_checks;
static uint32_t links_failures;
static uint32_t links_remote[LINKS_RANKS];
static uint8_t links_region[1u << 20];

#define CHECK(cond, name) do { \
		links_checks++; \
		if ( !(cond) ) { \
			links_failures++; \
			fprintf(stderr,"FAIL %s:%d %s\n",__FILE__,__LINE__,name); \
		} \
	} while (0)

static void LinksEndpoint(SparkWeightStreamEndpoint *endpoint, uint32_t qpn, uint8_t third, uint8_t fourth)
{
	memset(endpoint,0,sizeof(*endpoint));
	endpoint->qpn = qpn;
	endpoint->rkey = 0x51u;
	endpoint->address = 0x10000u;
	endpoint->gid[10] = 0xffu;
	endpoint->gid[11] = 0xffu;
	endpoint->gid[12] = 10u;
	endpoint->gid[13] = 10u;
	endpoint->gid[14] = third;
	endpoint->gid[15] = fourth;
}

static SparkStatus LinksGather(void *context, const void *mine, void *all, uint64_t bytes_per_rank)
{
	const uint32_t rank = *(const uint32_t *)context;
	SparkWeightStreamEndpoint (*table)[WEIGHT_STREAM_ROW] = (SparkWeightStreamEndpoint (*)[WEIGHT_STREAM_ROW])all;
	uint32_t peer;
	if ( bytes_per_rank != sizeof(table[0]) )
		return SPARK_STATUS_INVALID_ARGUMENT;
	memset(all,0,(size_t)bytes_per_rank * LINKS_RANKS);
	memcpy(table[rank],mine,(size_t)bytes_per_rank);
	for (peer=0u; peer<LINKS_RANKS; peer++)
	{
		if ( peer == rank )
			continue;
		if ( (links_remote[peer] & 1u) != 0u )
			LinksEndpoint(&table[peer][rank],0x7000u + peer,100u,(uint8_t)(10u + peer));
		if ( (links_remote[peer] & 2u) != 0u )
			LinksEndpoint(&table[peer][SPARK_WEIGHT_STREAM_MAX_RANKS + rank],0x8000u + peer,201u,(uint8_t)peer);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus LinksOpen(const char *pair, uint32_t remote, SparkWeightStream **stream, const char *log_path)
{
	static uint32_t rank = 0u;
	SparkWeightStreamConfig config;
	SparkStatus status;
	int saved,capture;
	uint32_t peer;
	for (peer=0u; peer<LINKS_RANKS; peer++)
		links_remote[peer] = remote;
	memset(&config,0,sizeof(config));
	config.rank = rank;
	config.ranks = LINKS_RANKS;
	config.chunk_bytes = 4096u;
	config.depth = 8u;
	config.fabric_gid_index = 3u;
	config.pair_gid_index = 3u;
	config.traffic_class = 106u;
	config.fabric_device = LINKS_FABRIC;
	config.pair_device = pair;
	config.region = links_region;
	config.region_bytes = sizeof(links_region);
	config.gather = LinksGather;
	config.gather_context = &rank;
	fflush(stderr);
	saved = dup(2);
	capture = open(log_path,O_WRONLY | O_CREAT | O_TRUNC,0644);
	if ( saved >= 0 && capture >= 0 )
		(void)dup2(capture,2);
	status = SparkWeightStreamOpen(&config,stream);
	fflush(stderr);
	if ( saved >= 0 )
	{
		(void)dup2(saved,2);
		(void)close(saved);
	}
	if ( capture >= 0 )
		(void)close(capture);
	return status;
}

static int LinksLogged(const char *path, const char *token)
{
	char text[16384];
	ssize_t got;
	int fd = open(path,O_RDONLY);
	if ( fd < 0 )
		return 0;
	got = read(fd,text,sizeof(text) - 1u);
	(void)close(fd);
	if ( got < 0 )
		return 0;
	text[got] = '\0';
	return strstr(text,token) != 0;
}

static uint32_t LinksAimed(const SparkWeightStream *stream, uint32_t peer, uint32_t link)
{
	const struct ibv_qp *qp = stream->links[link].qps[peer];
	return qp != 0 && spark_stub_ibv_qp_state(qp->qp_num) == IBV_QPS_RTS &&
		spark_stub_ibv_qp_remote_qpn(qp->qp_num) == (int)((link == WEIGHT_STREAM_PAIR ? 0x8000u : 0x7000u) + peer) ? 1u : 0u;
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


int main(void)
{
	test_sd08_weight_stream();
	char log_path[] = "/tmp/weight-stream-links-XXXXXX";
	SparkWeightStream *stream = 0;
	int fd = mkstemp(log_path);
	if ( fd < 0 )
		return 2;
	(void)close(fd);

	CHECK(LinksOpen(LINKS_PAIR,3u,&stream,log_path) == SPARK_STATUS_OK && stream != 0,"two links: the stream opens");
	CHECK(stream != 0 && stream->links_up == 3u && stream->link_of[1] == WEIGHT_STREAM_PAIR && stream->link_of[2] == WEIGHT_STREAM_FABRIC &&
		stream->link_of[3] == WEIGHT_STREAM_PAIR,"two links: a peer of the other parity takes the pair link, one of the same parity the fabric");
	CHECK(stream != 0 && LinksAimed(stream,1u,WEIGHT_STREAM_PAIR) != 0u && LinksAimed(stream,2u,WEIGHT_STREAM_FABRIC) != 0u &&
		spark_stub_ibv_qp_state(stream->links[WEIGHT_STREAM_FABRIC].qps[1]->qp_num) == IBV_QPS_RESET,
		"two links: only the chosen link's queue pair is connected, at the peer's endpoint on that link");
	CHECK(LinksLogged(log_path,"weight_stream: rank 0 of 4 on fabric+pair, degraded peers 0x0000"),"two links: the layout is logged");
	SparkWeightStreamClose(stream);
	stream = 0;

	spark_stub_ibv_set_port_state(LINKS_PAIR,IBV_PORT_DOWN);
	CHECK(LinksOpen(LINKS_PAIR,3u,&stream,log_path) == SPARK_STATUS_OK && stream != 0 && stream->links_up == 1u &&
		stream->link_of[1] == WEIGHT_STREAM_FABRIC && stream->link_of[3] == WEIGHT_STREAM_FABRIC && LinksAimed(stream,1u,WEIGHT_STREAM_FABRIC) != 0u,
		"pair port down: every peer takes the fabric link");
	CHECK(LinksLogged(log_path,"weight_stream: " LINKS_PAIR " gid 3: port 1 is not active; the link is not used") &&
		LinksLogged(log_path,"weight_stream: rank 0 (fabric) reaches rank 1 (fabric+pair) on its fabric link only") &&
		LinksLogged(log_path,"degraded peers 0x000e"),"pair port down: the unused link and each degraded peer are logged");
	SparkWeightStreamClose(stream);
	stream = 0;

	CHECK(LinksOpen(LINKS_PAIR,1u,&stream,log_path) == SPARK_STATUS_OK && stream != 0 && stream->links_up == 1u &&
		LinksLogged(log_path,"degraded peers 0x0000"),"one switch: every rank on the fabric link alone is not degraded");
	SparkWeightStreamClose(stream);
	stream = 0;

	CHECK(LinksOpen(LINKS_PAIR,2u,&stream,log_path) == SPARK_STATUS_NOT_FOUND && stream == 0 &&
		LinksLogged(log_path,"weight_stream: rank 0 (fabric) and rank 1 (pair) share no link"),"no link in common: the open fails loudly");

	spark_stub_ibv_set_port_state(LINKS_PAIR,IBV_PORT_ACTIVE);
	CHECK(LinksOpen("rocep9s0f9",3u,&stream,log_path) == SPARK_STATUS_OK && stream != 0 && stream->links_up == 1u &&
		LinksLogged(log_path,"weight_stream: rocep9s0f9 gid 3: no such RDMA device; the link is not used"),"a configured device that does not exist is left out");
	SparkWeightStreamClose(stream);
	stream = 0;

	CHECK(LinksOpen(0,1u,&stream,log_path) == SPARK_STATUS_OK && stream != 0 && stream->links_up == 1u &&
		stream->link_of[1] == WEIGHT_STREAM_FABRIC,"no pair device configured: one link");
	SparkWeightStreamClose(stream);
	stream = 0;

	spark_stub_ibv_set_port_state(LINKS_FABRIC,IBV_PORT_DOWN);
	CHECK(LinksOpen(LINKS_PAIR,3u,&stream,log_path) == SPARK_STATUS_OK && stream != 0 && stream->links_up == 2u &&
		stream->link_of[1] == WEIGHT_STREAM_PAIR && stream->link_of[2] == WEIGHT_STREAM_PAIR && LinksAimed(stream,2u,WEIGHT_STREAM_PAIR) != 0u,
		"fabric port down: every peer takes the pair link");
	SparkWeightStreamClose(stream);
	stream = 0;

	spark_stub_ibv_set_port_state(LINKS_PAIR,IBV_PORT_DOWN);
	CHECK(LinksOpen(LINKS_PAIR,3u,&stream,log_path) == SPARK_STATUS_NOT_FOUND && stream == 0 &&
		LinksLogged(log_path,"weight_stream: rank 0 has no active link (fabric " LINKS_FABRIC ", pair " LINKS_PAIR ")"),"no active link: the open fails loudly");
	spark_stub_ibv_set_port_state(LINKS_FABRIC,IBV_PORT_ACTIVE);
	spark_stub_ibv_set_port_state(LINKS_PAIR,IBV_PORT_ACTIVE);

	{
		const uint32_t sizes[] = {2u,3u,4u,6u,8u,16u};
		uint32_t s;
		for (s=0u; s<sizeof(sizes) / sizeof(sizes[0]); s++)
		{
			const uint32_t n = sizes[s];
			uint32_t step,r,ok = 1u;
			for (step=1u; step<n; step++)
			{
				uint32_t seen_dst = 0u;
				for (r=0u; r<n; r++)
				{
					uint32_t dst = ws_schedule_peer(r,n,step);
					if ( dst >= n || dst == r || (seen_dst & (1u << dst)) != 0u )
						ok = 0u;
					seen_dst |= 1u << dst;
				}
				if ( seen_dst != ((1u << n) - 1u) )
					ok = 0u;
			}
			for (r=0u; r<n; r++)
			{
				uint32_t seen_peer = 0u;
				for (step=1u; step<n; step++)
					seen_peer |= 1u << ws_schedule_peer(r,n,step);
				if ( seen_peer != (((1u << n) - 1u) & ~(1u << r)) )
					ok = 0u;
			}
			CHECK(ok != 0u,"peer schedule is a conflict-free latin-square permutation");
		}
	}

	{
		CHECK(ws_signal_stride(1u) == 1u && ws_signal_stride(2u) == 1u &&
			ws_signal_stride(8u) == 4u && ws_signal_stride(16u) == 8u &&
			ws_signal_stride(64u) == WEIGHT_STREAM_SIGNAL_STRIDE,
			"signal stride respects queue depth bounds and caps at stride limit");
		CHECK(LinksOpen(LINKS_PAIR,3u,&stream,log_path) == SPARK_STATUS_OK && stream != 0,"e14 verbs test opens stream");
		if ( stream != 0 )
		{
			uint32_t before = spark_stub_ibv_posted_count();
			SparkStubIbvPostedWork w0,w1,w2;
			CHECK(WeightStreamWrite(stream,1u,0u,0u,32u,0x101u,0u,1u) == SPARK_STATUS_OK,
				"e14: 32-byte unsignaled inline write posts");
			CHECK(WeightStreamWrite(stream,1u,64u,64u,64u,0x102u,0u,1u) == SPARK_STATUS_OK,
				"e14: 64-byte unsignaled inline write posts");
			CHECK(WeightStreamWrite(stream,1u,128u,128u,256u,0x103u,1u,3u) == SPARK_STATUS_OK,
				"e14: 256-byte signaled DMA write chains retire count 3");
			CHECK(spark_stub_ibv_posted_count() == before + 3u &&
				spark_stub_ibv_posted(before,&w0) == 0 &&
				spark_stub_ibv_posted(before + 1u,&w1) == 0 &&
				spark_stub_ibv_posted(before + 2u,&w2) == 0,
				"e14: all three WRs recorded");
			CHECK((w0.flags & IBV_SEND_INLINE) != 0 && (w0.flags & IBV_SEND_SIGNALED) == 0 && w0.length == 32u,
				"e14: small 32-byte WR uses IBV_SEND_INLINE and unsignaled");
			CHECK((w1.flags & IBV_SEND_INLINE) != 0 && (w1.flags & IBV_SEND_SIGNALED) == 0 && w1.length == 64u,
				"e14: 64-byte boundary WR uses IBV_SEND_INLINE and unsignaled");
			CHECK((w2.flags & IBV_SEND_INLINE) == 0 && (w2.flags & IBV_SEND_SIGNALED) != 0 && w2.length == 256u &&
				(uint32_t)(w2.wr_id >> WEIGHT_STREAM_RETIRE_SHIFT) == 3u && (uint32_t)w2.wr_id == 1u,
				"e14: large WR uses DMA, sets signaled, and carries batched retire count");
			CHECK(stream->links[WEIGHT_STREAM_PAIR].outstanding[1] == 3u,
				"e14: outstanding tracks all 3 posted WRs");
			CHECK(ws_post_receives(stream->links[WEIGHT_STREAM_PAIR].qps[1],128u) == SPARK_STATUS_OK,
				"e14: batched chained ibv_post_recv succeeds across multiple batches");
			SparkWeightStreamClose(stream);
			stream = 0;
		}
	}

	(void)unlink(log_path);
	fprintf(stderr,"test_weight_stream_links: %u checks, %u failures\n",links_checks,links_failures);
	return links_failures != 0u ? 1 : 0;
}

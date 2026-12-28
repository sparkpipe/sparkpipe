#pragma once

#include <arpa/inet.h>
#include <infiniband/verbs.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_weight_stream.h"

#define WEIGHT_STREAM_CQ_DEPTH 16384
#define WEIGHT_STREAM_POLL 64
#define WEIGHT_STREAM_ROW (2u * SPARK_WEIGHT_STREAM_MAX_RANKS)
#define WEIGHT_STREAM_EARLY_CAP (2u * SPARK_WEIGHT_STREAM_MAX_RANKS * SPARK_WEIGHT_STREAM_RECEIVE_DEPTH)
#define WEIGHT_STREAM_FABRIC 0u
#define WEIGHT_STREAM_PAIR 1u
#define WEIGHT_STREAM_CHUNK_BITS 18u
#define WEIGHT_STREAM_MAX_CHUNKS (1u << WEIGHT_STREAM_CHUNK_BITS)
#define WEIGHT_STREAM_READY_CHUNK (WEIGHT_STREAM_MAX_CHUNKS - 1u)
#define WEIGHT_STREAM_IMM_READY_BIT (UINT32_C(1) << 31)
#define WEIGHT_STREAM_IMM_TAG_MASK UINT32_C(0x7fffffff)
#define WEIGHT_STREAM_READY_WR (UINT64_C(1) << 32)
#define WEIGHT_STREAM_RETIRE_SHIFT 33u
#define WEIGHT_STREAM_INLINE_BYTES 64u
#define WEIGHT_STREAM_SIGNAL_STRIDE 8u
#define WEIGHT_STREAM_QP_HASH_SIZE 64u
#define WEIGHT_STREAM_QP_HASH_MASK (WEIGHT_STREAM_QP_HASH_SIZE - 1u)

typedef struct WeightStreamLink {
	struct ibv_context *context;
	struct ibv_pd *pd;
	struct ibv_cq *cq;
	struct ibv_mr *mr;
	struct ibv_qp *qps[SPARK_WEIGHT_STREAM_MAX_RANKS];
	uint32_t outstanding[SPARK_WEIGHT_STREAM_MAX_RANKS];
	uint32_t qp_hash_num[WEIGHT_STREAM_QP_HASH_SIZE];
	uint8_t qp_hash_peer[WEIGHT_STREAM_QP_HASH_SIZE];
	union ibv_gid gid;
} WeightStreamLink;

typedef struct WeightStreamArrival {
	uint64_t epoch;
	uint32_t imm_tag;
	uint8_t link;
	uint8_t peer;
	uint8_t is_ready;
	uint8_t reserved;
} WeightStreamArrival;

typedef struct WeightStreamCall {
	uint32_t tag;
	uint32_t got[2];
	uint32_t done[2];
	uint32_t ready[2];
	uint32_t peer_got[2][SPARK_WEIGHT_STREAM_MAX_RANKS];
	uint32_t peer_exp[2][SPARK_WEIGHT_STREAM_MAX_RANKS];
} WeightStreamCall;

typedef struct WsLinkOpenSpec {
	const char *device;
	uint8_t *region;
	uint64_t region_bytes;
	uint32_t gid_index;
} WsLinkOpenSpec;

typedef struct WsWriteReq {
	const WeightStreamLink *unused_link;
	uint64_t local_offset;
	uint64_t remote_offset;
	uint64_t length;
	uint32_t peer;
	uint32_t immediate;
	uint32_t signaled;
	uint32_t retire;
} WsWriteReq;

typedef struct WsPeerState {
	const SparkWeightStreamXchg *req;
	WeightStreamCall call;
	uint32_t chunks;
	uint32_t stride;
	uint32_t next_chunk[SPARK_WEIGHT_STREAM_MAX_RANKS];
	uint32_t unsignaled[SPARK_WEIGHT_STREAM_MAX_RANKS];
	uint32_t expected[2];
} WsPeerState;

typedef struct WsRotPlan {
	const SparkWeightStreamRot *req;
	WeightStreamCall call;
	uint64_t half;
	uint64_t send_base;
	uint32_t source;
	uint32_t per_half;
	uint32_t send_half;
	uint32_t stride;
	uint32_t targets[2];
	uint32_t target_count;
	uint32_t writers[2];
	uint32_t writer_count;
	uint32_t sent[2];
	uint32_t unsignaled[2];
	uint32_t expect_done[2];
	uint32_t expect_got[2];
} WsRotPlan;

struct SparkWeightStream {
	SparkWeightStreamConfig config;
	uint64_t call_epoch;
	uint32_t links_up;
	uint8_t link_of[SPARK_WEIGHT_STREAM_MAX_RANKS];
	WeightStreamLink links[2];
	SparkWeightStreamEndpoint table[SPARK_WEIGHT_STREAM_MAX_RANKS][WEIGHT_STREAM_ROW];
	WeightStreamArrival early[WEIGHT_STREAM_EARLY_CAP];
	uint32_t early_count;
	uint32_t broken;
};

static SparkWeightStream *ws_arena_init(void)
{
	return (SparkWeightStream *)calloc(1u, sizeof(SparkWeightStream));
}

static void ws_arena_destroy(SparkWeightStream *stream)
{
	free(stream);
}

static uint32_t ws_immediate(uint32_t tag, uint32_t source, uint32_t half, uint32_t chunk)
{
	uint32_t ready_bit = chunk == WEIGHT_STREAM_READY_CHUNK ? WEIGHT_STREAM_IMM_READY_BIT : 0u;
	(void)source;
	(void)half;
	return ready_bit | (tag & WEIGHT_STREAM_IMM_TAG_MASK);
}

static uint32_t ws_imm_tag(uint32_t immediate)
{
	return immediate & WEIGHT_STREAM_IMM_TAG_MASK;
}

static uint32_t ws_imm_is_ready(uint32_t immediate)
{
	return (immediate & WEIGHT_STREAM_IMM_READY_BIT) != 0u ? 1u : 0u;
}

static void ws_close_link(WeightStreamLink *link);

static const char *ws_port_problem(struct ibv_context *context, uint32_t gid_index)
{
	struct ibv_port_attr attr;
	union ibv_gid gid;
	static const uint8_t mapped[12] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0xffu, 0xffu};
	if (ibv_query_port(context, 1, &attr) != 0 || attr.state != IBV_PORT_ACTIVE) {
		return "port 1 is not active";
	}
	if (ibv_query_gid(context, 1, (int32_t)gid_index, &gid) != 0 ||
			memcmp(gid.raw, mapped, sizeof(mapped)) != 0) {
		return "its gid holds no IPv4 RoCE address";
	}
	if ((gid.raw[12] | gid.raw[13] | gid.raw[14] | gid.raw[15]) == 0u) {
		return "its gid holds no IPv4 RoCE address";
	}
	return 0;
}

static uint32_t ws_qp_hash_slot(uint32_t qp_num)
{
	return ((qp_num * UINT32_C(2654435761)) >> 26) & WEIGHT_STREAM_QP_HASH_MASK;
}

static void ws_index_qp(WeightStreamLink *link, uint32_t qp_num, uint32_t peer)
{
	uint32_t slot = ws_qp_hash_slot(qp_num);
	for (uint32_t probe = 0u; probe < WEIGHT_STREAM_QP_HASH_SIZE; probe++) {
		if (link->qp_hash_peer[slot] == UINT8_MAX) {
			link->qp_hash_num[slot] = qp_num;
			link->qp_hash_peer[slot] = (uint8_t)peer;
			return;
		}
		slot = (slot + 1u) & WEIGHT_STREAM_QP_HASH_MASK;
	}
}

static uint32_t ws_find_peer(const WeightStreamLink *link, uint32_t qp_num, uint32_t ranks)
{
	uint32_t slot = ws_qp_hash_slot(qp_num);
	for (uint32_t probe = 0u; probe < WEIGHT_STREAM_QP_HASH_SIZE; probe++) {
		uint8_t peer = link->qp_hash_peer[slot];
		if (peer == UINT8_MAX) {
			break;
		}
		if (link->qp_hash_num[slot] == qp_num && (uint32_t)peer < ranks) {
			return (uint32_t)peer;
		}
		slot = (slot + 1u) & WEIGHT_STREAM_QP_HASH_MASK;
	}
	for (uint32_t peer = 0u; peer < ranks; peer++) {
		if (link->qps[peer] != 0 && link->qps[peer]->qp_num == qp_num) {
			return peer;
		}
	}
	return ranks;
}

static struct ibv_context *ws_open_ibv_device(const char *device)
{
	struct ibv_device **devices = ibv_get_device_list(0);
	struct ibv_context *ctx = 0;
	int32_t idx;
	if (devices == 0) {
		return 0;
	}
	for (idx = 0; devices[idx] != 0 && ctx == 0; idx++) {
		if (strcmp(ibv_get_device_name(devices[idx]), device) == 0) {
			ctx = ibv_open_device(devices[idx]);
		}
	}
	ibv_free_device_list(devices);
	return ctx;
}

static SparkStatus ws_open_link(
	WeightStreamLink *link, const WsLinkOpenSpec *spec, uint32_t *usable)
{
	const char *problem = "no such RDMA device";
	int32_t access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
	memset(link, 0, sizeof(*link));
	memset(link->qp_hash_peer, 0xff, sizeof(link->qp_hash_peer));
	*usable = 0u;
	link->context = ws_open_ibv_device(spec->device);
	if (link->context != 0) {
		problem = ws_port_problem(link->context, spec->gid_index);
	}
	if (problem != 0) {
		fprintf(stderr, "weight_stream: %s gid %u: %s; the link is not used\n",
			spec->device, spec->gid_index, problem);
		ws_close_link(link);
		return SPARK_STATUS_OK;
	}
	*usable = 1u;
	link->pd = ibv_alloc_pd(link->context);
	link->cq = link->pd != 0 ? ibv_create_cq(link->context, WEIGHT_STREAM_CQ_DEPTH, 0, 0, 0) : 0;
	link->mr = link->cq != 0 ? ibv_reg_mr(link->pd, spec->region, spec->region_bytes, access) : 0;
	if (link->mr == 0 || ibv_query_gid(link->context, 1, (int32_t)spec->gid_index, &link->gid) != 0) {
		fprintf(stderr, "weight_stream: %s could not register %" PRIu64 " bytes or read gid %u\n",
			spec->device, spec->region_bytes, spec->gid_index);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static void ws_close_link(WeightStreamLink *link)
{
	uint32_t peer;
	for (peer = 0u; peer < SPARK_WEIGHT_STREAM_MAX_RANKS; peer++) {
		if (link->qps[peer] != 0) {
			ibv_destroy_qp(link->qps[peer]);
		}
	}
	if (link->mr != 0) {
		ibv_dereg_mr(link->mr);
	}
	if (link->cq != 0) {
		ibv_destroy_cq(link->cq);
	}
	if (link->pd != 0) {
		ibv_dealloc_pd(link->pd);
	}
	if (link->context != 0) {
		ibv_close_device(link->context);
	}
	memset(link, 0, sizeof(*link));
}

static SparkStatus ws_create_qp(
	WeightStreamLink *link,
	uint32_t peer,
	uint32_t depth,
	const uint8_t *region,
	SparkWeightStreamEndpoint *mine)
{
	struct ibv_qp_init_attr init;
	memset(&init, 0, sizeof(init));
	init.send_cq = link->cq;
	init.recv_cq = link->cq;
	init.qp_type = IBV_QPT_RC;
	init.cap.max_send_wr = depth;
	init.cap.max_recv_wr = SPARK_WEIGHT_STREAM_RECEIVE_DEPTH;
	init.cap.max_send_sge = 1;
	init.cap.max_recv_sge = 1;
	init.cap.max_inline_data = WEIGHT_STREAM_INLINE_BYTES;
	link->qps[peer] = ibv_create_qp(link->pd, &init);
	if (link->qps[peer] == 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	ws_index_qp(link, link->qps[peer]->qp_num, peer);
	mine->qpn = link->qps[peer]->qp_num;
	mine->rkey = link->mr->rkey;
	mine->address = (uint64_t)(uintptr_t)region;
	memcpy(mine->gid, link->gid.raw, sizeof(mine->gid));
	return SPARK_STATUS_OK;
}

static SparkStatus ws_post_receives(struct ibv_qp *qp, uint32_t count)
{
	struct ibv_recv_wr requests[WEIGHT_STREAM_POLL], *bad;
	uint32_t posted = 0u, batch, idx;
	while (posted < count) {
		batch = count - posted;
		if (batch > WEIGHT_STREAM_POLL) {
			batch = WEIGHT_STREAM_POLL;
		}
		memset(requests, 0, batch * sizeof(requests[0]));
		for (idx = 0u; idx + 1u < batch; idx++) {
			requests[idx].next = &requests[idx + 1u];
		}
		if (ibv_post_recv(qp, &requests[0], &bad) != 0) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		posted += batch;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus ws_connect_qp(
	struct ibv_qp *qp,
	const SparkWeightStreamEndpoint *remote,
	uint32_t gid_index,
	uint32_t traffic_class)
{
	struct ibv_qp_attr attr;
	int32_t rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
		IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
	int32_t rts_mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
		IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
	memset(&attr, 0, sizeof(attr));
	attr.qp_state = IBV_QPS_INIT;
	attr.port_num = 1;
	attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_LOCAL_WRITE;
	if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	memset(&attr, 0, sizeof(attr));
	attr.qp_state = IBV_QPS_RTR;
	attr.path_mtu = IBV_MTU_4096;
	attr.dest_qp_num = remote->qpn;
	attr.max_dest_rd_atomic = 1;
	attr.min_rnr_timer = 12;
	attr.ah_attr.is_global = 1;
	attr.ah_attr.port_num = 1;
	memcpy(attr.ah_attr.grh.dgid.raw, remote->gid, sizeof(remote->gid));
	attr.ah_attr.grh.sgid_index = (uint8_t)gid_index;
	attr.ah_attr.grh.hop_limit = 1;
	attr.ah_attr.grh.traffic_class = (uint8_t)traffic_class;
	if (ibv_modify_qp(qp, &attr, rtr_mask) != 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	memset(&attr, 0, sizeof(attr));
	attr.qp_state = IBV_QPS_RTS;
	attr.timeout = 14;
	attr.retry_cnt = 7;
	attr.rnr_retry = 7;
	attr.max_rd_atomic = 1;
	if (ibv_modify_qp(qp, &attr, rts_mask) != 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return ws_post_receives(qp, SPARK_WEIGHT_STREAM_RECEIVE_DEPTH);
}

static uint32_t ws_partner(const SparkWeightStream *stream)
{
	return stream->config.rank ^ 1u;
}

static uint32_t ws_link_of(const SparkWeightStream *stream, uint32_t peer)
{
	return stream->link_of[peer];
}

static uint32_t ws_peer_links(const SparkWeightStream *stream, uint32_t peer)
{
	uint32_t r = stream->config.rank;
	uint32_t f = stream->table[peer][r].qpn != 0u ? (1u << WEIGHT_STREAM_FABRIC) : 0u;
	uint32_t p = stream->table[peer][SPARK_WEIGHT_STREAM_MAX_RANKS + r].qpn != 0u
		? (1u << WEIGHT_STREAM_PAIR) : 0u;
	return f | p;
}

static const char *ws_links_text(uint32_t links)
{
	static const char *const names[] = {"none", "fabric", "pair", "fabric+pair"};
	return names[links & 3u];
}

static SparkStatus ws_no_link(const SparkWeightStreamConfig *cfg)
{
	const char *pair_name = cfg->pair_device != 0 ? cfg->pair_device : "none";
	fprintf(stderr, "weight_stream: rank %u has no active link (fabric %s, pair %s)\n",
		cfg->rank, cfg->fabric_device, pair_name);
	SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
}

static uint8_t ws_select_peer_link(uint32_t common, uint32_t peer, uint32_t rank)
{
	if (common == 3u) {
		return ((peer ^ rank) & 1u) != 0u ? WEIGHT_STREAM_PAIR : WEIGHT_STREAM_FABRIC;
	}
	return common == (1u << WEIGHT_STREAM_PAIR) ? WEIGHT_STREAM_PAIR : WEIGHT_STREAM_FABRIC;
}

static SparkStatus ws_choose_links(SparkWeightStream *stream)
{
	const SparkWeightStreamConfig *cfg = &stream->config;
	uint32_t peer, degraded = 0u;
	for (peer = 0u; peer < cfg->ranks; peer++) {
		uint32_t remote, common;
		if (peer == cfg->rank) {
			continue;
		}
		remote = ws_peer_links(stream, peer);
		common = stream->links_up & remote;
		if (common == 0u) {
			fprintf(stderr, "weight_stream: rank %u (%s) and rank %u (%s) share no link\n",
				cfg->rank, ws_links_text(stream->links_up), peer, ws_links_text(remote));
			SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
		}
		stream->link_of[peer] = ws_select_peer_link(common, peer, cfg->rank);
		if (remote != stream->links_up) {
			const char *kind = stream->link_of[peer] == WEIGHT_STREAM_PAIR ? "pair" : "fabric";
			degraded |= 1u << peer;
			fprintf(stderr,
				"weight_stream: rank %u (%s) reaches rank %u (%s) on its %s link only: "
				"one end lacks a link the other has up\n",
				cfg->rank, ws_links_text(stream->links_up), peer, ws_links_text(remote), kind);
		}
	}
	fprintf(stderr, "weight_stream: rank %u of %u on %s, degraded peers 0x%04x\n",
		cfg->rank, cfg->ranks, ws_links_text(stream->links_up), degraded);
	return SPARK_STATUS_OK;
}

static const SparkWeightStreamEndpoint *ws_endpoint_of(
	const SparkWeightStream *stream, uint32_t peer)
{
	uint32_t base = ws_link_of(stream, peer) == WEIGHT_STREAM_PAIR
		? SPARK_WEIGHT_STREAM_MAX_RANKS : 0u;
	return &stream->table[peer][base + stream->config.rank];
}

static void ws_close_all(SparkWeightStream *stream)
{
	ws_close_link(&stream->links[WEIGHT_STREAM_FABRIC]);
	ws_close_link(&stream->links[WEIGHT_STREAM_PAIR]);
	ws_arena_destroy(stream);
}

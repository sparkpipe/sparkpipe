#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#include "inference/runner/device_collective.h"
#include "sparkpipe/spark_error_site.h"

#define TB5_CONNECT_RETRIES 200u
#define TB5_RETRY_USEC 10000u
#define TB5_SOCK_BUF_BYTES (8 << 20)
#define TB5_POLL_TIMEOUT_MS 120000
#define TB5_RDMA_PING_MS 1000ull
#define TB5_RDMA_FRAME 4096u
#define TB5_RDMA_SLOT (1u << 18)
#define TB5_RDMA_DEPTH 4u
#define TB5_RDMA_RQ_SLOTS (2u * TB5_RDMA_DEPTH)
#define TB5_RDMA_RECV_TAG 0x10000ull
#define TB5_RDMA_MAGIC 0x54423552u

typedef union Tb5IbvGid { uint8_t raw[16]; uint64_t u64[2]; } Tb5IbvGid;
typedef struct Tb5IbvSge { uint64_t addr; uint32_t length, lkey; } Tb5IbvSge;
typedef struct Tb5IbvSendWr { uint64_t wr_id; struct Tb5IbvSendWr *next; Tb5IbvSge *sg_list; int num_sge, opcode; unsigned send_flags; uint32_t imm; uint64_t pad[11]; } Tb5IbvSendWr;
typedef struct Tb5IbvRecvWr { uint64_t wr_id; struct Tb5IbvRecvWr *next; Tb5IbvSge *sg_list; int num_sge; } Tb5IbvRecvWr;
typedef struct Tb5IbvWc { uint64_t wr_id; int status, opcode; uint32_t vendor_err, byte_len, imm_data, qp_num, src_qp; unsigned wc_flags; uint16_t pkey_index, slid; uint8_t sl, dlid_path_bits; } Tb5IbvWc;
typedef struct Tb5IbvQpCap { uint32_t max_send_wr, max_recv_wr, max_send_sge, max_recv_sge, max_inline_data; } Tb5IbvQpCap;
typedef struct Tb5IbvQpInitAttr { void *qp_context, *send_cq, *recv_cq, *srq; Tb5IbvQpCap cap; int qp_type, sq_sig_all; } Tb5IbvQpInitAttr;
typedef struct Tb5IbvGrh { Tb5IbvGid dgid; uint32_t flow_label; uint8_t sgid_index, hop_limit, traffic_class; } Tb5IbvGrh;
typedef struct Tb5IbvAhAttr { Tb5IbvGrh grh; uint16_t dlid; uint8_t sl, src_path_bits, static_rate, is_global, port_num; } Tb5IbvAhAttr;
typedef struct Tb5IbvQpAttr { int qp_state, cur_qp_state, path_mtu, path_mig_state; uint32_t qkey, rq_psn, sq_psn, dest_qp_num; unsigned qp_access_flags; Tb5IbvQpCap cap; Tb5IbvAhAttr ah_attr, alt_ah_attr; uint16_t pkey_index, alt_pkey_index; uint8_t en_sqd_async_notify, sq_draining, max_rd_atomic, max_dest_rd_atomic, min_rnr_timer, port_num, timeout, retry_cnt, rnr_retry, alt_port_num, alt_timeout; uint32_t rate_limit; } Tb5IbvQpAttr;
typedef struct Tb5IbvPortAttr { int state, max_mtu, active_mtu, gid_tbl_len; uint32_t port_cap_flags, max_msg_sz, bad_pkey_cntr, qkey_viol_cntr; uint16_t pkey_tbl_len, lid, sm_lid; uint8_t lmc, max_vl_num, sm_sl, subnet_timeout, init_type_reply, active_width, active_speed, phys_state, link_layer, flags; uint16_t port_cap_flags2; } Tb5IbvPortAttr;
typedef struct Tb5IbvCtx { void *device; void *ops[32]; } Tb5IbvCtx;
typedef struct Tb5IbvCqHdr { Tb5IbvCtx *context; } Tb5IbvCqHdr;
typedef struct Tb5IbvMr { void *context, *pd, *addr; size_t length; uint32_t handle, lkey, rkey; } Tb5IbvMr;
typedef struct Tb5IbvQpHdr { Tb5IbvCtx *context; void *qp_context, *pd, *send_cq, *recv_cq, *srq; uint32_t handle, qp_num; } Tb5IbvQpHdr;
typedef struct Tb5RdmaWire { uint32_t magic, qpn, psn; uint16_t lid; uint8_t mtu, ok, gid[16]; } Tb5RdmaWire;
typedef struct Tb5VerbsApi { void *handle; void *fn[19]; uint32_t ok; } Tb5VerbsApi;
#define TB5_FN(api, idx, type) ((type)(uintptr_t)(api)->fn[idx])

typedef struct Tb5RdmaPeer {
	void *ctx, *pd, *scq, *rcq, *qp;
	Tb5IbvMr *send_mr[TB5_RDMA_DEPTH], *recv_mr[TB5_RDMA_RQ_SLOTS];
	uint8_t *send_buf[TB5_RDMA_DEPTH], *recv_buf[TB5_RDMA_RQ_SLOTS];
	uint32_t active, slot, qp_type, is_tb;
	uint8_t sgid_idx;
} Tb5RdmaPeer;

typedef struct Tb5PeerTransfer {
	const uint8_t *send_a, *send_b;
	uint64_t send_a_len, send_b_len, sent;
	uint8_t *recv_a, *recv_b;
	uint64_t recv_a_len, recv_b_len, recvd;
} Tb5PeerTransfer;

typedef struct Tb5Context {
	uint32_t degree, rank, missing_u, missing_v, relay_count, rdma_active, force_tcp;
	uint32_t relays[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	int relay_index, fds[SPARK_DEVICE_COLLECTIVE_MAX_RANKS], abort_pipe[2];
	char peer_ips[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][64], fallback_ips[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][64], rdma_devs[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][32];
	atomic_uint aborted;
	Tb5VerbsApi verbs;
	Tb5RdmaPeer rdma[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	SparkDeviceBuffer stage_in, stage_out;
	uint8_t *relay_u, *relay_v;
	uint64_t relay_cap;
} Tb5Context;

static uint64_t Tb5NowMs(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return((uint64_t)ts.tv_sec * 1000ull + (uint64_t)ts.tv_nsec / 1000000ull);
}
static void Tb5CopyStr(char *dst, size_t cap, const char *src)
{
	size_t n = strlen(src);
	if ( n >= cap ) n = cap - 1u;
	memcpy(dst, src, n); dst[n] = '\0';
}
static uint32_t Tb5IsMissingEdge(const Tb5Context *ctx, uint32_t a, uint32_t b)
{
	if ( ctx->missing_u == UINT32_MAX || ctx->missing_v == UINT32_MAX ) return(0u);
	return((a == ctx->missing_u && b == ctx->missing_v) || (a == ctx->missing_v && b == ctx->missing_u) ? 1u : 0u);
}
static const char *Tb5BracketEnd(const char *s, char open_c, char close_c)
{
	const char *p = s != 0 ? strchr(s, open_c) : 0;
	int depth = 1;
	if ( p == 0 ) return(0);
	while ( *++p != '\0' && depth > 0 ) depth += (*p == open_c ? 1 : 0) - (*p == close_c ? 1 : 0);
	return(depth == 0 ? p : 0);
}
static void Tb5JsonField(const char *s, const char *end, const char *key, char *out, size_t cap)
{
	char pat[32];
	const char *hit, *colon, *q;
	size_t i = 0u;
	out[0] = '\0';
	snprintf(pat, sizeof(pat), "\"%s\"", key);
	hit = strstr(s, pat);
	if ( hit == 0 || hit >= end ) return;
	colon = strchr(hit + strlen(pat), ':');
	q = (colon != 0 && colon < end) ? strchr(colon + 1, '"') : 0;
	if ( q == 0 || q >= end ) return;
	for ( q++; q < end && *q != '"'; q++ ) if ( i + 1u < cap ) out[i++] = *q;
	out[i] = '\0';
}
static uint32_t Tb5ParseNodeMap(const char *json, char nodes[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2][64])
{
	uint32_t count = 0u;
	const char *p = strstr(json, "\"nodes\""), *end = Tb5BracketEnd(p, '[', ']');
	while ( p != 0 && end != 0 && (p = strchr(p, '{')) != 0 && p < end && count < SPARK_DEVICE_COLLECTIVE_MAX_RANKS ) {
		const char *oe = Tb5BracketEnd(p, '{', '}');
		if ( oe == 0 || oe > end ) break;
		Tb5JsonField(p, oe, "host", nodes[count][0], 64u);
		Tb5JsonField(p, oe, "lan_ip", nodes[count][1], 64u);
		if ( nodes[count][0][0] != '\0' ) count++;
		p = oe + 1;
	}
	if ( count != 0u ) return(count);
	p = strstr(json, "\"hosts\""); end = Tb5BracketEnd(p, '[', ']');
	while ( p != 0 && end != 0 && (p = strchr(p, '{')) != 0 && p < end && count < SPARK_DEVICE_COLLECTIVE_MAX_RANKS ) {
		const char *oe = Tb5BracketEnd(p, '{', '}'), *ips;
		if ( oe == 0 || oe > end ) break;
		Tb5JsonField(p, oe, "ssh", nodes[count][0], 64u);
		nodes[count][1][0] = '\0'; ips = strstr(p, "\"ips\"");
		if ( ips != 0 && ips < oe ) {
			const char *q1 = strchr(ips + 5, '"'), *q2 = q1 != 0 ? strchr(q1 + 1, '"') : 0;
			if ( q1 != 0 && q2 != 0 && q2 < oe ) {
				size_t len = (size_t)(q2 - (q1 + 1));
				if ( len >= 64u ) len = 63u;
				memcpy(nodes[count][1], q1 + 1, len); nodes[count][1][len] = '\0';
			}
		}
		if ( nodes[count][0][0] != '\0' ) count++;
		p = oe + 1;
	}
	return(count);
}
static void Tb5LoadTopologyJson(Tb5Context *ctx, const char *const *hosts)
{
	const char *env_path = getenv("SPARK_TB5_TOPOLOGY_JSON");
	const char *path = (env_path != 0 && env_path[0] != '\0') ? env_path : "/etc/sparkpipe/m5u_rdma_topology.json";
	FILE *fp = fopen(path, "rb");
	char nodes[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2][64], *json;
	uint32_t node_count;
	long sz;
	const char *p, *arr_end;
	if ( fp == 0 ) return;
	if ( fseek(fp, 0, SEEK_END) != 0 || (sz = ftell(fp)) <= 0 || sz > (1L << 20) || fseek(fp, 0, SEEK_SET) != 0 ||
		(json = (char *)malloc((size_t)sz + 1u)) == 0 ) { fclose(fp); return; }
	json[fread(json, 1u, (size_t)sz, fp)] = '\0'; fclose(fp);
	node_count = Tb5ParseNodeMap(json, nodes);
	p = strstr(json, "\"tb5_links\""); arr_end = Tb5BracketEnd(p, '[', ']');
	while ( p != 0 && arr_end != 0 && (p = strstr(p, "\"a\"")) != 0 && p < arr_end ) {
		const char *b = strstr(p, "\"b\""), *ea = strchr(p, '}'), *eb = b != 0 ? strchr(b, '}') : 0;
		char h[2][64], ip[2][64], dv[2][32];
		if ( b == 0 || b >= arr_end || ea == 0 || eb == 0 ) break;
		Tb5JsonField(p, ea, "host", h[0], 64u); Tb5JsonField(p, ea, "ip", ip[0], 64u); Tb5JsonField(p, ea, "rdma", dv[0], 32u);
		Tb5JsonField(b, eb, "host", h[1], 64u); Tb5JsonField(b, eb, "ip", ip[1], 64u); Tb5JsonField(b, eb, "rdma", dv[1], 32u);
		for ( uint32_t peer = 0u; peer < ctx->degree; peer++ ) {
			const char *my_h = hosts[ctx->rank], *peer_h = hosts[peer];
			if ( peer == ctx->rank ) continue;
			for ( uint32_t n = 0u; n < node_count; n++ ) {
				if ( nodes[n][1][0] != '\0' && strcmp(nodes[n][1], my_h) == 0 ) my_h = nodes[n][0];
				if ( nodes[n][1][0] != '\0' && strcmp(nodes[n][1], peer_h) == 0 ) peer_h = nodes[n][0];
			}
			for ( uint32_t side = 0u; side < 2u; side++ )
				if ( strcmp(h[side], my_h) == 0 && strcmp(h[1u - side], peer_h) == 0 ) {
					if ( ip[1u - side][0] != '\0' ) Tb5CopyStr(ctx->peer_ips[peer], 64u, ip[1u - side]);
					if ( dv[side][0] != '\0' ) Tb5CopyStr(ctx->rdma_devs[peer], 32u, dv[side]);
				}
		}
		p = eb + 1;
	}
	free(json);
}
static void Tb5ParseEnvTopology(Tb5Context *ctx, const char *const *hosts)
{
	const char *env = getenv("SPARK_TB5_MISSING_CHORD"), *chords = getenv("SPARK_TB5_CHORD_HOSTS"), *ft = getenv("SPARK_TB5_FORCE_TCP");
	unsigned u = 0u, v = 0u;
	ctx->force_tcp = (ft != 0 && strcmp(ft, "1") == 0) ? 1u : 0u;
	for ( uint32_t p = 0u; p < ctx->degree; p++ ) { Tb5CopyStr(ctx->peer_ips[p], 64u, hosts[p]); Tb5CopyStr(ctx->fallback_ips[p], 64u, hosts[p]); }
	Tb5LoadTopologyJson(ctx, hosts);
	while ( chords != 0 && *chords != '\0' ) {
		char tok[128], *eq;
		size_t n = 0u;
		while ( *chords == ' ' || *chords == ',' || *chords == ';' ) chords++;
		while ( *chords != '\0' && *chords != ',' && *chords != ';' && n + 1u < sizeof(tok) ) tok[n++] = *chords++;
		tok[n] = '\0';
		if ( (eq = strchr(tok, '=')) == 0 || eq[1] == '\0' ) continue;
		*eq = '\0';
		if ( (strchr(tok, ':') != 0 ? (sscanf(tok, "%u:%u", &u, &v) == 2 && u == ctx->rank) : (sscanf(tok, "%u", &v) == 1)) &&
			v < ctx->degree && v != ctx->rank )
			Tb5CopyStr(ctx->peer_ips[v], 64u, eq + 1);
	}
	ctx->missing_u = ctx->missing_v = UINT32_MAX; ctx->relay_count = 0u; ctx->relay_index = -1;
	if ( env == 0 || env[0] == '\0' || strcmp(env, "none") == 0 ) return;
	if ( sscanf(env, "%u:%u", &u, &v) == 2 && u < ctx->degree && v < ctx->degree && u != v && ctx->degree >= 3u ) {
		ctx->missing_u = u < v ? u : v; ctx->missing_v = u < v ? v : u;
	}
	if ( ctx->missing_u == UINT32_MAX ) return;
	for ( uint32_t r = 0u; r < ctx->degree; r++ ) {
		if ( r == ctx->missing_u || r == ctx->missing_v ) continue;
		if ( r == ctx->rank ) ctx->relay_index = (int)ctx->relay_count;
		ctx->relays[ctx->relay_count++] = r;
	}
}
static void Tb5ProbeVerbs(Tb5VerbsApi *api)
{
	const char *const libs[5] = { getenv("SPARK_TB5_VERBS_LIB"), "librdma.dylib", "/usr/lib/librdma.dylib", "libibverbs.dylib", "libibverbs.so.1" };
	static const char *const syms[19] = {
		"ibv_get_device_list", "ibv_free_device_list", "ibv_get_device_name", "ibv_open_device", "ibv_close_device",
		"ibv_alloc_pd", "ibv_dealloc_pd", "ibv_reg_mr", "ibv_dereg_mr", "ibv_create_cq", "ibv_destroy_cq",
		"ibv_create_qp", "ibv_modify_qp", "ibv_destroy_qp", "ibv_query_port", "ibv_query_gid",
		"ibv_post_send", "ibv_post_recv", "ibv_poll_cq"
	};
	for ( uint32_t i = 0u; i < 5u; i++ ) {
		void *h = (libs[i] != 0 && libs[i][0] != '\0') ? dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL) : 0;
		uint32_t all_ok = 1u;
		if ( h == 0 ) continue;
		for ( uint32_t k = 0u; k < 16u; k++ ) if ( (api->fn[k] = dlsym(h, syms[k])) == 0 ) { all_ok = 0u; break; }
		for ( uint32_t k = 16u; all_ok != 0u && k < 19u; k++ ) api->fn[k] = dlsym(h, syms[k]);
		if ( all_ok != 0u ) { api->handle = h; api->ok = 1u; return; }
		(void)dlclose(h); memset(api, 0, sizeof(*api));
	}
}
static int Tb5CallPostSend(const Tb5VerbsApi *a, void *qp, Tb5IbvSendWr *wr, Tb5IbvSendWr **bad)
{
	void *fn = a->fn[16] != 0 ? a->fn[16] : ((const Tb5IbvQpHdr *)qp)->context->ops[25];
	return(((int (*)(void *, Tb5IbvSendWr *, Tb5IbvSendWr **))(uintptr_t)fn)(qp, wr, bad));
}
static int Tb5CallPostRecv(const Tb5VerbsApi *a, void *qp, Tb5IbvRecvWr *wr, Tb5IbvRecvWr **bad)
{
	void *fn = a->fn[17] != 0 ? a->fn[17] : ((const Tb5IbvQpHdr *)qp)->context->ops[26];
	return(((int (*)(void *, Tb5IbvRecvWr *, Tb5IbvRecvWr **))(uintptr_t)fn)(qp, wr, bad));
}
static int Tb5CallPollCq(const Tb5VerbsApi *a, void *cq, int num, Tb5IbvWc *wc)
{
	void *fn = a->fn[18] != 0 ? a->fn[18] : ((const Tb5IbvCqHdr *)cq)->context->ops[11];
	return(((int (*)(void *, int, Tb5IbvWc *))(uintptr_t)fn)(cq, num, wc));
}
static void Tb5DestroyRdmaPeer(const Tb5VerbsApi *api, Tb5RdmaPeer *rp)
{
	for ( uint32_t c = 0u; c < TB5_RDMA_DEPTH; c++ ) {
		if ( api->ok != 0u && rp->send_mr[c] != 0 ) (void)TB5_FN(api, 8, int (*)(void *))(rp->send_mr[c]);
		free(rp->send_buf[c]);
	}
	for ( uint32_t s = 0u; s < TB5_RDMA_RQ_SLOTS; s++ ) {
		if ( api->ok != 0u && rp->recv_mr[s] != 0 ) (void)TB5_FN(api, 8, int (*)(void *))(rp->recv_mr[s]);
		free(rp->recv_buf[s]);
	}
	if ( api->ok != 0u ) {
		if ( rp->qp != 0 ) (void)TB5_FN(api, 13, int (*)(void *))(rp->qp);
		if ( rp->scq != 0 ) (void)TB5_FN(api, 10, int (*)(void *))(rp->scq);
		if ( rp->rcq != 0 ) (void)TB5_FN(api, 10, int (*)(void *))(rp->rcq);
		if ( rp->pd != 0 ) (void)TB5_FN(api, 6, int (*)(void *))(rp->pd);
		if ( rp->ctx != 0 ) (void)TB5_FN(api, 4, int (*)(void *))(rp->ctx);
	}
	memset(rp, 0, sizeof(*rp));
}
static int Tb5PostRecv(const Tb5VerbsApi *a, Tb5RdmaPeer *rp, uint32_t slot)
{
	Tb5IbvSge rs = { (uint64_t)(uintptr_t)rp->recv_buf[slot], TB5_RDMA_SLOT, rp->recv_mr[slot]->lkey };
	Tb5IbvRecvWr rwr = { TB5_RDMA_RECV_TAG | slot, 0, &rs, 1 }, *bad = 0;
	return(Tb5CallPostRecv(a, rp->qp, &rwr, &bad));
}
static int Tb5PostSendSlot(const Tb5VerbsApi *a, Tb5RdmaPeer *rp, uint32_t slot, uint32_t len)
{
	const uint32_t wlen = rp->is_tb != 0u ? TB5_RDMA_SLOT : len;
	Tb5IbvSge ss = { (uint64_t)(uintptr_t)rp->send_buf[slot], wlen > 0u ? wlen : TB5_RDMA_FRAME, rp->send_mr[slot]->lkey };
	Tb5IbvSendWr swr = { slot, 0, &ss, 1, 2, 2u, 0u, { 0 } }, *bad = 0;
	return(Tb5CallPostSend(a, rp->qp, &swr, &bad));
}
static void Tb5SelectGid(const Tb5VerbsApi *a, void *ibv_ctx, int tbl_len, uint32_t is_tb, Tb5IbvGid *out_gid, uint8_t *out_idx)
{
	const char *sg_env = getenv("SPARK_TB5_SGID_INDEX");
	int limit = tbl_len > 0 && tbl_len < 16 ? tbl_len : 8;
	*out_idx = is_tb != 0u ? 1u : 0u;
	memset(out_gid, 0, sizeof(*out_gid));
	(void)TB5_FN(a, 15, int (*)(void *, uint8_t, int, Tb5IbvGid *))(ibv_ctx, 1u, 0, out_gid);
	for ( int g = 0; g < limit; g++ ) {
		Tb5IbvGid cand = { { 0 } };
		uint32_t z = 1u;
		if ( TB5_FN(a, 15, int (*)(void *, uint8_t, int, Tb5IbvGid *))(ibv_ctx, 1u, g, &cand) != 0 ) continue;
		for ( int b = 0; b < 10; b++ ) if ( cand.raw[b] != 0u ) z = 0u;
		if ( z != 0u && cand.raw[10] == 0xffu && cand.raw[11] == 0xffu ) {
			*out_gid = cand; *out_idx = (uint8_t)g; break;
		}
	}
	if ( sg_env != 0 && sg_env[0] != '\0' ) *out_idx = (uint8_t)atoi(sg_env);
}
static void Tb5TuneSocket(int fd)
{
	const int one = 1, buf = TB5_SOCK_BUF_BYTES;
	const struct timeval tv = { .tv_sec = 5, .tv_usec = 0 };
	(void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, (socklen_t)sizeof(one));
	(void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, (socklen_t)sizeof(buf));
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, (socklen_t)sizeof(buf));
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, (socklen_t)sizeof(tv));
	(void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, (socklen_t)sizeof(tv));
#ifdef SO_NOSIGPIPE
	(void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, (socklen_t)sizeof(one));
#endif
}
static int Tb5SetNonBlock(int fd, uint32_t enable)
{
	const int flags = fcntl(fd, F_GETFL, 0);
	return(flags < 0 ? -1 : fcntl(fd, F_SETFL, enable != 0u ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK)));
}
static int Tb5WriteExact(int fd, const void *buf, size_t len)
{
	const uint8_t *p = (const uint8_t *)buf;
	while ( len != 0u ) {
		const ssize_t n = send(fd, p, len, 0);
		if ( n < 0 && errno == EINTR ) continue;
		if ( n <= 0 ) return(-1);
		p += n; len -= (size_t)n;
	}
	return(0);
}
static int Tb5ReadExact(int fd, void *buf, size_t len)
{
	uint8_t *p = (uint8_t *)buf;
	while ( len != 0u ) {
		const ssize_t n = recv(fd, p, len, 0);
		if ( n < 0 && errno == EINTR ) continue;
		if ( n <= 0 ) return(-1);
		p += n; len -= (size_t)n;
	}
	return(0);
}
static int Tb5ExchangeBytes(int fd, uint32_t lower, const void *out, void *in, size_t len)
{
	return(lower != 0u ? (Tb5WriteExact(fd, out, len) == 0 && Tb5ReadExact(fd, in, len) == 0)
		: (Tb5ReadExact(fd, in, len) == 0 && Tb5WriteExact(fd, out, len) == 0));
}
static int Tb5AllocRdmaSlots(const Tb5VerbsApi *a, Tb5RdmaPeer *rp)
{
	for ( uint32_t c = 0u; c < TB5_RDMA_DEPTH; c++ ) {
		void *p = 0;
		if ( posix_memalign(&p, 16384u, TB5_RDMA_SLOT) != 0 ) return(0);
		rp->send_buf[c] = (uint8_t *)p;
		if ( (rp->send_mr[c] = TB5_FN(a, 7, Tb5IbvMr *(*)(void *, void *, size_t, int))(rp->pd, p, TB5_RDMA_SLOT, 7)) == 0 ) return(0);
	}
	for ( uint32_t s = 0u; s < TB5_RDMA_RQ_SLOTS; s++ ) {
		void *p = 0;
		if ( posix_memalign(&p, 16384u, TB5_RDMA_SLOT) != 0 ) return(0);
		memset(p, 0, sizeof(uint32_t));
		rp->recv_buf[s] = (uint8_t *)p;
		if ( (rp->recv_mr[s] = TB5_FN(a, 7, Tb5IbvMr *(*)(void *, void *, size_t, int))(rp->pd, p, TB5_RDMA_SLOT, 7)) == 0 ) return(0);
	}
	return(1);
}
static int Tb5InitPeerVerbs(Tb5Context *ctx, uint32_t peer, uint32_t psn, Tb5RdmaWire *loc)
{
	const Tb5VerbsApi *a = &ctx->verbs;
	Tb5RdmaPeer *rp = &ctx->rdma[peer];
	int num_devs = 0;
	void **list = TB5_FN(a, 0, void **(*)(int *))(&num_devs), *chosen = 0;
	for ( int i = 0; list != 0 && i < num_devs; i++ ) {
		const char *nm = TB5_FN(a, 2, const char *(*)(void *))(list[i]);
		if ( nm != 0 && ctx->rdma_devs[peer][0] != '\0' && strcmp(nm, ctx->rdma_devs[peer]) == 0 ) { chosen = list[i]; break; }
		if ( chosen == 0 ) chosen = list[i];
	}
	if ( chosen != 0 ) rp->ctx = TB5_FN(a, 3, void *(*)(void *))(chosen);
	if ( list != 0 ) TB5_FN(a, 1, void (*)(void **))(list);
	if ( rp->ctx == 0 ) return(0);
	rp->pd = TB5_FN(a, 5, void *(*)(void *))(rp->ctx);
	rp->scq = TB5_FN(a, 9, void *(*)(void *, int, void *, void *, int))(rp->ctx, 64, 0, 0, 0);
	rp->rcq = TB5_FN(a, 9, void *(*)(void *, int, void *, void *, int))(rp->ctx, 64, 0, 0, 0);
	if ( rp->pd == 0 || rp->scq == 0 || rp->rcq == 0 || !Tb5AllocRdmaSlots(a, rp) ) return(0);
	Tb5IbvQpInitAttr qia = { .qp_context = rp->ctx, .send_cq = rp->scq, .recv_cq = rp->rcq, .cap = { 32u, 32u, 1u, 1u, 0u }, .qp_type = 3 };
	rp->qp = TB5_FN(a, 11, void *(*)(void *, Tb5IbvQpInitAttr *))(rp->pd, &qia); rp->qp_type = 3u;
	if ( rp->qp == 0 ) { qia.qp_type = 2; rp->qp = TB5_FN(a, 11, void *(*)(void *, Tb5IbvQpInitAttr *))(rp->pd, &qia); rp->qp_type = 2u; }
	if ( rp->qp == 0 ) return(0);
	Tb5IbvPortAttr pa = { 0 };
	Tb5IbvGid gid = { { 0 } };
	if ( TB5_FN(a, 14, int (*)(void *, uint8_t, Tb5IbvPortAttr *))(rp->ctx, 1u, &pa) != 0 ) return(0);
	rp->is_tb = pa.link_layer == 100u ? 1u : 0u;
	Tb5SelectGid(a, rp->ctx, pa.gid_tbl_len, rp->is_tb, &gid, &rp->sgid_idx);
	const char *mtu_env = getenv("SPARK_TB5_MTU");
	const int mtu = (mtu_env != 0 && atoi(mtu_env) >= 1 && atoi(mtu_env) <= 5) ? atoi(mtu_env) : (pa.active_mtu > 0 ? pa.active_mtu : 5);
	*loc = (Tb5RdmaWire){ .magic = htonl(TB5_RDMA_MAGIC), .qpn = htonl(((const Tb5IbvQpHdr *)rp->qp)->qp_num),
		.psn = htonl(psn), .lid = htons(pa.lid), .mtu = (uint8_t)mtu, .ok = 1u };
	memcpy(loc->gid, gid.raw, sizeof(loc->gid));
	return(1);
}
static SparkStatus Tb5PollPeerCq(const Tb5VerbsApi *a, Tb5RdmaPeer *rp, uint32_t max_s, uint32_t max_r, uint32_t *sd, uint32_t *rd)
{
	Tb5IbvWc wcs[TB5_RDMA_DEPTH];
	if ( *sd < max_s ) {
		const uint32_t want = max_s - *sd < TB5_RDMA_DEPTH ? max_s - *sd : TB5_RDMA_DEPTH;
		const int n = Tb5CallPollCq(a, rp->scq, (int)want, wcs);
		if ( n < 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		for ( int i = 0; i < n; i++ ) { if ( wcs[i].status != 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR); (*sd)++; }
	}
	if ( *rd < max_r ) {
		const uint32_t want = max_r - *rd < TB5_RDMA_DEPTH ? max_r - *rd : TB5_RDMA_DEPTH;
		const int n = Tb5CallPollCq(a, rp->rcq, (int)want, wcs);
		if ( n < 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		for ( int i = 0; i < n; i++ ) { if ( wcs[i].status != 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR); (*rd)++; }
	}
	return(SPARK_STATUS_OK);
}
static int Tb5VerifyRdmaPing(const Tb5VerbsApi *a, Tb5RdmaPeer *rp)
{
	uint32_t sd = 0u, rd = 0u, magic = htonl(TB5_RDMA_MAGIC);
	const uint64_t deadline = Tb5NowMs() + TB5_RDMA_PING_MS;
	memcpy(rp->send_buf[0], &magic, sizeof(magic));
	if ( Tb5PostSendSlot(a, rp, 0u, sizeof(magic)) != 0 ) return(0);
	while ( (sd < 1u || rd < 1u) && Tb5NowMs() < deadline )
		if ( Tb5PollPeerCq(a, rp, 1u, 1u, &sd, &rd) != SPARK_STATUS_OK ) return(0);
	if ( sd < 1u || rd < 1u || memcmp(rp->recv_buf[0], &magic, sizeof(magic)) != 0 || Tb5PostRecv(a, rp, 0u) != 0 ) return(0);
	rp->slot = 1u;
	return(1);
}
static void Tb5NegotiateRdmaPeer(Tb5Context *ctx, uint32_t peer)
{
	const Tb5VerbsApi *a = &ctx->verbs;
	Tb5RdmaPeer *rp = &ctx->rdma[peer];
	Tb5RdmaWire loc = { .magic = htonl(TB5_RDMA_MAGIC) }, rem = { 0 };
	const uint32_t psn = 7u, lower = ctx->rank < peer ? 1u : 0u;
	uint8_t rdy_out = 0u, rdy_in = 0u, ok_out = 0u, ok_in = 0u; const char *fail = 0; int rc = 0;
	if ( a->ok != 0u && ctx->force_tcp == 0u ) (void)Tb5InitPeerVerbs(ctx, peer, psn, &loc);
	if ( !Tb5ExchangeBytes(ctx->fds[peer], lower, &loc, &rem, sizeof(loc)) || ntohl(rem.magic) != TB5_RDMA_MAGIC || loc.ok == 0u || rem.ok == 0u ) fail = "wire";
	Tb5IbvQpAttr qa = { .qp_state = 1, .qp_access_flags = 7u, .port_num = 1u };
	if ( fail == 0 && (rc = TB5_FN(a, 12, int (*)(void *, Tb5IbvQpAttr *, int))(rp->qp, &qa, 0x39)) != 0 ) fail = "init";
	const uint32_t is_uc = rp->qp_type == 3u ? 1u : 0u;
	qa = (Tb5IbvQpAttr){ .qp_state = 2, .path_mtu = rem.mtu < loc.mtu ? rem.mtu : loc.mtu, .dest_qp_num = ntohl(rem.qpn),
		.rq_psn = ntohl(rem.psn), .max_dest_rd_atomic = (uint8_t)(is_uc != 0u ? 0u : 1u), .min_rnr_timer = (uint8_t)(is_uc != 0u ? 0u : 12u),
		.ah_attr = { .is_global = 1u, .dlid = ntohs(rem.lid), .port_num = 1u, .grh = { .sgid_index = rp->sgid_idx, .hop_limit = 1u } } };
	memcpy(qa.ah_attr.grh.dgid.raw, rem.gid, sizeof(rem.gid));
	if ( fail == 0 && (rc = TB5_FN(a, 12, int (*)(void *, Tb5IbvQpAttr *, int))(rp->qp, &qa, is_uc != 0u ? 0x101181 : 0x129181)) != 0 ) fail = "rtr";
	qa = (Tb5IbvQpAttr){ .qp_state = 3, .timeout = 14u, .retry_cnt = 7u, .rnr_retry = 7u, .sq_psn = psn, .max_rd_atomic = (uint8_t)(is_uc != 0u ? 0u : 1u) };
	if ( fail == 0 && (rc = TB5_FN(a, 12, int (*)(void *, Tb5IbvQpAttr *, int))(rp->qp, &qa, is_uc != 0u ? 0x10001 : 0x12e01)) != 0 ) fail = "rts";
	for ( uint32_t s = 0u; fail == 0 && s < TB5_RDMA_RQ_SLOTS; s++ ) if ( (rc = Tb5PostRecv(a, rp, s)) != 0 ) fail = "recv";
	if ( fail == 0 || strcmp(fail, "wire") != 0 ) { rdy_out = (uint8_t)(fail == 0 ? 0x52u : 0u); if ( (!Tb5ExchangeBytes(ctx->fds[peer], lower, &rdy_out, &rdy_in, 1u) || rdy_in != 0x52u) && fail == 0 ) fail = "rdy"; }
	if ( fail == 0 ) { ok_out = (uint8_t)(Tb5VerifyRdmaPing(a, rp) ? 1u : 0u); if ( !Tb5ExchangeBytes(ctx->fds[peer], lower, &ok_out, &ok_in, 1u) || ok_out == 0u || ok_in == 0u ) fail = "ping"; }
	if ( fail != 0 ) {
		if ( ctx->rank == 0u || getenv("SPARK_TB5_DEBUG") != 0 ) fprintf(stderr, "tb5_rdma r=%u p=%u dev=%s fail=%s rc=%d err=%d loc=%u rem=%u qpt=%u tb=%u sgid=%u mtu=%u/%u\n", ctx->rank, peer, ctx->rdma_devs[peer], fail, rc, errno, loc.ok, rem.ok, rp->qp_type, rp->is_tb, rp->sgid_idx, loc.mtu, rem.mtu);
		Tb5DestroyRdmaPeer(a, rp); return;
	}
	rp->active = 1u;
}
static int Tb5Listen(uint16_t port)
{
	struct sockaddr_in addr = { .sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_ANY), .sin_port = htons(port) };
	const int one = 1, fd = socket(AF_INET, SOCK_STREAM, 0);
	if ( fd < 0 ) return(-1);
	(void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, (socklen_t)sizeof(one));
	if ( bind(fd, (const struct sockaddr *)&addr, (socklen_t)sizeof(addr)) != 0 || listen(fd, 32) != 0 ) { (void)close(fd); return(-1); }
	return(fd);
}
static int Tb5DialHost(const char *host, uint16_t port, uint32_t tries, int wait_ms)
{
	struct addrinfo hints = { .ai_family = AF_INET, .ai_socktype = SOCK_STREAM }, *res = 0;
	char port_str[16];
	int fd = -1;
	snprintf(port_str, sizeof(port_str), "%u", (unsigned)port);
	if ( getaddrinfo(host, port_str, &hints, &res) != 0 || res == 0 ) return(-1);
	for ( uint32_t a = 0u; a < tries && fd < 0; a++ ) {
		const int s = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
		int err = 0; socklen_t elen = (socklen_t)sizeof(err);
		struct pollfd pfd = { .fd = s, .events = POLLOUT };
		if ( s < 0 ) break;
		(void)Tb5SetNonBlock(s, 1u);
		if ( connect(s, res->ai_addr, res->ai_addrlen) == 0 ||
			(errno == EINPROGRESS && poll(&pfd, 1u, wait_ms) > 0 && getsockopt(s, SOL_SOCKET, SO_ERROR, &err, &elen) == 0 && err == 0) ) {
			(void)Tb5SetNonBlock(s, 0u); fd = s; break;
		}
		(void)close(s); usleep(TB5_RETRY_USEC);
	}
	freeaddrinfo(res);
	return(fd);
}
static int Tb5ConnectPeer(const char *host, const char *fallback, uint16_t port, uint32_t my_rank)
{
	int fd = Tb5DialHost(host, port, (fallback != 0 && strcmp(host, fallback) != 0) ? 3u : TB5_CONNECT_RETRIES, 350);
	if ( fd < 0 && fallback != 0 && strcmp(host, fallback) != 0 ) fd = Tb5DialHost(fallback, port, TB5_CONNECT_RETRIES, 350);
	if ( fd < 0 ) return(-1);
	Tb5TuneSocket(fd);
	if ( Tb5WriteExact(fd, &my_rank, sizeof(my_rank)) != 0 ) { (void)close(fd); return(-1); }
	return(fd);
}
static SparkStatus Tb5ConnectMesh(Tb5Context *ctx, uint16_t base_port)
{
	uint32_t expected_accepts = 0u, active_edges = 0u, rdma_edges = 0u;
	for ( uint32_t peer = ctx->rank + 1u; peer < ctx->degree; peer++ )
		if ( Tb5IsMissingEdge(ctx, ctx->rank, peer) == 0u ) expected_accepts++;
	const int listen_fd = expected_accepts != 0u ? Tb5Listen((uint16_t)(base_port + ctx->rank)) : -1;
	if ( expected_accepts != 0u && listen_fd < 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	for ( uint32_t peer = 0u; peer < ctx->rank; peer++ ) {
		if ( Tb5IsMissingEdge(ctx, ctx->rank, peer) != 0u ) continue;
		ctx->fds[peer] = Tb5ConnectPeer(ctx->peer_ips[peer], ctx->fallback_ips[peer], (uint16_t)(base_port + peer), ctx->rank);
		if ( ctx->fds[peer] < 0 ) { if ( listen_fd >= 0 ) (void)close(listen_fd); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	}
	for ( uint32_t i = 0u; i < expected_accepts; i++ ) {
		uint32_t peer = UINT32_MAX;
		struct pollfd lpfd = { .fd = listen_fd, .events = POLLIN };
		const int cfd = poll(&lpfd, 1u, 15000) > 0 ? accept(listen_fd, 0, 0) : -1;
		if ( cfd < 0 ) { (void)close(listen_fd); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
		Tb5TuneSocket(cfd);
		if ( Tb5ReadExact(cfd, &peer, sizeof(peer)) != 0 || peer <= ctx->rank || peer >= ctx->degree ||
			ctx->fds[peer] >= 0 || Tb5IsMissingEdge(ctx, ctx->rank, peer) != 0u ) {
			(void)close(cfd); (void)close(listen_fd); SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		ctx->fds[peer] = cfd;
	}
	if ( listen_fd >= 0 ) (void)close(listen_fd);
	for ( uint32_t peer = 0u; peer < ctx->degree; peer++ ) {
		if ( ctx->fds[peer] < 0 ) continue;
		active_edges++;
		if ( ctx->verbs.ok != 0u && ctx->force_tcp == 0u ) {
			Tb5NegotiateRdmaPeer(ctx, peer);
			if ( ctx->rdma[peer].active != 0u ) rdma_edges++;
		}
	}
	ctx->rdma_active = (active_edges != 0u && rdma_edges == active_edges && ctx->missing_u == UINT32_MAX) ? 1u : 0u;
	for ( uint32_t peer = 0u; peer < ctx->degree; peer++ ) {
		if ( ctx->rdma_active == 0u ) Tb5DestroyRdmaPeer(&ctx->verbs, &ctx->rdma[peer]);
		if ( ctx->fds[peer] >= 0 && Tb5SetNonBlock(ctx->fds[peer], 1u) != 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return(SPARK_STATUS_OK);
}
static SparkStatus Tb5RdmaWave(Tb5Context *ctx, const uint8_t *in_base, uint8_t *out_base, uint64_t stride, uint64_t bytes, uint64_t base_off, uint32_t chunks)
{
	const Tb5VerbsApi *a = &ctx->verbs;
	uint32_t sd[SPARK_DEVICE_COLLECTIVE_MAX_RANKS] = { 0 }, rd[SPARK_DEVICE_COLLECTIVE_MAX_RANKS] = { 0 }, rem = 0u;
	const uint64_t deadline = Tb5NowMs() + (uint64_t)TB5_POLL_TIMEOUT_MS;
	for ( uint32_t p = 0u; p < ctx->degree; p++ ) {
		Tb5RdmaPeer *rp = &ctx->rdma[p];
		if ( p == ctx->rank || ctx->fds[p] < 0 ) { sd[p] = chunks; rd[p] = chunks; continue; }
		for ( uint32_t c = 0u; c < chunks; c++ ) {
			const uint64_t off = base_off + (uint64_t)c * TB5_RDMA_SLOT;
			const size_t len = (size_t)(bytes - off < TB5_RDMA_SLOT ? bytes - off : TB5_RDMA_SLOT);
			memcpy(rp->send_buf[c], in_base + (stride != 0u ? (uint64_t)p * stride : 0u) + off, len);
			if ( Tb5PostSendSlot(a, rp, c, (uint32_t)len) != 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		rem += 2u * chunks;
	}
	while ( rem != 0u ) {
		if ( atomic_load(&ctx->aborted) != 0u || Tb5NowMs() >= deadline ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		for ( uint32_t p = 0u; p < ctx->degree; p++ ) {
			Tb5RdmaPeer *rp = &ctx->rdma[p];
			const uint32_t ps = sd[p], pr = rd[p];
			if ( ps >= chunks && pr >= chunks ) continue;
			if ( Tb5PollPeerCq(a, rp, chunks, chunks, &sd[p], &rd[p]) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			rem -= (sd[p] - ps) + (rd[p] - pr);
			for ( uint32_t c = pr; c < rd[p]; c++ ) {
				const uint32_t sl = (rp->slot + c) % TB5_RDMA_RQ_SLOTS;
				const uint64_t off = base_off + (uint64_t)c * TB5_RDMA_SLOT;
				const size_t len = (size_t)(bytes - off < TB5_RDMA_SLOT ? bytes - off : TB5_RDMA_SLOT);
				memcpy(out_base + (uint64_t)p * bytes + off, rp->recv_buf[sl], len);
				if ( Tb5PostRecv(a, rp, sl) != 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			}
		}
	}
	for ( uint32_t p = 0u; p < ctx->degree; p++ )
		if ( p != ctx->rank && ctx->fds[p] >= 0 ) ctx->rdma[p].slot = (ctx->rdma[p].slot + chunks) % TB5_RDMA_RQ_SLOTS;
	return(SPARK_STATUS_OK);
}
static SparkStatus Tb5StepSend(int fd, Tb5PeerTransfer *t)
{
	const uint64_t total = t->send_a_len + t->send_b_len;
	while ( t->sent < total ) {
		const uint8_t *ptr = t->sent < t->send_a_len ? (t->send_a + t->sent) : (t->send_b + (t->sent - t->send_a_len));
		const uint64_t rem = t->sent < t->send_a_len ? (t->send_a_len - t->sent) : (total - t->sent);
		const ssize_t n = send(fd, ptr, (size_t)rem, 0);
		if ( n > 0 ) { t->sent += (uint64_t)n; continue; }
		if ( n < 0 && errno == EINTR ) continue;
		if ( n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) ) return(SPARK_STATUS_OK);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return(SPARK_STATUS_OK);
}
static SparkStatus Tb5StepRecv(int fd, Tb5PeerTransfer *t)
{
	const uint64_t total = t->recv_a_len + t->recv_b_len;
	while ( t->recvd < total ) {
		uint8_t *ptr = t->recvd < t->recv_a_len ? (t->recv_a + t->recvd) : (t->recv_b + (t->recvd - t->recv_a_len));
		const uint64_t rem = t->recvd < t->recv_a_len ? (t->recv_a_len - t->recvd) : (total - t->recvd);
		const ssize_t n = recv(fd, ptr, (size_t)rem, 0);
		if ( n > 0 ) { t->recvd += (uint64_t)n; continue; }
		if ( n < 0 && errno == EINTR ) continue;
		if ( n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) ) return(SPARK_STATUS_OK);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return(SPARK_STATUS_OK);
}
static uint32_t Tb5BuildPoll(const Tb5Context *ctx, const Tb5PeerTransfer *xfers, struct pollfd *pfds, uint32_t *peer_map)
{
	uint32_t nfds = 0u;
	pfds[nfds++] = (struct pollfd){ .fd = ctx->abort_pipe[0], .events = POLLIN };
	for ( uint32_t p = 0u; p < ctx->degree; p++ ) {
		if ( ctx->fds[p] < 0 ) continue;
		short ev = (short)((xfers[p].sent < xfers[p].send_a_len + xfers[p].send_b_len ? POLLOUT : 0) |
			(xfers[p].recvd < xfers[p].recv_a_len + xfers[p].recv_b_len ? POLLIN : 0));
		if ( ev == 0 ) continue;
		peer_map[nfds] = p; pfds[nfds++] = (struct pollfd){ .fd = ctx->fds[p], .events = ev };
	}
	return(nfds);
}
static SparkStatus Tb5PollRound(Tb5Context *ctx, Tb5PeerTransfer *xfers)
{
	struct pollfd pfds[SPARK_DEVICE_COLLECTIVE_MAX_RANKS + 1u];
	uint32_t peer_map[SPARK_DEVICE_COLLECTIVE_MAX_RANKS + 1u];
	for ( ;; ) {
		if ( atomic_load(&ctx->aborted) != 0u ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		const uint32_t nfds = Tb5BuildPoll(ctx, xfers, pfds, peer_map);
		if ( nfds == 1u ) return(SPARK_STATUS_OK);
		const int ready = poll(pfds, nfds, TB5_POLL_TIMEOUT_MS);
		if ( ready < 0 && errno == EINTR ) continue;
		if ( ready <= 0 || (pfds[0].revents & POLLIN) != 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		for ( uint32_t i = 1u; i < nfds; i++ ) {
			const uint32_t p = peer_map[i];
			if ( (pfds[i].revents & (POLLERR | POLLNVAL)) != 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			if ( (pfds[i].revents & POLLOUT) != 0 && Tb5StepSend(ctx->fds[p], &xfers[p]) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			if ( (pfds[i].revents & POLLIN) != 0 && Tb5StepRecv(ctx->fds[p], &xfers[p]) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			if ( (pfds[i].revents & POLLHUP) != 0 &&
				(xfers[p].sent < xfers[p].send_a_len + xfers[p].send_b_len || xfers[p].recvd < xfers[p].recv_a_len + xfers[p].recv_b_len) )
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
}
static SparkStatus Tb5EnsureBuffers(Tb5Context *ctx, uint64_t in_bytes, uint64_t out_bytes, uint64_t relay_bytes, uint32_t need_stage)
{
	SparkStatus status = SPARK_STATUS_OK;
	if ( need_stage != 0u && ctx->stage_in.bytes < in_bytes ) {
		if ( ctx->stage_in.handle != 0u ) (void)SparkDeviceFree(&ctx->stage_in);
		status = SparkDeviceAllocate(&ctx->stage_in, SPARK_DEVICE_SPACE_SHARED_COHERENT, in_bytes, "tb5 stage in");
	}
	if ( need_stage != 0u && status == SPARK_STATUS_OK && ctx->stage_out.bytes < out_bytes ) {
		if ( ctx->stage_out.handle != 0u ) (void)SparkDeviceFree(&ctx->stage_out);
		status = SparkDeviceAllocate(&ctx->stage_out, SPARK_DEVICE_SPACE_SHARED_COHERENT, out_bytes, "tb5 stage out");
	}
	if ( status == SPARK_STATUS_OK && relay_bytes > ctx->relay_cap ) {
		uint8_t *nu = (uint8_t *)realloc(ctx->relay_u, (size_t)relay_bytes), *nv = (uint8_t *)realloc(ctx->relay_v, (size_t)relay_bytes);
		if ( nu != 0 ) ctx->relay_u = nu;
		if ( nv != 0 ) ctx->relay_v = nv;
		if ( nu == 0 || nv == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		ctx->relay_cap = relay_bytes;
	}
	return(status);
}
static void Tb5StripeBounds(uint64_t bytes, uint32_t relay_count, uint32_t k, uint64_t *off, uint64_t *len)
{
	*off = (bytes * k) / relay_count; *len = (bytes * (k + 1u)) / relay_count - *off;
}
static void Tb5PreparePhase1(const Tb5Context *ctx, const uint8_t *in_base, uint8_t *out_base, uint64_t source_stride, uint64_t bytes, Tb5PeerTransfer *xfers)
{
	memset(xfers, 0, sizeof(*xfers) * ctx->degree);
	for ( uint32_t p = 0u; p < ctx->degree; p++ ) {
		if ( ctx->fds[p] < 0 ) continue;
		xfers[p].send_a = in_base + (source_stride != 0u ? (uint64_t)p * source_stride : 0u); xfers[p].send_a_len = bytes;
		xfers[p].recv_a = out_base + (uint64_t)p * bytes; xfers[p].recv_a_len = bytes;
	}
	if ( ctx->missing_u == UINT32_MAX || ctx->relay_count == 0u ) return;
	if ( ctx->rank == ctx->missing_u || ctx->rank == ctx->missing_v ) {
		const uint32_t target = ctx->rank == ctx->missing_u ? ctx->missing_v : ctx->missing_u;
		const uint8_t *payload = in_base + (source_stride != 0u ? (uint64_t)target * source_stride : 0u);
		for ( uint32_t k = 0u; k < ctx->relay_count; k++ ) {
			uint64_t off = 0u, len = 0u;
			Tb5StripeBounds(bytes, ctx->relay_count, k, &off, &len);
			xfers[ctx->relays[k]].send_b = payload + off; xfers[ctx->relays[k]].send_b_len = len;
		}
	} else if ( ctx->relay_index >= 0 ) {
		uint64_t off = 0u, len = 0u;
		Tb5StripeBounds(bytes, ctx->relay_count, (uint32_t)ctx->relay_index, &off, &len);
		xfers[ctx->missing_u].recv_b = ctx->relay_u; xfers[ctx->missing_u].recv_b_len = len;
		xfers[ctx->missing_v].recv_b = ctx->relay_v; xfers[ctx->missing_v].recv_b_len = len;
	}
}
static void Tb5PreparePhase2(const Tb5Context *ctx, uint8_t *out_base, uint64_t bytes, Tb5PeerTransfer *xfers)
{
	memset(xfers, 0, sizeof(*xfers) * ctx->degree);
	if ( ctx->rank == ctx->missing_u || ctx->rank == ctx->missing_v ) {
		const uint32_t source = ctx->rank == ctx->missing_u ? ctx->missing_v : ctx->missing_u;
		for ( uint32_t k = 0u; k < ctx->relay_count; k++ ) {
			uint64_t off = 0u, len = 0u;
			Tb5StripeBounds(bytes, ctx->relay_count, k, &off, &len);
			xfers[ctx->relays[k]].recv_a = out_base + (uint64_t)source * bytes + off; xfers[ctx->relays[k]].recv_a_len = len;
		}
	} else if ( ctx->relay_index >= 0 ) {
		uint64_t off = 0u, len = 0u;
		Tb5StripeBounds(bytes, ctx->relay_count, (uint32_t)ctx->relay_index, &off, &len);
		xfers[ctx->missing_v].send_a = ctx->relay_u; xfers[ctx->missing_v].send_a_len = len;
		xfers[ctx->missing_u].send_a = ctx->relay_v; xfers[ctx->missing_u].send_a_len = len;
	}
}
static SparkStatus Tb5Exchange(void *context, uint32_t rank, SparkDeviceQueue *queue, SparkDeviceRange local, uint64_t source_stride,
	uint64_t bytes, SparkDeviceRange lanes)
{
	Tb5Context *ctx = (Tb5Context *)context;
	Tb5PeerTransfer xfers[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	void *direct_in = 0, *direct_out = 0;
	if ( ctx == 0 || rank != ctx->rank || bytes == 0u || local.buffer == 0 || lanes.buffer == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint64_t in_bytes = source_stride != 0u ? (uint64_t)(ctx->degree - 1u) * source_stride + bytes : bytes;
	const uint64_t out_bytes = (uint64_t)ctx->degree * bytes, relay_bytes = ctx->relay_count != 0u ? (bytes / ctx->relay_count) + 1u : 0u;
	const uint32_t zero_copy = (SparkDeviceHostOf(local, in_bytes, &direct_in) == SPARK_STATUS_OK &&
		SparkDeviceHostOf(lanes, out_bytes, &direct_out) == SPARK_STATUS_OK && direct_in != 0 && direct_out != 0) ? 1u : 0u;
	SparkStatus status = Tb5EnsureBuffers(ctx, in_bytes, out_bytes, relay_bytes, zero_copy == 0u ? 1u : 0u);
	if ( status != SPARK_STATUS_OK ) return(status);
	if ( zero_copy == 0u ) {
		if ( queue == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		status = SparkDeviceCopy(queue, (SparkDeviceRange){ &ctx->stage_in, 0u }, local, in_bytes);
	}
	if ( status == SPARK_STATUS_OK && queue != 0 ) status = SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER);
	if ( status != SPARK_STATUS_OK ) return(status);
	const uint8_t *in_base = zero_copy != 0u ? (const uint8_t *)direct_in : (const uint8_t *)ctx->stage_in.host;
	uint8_t *out_base = zero_copy != 0u ? (uint8_t *)direct_out : (uint8_t *)ctx->stage_out.host;
	memcpy(out_base + (uint64_t)rank * bytes, in_base + (source_stride != 0u ? (uint64_t)rank * source_stride : 0u), (size_t)bytes);
	if ( ctx->rdma_active != 0u ) {
		const uint64_t step = (uint64_t)TB5_RDMA_DEPTH * TB5_RDMA_SLOT;
		for ( uint64_t off = 0u; off < bytes && status == SPARK_STATUS_OK; off += step ) {
			const uint64_t rem = bytes - off;
			const uint32_t chunks = rem >= step ? TB5_RDMA_DEPTH : (uint32_t)((rem + TB5_RDMA_SLOT - 1u) / TB5_RDMA_SLOT);
			status = Tb5RdmaWave(ctx, in_base, out_base, source_stride, bytes, off, chunks);
		}
	} else {
		Tb5PreparePhase1(ctx, in_base, out_base, source_stride, bytes, xfers);
		status = Tb5PollRound(ctx, xfers);
		if ( status == SPARK_STATUS_OK && ctx->missing_u != UINT32_MAX && ctx->relay_count != 0u ) {
			Tb5PreparePhase2(ctx, out_base, bytes, xfers);
			status = Tb5PollRound(ctx, xfers);
		}
	}
	if ( status == SPARK_STATUS_OK && zero_copy == 0u )
		status = SparkDeviceCopy(queue, lanes, (SparkDeviceRange){ &ctx->stage_out, 0u }, out_bytes);
	return(status);
}
static void Tb5Abort(void *context)
{
	Tb5Context *ctx = (Tb5Context *)context;
	const uint8_t byte = 1u;
	if ( ctx == 0 ) return;
	atomic_store(&ctx->aborted, 1u);
	if ( ctx->abort_pipe[1] >= 0 ) (void)write(ctx->abort_pipe[1], &byte, 1u);
}
SparkStatus SparkDeviceCollectiveTb5Create(SparkDeviceCollective *collective, uint32_t degree, uint32_t rank, const char *const *hosts, uint16_t base_port)
{
	Tb5Context *ctx;
	SparkStatus status;
	if ( collective == 0 || hosts == 0 || degree < 2u || degree > SPARK_DEVICE_COLLECTIVE_MAX_RANKS || rank >= degree || base_port == 0u )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t i = 0u; i < degree; i++ ) if ( hosts[i] == 0 || hosts[i][0] == '\0' ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (ctx = (Tb5Context *)calloc(1u, sizeof(*ctx))) == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	ctx->degree = degree; ctx->rank = rank; ctx->abort_pipe[0] = ctx->abort_pipe[1] = -1;
	atomic_init(&ctx->aborted, 0u);
	for ( uint32_t i = 0u; i < SPARK_DEVICE_COLLECTIVE_MAX_RANKS; i++ ) ctx->fds[i] = -1;
	if ( pipe(ctx->abort_pipe) != 0 ) { free(ctx); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	(void)Tb5SetNonBlock(ctx->abort_pipe[0], 1u); (void)Tb5SetNonBlock(ctx->abort_pipe[1], 1u);
	Tb5ParseEnvTopology(ctx, hosts);
	if ( ctx->force_tcp == 0u ) Tb5ProbeVerbs(&ctx->verbs);
	if ( (status = Tb5ConnectMesh(ctx, base_port)) != SPARK_STATUS_OK ) {
		collective->context = ctx; SparkDeviceCollectiveTb5Destroy(collective); return(status);
	}
	*collective = (SparkDeviceCollective){ .context = ctx, .degree = degree, .exchange = Tb5Exchange, .abort = Tb5Abort };
	return(SPARK_STATUS_OK);
}
void SparkDeviceCollectiveTb5Destroy(SparkDeviceCollective *collective)
{
	Tb5Context *ctx;
	if ( collective == 0 || collective->context == 0 ) return;
	ctx = (Tb5Context *)collective->context;
	for ( uint32_t i = 0u; i < SPARK_DEVICE_COLLECTIVE_MAX_RANKS; i++ ) {
		Tb5DestroyRdmaPeer(&ctx->verbs, &ctx->rdma[i]);
		if ( ctx->fds[i] >= 0 ) (void)close(ctx->fds[i]);
	}
	if ( ctx->abort_pipe[0] >= 0 ) (void)close(ctx->abort_pipe[0]);
	if ( ctx->abort_pipe[1] >= 0 ) (void)close(ctx->abort_pipe[1]);
	if ( ctx->stage_in.handle != 0u ) (void)SparkDeviceFree(&ctx->stage_in);
	if ( ctx->stage_out.handle != 0u ) (void)SparkDeviceFree(&ctx->stage_out);
	free(ctx->relay_u); free(ctx->relay_v);
	if ( ctx->verbs.handle != 0 ) (void)dlclose(ctx->verbs.handle);
	free(ctx); memset(collective, 0, sizeof(*collective));
}

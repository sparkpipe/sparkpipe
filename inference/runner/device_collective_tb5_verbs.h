#ifndef SPARKPIPE_DEVICE_COLLECTIVE_TB5_VERBS_H
#define SPARKPIPE_DEVICE_COLLECTIVE_TB5_VERBS_H

#include <dlfcn.h>
#include "inference/runner/device_collective_auth.h"
#include "sparkpipe/spark_error_site.h"

#define TB5_CONNECT_RETRIES 200u
#define TB5_RETRY_USEC 10000u
#define TB5_SOCK_BUF_BYTES (8 << 20)
#define TB5_POLL_TIMEOUT_MS 300000
#define TB5_RDMA_PING_MS UINT64_C(1000)
#define TB5_RDMA_SLOT (1u << 18)
#define TB5_RDMA_DEPTH 4u
#define TB5_RDMA_RQ_SLOTS (2u * TB5_RDMA_DEPTH)
#define TB5_RDMA_RECV_TAG UINT64_C(0x10000)
#define TB5_RDMA_MAGIC UINT32_C(0x54423552)
#define TB5_IBV_QPT_RC 2
#define TB5_POOL_SLOTS 32u
#define TB5_JSON_CAP 65536u

typedef union Tb5IbvGid {
	uint8_t raw[16];
	uint64_t u64[2];
} Tb5IbvGid;

typedef union Tb5IbvSge {
	uint64_t raw_words[2];
	struct {
		uint64_t addr;
		uint32_t length;
		uint32_t lkey;
	} v;
} Tb5IbvSge;

typedef struct Tb5IbvSendWr {
	uint64_t wr_id;
	struct Tb5IbvSendWr *next;
	Tb5IbvSge *sg_list;
	int32_t num_sge;
	int32_t opcode;
	uint32_t send_flags;
	uint32_t imm;
	uint64_t pad[11];
} Tb5IbvSendWr;

typedef struct Tb5IbvRecvWr {
	uint64_t wr_id;
	struct Tb5IbvRecvWr *next;
	Tb5IbvSge *sg_list;
	int32_t num_sge;
} Tb5IbvRecvWr;

typedef struct Tb5IbvWc {
	uint64_t wr_id;
	int32_t status;
	int32_t opcode;
	uint32_t vendor_err;
	uint32_t byte_len;
	uint32_t imm_data;
	uint32_t qp_num;
	uint32_t src_qp;
	uint32_t wc_flags;
	uint16_t pkey_index;
	uint16_t slid;
	uint8_t sl;
	uint8_t dlid_path_bits;
} Tb5IbvWc;

typedef struct Tb5StubWc {
	uint64_t wr_id;
	int32_t status;
	int32_t opcode;
	uint32_t wc_flags;
	uint32_t vendor_err;
	uint32_t imm_data;
	uint32_t qp_num;
} Tb5StubWc;

typedef uint32_t Tb5IbvQpCap[5];

typedef struct Tb5IbvQpInitAttr {
	void *qp_context;
	void *send_cq;
	void *recv_cq;
	void *srq;
	Tb5IbvQpCap cap;
	int32_t qp_type;
	int32_t sq_sig_all;
} Tb5IbvQpInitAttr;

typedef struct Tb5StubQpInitAttr {
	void *send_cq;
	void *recv_cq;
	int32_t qp_type;
	Tb5IbvQpCap cap;
} Tb5StubQpInitAttr;

typedef struct Tb5IbvGrh {
	Tb5IbvGid dgid;
	uint32_t flow_label;
	uint8_t sgid_index;
	uint8_t hop_limit;
	uint8_t traffic_class;
} Tb5IbvGrh;

typedef struct Tb5IbvAhAttr {
	Tb5IbvGrh grh;
	uint16_t dlid;
	uint8_t sl;
	uint8_t src_path_bits;
	uint8_t static_rate;
	uint8_t is_global;
	uint8_t port_num;
} Tb5IbvAhAttr;

typedef struct Tb5IbvQpAttr {
	int32_t qp_state;
	int32_t cur_qp_state;
	int32_t path_mtu;
	int32_t path_mig_state;
	uint32_t qkey;
	uint32_t rq_psn;
	uint32_t sq_psn;
	uint32_t dest_qp_num;
	uint32_t qp_access_flags;
	Tb5IbvQpCap cap;
	Tb5IbvAhAttr ah_attr;
	Tb5IbvAhAttr alt_ah_attr;
	uint16_t pkey_index;
	uint16_t alt_pkey_index;
	uint8_t en_sqd_async_notify;
	uint8_t sq_draining;
	uint8_t max_rd_atomic;
	uint8_t max_dest_rd_atomic;
	uint8_t min_rnr_timer;
	uint8_t port_num;
	uint8_t timeout;
	uint8_t retry_cnt;
	uint8_t rnr_retry;
	uint8_t alt_port_num;
	uint8_t alt_timeout;
	uint32_t rate_limit;
} Tb5IbvQpAttr;

typedef struct Tb5StubAhAttr {
	Tb5IbvGrh grh;
	uint16_t dlid;
	uint8_t sl;
	uint8_t src_path_bits;
	uint8_t port_num;
	uint8_t is_global;
} Tb5StubAhAttr;

typedef struct Tb5StubQpAttr {
	int32_t qp_state;
	int32_t path_mtu;
	uint32_t dest_qp_num;
	uint32_t rq_psn;
	uint32_t sq_psn;
	uint32_t max_dest_rd_atomic;
	uint32_t max_rd_atomic;
	uint32_t min_rnr_timer;
	uint32_t pkey_index;
	uint32_t port_num;
	uint32_t qp_access_flags;
	uint32_t timeout;
	uint32_t retry_cnt;
	uint32_t rnr_retry;
	Tb5StubAhAttr ah_attr;
} Tb5StubQpAttr;

typedef struct Tb5IbvPortAttr {
	int32_t state;
	int32_t max_mtu;
	int32_t active_mtu;
	int32_t gid_tbl_len;
	uint32_t port_cap_flags;
	uint32_t max_msg_sz;
	uint32_t bad_pkey_cntr;
	uint32_t qkey_viol_cntr;
	uint16_t pkey_tbl_len;
	uint16_t lid;
	uint16_t sm_lid;
	uint8_t lmc;
	uint8_t max_vl_num;
	uint8_t sm_sl;
	uint8_t subnet_timeout;
	uint8_t init_type_reply;
	uint8_t active_width;
	uint8_t active_speed;
	uint8_t phys_state;
	uint8_t link_layer;
	uint8_t flags;
	uint16_t port_cap_flags2;
} Tb5IbvPortAttr;

typedef struct Tb5StubPortAttr {
	int32_t state;
	uint16_t lid;
	int32_t active_mtu;
} Tb5StubPortAttr;

typedef struct Tb5PortSummary {
	int32_t active_mtu;
	int32_t gid_len;
	uint32_t is_tb;
	uint16_t lid;
} Tb5PortSummary;

typedef struct Tb5IbvCtx {
	void *device;
	void *ops[32];
} Tb5IbvCtx;

typedef struct Tb5IbvCqHdr {
	Tb5IbvCtx *context;
} Tb5IbvCqHdr;

typedef struct Tb5IbvMr {
	void *context;
	void *pd;
	void *addr;
	size_t length;
	uint32_t handle;
	uint32_t lkey;
	uint32_t rkey;
} Tb5IbvMr;

typedef struct Tb5StubMr {
	void *addr;
	size_t length;
	uint32_t lkey;
	uint32_t rkey;
} Tb5StubMr;

typedef struct Tb5IbvQpHdr {
	Tb5IbvCtx *context;
	void *qp_context;
	void *pd;
	void *send_cq;
	void *recv_cq;
	void *srq;
	uint32_t handle;
	uint32_t qp_num;
} Tb5IbvQpHdr;

typedef struct Tb5RdmaWire {
	uint32_t magic;
	uint32_t qpn;
	uint32_t psn;
	uint16_t lid;
	uint8_t mtu;
	uint8_t ok;
	uint8_t gid[16];
} Tb5RdmaWire;

typedef struct Tb5VerbsApi {
	void *handle;
	void *fn[19];
	uint32_t ok;
	uint32_t stub_abi;
} Tb5VerbsApi;

#define TB5_FN(api, idx, type) ((type)(uintptr_t)(api)->fn[idx])

typedef struct Tb5RdmaPeer {
	void *ctx;
	void *pd;
	void *scq;
	void *rcq;
	void *qp;
	void *send_mr[TB5_RDMA_DEPTH];
	void *recv_mr[TB5_RDMA_RQ_SLOTS];
	uint8_t *send_buf[TB5_RDMA_DEPTH];
	uint8_t *recv_buf[TB5_RDMA_RQ_SLOTS];
	uint32_t send_lkey[TB5_RDMA_DEPTH];
	uint32_t recv_lkey[TB5_RDMA_RQ_SLOTS];
	uint32_t recv_bytes[TB5_RDMA_RQ_SLOTS];
	uint32_t active;
	uint32_t slot;
	uint32_t cq_slot;
	uint32_t qp_type;
	uint32_t is_tb;
	uint32_t stub_abi;
	uint8_t sgid_idx;
} Tb5RdmaPeer;

typedef struct Tb5PeerTransfer {
	const uint8_t *send_a;
	const uint8_t *send_b;
	uint64_t send_a_len;
	uint64_t send_b_len;
	uint64_t sent;
	uint8_t *recv_a;
	uint8_t *recv_b;
	uint64_t recv_a_len;
	uint64_t recv_b_len;
	uint64_t recvd;
} Tb5PeerTransfer;

typedef struct Tb5Context {
	_Atomic uint32_t in_use;
	_Atomic uint32_t aborted;
	uint32_t degree;
	uint32_t rank;
	uint32_t missing_u;
	uint32_t missing_v;
	uint32_t relay_count;
	uint32_t rdma_active;
	uint32_t rdma_quad;
	uint32_t force_tcp;
	uint32_t local_ip_count;
	uint32_t relays[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	int32_t relay_index;
	int32_t fds[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	int32_t abort_pipe[2];
	char peer_ips[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][64];
	char fallback_ips[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][64];
	char local_ips[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][64];
	char rdma_devs[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][32];
	Tb5VerbsApi verbs;
	Tb5RdmaPeer rdma[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	SparkDeviceBuffer stage_in;
	SparkDeviceBuffer stage_out;
	SparkDeviceBuffer relay_u;
	SparkDeviceBuffer relay_v;
	char json_scratch[TB5_JSON_CAP];
} Tb5Context;

static inline uint64_t tb5_now_ms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * UINT64_C(1000) + (uint64_t)ts.tv_nsec / UINT64_C(1000000);
}

static inline void tb5_copy_str(char *dst, size_t cap, const char *src)
{
	size_t n = strlen(src);
	if (n >= cap) {
		n = cap - 1u;
	}
	memcpy(dst, src, n);
	dst[n] = '\0';
}

static inline uint32_t tb5_is_missing_edge(const Tb5Context *ctx, uint32_t a, uint32_t b)
{
	if (ctx->missing_u == UINT32_MAX || ctx->missing_v == UINT32_MAX) {
		return 0u;
	}
	if (a == ctx->missing_u && b == ctx->missing_v) {
		return 1u;
	}
	return (a == ctx->missing_v && b == ctx->missing_u) ? 1u : 0u;
}

static inline uint32_t tb5_load_verbs_handle(Tb5VerbsApi *api, void *h)
{
	static const char *const syms[19] = {
		"ibv_get_device_list", "ibv_free_device_list", "ibv_get_device_name",
		"ibv_open_device", "ibv_close_device", "ibv_alloc_pd", "ibv_dealloc_pd",
		"ibv_reg_mr", "ibv_dereg_mr", "ibv_create_cq", "ibv_destroy_cq",
		"ibv_create_qp", "ibv_modify_qp", "ibv_destroy_qp", "ibv_query_port",
		"ibv_query_gid", "ibv_post_send", "ibv_post_recv", "ibv_poll_cq"
	};
	for (uint32_t k = 0u; k < 19u; k++) {
		api->fn[k] = dlsym(h, syms[k]);
		if (k < 16u && api->fn[k] == 0) {
			return 0u;
		}
	}
	api->stub_abi = (dlsym(h, "spark_stub_ibv_reset") != 0 || dlsym(h, "spark_stub_abi") != 0) ? 1u : 0u;
	if (api->stub_abi != 0u && (api->fn[16] == 0 || api->fn[17] == 0 || api->fn[18] == 0)) {
		return 0u;
	}
	api->handle = h;
	api->ok = 1u;
	return 1u;
}

static inline void tb5_probe_verbs(Tb5VerbsApi *api)
{
	const char *const libs[5] = {
		getenv("SPARK_TB5_VERBS_LIB"),
		"librdma.dylib",
		"/usr/lib/librdma.dylib",
		"libibverbs.dylib",
		"libibverbs.so.1"
	};
	for (uint32_t idx = 0u; idx < 5u; idx++) {
		if (libs[idx] == 0 || libs[idx][0] == '\0') {
			continue;
		}
		void *h = dlopen(libs[idx], RTLD_LAZY | RTLD_LOCAL);
		if (h != 0 && tb5_load_verbs_handle(api, h) != 0u) {
			return;
		}
		if (h != 0) {
			(void)dlclose(h);
			memset(api, 0, sizeof(*api));
		}
	}
}

static inline int32_t tb5_call_qp_post(
	const Tb5VerbsApi *a, const Tb5RdmaPeer *rp, uint32_t fn_idx, void *wr, void *bad)
{
	void *fn = a->fn[fn_idx];
	if (fn == 0) {
		if (rp->stub_abi != 0u) {
			return -1;
		}
		fn = ((const Tb5IbvQpHdr *)rp->qp)->context->ops[fn_idx + 9u];
	}
	return ((int32_t (*)(void *, void *, void *))(uintptr_t)fn)(rp->qp, wr, bad);
}

static inline int32_t tb5_call_poll_cq(
	const Tb5VerbsApi *a, const Tb5RdmaPeer *rp, void *cq, int32_t num, Tb5IbvWc *wc)
{
	void *fn = a->fn[18];
	if (fn == 0) {
		if (rp->stub_abi != 0u) {
			return -1;
		}
		fn = ((const Tb5IbvCqHdr *)cq)->context->ops[11];
	}
	if (rp->stub_abi != 0u) {
		Tb5StubWc swc[TB5_RDMA_DEPTH];
		int32_t lim = num > (int32_t)TB5_RDMA_DEPTH ? (int32_t)TB5_RDMA_DEPTH : num;
		int32_t n = ((int32_t (*)(void *, int32_t, Tb5StubWc *))(uintptr_t)fn)(cq, lim, swc);
		for (int32_t i = 0; i < n; i++) {
			memset(&wc[i], 0, sizeof(wc[i]));
			wc[i].wr_id = swc[i].wr_id;
			wc[i].status = swc[i].status;
			wc[i].opcode = swc[i].opcode;
			wc[i].byte_len = TB5_RDMA_SLOT;
		}
		return n;
	}
	return ((int32_t (*)(void *, int32_t, Tb5IbvWc *))(uintptr_t)fn)(cq, num, wc);
}

static inline void tb5_free_mr_array(const Tb5VerbsApi *api, void **mrs, uint8_t **bufs, uint32_t count)
{
	for (uint32_t i = 0u; i < count; i++) {
		if (api->ok != 0u && mrs[i] != 0) {
			(void)TB5_FN(api, 8, int32_t (*)(void *))(mrs[i]);
		}
		free(bufs[i]);
	}
}

static inline void tb5_destroy_obj(const Tb5VerbsApi *api, uint32_t fn_idx, void *obj)
{
	if (api->ok != 0u && obj != 0) {
		(void)TB5_FN(api, fn_idx, int32_t (*)(void *))(obj);
	}
}

static inline void tb5_free_rdma_peer(const Tb5VerbsApi *api, Tb5RdmaPeer *rp)
{
	tb5_free_mr_array(api, rp->send_mr, rp->send_buf, TB5_RDMA_DEPTH);
	tb5_free_mr_array(api, rp->recv_mr, rp->recv_buf, TB5_RDMA_RQ_SLOTS);
	tb5_destroy_obj(api, 13u, rp->qp);
	tb5_destroy_obj(api, 10u, rp->scq);
	tb5_destroy_obj(api, 10u, rp->rcq);
	tb5_destroy_obj(api, 6u, rp->pd);
	tb5_destroy_obj(api, 4u, rp->ctx);
	memset(rp, 0, sizeof(*rp));
}

static inline int32_t tb5_post_recv(const Tb5VerbsApi *a, Tb5RdmaPeer *rp, uint32_t slot)
{
	Tb5IbvSge rs = {.v = {(uint64_t)(uintptr_t)rp->recv_buf[slot], TB5_RDMA_SLOT, rp->recv_lkey[slot]}};
	Tb5IbvRecvWr rwr = {TB5_RDMA_RECV_TAG | slot, 0, &rs, 1};
	Tb5IbvRecvWr *bad = 0;
	return tb5_call_qp_post(a, rp, 17u, &rwr, &bad);
}

static inline int32_t tb5_post_send_slot(const Tb5VerbsApi *a, Tb5RdmaPeer *rp, uint32_t slot, uint32_t len)
{
	if (slot >= TB5_RDMA_DEPTH || len == 0u || len > TB5_RDMA_SLOT) {
		return -1;
	}
	Tb5IbvSge ss = {.v = {(uint64_t)(uintptr_t)rp->send_buf[slot], len, rp->send_lkey[slot]}};
	Tb5IbvSendWr swr = {slot, 0, &ss, 1, 2, 2u, 0u, {0}};
	Tb5IbvSendWr *bad = 0;
	return tb5_call_qp_post(a, rp, 16u, &swr, &bad);
}

static inline uint32_t tb5_extract_mr_lkey(Tb5RdmaPeer *rp, const void *mr, const void *buf)
{
	const void *w0 = 0;
	size_t w1 = 0u;
	memcpy(&w0, mr, sizeof(w0));
	memcpy(&w1, (const uint8_t *)mr + sizeof(w0), sizeof(w1));
	if (w0 == buf && w1 == (size_t)TB5_RDMA_SLOT) {
		rp->stub_abi = 1u;
	}
	if (rp->stub_abi != 0u) {
		return ((const Tb5StubMr *)mr)->lkey;
	}
	return ((const Tb5IbvMr *)mr)->lkey;
}

static inline uint32_t tb5_read_qp_num(const Tb5RdmaPeer *rp, const void *qp)
{
	uint32_t qpn = 0u;
	if (rp->stub_abi != 0u) {
		memcpy(&qpn, qp, sizeof(qpn));
		return qpn;
	}
	return ((const Tb5IbvQpHdr *)qp)->qp_num;
}

static inline int32_t tb5_alloc_one_mr(
	const Tb5VerbsApi *a, Tb5RdmaPeer *rp, uint8_t **buf_out, void **mr_out, uint32_t *lkey_out)
{
	void *p = 0;
	void *mr;
	if (posix_memalign(&p, 16384u, TB5_RDMA_SLOT) != 0 || p == 0) {
		return 0;
	}
	memset(p, 0, TB5_RDMA_SLOT);
	*buf_out = (uint8_t *)p;
	mr = TB5_FN(a, 7, void *(*)(void *, void *, size_t, int32_t))(rp->pd, p, TB5_RDMA_SLOT, 7);
	if (mr == 0) {
		return 0;
	}
	*mr_out = mr;
	*lkey_out = tb5_extract_mr_lkey(rp, mr, p);
	return 1;
}

static inline int32_t tb5_alloc_rdma_slots(const Tb5VerbsApi *a, Tb5RdmaPeer *rp)
{
	rp->stub_abi = a->stub_abi;
	for (uint32_t c = 0u; c < TB5_RDMA_DEPTH; c++) {
		if (tb5_alloc_one_mr(a, rp, &rp->send_buf[c], &rp->send_mr[c], &rp->send_lkey[c]) == 0) {
			return 0;
		}
	}
	for (uint32_t s = 0u; s < TB5_RDMA_RQ_SLOTS; s++) {
		if (tb5_alloc_one_mr(a, rp, &rp->recv_buf[s], &rp->recv_mr[s], &rp->recv_lkey[s]) == 0) {
			return 0;
		}
	}
	return 1;
}

static inline void tb5_select_gid(
	const Tb5VerbsApi *a, Tb5RdmaPeer *rp, int32_t tbl_len, Tb5IbvGid *out_gid)
{
	const char *sg_env = getenv("SPARK_TB5_SGID_INDEX");
	int32_t limit = (tbl_len > 0 && tbl_len < 16) ? tbl_len : 8;
	typedef int32_t (*QueryGidFn)(void *, uint8_t, int32_t, Tb5IbvGid *);
	QueryGidFn qgid = TB5_FN(a, 15, QueryGidFn);
	rp->sgid_idx = rp->is_tb != 0u ? 1u : 0u;
	memset(out_gid, 0, sizeof(*out_gid));
	(void)qgid(rp->ctx, 1u, 0, out_gid);
	for (int32_t g = 0; g < limit; g++) {
		Tb5IbvGid cand = {{0}};
		static const uint8_t v4_map[12] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0xffu, 0xffu};
		if (qgid(rp->ctx, 1u, g, &cand) == 0 && memcmp(cand.raw, v4_map, sizeof(v4_map)) == 0) {
			*out_gid = cand;
			rp->sgid_idx = (uint8_t)g;
			break;
		}
	}
	if (sg_env != 0 && sg_env[0] != '\0') {
		rp->sgid_idx = (uint8_t)atoi(sg_env);
	}
}

static inline void *tb5_open_matched_dev(const Tb5VerbsApi *a, const char *want_dev)
{
	int32_t num_devs = 0;
	void **list = TB5_FN(a, 0, void **(*)(int32_t *))(&num_devs);
	void *chosen = 0, *ctx = 0;
	for (int32_t i = 0; list != 0 && i < num_devs; i++) {
		const char *nm = TB5_FN(a, 2, const char *(*)(void *))(list[i]);
		if (nm != 0 && want_dev[0] != '\0' && strcmp(nm, want_dev) == 0) {
			chosen = list[i];
			break;
		}
		if (chosen == 0) {
			chosen = list[i];
		}
	}
	if (chosen != 0) {
		ctx = TB5_FN(a, 3, void *(*)(void *))(chosen);
	}
	if (list != 0) {
		TB5_FN(a, 1, void (*)(void **))(list);
	}
	return ctx;
}

static inline void *tb5_create_rc_qp(const Tb5VerbsApi *a, Tb5RdmaPeer *rp)
{
	if (rp->stub_abi != 0u) {
		Tb5StubQpInitAttr sqia = {rp->scq, rp->rcq, TB5_IBV_QPT_RC, {32u, 32u, 1u, 1u, 0u}};
		return TB5_FN(a, 11, void *(*)(void *, Tb5StubQpInitAttr *))(rp->pd, &sqia);
	}
	Tb5IbvQpInitAttr qia = {
		.qp_context = rp->ctx, .send_cq = rp->scq, .recv_cq = rp->rcq,
		.cap = {32u, 32u, 1u, 1u, 0u}, .qp_type = TB5_IBV_QPT_RC
	};
	return TB5_FN(a, 11, void *(*)(void *, Tb5IbvQpInitAttr *))(rp->pd, &qia);
}

static inline int32_t tb5_query_port_info(const Tb5VerbsApi *a, const Tb5RdmaPeer *rp, Tb5PortSummary *out)
{
	if (rp->stub_abi != 0u) {
		Tb5StubPortAttr spa = {0, 0u, 0};
		if (TB5_FN(a, 14, int32_t (*)(void *, uint8_t, Tb5StubPortAttr *))(rp->ctx, 1u, &spa) != 0) {
			return -1;
		}
		out->lid = spa.lid;
		out->active_mtu = spa.active_mtu > 0 ? spa.active_mtu : 5;
		out->gid_len = 8;
		out->is_tb = 0u;
		return 0;
	}
	Tb5IbvPortAttr pa = {0};
	if (TB5_FN(a, 14, int32_t (*)(void *, uint8_t, Tb5IbvPortAttr *))(rp->ctx, 1u, &pa) != 0) {
		return -1;
	}
	out->lid = pa.lid;
	out->active_mtu = pa.active_mtu > 0 ? pa.active_mtu : 5;
	out->gid_len = pa.gid_tbl_len;
	out->is_tb = pa.link_layer == 100u ? 1u : 0u;
	return 0;
}

static inline int32_t tb5_init_peer_verbs(Tb5Context *ctx, uint32_t peer, uint32_t psn, Tb5RdmaWire *loc)
{
	const Tb5VerbsApi *a = &ctx->verbs;
	Tb5RdmaPeer *rp = &ctx->rdma[peer];
	Tb5PortSummary ps = {5, 8, 0u, 0u};
	Tb5IbvGid gid = {{0}};
	const char *mtu_env = getenv("SPARK_TB5_MTU");
	rp->ctx = tb5_open_matched_dev(a, ctx->rdma_devs[peer]);
	if (rp->ctx == 0) {
		return 0;
	}
	rp->pd = TB5_FN(a, 5, void *(*)(void *))(rp->ctx);
	rp->scq = TB5_FN(a, 9, void *(*)(void *, int32_t, void *, void *, int32_t))(rp->ctx, 64, 0, 0, 0);
	rp->rcq = TB5_FN(a, 9, void *(*)(void *, int32_t, void *, void *, int32_t))(rp->ctx, 64, 0, 0, 0);
	if (rp->pd == 0 || rp->scq == 0 || rp->rcq == 0 || tb5_alloc_rdma_slots(a, rp) == 0) {
		return 0;
	}
	rp->qp = tb5_create_rc_qp(a, rp);
	rp->qp_type = (uint32_t)TB5_IBV_QPT_RC;
	if (rp->qp == 0 || tb5_query_port_info(a, rp, &ps) != 0) {
		return 0;
	}
	rp->is_tb = ps.is_tb;
	tb5_select_gid(a, rp, ps.gid_len, &gid);
	int32_t env_m = mtu_env != 0 ? atoi(mtu_env) : 0;
	int32_t mtu = (env_m >= 1 && env_m <= 5) ? env_m : ps.active_mtu;
	*loc = (Tb5RdmaWire){
		.magic = htonl(TB5_RDMA_MAGIC),
		.qpn = htonl(tb5_read_qp_num(rp, rp->qp)),
		.psn = htonl(psn),
		.lid = htons(ps.lid),
		.mtu = (uint8_t)mtu,
		.ok = 1u
	};
	memcpy(loc->gid, gid.raw, sizeof(loc->gid));
	return 1;
}

static inline int32_t tb5_transition_stub_qp(
	const Tb5VerbsApi *a, Tb5RdmaPeer *rp, int32_t pmtu, const Tb5RdmaWire *rem, uint32_t psn)
{
	typedef int32_t (*ModStubFn)(void *, Tb5StubQpAttr *, int32_t);
	ModStubFn mod = TB5_FN(a, 12, ModStubFn);
	Tb5StubQpAttr sqa;
	memset(&sqa, 0, sizeof(sqa));
	sqa.qp_state = 1;
	sqa.port_num = 1u;
	sqa.qp_access_flags = 7u;
	if (mod(rp->qp, &sqa, 15) != 0) {
		return -1;
	}
	memset(&sqa, 0, sizeof(sqa));
	sqa.qp_state = 2;
	sqa.path_mtu = pmtu;
	sqa.dest_qp_num = ntohl(rem->qpn);
	sqa.rq_psn = ntohl(rem->psn);
	sqa.max_dest_rd_atomic = 1u;
	sqa.min_rnr_timer = 12u;
	sqa.ah_attr.is_global = 1u;
	sqa.ah_attr.dlid = ntohs(rem->lid);
	sqa.ah_attr.port_num = 1u;
	sqa.ah_attr.grh.sgid_index = rp->sgid_idx;
	sqa.ah_attr.grh.hop_limit = 1u;
	memcpy(sqa.ah_attr.grh.dgid.raw, rem->gid, sizeof(rem->gid));
	if (mod(rp->qp, &sqa, 1009) != 0) {
		return -2;
	}
	memset(&sqa, 0, sizeof(sqa));
	sqa.qp_state = 3;
	sqa.timeout = 14u;
	sqa.retry_cnt = 7u;
	sqa.rnr_retry = 7u;
	sqa.sq_psn = psn;
	sqa.max_rd_atomic = 1u;
	return mod(rp->qp, &sqa, 31745) == 0 ? 0 : -3;
}

static inline int32_t tb5_transition_rc_qp(
	const Tb5VerbsApi *a, Tb5RdmaPeer *rp, const Tb5RdmaWire *loc, const Tb5RdmaWire *rem, uint32_t psn)
{
	int32_t pmtu = rem->mtu < loc->mtu ? (int32_t)rem->mtu : (int32_t)loc->mtu;
	if (rp->stub_abi != 0u) {
		return tb5_transition_stub_qp(a, rp, pmtu, rem, psn);
	}
	typedef int32_t (*ModRealFn)(void *, Tb5IbvQpAttr *, int32_t);
	ModRealFn mod = TB5_FN(a, 12, ModRealFn);
	Tb5IbvQpAttr qa = {.qp_state = 1, .qp_access_flags = 7u, .port_num = 1u};
	if (mod(rp->qp, &qa, 0x39) != 0) {
		return -1;
	}
	Tb5IbvGrh grh = {.sgid_index = rp->sgid_idx, .hop_limit = 1u};
	memcpy(grh.dgid.raw, rem->gid, sizeof(rem->gid));
	qa = (Tb5IbvQpAttr){
		.qp_state = 2, .path_mtu = pmtu, .dest_qp_num = ntohl(rem->qpn),
		.rq_psn = ntohl(rem->psn), .max_dest_rd_atomic = 1u, .min_rnr_timer = 12u,
		.ah_attr = {.is_global = 1u, .dlid = ntohs(rem->lid), .port_num = 1u, .grh = grh}
	};
	if (mod(rp->qp, &qa, 0x129181) != 0) {
		return -2;
	}
	qa = (Tb5IbvQpAttr){
		.qp_state = 3, .timeout = 14u, .retry_cnt = 7u, .rnr_retry = 7u,
		.sq_psn = psn, .max_rd_atomic = 1u
	};
	return mod(rp->qp, &qa, 0x12e01) == 0 ? 0 : -3;
}

static inline SparkStatus tb5_poll_send_cq(
	const Tb5VerbsApi *a, Tb5RdmaPeer *rp, uint32_t max_s, uint32_t *sd)
{
	Tb5IbvWc wcs[TB5_RDMA_DEPTH];
	if (*sd >= max_s) {
		return SPARK_STATUS_OK;
	}
	uint32_t want = max_s - *sd < TB5_RDMA_DEPTH ? max_s - *sd : TB5_RDMA_DEPTH;
	int32_t n = tb5_call_poll_cq(a, rp, rp->scq, (int32_t)want, wcs);
	if (n < 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	for (int32_t i = 0; i < n; i++) {
		if (wcs[i].status != 0) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		(*sd)++;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus tb5_poll_recv_cq(
	const Tb5VerbsApi *a, Tb5RdmaPeer *rp, uint32_t max_r, uint32_t *rd)
{
	Tb5IbvWc wcs[TB5_RDMA_DEPTH];
	if (*rd >= max_r) {
		return SPARK_STATUS_OK;
	}
	uint32_t want = max_r - *rd < TB5_RDMA_DEPTH ? max_r - *rd : TB5_RDMA_DEPTH;
	int32_t n = tb5_call_poll_cq(a, rp, rp->rcq, (int32_t)want, wcs);
	if (n < 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	for (int32_t i = 0; i < n; i++) {
		uint32_t exp_slot = rp->cq_slot % TB5_RDMA_RQ_SLOTS;
		if (wcs[i].status != 0 || wcs[i].wr_id != (TB5_RDMA_RECV_TAG | exp_slot)) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		rp->recv_bytes[exp_slot] = wcs[i].byte_len;
		rp->cq_slot = (rp->cq_slot + 1u) % TB5_RDMA_RQ_SLOTS;
		(*rd)++;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus tb5_poll_peer_cq(
	const Tb5VerbsApi *a, Tb5RdmaPeer *rp, const uint32_t max_sr[2], uint32_t *sd, uint32_t *rd)
{
	SparkStatus st = tb5_poll_send_cq(a, rp, max_sr[0], sd);
	return st == SPARK_STATUS_OK ? tb5_poll_recv_cq(a, rp, max_sr[1], rd) : st;
}

static inline int32_t tb5_verify_rdma_ping(const Tb5VerbsApi *a, Tb5RdmaPeer *rp)
{
	uint32_t sd = 0u, rd = 0u, magic = htonl(TB5_RDMA_MAGIC);
	const uint32_t one_sr[2] = {1u, 1u};
	const uint64_t deadline = tb5_now_ms() + TB5_RDMA_PING_MS;
	rp->slot = 0u;
	rp->cq_slot = 0u;
	memcpy(rp->send_buf[0], &magic, sizeof(magic));
	if (tb5_post_send_slot(a, rp, 0u, (uint32_t)sizeof(magic)) != 0) {
		return 0;
	}
	while ((sd < 1u || rd < 1u) && tb5_now_ms() < deadline) {
		if (tb5_poll_peer_cq(a, rp, one_sr, &sd, &rd) != SPARK_STATUS_OK) {
			return 0;
		}
	}
	if (sd < 1u || rd < 1u || (rp->stub_abi == 0u && rp->recv_bytes[0] != (uint32_t)sizeof(magic))) {
		return 0;
	}
	if (memcmp(rp->recv_buf[0], &magic, sizeof(magic)) != 0 || tb5_post_recv(a, rp, 0u) != 0) {
		return 0;
	}
	rp->slot = 1u;
	rp->cq_slot = 1u;
	return 1;
}

#endif

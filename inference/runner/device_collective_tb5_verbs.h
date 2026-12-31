#ifndef SPARKPIPE_DEVICE_COLLECTIVE_TB5_VERBS_H
#define SPARKPIPE_DEVICE_COLLECTIVE_TB5_VERBS_H

#include <dlfcn.h>
#include "inference/runner/device_collective_auth.h"

#define TB5_CONNECT_RETRIES 200u
#define TB5_RETRY_USEC 10000u
#define TB5_POLL_TIMEOUT_MS 300000
#define TB5_RDMA_PING_MS 1000ULL
#define TB5_RDMA_SLOT (1u << 18)
#define TB5_RDMA_DEPTH 4u
#define TB5_RDMA_RQ_SLOTS (2u * TB5_RDMA_DEPTH)
#define TB5_RDMA_RECV_TAG UINT64_C(0x10000)
#define TB5_RDMA_MAGIC UINT32_C(0x54423552)
#define TB5_IBV_QPT_RC 2
#define TB5_POOL_SLOTS 32u
#define TB5_JSON_CAP 65536u

typedef struct {
	uint8_t raw[16];
} Tb5IbvGid;

typedef struct {
	uint64_t addr;
	uint32_t length, lkey;
} Tb5IbvSge;

typedef struct Tb5IbvSendWr {
	uint64_t wr_id;
	struct Tb5IbvSendWr *next;
	Tb5IbvSge *sg_list;
	int32_t num_sge, opcode;
	uint32_t send_flags, imm;
	uint64_t pad[11];
} Tb5IbvSendWr;

typedef struct Tb5IbvRecvWr {
	uint64_t wr_id;
	struct Tb5IbvRecvWr *next;
	Tb5IbvSge *sg_list;
	int32_t num_sge;
} Tb5IbvRecvWr;

typedef struct {
	uint64_t wr_id;
	int32_t status, opcode;
	uint32_t vendor_err, byte_len, imm_data, qp_num, src_qp, wc_flags;
	uint16_t pkey_index, slid;
	uint8_t sl, dlid_path_bits;
} Tb5IbvWc;

typedef uint32_t Tb5IbvQpCap[5];

typedef struct {
	void *qp_context, *send_cq, *recv_cq, *srq;
	Tb5IbvQpCap cap;
	int32_t qp_type, sq_sig_all;
} Tb5IbvQpInitAttr;

typedef struct {
	Tb5IbvGid dgid;
	uint32_t flow_label;
	uint8_t sgid_index, hop_limit, traffic_class;
} Tb5IbvGrh;

typedef struct {
	Tb5IbvGrh grh;
	uint16_t dlid;
	uint8_t sl, src_path_bits, static_rate, is_global, port_num;
} Tb5IbvAhAttr;

typedef struct {
	int32_t qp_state, cur_qp_state, path_mtu, path_mig_state;
	uint32_t qkey, rq_psn, sq_psn, dest_qp_num, qp_access_flags;
	Tb5IbvQpCap cap;
	Tb5IbvAhAttr ah_attr, alt_ah_attr;
	uint16_t pkey_index, alt_pkey_index;
	uint8_t en_sqd_async_notify, sq_draining, max_rd_atomic, max_dest_rd_atomic, min_rnr_timer, port_num, timeout,
	    retry_cnt, rnr_retry, alt_port_num, alt_timeout;
	uint32_t rate_limit;
} Tb5IbvQpAttr;

typedef struct {
	int32_t state, max_mtu, active_mtu, gid_tbl_len;
	uint32_t port_cap_flags, max_msg_sz, bad_pkey_cntr, qkey_viol_cntr;
	uint16_t pkey_tbl_len, lid, sm_lid;
	uint8_t lmc, max_vl_num, sm_sl, subnet_timeout, init_type_reply, active_width, active_speed, phys_state, link_layer,
	    flags;
	uint16_t port_cap_flags2;
} Tb5IbvPortAttr;

typedef struct {
	void *device, *ops[32];
} Tb5IbvCtx;

typedef struct {
	Tb5IbvCtx *context;
} Tb5IbvCqHdr;

typedef struct {
	void *context, *pd, *addr;
	size_t length;
	uint32_t handle, lkey, rkey;
} Tb5IbvMr;

typedef struct {
	Tb5IbvCtx *context;
	void *qp_context, *pd, *send_cq, *recv_cq, *srq;
	uint32_t handle, qp_num;
} Tb5IbvQpHdr;

typedef struct {
	uint32_t magic, qpn, psn;
	uint16_t lid;
	uint8_t mtu, ok, gid[16];
} Tb5RdmaWire;

typedef struct {
	void *handle, *fn[19];
	uint32_t ok;
} Tb5VerbsApi;

#define TB5_FN(api, idx, type) ((type)(uintptr_t)(api)->fn[idx])

typedef struct {
	void *ctx, *pd, *scq, *rcq, *qp;
	void *send_mr[TB5_RDMA_DEPTH], *recv_mr[TB5_RDMA_RQ_SLOTS];
	uint8_t *send_buf[TB5_RDMA_DEPTH], *recv_buf[TB5_RDMA_RQ_SLOTS];
	uint32_t send_lkey[TB5_RDMA_DEPTH], recv_lkey[TB5_RDMA_RQ_SLOTS], recv_bytes[TB5_RDMA_RQ_SLOTS], active, slot,
	    cq_slot, is_tb;
	uint8_t sgid_idx;
} Tb5RdmaPeer;

typedef DcSpanXfer Tb5PeerTransfer;

typedef struct {
	_Atomic uint32_t in_use, aborted;
	uint32_t degree, rank, missing_u, missing_v, relay_count, rdma_active, rdma_quad, force_tcp, local_ip_count,
	    relays[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	int32_t relay_index, fds[SPARK_DEVICE_COLLECTIVE_MAX_RANKS], abort_pipe[2];
	char peer_ips[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][64], fallback_ips[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][64],
	    local_ips[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][64], rdma_devs[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][32];
	Tb5VerbsApi verbs;
	Tb5RdmaPeer rdma[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	SparkDeviceBuffer stage_in, stage_out, relay_u, relay_v;
	char json_scratch[TB5_JSON_CAP];
} Tb5Context;

static inline void tb5_copy_str(char *dst, size_t cap, const char *src)
{
	size_t n = strlen(src);
	if (n >= cap)
		n = cap - 1u;
	memcpy(dst, src, n);
	dst[n] = '\0';
}

static inline uint32_t tb5_is_missing_edge(const Tb5Context *ctx, uint32_t a, uint32_t b)
{
	if (ctx->missing_u == UINT32_MAX || ctx->missing_v == UINT32_MAX)
		return 0u;
	return (a == ctx->missing_u && b == ctx->missing_v) || (a == ctx->missing_v && b == ctx->missing_u);
}

static inline void tb5_probe_verbs(Tb5VerbsApi *api)
{
    static const char *const syms[19] = {
        "ibv_get_device_list", "ibv_free_device_list", "ibv_get_device_name",
        "ibv_open_device", "ibv_close_device", "ibv_alloc_pd", "ibv_dealloc_pd",
        "ibv_reg_mr", "ibv_dereg_mr", "ibv_create_cq", "ibv_destroy_cq",
        "ibv_create_qp", "ibv_modify_qp", "ibv_destroy_qp", "ibv_query_port",
        "ibv_query_gid", "ibv_post_send", "ibv_post_recv", "ibv_poll_cq"};
    const char *const libs[5] = {getenv("SPARK_TB5_VERBS_LIB"), "librdma.dylib",
        "/usr/lib/librdma.dylib", "libibverbs.dylib", "libibverbs.so.1"};
    SP_FOR(i, 5u) {
        void *h = (libs[i] && *libs[i]) ? dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL) : 0;
        if (!h)
            continue;
        uint32_t ok = 1u;
        SP_FOR(k, 19u) {
            api->fn[k] = dlsym(h, syms[k]);
            if (k < 16u && !api->fn[k])
                ok = 0u;
        }
        if (ok) {
            api->handle = h;
            api->ok = 1u;
            return;
        }
        dlclose(h);
        memset(api, 0, sizeof *api);
    }
}

static inline int32_t tb5_call_qp_post(const Tb5VerbsApi *a, const Tb5RdmaPeer *rp,
	uint32_t fn_idx, void *wr, void *bad)
{
	void *fn = a->fn[fn_idx] ? a->fn[fn_idx] : ((const Tb5IbvQpHdr *)rp->qp)->context->ops[fn_idx + 9u];
	return ((int32_t (*)(void *, void *, void *))(uintptr_t)fn)(rp->qp, wr, bad);
}

static inline void tb5_free_rdma_peer(const Tb5VerbsApi *a, Tb5RdmaPeer *rp)
{
    void *objs[5] = {rp->qp, rp->scq, rp->rcq, rp->pd, rp->ctx};
    static const uint8_t fns[5] = {13u, 10u, 10u, 6u, 4u};
    SP_FOR(i, TB5_RDMA_RQ_SLOTS) {
        if (i < TB5_RDMA_DEPTH) {
            if (a->ok && rp->send_mr[i])
                TB5_FN(a, 8, int32_t (*)(void *))(rp->send_mr[i]);
            free(rp->send_buf[i]);
        }
        if (a->ok && rp->recv_mr[i])
            TB5_FN(a, 8, int32_t (*)(void *))(rp->recv_mr[i]);
        free(rp->recv_buf[i]);
    }
    SP_FOR(i, 5u)
        if (a->ok && objs[i])
            TB5_FN(a, fns[i], int32_t (*)(void *))(objs[i]);
    memset(rp, 0, sizeof *rp);
}

static inline int32_t tb5_post_recv(const Tb5VerbsApi *a, Tb5RdmaPeer *rp, uint32_t slot)
{
	Tb5IbvSge rs = {(uint64_t)(uintptr_t)rp->recv_buf[slot], TB5_RDMA_SLOT, rp->recv_lkey[slot]};
	Tb5IbvRecvWr rwr = {TB5_RDMA_RECV_TAG | slot, 0, &rs, 1}, *bad = 0;
	return tb5_call_qp_post(a, rp, 17u, &rwr, &bad);
}

static inline int32_t tb5_post_send_slot(const Tb5VerbsApi *a, Tb5RdmaPeer *rp, uint32_t slot, uint32_t len)
{
	if (slot >= TB5_RDMA_DEPTH || !len || len > TB5_RDMA_SLOT)
		return -1;
	Tb5IbvSge ss = {(uint64_t)(uintptr_t)rp->send_buf[slot], len, rp->send_lkey[slot]};
	Tb5IbvSendWr swr = {slot, 0, &ss, 1, 2, 2u, 0u, {0}}, *bad = 0;
	return tb5_call_qp_post(a, rp, 16u, &swr, &bad);
}

static inline int32_t tb5_alloc_one_mr(const Tb5VerbsApi *a, Tb5RdmaPeer *rp,
	uint8_t **bo, void **mo, uint32_t *ko)
{
	void *p = 0;
	if (posix_memalign(&p, 16384u, TB5_RDMA_SLOT) || !p)
		return 0;
	memset(p, 0, TB5_RDMA_SLOT);
	*bo = (uint8_t *)p;
	Tb5IbvMr *mr = TB5_FN(a, 7, Tb5IbvMr *(*)(void *, void *, size_t, int32_t))(rp->pd, p, TB5_RDMA_SLOT, 7);
	if (!mr)
		return 0;
	*mo = mr;
	*ko = mr->lkey;
	return 1;
}

static inline void tb5_select_gid(const Tb5VerbsApi *a, Tb5RdmaPeer *rp, int32_t tbl_len, Tb5IbvGid *out)
{
	static const uint8_t v4m[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xffu, 0xffu};
	const char *sg = getenv("SPARK_TB5_SGID_INDEX");
	int32_t lim = (tbl_len > 0 && tbl_len < 16) ? tbl_len : 8;
	typedef int32_t (*QGidFn)(void *, uint8_t, int32_t, Tb5IbvGid *);
	QGidFn qgid = TB5_FN(a, 15, QGidFn);
	rp->sgid_idx = rp->is_tb ? 1u : 0u;
	memset(out, 0, sizeof *out);
	qgid(rp->ctx, 1u, 0, out);
	for (int32_t g = 0; g < lim; g++) {
		Tb5IbvGid cand;
		if (!qgid(rp->ctx, 1u, g, &cand) && !memcmp(cand.raw, v4m, sizeof v4m)) {
			*out = cand;
			rp->sgid_idx = (uint8_t)g;
			break;
		}
	}
	if (sg && *sg)
		rp->sgid_idx = (uint8_t)atoi(sg);
}

static inline void *tb5_open_matched_dev(const Tb5VerbsApi *a, const char *want)
{
	int32_t n = 0;
	void **list = TB5_FN(a, 0, void **(*)(int32_t *))(&n), *pick = 0, *ctx = 0;
	for (int32_t i = 0; list && i < n; i++) {
		const char *nm = TB5_FN(a, 2, const char *(*)(void *))(list[i]);
		if (nm && *want && !strcmp(nm, want)) {
			pick = list[i];
			break;
		}
		if (!pick)
			pick = list[i];
	}
	if (pick)
		ctx = TB5_FN(a, 3, void *(*)(void *))(pick);
	if (list)
		TB5_FN(a, 1, void (*)(void **))(list);
	return ctx;
}

static inline void tb5_fill_wire(
    const Tb5RdmaPeer *rp, const Tb5IbvPortAttr *pa, const Tb5IbvGid *gid, uint32_t psn, Tb5RdmaWire *loc)
{
    const char *me = getenv("SPARK_TB5_MTU");
    int32_t em = me ? atoi(me) : 0, act = pa->active_mtu > 0 ? pa->active_mtu : 5;
    *loc = (Tb5RdmaWire){htonl(TB5_RDMA_MAGIC), htonl(((const Tb5IbvQpHdr *)rp->qp)->qp_num),
        htonl(psn), htons(pa->lid), (uint8_t)((em >= 1 && em <= 5) ? em : act), 1u, {0}};
    memcpy(loc->gid, gid->raw, sizeof loc->gid);
}

static inline int32_t tb5_init_peer_verbs(Tb5Context *ctx, uint32_t peer, uint32_t psn, Tb5RdmaWire *loc)
{
    const Tb5VerbsApi *a = &ctx->verbs;
    Tb5RdmaPeer *rp = &ctx->rdma[peer];
    Tb5IbvPortAttr pa = {0};
    Tb5IbvGid gid;
    rp->ctx = tb5_open_matched_dev(a, ctx->rdma_devs[peer]);
    if (!rp->ctx)
        return 0;
    rp->pd = TB5_FN(a, 5, void *(*)(void *))(rp->ctx);
    rp->scq = TB5_FN(a, 9, void *(*)(void *, int32_t, void *, void *, int32_t))(rp->ctx, 64, 0, 0, 0);
    rp->rcq = TB5_FN(a, 9, void *(*)(void *, int32_t, void *, void *, int32_t))(rp->ctx, 64, 0, 0, 0);
    if (!rp->pd || !rp->scq || !rp->rcq)
        return 0;
    SP_FOR(c, TB5_RDMA_RQ_SLOTS) {
        if (c < TB5_RDMA_DEPTH && !tb5_alloc_one_mr(a, rp, &rp->send_buf[c], &rp->send_mr[c], &rp->send_lkey[c]))
            return 0;
        if (!tb5_alloc_one_mr(a, rp, &rp->recv_buf[c], &rp->recv_mr[c], &rp->recv_lkey[c]))
            return 0;
    }
    Tb5IbvQpInitAttr qia = {rp->ctx, rp->scq, rp->rcq, 0, {32u, 32u, 1u, 1u, 0u}, TB5_IBV_QPT_RC, 0};
    rp->qp = TB5_FN(a, 11, void *(*)(void *, Tb5IbvQpInitAttr *))(rp->pd, &qia);
    if (!rp->qp || TB5_FN(a, 14, int32_t (*)(void *, uint8_t, Tb5IbvPortAttr *))(rp->ctx, 1u, &pa))
        return 0;
    rp->is_tb = pa.link_layer == 100u;
    tb5_select_gid(a, rp, pa.gid_tbl_len, &gid);
    tb5_fill_wire(rp, &pa, &gid, psn, loc);
    return 1;
}

static inline int32_t tb5_transition_rc_qp(const Tb5VerbsApi *a, Tb5RdmaPeer *rp,
	const Tb5RdmaWire *loc, const Tb5RdmaWire *rem, uint32_t psn)
{
	typedef int32_t (*ModFn)(void *, Tb5IbvQpAttr *, int32_t);
	ModFn mod = TB5_FN(a, 12, ModFn);
	int32_t pmtu = rem->mtu < loc->mtu ? (int32_t)rem->mtu : (int32_t)loc->mtu;
	Tb5IbvQpAttr qa = {.qp_state = 1, .qp_access_flags = 7u, .port_num = 1u};
	if (mod(rp->qp, &qa, 0x39))
		return -1;
	Tb5IbvGrh grh = {.sgid_index = rp->sgid_idx, .hop_limit = 1u};
	memcpy(grh.dgid.raw, rem->gid, sizeof grh.dgid.raw);
	qa = (Tb5IbvQpAttr){
		.qp_state = 2, .path_mtu = pmtu, .dest_qp_num = ntohl(rem->qpn),
		.rq_psn = ntohl(rem->psn), .max_dest_rd_atomic = 1u, .min_rnr_timer = 12u,
		.ah_attr = {.is_global = 1u, .dlid = ntohs(rem->lid), .port_num = 1u, .grh = grh}
	};
	if (mod(rp->qp, &qa, 0x129181))
		return -2;
	qa = (Tb5IbvQpAttr){
		.qp_state = 3, .timeout = 14u, .retry_cnt = 7u, .rnr_retry = 7u,
		.sq_psn = psn, .max_rd_atomic = 1u
	};
	return mod(rp->qp, &qa, 0x12e01) ? -3 : 0;
}

static inline SparkStatus tb5_poll_cq_side(const Tb5VerbsApi *a, Tb5RdmaPeer *rp,
	uint32_t is_r, uint32_t max_n, uint32_t *done)
{
	Tb5IbvWc wcs[TB5_RDMA_DEPTH];
	if (*done >= max_n)
		return SPARK_STATUS_OK;
	uint32_t w = max_n - *done < TB5_RDMA_DEPTH ? max_n - *done : TB5_RDMA_DEPTH;
	void *cq = is_r ? rp->rcq : rp->scq;
	void *pfn = a->fn[18] ? a->fn[18] : ((const Tb5IbvCqHdr *)cq)->context->ops[11];
	int32_t n = ((int32_t (*)(void *, int32_t, Tb5IbvWc *))(uintptr_t)pfn)(cq, (int32_t)w, wcs);
	if (n < 0)
		DC_IOF();
	for (int32_t i = 0; i < n; i++) {
		uint32_t sl = rp->cq_slot % TB5_RDMA_RQ_SLOTS;
		if (wcs[i].status || (is_r && wcs[i].wr_id != (TB5_RDMA_RECV_TAG | sl)))
			DC_IOF();
		if (is_r) {
			rp->recv_bytes[sl] = wcs[i].byte_len;
			rp->cq_slot = (rp->cq_slot + 1u) % TB5_RDMA_RQ_SLOTS;
		}
		(*done)++;
	}
	return SPARK_STATUS_OK;
}

#define tb5_poll_peer_cq(a, rp, m, s, r) \
    (tb5_poll_cq_side(a, rp, 0u, (m)[0], s) ? SPARK_STATUS_IO_ERROR : \
     tb5_poll_cq_side(a, rp, 1u, (m)[1], r))

static inline int32_t tb5_verify_rdma_ping(const Tb5VerbsApi *a, Tb5RdmaPeer *rp)
{
	uint32_t sd = 0u, rd = 0u, magic = htonl(TB5_RDMA_MAGIC);
	const uint32_t one_sr[2] = {1u, 1u};
	uint64_t dl = dc_now_ms() + TB5_RDMA_PING_MS;
	rp->slot = rp->cq_slot = 0u;
	memcpy(rp->send_buf[0], &magic, sizeof magic);
	if (tb5_post_send_slot(a, rp, 0u, sizeof magic))
		return 0;
	while ((!sd || !rd) && dc_now_ms() < dl) {
		if (tb5_poll_peer_cq(a, rp, one_sr, &sd, &rd))
			return 0;
	}
	if (!sd || !rd || rp->recv_bytes[0] != sizeof magic)
		return 0;
	if (memcmp(rp->recv_buf[0], &magic, sizeof magic) || tb5_post_recv(a, rp, 0u))
		return 0;
	rp->slot = rp->cq_slot = 1u;
	return 1;
}

#endif

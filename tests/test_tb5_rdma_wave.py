#!/usr/bin/env python3
"""Hardware- and sandbox-independent test for TB5 TCP + parallel pre-posted RDMA RC QPs.

Uses an in-process AF_UNIX socketpair shim so 8-rank TCP handshake, K8-e relay,
and strict RNR-zero multi-wave (>1 MiB/peer x 3 rounds) RDMA RC QP exchanges run
entirely offline with zero network permissions required.
"""
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]

SOCKETPAIR_SHIM_C = r"""
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

typedef struct PortSlot
{
    uint16_t port;
    int listen_fd;
    int queue[64];
    int head, tail, count;
} PortSlot;

static pthread_mutex_t g_sp_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_sp_cv = PTHREAD_COND_INITIALIZER;
static PortSlot g_ports[256];

static PortSlot *FindPort(uint16_t port, int create)
{
    for (int i = 0; i < 256; i++)
        if (g_ports[i].port == port) return &g_ports[i];
    if (!create) return 0;
    for (int i = 0; i < 256; i++)
        if (g_ports[i].port == 0) { g_ports[i].port = port; return &g_ports[i]; }
    return 0;
}

int tb5_shim_socket(int domain, int type, int protocol)
{
    (void)domain; (void)type; (void)protocol;
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
    close(sv[1]);
    return sv[0];
}

int tb5_shim_setsockopt(int fd, int level, int optname, const void *optval, socklen_t optlen)
{
    (void)fd; (void)level; (void)optname; (void)optval; (void)optlen;
    return 0;
}

int tb5_shim_bind(int fd, const struct sockaddr *addr, socklen_t len)
{
    (void)len;
    const struct sockaddr_in *sin = (const struct sockaddr_in *)addr;
    uint16_t port = ntohs(sin->sin_port);
    pthread_mutex_lock(&g_sp_mu);
    for (int i = 0; i < 256; i++)
        if (g_ports[i].listen_fd == fd) g_ports[i].listen_fd = -1;
    PortSlot *ps = FindPort(port, 1);
    if (!ps) { pthread_mutex_unlock(&g_sp_mu); errno = ENOMEM; return -1; }
    if (ps->listen_fd > 0) { pthread_mutex_unlock(&g_sp_mu); errno = EADDRINUSE; return -1; }
    ps->listen_fd = fd;
    ps->head = ps->tail = ps->count = 0;
    pthread_cond_broadcast(&g_sp_cv);
    pthread_mutex_unlock(&g_sp_mu);
    return 0;
}

int tb5_shim_listen(int fd, int backlog)
{
    (void)fd; (void)backlog;
    return 0;
}

int tb5_shim_connect(int fd, const struct sockaddr *addr, socklen_t len)
{
    (void)len;
    const struct sockaddr_in *sin = (const struct sockaddr_in *)addr;
    uint16_t port = ntohs(sin->sin_port);
    pthread_mutex_lock(&g_sp_mu);
    PortSlot *ps = FindPort(port, 0);
    if (!ps || ps->listen_fd <= 0)
    {
        pthread_mutex_unlock(&g_sp_mu);
        errno = ECONNREFUSED;
        return -1;
    }
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
    {
        pthread_mutex_unlock(&g_sp_mu);
        return -1;
    }
    if (dup2(sv[0], fd) < 0)
    {
        close(sv[0]); close(sv[1]);
        pthread_mutex_unlock(&g_sp_mu);
        return -1;
    }
    close(sv[0]);
    ps->queue[ps->tail] = sv[1];
    ps->tail = (ps->tail + 1) % 64;
    ps->count++;
    pthread_cond_broadcast(&g_sp_cv);
    pthread_mutex_unlock(&g_sp_mu);
    return 0;
}

int tb5_shim_accept(int listen_fd, struct sockaddr *addr, socklen_t *len)
{
    if (addr && len && *len >= sizeof(struct sockaddr_in)) {
        struct sockaddr_in *sin = (struct sockaddr_in *)addr;
        memset(sin, 0, sizeof(*sin));
        sin->sin_family = AF_INET;
        sin->sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        *len = sizeof(*sin);
    }
    pthread_mutex_lock(&g_sp_mu);
    PortSlot *ps = 0;
    for (int i = 0; i < 256; i++)
        if (g_ports[i].port != 0 && g_ports[i].listen_fd == listen_fd) { ps = &g_ports[i]; break; }
    if (!ps) { pthread_mutex_unlock(&g_sp_mu); errno = EBADF; return -1; }
    while (ps->count == 0)
        pthread_cond_wait(&g_sp_cv, &g_sp_mu);
    int cfd = ps->queue[ps->head];
    ps->head = (ps->head + 1) % 64;
    ps->count--;
    pthread_mutex_unlock(&g_sp_mu);
    return cfd;
}

int tb5_shim_getaddrinfo(const char *host, const char *serv, const struct addrinfo *hints, struct addrinfo **res)
{
    (void)host; (void)hints;
    struct addrinfo *ai = (struct addrinfo *)calloc(1, sizeof(struct addrinfo) + sizeof(struct sockaddr_in));
    struct sockaddr_in *sin = (struct sockaddr_in *)(ai + 1);
    sin->sin_family = AF_INET;
    sin->sin_port = htons((uint16_t)(serv ? atoi(serv) : 0));
    sin->sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ai->ai_family = AF_INET;
    ai->ai_socktype = SOCK_STREAM;
    ai->ai_addrlen = sizeof(*sin);
    ai->ai_addr = (struct sockaddr *)sin;
    *res = ai;
    return 0;
}

void tb5_shim_freeaddrinfo(struct addrinfo *res)
{
    free(res);
}

int tb5_shim_close(int fd)
{
    pthread_mutex_lock(&g_sp_mu);
    for (int i = 0; i < 256; i++)
        if (g_ports[i].listen_fd == fd) g_ports[i].listen_fd = -1;
    pthread_mutex_unlock(&g_sp_mu);
    return close(fd);
}
"""

MOCK_VERBS_C = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct MockGid { uint8_t raw[16]; } MockGid;
typedef struct MockSge { uint64_t addr; uint32_t length, lkey; } MockSge;
typedef struct MockSendWr { uint64_t wr_id; struct MockSendWr *next; MockSge *sg_list; int num_sge, opcode; unsigned send_flags; uint32_t imm; uint64_t pad[4]; } MockSendWr;
typedef struct MockRecvWr { uint64_t wr_id; struct MockRecvWr *next; MockSge *sg_list; int num_sge; } MockRecvWr;
typedef struct MockWc { uint64_t wr_id; int status, opcode; uint32_t vendor_err, byte_len, imm_data, qp_num, src_qp; unsigned wc_flags; uint16_t pkey_index, slid; uint8_t sl, dlid_path_bits; } MockWc;
typedef struct MockQpCap { uint32_t max_send_wr, max_recv_wr, max_send_sge, max_recv_sge, max_inline_data; } MockQpCap;
typedef struct MockQpInitAttr { void *qp_context, *send_cq, *recv_cq, *srq; MockQpCap cap; int qp_type, sq_sig_all; } MockQpInitAttr;
typedef struct MockGrh { MockGid dgid; uint32_t flow_label; uint8_t sgid_index, hop_limit, traffic_class; } MockGrh;
typedef struct MockAhAttr { MockGrh grh; uint16_t dlid; uint8_t sl, src_path_bits, static_rate, is_global, port_num; } MockAhAttr;
typedef struct MockQpAttr { int qp_state, cur_qp_state, path_mtu, path_mig_state; uint32_t qkey, rq_psn, sq_psn, dest_qp_num; unsigned qp_access_flags; MockQpCap cap; MockAhAttr ah_attr, alt_ah_attr; uint16_t pkey_index, alt_pkey_index; uint8_t en_sqd_async_notify, sq_draining, max_rd_atomic, max_dest_rd_atomic, min_rnr_timer, port_num, timeout, retry_cnt, rnr_retry, alt_port_num, alt_timeout; uint32_t rate_limit; } MockQpAttr;
typedef struct MockPortAttr { int state, max_mtu, active_mtu, gid_tbl_len; uint32_t port_cap_flags, max_msg_sz, bad_pkey_cntr, qkey_viol_cntr; uint16_t pkey_tbl_len, lid, sm_lid; uint8_t lmc, max_vl_num, sm_sl, subnet_timeout, init_type_reply, active_width, active_speed, phys_state, link_layer, flags; uint16_t port_cap_flags2; } MockPortAttr;
typedef struct MockMr { void *context, *pd, *addr; size_t length; uint32_t handle, lkey, rkey; } MockMr;

typedef struct MockCq
{
    MockWc ring[256];
    uint32_t head, tail, count;
} MockCq;

typedef struct MockRqe
{
    uint64_t wr_id, addr;
    uint32_t length;
} MockRqe;

typedef struct MockQp
{
    void *context, *qp_context, *pd, *send_cq, *recv_cq, *srq;
    uint32_t handle, qp_num;
    int state;
    uint32_t dest_qp_num;
    MockRqe rq[32];
    uint32_t rq_head, rq_tail, rq_count;
    int alive;
} MockQp;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static MockQp *g_qps[512];
static uint32_t g_next_qpn = 100u;
static char g_devs[8][16] = { "rdma_en0", "rdma_en1", "rdma_en2", "rdma_en3", "rdma_en4", "rdma_en5", "rdma_en6", "rdma_en7" };

void **ibv_get_device_list(int *num)
{
    void **list = (void **)calloc(9, sizeof(void *));
    for (int i = 0; i < 8; i++) list[i] = g_devs[i];
    if (num) *num = 8;
    return list;
}
void ibv_free_device_list(void **list) { free(list); }
const char *ibv_get_device_name(void *dev) { return (const char *)dev; }
void *ibv_open_device(void *dev) { (void)dev; return calloc(1, 16); }
int ibv_close_device(void *ctx) { free(ctx); return 0; }
void *ibv_alloc_pd(void *ctx) { (void)ctx; return calloc(1, 16); }
int ibv_dealloc_pd(void *pd) { free(pd); return 0; }

MockMr *ibv_reg_mr(void *pd, void *addr, size_t len, int access)
{
    (void)access;
    MockMr *mr = (MockMr *)calloc(1, sizeof(*mr));
    mr->pd = pd; mr->addr = addr; mr->length = len; mr->lkey = 0x1111u; mr->rkey = 0x2222u;
    return mr;
}
int ibv_dereg_mr(void *mr) { free(mr); return 0; }

void *ibv_create_cq(void *ctx, int cqe, void *cq_ctx, void *ch, int vec)
{
    (void)ctx; (void)cqe; (void)cq_ctx; (void)ch; (void)vec;
    return calloc(1, sizeof(MockCq));
}
int ibv_destroy_cq(void *cq) { free(cq); return 0; }

void *ibv_create_qp(void *pd, MockQpInitAttr *attr)
{
    pthread_mutex_lock(&g_mu);
    uint32_t idx = g_next_qpn - 100u;
    if (idx >= 512u) { pthread_mutex_unlock(&g_mu); return 0; }
    MockQp *qp = (MockQp *)calloc(1, sizeof(*qp));
    qp->pd = pd;
    qp->send_cq = attr->send_cq;
    qp->recv_cq = attr->recv_cq;
    qp->qp_num = g_next_qpn++;
    qp->alive = 1;
    g_qps[idx] = qp;
    pthread_mutex_unlock(&g_mu);
    return qp;
}

int ibv_modify_qp(void *qp_ptr, MockQpAttr *attr, int mask)
{
    (void)mask;
    pthread_mutex_lock(&g_mu);
    MockQp *qp = (MockQp *)qp_ptr;
    qp->state = attr->qp_state;
    if (attr->qp_state == 2) qp->dest_qp_num = attr->dest_qp_num;
    pthread_mutex_unlock(&g_mu);
    return 0;
}

int ibv_destroy_qp(void *qp_ptr)
{
    pthread_mutex_lock(&g_mu);
    MockQp *qp = (MockQp *)qp_ptr;
    if (qp) { qp->alive = 0; }
    pthread_mutex_unlock(&g_mu);
    free(qp_ptr);
    return 0;
}

int ibv_query_port(void *ctx, uint8_t port, MockPortAttr *pa)
{
    (void)ctx; (void)port;
    memset(pa, 0, sizeof(*pa));
    pa->state = 4; pa->active_mtu = 5; pa->lid = 1;
    return 0;
}

int ibv_query_gid(void *ctx, uint8_t port, int idx, MockGid *gid)
{
    (void)ctx; (void)port; (void)idx;
    memset(gid, 0x42, sizeof(*gid));
    return 0;
}

static void CqPush(MockCq *cq, uint64_t wr_id, int status, uint32_t byte_len)
{
    if (cq->count >= 256u) { fprintf(stderr, "mock_ibv: CQ overflow!\n"); abort(); }
    MockWc *wc = &cq->ring[cq->tail];
    memset(wc, 0, sizeof(*wc));
    wc->wr_id = wr_id;
    wc->status = status;
    wc->byte_len = byte_len;
    cq->tail = (cq->tail + 1u) % 256u;
    cq->count++;
}

int ibv_post_recv(void *qp_ptr, MockRecvWr *wr, MockRecvWr **bad)
{
    pthread_mutex_lock(&g_mu);
    MockQp *qp = (MockQp *)qp_ptr;
    if (qp->state < 1 || qp->rq_count >= 32u || wr->num_sge != 1)
    {
        if (bad) *bad = wr;
        pthread_mutex_unlock(&g_mu);
        return -1;
    }
    qp->rq[qp->rq_tail] = (MockRqe){ wr->wr_id, wr->sg_list[0].addr, wr->sg_list[0].length };
    qp->rq_tail = (qp->rq_tail + 1u) % 32u;
    qp->rq_count++;
    pthread_mutex_unlock(&g_mu);
    return 0;
}

int ibv_post_send(void *qp_ptr, MockSendWr *wr, MockSendWr **bad)
{
    pthread_mutex_lock(&g_mu);
    MockQp *qp = (MockQp *)qp_ptr;
    if (qp->state != 3 || qp->dest_qp_num < 100u || qp->dest_qp_num - 100u >= 512u)
    {
        fprintf(stderr, "mock_ibv: send on non-RTS QP state=%d dest=%u\n", qp->state, qp->dest_qp_num);
        if (bad) *bad = wr;
        pthread_mutex_unlock(&g_mu);
        return -1;
    }
    MockQp *dst = g_qps[qp->dest_qp_num - 100u];
    if (!dst || !dst->alive || dst->state < 2)
    {
        fprintf(stderr, "mock_ibv: dest QP %u not ready (state=%d)\n", qp->dest_qp_num, dst ? dst->state : -1);
        if (bad) *bad = wr;
        pthread_mutex_unlock(&g_mu);
        return -1;
    }
    if (dst->rq_count == 0u)
    {
        fprintf(stderr, "mock_ibv: RNR NAK! QP %u sent to QP %u with 0 pre-posted Recv WRs!\n", qp->qp_num, dst->qp_num);
        if (bad) *bad = wr;
        pthread_mutex_unlock(&g_mu);
        return -1;
    }
    MockRqe rqe = dst->rq[dst->rq_head];
    dst->rq_head = (dst->rq_head + 1u) % 32u;
    dst->rq_count--;
    uint32_t len = wr->sg_list[0].length;
    if (len > rqe.length)
    {
        fprintf(stderr, "mock_ibv: length error send=%u > recv=%u\n", len, rqe.length);
        CqPush((MockCq *)qp->send_cq, wr->wr_id, 1, 0);
        pthread_mutex_unlock(&g_mu);
        return 0;
    }
    memcpy((void *)(uintptr_t)rqe.addr, (const void *)(uintptr_t)wr->sg_list[0].addr, len);
    CqPush((MockCq *)dst->recv_cq, rqe.wr_id, 0, len);
    CqPush((MockCq *)qp->send_cq, wr->wr_id, 0, len);
    pthread_mutex_unlock(&g_mu);
    return 0;
}

int ibv_poll_cq(void *cq_ptr, int num, MockWc *wc)
{
    pthread_mutex_lock(&g_mu);
    MockCq *cq = (MockCq *)cq_ptr;
    int popped = 0;
    while (popped < num && cq->count > 0u)
    {
        wc[popped++] = cq->ring[cq->head];
        cq->head = (cq->head + 1u) % 256u;
        cq->count--;
    }
    pthread_mutex_unlock(&g_mu);
    return popped;
}
"""


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sp_mock_ibv_") as tmp:
        shim_path = os.path.join(tmp, "socketpair_shim.c")
        verbs_path = os.path.join(tmp, "mock_ibv.c")
        dylib_path = os.path.join(tmp, "libmock_ibv.dylib")
        tb5_obj = os.path.join(tmp, "device_collective_tb5_shim.o")
        bin_path = os.path.join(tmp, "test_tb5_rdma")
        with open(shim_path, "w", encoding="utf-8") as fh:
            fh.write(SOCKETPAIR_SHIM_C)
        with open(verbs_path, "w", encoding="utf-8") as fh:
            fh.write(MOCK_VERBS_C)
        subprocess.run(
            ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2", *(["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]), verbs_path, "-lpthread", "-o", dylib_path],
            check=True,
        )
        shim_defs = [
            "-Dsocket=tb5_shim_socket",
            "-Dsetsockopt=tb5_shim_setsockopt",
            "-Dbind=tb5_shim_bind",
            "-Dlisten=tb5_shim_listen",
            "-Dconnect=tb5_shim_connect",
            "-Daccept=tb5_shim_accept",
            "-Dgetaddrinfo=tb5_shim_getaddrinfo",
            "-Dfreeaddrinfo=tb5_shim_freeaddrinfo",
            "-Dclose=tb5_shim_close",
        ]
        subprocess.run(
            [
                "cc", "-I.", "-Iinclude", "-Isrc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2", "-pthread",
                "-D_GNU_SOURCE", *shim_defs,
                "-c", str(ROOT / "inference/runner/device_collective_tb5.c"),
                "-o", tb5_obj,
            ],
            cwd=str(ROOT),
            check=True,
        )
        subprocess.run(
            [
                "cc", "-I.", "-Iinclude", "-Isrc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2", "-pthread",
                "-D_GNU_SOURCE",
                str(ROOT / "tests/test_device_collective_tb5.c"),
                shim_path,
                tb5_obj,
                str(ROOT / "inference/runner/device_collective.c"),
                str(ROOT / "src/spark_sha256.c"),
                str(ROOT / "runtime/device/device.c"),
                str(ROOT / "runtime/device/program.c"),
                str(ROOT / "runtime/device/host/device_host.c"),
                "-ldl", "-pthread", "-o", bin_path,
            ],
            cwd=str(ROOT),
            check=True,
        )
        env = os.environ.copy()
        env["SPARK_TB5_VERBS_LIB"] = dylib_path
        proc = subprocess.run(
            [bin_path],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        if proc.returncode != 0:
            return proc.returncode
        if "multi-wave pre-posted RDMA RC QPs PASS" not in proc.stdout:
            print("FAIL expected RDMA RC QPs pass marker in output", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

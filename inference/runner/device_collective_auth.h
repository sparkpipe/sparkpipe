#ifndef SPARKPIPE_INFERENCE_RUNNER_DEVICE_COLLECTIVE_AUTH_H
#define SPARKPIPE_INFERENCE_RUNNER_DEVICE_COLLECTIVE_AUTH_H

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "inference/runner/device_collective.h"
#include "sparkpipe/spark_dry.h"
#include "sparkpipe/spark_error_site.h"

#define DC_AUTH_CHAL_MAGIC 0x53504341u
#define DC_AUTH_RESP_MAGIC 0x53504352u
#define DC_SOCK_BUF_BYTES (8 << 20)
#define DC_SEC_CAP 255u
#define DC_NONCE_LEN 16u
#ifdef MSG_NOSIGNAL
#define DC_SEND_FLAGS MSG_NOSIGNAL
#else
#define DC_SEND_FLAGS 0
#endif
#define DC_IOF() do { SPARK_FAIL(SPARK_STATUS_IO_ERROR); } while (0)

typedef struct {
	uint32_t tag, degree, rank;
	uint16_t base_port, pad;
	const char *const *hosts;
	const char (*alt_hosts)[64], (*alt_hosts2)[64];
} DcAuthSpec;

typedef struct {
	uint32_t magic, server_rank, degree;
	uint8_t nonce_s[16];
} DcAuthChallenge;

typedef struct {
	uint32_t magic, client_rank, server_rank;
	uint8_t nonce_c[16], mac_c[32];
} DcAuthResponse;

typedef struct {
	const uint8_t *send_a, *send_b;
	uint64_t send_a_len, send_b_len, sent;
	uint8_t *recv_a, *recv_b;
	uint64_t recv_a_len, recv_b_len, recvd;
} DcSpanXfer;

static inline uint64_t dc_now_ms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static inline uint32_t dc_host_is_wildcard(const char *h)
{
	if (!h || !*h || !strcmp(h, "*") || !strcmp(h, "0.0.0.0"))
		return 1u;
	return !strcmp(h, "::") || !strcmp(h, "::0") || !strcmp(h, "0:0:0:0:0:0:0:0");
}

static inline uint32_t dc_create_args_ok(
    const SparkDeviceCollective *coll, uint32_t deg, uint32_t rank, const char *const *hosts, uint16_t port)
{
    if (!coll || !hosts || deg < 2u || deg > SPARK_DEVICE_COLLECTIVE_MAX_RANKS)
        return 0u;
    if (rank >= deg || !port || (uint32_t)port + deg > 65535u)
        return 0u;
    SP_FOR(i, deg)
        if (dc_host_is_wildcard(hosts[i]))
            return 0u;
    return 1u;
}

static inline uint32_t dc_sockaddr_ip16(const struct sockaddr *sa, uint8_t out[16])
{
	static const uint8_t z16[16] = {0};
	if (!sa)
		return 0u;
	if (sa->sa_family == AF_INET) {
		uint32_t a = ((const struct sockaddr_in *)sa)->sin_addr.s_addr;
		if (!a)
			return 0u;
		static const uint8_t v4m[12] = {0,0,0,0,0,0,0,0,0,0,0xffu,0xffu};
		memcpy(out, v4m, sizeof v4m);
		memcpy(out + 12u, &a, sizeof a);
		return 1u;
	}
	if (sa->sa_family != AF_INET6)
		return 0u;
	memcpy(out, ((const struct sockaddr_in6 *)sa)->sin6_addr.s6_addr, sizeof z16);
	return memcmp(out, z16, sizeof z16) != 0;
}

static inline int32_t dc_bind_host_flags(const char *host, uint16_t port, int32_t backlog, int32_t fl)
{
	struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM, .ai_flags = fl}, *res = 0;
	char svc[12];
	uint8_t ip[16];
	int32_t fd = -1, one = 1;
	SP_SN(svc, "%u", (uint32_t)port);
	if (dc_host_is_wildcard(host) || getaddrinfo(host, svc, &hints, &res) || !res)
		return errno = EINVAL, -1;
	for (struct addrinfo *e = res; e && fd < 0; e = e->ai_next) {
		if (!dc_sockaddr_ip16(e->ai_addr, ip))
			continue;
		fd = socket(e->ai_family, e->ai_socktype, e->ai_protocol);
		if (fd < 0)
			continue;
		setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
#ifdef IPV6_V6ONLY
		if (e->ai_family == AF_INET6)
			setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &one, sizeof one);
#endif
		if (bind(fd, e->ai_addr, e->ai_addrlen) || listen(fd, backlog)) {
			close(fd);
			fd = -1;
		}
	}
	freeaddrinfo(res);
	return fd;
}

static inline uint32_t dc_host_match(const char *h, const uint8_t w[16], int32_t fl)
{
	struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM, .ai_flags = fl}, *r = 0;
	uint8_t ip[16];
	uint32_t ok = 0u;
	if (dc_host_is_wildcard(h) || getaddrinfo(h, 0, &hints, &r) || !r)
		return 0u;
	for (struct addrinfo *e = r; e && !ok; e = e->ai_next)
		ok = dc_sockaddr_ip16(e->ai_addr, ip) && !memcmp(ip, w, sizeof ip);
	freeaddrinfo(r);
	return ok;
}

static inline uint32_t dc_peer_addr_allowed(
	const struct sockaddr_storage *pa, const DcAuthSpec *sp, uint32_t pr)
{
	uint8_t got[16];
	const char *c[3] = {
		sp->alt_hosts ? sp->alt_hosts[pr] : 0,
		sp->alt_hosts2 ? sp->alt_hosts2[pr] : 0,
		sp->hosts[pr]
	};
	if (!pa || !dc_sockaddr_ip16((const struct sockaddr *)pa, got))
		return 0u;
	for (int32_t pass = 0; pass < 2; pass++) {
		SP_FOR(i, 3u) {
			if (dc_host_match(c[i], got, pass ? 0 : AI_NUMERICHOST))
				return 1u;
		}
	}
	return 0u;
}

static inline uint32_t dc_read_secret_file(const char *path, char out[256], size_t *len_out)
{
	struct stat st;
	int32_t fd;
	ssize_t n;
	if (!path || !*path)
		return 0u;
	fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0)
		return 0u;
	if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 0077u)) {
		close(fd);
		return 0u;
	}
	n = read(fd, out, DC_SEC_CAP);
	close(fd);
	while (n > 0 && (out[n - 1] == '\n' || out[n - 1] == '\r'))
		n--;
	if (n <= 0)
		return 0u;
	*len_out = (size_t)n;
	return 1u;
}

static inline uint32_t dc_resolve_secret(char out[256], size_t *len_out)
{
	const char *kf = getenv("SPARK_COLLECTIVE_AUTH_KEY_FILE");
	const char *ek = getenv("SPARK_COLLECTIVE_AUTH_KEY");
	const char *tk = getenv("SPARK_TB5_AUTH_KEY");
	const char *sec;
	if (kf)
		return dc_read_secret_file(kf, out, len_out);
	if ((ek && !*ek) || (tk && !*tk))
		return 0u;
	sec = ek ? ek : tk;
	if (!sec)
		return dc_read_secret_file("/etc/sparkpipe/collective.key", out, len_out);
	*len_out = strlen(sec);
	if (*len_out > 255u)
		*len_out = 255u;
	memcpy(out, sec, *len_out);
	return *len_out > 0u;
}

static inline uint32_t dc_mac(
    const DcAuthSpec *sp, const uint32_t h[3], const uint8_t ns[16], const uint8_t nc[16], uint8_t out[32])
{
    char key[256];
    size_t klen = 0u;
    if (!dc_resolve_secret(key, &klen))
        return 0u;
    uint32_t hdr[6] = {htonl(sp->tag), htonl(sp->degree), htonl(sp->base_port),
        htonl(h[0]), htonl(h[1]), htonl(h[2])};
    SparkHmacSha256 hm;
    spark_hmac_init(&hm, key, klen);
    spark_hmac_update(&hm, hdr, sizeof hdr);
    SP_FOR(i, sp->degree)
        spark_hmac_update(&hm, sp->hosts[i], strlen(sp->hosts[i]) + 1u);
    spark_hmac_update(&hm, ns, DC_NONCE_LEN);
    spark_hmac_update(&hm, nc, DC_NONCE_LEN);
    spark_hmac_final(&hm, out);
    SP_Z0(key);
    return 1u;
}

static inline void dc_nonce(uint8_t nc[16])
{
	static _Atomic uint64_t ctr = 1ULL;
	struct timespec ts;
	SparkSha256Context sha;
	uint8_t dig[32], raw[16] = {0};
	int32_t fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
	if (fd >= 0) {
		if (read(fd, raw, sizeof raw) < 0)
			raw[0] = 0u;
		close(fd);
	}
	clock_gettime(CLOCK_MONOTONIC, &ts);
	uint64_t ent[4] = {
		(uint64_t)ts.tv_sec ^ ((uint64_t)ts.tv_nsec << 17u),
		(uint64_t)(uintptr_t)nc,
		atomic_fetch_add(&ctr, 1ULL),
		(uint64_t)getpid()
	};
	SparkSha256Initialize(&sha);
	SparkSha256Update(&sha, raw, sizeof raw);
	SparkSha256Update(&sha, ent, sizeof ent);
	SparkSha256Finalize(&sha, dig);
	memcpy(nc, dig, DC_NONCE_LEN);
}

static inline void dc_tmo(int32_t fd, int32_t sec)
{
	struct timeval tv = {.tv_sec = sec};
#ifdef SO_NOSIGPIPE
	int32_t one = 1;
	setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
	setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
	setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
}

static inline int32_t dc_set_nonblock(int32_t fd, uint32_t on)
{
	int32_t fl = fcntl(fd, F_GETFL, 0);
	if (fl < 0)
		return -1;
	return fcntl(fd, F_SETFL, on ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK));
}

static inline int32_t dc_tune_sock(int32_t fd)
{
	int32_t one = 1, buf = DC_SOCK_BUF_BYTES;
	setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof buf);
	setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof buf);
	dc_tmo(fd, 5);
	return setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
}

static inline int32_t dc_io_full(int32_t fd, void *buf, size_t len, uint32_t wr)
{
    uint8_t *p = (uint8_t *)buf;
    while (len) {
        ssize_t n = wr ? send(fd, p, len, DC_SEND_FLAGS) : recv(fd, p, len, 0);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return -1;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}
#define dc_write_full(fd, b, n) dc_io_full(fd, (void *)(uintptr_t)(b), n, 1u)
#define dc_read_full(fd, b, n) dc_io_full(fd, b, n, 0u)

static inline int32_t dc_auth_dial(int32_t fd, const DcAuthSpec *sp, uint32_t tr)
{
    DcAuthChallenge ch;
    DcAuthResponse rp = {htonl(DC_AUTH_RESP_MAGIC), htonl(sp->rank), htonl(tr), {0}, {0}};
    uint8_t ws[32], gs[32];
    dc_tmo(fd, 2);
    if (dc_read_full(fd, &ch, sizeof ch) || ntohl(ch.magic) != DC_AUTH_CHAL_MAGIC ||
        ntohl(ch.server_rank) != tr || ntohl(ch.degree) != sp->degree)
        return errno = EPROTO, -1;
    dc_nonce(rp.nonce_c);
    if (!dc_mac(sp, (uint32_t[3]){1u, sp->rank, tr}, ch.nonce_s, rp.nonce_c, rp.mac_c) ||
        !dc_mac(sp, (uint32_t[3]){2u, sp->rank, tr}, ch.nonce_s, rp.nonce_c, ws))
        return errno = EACCES, -1;
    if (dc_write_full(fd, &rp, sizeof rp) || dc_read_full(fd, gs, sizeof gs))
        return -1;
    return spark_ct_eq32(gs, ws) ? (dc_tmo(fd, 5), 0) : (errno = EACCES, -1);
}

static inline int32_t dc_auth_accept(
    int32_t fd, const struct sockaddr_storage *pa, const DcAuthSpec *sp, const int32_t *fds, uint32_t *out)
{
    DcAuthChallenge ch = {htonl(DC_AUTH_CHAL_MAGIC), htonl(sp->rank), htonl(sp->degree), {0}};
    DcAuthResponse rp;
    uint8_t wc[32], ms[32];
    dc_tmo(fd, 2);
    dc_nonce(ch.nonce_s);
    if (dc_write_full(fd, &ch, sizeof ch) || dc_read_full(fd, &rp, sizeof rp))
        return -1;
    uint32_t cr = ntohl(rp.client_rank);
    if (ntohl(rp.magic) != DC_AUTH_RESP_MAGIC || ntohl(rp.server_rank) != sp->rank ||
        cr <= sp->rank || cr >= sp->degree)
        return errno = EPROTO, -1;
    if (fds[cr] >= 0)
        return errno = EPROTO, -1;
    if (!dc_mac(sp, (uint32_t[3]){1u, cr, sp->rank}, ch.nonce_s, rp.nonce_c, wc) ||
        !dc_mac(sp, (uint32_t[3]){2u, cr, sp->rank}, ch.nonce_s, rp.nonce_c, ms) ||
        !dc_peer_addr_allowed(pa, sp, cr) || !spark_ct_eq32(rp.mac_c, wc))
        return errno = EACCES, -1;
    return dc_write_full(fd, ms, sizeof ms) ? -1 : (dc_tmo(fd, 5), *out = cr, 0);
}

static inline int32_t dc_dial_once(const struct addrinfo *res, int32_t wait_ms)
{
	for (const struct addrinfo *e = res; e; e = e->ai_next) {
		int32_t s = socket(e->ai_family, e->ai_socktype, e->ai_protocol), err = 0;
		socklen_t el = sizeof err;
		struct pollfd pfd = {.fd = s, .events = POLLOUT};
		if (s < 0)
			continue;
		dc_set_nonblock(s, 1u);
		if (!connect(s, e->ai_addr, e->ai_addrlen))
			return dc_set_nonblock(s, 0u), s;
		if (errno == EINPROGRESS && poll(&pfd, 1u, wait_ms) > 0) {
			if (!getsockopt(s, SOL_SOCKET, SO_ERROR, &err, &el) && !err)
				return dc_set_nonblock(s, 0u), s;
		}
		close(s);
	}
	return -1;
}

static inline SparkStatus dc_grow_buf(SparkDeviceBuffer *buf, uint64_t need, const char *tag)
{
	if (!need || (buf->handle && buf->bytes >= need))
		return SPARK_STATUS_OK;
	if (buf->handle)
		SparkDeviceFree(buf);
	return SparkDeviceAllocate(buf, SPARK_DEVICE_SPACE_SHARED_COHERENT, need, tag);
}

#define dc_xfer_events(x) ((int16_t)(((x)->sent < (x)->send_a_len + (x)->send_b_len ? POLLOUT : 0) | \
    ((x)->recvd < (x)->recv_a_len + (x)->recv_b_len ? POLLIN : 0)))

static inline int32_t dc_dial_host(const char *host, uint16_t port, uint32_t tries,
	const DcAuthSpec *auth, uint32_t peer)
{
	struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM}, *res = 0;
	char ps[16];
	int32_t fd = -1;
	SP_SN(ps, "%u", (uint32_t)port);
	if (getaddrinfo(host, ps, &hints, &res) || !res)
		return -1;
	for (uint32_t a = 0u; a < tries && fd < 0; a++) {
		fd = dc_dial_once(res, 350);
		if (fd >= 0 && (dc_tune_sock(fd) || dc_auth_dial(fd, auth, peer))) {
			close(fd);
			fd = -1;
		}
		if (fd < 0 && a + 1u < tries)
			usleep(10000u);
	}
	freeaddrinfo(res);
	return fd;
}

static inline ssize_t dc_xfer_io(
    int32_t fd, const uint8_t *a, const uint8_t *b, const uint64_t ab[3], uint32_t snd)
{
    const uint8_t *p = ab[2] < ab[0] ? a + ab[2] : b + (ab[2] - ab[0]);
    size_t rem = (size_t)((ab[2] < ab[0] ? ab[0] : ab[0] + ab[1]) - ab[2]);
    return snd ? send(fd, p, rem, DC_SEND_FLAGS) : recv(fd, (uint8_t *)(uintptr_t)p, rem, 0);
}

static inline SparkStatus dc_step_xfer(int32_t fd, DcSpanXfer *t, uint32_t snd)
{
    uint64_t ab[3] = {t->recv_a_len, t->recv_b_len, 0u}, *dn = &t->recvd;
    const uint8_t *sa = t->recv_a, *sb = t->recv_b;
    if (snd) {
        ab[0] = t->send_a_len;
        ab[1] = t->send_b_len;
        dn = &t->sent;
        sa = t->send_a;
        sb = t->send_b;
    }
    while (*dn < ab[0] + ab[1]) {
        ab[2] = *dn;
        ssize_t n = dc_xfer_io(fd, sa, sb, ab, snd);
        if (n > 0) {
            *dn += (uint64_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
            return SPARK_STATUS_OK;
        DC_IOF();
    }
    return SPARK_STATUS_OK;
}

static inline SparkStatus dc_handle_xfer_poll(int32_t fd, int16_t rev, DcSpanXfer *xf)
{
	if (rev & (POLLERR | POLLNVAL))
		DC_IOF();
	if ((rev & POLLOUT) && dc_step_xfer(fd, xf, 1u))
		DC_IOF();
	if ((rev & POLLIN) && dc_step_xfer(fd, xf, 0u))
		DC_IOF();
	if ((rev & POLLHUP) && dc_xfer_events(xf))
		DC_IOF();
	return SPARK_STATUS_OK;
}

#endif

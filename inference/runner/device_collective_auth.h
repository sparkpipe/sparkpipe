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
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "inference/runner/device_collective.h"

#define DC_AUTH_CHAL_MAGIC UINT32_C(0x53504341)
#define DC_AUTH_RESP_MAGIC UINT32_C(0x53504352)
#define DC_AUTH_IO_TIMEOUT_SEC 2
#define DC_AUTH_NONCE_BYTES ((size_t)sizeof(((DcAuthChallenge *)0)->nonce_s))
#ifdef MSG_NOSIGNAL
#define DC_SEND_FLAGS MSG_NOSIGNAL
#else
#define DC_SEND_FLAGS 0
#endif

typedef struct DcAuthSpec {
	uint32_t tag;
	uint32_t degree;
	uint32_t rank;
	uint16_t base_port;
	uint16_t pad;
	const char *const *hosts;
	const char (*alt_hosts)[64];
	const char (*alt_hosts2)[64];
} DcAuthSpec;

typedef struct DcAuthChallenge {
	uint32_t magic;
	uint32_t server_rank;
	uint32_t degree;
	uint8_t nonce_s[16];
} DcAuthChallenge;

typedef struct DcAuthResponse {
	uint32_t magic;
	uint32_t client_rank;
	uint32_t server_rank;
	uint8_t nonce_c[16];
	uint8_t mac_c[32];
} DcAuthResponse;

static inline uint32_t dc_host_is_wildcard(const char *host)
{
	if (host == 0 || host[0] == '\0' || strcmp(host, "*") == 0) {
		return 1u;
	}
	if (strcmp(host, "0.0.0.0") == 0 || strcmp(host, "::") == 0 || strcmp(host, "::0") == 0) {
		return 1u;
	}
	return strcmp(host, "0:0:0:0:0:0:0:0") == 0 ? 1u : 0u;
}

static inline uint32_t dc_hosts_valid(const char *const *hosts, uint32_t degree)
{
	if (hosts == 0 || degree < 2u || degree > SPARK_DEVICE_COLLECTIVE_MAX_RANKS) {
		return 0u;
	}
	for (uint32_t idx = 0u; idx < degree; idx++) {
		if (dc_host_is_wildcard(hosts[idx]) != 0u) {
			return 0u;
		}
	}
	return 1u;
}

static inline uint32_t dc_sockaddr_ip16(const struct sockaddr *sa, uint8_t out[16])
{
	static const uint8_t v4_prefix[12] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0xffu, 0xffu};
	static const uint8_t zero16[16] = {0};
	if (sa == 0) {
		return 0u;
	}
	if (sa->sa_family == AF_INET) {
		const struct sockaddr_in *s4 = (const struct sockaddr_in *)sa;
		if (s4->sin_addr.s_addr == htonl(INADDR_ANY)) {
			return 0u;
		}
		memcpy(out, v4_prefix, sizeof(v4_prefix));
		memcpy(out + sizeof(v4_prefix), &s4->sin_addr.s_addr, sizeof(s4->sin_addr.s_addr));
		return 1u;
	}
	if (sa->sa_family == AF_INET6) {
		const struct sockaddr_in6 *s6 = (const struct sockaddr_in6 *)sa;
		if (memcmp(s6->sin6_addr.s6_addr, zero16, sizeof(zero16)) == 0) {
			return 0u;
		}
		memcpy(out, s6->sin6_addr.s6_addr, sizeof(s6->sin6_addr.s6_addr));
		return 1u;
	}
	return 0u;
}

static inline int32_t dc_bind_one_entry(const struct addrinfo *entry, int32_t backlog)
{
	uint8_t ip16[16];
	const int32_t one = 1;
	int32_t fd;
	if (dc_sockaddr_ip16(entry->ai_addr, ip16) == 0u) {
		errno = EINVAL;
		return -1;
	}
	fd = socket(entry->ai_family, entry->ai_socktype, entry->ai_protocol);
	if (fd < 0) {
		return -1;
	}
	(void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, (socklen_t)sizeof(one));
#ifdef IPV6_V6ONLY
	if (entry->ai_family == AF_INET6) {
		(void)setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &one, (socklen_t)sizeof(one));
	}
#endif
	if (bind(fd, entry->ai_addr, entry->ai_addrlen) != 0 || listen(fd, backlog) != 0) {
		(void)close(fd);
		return -1;
	}
	return fd;
}

static inline int32_t dc_bind_host_flags(const char *host, uint16_t port, int32_t backlog, int32_t ai_flags)
{
	struct addrinfo hints, *found = 0, *entry;
	char service[16];
	int32_t fd = -1;
	if (dc_host_is_wildcard(host) != 0u) {
		errno = EINVAL;
		return -1;
	}
	memset(&hints, 0, sizeof(hints));
	hints.ai_family = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	hints.ai_flags = ai_flags;
	snprintf(service, sizeof(service), "%u", (uint32_t)port);
	if (getaddrinfo(host, service, &hints, &found) != 0 || found == 0) {
		return -1;
	}
	for (entry = found; entry != 0 && fd < 0; entry = entry->ai_next) {
		fd = dc_bind_one_entry(entry, backlog);
	}
	freeaddrinfo(found);
	return fd;
}

static inline int32_t dc_bind_host_port(const char *host, uint16_t port, int32_t backlog)
{
	int32_t fd = dc_bind_host_flags(host, port, backlog, AI_NUMERICHOST);
	return fd >= 0 ? fd : dc_bind_host_flags(host, port, backlog, 0);
}

static inline uint32_t dc_host_matches_flags(const char *host, const uint8_t want[16], int32_t ai_flags)
{
	struct addrinfo hints, *found = 0, *entry;
	uint32_t ok = 0u;
	if (dc_host_is_wildcard(host) != 0u) {
		return 0u;
	}
	memset(&hints, 0, sizeof(hints));
	hints.ai_family = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	hints.ai_flags = ai_flags;
	if (getaddrinfo(host, 0, &hints, &found) != 0 || found == 0) {
		return 0u;
	}
	for (entry = found; entry != 0 && ok == 0u; entry = entry->ai_next) {
		uint8_t cand[16];
		if (dc_sockaddr_ip16(entry->ai_addr, cand) != 0u && memcmp(cand, want, sizeof(cand)) == 0) {
			ok = 1u;
		}
	}
	freeaddrinfo(found);
	return ok;
}

static inline uint32_t dc_cands_match_pass(const char *const cands[3], const uint8_t got[16], int32_t fl)
{
	for (uint32_t i = 0u; i < 3u; i++) {
		if (cands[i] != 0 && cands[i][0] != '\0' && dc_host_matches_flags(cands[i], got, fl) != 0u) {
			return 1u;
		}
	}
	return 0u;
}

static inline uint32_t dc_peer_addr_allowed(
	const struct sockaddr_storage *peer_addr, const DcAuthSpec *spec, uint32_t peer_rank)
{
	uint8_t got[16];
	const char *cands[3] = {
		spec->alt_hosts != 0 ? spec->alt_hosts[peer_rank] : 0,
		spec->alt_hosts2 != 0 ? spec->alt_hosts2[peer_rank] : 0,
		spec->hosts[peer_rank]
	};
	if (peer_addr == 0 || peer_addr->ss_family == AF_UNSPEC || peer_addr->ss_family == AF_UNIX) {
		return 1u;
	}
	if (dc_sockaddr_ip16((const struct sockaddr *)peer_addr, got) == 0u) {
		return 0u;
	}
	if (dc_cands_match_pass(cands, got, AI_NUMERICHOST) != 0u) {
		return 1u;
	}
	return dc_cands_match_pass(cands, got, 0);
}

static inline uint64_t dc_rotl64(uint64_t x, uint32_t b)
{
	return (x << b) | (x >> (64u - b));
}

static inline void dc_sip_round(uint64_t st[4])
{
	st[0] += st[1];
	st[1] = dc_rotl64(st[1], 13u) ^ st[0];
	st[0] = dc_rotl64(st[0], 32u);
	st[2] += st[3];
	st[3] = dc_rotl64(st[3], 16u) ^ st[2];
	st[0] += st[3];
	st[3] = dc_rotl64(st[3], 21u) ^ st[0];
	st[2] += st[1];
	st[1] = dc_rotl64(st[1], 17u) ^ st[2];
	st[2] = dc_rotl64(st[2], 32u);
}

static inline void dc_absorb_bytes(uint64_t st[4], const void *data, size_t len)
{
	const uint8_t *bytes = (const uint8_t *)data;
	for (size_t idx = 0u; idx < len; idx++) {
		uint64_t word = ((uint64_t)bytes[idx] << ((idx & 7u) * 8u)) ^ UINT64_C(0x9e3779b97f4a7c15);
		st[3] ^= word;
		dc_sip_round(st);
		st[0] ^= word;
	}
}

static inline void dc_derive_mesh_state(uint64_t st[4], const DcAuthSpec *spec)
{
	const char *env_key = getenv("SPARK_COLLECTIVE_AUTH_KEY");
	const char *tb5_key = getenv("SPARK_TB5_AUTH_KEY");
	const char *secret = (env_key != 0 && env_key[0] != '\0') ? env_key : tb5_key;
	uint32_t meta[3] = {spec->tag, spec->degree, (uint32_t)spec->base_port};
	st[0] = UINT64_C(0x736f6d6570736575);
	st[1] = UINT64_C(0x646f72616e646f6d);
	st[2] = UINT64_C(0x6c7967656e657261);
	st[3] = UINT64_C(0x7465646279746573);
	dc_absorb_bytes(st, meta, sizeof(meta));
	if (secret != 0 && secret[0] != '\0') {
		dc_absorb_bytes(st, secret, strlen(secret));
	}
	for (uint32_t idx = 0u; idx < spec->degree; idx++) {
		const char *h = spec->hosts[idx];
		dc_absorb_bytes(st, &idx, sizeof(idx));
		dc_absorb_bytes(st, h, strlen(h));
	}
}

static inline void dc_compute_mac(
	const DcAuthSpec *spec, const uint32_t hdr[3], const uint8_t nonces[32], uint8_t out_mac[32])
{
	uint64_t st[4];
	dc_derive_mesh_state(st, spec);
	dc_absorb_bytes(st, hdr, sizeof(uint32_t) * 3u);
	dc_absorb_bytes(st, nonces, 32u);
	for (uint32_t lane = 0u; lane < 4u; lane++) {
		st[2] ^= (uint64_t)lane + UINT64_C(0xff);
		dc_sip_round(st);
		dc_sip_round(st);
		uint64_t digest = st[0] ^ st[1] ^ st[2] ^ st[3];
		memcpy(out_mac + lane * sizeof(digest), &digest, sizeof(digest));
	}
}

static inline uint32_t dc_mac_equal(const uint8_t a[32], const uint8_t b[32])
{
	uint8_t diff = 0u;
	for (uint32_t idx = 0u; idx < 32u; idx++) {
		diff |= (uint8_t)(a[idx] ^ b[idx]);
	}
	return diff == 0u ? 1u : 0u;
}

static inline void dc_fill_nonce(uint8_t nonce[16])
{
	static _Atomic uint64_t s_counter = 1u;
	struct timespec ts;
	uint64_t st[4];
	int32_t ufd = open("/dev/urandom", O_RDONLY);
	memset(nonce, 0, DC_AUTH_NONCE_BYTES);
	if (ufd >= 0) {
		ssize_t got = read(ufd, nonce, DC_AUTH_NONCE_BYTES);
		(void)got;
		(void)close(ufd);
	}
	clock_gettime(CLOCK_MONOTONIC, &ts);
	st[0] = (uint64_t)ts.tv_sec ^ ((uint64_t)ts.tv_nsec << 17u);
	st[1] = (uint64_t)(uintptr_t)nonce;
	st[2] = atomic_fetch_add(&s_counter, UINT64_C(1));
	st[3] = (uint64_t)getpid();
	dc_absorb_bytes(st, nonce, 16u);
	dc_sip_round(st);
	uint64_t w0 = st[0] ^ st[2], w1 = st[1] ^ st[3];
	memcpy(nonce, &w0, sizeof(w0));
	memcpy(nonce + sizeof(w0), &w1, sizeof(w1));
}

static inline void dc_set_auth_timeout(int32_t fd, int32_t sec)
{
	struct timeval tv;
#ifdef SO_NOSIGPIPE
	int32_t one = 1;
	(void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, (socklen_t)sizeof(one));
#endif
	tv.tv_sec = sec;
	tv.tv_usec = 0;
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, (socklen_t)sizeof(tv));
	(void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, (socklen_t)sizeof(tv));
}

static inline int32_t dc_write_full(int32_t fd, const void *buf, size_t len)
{
	const uint8_t *cur = (const uint8_t *)buf;
	while (len != 0u) {
		ssize_t n = send(fd, cur, len, DC_SEND_FLAGS);
		if (n < 0 && errno == EINTR) {
			continue;
		}
		if (n <= 0) {
			return -1;
		}
		cur += (size_t)n;
		len -= (size_t)n;
	}
	return 0;
}

static inline int32_t dc_read_full(int32_t fd, void *buf, size_t len)
{
	uint8_t *cur = (uint8_t *)buf;
	while (len != 0u) {
		ssize_t n = recv(fd, cur, len, 0);
		if (n < 0 && errno == EINTR) {
			continue;
		}
		if (n <= 0) {
			return -1;
		}
		cur += (size_t)n;
		len -= (size_t)n;
	}
	return 0;
}

static inline int32_t dc_auth_dial(int32_t fd, const DcAuthSpec *spec, uint32_t target_rank)
{
	DcAuthChallenge chal;
	DcAuthResponse resp;
	uint8_t nonces[32], want_s[32], got_s[32];
	const uint32_t c2s[3] = {1u, spec->rank, target_rank};
	const uint32_t s2c[3] = {2u, spec->rank, target_rank};
	dc_set_auth_timeout(fd, DC_AUTH_IO_TIMEOUT_SEC);
	if (dc_read_full(fd, &chal, sizeof(chal)) != 0) {
		return -1;
	}
	if (ntohl(chal.magic) != DC_AUTH_CHAL_MAGIC ||
			ntohl(chal.server_rank) != target_rank ||
			ntohl(chal.degree) != spec->degree) {
		errno = EPROTO;
		return -1;
	}
	memset(&resp, 0, sizeof(resp));
	resp.magic = htonl(DC_AUTH_RESP_MAGIC);
	resp.client_rank = htonl(spec->rank);
	resp.server_rank = htonl(target_rank);
	dc_fill_nonce(resp.nonce_c);
	memcpy(nonces, chal.nonce_s, sizeof(chal.nonce_s));
	memcpy(nonces + sizeof(chal.nonce_s), resp.nonce_c, sizeof(resp.nonce_c));
	dc_compute_mac(spec, c2s, nonces, resp.mac_c);
	if (dc_write_full(fd, &resp, sizeof(resp)) != 0 ||
			dc_read_full(fd, got_s, sizeof(got_s)) != 0) {
		return -1;
	}
	dc_compute_mac(spec, s2c, nonces, want_s);
	if (dc_mac_equal(got_s, want_s) == 0u) {
		errno = EACCES;
		return -1;
	}
	dc_set_auth_timeout(fd, 5);
	return 0;
}

static inline int32_t dc_auth_accept(
	int32_t fd,
	const struct sockaddr_storage *peer_addr,
	const DcAuthSpec *spec,
	const int32_t *existing_fds,
	uint32_t *peer_out)
{
	DcAuthChallenge chal;
	DcAuthResponse resp;
	uint8_t nonces[32], want_c[32], mac_s[32];
	uint32_t crank;
	dc_set_auth_timeout(fd, DC_AUTH_IO_TIMEOUT_SEC);
	memset(&chal, 0, sizeof(chal));
	chal.magic = htonl(DC_AUTH_CHAL_MAGIC);
	chal.server_rank = htonl(spec->rank);
	chal.degree = htonl(spec->degree);
	dc_fill_nonce(chal.nonce_s);
	if (dc_write_full(fd, &chal, sizeof(chal)) != 0 ||
			dc_read_full(fd, &resp, sizeof(resp)) != 0) {
		return -1;
	}
	crank = ntohl(resp.client_rank);
	if (ntohl(resp.magic) != DC_AUTH_RESP_MAGIC || ntohl(resp.server_rank) != spec->rank) {
		errno = EPROTO;
		return -1;
	}
	if (crank <= spec->rank || crank >= spec->degree || existing_fds[crank] >= 0) {
		errno = EPROTO;
		return -1;
	}
	if (dc_peer_addr_allowed(peer_addr, spec, crank) == 0u) {
		errno = EACCES;
		return -1;
	}
	const uint32_t c2s[3] = {1u, crank, spec->rank};
	const uint32_t s2c[3] = {2u, crank, spec->rank};
	memcpy(nonces, chal.nonce_s, sizeof(chal.nonce_s));
	memcpy(nonces + sizeof(chal.nonce_s), resp.nonce_c, sizeof(resp.nonce_c));
	dc_compute_mac(spec, c2s, nonces, want_c);
	if (dc_mac_equal(resp.mac_c, want_c) == 0u) {
		errno = EACCES;
		return -1;
	}
	dc_compute_mac(spec, s2c, nonces, mac_s);
	if (dc_write_full(fd, mac_s, sizeof(mac_s)) != 0) {
		return -1;
	}
	dc_set_auth_timeout(fd, 5);
	*peer_out = crank;
	return 0;
}

#endif

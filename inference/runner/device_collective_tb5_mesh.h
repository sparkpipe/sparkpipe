#ifndef SPARKPIPE_DEVICE_COLLECTIVE_TB5_MESH_H
#define SPARKPIPE_DEVICE_COLLECTIVE_TB5_MESH_H

#include "inference/runner/device_collective_tb5_verbs.h"

static inline void tb5_add_local_ip(Tb5Context *ctx, const char *ip)
{
	if (dc_host_is_wildcard(ip) != 0u || ctx->local_ip_count >= SPARK_DEVICE_COLLECTIVE_MAX_RANKS) {
		return;
	}
	for (uint32_t idx = 0u; idx < ctx->local_ip_count; idx++) {
		if (strcmp(ctx->local_ips[idx], ip) == 0) {
			return;
		}
	}
	tb5_copy_str(ctx->local_ips[ctx->local_ip_count++], 64u, ip);
}

static inline const char *tb5_bracket_end(const char *s, char open_c, char close_c)
{
	const char *p = s != 0 ? strchr(s, open_c) : 0;
	int32_t depth = 1;
	if (p == 0) {
		return 0;
	}
	while (*++p != '\0' && depth > 0) {
		depth += (*p == open_c ? 1 : 0) - (*p == close_c ? 1 : 0);
	}
	return depth == 0 ? p : 0;
}

static inline void tb5_json_field(const char *s, const char *end, const char *key, char *out, size_t cap)
{
	char pat[32];
	const char *hit, *colon, *q;
	size_t idx = 0u;
	out[0] = '\0';
	snprintf(pat, sizeof(pat), "\"%s\"", key);
	hit = strstr(s, pat);
	if (hit == 0 || hit >= end) {
		return;
	}
	colon = strchr(hit + strlen(pat), ':');
	q = (colon != 0 && colon < end) ? strchr(colon + 1, '"') : 0;
	if (q == 0 || q >= end) {
		return;
	}
	for (q++; q < end && *q != '"'; q++) {
		if (idx + 1u < cap) {
			out[idx++] = *q;
		}
	}
	out[idx] = '\0';
}

static inline uint32_t tb5_parse_nodes_arr(
	const char *p, const char *end, char nodes[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2][64])
{
	uint32_t count = 0u;
	while (p != 0 && end != 0 && count < SPARK_DEVICE_COLLECTIVE_MAX_RANKS) {
		p = strchr(p, '{');
		if (p == 0 || p >= end) {
			break;
		}
		const char *oe = tb5_bracket_end(p, '{', '}');
		if (oe == 0 || oe > end) {
			break;
		}
		tb5_json_field(p, oe, "host", nodes[count][0], 64u);
		tb5_json_field(p, oe, "lan_ip", nodes[count][1], 64u);
		if (nodes[count][0][0] != '\0') {
			count++;
		}
		p = oe + 1;
	}
	return count;
}

static inline void tb5_extract_first_ip(const char *p, const char *oe, char out[64])
{
	const char *ips = strstr(p, "\"ips\"");
	out[0] = '\0';
	if (ips == 0 || ips >= oe) {
		return;
	}
	const char *q1 = strchr(ips + 5, '"');
	const char *q2 = q1 != 0 ? strchr(q1 + 1, '"') : 0;
	if (q1 != 0 && q2 != 0 && q2 < oe) {
		size_t len = (size_t)(q2 - (q1 + 1));
		if (len >= 64u) {
			len = 63u;
		}
		memcpy(out, q1 + 1, len);
		out[len] = '\0';
	}
}

static inline uint32_t tb5_parse_node_map(
	const char *json, char nodes[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2][64])
{
	const char *p = strstr(json, "\"nodes\"");
	uint32_t count = tb5_parse_nodes_arr(p, tb5_bracket_end(p, '[', ']'), nodes);
	if (count != 0u) {
		return count;
	}
	p = strstr(json, "\"hosts\"");
	const char *end = tb5_bracket_end(p, '[', ']');
	while (p != 0 && end != 0 && count < SPARK_DEVICE_COLLECTIVE_MAX_RANKS) {
		p = strchr(p, '{');
		if (p == 0 || p >= end) {
			break;
		}
		const char *oe = tb5_bracket_end(p, '{', '}');
		if (oe == 0 || oe > end) {
			break;
		}
		tb5_json_field(p, oe, "ssh", nodes[count][0], 64u);
		tb5_extract_first_ip(p, oe, nodes[count][1]);
		if (nodes[count][0][0] != '\0') {
			count++;
		}
		p = oe + 1;
	}
	return count;
}

static inline const char *tb5_canon_host(
	const char *h, uint32_t node_count, char nodes[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2][64])
{
	for (uint32_t n = 0u; n < node_count; n++) {
		if (nodes[n][1][0] != '\0' && strcmp(nodes[n][1], h) == 0) {
			return nodes[n][0];
		}
	}
	return h;
}

static inline const char *tb5_find_lan_ip(
	const char *host, uint32_t node_count, char nodes[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2][64])
{
	for (uint32_t n = 0u; n < node_count; n++) {
		if (strcmp(nodes[n][0], host) == 0 && nodes[n][1][0] != '\0') {
			return nodes[n][1];
		}
	}
	return 0;
}

static inline void tb5_apply_lan_ips(
	Tb5Context *ctx, const char *const *hosts, uint32_t node_count, char nodes[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2][64])
{
	for (uint32_t r = 0u; r < ctx->degree; r++) {
		const char *lan = tb5_find_lan_ip(hosts[r], node_count, nodes);
		if (lan != 0) {
			tb5_copy_str(ctx->fallback_ips[r], 64u, lan);
			if (r == ctx->rank) {
				tb5_add_local_ip(ctx, lan);
			}
		}
	}
}

static inline void tb5_apply_link_side(Tb5Context *ctx, uint32_t peer, uint32_t side, char ep[6][64])
{
	uint32_t othr = 1u - side;
	if (ep[2u + othr][0] != '\0') {
		tb5_copy_str(ctx->peer_ips[peer], 64u, ep[2u + othr]);
	}
	if (ep[2u + side][0] != '\0') {
		tb5_add_local_ip(ctx, ep[2u + side]);
	}
	if (ep[4u + side][0] != '\0') {
		tb5_copy_str(ctx->rdma_devs[peer], 32u, ep[4u + side]);
	}
}

static inline void tb5_match_link_endpoints(
	Tb5Context *ctx,
	const char *const *hosts,
	uint32_t node_count,
	char nodes[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2][64],
	char ep[6][64])
{
	const char *my_h = tb5_canon_host(hosts[ctx->rank], node_count, nodes);
	for (uint32_t peer = 0u; peer < ctx->degree; peer++) {
		if (peer == ctx->rank) {
			continue;
		}
		const char *peer_h = tb5_canon_host(hosts[peer], node_count, nodes);
		if (strcmp(ep[0], my_h) == 0 && strcmp(ep[1], peer_h) == 0) {
			tb5_apply_link_side(ctx, peer, 0u, ep);
		} else if (strcmp(ep[1], my_h) == 0 && strcmp(ep[0], peer_h) == 0) {
			tb5_apply_link_side(ctx, peer, 1u, ep);
		}
	}
}

static inline void tb5_load_topology_json(Tb5Context *ctx, const char *const *hosts)
{
	const char *env_p = getenv("SPARK_TB5_TOPOLOGY_JSON");
	const char *path = (env_p != 0 && env_p[0] != '\0') ? env_p : "/etc/sparkpipe/m5u_rdma_topology.json";
	FILE *fp = fopen(path, "rb");
	char nodes[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2][64];
	if (fp == 0) {
		return;
	}
	size_t got = fread(ctx->json_scratch, 1u, TB5_JSON_CAP - 1u, fp);
	(void)fclose(fp);
	if (got == 0u) {
		return;
	}
	ctx->json_scratch[got] = '\0';
	uint32_t node_count = tb5_parse_node_map(ctx->json_scratch, nodes);
	tb5_apply_lan_ips(ctx, hosts, node_count, nodes);
	const char *p = strstr(ctx->json_scratch, "\"tb5_links\"");
	const char *arr_end = tb5_bracket_end(p, '[', ']');
	while (p != 0 && arr_end != 0) {
		p = strstr(p, "\"a\"");
		if (p == 0 || p >= arr_end) {
			break;
		}
		const char *b = strstr(p, "\"b\""), *ea = strchr(p, '}');
		const char *eb = b != 0 ? strchr(b, '}') : 0;
		char ep[6][64];
		if (b == 0 || b >= arr_end || ea == 0 || eb == 0) {
			break;
		}
		tb5_json_field(p, ea, "host", ep[0], 64u);
		tb5_json_field(b, eb, "host", ep[1], 64u);
		tb5_json_field(p, ea, "ip", ep[2], 64u);
		tb5_json_field(b, eb, "ip", ep[3], 64u);
		tb5_json_field(p, ea, "rdma", ep[4], 32u);
		tb5_json_field(b, eb, "rdma", ep[5], 32u);
		tb5_match_link_endpoints(ctx, hosts, node_count, nodes, ep);
		p = eb + 1;
	}
}

static inline void tb5_apply_one_chord(Tb5Context *ctx, char *tok)
{
	uint32_t u = 0u, v = 0u;
	char *eq = strchr(tok, '=');
	if (eq == 0 || eq[1] == '\0' || dc_host_is_wildcard(eq + 1) != 0u) {
		return;
	}
	*eq = '\0';
	int32_t matched = strchr(tok, ':') != 0
		? (sscanf(tok, "%u:%u", &u, &v) == 2 && u == ctx->rank)
		: (sscanf(tok, "%u", &v) == 1);
	if (matched != 0 && v < ctx->degree && v != ctx->rank) {
		tb5_copy_str(ctx->peer_ips[v], 64u, eq + 1);
	}
}

static inline void tb5_parse_chord_overrides(Tb5Context *ctx, const char *chords)
{
	while (chords != 0 && *chords != '\0') {
		char tok[128];
		size_t n = 0u;
		while (*chords == ' ' || *chords == ',' || *chords == ';') {
			chords++;
		}
		while (*chords != '\0' && *chords != ',' && *chords != ';' && n + 1u < sizeof(tok)) {
			tok[n++] = *chords++;
		}
		tok[n] = '\0';
		tb5_apply_one_chord(ctx, tok);
	}
}

static inline void tb5_parse_missing_chord(Tb5Context *ctx, const char *env)
{
	uint32_t u = 0u, v = 0u;
	ctx->missing_u = UINT32_MAX;
	ctx->missing_v = UINT32_MAX;
	ctx->relay_count = 0u;
	ctx->relay_index = -1;
	if (env == 0 || env[0] == '\0' || strcmp(env, "none") == 0 || ctx->degree < 3u) {
		return;
	}
	if (sscanf(env, "%u:%u", &u, &v) != 2 || u >= ctx->degree || v >= ctx->degree || u == v) {
		return;
	}
	ctx->missing_u = u < v ? u : v;
	ctx->missing_v = u < v ? v : u;
	for (uint32_t r = 0u; r < ctx->degree; r++) {
		if (r != ctx->missing_u && r != ctx->missing_v) {
			if (r == ctx->rank) {
				ctx->relay_index = (int32_t)ctx->relay_count;
			}
			ctx->relays[ctx->relay_count++] = r;
		}
	}
}

static inline void tb5_parse_env_topology(Tb5Context *ctx, const char *const *hosts)
{
	const char *ft = getenv("SPARK_TB5_FORCE_TCP");
	ctx->force_tcp = (ft != 0 && strcmp(ft, "1") == 0) ? 1u : 0u;
	ctx->local_ip_count = 0u;
	for (uint32_t p = 0u; p < ctx->degree; p++) {
		tb5_copy_str(ctx->peer_ips[p], 64u, hosts[p]);
		tb5_copy_str(ctx->fallback_ips[p], 64u, hosts[p]);
	}
	tb5_load_topology_json(ctx, hosts);
	tb5_add_local_ip(ctx, hosts[ctx->rank]);
	tb5_parse_chord_overrides(ctx, getenv("SPARK_TB5_CHORD_HOSTS"));
	tb5_parse_missing_chord(ctx, getenv("SPARK_TB5_MISSING_CHORD"));
}

static inline void tb5_tune_socket(int32_t fd)
{
	const int32_t one = 1, buf = TB5_SOCK_BUF_BYTES;
	const struct timeval tv = {.tv_sec = 5, .tv_usec = 0};
	(void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, (socklen_t)sizeof(one));
	(void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, (socklen_t)sizeof(buf));
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, (socklen_t)sizeof(buf));
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, (socklen_t)sizeof(tv));
	(void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, (socklen_t)sizeof(tv));
#ifdef SO_NOSIGPIPE
	(void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, (socklen_t)sizeof(one));
#endif
}

static inline int32_t tb5_set_nonblock(int32_t fd, uint32_t enable)
{
	const int32_t flags = fcntl(fd, F_GETFL, 0);
	if (flags < 0) {
		return -1;
	}
	return fcntl(fd, F_SETFL, enable != 0u ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK));
}

static inline int32_t tb5_exchange_bytes(int32_t fd, uint32_t lower, const void *out, void *in, size_t len)
{
	if (lower != 0u) {
		return (dc_write_full(fd, out, len) == 0 && dc_read_full(fd, in, len) == 0) ? 1 : 0;
	}
	return (dc_read_full(fd, in, len) == 0 && dc_write_full(fd, out, len) == 0) ? 1 : 0;
}

static inline int32_t tb5_connect_once(const struct addrinfo *res, int32_t wait_ms)
{
	const int32_t s = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
	int32_t err = 0;
	socklen_t elen = (socklen_t)sizeof(err);
	struct pollfd pfd = {.fd = s, .events = POLLOUT, .revents = 0};
	if (s < 0) {
		return -1;
	}
	(void)tb5_set_nonblock(s, 1u);
	if (connect(s, res->ai_addr, res->ai_addrlen) == 0) {
		(void)tb5_set_nonblock(s, 0u);
		return s;
	}
	if (errno == EINPROGRESS && poll(&pfd, 1u, wait_ms) > 0 &&
			getsockopt(s, SOL_SOCKET, SO_ERROR, &err, &elen) == 0 && err == 0) {
		(void)tb5_set_nonblock(s, 0u);
		return s;
	}
	(void)close(s);
	return -1;
}

static inline int32_t tb5_dial_host(
	const char *host, uint16_t port, uint32_t tries, const DcAuthSpec *auth, uint32_t peer)
{
	struct addrinfo hints, *res = 0;
	char port_str[16];
	int32_t fd = -1;
	memset(&hints, 0, sizeof(hints));
	hints.ai_family = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	snprintf(port_str, sizeof(port_str), "%u", (uint32_t)port);
	if (getaddrinfo(host, port_str, &hints, &res) != 0 || res == 0) {
		return -1;
	}
	for (uint32_t a = 0u; a < tries && fd < 0; a++) {
		fd = tb5_connect_once(res, 350);
		if (fd >= 0) {
			tb5_tune_socket(fd);
			if (dc_auth_dial(fd, auth, peer) != 0) {
				(void)close(fd);
				fd = -1;
			}
		}
		if (fd < 0) {
			usleep(TB5_RETRY_USEC);
		}
	}
	freeaddrinfo(res);
	return fd;
}

static inline int32_t tb5_connect_peer(
	const Tb5Context *ctx, uint32_t peer, uint16_t port, const DcAuthSpec *auth)
{
	const char *host = ctx->peer_ips[peer];
	const char *fb = ctx->fallback_ips[peer];
	uint32_t has_fb = (fb[0] != '\0' && strcmp(host, fb) != 0) ? 1u : 0u;
	int32_t fd = tb5_dial_host(host, port, has_fb != 0u ? 3u : TB5_CONNECT_RETRIES, auth, peer);
	if (fd < 0 && has_fb != 0u) {
		fd = tb5_dial_host(fb, port, TB5_CONNECT_RETRIES, auth, peer);
	}
	return fd;
}

static inline uint32_t tb5_open_listeners(
	const Tb5Context *ctx, uint16_t port, int32_t lfds[SPARK_DEVICE_COLLECTIVE_MAX_RANKS])
{
	uint32_t count = 0u;
	for (uint32_t idx = 0u; idx < ctx->local_ip_count; idx++) {
		int32_t fd = dc_bind_host_flags(ctx->local_ips[idx], port, 32, AI_NUMERICHOST);
		if (fd >= 0) {
			lfds[count++] = fd;
		}
	}
	if (count != 0u) {
		return count;
	}
	for (uint32_t idx = 0u; idx < ctx->local_ip_count; idx++) {
		int32_t fd = dc_bind_host_flags(ctx->local_ips[idx], port, 32, 0);
		if (fd >= 0) {
			lfds[count++] = fd;
		}
	}
	return count;
}

static inline void tb5_close_listeners(int32_t *lfds, uint32_t count)
{
	for (uint32_t idx = 0u; idx < count; idx++) {
		if (lfds[idx] >= 0) {
			(void)close(lfds[idx]);
			lfds[idx] = -1;
		}
	}
}

static inline uint32_t tb5_accept_one_listener(Tb5Context *ctx, int32_t lfd, const DcAuthSpec *auth)
{
	struct sockaddr_storage paddr;
	socklen_t plen = (socklen_t)sizeof(paddr);
	uint32_t peer = UINT32_MAX;
	memset(&paddr, 0, sizeof(paddr));
	int32_t cfd = accept(lfd, (struct sockaddr *)&paddr, &plen);
	if (cfd < 0) {
		return 0u;
	}
	tb5_tune_socket(cfd);
	if (dc_auth_accept(cfd, &paddr, auth, ctx->fds, &peer) != 0 ||
			tb5_is_missing_edge(ctx, ctx->rank, peer) != 0u) {
		(void)close(cfd);
		return 0u;
	}
	ctx->fds[peer] = cfd;
	return 1u;
}

static inline SparkStatus tb5_accept_mesh_peers(
	Tb5Context *ctx, const int32_t *lfds, uint32_t lcount, uint32_t expected, const DcAuthSpec *auth)
{
	const uint64_t deadline = tb5_now_ms() + UINT64_C(15000);
	uint32_t got = 0u;
	while (got < expected) {
		struct pollfd pfds[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
		for (uint32_t i = 0u; i < lcount; i++) {
			pfds[i] = (struct pollfd){.fd = lfds[i], .events = POLLIN, .revents = 0};
		}
		int32_t ready = poll(pfds, lcount, 500);
		if (ready < 0 && errno == EINTR) {
			continue;
		}
		if (ready < 0 || tb5_now_ms() >= deadline) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		for (uint32_t i = 0u; i < lcount && got < expected; i++) {
			if ((pfds[i].revents & POLLIN) != 0) {
				got += tb5_accept_one_listener(ctx, lfds[i], auth);
			}
		}
	}
	return SPARK_STATUS_OK;
}

static inline int32_t tb5_setup_rdma_qp(
	const Tb5VerbsApi *a, Tb5RdmaPeer *rp, const Tb5RdmaWire *loc, const Tb5RdmaWire *rem, uint32_t psn)
{
	if (tb5_transition_rc_qp(a, rp, loc, rem, psn) != 0) {
		return -1;
	}
	for (uint32_t s = 0u; s < TB5_RDMA_RQ_SLOTS; s++) {
		if (tb5_post_recv(a, rp, s) != 0) {
			return -1;
		}
	}
	return 0;
}

static inline void tb5_negotiate_rdma_peer(Tb5Context *ctx, uint32_t peer)
{
	const Tb5VerbsApi *a = &ctx->verbs;
	Tb5RdmaPeer *rp = &ctx->rdma[peer];
	Tb5RdmaWire loc = {.magic = htonl(TB5_RDMA_MAGIC)}, rem = {0};
	const uint32_t psn = 7u, lower = ctx->rank < peer ? 1u : 0u;
	uint8_t rdy_out, rdy_in = 0u, ok_out, ok_in = 0u;
	if (a->ok != 0u && ctx->force_tcp == 0u) {
		(void)tb5_init_peer_verbs(ctx, peer, psn, &loc);
	}
	int32_t wire_ok = (tb5_exchange_bytes(ctx->fds[peer], lower, &loc, &rem, sizeof(loc)) != 0 &&
		ntohl(rem.magic) == TB5_RDMA_MAGIC && loc.ok != 0u && rem.ok != 0u) ? 1 : 0;
	if (wire_ok == 0) {
		tb5_free_rdma_peer(a, rp);
		return;
	}
	int32_t qp_ok = tb5_setup_rdma_qp(a, rp, &loc, &rem, psn) == 0 ? 1 : 0;
	rdy_out = (uint8_t)(qp_ok != 0 ? 0x52u : 0u);
	if (tb5_exchange_bytes(ctx->fds[peer], lower, &rdy_out, &rdy_in, 1u) == 0 ||
			qp_ok == 0 || rdy_in != 0x52u) {
		tb5_free_rdma_peer(a, rp);
		return;
	}
	ok_out = (uint8_t)(tb5_verify_rdma_ping(a, rp) != 0 ? 1u : 0u);
	if (tb5_exchange_bytes(ctx->fds[peer], lower, &ok_out, &ok_in, 1u) == 0 ||
			ok_out == 0u || ok_in == 0u) {
		tb5_free_rdma_peer(a, rp);
		return;
	}
	rp->active = 1u;
}

#endif

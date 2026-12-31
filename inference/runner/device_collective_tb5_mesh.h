#ifndef SPARKPIPE_DEVICE_COLLECTIVE_TB5_MESH_H
#define SPARKPIPE_DEVICE_COLLECTIVE_TB5_MESH_H
#include "inference/runner/device_collective_tb5_verbs.h"

static inline void tb5_add_local_ip(Tb5Context *ctx, const char *ip)
{
    if (dc_host_is_wildcard(ip) || ctx->local_ip_count >= SPARK_DEVICE_COLLECTIVE_MAX_RANKS)
        return;
    SP_FOR(i, ctx->local_ip_count)
        if (!strcmp(ctx->local_ips[i], ip))
            return;
    tb5_copy_str(ctx->local_ips[ctx->local_ip_count++], 64u, ip);
}

static inline const char *tb5_bracket_end(const char *s, char oc, char cc)
{
    const char *p = s ? strchr(s, oc) : 0;
    if (!p)
        return 0;
    int32_t d = 1;
    while (*++p && d > 0)
        d += (*p == oc) - (*p == cc);
    return d ? 0 : p;
}

static inline void tb5_json_field(const char *s, const char *end, const char *key, char *out, size_t cap)
{
    char pat[32];
    out[0] = '\0';
    SP_SN(pat, "\"%s\"", key);
    const char *hit = strstr(s, pat);
    const char *col = (hit && hit < end) ? strchr(hit + strlen(pat), ':') : 0;
    const char *q = (col && col < end) ? strchr(col + 1, '"') : 0;
    if (!q || q >= end)
        return;
    size_t idx = 0u;
    for (q++; q < end && *q != '"'; q++)
        if (idx + 1u < cap)
            out[idx++] = *q;
    out[idx] = '\0';
}

static inline void tb5_first_ip(const char *p, const char *oe, char out[64])
{
    const char *ips = strstr(p, "\"ips\"");
    const char *q1 = (ips && ips < oe) ? strchr(ips + 5, '"') : 0, *q2 = q1 ? strchr(q1 + 1, '"') : 0;
    out[0] = '\0';
    if (q1 && q2 && q2 < oe) {
        size_t l = (size_t)(q2 - q1 - 1) < 63u ? (size_t)(q2 - q1 - 1) : 63u;
        memcpy(out, q1 + 1, l);
        out[l] = '\0';
    }
}

static inline uint32_t tb5_parse_obj_list(
    const char *p, const char *end, uint32_t alt, char nodes[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2][64])
{
    uint32_t n = 0u;
    while (p && end && n < SPARK_DEVICE_COLLECTIVE_MAX_RANKS) {
        p = strchr(p, '{');
        const char *oe = (p && p < end) ? tb5_bracket_end(p, '{', '}') : 0;
        if (!oe || oe > end)
            break;
        tb5_json_field(p, oe, alt ? "ssh" : "host", nodes[n][0], 64u);
        if (alt)
            tb5_first_ip(p, oe, nodes[n][1]);
        else
            tb5_json_field(p, oe, "lan_ip", nodes[n][1], 64u);
        n += nodes[n][0][0] != '\0';
        p = oe + 1;
    }
    return n;
}

static inline const char *tb5_canon_host(
    const char *h, uint32_t cnt, char nodes[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2][64])
{
    SP_FOR(n, cnt)
        if (nodes[n][1][0] && !strcmp(nodes[n][1], h))
            return nodes[n][0];
    return h;
}

static inline void tb5_apply_link_side(Tb5Context *ctx, uint32_t peer, uint32_t s, char ep[6][64])
{
    if (ep[3u - s][0])
        tb5_copy_str(ctx->peer_ips[peer], 64u, ep[3u - s]);
    if (ep[2u + s][0])
        tb5_add_local_ip(ctx, ep[2u + s]);
    if (ep[4u + s][0])
        tb5_copy_str(ctx->rdma_devs[peer], 32u, ep[4u + s]);
}

static inline void tb5_match_link_endpoints(Tb5Context *ctx, const char *const *hosts,
    uint32_t cnt, char nodes[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2][64], char ep[6][64])
{
    const char *mh = tb5_canon_host(hosts[ctx->rank], cnt, nodes);
    SP_FOR(peer, ctx->degree) {
        if (peer == ctx->rank)
            continue;
        const char *ph = tb5_canon_host(hosts[peer], cnt, nodes);
        if (!strcmp(ep[0], mh) && !strcmp(ep[1], ph))
            tb5_apply_link_side(ctx, peer, 0u, ep);
        else if (!strcmp(ep[1], mh) && !strcmp(ep[0], ph))
            tb5_apply_link_side(ctx, peer, 1u, ep);
    }
}

static inline void tb5_scan_links(
    Tb5Context *ctx, const char *const *hosts, uint32_t cnt, char nodes[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2][64])
{
    const char *p = strstr(ctx->json_scratch, "\"tb5_links\""), *ae = tb5_bracket_end(p, '[', ']');
    static const char *const ks[3] = {"host", "ip", "rdma"};
    while (p && ae) {
        p = strstr(p, "\"a\"");
        if (!p || p >= ae)
            break;
        const char *b = strstr(p, "\"b\""), *ea = strchr(p, '}'), *eb = b ? strchr(b, '}') : 0;
        if (!b || b >= ae || !ea || !eb)
            break;
        char ep[6][64];
        SP_FOR(k, 3u) {
            tb5_json_field(p, ea, ks[k], ep[2u * k], 64u >> (k == 2u));
            tb5_json_field(b, eb, ks[k], ep[2u * k + 1u], 64u >> (k == 2u));
        }
        tb5_match_link_endpoints(ctx, hosts, cnt, nodes, ep);
        p = eb + 1;
    }
}

static inline void tb5_load_topology_json(Tb5Context *ctx, const char *const *hosts)
{
    const char *ev = getenv("SPARK_TB5_TOPOLOGY_JSON");
    FILE *fp = fopen((ev && *ev) ? ev : "/etc/sparkpipe/m5u_rdma_topology.json", "rb");
    if (!fp)
        return;
    size_t got = fread(ctx->json_scratch, 1u, TB5_JSON_CAP - 1u, fp);
    fclose(fp);
    if (!got)
        return;
    ctx->json_scratch[got] = '\0';
    char nodes[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2][64];
    const char *np = strstr(ctx->json_scratch, "\"nodes\""), *hp = strstr(ctx->json_scratch, "\"hosts\"");
    uint32_t cnt = tb5_parse_obj_list(np, tb5_bracket_end(np, '[', ']'), 0u, nodes);
    if (!cnt)
        cnt = tb5_parse_obj_list(hp, tb5_bracket_end(hp, '[', ']'), 1u, nodes);
    SP_FOR(r, ctx->degree)
        SP_FOR(n, cnt)
            if (!strcmp(nodes[n][0], hosts[r]) && nodes[n][1][0]) {
                tb5_copy_str(ctx->fallback_ips[r], 64u, nodes[n][1]);
                if (r == ctx->rank)
                    tb5_add_local_ip(ctx, nodes[n][1]);
                break;
            }
    tb5_scan_links(ctx, hosts, cnt, nodes);
}

static inline void tb5_apply_one_chord(Tb5Context *ctx, char *tok)
{
	uint32_t u = 0u, v = 0u;
	char *eq = strchr(tok, '=');
	if (!eq || !eq[1] || dc_host_is_wildcard(eq + 1))
		return;
	*eq = '\0';
	int32_t ok = strchr(tok, ':')
		? (sscanf(tok, "%u:%u", &u, &v) == 2 && u == ctx->rank)
		: (sscanf(tok, "%u", &v) == 1);
	if (ok && v < ctx->degree && v != ctx->rank)
		tb5_copy_str(ctx->peer_ips[v], 64u, eq + 1);
}

static inline void tb5_parse_chord_overrides(Tb5Context *ctx, const char *chords)
{
	while (chords && *chords) {
		char tok[128];
		size_t n = 0u;
		while (*chords == ' ' || *chords == ',' || *chords == ';')
			chords++;
		while (*chords && *chords != ',' && *chords != ';' && n + 1u < sizeof tok)
			tok[n++] = *chords++;
		tok[n] = '\0';
		tb5_apply_one_chord(ctx, tok);
	}
}

static inline void tb5_parse_missing_chord(Tb5Context *ctx, const char *env)
{
	uint32_t u = 0u, v = 0u;
	ctx->missing_u = ctx->missing_v = UINT32_MAX;
	ctx->relay_count = 0u;
	ctx->relay_index = -1;
	if (!env || !*env || !strcmp(env, "none") || ctx->degree < 3u)
		return;
	if (sscanf(env, "%u:%u", &u, &v) != 2 || u >= ctx->degree || v >= ctx->degree || u == v)
		return;
	ctx->missing_u = u < v ? u : v;
	ctx->missing_v = u < v ? v : u;
	SP_FOR(r, ctx->degree) {
		if (r != ctx->missing_u && r != ctx->missing_v) {
			if (r == ctx->rank)
				ctx->relay_index = (int32_t)ctx->relay_count;
			ctx->relays[ctx->relay_count++] = r;
		}
	}
}

#define tb5_exchange_bytes(fd, lw, o, i, n) \
    ((lw) ? (!dc_write_full((fd), (o), (n)) && !dc_read_full((fd), (i), (n))) \
          : (!dc_read_full((fd), (i), (n)) && !dc_write_full((fd), (o), (n))))

static inline int32_t tb5_connect_peer(const Tb5Context *ctx, uint32_t peer, uint16_t port, const DcAuthSpec *auth)
{
	const char *h = ctx->peer_ips[peer], *fb = ctx->fallback_ips[peer];
	uint32_t has_fb = fb[0] && strcmp(h, fb);
	int32_t fd = dc_dial_host(h, port, has_fb ? 3u : TB5_CONNECT_RETRIES, auth, peer);
	return (fd < 0 && has_fb) ? dc_dial_host(fb, port, TB5_CONNECT_RETRIES, auth, peer) : fd;
}

static inline uint32_t tb5_open_listeners(const Tb5Context *ctx, uint16_t port,
	int32_t lfds[SPARK_DEVICE_COLLECTIVE_MAX_RANKS])
{
	uint32_t n = 0u;
	for (int32_t pass = 0; pass < 2 && !n; pass++) {
		SP_FOR(i, ctx->local_ip_count) {
			int32_t fd = dc_bind_host_flags(ctx->local_ips[i], port, 32, pass ? 0 : AI_NUMERICHOST);
			if (fd >= 0)
				lfds[n++] = fd;
		}
	}
	return n;
}

#define tb5_close_listeners(lf, n) do { \
    SP_FOR(i_, (n)) if ((lf)[i_] >= 0) { \
        close((lf)[i_]); \
        (lf)[i_] = -1; \
    } \
} while (0)

static inline uint32_t tb5_accept_one(Tb5Context *ctx, int32_t lfd, const DcAuthSpec *auth)
{
	struct sockaddr_storage pa;
	socklen_t pl = sizeof pa;
	uint32_t peer = UINT32_MAX;
	SP_Z0(pa);
	int32_t cfd = accept(lfd, (struct sockaddr *)&pa, &pl);
	if (cfd < 0)
		return 0u;
	dc_tune_sock(cfd);
	if (dc_auth_accept(cfd, &pa, auth, ctx->fds, &peer) || tb5_is_missing_edge(ctx, ctx->rank, peer)) {
		close(cfd);
		return 0u;
	}
	ctx->fds[peer] = cfd;
	return 1u;
}

static inline SparkStatus tb5_accept_mesh_peers(Tb5Context *ctx, const int32_t *lfds,
	uint32_t lcount, uint32_t expected, const DcAuthSpec *auth)
{
	uint64_t dl = dc_now_ms() + 15000ULL;
	uint32_t got = 0u;
	while (got < expected) {
		struct pollfd pfds[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
		SP_FOR(i, lcount)
			pfds[i] = (struct pollfd){.fd = lfds[i], .events = POLLIN};
		int32_t rdy = poll(pfds, lcount, 500);
		if (rdy < 0 && errno == EINTR)
			continue;
		if (rdy < 0 || dc_now_ms() >= dl)
			DC_IOF();
		for (uint32_t i = 0u; i < lcount && got < expected; i++) {
			if (pfds[i].revents & POLLIN)
				got += tb5_accept_one(ctx, lfds[i], auth);
		}
	}
	return SPARK_STATUS_OK;
}

static inline void tb5_negotiate_rdma_peer(Tb5Context *ctx, uint32_t peer)
{
    const Tb5VerbsApi *a = &ctx->verbs;
    Tb5RdmaPeer *rp = &ctx->rdma[peer];
    Tb5RdmaWire loc = {.magic = htonl(TB5_RDMA_MAGIC)}, rem = {0};
    uint32_t psn = 7u, low = ctx->rank < peer;
    uint8_t ro = 0x52u, ri = 0u, oo, oi = 0u;
    if (a->ok && !ctx->force_tcp)
        tb5_init_peer_verbs(ctx, peer, psn, &loc);
    if (!tb5_exchange_bytes(ctx->fds[peer], low, &loc, &rem, sizeof loc) ||
        ntohl(rem.magic) != TB5_RDMA_MAGIC || !loc.ok || !rem.ok)
        return tb5_free_rdma_peer(a, rp);
    if (tb5_transition_rc_qp(a, rp, &loc, &rem, psn))
        ro = 0u;
    SP_FOR(s, TB5_RDMA_RQ_SLOTS)
        if (ro && tb5_post_recv(a, rp, s))
            ro = 0u;
    if (!tb5_exchange_bytes(ctx->fds[peer], low, &ro, &ri, 1u) || !ro || ri != 0x52u)
        return tb5_free_rdma_peer(a, rp);
    oo = (uint8_t)(tb5_verify_rdma_ping(a, rp) != 0);
    if (!tb5_exchange_bytes(ctx->fds[peer], low, &oo, &oi, 1u) || !oo || !oi)
        return tb5_free_rdma_peer(a, rp);
    rp->active = 1u;
}
#endif

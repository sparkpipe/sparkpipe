#include <signal.h>

#include "sparkpipe_registrar_wire.h"

static int32_t proc_not_zombie(pid_t pid)
{
    char path[64];
    char line[1024];
    char state = 'R';
    FILE *f;
    snprintf(path, sizeof(path), "/proc/%" PRId64 "/stat", (int64_t)pid);
    f = fopen(path, "r");
    if (f == NULL) return 0;
    memset(line, 0, sizeof(line));
    if (fgets(line, sizeof(line), f) != NULL) {
        char *cp = strrchr(line, ')');
        if (cp != NULL && cp[1] != '\0' && cp[2] != '\0') state = cp[2];
    }
    fclose(f);
    return state != 'Z' ? 1 : 0;
}

static int32_t proc_alive_and_matching(pid_t pid)
{
    char path[64];
    char link[PATH_MAX];
    ssize_t n;
    const char *base;
    if (cfg.deployment_cwd[0] == '\0' || !proc_not_zombie(pid)) return 0;
    snprintf(path, sizeof(path), "/proc/%" PRId64 "/exe", (int64_t)pid);
    n = readlink(path, link, sizeof(link) - 1u);
    if (n < 0) return 0;
    link[n] = '\0';
    base = strrchr(link, '/');
    base = base != NULL ? base + 1 : link;
    if (strcmp(base, cfg.daemon_name) != 0) return 0;
    snprintf(path, sizeof(path), "/proc/%" PRId64 "/cwd", (int64_t)pid);
    n = readlink(path, link, sizeof(link) - 1u);
    if (n < 0) return 0;
    link[n] = '\0';
    return strcmp(link, cfg.deployment_cwd) == 0 ? 1 : 0;
}

static int32_t parse_proc_pid(const char *name, pid_t *pid_out)
{
    char *pend = NULL;
    int64_t pv;
    if (name[0] < '0' || name[0] > '9') return 0;
    errno = 0;
    pv = (int64_t)strtoll(name, &pend, 10);
    if (errno != 0 || pend == name || *pend != '\0') return 0;
    if (pv <= 0 || pv > INT32_MAX) return 0;
    *pid_out = (pid_t)pv;
    return 1;
}

static int32_t collect_matching_procs(pid_t found[SPARK_REGISTRAR_MAX_STALE])
{
    int32_t count = 0;
    DIR *dir = opendir("/proc");
    if (dir == NULL) return 0;
    for (;;) {
        struct dirent *de = readdir(dir);
        pid_t pid = 0;
        if (de == NULL) break;
        if (!parse_proc_pid(de->d_name, &pid) || pid == getpid()) continue;
        if (proc_alive_and_matching(pid) && count < SPARK_REGISTRAR_MAX_STALE) found[count++] = pid;
    }
    closedir(dir);
    return count;
}

static int32_t stale_pid_known(pid_t pid)
{
    int32_t j;
    for (j = 0; j < st.stale_count; j++)
        if (st.stale[j].pid == pid) return 1;
    return 0;
}

static void register_new_stale(
    const pid_t *found,
    int32_t found_count,
    int64_t now)
{
    int32_t i;
    for (i = 0; i < found_count; i++) {
        stale_entry *e;
        int32_t was_killed;
        if (stale_pid_known(found[i])) continue;
        if (st.stale_count >= SPARK_REGISTRAR_MAX_STALE) break;
        e = &st.stale[st.stale_count++];
        e->pid = found[i];
        e->immune = 0;
        e->immune_logged = 0;
        e->term_deadline_ms = now + cfg.term_wait_ms;
        log_line("stale rank=%d pid=%" PRId64 " cwd=%s daemon=%s",
            cfg.rank, (int64_t)e->pid, cfg.deployment_cwd, cfg.daemon_name);
        was_killed = kill(e->pid, SIGTERM) == 0 ? 1 : 0;
        log_line("stale_term rank=%d pid=%" PRId64 " sent=%d",
            cfg.rank, (int64_t)e->pid, was_killed);
    }
}

static void prune_or_mark_stale(int64_t now)
{
    int32_t j;
    for (j = st.stale_count - 1; j >= 0; j--) {
        if (!proc_alive_and_matching(st.stale[j].pid)) {
            log_line("stale_clear rank=%d pid=%" PRId64,
                cfg.rank, (int64_t)st.stale[j].pid);
            memmove(&st.stale[j], &st.stale[j + 1],
                sizeof(stale_entry) * (size_t)(st.stale_count - j - 1));
            st.stale_count--;
        } else if (now >= st.stale[j].term_deadline_ms) {
            st.stale[j].immune = 1;
            if (!st.stale[j].immune_logged) {
                st.stale[j].immune_logged = 1;
                log_line("stale_immune rank=%d pid=%" PRId64
                         " term_wait_ms=%" PRId64 " action=operator_required",
                    cfg.rank, (int64_t)st.stale[j].pid, cfg.term_wait_ms);
            }
        }
    }
}

static void stale_scan(int64_t now)
{
    pid_t found[SPARK_REGISTRAR_MAX_STALE];
    int32_t found_count, j;
    if (cfg.deployment_cwd[0] == '\0') return;
    found_count = collect_matching_procs(found);
    register_new_stale(found, found_count, now);
    prune_or_mark_stale(now);
    st.my_stale_pid = st.stale_count > 0 ? st.stale[0].pid : 0;
    st.my_stale_immune = 0;
    for (j = 0; j < st.stale_count; j++)
        if (st.stale[j].immune) st.my_stale_immune = 1;
}

static int32_t three_levels_met(void)
{
    int32_t r;
    if (st.my_view != cfg.expected_mask || st.my_stale_pid != 0) return 0;
    for (r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r] || r == cfg.rank) continue;
        if (!st.peer_view_seen[r] || st.peer_view[r] != cfg.expected_mask) return 0;
        if (!st.peer_stale_seen[r] || st.peer_stale[r] != 0) return 0;
    }
    return 1;
}

static int32_t poll_writable_until(int32_t fd, int64_t deadline_ms)
{
    int64_t rem = deadline_ms - now_ms();
    struct pollfd pfd = {.fd = fd, .events = POLLOUT, .revents = 0};
    if (rem <= 0) return -1;
    if (poll(&pfd, 1u, (int32_t)rem) <= 0 || (pfd.revents & POLLOUT) == 0) return -1;
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return -1;
    return 0;
}

static int32_t write_all_fd(
    int32_t fd,
    const char *buf,
    size_t len,
    int64_t deadline_ms)
{
    size_t sent = 0u;
    while (sent < len) {
        ssize_t n = write(fd, buf + sent, len - sent);
        if (n > 0) {
            sent += (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (poll_writable_until(fd, deadline_ms) != 0) return -1;
            continue;
        }
        return -1;
    }
    return 0;
}

static int32_t socket_connect_ok(int32_t fd, int64_t deadline_ms)
{
    int32_t err = 0;
    socklen_t elen = sizeof(err);
    if (poll_writable_until(fd, deadline_ms) != 0) return 0;
    if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &elen) != 0) return 0;
    return err == 0 ? 1 : 0;
}

static int32_t send_go_once(int32_t peer_rank, int64_t deadline_ms)
{
    conn *c;
    char payload[64];
    char msg[SPARK_REGISTRAR_MSG_MAX];
    if ((st.go_sent & (1ULL << peer_rank)) != 0u) return 0;
    c = conn_slot();
    if (c == NULL || dial_peer(peer_rank, deadline_ms, c) != 0) return -1;
    snprintf(payload, sizeof(payload), "%s %d", SPARK_REGISTRAR_GO_WIRE, cfg.rank);
    sign_and_frame(payload, msg, sizeof(msg));
    if (!socket_connect_ok(c->fd, deadline_ms) ||
        write_all_fd(c->fd, msg, strlen(msg), deadline_ms) != 0) {
        conn_close(c);
        return -1;
    }
    st.go_sent |= 1ULL << peer_rank;
    conn_close(c);
    return 0;
}

static int32_t go_relay_pass(int64_t base_ms)
{
    int32_t gained = 0, r;
    for (r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r] || r == cfg.rank) continue;
        if ((st.go_sent & (1ULL << r)) == 0u && send_go_once(r, base_ms + 300) == 0) gained++;
    }
    return gained;
}

static void go_relay(int64_t now)
{
    int32_t sent = 0, need = 0, r, attempt;
    for (r = 0; r < cfg.member_count; r++)
        if (cfg.is_expected[r] && r != cfg.rank) need++;
    for (attempt = 0; attempt < 3 && sent < need; attempt++)
        sent += go_relay_pass(attempt == 0 ? now : now_ms());
    log_line("relay_go rank=%d sent=%d members=%d",
        cfg.rank, sent, cfg.member_count);
}

static int32_t peer_has_full_view(int32_t r)
{
    if (r == cfg.rank) return st.my_view == cfg.expected_mask ? 1 : 0;
    return (st.peer_view_seen[r] && st.peer_view[r] == cfg.expected_mask) ? 1 : 0;
}

static int32_t peer_is_stale_clear(int32_t r)
{
    if (r == cfg.rank) return 0;
    return (st.peer_stale_seen[r] && st.peer_stale[r] == 0) ? 1 : 0;
}

static void print_fail_summary(int64_t elapsed, int32_t go_wait)
{
    int32_t expected_count = 0, view_count = 0, peer_views = 0, stale_clear = 0, r;
    for (r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r]) continue;
        expected_count++;
        view_count += (st.my_view & (1ULL << r)) != 0u ? 1 : 0;
        peer_views += peer_has_full_view(r);
        stale_clear += peer_is_stale_clear(r);
    }
    log_prefix();
    printf("REGISTRAR FAIL rank=%d host=%s after_ms=%" PRId64
           " view=%d/%d peer_views=%d/%d"
           " stale_clear=%d/%d go_wait=%d\n",
        cfg.rank, cfg.hosts[cfg.rank], elapsed,
        view_count, expected_count, peer_views, expected_count,
        st.my_stale_pid == 0 ? stale_clear + 1 : stale_clear,
        expected_count, go_wait);
    fflush(stdout);
}

static void append_fail_views(char *line, size_t line_sz, size_t *used)
{
    char set_text[512];
    uint64_t missing = cfg.expected_mask & ~st.my_view;
    int32_t partial = 0, r;
    if (missing != 0u) {
        format_set(missing, set_text, sizeof(set_text));
        append_fmt(line, line_sz, used, "MISSING: %s ", set_text);
    }
    append_fmt(line, line_sz, used, "PARTIAL-VIEW:");
    for (r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r] || r == cfg.rank || !st.peer_view_seen[r]) continue;
        if (st.peer_view[r] == cfg.expected_mask) continue;
        format_set(st.peer_view[r], set_text, sizeof(set_text));
        append_fmt(line, line_sz, used, " %d->%s", r, set_text);
        partial = 1;
    }
    if (!partial) append_fmt(line, line_sz, used, " none");
}

static void append_fail_stale_kind(
    char *line,
    size_t line_sz,
    size_t *used,
    const char *header,
    int32_t want_immune)
{
    int32_t listed = 0, r;
    append_fmt(line, line_sz, used, " %s", header);
    if (st.my_stale_pid != 0 && (st.my_stale_immune != 0) == (want_immune != 0)) {
        append_fmt(line, line_sz, used, " %d->%" PRId64,
            cfg.rank, (int64_t)st.my_stale_pid);
        listed = 1;
    }
    for (r = 0; r < cfg.member_count; r++) {
        if (!cfg.is_expected[r] || r == cfg.rank) continue;
        if (!st.peer_stale_seen[r] || st.peer_stale[r] == 0) continue;
        if ((st.peer_stale_immune[r] != 0) != (want_immune != 0)) continue;
        append_fmt(line, line_sz, used, " %d->%" PRId64,
            r, (int64_t)st.peer_stale[r]);
        listed = 1;
    }
    if (!listed) append_fmt(line, line_sz, used, " none");
}

static void fail_loud(int64_t elapsed, int32_t go_wait)
{
    char line[2048];
    size_t used = 0u;
    print_fail_summary(elapsed, go_wait);
    append_fmt(line, sizeof(line), &used, "FAIL_DIFF rank=%d ", cfg.rank);
    append_fail_views(line, sizeof(line), &used);
    append_fail_stale_kind(line, sizeof(line), &used, "STALE:", 0);
    append_fail_stale_kind(line, sizeof(line), &used, "STALE-IMMUNE:", 1);
    log_prefix();
    printf("REGISTRAR %s\n", line);
    fflush(stdout);
}

static void verify_cleanslate_proc(void)
{
    DIR *procd;
    if (cfg.deployment_cwd[0] == '\0') return;
    procd = opendir("/proc");
    if (procd == NULL) {
        log_line("fatal rank=%d /proc_unavailable cleanslate cannot be "
                 "verified; refusing to run", cfg.rank);
        exit(2);
    }
    closedir(procd);
}

static void init_registrar(int32_t argc, char **argv)
{
    char members_text[1024];
    const char *cs;
    int32_t i;
    signal(SIGPIPE, SIG_IGN);
    parse_args(argc, argv);
    load_hmac_key();
    memset(&st, 0, sizeof(st));
    st.listen_fd = -1;
    for (i = 0; i < SPARK_REGISTRAR_MAX_CONNS; i++)
        st.conns[i].fd = -1;
    open_listen();
    verify_cleanslate_proc();
    st.my_view = 1ULL << cfg.rank;
    format_set(cfg.expected_mask, members_text, sizeof(members_text));
    cs = cfg.deployment_cwd[0] != '\0' ? "enabled" : "disabled";
    log_line("start rank=%d host=%s port=%d leader=%d"
             " expected=%s deployment_cwd=%s daemon=%s cleanslate=%s "
             "announce_ms=%" PRId64 " timeout_ms=%" PRId64 " term_wait_ms=%" PRId64,
        cfg.rank, cfg.hosts[cfg.rank], cfg.ports[cfg.rank],
        cfg.leader_rank, members_text, cfg.deployment_cwd,
        cfg.daemon_name, cs,
        cfg.announce_ms, cfg.timeout_ms, cfg.term_wait_ms);
}

static int32_t has_live_client_conn(int32_t rank)
{
    int32_t i;
    for (i = 0; i < SPARK_REGISTRAR_MAX_CONNS; i++) {
        conn *c = &st.conns[i];
        if (c->fd >= 0 && c->is_client && c->peer == rank) return 1;
    }
    return 0;
}

static void dial_missing_peers(int64_t now)
{
    int32_t r;
    for (r = 0; r < cfg.member_count; r++) {
        conn *c;
        if (!cfg.is_expected[r] || r == cfg.rank || has_live_client_conn(r)) continue;
        c = conn_slot();
        if (c == NULL) continue;
        (void)dial_peer(r, now + 750, c);
    }
}

static int32_t handle_three_levels_met(int64_t now)
{
    const char *cs = cfg.deployment_cwd[0] != '\0' ? "enabled" : "disabled";
    if (cfg.rank == cfg.leader_rank) {
        char text[512];
        format_set(cfg.expected_mask, text, sizeof(text));
        log_line("GO rank=%d leader=%d levels=3/3 cleanslate=%s "
                 "expected=%s", cfg.rank, cfg.leader_rank, cs, text);
        go_relay(now);
        log_line("exit rank=%d status=0", cfg.rank);
        return 0;
    }
    if (!st.ready_logged) {
        st.ready_logged = 1;
        log_line("ready rank=%d levels=3/3 cleanslate=%s waiting_go "
                 "leader=%d", cfg.rank, cs, cfg.leader_rank);
    }
    return -1;
}

static int32_t check_ready_or_exit(int64_t now, int64_t elapsed)
{
    if (!st.go_received && three_levels_met()) {
        int32_t done = handle_three_levels_met(now);
        if (done >= 0) return done;
    }
    if (st.go_received) {
        log_line("GO rank=%d by=%d", cfg.rank, st.go_from);
        go_relay(now);
        log_line("exit rank=%d status=0", cfg.rank);
        return 0;
    }
    if (elapsed >= cfg.timeout_ms) {
        fail_loud(elapsed, st.ready_logged);
        log_line("exit rank=%d status=1", cfg.rank);
        return 1;
    }
    return -1;
}

static int32_t build_poll_set(struct pollfd *pfds, conn **mapping, int64_t now)
{
    int32_t n = 0, i;
    pfds[n].fd = st.listen_fd;
    pfds[n].events = POLLIN;
    pfds[n].revents = 0;
    n++;
    for (i = 0; i < SPARK_REGISTRAR_MAX_CONNS; i++) {
        conn *c = &st.conns[i];
        int16_t events = POLLIN;
        if (c->fd < 0) continue;
        if (now >= c->deadline_ms) {
            conn_close(c);
            continue;
        }
        if (c->is_client && !c->sent_announce) events = POLLOUT;
        pfds[n].fd = c->fd;
        pfds[n].events = (int16_t)(events | POLLHUP | POLLERR | POLLNVAL);
        pfds[n].revents = 0;
        mapping[n] = c;
        n++;
    }
    return n;
}

static void client_send_announce(conn *c)
{
    int32_t err = 0;
    socklen_t elen = sizeof(err);
    char msg[SPARK_REGISTRAR_MSG_MAX];
    getsockopt(c->fd, SOL_SOCKET, SO_ERROR, &err, &elen);
    if (err != 0) {
        conn_close(c);
        return;
    }
    compose_announce(msg, sizeof(msg));
    if (write_all_fd(c->fd, msg, strlen(msg), now_ms() + 300) != 0) {
        conn_close(c);
        return;
    }
    c->sent_announce = 1;
    c->len = 0u;
    c->deadline_ms = now_ms() + 750;
}

static void finish_conn_line(conn *c, int32_t is_server)
{
    parse_line(c->buf);
    if (is_server) {
        char reply[SPARK_REGISTRAR_MSG_MAX];
        compose_announce(reply, sizeof(reply));
        (void)write_all_fd(c->fd, reply, strlen(reply), now_ms() + 300);
    }
    conn_close(c);
}

static void read_conn_line(conn *c, int32_t is_server)
{
    char chunk[SPARK_REGISTRAR_MSG_MAX];
    ssize_t r = read(c->fd, chunk, sizeof(chunk) - 1u);
    ssize_t space;
    char *nl;
    if (r < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) return;
        conn_close(c);
        return;
    }
    if (r == 0) {
        if (!is_server && c->len > 0u) {
            c->buf[c->len] = '\0';
            parse_line(c->buf);
        }
        conn_close(c);
        return;
    }
    space = (ssize_t)sizeof(c->buf) - (ssize_t)c->len - 1;
    if (r > space) r = space;
    memcpy(c->buf + c->len, chunk, (size_t)r);
    c->len += (size_t)r;
    c->buf[c->len] = '\0';
    nl = strchr(c->buf, '\n');
    if (nl != NULL) {
        *nl = '\0';
        finish_conn_line(c, is_server);
    } else if (c->len >= sizeof(c->buf) - 1u)
        conn_close(c);
}

static void handle_client_event(conn *c, int16_t re)
{
    if ((re & POLLOUT) != 0 && !c->sent_announce) {
        client_send_announce(c);
        return;
    }
    if ((re & POLLIN) != 0 && c->sent_announce) {
        read_conn_line(c, 0);
        return;
    }
    if ((re & POLLHUP) != 0) {
        if (c->sent_announce && c->len > 0u) {
            c->buf[c->len] = '\0';
            parse_line(c->buf);
        }
        conn_close(c);
    }
}

static void handle_server_event(conn *c, int16_t re)
{
    if ((re & POLLIN) != 0) {
        read_conn_line(c, 1);
        return;
    }
    if ((re & POLLHUP) != 0) conn_close(c);
}

static void handle_conn_event(conn *c, int16_t re)
{
    if (c->fd < 0) return;
    if ((re & (POLLERR | POLLNVAL)) != 0) {
        conn_close(c);
        return;
    }
    if (c->is_client) {
        handle_client_event(c, re);
        return;
    }
    handle_server_event(c, re);
}

static void accept_new_conns(void)
{
    for (;;) {
        int32_t fd = accept(st.listen_fd, NULL, NULL), one = 1;
        conn *c;
        if (fd < 0) break;
        set_nonblocking(fd);
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        c = conn_slot();
        if (c == NULL) {
            close(fd);
            continue;
        }
        c->fd = fd;
        c->peer = -1;
        c->is_client = 0;
        c->sent_announce = 0;
        c->len = 0u;
        c->deadline_ms = now_ms() + 1000;
    }
}

static void poll_step(int64_t now, int64_t next_announce)
{
    struct pollfd pfds[SPARK_REGISTRAR_MAX_CONNS + 1];
    conn *mapping[SPARK_REGISTRAR_MAX_CONNS + 1];
    int32_t n = build_poll_set(pfds, mapping, now);
    int64_t wait = next_announce - now;
    int32_t rc, i;
    if (wait > 50) wait = 50;
    if (wait < 0) wait = 0;
    rc = poll(pfds, (nfds_t)n, (int32_t)wait);
    if (rc < 0 && errno != EINTR) log_line("poll_error errno=%d", errno);
    for (i = 1; i < n; i++)
        handle_conn_event(mapping[i], (int16_t)pfds[i].revents);
    if ((pfds[0].revents & POLLIN) != 0) accept_new_conns();
}

int main(int argc, char **argv)
{
    int64_t t0, next_announce = 0, last_stale_scan = -1000000;
    init_registrar((int32_t)argc, argv);
    t0 = now_ms();
    for (;;) {
        int64_t now = now_ms(), elapsed = now - t0;
        int32_t exit_code;
        if (now - last_stale_scan >= cfg.announce_ms) {
            stale_scan(now);
            last_stale_scan = now;
        }
        if (now >= next_announce) {
            next_announce = now + cfg.announce_ms;
            dial_missing_peers(now);
        }
        exit_code = check_ready_or_exit(now, elapsed);
        if (exit_code >= 0) return exit_code;
        poll_step(now, next_announce);
    }
}

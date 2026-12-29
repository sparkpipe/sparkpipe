#ifndef SPARKPIPE_TEST_RELEASE_MD04_07_10_H
#define SPARKPIPE_TEST_RELEASE_MD04_07_10_H

#define main SparkReleaseManagerToolEntry
#include "deployment/tools/sparkpipe_release_manager.c"
#undef main

#include <pthread.h>

typedef struct Md10StallServer {
    int32_t lfd;
    uint32_t mode;
} Md10StallServer;

static void *Md10StallThread(void *arg) {
    Md10StallServer *srv = (Md10StallServer *)arg;
    int32_t cfd = (int32_t)accept(srv->lfd, 0, 0);
    if (cfd >= 0) {
        char req[512];
        (void)recv(cfd, req, sizeof(req), 0);
        if (srv->mode == 1u) {
            static const char kPartHdr[] = "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n";
            (void)send(cfd, kPartHdr, sizeof(kPartHdr) - 1u, 0);
        } else if (srv->mode == 2u) {
            static const char kPartBody[] = "HTTP/1.1 200 OK\r\nContent-Length: 64\r\n\r\nhalf";
            (void)send(cfd, kPartBody, sizeof(kPartBody) - 1u, 0);
        }
        rm_sleep_ms(220u);
        close(cfd);
    }
    return 0;
}

static uint32_t Md10BindLoopback(int32_t *lfd_out) {
    struct sockaddr_in addr;
    socklen_t alen = (socklen_t)sizeof(addr);
    int32_t lfd = rm_bind_tcp("127.0.0.1", 1u);
    if (lfd >= 0) {
        close(lfd);
    }
    lfd = (int32_t)socket(AF_INET, SOCK_STREAM, 0);
    assert(lfd >= 0);
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    assert(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    assert(listen(lfd, 8) == 0);
    assert(getsockname(lfd, (struct sockaddr *)&addr, &alen) == 0);
    *lfd_out = lfd;
    return (uint32_t)ntohs(addr.sin_port);
}

static SparkStatus Md10RunPair(const char *resp, const char *out_path, uint64_t max_b, uint32_t exact) {
    int32_t sv[2];
    SparkStatus st;
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    assert(send(sv[1], resp, strlen(resp), 0) == (ssize_t)strlen(resp));
    close(sv[1]);
    st = rm_read_http_to_file(sv[0], out_path, max_b, exact);
    close(sv[0]);
    return st;
}

static void Md10CheckStallMode(const char *out_path, uint32_t mode) {
    Md10StallServer srv;
    SparkReleaseManagerUrl url;
    pthread_t th;
    uint64_t t0;
    uint32_t port = Md10BindLoopback(&srv.lfd);
    srv.mode = mode;
    memset(&url, 0, sizeof(url));
    SparkCopyString(url.host, sizeof(url.host), "127.0.0.1");
    SparkCopyString(url.path, sizeof(url.path), "/");
    url.port = port;
    assert(pthread_create(&th, 0, Md10StallThread, &srv) == 0);
    t0 = rm_monotonic_ms();
    assert(rm_http_get_to_file(&url, "bin/d", out_path, 64u, 0u) == SPARK_STATUS_IO_ERROR);
    assert(rm_monotonic_ms() - t0 < 1500ull);
    assert(!SparkPathExists(out_path));
    assert(pthread_join(th, 0) == 0);
    close(srv.lfd);
}

static void SparkTestReleaseMd10Http(void) {
    char out_path[SPARK_RELEASE_MAX_PATH_BYTES];
    int32_t lfd = -1;
    int32_t cfd;
    uint32_t port;
    struct timeval rtv;
    struct timeval stv;
    socklen_t tvlen = (socklen_t)sizeof(rtv);
    assert(SparkRemoveDirectoryTree(SPARK_TEST_RELEASE_ROOT "/md10") == SPARK_STATUS_OK);
    assert(SparkCreateDirectories(SPARK_TEST_RELEASE_ROOT "/md10") == SPARK_STATUS_OK);
    snprintf(out_path, sizeof(out_path), "%s/md10/out.bin", SPARK_TEST_RELEASE_ROOT);
    setenv("SPARKPIPE_RELEASE_HTTP_TIMEOUT_MS", "80", 1);

    assert(Md10RunPair("HTTP/1.0 200 OK\r\nConnection: close\r\n\r\nhello", out_path, 64u, 0u) ==
        SPARK_STATUS_IO_ERROR);
    assert(!SparkPathExists(out_path));
    assert(Md10RunPair("HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nhello", out_path, 32u, 1u) ==
        SPARK_STATUS_CAPACITY_EXCEEDED);
    assert(!SparkPathExists(out_path));
    assert(Md10RunPair("HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello", out_path, 32u, 1u) ==
        SPARK_STATUS_IO_ERROR);
    assert(!SparkPathExists(out_path));
    assert(Md10RunPair("HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhelloEXTRA", out_path, 5u, 1u) !=
        SPARK_STATUS_OK);
    assert(!SparkPathExists(out_path));
    assert(Md10RunPair("HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello", out_path, 5u, 1u) ==
        SPARK_STATUS_OK);
    assert(SparkPathExists(out_path));
    unlink(out_path);

    port = Md10BindLoopback(&lfd);
    cfd = rm_connect_tcp("127.0.0.1", port);
    assert(cfd >= 0);
    assert(getsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, &tvlen) == 0);
    assert(getsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, &tvlen) == 0);
    assert(rtv.tv_sec > 0 || rtv.tv_usec > 0);
    assert(stv.tv_sec > 0 || stv.tv_usec > 0);
    close(cfd);
    close(lfd);

    Md10CheckStallMode(out_path, 1u);
    Md10CheckStallMode(out_path, 2u);
    unsetenv("SPARKPIPE_RELEASE_HTTP_TIMEOUT_MS");
}

static void SparkTestReleaseMd04RecycledPid(void) {
    SparkReleaseResolvedRole resolved;
    RmPidRecord rec;
    char pid_buf[96];
    uint64_t vticks = 0u;
    uid_t vuid = 0u;
    char vstate = '\0';
    pid_t parsed_pid = 0;
    pid_t vpid;
    assert(SparkRemoveDirectoryTree(SPARK_TEST_RELEASE_ROOT "/md04") == SPARK_STATUS_OK);
    assert(SparkCreateDirectories(SPARK_TEST_RELEASE_ROOT "/md04") == SPARK_STATUS_OK);
    SparkReleaseResolvedRoleInitialize(&resolved);
    snprintf(resolved.pid_file, sizeof(resolved.pid_file), "%s/md04/role.pid", SPARK_TEST_RELEASE_ROOT);
    vpid = fork();
    assert(vpid >= 0);
    if (vpid == 0) {
        rm_sleep_ms(5000u);
        _exit(0);
    }
    assert(rm_query_proc_stat(vpid, &vticks, &vuid, &vstate) == SPARK_STATUS_OK);
    snprintf(pid_buf, sizeof(pid_buf), "%" PRId64 " %" PRIu64 " %" PRIu32 "\n",
        (int64_t)vpid, (uint64_t)(vticks + 777u), (uint32_t)vuid);
    assert(SparkWriteEntireFile(resolved.pid_file, pid_buf, strlen(pid_buf)) == SPARK_STATUS_OK);
    assert(rm_read_bound_pid_file(resolved.pid_file, &rec) == SPARK_STATUS_OK);
    assert(rm_proc_record_alive(&rec) == 0u);
    assert(rm_stop_role(&resolved, 40u) == SPARK_STATUS_OK);
    assert(kill(vpid, 0) == 0 && waitpid(vpid, 0, WNOHANG) == 0);

    snprintf(pid_buf, sizeof(pid_buf), "%" PRId64 " %" PRIu64 " %" PRIu32 "\n",
        (int64_t)vpid, vticks, (uint32_t)(vuid + 1u));
    assert(SparkWriteEntireFile(resolved.pid_file, pid_buf, strlen(pid_buf)) == SPARK_STATUS_OK);
    assert(rm_read_bound_pid_file(resolved.pid_file, &rec) == SPARK_STATUS_OK);
    assert(rm_proc_record_alive(&rec) == 0u);
    assert(rm_stop_role(&resolved, 40u) == SPARK_STATUS_OK);
    assert(kill(vpid, 0) == 0 && waitpid(vpid, 0, WNOHANG) == 0);

    snprintf(pid_buf, sizeof(pid_buf), "%" PRId64 "\n", (int64_t)vpid);
    assert(SparkWriteEntireFile(resolved.pid_file, pid_buf, strlen(pid_buf)) == SPARK_STATUS_OK);
    assert(SparkReleaseManagerReadPidFile(resolved.pid_file, &parsed_pid) == SPARK_STATUS_OK && parsed_pid == vpid);
    assert(rm_read_bound_pid_file(resolved.pid_file, &rec) == SPARK_STATUS_PARSE_ERROR);
    assert(rm_stop_role(&resolved, 40u) == SPARK_STATUS_OK);
    assert(kill(vpid, 0) == 0 && waitpid(vpid, 0, WNOHANG) == 0);

    (void)kill(vpid, SIGKILL);
    while (waitpid(vpid, 0, 0) < 0 && errno == EINTR) {
    }
}

static void SparkTestReleaseMd04ExecAndReadiness(void) {
    SparkReleaseResolvedRole resolved;
    RmPidRecord rec;
    static const char kUnready[] = "#!/bin/sh\nsleep 5\n";
    static const char kReady[] = "#!/bin/sh\n: > \"$1\"\nsleep 5\n";
    setenv("SPARKPIPE_RELEASE_READY_TIMEOUT_MS", "60", 1);
    SparkReleaseResolvedRoleInitialize(&resolved);
    snprintf(resolved.pid_file, sizeof(resolved.pid_file), "%s/md04/run/svc.pid", SPARK_TEST_RELEASE_ROOT);
    snprintf(resolved.readiness_file, sizeof(resolved.readiness_file), "%s/md04/run/svc.ready",
        SPARK_TEST_RELEASE_ROOT);
    snprintf(resolved.command, sizeof(resolved.command), "%s/md04/no_such_bin", SPARK_TEST_RELEASE_ROOT);
    assert(rm_start_role(&resolved, 60u) == SPARK_STATUS_IO_ERROR);
    assert(!SparkPathExists(resolved.pid_file));

    snprintf(resolved.command, sizeof(resolved.command), "%s/md04/unready.sh", SPARK_TEST_RELEASE_ROOT);
    assert(SparkWriteEntireFile(resolved.command, kUnready, sizeof(kUnready) - 1u) == SPARK_STATUS_OK);
    assert(chmod(resolved.command, 0755) == 0);
    assert(SparkReleaseEnsureParentDirectory(resolved.readiness_file) == SPARK_STATUS_OK);
    assert(SparkWriteEntireFile(resolved.readiness_file, "stale", 5u) == SPARK_STATUS_OK);
    assert(rm_start_role(&resolved, 60u) == SPARK_STATUS_IO_ERROR);
    assert(!SparkPathExists(resolved.pid_file));
    assert(!SparkPathExists(resolved.readiness_file));

    snprintf(resolved.command, sizeof(resolved.command), "%s/md04/ready.sh", SPARK_TEST_RELEASE_ROOT);
    assert(SparkWriteEntireFile(resolved.command, kReady, sizeof(kReady) - 1u) == SPARK_STATUS_OK);
    assert(chmod(resolved.command, 0755) == 0);
    SparkCopyString(resolved.arguments[0], sizeof(resolved.arguments[0]), resolved.readiness_file);
    resolved.argument_count = 1u;
    unsetenv("SPARKPIPE_RELEASE_READY_TIMEOUT_MS");
    assert(rm_start_role(&resolved, 800u) == SPARK_STATUS_OK);
    assert(rm_read_bound_pid_file(resolved.pid_file, &rec) == SPARK_STATUS_OK && rec.has_identity == 1u);
    assert(rm_proc_record_alive(&rec) == 1u);
    assert(rm_stop_role(&resolved, 200u) == SPARK_STATUS_OK);
    assert(!SparkPathExists(resolved.pid_file));
    assert(!SparkPathExists(resolved.readiness_file));
}

typedef struct Md07Spec {
    uint64_t gen;
    const char *daemon_tag;
    const char *plugin_text;
    const char *hot_text;
    uint32_t bad_plugin_hash;
    uint32_t opt_out_role;
} Md07Spec;

static void Md07WriteGen(const char *base_dir, const Md07Spec *sp) {
    char rel[256];
    char p_bin[512];
    char p_lib[512];
    char p_cfg[512];
    char p_man[512];
    char d_body[512];
    char s_bin[SPARK_SHA256_HEX_BYTES];
    char s_lib[SPARK_SHA256_HEX_BYTES];
    char s_cfg[SPARK_SHA256_HEX_BYTES];
    char mjson[4096];
    snprintf(rel, sizeof(rel), "%s/rel", base_dir);
    assert(SparkCreateDirectories(rel) == SPARK_STATUS_OK);
    snprintf(p_bin, sizeof(p_bin), "%s/bin/daemon", rel);
    snprintf(p_lib, sizeof(p_lib), "%s/lib/plugin.so", rel);
    snprintf(p_cfg, sizeof(p_cfg), "%s/config/hot.json", rel);
    snprintf(p_man, sizeof(p_man), "%s/sparkpipe.json", rel);
    assert(SparkReleaseEnsureParentDirectory(p_bin) == SPARK_STATUS_OK);
    assert(SparkReleaseEnsureParentDirectory(p_lib) == SPARK_STATUS_OK);
    assert(SparkReleaseEnsureParentDirectory(p_cfg) == SPARK_STATUS_OK);
    snprintf(d_body, sizeof(d_body),
        "#!/bin/sh\n# %s\ntrap 'cp \"$1/lib/plugin.so\" \"$2\" 2>/dev/null; exit 0' TERM INT\n"
        ": > \"$3\"\nwhile :; do sleep 0.02; done\n", sp->daemon_tag);
    SparkTestReleaseWriteFixtureFile(p_bin, d_body, s_bin);
    assert(chmod(p_bin, 0755) == 0);
    SparkTestReleaseWriteFixtureFile(p_lib, sp->plugin_text, s_lib);
    SparkTestReleaseWriteFixtureFile(p_cfg, sp->hot_text, s_cfg);
    if (sp->bad_plugin_hash != 0u) {
        s_lib[0] = s_lib[0] == 'a' ? 'b' : 'a';
    }
    snprintf(mjson, sizeof(mjson),
        "{\"schema_version\":1,\"generation\":%" PRIu64 ",\"release_id\":\"md07\","
        "\"install_root\":\"%s/install\",\"state_root\":\"%s/state\",\"rank_count\":1,"
        "\"poll_interval_ms\":20,\"stop_grace_ms\":600,"
        "\"files\":["
        "{\"path\":\"bin/daemon\",\"sha256\":\"%s\",\"executable\":true},"
        "{\"path\":\"lib/plugin.so\",\"sha256\":\"%s\",\"restart_on_change\":true},"
        "{\"path\":\"config/hot.json\",\"sha256\":\"%s\",\"restart_on_change\":false}],"
        "\"roles\":[{\"name\":\"svc\",\"selector\":\"all\",\"command\":\"bin/daemon\","
        "\"restart_on_update\":%s,\"require_exact_generation\":%s,"
        "\"argv\":[\"%s/install\",\"%s/witness.txt\",\"{state_root}/run/{role}.ready\"]}]}",
        sp->gen, base_dir, base_dir, s_bin, s_lib, s_cfg,
        sp->opt_out_role != 0u ? "false" : "true",
        sp->opt_out_role != 0u ? "false" : "true",
        base_dir, base_dir);
    assert(SparkWriteEntireFile(p_man, mjson, strlen(mjson)) == SPARK_STATUS_OK);
}

static void Md07AssertFileText(const char *path, const char *expected) {
    char buf[128];
    size_t len = 0u;
    assert(rm_read_small_stack(path, buf, sizeof(buf), &len) == SPARK_STATUS_OK);
    assert(strcmp(buf, expected) == 0);
}

static void SparkTestReleaseMd07GenerationSync(void) {
    const char *base = SPARK_TEST_RELEASE_ROOT "/md07";
    SparkReleaseManagerAgentConfig cfg;
    SparkReleaseResolvedRole cleanup_role;
    RmPidRecord rec1;
    RmPidRecord rec3;
    RmPidRecord rec4;
    struct stat st1;
    struct stat st3;
    Md07Spec g1 = {1u, "v1", "plugin-v1", "hot-v1", 0u, 0u};
    Md07Spec g2_bad = {2u, "v2-bad", "plugin-v2-corrupt", "hot-v1", 1u, 0u};
    Md07Spec g3_hot = {3u, "v1", "plugin-v1", "hot-v3", 0u, 0u};
    Md07Spec g4_so = {4u, "v1", "plugin-v4", "hot-v3", 0u, 1u};
    assert(SparkRemoveDirectoryTree(base) == SPARK_STATUS_OK);
    Md07WriteGen(base, &g1);
    memset(&cfg, 0, sizeof(cfg));
    cfg.release_directory = SPARK_TEST_RELEASE_ROOT "/md07/rel";
    cfg.state_directory = SPARK_TEST_RELEASE_ROOT "/md07/agent_state";
    cfg.host = "spark0";
    cfg.role_name = "svc";
    assert(rm_run_agent_once(&cfg) == SPARK_STATUS_OK);
    assert(lstat(SPARK_TEST_RELEASE_ROOT "/md07/install/bin/daemon", &st1) == 0);
    assert((st1.st_mode & 0777) == 0555);
    assert(rm_read_bound_pid_file(SPARK_TEST_RELEASE_ROOT "/md07/state/run/svc.pid", &rec1) == SPARK_STATUS_OK);
    assert(rm_proc_record_alive(&rec1) == 1u);

    Md07WriteGen(base, &g2_bad);
    assert(rm_run_agent_once(&cfg) == SPARK_STATUS_HASH_MISMATCH);
    Md07AssertFileText(SPARK_TEST_RELEASE_ROOT "/md07/install/lib/plugin.so", "plugin-v1");
    assert(rm_proc_record_alive(&rec1) == 1u);

    Md07WriteGen(base, &g3_hot);
    assert(rm_run_agent_once(&cfg) == SPARK_STATUS_OK);
    assert(lstat(SPARK_TEST_RELEASE_ROOT "/md07/install/bin/daemon", &st3) == 0 && st3.st_ino == st1.st_ino);
    Md07AssertFileText(SPARK_TEST_RELEASE_ROOT "/md07/install/config/hot.json", "hot-v3");
    assert(rm_read_bound_pid_file(SPARK_TEST_RELEASE_ROOT "/md07/state/run/svc.pid", &rec3) == SPARK_STATUS_OK);
    assert(rec3.pid == rec1.pid && rm_proc_record_alive(&rec3) == 1u);

    Md07WriteGen(base, &g4_so);
    assert(rm_run_agent_once(&cfg) == SPARK_STATUS_OK);
    Md07AssertFileText(SPARK_TEST_RELEASE_ROOT "/md07/witness.txt", "plugin-v1");
    Md07AssertFileText(SPARK_TEST_RELEASE_ROOT "/md07/install/lib/plugin.so", "plugin-v4");
    assert(rm_read_bound_pid_file(SPARK_TEST_RELEASE_ROOT "/md07/state/run/svc.pid", &rec4) == SPARK_STATUS_OK);
    assert(rec4.pid != rec1.pid && rm_proc_record_alive(&rec4) == 1u);

    SparkReleaseResolvedRoleInitialize(&cleanup_role);
    SparkCopyString(cleanup_role.pid_file, sizeof(cleanup_role.pid_file),
        SPARK_TEST_RELEASE_ROOT "/md07/state/run/svc.pid");
    SparkCopyString(cleanup_role.readiness_file, sizeof(cleanup_role.readiness_file),
        SPARK_TEST_RELEASE_ROOT "/md07/state/run/svc.ready");
    assert(rm_stop_role(&cleanup_role, 500u) == SPARK_STATUS_OK);
}

static void SparkTestReleaseMd04Md07Md10(void) {
    SparkTestReleaseMd10Http();
    SparkTestReleaseMd04RecycledPid();
    SparkTestReleaseMd04ExecAndReadiness();
    SparkTestReleaseMd07GenerationSync();
}

#endif

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <arpa/inet.h>
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "sparkpipe/spark_draft_bridge.h"
#include "sparkpipe/spark_pack_window.h"
#include "sparkpipe/spark_speculation_lookup_draft.h"
#include "../runtime/verify_ksplit_dispatch.h"

static float s_test_partial[2228224];
static uint32_t s_test_locks[512];

SparkStatus SparkWeightStreamBroadcast(
    SparkWeightStream *stream, uint64_t source_offset, uint64_t bytes,
    uint64_t landing_offset, uint32_t tag)
{
    (void)stream;
    (void)source_offset;
    (void)bytes;
    (void)landing_offset;
    (void)tag;
    return SPARK_STATUS_OK;
}

SparkStatus SparkWeightStreamRotateReq(
    SparkWeightStream *stream, const SparkWeightStreamRot *req,
    SparkWeightStreamBlock *block)
{
    (void)stream;
    memset(block, 0, sizeof(*block));
    block->source = req->step & 1u;
    block->half_offset[0] = req->landing_offset;
    return SPARK_STATUS_OK;
}

static SparkStatus StubPackRead(void *ctx, uint64_t offset, uint64_t bytes, uint8_t *dst)
{
    uint32_t *calls = (uint32_t *)ctx;
    (*calls)++;
    memset(dst, (int32_t)(offset & 0x7Fu), (size_t)bytes);
    return SPARK_STATUS_OK;
}

typedef struct {
    SparkPackWindow *win;
    SparkPackWindowLayer layers[3];
    _Atomic uint32_t done;
} PackRaceCtx;

static void *PackStageProducer(void *arg)
{
    PackRaceCtx *ctx = (PackRaceCtx *)arg;
    for (uint32_t iter = 0u; iter < 512u; ++iter) {
        const uint32_t stg = iter % SPARK_PACK_WINDOW_STAGES;
        SparkPackWindowMarkStage(ctx->win, stg, ctx->layers[stg].experts.offset);
        if ((iter & 3u) == 3u)
            SparkPackWindowClearStage(ctx->win, (stg + 1u) % SPARK_PACK_WINDOW_STAGES);
    }
    atomic_store_explicit(&ctx->done, 1u, memory_order_release);
    return 0;
}

static void TestCr02PackWindowStages(void)
{
    uint8_t region[4096];
    uint32_t own_calls = 0u, partner_calls = 0u, src = 0u;
    const uint8_t *blk = 0;
    SparkWeightStream *dummy_stream = (SparkWeightStream *)(uintptr_t)0x1000u;
    SparkPackWindow w;
    SparkPackWindowConfig cfg;
    PackRaceCtx race;
    pthread_t prod;
    memset(&cfg, 0, sizeof(cfg));
    cfg.stream = dummy_stream;
    cfg.ranks = 2u;
    cfg.rank = 0u;
    cfg.region = region;
    cfg.region_bytes = sizeof(region);
    cfg.dense_buffers = 1u;
    cfg.dense_capacity = 64u;
    cfg.expert_slots = 2u;
    cfg.expert_capacity = 64u;
    cfg.read_own = StubPackRead;
    cfg.own_context = &own_calls;
    cfg.read_partner = StubPackRead;
    cfg.partner_context = &partner_calls;
    assert(SparkPackWindowInitialize(&w, &cfg) == SPARK_STATUS_OK);
    memset(&race, 0, sizeof(race));
    race.win = &w;
    race.layers[0].experts.offset = 128u;
    race.layers[0].experts.bytes = 64u;
    race.layers[1].experts.offset = 256u;
    race.layers[1].experts.bytes = 64u;
    race.layers[2].experts.offset = 512u;
    race.layers[2].experts.bytes = 64u;

    SparkPackWindowUseStage(&w, &race.layers[0], 0u);
    assert(atomic_load_explicit(&w.staged, memory_order_acquire) == 0u);
    SparkPackWindowMarkStage(&w, 0u, race.layers[0].experts.offset);
    assert(atomic_load_explicit(&w.staged, memory_order_acquire) == 0u);
    assert(SparkPackWindowExpertStep(&w, &race.layers[0], 0u, 0u, 1u, &src, &blk) == SPARK_STATUS_OK);
    assert(own_calls == 0u && partner_calls == 0u);
    assert(atomic_load_explicit(&w.staged, memory_order_acquire) == 1u);

    SparkPackWindowClearStage(&w, 0u);
    assert(atomic_load_explicit(&w.staged, memory_order_acquire) == 0u);
    assert(SparkPackWindowExpertStep(&w, &race.layers[0], 0u, 0u, 2u, &src, &blk) == SPARK_STATUS_OK);
    assert(own_calls == 1u && partner_calls == 1u);

    SparkPackWindowUseStage(&w, &race.layers[1], 1u);
    assert(atomic_load_explicit(&w.staged, memory_order_acquire) == 0u);
    assert(SparkPackWindowExpertStep(&w, &race.layers[1], 0u, 0u, 3u, &src, &blk) == SPARK_STATUS_OK);
    assert(own_calls == 2u && partner_calls == 2u);

    assert(pthread_create(&prod, 0, PackStageProducer, &race) == 0);
    for (uint32_t iter = 0u; iter < 512u; ++iter) {
        const uint32_t stg = (iter + 1u) % SPARK_PACK_WINDOW_STAGES;
        SparkPackWindowUseStage(&w, &race.layers[stg], stg);
        if ((iter & 7u) == 0u)
            SparkPackWindowClearStage(&w, stg);
    }
    assert(pthread_join(prod, 0) == 0);
    assert(atomic_load_explicit(&race.done, memory_order_acquire) == 1u);
}

static void PutLe32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8u);
    p[2] = (uint8_t)(v >> 16u);
    p[3] = (uint8_t)(v >> 24u);
}

static void PutLe64(uint8_t *p, uint64_t v)
{
    PutLe32(p, (uint32_t)v);
    PutLe32(p + 4u, (uint32_t)(v >> 32u));
}

static uint16_t BindEphemeralServer(int32_t *listen_out)
{
    struct sockaddr_in addr;
    socklen_t alen = (socklen_t)sizeof(addr);
    int32_t fd = (int32_t)socket(AF_INET, SOCK_STREAM, 0);
    int32_t reuse = 1;
    assert(fd >= 0);
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, (socklen_t)sizeof(reuse));
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(bind(fd, (const struct sockaddr *)&addr, sizeof(addr)) == 0);
    assert(listen(fd, 4) == 0);
    assert(getsockname(fd, (struct sockaddr *)&addr, &alen) == 0);
    *listen_out = fd;
    return ntohs(addr.sin_port);
}

static void InitBridgeCfg(SparkDraftBridgeConfig *cfg, const char *host, uint16_t port)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->abi_version = SPARK_DRAFT_BRIDGE_ABI_VERSION;
    cfg->descriptor_bytes = SPARK_DRAFT_BRIDGE_CONFIG_BYTES;
    cfg->host = host;
    cfg->port = port;
    memcpy(cfg->target_model, "test-model", 11u);
    cfg->max_committed_tokens = 16u;
    cfg->max_nodes = 16u;
    cfg->connect_timeout_ms = 200u;
    cfg->io_timeout_ms = 200u;
}

static SparkStatus SubmitTestTree(SparkDraftBridge *b, uint64_t seq_id, const uint32_t *toks, uint32_t lim)
{
    SparkDraftTreeReq req;
    memset(&req, 0, sizeof(req));
    req.speculator_mask = 1u;
    req.sequence_id = seq_id;
    req.generation = 1u;
    req.position = 1u;
    req.anchor_token_id = toks[1];
    req.committed_token_ids = toks;
    req.committed_token_count = 2u;
    req.depth = 2u;
    req.time_budget_ms = 20u;
    req.max_depth = 4u;
    req.node_capacity = 8u;
    return SparkDraftBridgeSubmit(b, &req, lim);
}

static void TestCr15CorkDeferAndIpv6(void)
{
    int32_t lfd = -1;
    uint16_t port = BindEphemeralServer(&lfd);
    int32_t fl = (int32_t)fcntl(lfd, F_GETFL, 0);
    assert(fl >= 0 && fcntl(lfd, F_SETFL, fl | O_NONBLOCK) == 0);
    SparkDraftBridgeConfig cfg;
    SparkDraftBridge *b = 0, *b6 = 0;
    const uint32_t toks[2] = {11u, 22u};
    InitBridgeCfg(&cfg, "::1", port);
    assert(SparkDraftBridgeInitialize(&cfg, &b6) == SPARK_STATUS_OK);
    SparkDraftBridgeDestroy(b6);

    InitBridgeCfg(&cfg, "127.0.0.1", port);
    assert(SparkDraftBridgeInitialize(&cfg, &b) == SPARK_STATUS_OK);
    SparkDraftBridgeBeginBatch(b);
    assert(SubmitTestTree(b, 1u, toks, 4u) == SPARK_STATUS_OK);
    assert(SubmitTestTree(b, 2u, toks, 4u) == SPARK_STATUS_OK);
    assert(accept(lfd, 0, 0) < 0 && (errno == EAGAIN || errno == EWOULDBLOCK));
    assert(SparkDraftBridgeFlushBatch(b) == SPARK_STATUS_OK);
    SparkDraftBridgeDestroy(b);
    (void)close(lfd);
}

static void TestCr15AndReplyDag(void)
{
    int32_t lfd = -1;
    uint16_t port = BindEphemeralServer(&lfd);
    SparkDraftBridgeConfig cfg;
    SparkDraftBridge *b = 0;
    const uint32_t toks[2] = {11u, 22u};
    SparkDraftBridgeNode nodes[8];
    SparkDraftBridgeProposalInfo info;
    uint32_t count = 0u;
    InitBridgeCfg(&cfg, "127.0.0.1", port);
    assert(SparkDraftBridgeInitialize(&cfg, &b) == SPARK_STATUS_OK);
    assert(SubmitTestTree(b, 9u, toks, 1u) == SPARK_STATUS_OK);
    int32_t sfd = (int32_t)accept(lfd, 0, 0);
    assert(sfd >= 0);
    uint8_t req_buf[256];
    ssize_t rlen = recv(sfd, req_buf, sizeof(req_buf), 0);
    assert(rlen == (ssize_t)(SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES + 8u));

    uint8_t resp[SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES + SPARK_DRAFT_BRIDGE_NODE_RECORD_BYTES + SPARK_DRAFT_BRIDGE_RESPONSE_FOOTER_BYTES];
    memset(resp, 0, sizeof(resp));
    memcpy(resp, "DFT3", 4u);
    PutLe32(resp + 4u, SPARK_DRAFT_BRIDGE_SERVER_STATUS_OK);
    PutLe32(resp + 8u, 1u);
    PutLe64(resp + 12u, 9u);
    PutLe64(resp + 20u, 1u);
    uint8_t *rec = resp + SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES;
    PutLe32(rec + 0u, 42u);
    PutLe32(rec + 4u, 0u);
    PutLe32(rec + 8u, 1u);
    PutLe32(rec + 12u, 1u);
    float ok_score = 0.5f;
    memcpy(rec + 16u, &ok_score, 4u);
    assert(send(sfd, resp, sizeof(resp), 0) == (ssize_t)sizeof(resp));
    SparkStatus st = SPARK_STATUS_PENDING;
    while (st == SPARK_STATUS_PENDING)
        st = SparkDraftBridgeReply(b, nodes, &count, &info);
    assert(st == SPARK_STATUS_VALIDATION_FAILED);

    assert(SubmitTestTree(b, 10u, toks, 1u) == SPARK_STATUS_OK);
    rlen = recv(sfd, req_buf, sizeof(req_buf), 0);
    assert(rlen == (ssize_t)(SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES + 8u));
    PutLe64(resp + 12u, 10u);
    PutLe32(rec + 4u, SPARK_DRAFT_BRIDGE_ROOT_PARENT_INDEX);
    PutLe32(rec + 8u, 0u);
    float nan_score = NAN;
    memcpy(rec + 16u, &nan_score, 4u);
    assert(send(sfd, resp, sizeof(resp), 0) == (ssize_t)sizeof(resp));
    st = SPARK_STATUS_PENDING;
    while (st == SPARK_STATUS_PENDING)
        st = SparkDraftBridgeReply(b, nodes, &count, &info);
    assert(st == SPARK_STATUS_VALIDATION_FAILED);

    (void)close(sfd);
    (void)close(lfd);
    struct timespec ts = {0, 2000000L};
    for (uint32_t attempt = 0u; attempt < 8u; ++attempt) {
        st = SubmitTestTree(b, 11u + attempt, toks, 1u);
        if (st == SPARK_STATUS_IO_ERROR)
            break;
        if (st == SPARK_STATUS_OK) {
            SparkStatus rst = SPARK_STATUS_PENDING;
            while (rst == SPARK_STATUS_PENDING)
                rst = SparkDraftBridgeReply(b, nodes, &count, &info);
            st = rst;
            if (st == SPARK_STATUS_IO_ERROR)
                break;
        }
        (void)nanosleep(&ts, 0);
    }
    assert(st == SPARK_STATUS_IO_ERROR);
    assert(SparkDraftBridgePoll(b, 0, 0, 0) == 0u);
    assert(SparkDraftBridgeReply(b, nodes, &count, &info) == SPARK_STATUS_NOT_FOUND);
    SparkDraftBridgeDestroy(b);
}

static int32_t StubMoeLaunch(
    SparkVerifyMoeKernelId kid,
    const SparkVerifyLaunchDims *dims,
    const uint16_t *w,
    const uint16_t *act,
    const uint32_t *eids,
    const uint32_t *offs,
    const uint32_t *rows,
    uint16_t *out,
    float *part,
    uint32_t *locks,
    uint32_t num_tiles,
    uint32_t n_dim,
    uint32_t k_dim,
    void *stream)
{
    (void)kid;
    (void)dims;
    (void)w;
    (void)act;
    (void)eids;
    (void)rows;
    (void)out;
    (void)part;
    (void)locks;
    (void)n_dim;
    (void)k_dim;
    (void)stream;
    return offs[num_tiles] == num_tiles ? 0 : -9;
}

static void TestRw07VerifyKsplitBounds(void)
{
    assert(SPARK_VERIFY_MAX_MOE_TILE_OFFSETS == 273u);
    assert(SPARK_VERIFY_MOE_OFFSETS_PAD == 276u);
    uint32_t sorted_eids[SPARK_VERIFY_MAX_EXPERT_ASSIGNMENTS];
    uint32_t sorted_rows[SPARK_VERIFY_MAX_EXPERT_ASSIGNMENTS];
    uint32_t dev_eids[SPARK_VERIFY_MAX_MOE_TILES];
    uint32_t dev_offs[SPARK_VERIFY_MAX_MOE_TILE_OFFSETS];
    uint32_t dev_rows[SPARK_VERIFY_MAX_EXPERT_ASSIGNMENTS];
    uint16_t dummy_buf[64];
    memset(dummy_buf, 0, sizeof(dummy_buf));
    for (uint32_t i = 0u; i < SPARK_VERIFY_MAX_EXPERT_ASSIGNMENTS; ++i) {
        sorted_eids[i] = i;
        sorted_rows[i] = i % SPARK_VERIFY_MAX_ROWS;
    }
    SparkVerifyDispatchArgs args;
    memset(&args, 0, sizeof(args));
    args.commit = 0u;
    args.sequences = 1u;
    args.m_rows = SPARK_VERIFY_MAX_ROWS;
    args.n_dim = 64u;
    args.k_dim = 256u;
    args.num_assignments = SPARK_VERIFY_MAX_EXPERT_ASSIGNMENTS;
    args.sorted_expert_ids = sorted_eids;
    args.sorted_token_rows = sorted_rows;
    args.dev_expert_ids = dev_eids;
    args.dev_tile_offsets = dev_offs;
    args.dev_token_rows = dev_rows;
    args.weight_bf16 = dummy_buf;
    args.act_bf16 = dummy_buf;
    args.out_bf16 = dummy_buf;
    args.partial_f32 = s_test_partial;
    args.split_locks = s_test_locks;
    args.partial_cap_floats = 2228224u;
    args.lock_cap_words = 512u;
    args.moe_fn = StubMoeLaunch;
    assert(SparkVerifyDispatchMoe(&args) == 0);
    assert(dev_offs[272] == 272u);

    sorted_rows[19] = SPARK_VERIFY_MAX_ROWS;
    assert(SparkVerifyPackMoeTiles(&args, 16u) == 0u);
    assert(SparkVerifyDispatchMoe(&args) == -1);
}

static void *LookupPoolWorker(void *arg)
{
    const uint32_t tid = (uint32_t)(uintptr_t)arg;
    for (uint32_t round = 0u; round < 64u; ++round) {
        SparkSpeculationLookupDraft draft;
        assert(SparkSpeculationLookupDraftInitialize(&draft, 2u, 16u, 2u, 4u) == SPARK_STATUS_OK);
        const uint32_t base = 1000u + tid * 100u + (round & 7u);
        const uint32_t seq[6] = {base, base + 1u, base + 2u, 99u, base, base + 1u};
        const SparkSpeculationLookupSpan span = {1u + tid, 0u, seq, 6u};
        assert(SparkSpeculationLookupObserve(&draft, 0u, &span) == SPARK_STATUS_OK);
        SparkSpeculationLookupMatch m;
        assert(SparkSpeculationLookupDraftFind(&draft, 0u, 5u, &m) == SPARK_STATUS_OK);
        assert(m.match_length == 2u && m.source_end == 1u);
        assert(SparkSpeculationLookupDraftFind(&draft, 1u, 0u, &m) == SPARK_STATUS_NOT_FOUND);
        SparkSpeculationLookupDraftDestroy(&draft);
    }
    return 0;
}

static void TestLookupDraftConcurrentPool(void)
{
    pthread_t threads[8];
    for (uint32_t t = 0u; t < 8u; ++t)
        assert(pthread_create(&threads[t], 0, LookupPoolWorker, (void *)(uintptr_t)t) == 0);
    for (uint32_t t = 0u; t < 8u; ++t)
        assert(pthread_join(threads[t], 0) == 0);
}

int main(void)
{
    (void)signal(SIGPIPE, SIG_IGN);
    TestCr02PackWindowStages();
    TestCr15CorkDeferAndIpv6();
    TestCr15AndReplyDag();
    TestRw07VerifyKsplitBounds();
    TestLookupDraftConcurrentPool();
    puts("PASS test_wave10a_surgical: CR-02 TSan stages, CR-15 cork/IPv6, RW-07, reply DAG/NaN, lookup pool clean");
    return 0;
}

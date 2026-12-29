#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef TEST_LOCAL_COLLECTIVE_ONLY

#include "inference/runner/device_collective.h"

#define LC_RANKS 4u
#define LC_WORDS 16u
#define LC_ROUNDS 6u

typedef struct LocalRankWorker {
	SparkDeviceCollective *collective;
	SparkDeviceBuffer src_buf;
	SparkDeviceBuffer dst_buf;
	uint32_t rank;
	uint32_t abort_round;
	SparkStatus final_status;
} LocalRankWorker;

static void *run_local_rank_worker(void *arg)
{
	LocalRankWorker *worker = (LocalRankWorker *)arg;
	SparkDeviceQueue *queue = 0;
	if ( SparkDeviceQueueCreate(&queue, "lc_q") != SPARK_STATUS_OK )
	{
		worker->final_status = SPARK_STATUS_IO_ERROR;
		return 0;
	}
	uint32_t *src = (uint32_t *)worker->src_buf.host;
	uint32_t *dst = (uint32_t *)worker->dst_buf.host;
	const uint64_t chunk_bytes = (uint64_t)(LC_WORDS / LC_RANKS) * sizeof(uint32_t);
	const SparkDeviceRange src_range = { &worker->src_buf, 0u };
	const SparkDeviceRange dst_range = { &worker->dst_buf, 0u };
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t round = 0u; round < LC_ROUNDS; ++round )
	{
		for ( uint32_t i = 0u; i < LC_WORDS; ++i )
			src[i] = (round + 1u) * 1000u + worker->rank * 100u + i;
		memset(dst, 0, LC_WORDS * sizeof(uint32_t));
		const uint32_t call_rank =
			(worker->abort_round != 0u && round + 1u == worker->abort_round && worker->rank == 0u)
			? LC_RANKS : worker->rank;
		status = worker->collective->exchange(
			worker->collective->context, call_rank, queue,
			src_range, chunk_bytes, chunk_bytes, dst_range);
		if ( status != SPARK_STATUS_OK )
			break;
		for ( uint32_t peer = 0u; peer < LC_RANKS; ++peer )
		{
			for ( uint32_t w = 0u; w < LC_WORDS / LC_RANKS; ++w )
			{
				const uint32_t got = dst[peer * (LC_WORDS / LC_RANKS) + w];
				const uint32_t exp = (round + 1u) * 1000u + peer * 100u +
					worker->rank * (LC_WORDS / LC_RANKS) + w;
				if ( got != exp )
					status = SPARK_STATUS_VALIDATION_FAILED;
			}
		}
		if ( status != SPARK_STATUS_OK )
			break;
	}
	(void)SparkDeviceQueueDestroy(queue);
	worker->final_status = status;
	return 0;
}

static uint32_t test_local_exchange_and_abort(uint32_t abort_round)
{
	SparkDeviceCollective collective;
	LocalRankWorker workers[LC_RANKS];
	pthread_t threads[LC_RANKS];
	memset(workers, 0, sizeof(workers));
	if ( SparkDeviceCollectiveLocalCreate(&collective, LC_RANKS) != SPARK_STATUS_OK )
		return 0u;
	for ( uint32_t r = 0u; r < LC_RANKS; ++r )
	{
		if ( SparkDeviceAllocate(&workers[r].src_buf, SPARK_DEVICE_SPACE_SHARED_COHERENT,
				LC_WORDS * sizeof(uint32_t), "lc_src") != SPARK_STATUS_OK ||
				SparkDeviceAllocate(&workers[r].dst_buf, SPARK_DEVICE_SPACE_SHARED_COHERENT,
				LC_WORDS * sizeof(uint32_t), "lc_dst") != SPARK_STATUS_OK )
			return 0u;
		workers[r].collective = &collective;
		workers[r].rank = r;
		workers[r].abort_round = abort_round;
		workers[r].final_status = SPARK_STATUS_INTERNAL_ERROR;
	}
	for ( uint32_t r = 0u; r < LC_RANKS; ++r )
	{
		if ( pthread_create(&threads[r], 0, run_local_rank_worker, &workers[r]) != 0 )
			return 0u;
	}
	for ( uint32_t r = 0u; r < LC_RANKS; ++r )
		(void)pthread_join(threads[r], 0);
	for ( uint32_t r = 0u; r < LC_RANKS; ++r )
	{
		(void)SparkDeviceFree(&workers[r].src_buf);
		(void)SparkDeviceFree(&workers[r].dst_buf);
	}
	SparkDeviceCollectiveLocalDestroy(&collective);
	if ( abort_round == 0u )
	{
		for ( uint32_t r = 0u; r < LC_RANKS; ++r )
		{
			if ( workers[r].final_status != SPARK_STATUS_OK )
				return 0u;
		}
		return 1u;
	}
	if ( workers[0].final_status != SPARK_STATUS_INVALID_ARGUMENT )
		return 0u;
	for ( uint32_t r = 1u; r < LC_RANKS; ++r )
	{
		if ( workers[r].final_status != SPARK_STATUS_IO_ERROR )
			return 0u;
	}
	return 1u;
}

static uint32_t test_local_pool_exhaust_and_reuse(void)
{
	SparkDeviceCollective slots[256];
	SparkDeviceCollective extra;
	if ( SparkDeviceCollectiveLocalCreate(&extra, 1u) != SPARK_STATUS_INVALID_ARGUMENT )
		return 0u;
	for ( uint32_t i = 0u; i < 256u; ++i )
	{
		if ( SparkDeviceCollectiveLocalCreate(&slots[i], 2u) != SPARK_STATUS_OK )
			return 0u;
	}
	if ( SparkDeviceCollectiveLocalCreate(&extra, 2u) != SPARK_STATUS_CAPACITY_EXCEEDED )
		return 0u;
	for ( uint32_t i = 0u; i < 256u; ++i )
		SparkDeviceCollectiveLocalDestroy(&slots[i]);
	if ( SparkDeviceCollectiveLocalCreate(&extra, 2u) != SPARK_STATUS_OK )
		return 0u;
	SparkDeviceCollectiveLocalDestroy(&extra);
	return 1u;
}

int main(void)
{
	if ( SparkDeviceInitialize(0) != SPARK_STATUS_OK )
		return 1;
	const uint32_t ok_ex = test_local_exchange_and_abort(0u);
	const uint32_t ok_ab = test_local_exchange_and_abort(3u);
	const uint32_t ok_pl = test_local_pool_exhaust_and_reuse();
	(void)SparkDeviceShutdown();
	if ( ok_ex == 0u || ok_ab == 0u || ok_pl == 0u )
		return 1;
	printf("PASS local_collective: lock-free 4-rank exchange, abort wake, and 256-slot pool verified\n");
	return 0;
}

#else

#define SparkTpLaunchMeshGuard w11_SparkTpLaunchMeshGuard
#define SparkTpLaunchMeshCopyDown w11_SparkTpLaunchMeshCopyDown
#define SparkTpLaunchMeshPublish w11_SparkTpLaunchMeshPublish
#define SparkTpLaunchMeshSeqPad w11_SparkTpLaunchMeshSeqPad
#define SparkTpLaunchMeshWait w11_SparkTpLaunchMeshWait
#define SparkTpLaunchMeshTree w11_SparkTpLaunchMeshTree
#define SparkTpLaunchMeshRoundLoop w11_SparkTpLaunchMeshRoundLoop
#define SparkTpLaunchMeshHardware w11_SparkTpLaunchMeshHardware
#define SparkTpMeshHardwarePrepare w11_SparkTpMeshHardwarePrepare

#include "inference/runner/stage_runner_types.h"
#include "sparkpipe/spark_sha256.h"

static uint64_t g_enqueued_ordinals[16];
static uint32_t g_enqueued_count;
static SparkStatus g_prog_finish_status = SPARK_STATUS_OK;
static uint32_t g_prog_nodes = 16u;
static uint32_t g_prog_destroyed;
static uint32_t g_seq_clock;
static uint32_t g_last_open_seq;
static uint32_t g_last_unmap_old_seq;
static SparkWeightdLazyPack *g_watched_old_pack;
static uint32_t g_watched_old_unmaps;
static uint32_t g_watched_old_detaches;
static uint32_t g_fail_open_calls;
static uint32_t g_fail_rebind_calls;
static uint32_t g_live_packs;
static SparkWeightdLazyPack *g_last_rebound_pack;
static SparkStatus g_connect_status = SPARK_STATUS_OK;
static uint16_t g_slice_words[32];

static SparkStatus w11_prog_record(SparkDeviceQueue *queue, const char *name)
{
	(void)queue;
	(void)name;
	return SPARK_STATUS_OK;
}

static SparkStatus w11_prog_finish(SparkDeviceQueue *queue, SparkDeviceProgram **out)
{
	(void)queue;
	if ( g_prog_finish_status != SPARK_STATUS_OK )
	{
		*out = 0;
		return g_prog_finish_status;
	}
	*out = (SparkDeviceProgram *)calloc(1u, 64u);
	return *out != 0 ? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
}

static SparkStatus w11_prog_info(const SparkDeviceProgram *prog, SparkDeviceProgramInfo *info)
{
	(void)prog;
	memset(info, 0, sizeof(*info));
	info->nodes = g_prog_nodes;
	info->kernels = 4u;
	return SPARK_STATUS_OK;
}

static SparkStatus w11_prog_run(
	SparkDeviceProgram *prog, SparkDeviceQueue *queue, const uint64_t *vals, uint32_t count)
{
	(void)prog;
	(void)queue;
	(void)vals;
	(void)count;
	return SPARK_STATUS_OK;
}

static SparkStatus w11_prog_destroy(SparkDeviceProgram *prog)
{
	free(prog);
	g_prog_destroyed++;
	return SPARK_STATUS_OK;
}

static SparkStatus w11_tp_arm(SparkTpDeviceCollective *coll)
{
	(void)coll;
	return SPARK_STATUS_OK;
}

static SparkStatus w11_tp_disarm(SparkTpDeviceCollective *coll)
{
	(void)coll;
	return SPARK_STATUS_OK;
}

static SparkStatus w11_tp_enqueue(
	SparkTpDeviceCollective *coll, const SparkTpDeviceCollectiveSubmission *sub, uint32_t op)
{
	(void)coll;
	(void)op;
	if ( g_enqueued_count < 16u )
		g_enqueued_ordinals[g_enqueued_count] = sub->ordinal;
	g_enqueued_count++;
	return SPARK_STATUS_OK;
}

static void w11_hex_to_bytes(const char *hex, uint8_t out[SPARK_SHA256_DIGEST_BYTES])
{
	for ( uint32_t i = 0u; i < SPARK_SHA256_DIGEST_BYTES; ++i )
	{
		uint32_t val = 0u;
		(void)sscanf(hex + 2u * i, "%02x", &val);
		out[i] = (uint8_t)val;
	}
}

static SparkStatus w11_pack_create(
	const char *sock, const SparkWeightdLazyAttachRequest *req,
	const SparkWeightdLazyPackOptions *opts, SparkWeightdLazyPack **out)
{
	(void)sock;
	if ( g_fail_open_calls != 0u )
	{
		g_fail_open_calls--;
		*out = 0;
		return SPARK_STATUS_IO_ERROR;
	}
	SparkWeightdLazyPack *pack = (SparkWeightdLazyPack *)calloc(1u, sizeof(*pack));
	if ( pack == 0 )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	pack->pool.request_bytes = opts->expert_pool_cap_bytes;
	w11_hex_to_bytes(req->identity.pack_sha256, pack->pack_sha256);
	g_last_open_seq = ++g_seq_clock;
	g_live_packs++;
	*out = pack;
	return SPARK_STATUS_OK;
}

static SparkStatus w11_pack_unmap(SparkWeightdLazyPack *pack)
{
	if ( pack == g_watched_old_pack )
	{
		g_watched_old_unmaps++;
		g_last_unmap_old_seq = ++g_seq_clock;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus w11_pack_detach(SparkWeightdLazyPack *pack, uint64_t timeout_ns)
{
	(void)timeout_ns;
	if ( pack == g_watched_old_pack )
		g_watched_old_detaches++;
	return SPARK_STATUS_OK;
}

static SparkStatus w11_pack_destroy(SparkWeightdLazyPack *pack)
{
	if ( pack != 0 )
	{
		g_live_packs--;
		free(pack);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus w11_model_rebind(void *model, SparkWeightdLazyPack *pack)
{
	(void)model;
	if ( g_fail_rebind_calls != 0u )
	{
		g_fail_rebind_calls--;
		return SPARK_STATUS_VALIDATION_FAILED;
	}
	g_last_rebound_pack = pack;
	return SPARK_STATUS_OK;
}

static SparkStatus w11_pack_slice(
	const SparkWeightdLazyPack *pack, uint64_t offset, uint64_t bytes, const void **ptr)
{
	if ( pack == 0 || bytes == 0u )
		return SPARK_STATUS_PARSE_ERROR;
	const uint64_t slot = (offset / 16u + pack->pack_sha256[0]) % 24u;
	*ptr = &g_slice_words[slot];
	return SPARK_STATUS_OK;
}

static SparkStatus w11_pack_take_mesh(SparkWeightdLazyPack *pack, void **map, uint64_t *bytes)
{
	(void)pack;
	*map = 0;
	*bytes = 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus w11_manifest_load(const char *path, uint64_t arena, SparkWeightdManifest *out)
{
	(void)path;
	(void)arena;
	memset(out, 0, sizeof(*out));
	return SPARK_STATUS_OK;
}

static void w11_manifest_destroy(SparkWeightdManifest *manifest)
{
	memset(manifest, 0, sizeof(*manifest));
}

static SparkStatus w11_client_connect(const char *sock, SparkWeightdClient **out, uint64_t tmo)
{
	(void)sock;
	(void)tmo;
	if ( g_connect_status != SPARK_STATUS_OK )
	{
		*out = 0;
		return g_connect_status;
	}
	*out = (SparkWeightdClient *)calloc(1u, 16u);
	return SPARK_STATUS_OK;
}

static void w11_client_close(SparkWeightdClient *client)
{
	free(client);
}

static SparkStatus w11_client_reclaim(
	SparkWeightdClient *client, const char *digest, SparkWeightdReclaimResult *res, uint64_t tmo)
{
	(void)client;
	(void)digest;
	(void)tmo;
	memset(res, 0, sizeof(*res));
	res->status = SPARK_STATUS_OK;
	res->reclaimed_arena_count = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus w11_client_attach_shared(
	SparkWeightdClient *client, const SparkWeightdLazyAttachRequest *req,
	SparkWeightdLazyAttachResult *res, uint64_t tmo)
{
	(void)client;
	(void)req;
	(void)tmo;
	memset(res, 0, sizeof(*res));
	res->pool_fd = -1;
	res->status = SPARK_STATUS_OK;
	return SPARK_STATUS_OK;
}

static SparkGpuError w11_gpu_malloc(void **ptr, size_t bytes)
{
	*ptr = calloc(1u, bytes != 0u ? bytes : 16u);
	return *ptr != 0 ? SPARK_GPU_SUCCESS : SPARK_GPU_ERROR_MEMORY_ALLOCATION;
}

static SparkGpuError w11_gpu_free(void *ptr)
{
	free(ptr);
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError w11_gpu_stream_sync(SparkGpuStream stream)
{
	(void)stream;
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError w11_gpu_dev_sync(void)
{
	return SPARK_GPU_SUCCESS;
}

static SparkGpuError w11_prefetch_disarm(LmWeightPrefetchPlan *plan, uint32_t upload)
{
	(void)plan;
	(void)upload;
	return SPARK_GPU_SUCCESS;
}

#undef SparkDeviceProgramRecord
#undef SparkDeviceProgramFinish
#undef SparkDeviceProgramGetInfo
#undef SparkDeviceProgramRun
#undef SparkDeviceProgramDestroy
#undef SparkTpDeviceCollectiveArmCapture
#undef SparkTpDeviceCollectiveDisarmCapture
#undef SparkTpDeviceCollectiveEnqueue
#undef SparkWeightdLazyPackCreate
#undef SparkWeightdLazyPackUnmap
#undef SparkWeightdLazyPackDetach
#undef SparkWeightdLazyPackDestroy
#undef SparkWeightdLazyPackSlice
#undef SparkWeightdLazyPackTakeMeshMapping
#undef SparkWeightdManifestLoad
#undef SparkWeightdManifestDestroy
#undef SparkWeightdClientConnect
#undef SparkWeightdClientClose
#undef SparkWeightdClientReclaimPack
#undef SparkWeightdClientAttachLazyShared
#undef SparkGpuMalloc
#undef SparkGpuFree
#undef SparkGpuStreamSynchronize
#undef SparkGpuDeviceSynchronize
#undef LmWeightPrefetchDisarm

#define SparkDeviceProgramRecord w11_prog_record
#define SparkDeviceProgramFinish w11_prog_finish
#define SparkDeviceProgramGetInfo w11_prog_info
#define SparkDeviceProgramRun w11_prog_run
#define SparkDeviceProgramDestroy w11_prog_destroy
#define SparkTpDeviceCollectiveArmCapture w11_tp_arm
#define SparkTpDeviceCollectiveDisarmCapture w11_tp_disarm
#define SparkTpDeviceCollectiveEnqueue w11_tp_enqueue
#define SparkWeightdLazyPackCreate w11_pack_create
#define SparkWeightdLazyPackUnmap w11_pack_unmap
#define SparkWeightdLazyPackDetach w11_pack_detach
#define SparkWeightdLazyPackDestroy w11_pack_destroy
#define SparkWeightdLazyPackSlice w11_pack_slice
#define SparkWeightdLazyPackTakeMeshMapping w11_pack_take_mesh
#define SparkWeightdManifestLoad w11_manifest_load
#define SparkWeightdManifestDestroy w11_manifest_destroy
#define SparkWeightdClientConnect w11_client_connect
#define SparkWeightdClientClose w11_client_close
#define SparkWeightdClientReclaimPack w11_client_reclaim
#define SparkWeightdClientAttachLazyShared w11_client_attach_shared
#define SparkGpuMalloc w11_gpu_malloc
#define SparkGpuFree w11_gpu_free
#define SparkGpuStreamSynchronize w11_gpu_stream_sync
#define SparkGpuDeviceSynchronize w11_gpu_dev_sync
#define LmWeightPrefetchDisarm w11_prefetch_disarm

#include "inference/runner/stage_runner.c"

typedef struct MockModelCtx {
	SparkStageRunnerState *state;
	uint32_t drop_prefetch_slot;
	uint32_t trigger_drop;
	uint32_t poison_flags;
} MockModelCtx;

static SparkStatus w11_mock_step(void *model, const SparkStageRunnerStep *in, SparkGpuStream stream)
{
	MockModelCtx *ctx = (MockModelCtx *)model;
	uint16_t dummy[8] = { 0 };
	SparkStatus s0 = StageRunnerReduceBf16(ctx->state, (SparkGpuStream)stream, dummy, in->rows);
	if ( s0 != SPARK_STATUS_OK )
		return s0;
	SparkStatus s1 = StageRunnerReduceBf16(ctx->state, (SparkGpuStream)stream, dummy, in->rows);
	if ( ctx->poison_flags != 0u )
	{
		ctx->state->tp_collective_failed = 1u;
		ctx->state->copy_failed = 1u;
	}
	if ( ctx->trigger_drop != 0u )
		ctx->state->graph_prefetch[ctx->drop_prefetch_slot].dropped = 1u;
	return s1;
}

static uint32_t test_it11_graph_capture_and_meminfo(void)
{
	SparkStageRunnerState st;
	SparkStageRunner runner;
	SparkStageRunnerModelInterface iface;
	SparkStageRunnerDispatch disp;
	SparkStageRunnerStep step;
	MockModelCtx mctx;
	uint16_t dummy[8] = { 0 };
	memset(&st, 0, sizeof(st));
	memset(&runner, 0, sizeof(runner));
	memset(&iface, 0, sizeof(iface));
	memset(&disp, 0, sizeof(disp));
	memset(&step, 0, sizeof(step));
	memset(&mctx, 0, sizeof(mctx));
	iface.tag = "w11_mock";
	iface.step = w11_mock_step;
	mctx.state = &st;
	st.model = &mctx;
	st.model_interface = &iface;
	st.step_dispatch = &disp;
	st.tp_degree = 4u;
	st.device_collective_created = 1;
	st.device_collective_deferred = 1u;
	st.graph_max_active = 4u;
	st.geometry.hidden = 128u;
	st.tp_next_ordinal = 100u;
	st.wave_plain_sums = 7u;
	st.wave_pair_sums = 3u;
	for ( uint32_t i = 0u; i < STAGE_RUNNER_GRAPH_SLOTS; ++i )
		st.prefetch_slot_index[i] = UINT32_MAX;
	step.graph_key = 1u;
	step.rows = 1u;
	step.sequences = 1u;
	step.commit = 1u;
	const uint32_t slot = StageRunnerGraphSlot(1u, 1u, 0u, 0u);

	g_enqueued_count = 0u;
	g_prog_finish_status = SPARK_STATUS_OK;
	StageRunnerGraphCapture(&st, &runner, &step, 0u, 0);
	if ( st.graph_program[slot] == 0 || st.tp_next_ordinal != 100u || g_enqueued_count != 2u )
		return 0u;
	if ( g_enqueued_ordinals[0] != 100u || g_enqueued_ordinals[1] != 101u )
		return 0u;
	if ( StageRunnerReduceBf16(&st, 0, dummy, 1u) != SPARK_STATUS_OK ||
			st.tp_next_ordinal != 101u || g_enqueued_ordinals[2] != 100u )
		return 0u;
	StageRunnerGraphDrop(&st);
	StageRunnerGraphPrefetchFree(&st);

	g_enqueued_count = 0u;
	g_prog_finish_status = SPARK_STATUS_UNSUPPORTED;
	mctx.poison_flags = 1u;
	st.tp_next_ordinal = 250u;
	st.wave_plain_sums = 5u;
	st.wave_pair_sums = 2u;
	StageRunnerGraphCapture(&st, &runner, &step, 0u, 0);
	if ( st.graph_program[slot] != 0 || st.graph_disabled[slot] != 1u )
		return 0u;
	if ( st.tp_next_ordinal != 250u || st.wave_plain_sums != 5u || st.wave_pair_sums != 2u ||
			st.tp_collective_failed != 0u || st.copy_failed != 0u )
		return 0u;

	st.graph_disabled[slot] = 0u;
	g_prog_finish_status = SPARK_STATUS_OK;
	g_prog_destroyed = 0u;
	mctx.trigger_drop = 1u;
	mctx.drop_prefetch_slot = slot;
	StageRunnerGraphCapture(&st, &runner, &step, 0u, 0);
	if ( st.graph_program[slot] != 0 || st.graph_disabled[slot] != 1u || g_prog_destroyed == 0u )
		return 0u;
	if ( st.tp_next_ordinal != 250u || st.wave_plain_sums != 5u ||
			st.tp_collective_failed != 0u || st.copy_failed != 0u )
		return 0u;

	st.graph_capturing = 0u;
	st.tp_next_ordinal = UINT64_MAX - 1u;
	if ( StageRunnerNextOrdinal(&st) != UINT64_MAX - 1u || StageRunnerNextOrdinal(&st) != 0u )
		return 0u;
	st.graph_capturing = 1u;
	st.tp_next_ordinal = 42u;
	st.capture_ordinal = UINT64_MAX - 1u;
	if ( StageRunnerNextOrdinal(&st) != UINT64_MAX - 1u ||
			StageRunnerNextOrdinal(&st) != 0u || st.tp_next_ordinal != 42u )
		return 0u;
	st.graph_capturing = 0u;

	st.graph_mem_floor_bytes = UINT64_C(1) << 60;
	st.graph_max_bytes = 0u;
	st.tp_degree = 1u;
	const uint32_t p_tp1 = StageRunnerGraphMemPressure(&st);
	const uint64_t b_tp1 = StageRunnerGraphEstimateBytes(&st, UINT64_C(1) << 60, 16u);
	st.tp_degree = 4u;
	const uint32_t p_tp4 = StageRunnerGraphMemPressure(&st);
	const uint64_t b_tp4 = StageRunnerGraphEstimateBytes(&st, UINT64_C(1) << 60, 16u);
	const uint64_t floor_est = 16ull * SKL2_ALLREDUCE_GRAPH_BYTES_NODE_FLOOR;
	if ( p_tp1 != 1u || p_tp4 != 0u || b_tp4 != floor_est || b_tp1 <= floor_est )
		return 0u;
	StageRunnerGraphPrefetchFree(&st);
	return 1u;
}

static void init_it12_fixture(
	SparkStageRunnerState *st, SparkStageRunner *runner,
	SparkStageRunnerModelInterface *iface, const char *pack_path)
{
	static const char *k_sha_a =
		"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
	memset(st, 0, sizeof(*st));
	memset(runner, 0, sizeof(*runner));
	memset(iface, 0, sizeof(*iface));
	iface->tag = "w11_it12";
	iface->weightd_model = "mock_m";
	iface->weightd_revision = "r1";
	iface->rebind = w11_model_rebind;
	runner->private_state = st;
	runner->owns_embedding = 1u;
	runner->owns_final_head = 1u;
	st->model_interface = iface;
	st->tp_degree = 1u;
	st->max_rows = 8u;
	st->sequence_capacity = 4u;
	st->geometry.pack_bytes = 4096u;
	st->geometry.hidden = 64u;
	st->geometry.total_layers = 2u;
	st->geometry.kv_layer_count = 2u;
	st->geometry.kv_layer_page_bytes = 128u;
	st->geometry.recurrent_bytes = 64u;
	st->geometry.embed_offset = 0u;
	st->geometry.embed_bytes = 64u;
	st->geometry.head_norm_offset = 64u;
	st->geometry.head_norm_bytes = 64u;
	st->geometry.head_offset = 128u;
	st->geometry.head_bytes = 64u;
	st->weights.socket_path = "/tmp/w11_mock_weightd.sock";
	memcpy(st->weights.pack_sha256, k_sha_a, 65u);
	st->rank_pack_path = pack_path;
	for ( uint32_t i = 0u; i < STAGE_RUNNER_GRAPH_SLOTS; ++i )
		st->prefetch_slot_index[i] = UINT32_MAX;
}

static uint32_t test_it12_sticky_fail_closed(SparkStageRunner *runner)
{
	SparkStageRunnerKv kv;
	SparkStageRunnerTapEntry tap = { SPARK_STAGE_RUNNER_TAP_FORM_FINAL, 0u };
	SparkStageRunnerDispatch disp;
	SparkStageRunnerStats stats;
	uint32_t rows[2] = { 0u, 1u };
	uint32_t begin[2] = { 0u, 1u };
	uint32_t kept[1] = { 1u };
	uint32_t slot = 0u;
	uint8_t rbuf[64] = { 0 };
	memset(&kv, 0, sizeof(kv));
	memset(&disp, 0, sizeof(disp));
	memset(&stats, 0, sizeof(stats));
	disp.row_count = 1u;
	disp.active_sequence_count = 1u;
	disp.token_ids = rows;
	if ( SparkStageRunnerAttachKv(runner, &kv) != SPARK_STATUS_INTERNAL_ERROR )
		return 0u;
	if ( SparkStageRunnerSetTaps(runner, &tap, 1u, 1u) != SPARK_STATUS_INTERNAL_ERROR )
		return 0u;
	if ( SparkStageRunnerKeepPath(runner, rows, begin, kept, 1u) != SPARK_STATUS_INTERNAL_ERROR )
		return 0u;
	if ( SparkStageRunnerKeepRows(runner, kept, 1u) != SPARK_STATUS_INTERNAL_ERROR )
		return 0u;
	if ( SparkStageRunnerRecurrentCopy(runner, 0u, 0u, rbuf, 64u, 0) != SPARK_STATUS_INTERNAL_ERROR )
		return 0u;
	if ( SparkStageRunnerResetSlots(runner, &slot, 1u) != SPARK_STATUS_INTERNAL_ERROR )
		return 0u;
	if ( SparkStageRunnerCheck(runner) != SPARK_STATUS_INTERNAL_ERROR )
		return 0u;
	if ( SparkStageRunnerSubmit(runner, &disp) != SPARK_STATUS_INTERNAL_ERROR )
		return 0u;
	if ( SparkStageRunnerGetStats(runner, &stats) != SPARK_STATUS_OK || stats.lane_fatal != 1u )
		return 0u;
	return 1u;
}

static uint32_t test_it12_switch_weights_safety(void)
{
	static const char *k_sha_b =
		"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
	char pack_path[128];
	char missing_path[128];
	SparkStageRunnerState st;
	SparkStageRunner runner;
	SparkStageRunnerModelInterface iface;
	(void)snprintf(pack_path, sizeof(pack_path), "/tmp/spark_w11_it12_%ld.pack", (long)getpid());
	(void)snprintf(missing_path, sizeof(missing_path), "/tmp/spark_w11_miss_%ld.pack", (long)getpid());
	FILE *fp = fopen(pack_path, "wb");
	if ( fp == 0 )
		return 0u;
	(void)fwrite("pack", 1u, 4u, fp);
	(void)fclose(fp);

	init_it12_fixture(&st, &runner, &iface, pack_path);
	g_fail_open_calls = 0u;
	g_fail_rebind_calls = 0u;
	g_live_packs = 0u;
	g_last_rebound_pack = 0;
	g_connect_status = SPARK_STATUS_OK;
	if ( StageRunnerAttachPack(&st, 0u) != SPARK_STATUS_OK ||
			StageRunnerSliceHead(&st, &runner) != SPARK_STATUS_OK )
	{
		(void)unlink(pack_path);
		return 0u;
	}
	SparkWeightdLazyPack *orig_pack = st.lazy_pack;
	const uint16_t *orig_embed = st.embed_weight;
	const uint16_t *orig_head = st.head_weight;

	g_watched_old_pack = orig_pack;
	g_watched_old_unmaps = 0u;
	g_watched_old_detaches = 0u;
	memcpy(st.weights.pack_sha256, k_sha_b, 65u);
	g_fail_open_calls = 1u;
	if ( StageRunnerSwitchWeights(&st, &runner, 0u) == SPARK_STATUS_OK )
	{
		(void)unlink(pack_path);
		return 0u;
	}
	if ( g_watched_old_unmaps != 0u || g_watched_old_detaches != 0u ||
			st.lazy_pack != orig_pack || st.embed_weight != orig_embed ||
			st.head_weight != orig_head || st.streamed_failure != SPARK_STATUS_OK )
	{
		(void)unlink(pack_path);
		return 0u;
	}

	g_seq_clock = 0u;
	if ( StageRunnerSwitchWeights(&st, &runner, 0u) != SPARK_STATUS_OK ||
			g_watched_old_unmaps != 1u || g_last_open_seq >= g_last_unmap_old_seq ||
			st.lazy_pack == 0 || st.lazy_pack == orig_pack )
	{
		(void)unlink(pack_path);
		return 0u;
	}

	orig_pack = st.lazy_pack;
	orig_embed = st.embed_weight;
	g_watched_old_pack = orig_pack;
	g_watched_old_unmaps = 0u;
	st.rank_pack_path = missing_path;
	if ( StageRunnerSwitchWeights(&st, &runner, 65536u) == SPARK_STATUS_OK ||
			g_watched_old_unmaps != 0u || st.lazy_pack != orig_pack ||
			st.embed_weight != orig_embed || st.streamed_failure != SPARK_STATUS_OK )
	{
		(void)unlink(pack_path);
		return 0u;
	}

	st.rank_pack_path = pack_path;
	g_fail_open_calls = 1u;
	if ( StageRunnerSwitchWeights(&st, &runner, 65536u) == SPARK_STATUS_OK ||
			st.lazy_pack == 0 || st.active_pool_cap_bytes != 0u ||
			st.embed_weight == 0 || st.head_weight == 0 ||
			st.streamed_failure != SPARK_STATUS_OK )
	{
		(void)unlink(pack_path);
		return 0u;
	}

	g_fail_rebind_calls = 1u;
	if ( StageRunnerSwitchWeights(&st, &runner, 65536u) != SPARK_STATUS_VALIDATION_FAILED ||
			g_live_packs != 1u || st.lazy_pack == 0 || g_last_rebound_pack != st.lazy_pack ||
			st.active_pool_cap_bytes != 0u || st.embed_weight == 0 || st.head_weight == 0 ||
			st.streamed_failure != SPARK_STATUS_OK )
	{
		(void)unlink(pack_path);
		return 0u;
	}

	g_fail_rebind_calls = 2u;
	if ( StageRunnerSwitchWeights(&st, &runner, 65536u) != SPARK_STATUS_VALIDATION_FAILED ||
			g_live_packs != 0u || st.lazy_pack != 0 || st.resident_base != 0 ||
			st.embed_weight != 0 || st.head_norm_weight != 0 || st.head_weight != 0 ||
			st.streamed_failure != SPARK_STATUS_VALIDATION_FAILED )
	{
		(void)unlink(pack_path);
		return 0u;
	}

	st.streamed_failure = SPARK_STATUS_OK;
	if ( StageRunnerAttachPack(&st, 0u) != SPARK_STATUS_OK ||
			StageRunnerSliceHead(&st, &runner) != SPARK_STATUS_OK )
	{
		(void)unlink(pack_path);
		return 0u;
	}

	g_fail_open_calls = 4u;
	if ( StageRunnerSwitchWeights(&st, &runner, 65536u) == SPARK_STATUS_OK ||
			g_live_packs != 0u || st.lazy_pack != 0 || st.resident_base != 0 || st.embed_weight != 0 ||
			st.head_norm_weight != 0 || st.head_weight != 0 ||
			st.streamed_failure == SPARK_STATUS_OK )
	{
		(void)unlink(pack_path);
		return 0u;
	}

	const uint32_t fenced = test_it12_sticky_fail_closed(&runner);
	(void)unlink(pack_path);
	return fenced;
}

int main(void)
{
	if ( test_it11_graph_capture_and_meminfo() == 0u )
	{
		fprintf(stderr, "FAIL: IT-11 stage graph capture / meminfo regression check\n");
		return 1;
	}
	if ( test_it12_switch_weights_safety() == 0u )
	{
		fprintf(stderr, "FAIL: IT-12 stage weight switch / sticky failure check\n");
		return 1;
	}
	printf("PASS wave11_it11_12_stage_runner: IT-11 ordinal/meminfo & IT-12 switch/fail-closed verified\n");
	return 0;
}

#endif

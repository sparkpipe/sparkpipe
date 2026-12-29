#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "inference/runner/device_indexer.h"
#include "inference/runner/device_ops.h"

static uint32_t g_fail, g_launches, g_last_bytes;
static uint8_t g_last_const[2048];
static SparkDeviceBuffer g_dummy_buf;
static SparkDeviceProperties g_props;
static SparkDeviceError g_err;

SparkStatus SparkDeviceInitialize(const SparkDeviceConfiguration *c) { (void)c; return SPARK_STATUS_OK; }
const SparkDeviceProperties *SparkDeviceGetProperties(void) { g_props.compute_units = 16u; return &g_props; }
const SparkDeviceError *SparkDeviceLastError(void) { return &g_err; }

SparkStatus SparkDeviceAllocate(SparkDeviceBuffer *b, SparkDeviceSpace s, uint64_t n, const char *o)
{
	(void)s; (void)o;
	memset(b, 0, sizeof(*b));
	b->bytes = n;
	b->handle = 1u;
	b->device = 0x1000u;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceFree(SparkDeviceBuffer *b) { memset(b, 0, sizeof(*b)); return SPARK_STATUS_OK; }

SparkStatus SparkDeviceLibraryLoad(SparkDeviceLibrary **l, const char *p, const char *o)
{
	(void)p; (void)o;
	*l = (SparkDeviceLibrary *)&g_dummy_buf;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceLibraryUnload(SparkDeviceLibrary *l) { (void)l; return SPARK_STATUS_OK; }

SparkStatus SparkDeviceKernelCreate(SparkDeviceKernel **k, SparkDeviceLibrary *l, const char *n)
{
	(void)l; (void)n;
	*k = (SparkDeviceKernel *)&g_dummy_buf;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceKernelDestroy(SparkDeviceKernel *k) { (void)k; return SPARK_STATUS_OK; }

SparkStatus SparkDeviceKernelGetInfo(const SparkDeviceKernel *k, SparkDeviceKernelInfo *i)
{
	(void)k; (void)i;
	return SPARK_STATUS_UNSUPPORTED;
}

SparkStatus SparkDeviceKernelLaunch(SparkDeviceQueue *q, const SparkDeviceKernel *k, const SparkDeviceLaunch *l)
{
	(void)q; (void)k;
	g_launches++;
	g_last_bytes = l->constant_bytes <= sizeof(g_last_const) ? (uint32_t)l->constant_bytes : 0u;
	if (g_last_bytes && l->constants)
		memcpy(g_last_const, l->constants, g_last_bytes);
	return SPARK_STATUS_OK;
}

static SparkTensor MakeT(uint64_t bytes)
{
	g_dummy_buf.bytes = UINT64_MAX / 2u;
	g_dummy_buf.handle = 1u;
	g_dummy_buf.device = 0x1000u;
	return SparkTensorAt(&g_dummy_buf, 0u, bytes);
}

static void Expect(uint32_t ok, const char *msg)
{
	if (!ok) {
		fprintf(stderr, "FAIL test_device_ops_it03: %s\n", msg);
		g_fail++;
	}
}

static void TestConvAndSsm(SparkDeviceOps *ops, SparkDeviceQueue *q)
{
	SparkOpsSequences sq = {MakeT(8u), MakeT(12u), 2u, 1u, 0u, MakeT(0u), MakeT(0u), MakeT(0u), MakeT(0u)};
	SparkConvParams cp = {.channels = 16u, .row_stride = 16u, .sequences = 2u, .kernel_taps = 4u, .commit = 1u};
	const uint64_t wb = 2ULL * 16u * 4u;
	g_launches = 0u;
	Expect(SparkOpsCausalConv(ops, q, MakeT(wb), &sq, MakeT(64u), MakeT(128u), MakeT(64u), &cp) ==
		SPARK_STATUS_INVALID_ARGUMENT && g_launches == 0u, "conv 1-slot window refused");
	Expect(SparkOpsCausalConv(ops, q, MakeT(3u * wb), &sq, MakeT(64u), MakeT(128u), MakeT(64u), &cp) ==
		SPARK_STATUS_OK && ((const SparkConvParams *)g_last_const)->state_slots == 3u, "conv 3-slot ok");

	SparkSsmParams sp = {.rows = 4u, .sequences = 2u, .heads = 2u, .head_dimension = 8u, .state_dimension = 16u,
		.groups = 2u, .conv_stride = 80u, .proj_stride = 96u, .dt_offset = 80u, .commit = 1u};
	const uint64_t stb = 4ULL * 16u * 16u, xb = 2ULL * (3u * 80u + 80u), prb = 2ULL * (3u * 96u + 82u);
	g_launches = 0u;
	Expect(SparkOpsSsmScan(ops, q, MakeT(stb), &sq, MakeT(xb), MakeT(prb), MakeT(8u), MakeT(8u), MakeT(8u),
		MakeT(256u), &sp) == SPARK_STATUS_INVALID_ARGUMENT && g_launches == 0u, "ssm 1-slot refused");
	SparkOpsSequences bad = sq;
	bad.state_index = MakeT(4u);
	Expect(SparkOpsSsmScan(ops, q, MakeT(2u * stb), &bad, MakeT(xb), MakeT(prb), MakeT(8u), MakeT(8u), MakeT(8u),
		MakeT(256u), &sp) == SPARK_STATUS_INVALID_ARGUMENT, "ssm short state_index refused");
	bad = sq;
	bad.row_begin = MakeT(8u);
	Expect(SparkOpsSsmScan(ops, q, MakeT(2u * stb), &bad, MakeT(xb), MakeT(prb), MakeT(8u), MakeT(8u), MakeT(8u),
		MakeT(256u), &sp) == SPARK_STATUS_INVALID_ARGUMENT, "ssm short row_begin refused");
	Expect(SparkOpsSsmScan(ops, q, MakeT(2u * stb), &sq, MakeT(xb - 2u), MakeT(prb), MakeT(8u), MakeT(8u), MakeT(8u),
		MakeT(256u), &sp) == SPARK_STATUS_INVALID_ARGUMENT, "ssm short xbc refused");
	Expect(SparkOpsSsmScan(ops, q, MakeT(2u * stb), &sq, MakeT(xb), MakeT(prb - 2u), MakeT(8u), MakeT(8u), MakeT(8u),
		MakeT(256u), &sp) == SPARK_STATUS_INVALID_ARGUMENT, "ssm short proj refused");
	Expect(SparkOpsSsmScan(ops, q, MakeT(3u * stb), &sq, MakeT(xb), MakeT(prb), MakeT(8u), MakeT(8u), MakeT(8u),
		MakeT(256u), &sp) == SPARK_STATUS_OK && ((const SparkSsmParams *)g_last_const)->state_slots == 3u, "ssm ok");
}

static void TestSsmTreeAndDelta(SparkDeviceOps *ops, SparkDeviceQueue *q)
{
	const uint64_t stb = 4ULL * 16u * 16u, xb = 2ULL * 320u, prb = 2ULL * 370u;
	SparkSsmParams sp = {.rows = 4u, .sequences = 1u, .heads = 2u, .head_dimension = 8u, .state_dimension = 16u,
		.groups = 2u, .conv_stride = 80u, .proj_stride = 96u, .dt_offset = 80u, .tree = 1u};
	SparkOpsSequences tsq = {MakeT(4u), MakeT(8u), 1u, 0u, 1u, MakeT(0u), MakeT(16u), MakeT(16u),
		MakeT(SPARK_DELTA_SNAPSHOT_MAX * stb)};
	SparkOpsSequences bad = tsq;
	bad.state_loads = MakeT(12u);
	Expect(SparkOpsSsmScan(ops, q, MakeT(stb), &bad, MakeT(xb), MakeT(prb), MakeT(8u), MakeT(8u), MakeT(8u),
		MakeT(256u), &sp) == SPARK_STATUS_INVALID_ARGUMENT, "ssm tree short state_loads refused");
	bad = tsq;
	bad.state_saves = MakeT(12u);
	Expect(SparkOpsSsmScan(ops, q, MakeT(stb), &bad, MakeT(xb), MakeT(prb), MakeT(8u), MakeT(8u), MakeT(8u),
		MakeT(256u), &sp) == SPARK_STATUS_INVALID_ARGUMENT, "ssm tree short state_saves refused");
	bad = tsq;
	bad.snapshots = MakeT(7u * stb);
	Expect(SparkOpsSsmScan(ops, q, MakeT(stb), &bad, MakeT(xb), MakeT(prb), MakeT(8u), MakeT(8u), MakeT(8u),
		MakeT(256u), &sp) == SPARK_STATUS_INVALID_ARGUMENT, "ssm tree short snapshots refused");
	Expect(SparkOpsSsmScan(ops, q, MakeT(stb), &tsq, MakeT(xb), MakeT(prb), MakeT(8u), MakeT(8u), MakeT(8u),
		MakeT(256u), &sp) == SPARK_STATUS_OK, "ssm tree valid ok");

	SparkOpsSequences sq = {MakeT(8u), MakeT(12u), 2u, 1u, 0u, MakeT(0u), MakeT(0u), MakeT(0u), MakeT(0u)};
	SparkDeltaParams dp = {.rows = 4u, .sequences = 2u, .key_heads = 1u, .value_heads = 1u, .key_dimension = 128u,
		.value_dimension = 128u, .mix_stride = 384u, .key_offset = 128u, .value_offset = 256u, .gate_stride = 2u,
		.decay_offset = 1u, .output_stride = 128u, .commit = 1u, .beta_stride = 1u};
	const uint64_t dstb = 4ULL * 128u * 128u, dscr = SparkOpsDeltaScratchBytes(4u, 1u, 1u, 128u);
	Expect(SparkOpsGatedDelta(ops, q, MakeT(dstb), &sq, MakeT(3072u), MakeT(16u), MakeT(4u), MakeT(4u),
		MakeT(dscr), MakeT(1024u), &dp) == SPARK_STATUS_INVALID_ARGUMENT, "gated_delta 1-slot refused");
	Expect(SparkOpsGatedDelta(ops, q, MakeT(3u * dstb), &sq, MakeT(3072u), MakeT(16u), MakeT(4u), MakeT(4u),
		MakeT(dscr), MakeT(1024u), &dp) == SPARK_STATUS_OK &&
		((const SparkDeltaParams *)g_last_const)->state_slots == 3u, "gated_delta 3-slot ok");
	dp.gate_stride = 128u;
	const uint64_t cscr = SparkOpsChannelDeltaScratchBytes(4u, 1u, 128u);
	Expect(SparkOpsChannelDelta(ops, q, MakeT(dstb), &sq, MakeT(3072u), MakeT(1024u), MakeT(8u), MakeT(4u),
		MakeT(512u), MakeT(cscr), MakeT(1024u), &dp) == SPARK_STATUS_INVALID_ARGUMENT, "chan_delta 1-slot refused");
	Expect(SparkOpsChannelDelta(ops, q, MakeT(2u * dstb), &sq, MakeT(3072u), MakeT(1024u), MakeT(8u), MakeT(4u),
		MakeT(512u), MakeT(cscr), MakeT(1024u), &dp) == SPARK_STATUS_OK, "chan_delta 2-slot ok");
}

static void TestIndexerAndPagedKv(SparkDeviceOps *ops, SparkDeviceQueue *q)
{
	SparkOpsSequences sq = {MakeT(8u), MakeT(12u), 2u, 1u, 0u, MakeT(0u), MakeT(0u), MakeT(0u), MakeT(0u)};
	SparkIndexerShape ish = {.heads = 16u, .head_dimension = 128u, .key_ratio = 4u, .score_scale = 0.1f,
		.weight_scale = 0.1f};
	Expect(SparkIndexerPoolKeys(ops, q, MakeT(768u), &sq, MakeT(1024u), MakeT(1024u), &ish, 4u) ==
		SPARK_STATUS_INVALID_ARGUMENT, "pool_keys 1-slot window refused");
	Expect(SparkIndexerPoolKeys(ops, q, MakeT(1536u), &sq, MakeT(1024u), MakeT(1024u), &ish, 4u) ==
		SPARK_STATUS_OK && ((const SparkIndexerParams *)g_last_const)->state_slots == 2u, "pool_keys 2-slot ok");

	SparkIndexerCache ic = {.pool = MakeT(262144u), .page_table = MakeT(8u), .page_slots = 64u,
		.pages_per_sequence = 2u, .pool_pages = 4u, .sequences = 2u};
	Expect(SparkIndexerStoreKeys(ops, q, &ic, MakeT(1024u), 0, 0, 0, MakeT(16u), MakeT(16u), MakeT(16u), &ish, 4u) ==
		SPARK_STATUS_INVALID_ARGUMENT, "idx_store 1-seq page_table refused");
	Expect(SparkIndexerScore(ops, q, &ic, MakeT(16384u), MakeT(128u), MakeT(16u), MakeT(16u), MakeT(4096u), &ish,
		4u, 256u) == SPARK_STATUS_INVALID_ARGUMENT, "idx_score 1-seq page_table refused");
	Expect(SparkIndexerScorePooled(ops, q, &ic, MakeT(16384u), MakeT(128u), MakeT(2048u), MakeT(16u), MakeT(16u),
		MakeT(4096u), &ish, 4u, 256u) == SPARK_STATUS_INVALID_ARGUMENT, "idx_pooled 1-seq page_table refused");
	ic.pool_pages = 2u;
	Expect(SparkIndexerStoreKeys(ops, q, &ic, MakeT(1024u), 0, 0, 0, MakeT(16u), MakeT(16u), MakeT(16u), &ish, 4u) ==
		SPARK_STATUS_INVALID_ARGUMENT && SparkIndexerScore(ops, q, &ic, MakeT(16384u), MakeT(128u), MakeT(16u),
		MakeT(16u), MakeT(4096u), &ish, 4u, 256u) == SPARK_STATUS_INVALID_ARGUMENT, "idx pool=2 1-seq refused");
	ic.pool_pages = 16u;
	ic.page_table = MakeT(16u);
	Expect(SparkIndexerStoreKeys(ops, q, &ic, MakeT(1024u), 0, 0, 0, MakeT(16u), MakeT(16u), MakeT(16u), &ish, 4u) ==
		SPARK_STATUS_OK && SparkIndexerScore(ops, q, &ic, MakeT(16384u), MakeT(128u), MakeT(16u), MakeT(16u),
		MakeT(4096u), &ish, 4u, 256u) == SPARK_STATUS_OK && ((const SparkIndexerParams *)g_last_const)->table_sequences
		== 2u, "idx pool=16 2-seq ok");
	ic.pool_pages = 4u;
	ic.page_table = MakeT(24u);
	Expect(SparkIndexerScore(ops, q, &ic, MakeT(16384u), MakeT(128u), MakeT(16u), MakeT(16u), MakeT(4096u), &ish,
		4u, 256u) == SPARK_STATUS_OK && ((const SparkIndexerParams *)g_last_const)->table_sequences == 3u, "idx ok");

	const uint32_t hp[2] = {0u, 0u}, hs[2] = {0u, 1u};
	SparkOpsPaged pg = {.pool = MakeT(4ULL * 64u * 1u * 512u), .page_table = MakeT(8u), .sequence_of_row = MakeT(8u),
		.positions = MakeT(8u), .page_slots = 64u, .pages_per_sequence = 2u, .pool_pages = 4u, .kv_heads = 1u};
	SparkAttentionParams ap = {.rows = 2u, .heads = 1u, .kv_heads = 1u, .head_dimension = 128u, .page_slots = 64u,
		.pages_per_sequence = 2u, .pool_pages = 4u, .query_stride = 128u, .output_stride = 128u, .scale = 0.1f};
	Expect(SparkOpsAttention(ops, q, &pg, MakeT(512u), MakeT(512u), 0, MakeT(4096u), MakeT(512u), &ap, hp, hs) ==
		SPARK_STATUS_INVALID_ARGUMENT, "attn 1-seq page_table refused for seq 1");
	pg.page_table = MakeT(24u);
	Expect(SparkOpsAttention(ops, q, &pg, MakeT(512u), MakeT(512u), 0, MakeT(4096u), MakeT(512u), &ap, hp, hs) ==
		SPARK_STATUS_OK && ((const SparkAttentionParams *)g_last_const)->table_sequences == 3u, "attn 3-seq ok");
}

static void TestCompressAndNgram(SparkDeviceOps *ops, SparkDeviceQueue *q)
{
	SparkOpsSequences sq = {MakeT(8u), MakeT(12u), 2u, 1u, 0u, MakeT(0u), MakeT(0u), MakeT(0u), MakeT(0u)};
	SparkCompressParams cp = {.rows = 4u, .sequences = 2u, .width = 16u, .ratio = 2u,
		.state_stride = 48u, .commit = 1u};
	Expect(SparkOpsKvCompress(ops, q, MakeT(256u), MakeT(256u), MakeT(192u), &sq, MakeT(16u), MakeT(128u), &cp) ==
		SPARK_STATUS_INVALID_ARGUMENT, "kv_comp 1-slot refused");
	Expect(SparkOpsKvCompress(ops, q, MakeT(256u), MakeT(256u), MakeT(384u), &sq, MakeT(16u), MakeT(128u), &cp) ==
		SPARK_STATUS_OK, "kv_comp 2-slot ok");
	Expect(SparkOpsKvCompressWindow(ops, q, MakeT(256u), MakeT(256u), MakeT(128u), MakeT(192u), &sq, MakeT(16u), 0,
		MakeT(128u), &cp) == SPARK_STATUS_INVALID_ARGUMENT, "kv_win 1-slot refused");
	Expect(SparkOpsKvCompressWindow(ops, q, MakeT(256u), MakeT(256u), MakeT(128u), MakeT(384u), &sq, MakeT(16u), 0,
		MakeT(128u), &cp) == SPARK_STATUS_OK, "kv_win 2-slot ok");
	SparkNgramParams np = {.rows = 4u, .sequences = 2u, .orders = 2u, .heads = 2u, .history_stride = 4u, .commit = 1u};
	Expect(SparkOpsNgramHash(ops, q, MakeT(16u), MakeT(16u), &sq, MakeT(16u), MakeT(24u), MakeT(32u), MakeT(32u),
		MakeT(128u), &np) == SPARK_STATUS_INVALID_ARGUMENT, "ngram_hash 1-slot refused");
	Expect(SparkOpsNgramHistory(ops, q, MakeT(16u), 0, &sq, MakeT(16u), &np) ==
		SPARK_STATUS_INVALID_ARGUMENT, "ngram_hist 1-slot refused");
	Expect(SparkOpsNgramHash(ops, q, MakeT(16u), MakeT(16u), &sq, MakeT(32u), MakeT(24u), MakeT(32u), MakeT(32u),
		MakeT(128u), &np) == SPARK_STATUS_OK && SparkOpsNgramHistory(ops, q, MakeT(16u), 0, &sq, MakeT(32u), &np) ==
		SPARK_STATUS_OK, "ngram 2-slot ok");
}

int main(void)
{
	static SparkDeviceOps ops;
	Expect(SparkDeviceOpsOpen(&ops, "stub.metallib") == SPARK_STATUS_OK, "open ops");
	TestConvAndSsm(&ops, 0);
	TestSsmTreeAndDelta(&ops, 0);
	TestIndexerAndPagedKv(&ops, 0);
	TestCompressAndNgram(&ops, 0);
	SparkDeviceOpsClose(&ops);
	if (g_fail != 0u)
		return 1;
	printf("PASS test_device_ops_it03\n");
	return 0;
}

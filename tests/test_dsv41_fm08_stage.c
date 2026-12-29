#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparkpipe/spark_dsv41_flash_stage_model.h"
#include "dsv41_flash_stage.h"

static uint32_t g_fail;

static void Expect(uint32_t ok, const char *msg)
{
	if (!ok) {
		fprintf(stderr, "FAIL test_dsv41_fm08_stage: %s\n", msg);
		g_fail++;
	}
}

static void TestSiblingTruncation(void)
{
	static D41ModelState st;
	char out[1024], long_pack[1100], fit_pack[1040];
	memset(&st, 0, sizeof(st));
	Expect(D41Sibling(0, "a.bin", out, sizeof(out)) == SPARK_STATUS_INVALID_ARGUMENT, "null path");
	Expect(D41Sibling("/x/p.bin", 0, out, sizeof(out)) == SPARK_STATUS_INVALID_ARGUMENT, "null sibling");
	Expect(D41Sibling("/x/p.bin", "a.bin", 0, sizeof(out)) == SPARK_STATUS_INVALID_ARGUMENT, "null out");
	Expect(D41Sibling("/x/p.bin", "a.bin", out, 0u) == SPARK_STATUS_INVALID_ARGUMENT, "zero cap");
	Expect(D41Sibling("pack.bin", "engram_tables.bin", out, sizeof(out)) == SPARK_STATUS_OK &&
		strcmp(out, "./engram_tables.bin") == 0, "relative sibling");
	Expect(D41Sibling("/srv/ckpt/pack.bin", "expert_placement.bin", out, sizeof(out)) == SPARK_STATUS_OK &&
		strcmp(out, "/srv/ckpt/expert_placement.bin") == 0, "dir sibling");
	memset(fit_pack, 'a', 1002u);
	memcpy(fit_pack + 1002u, "/p.bin", 7u);
	Expect(D41Sibling(fit_pack, "expert_placement.bin", out, sizeof(out)) == SPARK_STATUS_OK &&
		strlen(out) == 1023u, "exact 1023 byte sibling fits");
	memset(long_pack, 'a', 1003u);
	memcpy(long_pack + 1003u, "/p.bin", 7u);
	out[0] = 'x';
	Expect(D41Sibling(long_pack, "expert_placement.bin", out, sizeof(out)) == SPARK_STATUS_CAPACITY_EXCEEDED &&
		out[0] == '\0', "1024 byte sibling refused without truncation");
	memset(long_pack, 'a', 1012u);
	memcpy(long_pack + 1012u, "/p.bin", 7u);
	Expect(df_open_placement(&st, long_pack) == SPARK_STATUS_CAPACITY_EXCEEDED, "placement rejects truncated path");
	Expect(df_open_engram_tables(&st, long_pack) == SPARK_STATUS_CAPACITY_EXCEEDED, "tables rejects truncated path");
	Expect(DfOpenEngramShard(&st, long_pack) == SPARK_STATUS_CAPACITY_EXCEEDED, "shard rejects truncated path");
}

static void TestDumpWriteFailures(void)
{
	enum { ROWS = 2u, SE = ROWS * D41K_HC * D41_HIDDEN, RE = ROWS * D41_TOPK };
	static D41ModelState st;
	static uint16_t h_str[SE];
	static uint32_t h_rt[RE], h_step[32], d_step[16];
	static float h_wt[RE];
	uint16_t *d_str = 0;
	uint32_t *d_words = 0;
	uint8_t tiny[8];
	SparkStageRunnerStep step;
	D41Frame frame;
	memset(&st, 0, sizeof(st));
	memset(&step, 0, sizeof(step));
	memset(&frame, 0, sizeof(frame));
	Expect(SparkGpuMalloc((void **)&d_str, sizeof(h_str)) == SPARK_GPU_SUCCESS, "gpu alloc streams");
	Expect(SparkGpuMalloc((void **)&d_words, sizeof(d_step)) == SPARK_GPU_SUCCESS, "gpu alloc step");
	step.rows = ROWS;
	step.sequences = 1u;
	step.positions = d_words;
	step.sequence_of_row = d_words;
	step.sequence_row_indices = d_words;
	step.sequence_row_begin = d_words;
	step.recurrent_index = d_words;
	frame.current = &step;
	st.streams = d_str;
	st.dump_streams = h_str;
	st.dump_routes = h_rt;
	st.dump_weights = h_wt;
	st.dump_step_host = h_step;
	st.cur_step = &step;
	st.dump = tmpfile();
	Expect(st.dump != 0 && D41StageFinish(&st, &frame, 3u) == SPARK_STATUS_OK, "valid dump succeeds");
	Expect(ftell(st.dump) == (long)(16u + sizeof(h_str) + sizeof(h_rt) + sizeof(h_wt)), "valid dump bytes");
	fclose(st.dump);
	st.dump = fopen("/dev/null", "rb");
	Expect(st.dump != 0 && D41StageFinish(&st, &frame, 3u) == SPARK_STATUS_IO_ERROR, "readonly finish fails");
	Expect(D41DumpRows(&st, DfDim(0u, 1u), d_str, DfDim(1u, 8u)) == SPARK_STATUS_IO_ERROR, "readonly rows fails");
	Expect(D41DumpStep(&st) == SPARK_STATUS_IO_ERROR, "readonly step fails");
	fclose(st.dump);
	st.dump = fmemopen(tiny, sizeof(tiny), "wb");
	Expect(st.dump != 0 && D41StageFinish(&st, &frame, 3u) == SPARK_STATUS_IO_ERROR, "disk full finish fails");
	fclose(st.dump);
	st.dump = 0;
	SparkGpuFree(d_words);
	SparkGpuFree(d_str);
}

int main(void)
{
	TestSiblingTruncation();
	TestDumpWriteFailures();
	if (g_fail != 0u)
		return 1;
	printf("PASS test_dsv41_fm08_stage\n");
	return 0;
}

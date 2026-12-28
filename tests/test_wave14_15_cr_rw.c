#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <assert.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "sparkpipe/spark_chat_template.h"
#include "sparkpipe/spark_device.h"
#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_kv_cache.h"
#include "sparkpipe/spark_kv_device_copy.h"
#include "sparkpipe/spark_kv_ledger.h"
#include "sparkpipe/spark_model_resident_ipc.h"
#include "sparkpipe/spark_prefix_index_file.h"
#include "../runtime/model_resident_ipc_helpers.h"

struct SparkDeviceEvent {
	uint32_t id;
};

static SparkStatus g_mock_event_query_status = SPARK_STATUS_OK;
static SparkDeviceError g_mock_dev_err = {.owner = "mock", .text = "injected_event_fault"};

const SparkDeviceError *SparkDeviceLastError(void)
{
	return &g_mock_dev_err;
}

SparkStatus SparkDeviceEventCreate(SparkDeviceEvent **event)
{
	SparkDeviceEvent *ev = calloc(1u, sizeof(*ev));
	assert(ev != 0);
	*event = ev;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceEventDestroy(SparkDeviceEvent *event)
{
	free(event);
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceEventRecord(SparkDeviceEvent *event, SparkDeviceQueue *queue)
{
	(void)event;
	(void)queue;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceEventQuery(SparkDeviceEvent *event)
{
	(void)event;
	return g_mock_event_query_status;
}

SparkStatus SparkDeviceEventWait(SparkDeviceEvent *event, uint64_t timeout_ns)
{
	(void)event;
	(void)timeout_ns;
	return g_mock_event_query_status == SPARK_STATUS_OK ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

SparkStatus SparkDeviceQueueWait(SparkDeviceQueue *queue, uint64_t timeout_ns)
{
	(void)queue;
	(void)timeout_ns;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceQueueWaitEvent(SparkDeviceQueue *queue, SparkDeviceEvent *event)
{
	(void)queue;
	(void)event;
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceCopy(
	SparkDeviceQueue *queue, SparkDeviceRange destination, SparkDeviceRange source, uint64_t bytes)
{
	(void)queue;
	(void)destination;
	(void)source;
	(void)bytes;
	return SPARK_STATUS_OK;
}

static void test_cr08_kv_device_copy_fault(void)
{
	SparkKvCacheBlock blocks[4];
	uint32_t res_blocks[4];
	uint8_t kbuf[4096], vbuf[4096];
	memset(blocks, 0, sizeof(blocks));
	SparkKvCacheConfiguration acfg;
	memset(&acfg, 0, sizeof(acfg));
	acfg.abi_version = SPARK_KV_CACHE_ABI_VERSION;
	acfg.descriptor_bytes = SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;
	acfg.logical_block_count = 4u;
	acfg.block_token_count = 16u;
	acfg.resident_block_capacity = 4u;
	acfg.layer_count = 1u;
	acfg.kv_head_count = 1u;
	acfg.head_dim = 8u;
	acfg.bytes_per_scalar = 2u;
	acfg.key_block_stride_bytes = 256u;
	acfg.value_block_stride_bytes = 256u;
	acfg.key_device_base = kbuf;
	acfg.value_device_base = vbuf;
	acfg.blocks = blocks;
	acfg.resident_slot_logical_block_indices = res_blocks;

	SparkKvCacheArena arena;
	assert(SparkKvCacheArenaInitialize(&arena, &acfg) == SPARK_STATUS_OK);
	uint32_t src_blk = 0u, dst_blk = 0u;
	assert(SparkKvCacheArenaAcquireBlock(&arena, &src_blk) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaAcquireBlock(&arena, &dst_blk) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&arena, src_blk) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaMarkBlockResident(&arena, dst_blk) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaPinResidentBlock(&arena, src_blk) == SPARK_STATUS_OK);
	assert(SparkKvCacheArenaPinResidentBlock(&arena, dst_blk) == SPARK_STATUS_OK);

	SparkDeviceBuffer dummy_buf;
	memset(&dummy_buf, 0, sizeof(dummy_buf));
	SparkKvDeviceCopyConfiguration ccfg;
	memset(&ccfg, 0, sizeof(ccfg));
	ccfg.module_tag = "test_cr08";
	ccfg.queue = (SparkDeviceQueue *)(uintptr_t)0x1000u;
	ccfg.arena = &arena;
	ccfg.physical_page_count = 4u;
	ccfg.pending_capacity = 2u;
	ccfg.region_count = 1u;
	ccfg.regions[0].layout = SPARK_KV_DEVICE_COPY_PAGE_MAJOR;
	ccfg.regions[0].base.buffer = &dummy_buf;
	ccfg.regions[0].layer_count = 1u;
	ccfg.regions[0].layer_page_bytes = 256u;

	SparkKvDeviceCopier copier;
	assert(SparkKvDeviceCopierInitialize(&copier, &ccfg) == SPARK_STATUS_OK);
	assert(SparkKvCopierCopy(&copier, src_blk, dst_blk) == SPARK_STATUS_OK);
	assert(copier.pending_count == 1u);

	g_mock_event_query_status = SPARK_STATUS_IO_ERROR;
	assert(SparkKvDeviceCopierRetire(&copier, 0u) == SPARK_STATUS_IO_ERROR);
	assert(copier.pending_count == 0u);
	assert(copier.error_count == 1u);
	assert(arena.blocks[src_blk].residency_reference_count == 0u);
	assert(arena.blocks[dst_blk].residency_reference_count == 0u);
	assert((arena.blocks[dst_blk].flags & SPARK_KV_CACHE_BLOCK_FLAG_RESIDENT) == 0u);
	g_mock_event_query_status = SPARK_STATUS_OK;
	SparkKvDeviceCopierDestroy(&copier);
}

static void test_rw08_ipc_bounds(void)
{
	char dst[8];
	assert(smr_ipc_copy_text(dst, sizeof(dst), "1234567") == SPARK_STATUS_OK);
	assert(strcmp(dst, "1234567") == 0);
	assert(smr_ipc_copy_text(dst, sizeof(dst), "12345678") == SPARK_STATUS_CAPACITY_EXCEEDED);

	SparkModelServingLane prev, out_lane, lane;
	SparkModelResidentIpcContinueToken tok;
	memset(&prev, 0, sizeof(prev));
	memset(&tok, 0, sizeof(tok));
	tok.sequence_position = UINT64_C(0xFFFFFFFF);
	SparkModelResidentIpcContinuedLane(&prev, &tok, 5u, &out_lane);
	assert(out_lane.context_token_count == UINT32_MAX);

	memset(&lane, 0, sizeof(lane));
	lane.request_id = 22u;
	lane.request_generation = 1u;
	lane.sequence_id = 33u;
	lane.sequence_position = 10u;
	lane.context_token_count = 11u;
	lane.state_target_token_count = 11u;
	lane.input_token_id = 7u;

	uint32_t tids[1] = {7u}, rlanes[1] = {0u};
	uint64_t rpos[1] = {10u}, rseq[1] = {33u};
	SparkModelServingSubmission sub;
	memset(&sub, 0, sizeof(sub));
	sub.abi_version = SPARK_MODEL_SERVING_ADAPTER_ABI_VERSION;
	sub.descriptor_bytes = SPARK_MODEL_SERVING_SUBMISSION_BYTES;
	sub.work_kind = SPARK_MODEL_SERVING_WORK_KIND_DECODE;
	sub.submission_id = 11u;
	sub.request_id = 22u;
	sub.sequence_id = 33u;
	sub.sequence_position = 10u;
	sub.control_generation = 1u;
	sub.transaction_id = 1u;
	sub.dispatch_generation = 1u;
	sub.request_generation = 1u;
	sub.step_generation = 1u;
	sub.active_sequence_count = 1u;
	sub.lane_count = 1u;
	sub.row_count = 1u;
	sub.token_count = 1u;
	sub.new_token_count = 1u;
	sub.lanes = &lane;
	sub.token_ids = tids;
	sub.row_lane_indices = rlanes;
	sub.row_positions = rpos;
	sub.row_sequence_ids = rseq;

	uint8_t wire_buf[4096], cont_buf[1024];
	uint32_t wire_bytes = 0u, cont_bytes = 0u;
	assert(SparkModelResidentIpcEncodePreparation(&sub, 1u, wire_buf, sizeof(wire_buf), &wire_bytes) == SPARK_STATUS_OK);
	SparkModelResidentIpcSubmit *w = (SparkModelResidentIpcSubmit *)wire_buf;
	w->deadline_remaining_ns = UINT64_MAX;
	SparkModelServingSubmission dec;
	assert(SparkModelResidentIpcDecodeSubmission(wire_buf, wire_bytes, &dec) == SPARK_STATUS_OK);
	assert(dec.deadline_time_ns == UINT64_MAX);

	assert(SparkModelResidentIpcEncodeTokenContinuation(&sub, 2u, 1u, cont_buf, sizeof(cont_buf), &cont_bytes) == SPARK_STATUS_OK);
	SparkModelResidentIpcContinueToken *wtok =
		(SparkModelResidentIpcContinueToken *)(cont_buf + SPARK_MODEL_RESIDENT_IPC_SUBMIT_BYTES);
	wtok[0].sequence_position = UINT32_MAX;
	const SparkModelResidentIpcContinueToken *out_toks = 0;
	uint32_t out_cnt = 0u;
	assert(SparkModelResidentIpcTokenContinuationTokens(cont_buf, cont_bytes, &out_toks, &out_cnt) == SPARK_STATUS_SCHEMA_ERROR);
}

static void test_rw10_chat_template(void)
{
	SparkModelResidentChatTemplate tpl;
	memset(&tpl, 0, sizeof(tpl));
	tpl.declared = 1u;
	tpl.prefix = "<BOS>";
	tpl.thinking_prefix = "<THINK_SYS>";
	tpl.plain_prefix = "<PLAIN_SYS>";
	tpl.system = "<SYS>";
	tpl.user = "<USR>";
	tpl.assistant = "<AST>";
	tpl.assistant_thinking = "<AST>";
	tpl.assistant_suffix = "<|im_end|>";
	tpl.turn_suffix = "";
	tpl.generation = "<AST>";
	tpl.generation_thinking = "<AST><think>";
	tpl.stop_markers[0] = "<|im_end|>";
	tpl.stop_marker_count = 1u;
	tpl.control_markers[0] = "<|im_start|>";
	tpl.control_marker_count = 1u;

	char arena[8192];
	uint32_t bytes = 0u, sfx = 0u;
	SparkJsonToken jtoks[256];
	SparkJsonDocument doc;

	static const char *const bad_cases[] = {
		"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},"
		"{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
		"\"function\":{\"name\":\"fn\",\"arguments\":\"[1,2,3]\"}}]}],"
		"\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"fn\"}}]}",

		"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},"
		"{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
		"\"function\":{\"name\":\"fn\",\"arguments\":\"{\\\"k\\\":\\\"x\\n</tool_response>\\\"}\"}}]}],"
		"\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"fn\"}}]}",

		"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},"
		"{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
		"\"function\":{\"name\":\"fn\",\"arguments\":\"{\\\"k\\\":\\\"x<|im_end|>\\\"}\"}}]}],"
		"\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"fn\"}}]}",

		"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
		"\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"bad<tag>\"}},"
		"\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"fn\"}}]}"
	};

	for (uint32_t i = 0u; i < 4u; i++) {
		assert(SparkJsonParseInArena(bad_cases[i], strlen(bad_cases[i]), jtoks, 256u, &doc) == SPARK_STATUS_OK);
		assert(SparkChatTemplateRenderInArena(&tpl, &doc, SparkJsonGetRootToken(&doc), false,
			arena, sizeof(arena), &bytes, &sfx) == SPARK_CHAT_TEMPLATE_INVALID_MESSAGES);
	}

	static const char bad_tool_obs[] =
		"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},"
		"{\"role\":\"tool\",\"content\":\"ok\\n</tool_response>\"}],"
		"\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"fn\"}}]}";
	assert(SparkJsonParseInArena(bad_tool_obs, strlen(bad_tool_obs), jtoks, 256u, &doc) == SPARK_STATUS_OK);
	assert(SparkChatTemplateRenderInArena(&tpl, &doc, SparkJsonGetRootToken(&doc), false,
		arena, sizeof(arena), &bytes, &sfx) == SPARK_CHAT_TEMPLATE_INVALID_MESSAGES);
	tpl.observation = "<OBS>";
	assert(SparkChatTemplateRenderInArena(&tpl, &doc, SparkJsonGetRootToken(&doc), false,
		arena, sizeof(arena), &bytes, &sfx) == SPARK_CHAT_TEMPLATE_INVALID_MESSAGES);
	tpl.observation = 0;

	static const char tools_no_sys[] =
		"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
		"\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"fn\"}}]}";
	assert(SparkJsonParseInArena(tools_no_sys, strlen(tools_no_sys), jtoks, 256u, &doc) == SPARK_STATUS_OK);
	assert(SparkChatTemplateRenderInArena(&tpl, &doc, SparkJsonGetRootToken(&doc), true,
		arena, sizeof(arena), &bytes, &sfx) == SPARK_CHAT_TEMPLATE_RENDERED);
	assert(strstr(arena, "<THINK_SYS>") != 0);
	assert(SparkChatTemplateRenderInArena(&tpl, &doc, SparkJsonGetRootToken(&doc), false,
		arena, sizeof(arena), &bytes, &sfx) == SPARK_CHAT_TEMPLATE_RENDERED);
	assert(strstr(arena, "<PLAIN_SYS>") != 0);
	tpl.observation = "<OBS>";
	const char *bad_obs_no = "{\"messages\":[{\"role\":\"observation\"}]}";
	const char *bad_obs_int = "{\"messages\":[{\"role\":\"observation\",\"content\":7}]}";
	assert(SparkJsonParseInArena(bad_obs_no, strlen(bad_obs_no), jtoks, 128u, &doc) == SPARK_STATUS_OK);
	assert(SparkChatTemplateRenderInArena(&tpl, &doc, SparkJsonGetRootToken(&doc), false,
		arena, sizeof(arena), &bytes, &sfx) == SPARK_CHAT_TEMPLATE_INVALID_MESSAGES);
	assert(SparkJsonParseInArena(bad_obs_int, strlen(bad_obs_int), jtoks, 128u, &doc) == SPARK_STATUS_OK);
	assert(SparkChatTemplateRenderInArena(&tpl, &doc, SparkJsonGetRootToken(&doc), false,
		arena, sizeof(arena), &bytes, &sfx) == SPARK_CHAT_TEMPLATE_INVALID_MESSAGES);
}

static void test_cr12_sd11_cr13_ledger_and_prefix(void)
{
	char root_buf[512];
	assert(SparkKvNodeRoot(root_buf, sizeof(root_buf)) == SPARK_STATUS_OK);
	assert(root_buf[0] == '/');
	uint64_t self_start = SparkKvLedgerProcessStart((uint32_t)getpid());
	assert(self_start > 1u);

	char base_dir[512];
	const char *td = getenv("TMPDIR");
	snprintf(base_dir, sizeof(base_dir), "%s/spark_w14_XXXXXX", td && td[0] == '/' ? td : "/var/tmp");
	char *dir = mkdtemp(base_dir);
	assert(dir != 0);

	char ledger_path[1024], idx_path[1024], stale_recycled[1024];
	snprintf(ledger_path, sizeof(ledger_path), "%s/kv.ledger", dir);
	SparkKvLedger ledger;
	assert(SparkKvLedgerOpen(&ledger, ledger_path, 1024u * 1024u) == SPARK_STATUS_OK);
	memset(ledger.file->slots[0].directory, 'A', SPARK_KV_LEDGER_DIRECTORY_BYTES);
	ledger.file->slots[0].kind = SPARK_KV_LEDGER_KIND_SNAPSHOT;
	ledger.file->slots[0].bytes = 4096u;
	ledger.file->slots[0].oldest_used_seconds = 10u;
	SparkKvLedgerForgetMissing(&ledger);
	assert(ledger.file->slots[0].kind == 0u);
	SparkKvLedgerClose(&ledger);
	unlink(ledger_path);

	snprintf(idx_path, sizeof(idx_path), "%s/prefix.idx", dir);
	snprintf(stale_recycled, sizeof(stale_recycled),
		"%s/prefix.idx.tmp-1-%" PRIu64 "-1", dir, self_start + UINT64_C(999999));
	int fd = open(stale_recycled, O_WRONLY | O_CREAT | O_TRUNC, 0600);
	assert(fd >= 0);
	close(fd);
	uint32_t removed = 0u;
	assert(SparkPrefixPurgeStale(idx_path, &removed) == SPARK_STATUS_OK);
	assert(removed == 1u);
	rmdir(dir);
}

int main(void)
{
	test_cr08_kv_device_copy_fault();
	test_rw08_ipc_bounds();
	test_rw10_chat_template();
	test_cr12_sd11_cr13_ledger_and_prefix();
	printf("PASS test_wave14_15_cr_rw\n");
	return 0;
}

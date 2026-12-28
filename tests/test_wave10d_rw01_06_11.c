#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_draft_bridge.h"
#include "sparkpipe/spark_prefix_cache.h"

typedef struct TestMockDraftQueue {
	SparkStatus statuses[4];
	uint32_t server_st[4];
	uint32_t counts[4];
	uint32_t head;
	uint32_t tail;
	uint32_t poll_alive;
	uint8_t tag;
} TestMockDraftQueue;

static TestMockDraftQueue g_mock_dq;

static SparkStatus test_mock_db_reply(SparkDraftBridge *bridge, SparkDraftBridgeNode *nodes_out,
	uint32_t *node_count_out, SparkDraftBridgeProposalInfo *info_out)
{
	uint32_t idx;
	(void)bridge;
	if (g_mock_dq.head >= g_mock_dq.tail)
		return SPARK_STATUS_PENDING;
	idx = g_mock_dq.head;
	if (g_mock_dq.statuses[idx] == SPARK_STATUS_PENDING)
		return SPARK_STATUS_PENDING;
	g_mock_dq.head++;
	memset(info_out, 0, sizeof(*info_out));
	info_out->server_status = g_mock_dq.server_st[idx];
	*node_count_out = g_mock_dq.counts[idx];
	if (*node_count_out > 0u) {
		memset(nodes_out, 0, (size_t)(*node_count_out) * sizeof(nodes_out[0]));
		nodes_out[0].token_id = 11u;
		nodes_out[0].depth = 0u;
		nodes_out[0].score = 1.0f;
	}
	if (*node_count_out > 1u) {
		nodes_out[1].token_id = 22u;
		nodes_out[1].parent_index = 0u;
		nodes_out[1].depth = 1u;
		nodes_out[1].score = 0.9f;
	}
	return g_mock_dq.statuses[idx];
}

static uint32_t test_mock_db_poll(const SparkDraftBridge *bridge, int32_t *fd_out,
	uint32_t *events_out, uint64_t *deadline_ns_out)
{
	(void)bridge;
	if (fd_out != 0)
		*fd_out = 9;
	if (events_out != 0)
		*events_out = SPARK_DRAFT_BRIDGE_POLL_READ;
	if (deadline_ns_out != 0)
		*deadline_ns_out = 0u;
	return g_mock_dq.poll_alive;
}

#define SparkDraftBridgeReply test_mock_db_reply
#define SparkDraftBridgePoll test_mock_db_poll
#define SparkPrefixCacheReleaseSequence(c, seq) ((void)(c), (void)(seq), SPARK_STATUS_NOT_FOUND)
#include "../runtime/model_batch_engine.c"

static SparkModelBatchEngine g_eng;
static SparkModelServingAdapterDescriptor g_desc;
static SparkModelBatchRequestState g_reqs[4];
static uint32_t g_tok_buf[4u * 512u];
static SparkModelServingCacheIdentity g_id_buf[128];
static SparkModelServingLane g_lanes[4];
static uint64_t g_live_bits[1];
static SparkDraftBridgeNode g_discard_buf[16];
static SparkDraftBridgeNode g_ans_buf[SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE][16];

static void test_setup_wide_tree(SparkModelBatchRequestState *req)
{
	uint32_t i;
	memset(req, 0, sizeof(*req));
	req->request_id = 101u;
	req->generation = 1u;
	req->state = SPARK_MODEL_BATCH_REQUEST_READY_DECODE;
	req->prompt_token_count = 8u;
	req->computed_prompt_token_count = 8u;
	req->cache_published_token_count = 4u;
	req->draft_count = 10u;
	req->draft_parent_rows[0] = SPARK_SPECULATION_TREE_FRAME_NO_ROW;
	for (i = 0u; i < 5u; i++) {
		req->draft_parent_rows[2u * i + 1u] = 0u;
		req->draft_parent_rows[2u * i + 2u] = 2u * i + 1u;
		req->draft_tokens[2u * i] = 100u + 2u * i;
		req->draft_tokens[2u * i + 1u] = 101u + 2u * i;
	}
}

static void test_tree_id_bounds(void)
{
	SparkSpeculationTreeLayout layout;
	uint32_t i;
	memset(&g_eng, 0, sizeof(g_eng));
	memset(&g_desc, 0, sizeof(g_desc));
	g_desc.cache_block_token_count = 4u;
	g_eng.adapter_descriptor = &g_desc;
	g_eng.cache_block_token_count = 4u;
	g_eng.context_tokens = 512u;
	g_eng.max_context_tokens = 512u;
	g_eng.tree_slot_grain = 32u;
	g_eng.requests = g_reqs;
	g_eng.request_token_storage = g_tok_buf;
	g_eng.scratch_block_identities = g_id_buf;
	for (i = 0u; i < 32u; i++)
		g_tok_buf[i] = i + 1u;
	test_setup_wide_tree(&g_reqs[0]);
	g_reqs[0].draft_tree = 1u;
	g_reqs[0].draft_trunk_rows = 2u;
	SparkSha256Initialize(&g_reqs[0].cache_published_digest_context);
	assert(SparkModelBatchTreeLayout(&g_eng, &g_reqs[0], g_tok_buf, 7u, &layout) == SPARK_STATUS_OK);
	g_eng.scratch_block_identity_capacity = 16u;
	g_eng.max_ipc_block_identities = 128u;
	assert(SparkModelBatchTreeFits(&g_eng, &g_reqs[0], g_tok_buf, 7u) == 0u);
	g_eng.scratch_block_identity_count = 0u;
	memset(&g_lanes[0], 0, sizeof(g_lanes[0]));
	g_lanes[0].sequence_position = 7u;
	g_lanes[0].context_token_count = layout.context;
	SparkModelBatchVerifyIdentities(&g_eng, &g_reqs[0], 0u, &g_lanes[0]);
	assert(g_eng.scratch_block_identity_count == 16u);
	assert(g_eng.failed_status == SPARK_STATUS_CAPACITY_EXCEEDED);
	g_eng.failed_status = SPARK_STATUS_OK;
	g_eng.scratch_block_identity_capacity = 128u;
	assert(SparkModelBatchTreeFits(&g_eng, &g_reqs[0], g_tok_buf, 7u) == 1u);
	g_eng.scratch_block_identity_count = 0u;
	memset(&g_lanes[0], 0, sizeof(g_lanes[0]));
	g_lanes[0].sequence_position = 7u;
	g_lanes[0].context_token_count = layout.context;
	SparkModelBatchVerifyIdentities(&g_eng, &g_reqs[0], 0u, &g_lanes[0]);
	assert(g_eng.failed_status == SPARK_STATUS_OK);
	assert(g_eng.scratch_block_identity_count > 32u);
	assert(g_eng.scratch_block_identity_count <= 128u);
}

static void test_seed_orphan_eng(void)
{
	uint32_t i;
	memset(&g_eng, 0, sizeof(g_eng));
	memset(g_reqs, 0, sizeof(g_reqs));
	memset(&g_mock_dq, 0, sizeof(g_mock_dq));
	g_eng.draft_bridge = (SparkDraftBridge *)&g_mock_dq;
	g_eng.draft_discard_nodes = g_discard_buf;
	g_eng.requests = g_reqs;
	g_eng.request_capacity = 4u;
	for (i = 0u; i < 3u; i++) {
		g_reqs[i].state = SPARK_MODEL_BATCH_REQUEST_READY_DECODE;
		g_reqs[i].request_id = 500u + i;
		g_reqs[i].generation = 1u;
		g_reqs[i].prompt_token_count = 10u;
		g_reqs[i].generated_token_count = 1u;
	}
	for (i = 0u; i < SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE; i++) {
		g_eng.draft_answers[i].nodes = g_ans_buf[i];
		g_eng.draft_answers[i].held = 1u;
		g_eng.draft_answers[i].slot = 0u;
		g_eng.draft_answers[i].request_id = 500u;
		g_eng.draft_answers[i].generation = 1u;
		g_eng.draft_answers[i].position = 10u + i;
		g_eng.draft_answers[i].usable = 1u;
		g_eng.draft_answers[i].collected_ns = 100u + i;
	}
	g_eng.model_depth_predicted[0] = 4.0f;
	g_eng.model_depth_observed[0] = 3.0f;
}

static void test_orphan_drain(void)
{
	uint32_t i;
	SparkModelBatchDraftAnswer *orphan_ans;
	test_seed_orphan_eng();
	g_eng.draft_asks[0].open = 1u;
	g_eng.draft_asks[0].request_id = 501u;
	g_eng.draft_asks[0].slot = 1u;
	g_eng.draft_asks[0].generation = 1u;
	g_eng.draft_asks[0].position = 10u;
	g_eng.draft_ask_count = 1u;
	g_mock_dq.statuses[0] = SPARK_STATUS_PENDING;
	g_mock_dq.tail = 1u;
	g_mock_dq.poll_alive = 1u;
	SparkModelBatchCollectDraft(&g_eng);
	assert(g_eng.draft_ask_count == 1u);
	for (i = 0u; i < SPARK_MODEL_BATCH_MODEL_DRAFT_CACHE; i++)
		assert(g_eng.draft_answers[i].request_id == 500u && g_eng.draft_answers[i].held == 1u);
	g_eng.draft_asks[1].open = 1u;
	g_eng.draft_asks[1].request_id = 502u;
	g_eng.draft_asks[1].slot = 2u;
	g_eng.draft_asks[1].generation = 1u;
	g_eng.draft_asks[1].position = 10u;
	g_eng.draft_ask_count = 2u;
	g_mock_dq.statuses[0] = SPARK_STATUS_OK;
	g_mock_dq.counts[0] = 2u;
	g_mock_dq.poll_alive = 0u;
	SparkModelBatchCollectDraft(&g_eng);
	assert(g_eng.draft_ask_count == 0u);
	orphan_ans = mbe_find_dft_ans(&g_eng, &g_reqs[2], 2u, 10u);
	assert(orphan_ans != 0);
	assert(orphan_ans->usable == 0u);
	assert(g_eng.model_draft_failures == 1u);
	assert(g_eng.model_draft_declined == 0u);
	assert(g_eng.model_depth_predicted[0] == 4.0f);
}

static void test_pri_unlatch(void)
{
	SparkModelBatchPlan plan;
	memset(&g_eng, 0, sizeof(g_eng));
	memset(g_reqs, 0, sizeof(g_reqs));
	memset(g_live_bits, 0, sizeof(g_live_bits));
	g_eng.requests = g_reqs;
	g_eng.request_capacity = 4u;
	g_eng.live_slots = g_live_bits;
	g_eng.free_request_head = SPARK_MODEL_BATCH_NO_SLOT;
	g_eng.max_context_tokens = 16u;
	g_eng.request_token_storage = g_tok_buf;
	g_reqs[0].state = SPARK_MODEL_BATCH_REQUEST_READY_DECODE;
	g_reqs[0].request_id = 700u;
	g_reqs[0].sequence_id = 700u;
	g_reqs[0].priority = SPARK_MODEL_BATCH_PRIORITY_BACKGROUND;
	g_reqs[0].resident_sequence_slot = SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT;
	SparkModelBatchMarkLive(&g_eng, 0u, 1u);
	g_reqs[1].state = SPARK_MODEL_BATCH_REQUEST_READY_DECODE;
	g_reqs[1].request_id = 701u;
	g_reqs[1].sequence_id = 701u;
	g_reqs[1].priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
	g_reqs[1].resident_sequence_slot = SPARK_MODEL_SERVING_NO_RESIDENT_SEQUENCE_SLOT;
	SparkModelBatchMarkLive(&g_eng, 1u, 1u);
	g_eng.live_request_count = 2u;
	g_eng.served_priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
	SparkSpeculationFrameObserveChain(&g_eng.frame_model, 4u, 64u, 4000000u);
	memset(&plan, 0, sizeof(plan));
	plan.lanes = 1u;
	mbe_cap_bg_plan(&g_eng, &g_reqs[0], 32u, &plan);
	assert(plan.cost_cap_ns > 0.0f);
	SparkModelBatchFreeRequest(&g_eng, &g_reqs[1]);
	assert(g_eng.served_priority == SPARK_MODEL_BATCH_PRIORITY_BACKGROUND);
	memset(&plan, 0, sizeof(plan));
	plan.lanes = 1u;
	mbe_cap_bg_plan(&g_eng, &g_reqs[0], 32u, &plan);
	assert(plan.cost_cap_ns == 0.0f);
}


static SparkModelBatchDraftPlanState g_plan_scratch;
static SparkModelBatchSubmissionState g_subs[2];
static uint32_t g_sub_slots[8];
static uint32_t g_sub_pref[8];
static uint32_t g_scr_slots[4];
static uint32_t g_scr_pref[4];
static uint32_t g_scr_toks[64];
static uint32_t g_scr_lidx[64];
static uint64_t g_scr_pos[64];
static uint64_t g_scr_seq[64];
static uint32_t g_scr_rslot[64];
static uint32_t g_scr_par[64];

static void test_ipc_cap_and_plan_scratch(void)
{
	SparkSpeculationTreeLayout layout;
	MbeLaneInit lin;
	uint32_t i;
	memset(&g_eng, 0, sizeof(g_eng));
	memset(&g_desc, 0, sizeof(g_desc));
	g_desc.cache_block_token_count = 4u;
	g_eng.adapter_descriptor = &g_desc;
	g_eng.cache_block_token_count = 4u;
	g_eng.context_tokens = 512u;
	g_eng.max_context_tokens = 512u;
	g_eng.tree_slot_grain = 32u;
	g_eng.requests = g_reqs;
	g_eng.request_token_storage = g_tok_buf;
	g_eng.scratch_block_identities = g_id_buf;
	g_eng.draft_plan_scratch = &g_plan_scratch;
	g_eng.scratch_request_slots = g_scr_slots;
	g_eng.scratch_prefill_counts = g_scr_pref;
	g_eng.scratch_lanes = g_lanes;
	g_eng.scratch_token_ids = g_scr_toks;
	g_eng.scratch_row_lane_indices = g_scr_lidx;
	g_eng.scratch_row_positions = g_scr_pos;
	g_eng.scratch_row_sequence_ids = g_scr_seq;
	g_eng.scratch_row_slots = g_scr_rslot;
	g_eng.scratch_row_parent_rows = g_scr_par;
	g_eng.submissions = g_subs;
	g_eng.submission_capacity = 2u;
	g_eng.submission_request_slots = g_sub_slots;
	g_eng.submission_prefill_counts = g_sub_pref;
	g_eng.max_active_sequence_count = 4u;
	g_eng.scratch_row_capacity = 64u;
	for (i = 0u; i < 64u; i++)
		g_tok_buf[i] = i + 1u;
	test_setup_wide_tree(&g_reqs[0]);
	g_reqs[0].draft_tree = 1u;
	g_reqs[0].draft_trunk_rows = 2u;
	SparkSha256Initialize(&g_reqs[0].cache_published_digest_context);
	assert(SparkModelBatchTreeLayout(&g_eng, &g_reqs[0], g_tok_buf, 7u, &layout) == SPARK_STATUS_OK);
	g_eng.scratch_block_identity_capacity = 128u;
	g_eng.max_ipc_block_identities = 8u;
	assert(mbe_eff_id_cap(&g_eng) == 8u);
	assert(SparkModelBatchTreeFits(&g_eng, &g_reqs[0], g_tok_buf, 7u) == 0u);
	g_eng.scratch_block_identity_count = 0u;
	memset(&g_lanes[0], 0, sizeof(g_lanes[0]));
	g_lanes[0].sequence_position = 7u;
	g_lanes[0].context_token_count = layout.context;
	SparkModelBatchVerifyIdentities(&g_eng, &g_reqs[0], 0u, &g_lanes[0]);
	assert(g_eng.scratch_block_identity_count == 8u);
	assert(g_eng.failed_status == SPARK_STATUS_CAPACITY_EXCEEDED);
	g_eng.failed_status = SPARK_STATUS_OK;
	g_eng.scratch_block_identity_count = 0u;
	memset(&lin, 0, sizeof(lin));
	lin.slot = 0u;
	lin.seq_pos = 4u;
	lin.ctx_toks = 48u;
	lin.work_kind = SPARK_MODEL_SERVING_WORK_KIND_PREFILL;
	mbe_lane_emit_pub(&g_eng, &g_reqs[0], &g_lanes[0], &lin);
	assert(g_eng.scratch_block_identity_count == 8u);
	assert(g_eng.failed_status == SPARK_STATUS_CAPACITY_EXCEEDED);
	g_eng.selection_pending = 1u;
	g_subs[0].active = 1u;
	g_eng.next_submission_id = 5u;
	mbe_rollback_sub(&g_eng, &g_subs[0]);
	assert(g_eng.selection_pending == 0u);
	assert(g_subs[0].active == 0u);
	assert(g_eng.next_submission_id == 4u);
	assert(mbe_plan_bat_dfts(&g_eng, 0u) == 1u);
}

int main(void)
{
	test_tree_id_bounds();
	test_orphan_drain();
	test_pri_unlatch();
	test_ipc_cap_and_plan_scratch();
	printf("test_wave10d_rw01_06_11: PASS\n");
	return 0;
}

#include "sparkpipe/spark_ernie55_model.h"
#include "tests/test_wave10b_fm_mock.h"

static Gc4mState *test_fm01_setup_gc4(void)
{
	static uint16_t w_dummy[64];
	static float f_dummy[64];
	Gc4mState *st = (Gc4mState *)calloc(1u, sizeof(*st));
	assert(st != 0);
	st->hidden = 8u;
	st->heads = 1u;
	st->dense_inter = 8u;
	st->epsilon = 1.0e-5f;
	st->softcap = 30.0f;
	st->alpha_q = 1.0f;
	st->alpha_kv = 1.0f;
	st->multiprocessors = 48u;
	const size_t rbytes = (size_t)4u * GC4M_RING_EL * sizeof(uint16_t);
	assert(DsparkRingPoolInit(&st->ring, GC4M_WINDOW, 4u, rbytes, GC4M_RING_EL, &st->rings));
	for (uint32_t i = 0u; i < GC4M_SEQ_MAX; ++i) {
		st->seq_last_pos[i] = -1;
	}
	const size_t hb = GigaCarveHost(st, 0), db = GigaCarveDev(st, 0);
	assert(SparkGpuMallocHost((void **)&st->host_slab, hb) == SPARK_GPU_SUCCESS);
	assert(SparkGpuMalloc((void **)&st->dev_slab, db) == SPARK_GPU_SUCCESS);
	(void)GigaCarveHost(st, st->host_slab);
	(void)GigaCarveDev(st, st->dev_slab);
	st->embed = w_dummy;
	st->head = w_dummy;
	st->eh_proj = w_dummy;
	st->uk = w_dummy;
	st->uv = w_dummy;
	st->o_gate = w_dummy;
	st->ffn_gu = w_dummy;
	st->ffn_down = w_dummy;
	st->inv_freq = f_dummy;
	st->q_a.weight = w_dummy;
	st->q_b.weight = w_dummy;
	st->kv_a.weight = w_dummy;
	st->o_proj.weight = w_dummy;
	return st;
}

static void test_fm01_regressions(void)
{
	Gc4mState *st = test_fm01_setup_gc4();

	st->seq_last_pos[1] = 50;
	st->seq_last_h[8] = 0xDEADu;
	st->ring.sequences[0].positions[20] = 20;
	st->seq_last_pos[0] = 20;
	for (uint32_t i = 0u; i < 8u; ++i) {
		st->seq_last_h[i] = 0x7777u;
	}
	assert(Gc4mCopySlots(&st->ring.sequences[1], &st->ring.sequences[0], 16u, 8u, st) == SPARK_STATUS_OK);
	assert(st->seq_last_pos[1] == 20 && st->seq_last_h[8] == 0x7777u);

	DsparkRingReset(GC4M_WINDOW, &st->ring.sequences[2]);
	st->seq_last_pos[2] = 19;
	assert(Gc4mCopySlots(&st->ring.sequences[2], &st->ring.sequences[0], 0u, 8u, st) == SPARK_STATUS_OK);
	assert(st->seq_last_pos[2] == -1);

	uint16_t tap_rows[32];
	uint32_t tap_toks[4] = { 10u, 11u, 12u, 13u };
	for (uint32_t i = 0u; i < 32u; ++i) {
		tap_rows[i] = (uint16_t)(0x1000u + (i / 8u));
	}
	SparkTapStreamHello hello;
	uint32_t req_idx = 0u;
	SparkTapStreamReaderFrame fr;
	memset(&hello, 0, sizeof(hello));
	hello.hidden = 8u;
	memset(&fr, 0, sizeof(fr));
	fr.hello = &hello;
	fr.required_index = &req_idx;
	fr.required_count = 1u;
	fr.row_elements = 8u;
	fr.header.sequence_id = 99u;
	fr.header.request_id = 1u;
	fr.header.control_generation = 1u;
	fr.header.first_position = 0u;
	fr.header.row_count = 4u;
	fr.rows = tap_rows;
	fr.tokens = tap_toks;
	assert(GigaIngest(st, &fr) == SPARK_STATUS_OK);

	SparkDraftBridgeNode nodes[8];
	uint32_t count = 0u;
	SparkDraftServerRequest req;
	memset(&req, 0, sizeof(req));
	req.sequence_id = 99u;
	req.position = 2u;
	req.anchor_token_id = 12u;
	req.committed_token_ids = tap_toks;
	req.committed_token_count = 4u;
	req.depth = 1u;
	req.max_depth = 1u;
	req.node_capacity = 4u;
	req.speculator_mask = 1u;
	assert(GigaPropose(st, &req, nodes, 8u, &count) == SPARK_DRAFTER_MODULE_PROPOSE_AWAIT_TAPS);

	uint16_t tap_rb[8];
	for (uint32_t i = 0u; i < 8u; ++i) {
		tap_rb[i] = 0xCAFEu;
	}
	fr.header.first_position = 1u;
	fr.header.row_count = 1u;
	fr.rows = tap_rb;
	fr.tokens = &tap_toks[1];
	assert(GigaIngest(st, &fr) == SPARK_STATUS_OK);
	__atomic_store_n(&g_gc4_last_fused_h0, 0u, __ATOMIC_RELEASE);
	assert(GigaPropose(st, &req, nodes, 8u, &count) == SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS);
	assert(__atomic_load_n(&g_gc4_last_fused_h0, __ATOMIC_ACQUIRE) == 0xCAFEu);

	req.position = 0u;
	assert(GigaPropose(st, &req, nodes, 8u, &count) == SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS);
	assert(__atomic_load_n(&g_gc4_last_fused_h0, __ATOMIC_ACQUIRE) == 0u);

	assert(gc4m_close(st) == SPARK_STATUS_OK);
}

static void test_fm02_regressions(void)
{
	Gc4mState gst;
	M4dState mst;
	uint8_t est[256];
	memset(&gst, 0, sizeof(gst));
	memset(&mst, 0, sizeof(mst));
	memset(est, 0, sizeof(est));
	gst.hidden = 8u;

	uint16_t dummy_row[8] = { 0u };
	uint32_t bad_gc = GC4M_VOCAB;
	uint32_t bad_m4 = M4D_VOCAB;
	uint32_t bad_e5 = SPARK_ERNIE55_MODEL_VOCAB;
	SparkTapStreamHello hello;
	uint32_t req_idx = 0u;
	SparkTapStreamReaderFrame fr;
	memset(&hello, 0, sizeof(hello));
	hello.hidden = 8u;
	memset(&fr, 0, sizeof(fr));
	fr.hello = &hello;
	fr.required_index = &req_idx;
	fr.required_count = 1u;
	fr.row_elements = 8u;
	fr.header.row_count = 1u;
	fr.rows = dummy_row;

	fr.tokens = &bad_gc;
	assert(gc4m_test_interface()->ingest(&gst, &fr) == SPARK_STATUS_INVALID_ARGUMENT);
	fr.tokens = &bad_m4;
	assert(m4d_test_interface()->ingest(&mst, &fr) == SPARK_STATUS_INVALID_ARGUMENT);
	fr.tokens = &bad_e5;
	assert(e55d_test_interface()->ingest(est, &fr) == SPARK_STATUS_INVALID_ARGUMENT);

	SparkDraftServerRequest req;
	SparkDraftBridgeNode nodes[4];
	uint32_t count = 0u;
	memset(&req, 0, sizeof(req));
	req.depth = 1u;
	req.max_depth = 1u;
	req.node_capacity = 4u;

	req.anchor_token_id = GC4M_VOCAB;
	assert(gc4m_test_interface()->propose(&gst, &req, nodes, 4u, &count) == SPARK_STATUS_INVALID_ARGUMENT);
	req.anchor_token_id = M4D_VOCAB;
	assert(m4d_test_interface()->propose(&mst, &req, nodes, 4u, &count) == SPARK_STATUS_INVALID_ARGUMENT);
	req.anchor_token_id = SPARK_ERNIE55_MODEL_VOCAB;
	assert(e55d_test_interface()->propose(est, &req, nodes, 4u, &count) == SPARK_STATUS_INVALID_ARGUMENT);

	req.anchor_token_id = 1u;
	req.position = (uint64_t)UINT32_MAX - M4D_BLOCK + 1u;
	assert(m4d_test_interface()->propose(&mst, &req, nodes, 4u, &count) == SPARK_STATUS_INVALID_ARGUMENT);
	req.position = (uint64_t)UINT32_MAX - SPARK_ERNIE55_MODEL_MTP_BLOCK + 1u;
	assert(e55d_test_interface()->propose(est, &req, nodes, 4u, &count) == SPARK_STATUS_INVALID_ARGUMENT);
}

typedef struct GraphReplayProbe {
	uint32_t calls;
	SparkStatus ret;
} GraphReplayProbe;

static SparkStatus probe_replay_cb(void *ctx)
{
	GraphReplayProbe *p = (GraphReplayProbe *)ctx;
	p->calls += 1u;
	return p->ret;
}

static void test_fm04_regressions(void)
{
	for (uint32_t mode = 0u; mode < 5u; ++mode) {
		SparkDrafterGraphCache cache;
		GraphReplayProbe pr = { 0u, SPARK_STATUS_OK };
		memset(&cache, 0, sizeof(cache));
		memset(&g_fail, 0, sizeof(g_fail));
		assert(SparkDrafterGraphRun(&cache, 0, 7u, probe_replay_cb, &pr) == SPARK_STATUS_OK);
		assert(pr.calls == 1u);
		pr.calls = 0u;
		if (mode == 0u) {
			pr.ret = SPARK_STATUS_IO_ERROR;
		} else if (mode == 1u) {
			g_fail.fail_end_cap = 1u;
		} else if (mode == 2u) {
			g_fail.fail_inst = 1u;
		} else if (mode == 3u) {
			g_fail.fail_upload = 1u;
		} else {
			g_fail.fail_launch = 1u;
		}
		SparkStatus st = SparkDrafterGraphRun(&cache, 0, 7u, probe_replay_cb, &pr);
		assert(st != SPARK_STATUS_OK);
		assert(pr.calls == 1u);
		assert(cache.disabled == 1u);
	}
	memset(&g_fail, 0, sizeof(g_fail));
	g_fail.poison_malloc = 1u;
	M4dState mst;
	memset(&mst, 0, sizeof(mst));
	assert(MtlSyncBuffers(&mst, true));
	for (uint32_t i = 0u; i < M4D_MARKOV; ++i) {
		assert(mst.rnn_state[i] == 0.0f);
	}
	(void)MtlSyncBuffers(&mst, false);
	g_fail.poison_malloc = 0u;
}

typedef struct Tp4BarrierMesh {
	pthread_barrier_t bar;
	uint64_t max_slots[4];
	uint16_t sum_slots[4][128];
} Tp4BarrierMesh;

typedef struct Tp4RankCtx {
	Tp4BarrierMesh *mesh;
	uint32_t rank;
	NemState *state;
	SparkNemotronHMtpDraftResult res;
} Tp4RankCtx;

static SparkStatus tp4_round_cb(
	void *context, SparkDeviceQueue *stream, uint32_t op, uint32_t stage,
	uint32_t rows, uint32_t row_elems, const void *local, void *full)
{
	Tp4RankCtx *rc = (Tp4RankCtx *)context;
	Tp4BarrierMesh *m = rc->mesh;
	(void)stream;
	(void)stage;
	if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64) {
		uint64_t v = 0u;
		memcpy(&v, local, sizeof(v));
		m->max_slots[rc->rank] = v;
		(void)pthread_barrier_wait(&m->bar);
		uint64_t best = m->max_slots[0];
		for (uint32_t r = 1u; r < 4u; ++r) {
			if (m->max_slots[r] > best) {
				best = m->max_slots[r];
			}
		}
		memcpy(full, &best, sizeof(best));
		(void)pthread_barrier_wait(&m->bar);
		return SPARK_STATUS_OK;
	}
	if (op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16) {
		const size_t n = row_elems > 0u ? (size_t)rows * row_elems : (size_t)rows * 128u;
		assert(n <= 128u);
		memcpy(m->sum_slots[rc->rank], local, n * sizeof(uint16_t));
		(void)pthread_barrier_wait(&m->bar);
		uint16_t *dst = (uint16_t *)full;
		for (size_t i = 0u; i < n; ++i) {
			dst[i] = m->sum_slots[0][i];
		}
		(void)pthread_barrier_wait(&m->bar);
		return SPARK_STATUS_OK;
	}
	return SPARK_STATUS_UNSUPPORTED;
}

static void init_nem_mtp_rank_state(NemState *s, uint32_t rank, SparkStageRunnerServices *svc, float *rk_scale)
{
	static uint16_t w_ones[4096];
	memset(s, 0, sizeof(*s));
	s->pack_state.base.tp_degree = 4u;
	s->pack_state.base.tp_rank = rank;
	s->pack_state.base.max_rows = 8u;
	static LmKvAccessError kv_err_cells[4];
	s->pack_state.base.slots = 4u;
	s->pack_state.base.services = svc;
	s->pack_state.base.kv_error = &kv_err_cells[rank];
	s->cfg.hidden = 128u;
	s->cfg.layers = 1u;
	s->cfg.vocab = 256u;
	s->cfg.local_vocab = 64u;
	s->cfg.num_attn_heads = 8u;
	s->cfg.local_q_heads = 2u;
	s->cfg.num_kv_heads = 4u;
	s->cfg.local_kv_heads = 1u;
	s->cfg.head_dim = 128u;
	s->cfg.q_width = 256u;
	s->cfg.kv_width = 128u;
	s->cfg.qk_scale = 0.0883883f;
	s->cfg.eps = 1.0e-5f;
	s->cfg.mtp_layers = 2u;
	s->cfg.mtp_sublayers = 1u;
	s->cfg.mtp_use_repeated = 1u;
	s->cfg.mtp_phys_sublayers = 1u;
	s->cfg.mtp_block_type[0] = NEM_BLK_ATTN;
	s->mtp_attn_count = 1u;
	s->kv_slot_bytes = 512u;
	s->kv_page_bytes = 512u * NEM_PAGE_SLOTS;
	const uint64_t bytes = NemPlanFn(s, 0, 0u);
	assert(SparkGpuMalloc((void **)&s->pack_state.base.arena, (size_t)bytes) == SPARK_GPU_SUCCESS);
	(void)NemPlanFn(s, s->pack_state.base.arena, 0u);
	assert(NemUploadFn(s) == SPARK_STATUS_OK);
	s->embed_tokens = w_ones;
	s->norm_f = w_ones;
	*rk_scale = (float)rank;
	s->lm_head.weight = w_ones;
	s->lm_head.scale = rk_scale;
	s->lm_head.codec = NEM_CODEC_FP8_TENSOR;
	s->mtp[0].has_fusion = 1u;
	s->mtp[0].has_final_norm = 1u;
	s->mtp[0].enorm = w_ones;
	s->mtp[0].hnorm = w_ones;
	s->mtp[0].final_norm = w_ones;
	s->mtp[0].eh_proj.weight = w_ones;
	s->mtp[0].eh_proj.scale = rk_scale;
	s->mtp[0].eh_proj.codec = NEM_CODEC_FP8_TENSOR;
	s->mtp[0].blk.block_type = NEM_BLK_ATTN;
	s->mtp[0].blk.norm = w_ones;
	s->mtp[0].blk.q_proj = s->mtp[0].eh_proj;
	s->mtp[0].blk.k_proj = s->mtp[0].eh_proj;
	s->mtp[0].blk.v_proj = s->mtp[0].eh_proj;
	s->mtp[0].blk.o_proj = s->mtp[0].eh_proj;
}

static void free_nem_mtp_rank_state(NemState *s)
{
	(void)SparkGpuFree(s->pack_state.base.arena);
}

static void *tp4_worker_main(void *arg)
{
	Tp4RankCtx *rc = (Tp4RankCtx *)arg;
	uint16_t anchor[128];
	memset(anchor, 0, sizeof(anchor));
	anchor[0] = 0x3333u;
	const SparkNemotronHMtpDraftRequest req = { 2u, 511u, 7u, 2u, 48u, anchor };
	assert(SparkNemotronHMtpDraft(rc->state, &req, &rc->res, 0) == SPARK_STATUS_OK);
	return 0;
}

static void test_fm03_setup_tp4_and_ring_wrap(void)
{
	Tp4BarrierMesh mesh;
	Tp4RankCtx ctx[4];
	SparkStageRunnerServices svc[4];
	NemState *states = (NemState *)calloc(4u, sizeof(NemState));
	float scales[4];
	pthread_t tids[4];
	assert(states != 0);
	assert(pthread_barrier_init(&mesh.bar, 0, 4u) == 0);
	for (uint32_t r = 0u; r < 4u; ++r) {
		__atomic_store_n(&g_nem_embed_calls[r], 0u, __ATOMIC_RELEASE);
		memset(&svc[r], 0, sizeof(svc[r]));
		ctx[r].mesh = &mesh;
		ctx[r].rank = r;
		ctx[r].state = &states[r];
		svc[r].context = &ctx[r];
		svc[r].round = tp4_round_cb;
		init_nem_mtp_rank_state(&states[r], r, &svc[r], &scales[r]);
	}
	for (uint32_t r = 0u; r < 4u; ++r) {
		assert(pthread_create(&tids[r], 0, tp4_worker_main, &ctx[r]) == 0);
	}
	for (uint32_t r = 0u; r < 4u; ++r) {
		(void)pthread_join(tids[r], 0);
	}
	for (uint32_t r = 0u; r < 4u; ++r) {
		assert(ctx[r].res.drafted_count == 2u);
		assert(ctx[r].res.draft_tokens[0] == 142u);
		assert(ctx[r].res.draft_tokens[1] == 142u);
		assert(__atomic_load_n(&g_nem_embed_tok[r][0], __ATOMIC_ACQUIRE) == 7u);
		assert(__atomic_load_n(&g_nem_embed_tok[r][1], __ATOMIC_ACQUIRE) == 142u);
	}
	assert(__atomic_load_n(&g_nem_last_rope_pos, __ATOMIC_ACQUIRE) == 512u);
	assert(__atomic_load_n(&g_nem_last_store_pos, __ATOMIC_ACQUIRE) == 0u);
	assert(__atomic_load_n(&g_nem_last_ctx_len, __ATOMIC_ACQUIRE) == 512u);

	NemState *s0 = &states[0];
	s0->pack_state.base.services = &svc[0];
	assert(pthread_barrier_destroy(&mesh.bar) == 0);
	assert(pthread_barrier_init(&mesh.bar, 0, 1u) == 0);
	uint16_t out_h[256];
	uint32_t dev_seq[2] = { 0u, 2u };
	for (uint32_t i = 0u; i < 128u; ++i) {
		s0->hidden_bf16[i] = 0x1111u;
		s0->hidden_bf16[128u + i] = 0x2222u;
	}
	SparkStageRunnerStep step;
	memset(&step, 0, sizeof(step));
	step.hidden_bf16 = out_h;
	step.sequence_of_row = dev_seq;
	step.rows = 2u;
	step.sequences = 2u;
	NemFrame frame = { &step };
	assert(NemStepEnd(s0, &frame, SPARK_STATUS_OK, 0) == SPARK_STATUS_OK);

	SparkNemotronHMtpDraftResult dres;
	const SparkNemotronHMtpDraftRequest bad_slot_req = { 1u, 10u, 5u, 1u, 48u, 0 };
	assert(SparkNemotronHMtpDraft(s0, &bad_slot_req, &dres, 0) == SPARK_STATUS_INVALID_ARGUMENT);

	const SparkNemotronHMtpDraftRequest slot2_req = { 2u, 10u, 5u, 1u, 48u, 0 };
	__atomic_store_n(&g_nem_fused_h0[0], 0u, __ATOMIC_RELEASE);
	assert(SparkNemotronHMtpDraft(s0, &slot2_req, &dres, 0) == SPARK_STATUS_OK);
	assert(__atomic_load_n(&g_nem_fused_h0[0], __ATOMIC_ACQUIRE) == 0x2222u);

	assert(SparkNemotronHMtpReset(s0, 2u, 0) == SPARK_STATUS_OK);
	assert(SparkNemotronHMtpDraft(s0, &slot2_req, &dres, 0) == SPARK_STATUS_INVALID_ARGUMENT);

	(void)pthread_barrier_destroy(&mesh.bar);
	for (uint32_t r = 0u; r < 4u; ++r) {
		free_nem_mtp_rank_state(&states[r]);
	}
	free(states);
}

static SparkStatus open_nem_cfg_json(const char *path, const char *jtxt, NemState *ns)
{
	uint8_t img[1024];
	const uint32_t magic = SPARK_NAMED_PACK_MAGIC, ver = SPARK_NAMED_PACK_VERSION;
	const uint64_t jb = (uint64_t)strlen(jtxt);
	memset(img, 0, sizeof(img));
	memcpy(img, &magic, sizeof(magic));
	memcpy(img + sizeof(magic), &ver, sizeof(ver));
	memcpy(img + sizeof(magic) + sizeof(ver), &jb, sizeof(jb));
	memcpy(img + 16u, jtxt, (size_t)jb);
	FILE *f = fopen(path, "wb");
	assert(f != 0);
	assert(fwrite(img, 1u, sizeof(img), f) == sizeof(img));
	fclose(f);
	memset(ns, 0, sizeof(*ns));
	ns->pack_state.base.spec = &kNemSpec;
	ns->pack_state.base.slots = 4u;
	ns->pack_state.base.max_rows = 8u;
	SparkStageRunnerConfiguration rc;
	memset(&rc, 0, sizeof(rc));
	rc.tp_degree = 4u;
	rc.tp_rank = 0u;
	assert(SparkNamedPackOpen(
		path, SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION,
		SPARK_NAMED_PACK_ALIGNMENT, &ns->pack_state.pack) == SPARK_STATUS_OK);
	SparkStatus st = NemConfigFn(ns, &rc);
	SparkNamedPackClose(&ns->pack_state.pack);
	return st;
}

static void test_fm07_alloc_verify_and_cfg(const char *pack_path)
{
	NemState *ns = (NemState *)calloc(1u, sizeof(*ns));
	assert(ns != 0);
	ns->pack_state.base.slots = 4u;
	ns->cfg.vocab = 256u;
	ns->cfg.mtp_layers = 4u;

	uint32_t *drafts = (uint32_t *)malloc(3u * sizeof(uint32_t));
	uint32_t *short_tgt = (uint32_t *)malloc(3u * sizeof(uint32_t));
	uint32_t *full_tgt = (uint32_t *)malloc(4u * sizeof(uint32_t));
	assert(drafts != 0 && short_tgt != 0 && full_tgt != 0);
	for (uint32_t i = 0u; i < 3u; ++i) {
		drafts[i] = 10u + i;
		short_tgt[i] = 10u + i;
		full_tgt[i] = 10u + i;
	}
	full_tgt[3] = 99u;

	SparkNemotronHMtpVerifyResult vres;
	const SparkNemotronHMtpVerifyRequest zero_req = { 0u, 5u, 0u, 0u, drafts, short_tgt };
	assert(SparkNemotronHMtpVerify(ns, &zero_req, &vres) == SPARK_STATUS_INVALID_ARGUMENT);

	const SparkNemotronHMtpVerifyRequest short_req = { 0u, 5u, 3u, 3u, drafts, short_tgt };
	assert(SparkNemotronHMtpVerify(ns, &short_req, &vres) == SPARK_STATUS_INVALID_ARGUMENT);

	const SparkNemotronHMtpVerifyRequest ok_req = { 0u, 5u, 3u, 4u, drafts, full_tgt };
	assert(SparkNemotronHMtpVerify(ns, &ok_req, &vres) == SPARK_STATUS_OK);
	assert(vres.accepted_count == 3u && vres.bonus_token == 99u && vres.next_position == 9u);

	full_tgt[3] = 256u;
	assert(SparkNemotronHMtpVerify(ns, &ok_req, &vres) == SPARK_STATUS_INVALID_ARGUMENT);

	free(drafts);
	free(short_tgt);
	free(full_tgt);

	assert(open_nem_cfg_json(
		pack_path,
		"{\"format\":\"bf16\",\"config\":{\"tp_degree\":4,\"tp_rank\":0,"
		"\"hidden\":128,\"layers\":1,\"vocab\":256,\"layer_types_0\":3},\"tensors\":{}}",
		ns) == SPARK_STATUS_SCHEMA_ERROR);
	assert(open_nem_cfg_json(
		pack_path,
		"{\"format\":\"bf16\",\"config\":{\"tp_degree\":4,\"tp_rank\":0,"
		"\"hidden\":128,\"layers\":1,\"vocab\":256,\"mtp_layers\":1,\"mtp_sublayers\":1,"
		"\"mtp_types_0\":3},\"tensors\":{}}",
		ns) == SPARK_STATUS_SCHEMA_ERROR);
	assert(open_nem_cfg_json(
		pack_path,
		"{\"format\":\"bf16\",\"config\":{\"tp_degree\":4,\"tp_rank\":0,"
		"\"hidden\":128,\"layers\":1,\"vocab\":256,\"layer_types_0\":2},\"tensors\":{}}",
		ns) == SPARK_STATUS_SCHEMA_ERROR);

	assert(open_nem_cfg_json(
		pack_path,
		"{\"format\":\"bf16\",\"config\":{\"tp_degree\":4,\"tp_rank\":0,"
		"\"hidden\":128,\"layers\":5,\"vocab\":256,\"layer_types_0\":21},\"tensors\":{}}",
		ns) == SPARK_STATUS_OK);
	assert(ns->cfg.attn_layers == 3u);
	assert(ns->kv_desc.layers == 3u);
	assert(NemBaseC(ns)->spec->kv != 0 && NemBaseC(ns)->spec->kv->layers == 3u);

	uint8_t kv_pool[65536];
	uint32_t pt[16] = { 0u };
	SparkStageRunnerKv kv;
	memset(&kv, 0, sizeof(kv));
	kv.pool = kv_pool;
	kv.layer_count = 8u;
	kv.layer_page_bytes = ns->kv_page_bytes;
	kv.layer_stride_bytes = ns->kv_page_bytes * 4u;
	kv.page_table = pt;
	static LmKvAccessError fm07_kverr;
	ns->pack_state.base.kv_error = &fm07_kverr;
	kv.page_table_stride = 2u;
	kv.sequence_count = 4u;
	kv.pool_page_count = 4u;
	kv.context_shard = (SparkKvShard){ 1u, 0u, 1u };
	assert(NemAttachKv(ns, &kv) == SPARK_STATUS_INVALID_ARGUMENT);
	kv.layer_count = 3u;
	assert(NemAttachKv(ns, &kv) == SPARK_STATUS_OK);

	free(ns);
}

static SparkStatus fm09_copy_paged_rows(
	DsparkPagedSequence *dst, const DsparkPagedSequence *src, uint64_t at, uint64_t stop, void *ctx)
{
	uint32_t *calls = (uint32_t *)ctx;
	(void)dst;
	(void)src;
	assert(stop > at);
	(*calls)++;
	return SPARK_STATUS_OK;
}

static SparkStatus fm09_copy_ring_slots(
	DsparkRingSequence *dst, const DsparkRingSequence *src, uint32_t slot, uint32_t count, void *ctx)
{
	uint32_t *calls = (uint32_t *)ctx;
	(void)dst;
	(void)src;
	(void)slot;
	assert(count > 0u);
	(*calls)++;
	return SPARK_STATUS_OK;
}

static void test_fm09_ring_first_gt_zero(DsparkRingPool *rpool)
{
	uint32_t long_comm[20];
	SparkDraftServerRequest req;
	uint32_t copy_calls = 0u;
	for (uint32_t i = 0u; i < 20u; i++) {
		long_comm[i] = 100u + i;
	}
	DsparkRingReset(16u, &rpool->sequences[0]);
	rpool->sequences[0].live = 1u;
	rpool->sequences[0].id = 10u;
	rpool->sequences[0].last_used = 99u;
	for (uint32_t p = 4u; p < 20u; p++) {
		rpool->sequences[0].positions[p % 16u] = (int64_t)p;
		rpool->sequences[0].tokens[p % 16u] = (p == 5u) ? 9999u : long_comm[p];
	}
	DsparkRingReset(16u, &rpool->sequences[2]);
	rpool->sequences[2].live = 1u;
	rpool->sequences[2].id = 20u;
	memset(&req, 0, sizeof(req));
	req.sequence_id = 20u;
	req.position = 20u;
	req.committed_token_ids = long_comm;
	req.committed_token_count = 20u;
	assert(DsparkRingFillFromDonors(rpool, &rpool->sequences[2], &req, 4u, fm09_copy_ring_slots, &copy_calls) == SPARK_STATUS_OK);
	assert(copy_calls == 0u);
	assert(rpool->sequences[2].positions[4u % 16u] == -1);
	assert(rpool->sequences[2].positions[7u % 16u] == -1);
}

static void test_fm09_donor_fill(void)
{
	DsparkPagedPool *pool = (DsparkPagedPool *)calloc(1u, sizeof(DsparkPagedPool));
	DsparkPagedSequence *donor_ret, *donor_gap, *dst;
	uint32_t committed[12] = {10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u, 19u, 20u, 21u};
	SparkDraftServerRequest req;
	uint32_t copy_calls = 0u;
	DsparkRingPool rpool = {0};
	uint16_t *rcaches = 0;

	assert(pool != 0);
	DsparkPagedPoolConfig(pool, 4u, 8u, 64u, 80u, 8u, 8192u);
	assert(pool->sequences_max == DSPARK_PAGED_MAX_SEQ);
	assert(pool->slab_base != 0);

	donor_ret = DsparkPagedFind(pool, 1001u, 1u);
	assert(DsparkPagedEnsurePages(pool, donor_ret, 8u, 0) == SPARK_STATUS_OK);
	for (uint32_t i = 0u; i < 8u; i++) {
		donor_ret->held[i] = 1u;
		donor_ret->tokens[i] = committed[i];
	}
	donor_ret->held_end = 8u;
	donor_ret->retired = 1u;

	donor_gap = DsparkPagedFind(pool, 1002u, 1u);
	assert(DsparkPagedEnsurePages(pool, donor_gap, 8u, 0) == SPARK_STATUS_OK);
	for (uint32_t i = 0u; i < 8u; i++) {
		donor_gap->tokens[i] = committed[i];
		donor_gap->held[i] = (i == 5u) ? 0u : 1u;
	}
	donor_gap->held_end = 8u;

	dst = DsparkPagedFind(pool, 2001u, 1u);
	assert(DsparkPagedEnsurePages(pool, dst, 2u, 0) == SPARK_STATUS_OK);
	dst->held[0] = 1u;
	dst->tokens[0] = committed[0];
	dst->held_end = 1u;

	memset(&req, 0, sizeof(req));
	req.sequence_id = 2001u;
	req.position = 8u;
	req.committed_token_ids = committed;
	req.committed_token_count = 8u;

	assert(DsparkPagedTokensMatch(pool, dst, &req) == 0u);
	assert(dst->verified == 0u);

	assert(DsparkPagedFillFromDonors(pool, dst, &req, fm09_copy_paged_rows, &copy_calls) == SPARK_STATUS_OK);
	assert(copy_calls == 1u);
	assert(dst->held_end == 5u);
	assert(DsparkPagedSpanHeld(pool, dst, 0u, 5u) == 1u);
	assert(DsparkPagedSpanHeld(pool, dst, 0u, 6u) == 0u);
	assert(dst->held[5] == 0u && dst->held[6] == 0u);
	assert(DsparkPagedTokensMatch(pool, dst, &req) == 0u);

	for (uint32_t k = 5u; k < 8u; k++) {
		dst->held[k] = 1u;
		dst->tokens[k] = committed[k];
	}
	dst->held_end = 8u;
	assert(DsparkPagedTokensMatch(pool, dst, &req) == 1u);
	assert(dst->verified == 8u);

	dst->verified = 0u;
	dst->tokens[3] = 999u;
	assert(DsparkPagedTokensMatch(pool, dst, &req) == 0u);
	DsparkPagedFreeAll(pool);
	free(pool);

	assert(DsparkRingPoolInit(&rpool, 16u, 8u, 4096u, 32u, &rcaches));
	DsparkRingReset(16u, &rpool.sequences[0]);
	rpool.sequences[0].live = 1u;
	rpool.sequences[0].id = 1u;
	for (uint32_t i = 0u; i < 6u; i++) {
		if (i != 4u) {
			rpool.sequences[0].positions[i] = (int64_t)i;
			rpool.sequences[0].tokens[i] = committed[i];
		}
	}
	DsparkRingReset(16u, &rpool.sequences[1]);
	rpool.sequences[1].live = 1u;
	rpool.sequences[1].id = 2u;
	copy_calls = 0u;
	req.position = 6u;
	assert(DsparkRingFillFromDonors(&rpool, &rpool.sequences[1], &req, 0u, fm09_copy_ring_slots, &copy_calls) == SPARK_STATUS_OK);
	assert(rpool.sequences[1].positions[3] == 3);
	assert(rpool.sequences[1].positions[4] == -1);
	assert(rpool.sequences[1].positions[5] == -1);
	test_fm09_ring_first_gt_zero(&rpool);
	(void)SparkGpuFree(rcaches);
	DsparkRingPoolDestroy(&rpool);
}


int main(int argc, char **argv)
{
	test_fm09_donor_fill();
	const char *pack_path = argc > 1 ? argv[1] : "/tmp/nem_w10b_fm_probe.pack";
	test_fm01_regressions();
	test_fm02_regressions();
	test_fm04_regressions();
	test_fm03_setup_tp4_and_ring_wrap();
	test_fm07_alloc_verify_and_cfg(pack_path);
	printf("PASS test_wave10b_fm01_04_07 (FM-01, FM-02, FM-03, FM-04, FM-07)\n");
	return 0;
}

#ifndef DSV41_FLASH_STAGE_BIND_H
#define DSV41_FLASH_STAGE_BIND_H

static SparkStatus D41DenseManifest(const struct SparkWeightdManifest *m, void *ctx)
{
	(void)ctx;
	if (!m || m->range_count)
		return DfFail(SPARK_STATUS_SCHEMA_ERROR, "expected zero-range .experts manifest");
	return SPARK_STATUS_OK;
}

static SparkStatus D41SliceEntry(SparkWeightdLazyPack *pack, const D41PackEntry *e, uint32_t scale, const void **out)
{
	uint64_t off = e->payload_offset, b = scale ? e->scale_bytes : e->payload_bytes;
	if (scale)
		off = e->scale_offset;
	if (!b || SparkWeightdLazyPackSlice(pack, off, b, out) || !*out)
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

typedef struct DfBindCtx {
	D41ModelState *s;
	SparkWeightdLazyPack *lp;
	uint64_t cur;
	uint32_t layer;
} DfBindCtx;

static inline uint64_t DfSl4(uint32_t rf, uint32_t rows, uint32_t cf, uint32_t cols, uint32_t wd)
{
	uint64_t nw = wd ? 0u : 0x8000u;
	return ((uint64_t)rf << 48) | ((uint64_t)rows << 32) | ((nw | cf) << 16) | cols;
}

static uint32_t DfFp8GeomOk(const D41PackEntry *e, uint32_t rf, uint32_t cf, uint32_t rows, uint32_t cols)
{
	if (e->rows % D41_FP8_BLOCK || e->columns % D41_FP8_BLOCK || !rows || !cols)
		return 0u;
	if (rf % D41_FP8_BLOCK || cf % D41_FP8_BLOCK || cols % D41_FP8_BLOCK)
		return 0u;
	if (rf > e->rows || rows > e->rows - rf)
		return 0u;
	return cf <= e->columns && cols <= e->columns - cf;
}

static uint32_t DfFp8PsOk(const uint8_t *side, const void * const ps[2])
{
	if (!side)
		return 1u;
	return ps[0] && ps[1] && ((uintptr_t)ps[0] % 16u) == 0u;
}

static SparkStatus DfFp8At(DfBindCtx *b, const D41PackEntry *e, const void * const ps[2],
	D41Fp8Linear *out, uint64_t rfc_nw)
{
	if (!e || e->weight_codec != SPARK_WEIGHT_CODEC_FP8_E4M3)
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	uint32_t rf = (uint32_t)(rfc_nw >> 48), rows = (uint32_t)((rfc_nw >> 32) & 0xffffu);
	uint32_t cf = (uint32_t)((rfc_nw >> 16) & 0x7fffu), no_wd = (uint32_t)((rfc_nw >> 31) & 1u);
	uint32_t cols = (uint32_t)(rfc_nw & 0xffffu);
	rows = rows ? rows : e->rows;
	cols = cols ? cols : e->columns;
	if (!DfFp8GeomOk(e, rf, cf, rows, cols) || !DfFp8PsOk(b->s->fp8_side, ps))
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	uint32_t wr = cf == 0u && cols == e->columns;
	uint32_t mx_fit = cols % D41_MX_TILE_K == 0u && cols <= D41_MX_WIDTH && D41_MX_MIN_ROWS <= LM_SKINNY_ROWS_WIDE;
	uint32_t nw = !no_wd && !mx_fit;
	uint64_t sb = (((uint64_t)rows * (cols / D41_FP8_BLOCK)) + 255u) & ~255ull;
	uint64_t wb = wr ? 0u : (((uint64_t)rows * cols) + 255u) & ~255ull;
	uint64_t db = nw ? (((uint64_t)rows * cols * 2u) + 255u) & ~255ull : 0u;
	out->out_d = rows;
	out->in_d = cols;
	if (b->s->fp8_side) {
		uint8_t *rs = b->s->fp8_side + b->cur, *w = wr ? 0 : rs + sb;
		uint16_t *wd = nw ? (uint16_t *)(rs + sb + wb) : 0;
		D41Fp8SliceLaunchC(DfGridX(rows), 0, (const uint8_t *)ps[0], (const uint8_t *)ps[1],
			w, rs, wd, e->columns, rf, cf, cols);
		out->scale = rs;
		out->weight = wr ? (const uint8_t *)ps[0] + (uint64_t)rf * e->columns : w;
		out->wide = wd;
	}
	b->cur += sb + wb + db;
	return SPARK_STATUS_OK;
}

static SparkStatus DfFp8(DfBindCtx *b, uint32_t kind, D41Fp8Linear *out, uint64_t rfc_nw)
{
	const D41PackEntry *e = D41Find(b->s, kind, b->layer);
	const void *ps[2] = {0, 0};
	if (!e || D41SliceEntry(b->lp, e, 0u, &ps[0]) ||
		D41SliceEntry(b->lp, e, 1u, &ps[1]) ||
		DfFp8At(b, e, ps, out, rfc_nw))
		return DfFail(SPARK_STATUS_PARSE_ERROR, "layer %u kind %u invalid fp8 slice", b->layer, kind);
	return SPARK_STATUS_OK;
}

typedef struct DfRawBind {
	uint16_t kind, off;
	uint8_t sc, mode;
} DfRawBind;

#define DF_RB(k, f, sc, md) \
	{SPARK_DSV41_FLASH_STAGEPACK_TENSOR_##k, (uint16_t)offsetof(D41Layer, f), (sc), (md)}

static const DfRawBind kDfRawBinds[] = {
		DF_RB(ATTN_NORM, attn_norm, 0u, 0u), DF_RB(FFN_NORM, ffn_norm, 0u, 0u),
		DF_RB(Q_NORM, q_norm, 0u, 0u), DF_RB(KV_NORM, kv_norm, 0u, 0u),
		DF_RB(ATTN_SINK, sink, 0u, 0u), DF_RB(HC_ATTN_FN, hc_attn_fn, 0u, 0u),
		DF_RB(HC_ATTN_BASE, hc_attn_base, 0u, 0u), DF_RB(HC_ATTN_SCALE, hc_attn_scale, 0u, 0u),
		DF_RB(HC_FFN_FN, hc_ffn_fn, 0u, 0u), DF_RB(HC_FFN_BASE, hc_ffn_base, 0u, 0u),
		DF_RB(HC_FFN_SCALE, hc_ffn_scale, 0u, 0u), DF_RB(ROUTER, router, 0u, 0u),
		DF_RB(ROUTER_BIAS, router_bias, 0u, 0u), DF_RB(EXPERT_W13_SLICE, e_w13, 0u, 0u),
		DF_RB(EXPERT_W13_SLICE, e_w13_scale, 1u, 0u), DF_RB(EXPERT_W2_SLICE, e_w2, 0u, 0u),
		DF_RB(EXPERT_W2_SLICE, e_w2_scale, 1u, 0u), DF_RB(COMPRESSOR_WKV, c_wkv, 0u, 1u),
		DF_RB(COMPRESSOR_NORM, c_norm, 0u, 1u), DF_RB(INDEXER_WK, idx_wk, 0u, 1u),
		DF_RB(INDEXER_K_NORM, idx_kn, 0u, 1u), DF_RB(COMPRESSOR_WGATE, c_wgate, 0u, 2u),
		DF_RB(INDEXER_WEIGHTS_PROJ, idx_wp, 0u, 3u)
};

static SparkStatus DfBindLayerRaw(D41ModelState *s, SparkWeightdLazyPack *lp, uint32_t i, uint32_t *ix_out)
{
	D41Layer *l = &s->layers[i];
	uint32_t kv = D41KvSource(i), rt = D41Ratio(i), ix = rt > 0u && D41IndexSource(i);
	uint32_t en[4] = {1u, kv, kv && rt > 1u, ix};
	for (size_t t = 0u; t < CUDA_STAGE_ARRAY_LEN(kDfRawBinds); ++t) {
		if (!en[kDfRawBinds[t].mode])
			continue;
		const D41PackEntry *e = D41Find(s, kDfRawBinds[t].kind, i);
		const void *p = 0;
		if (!e || D41SliceEntry(lp, e, kDfRawBinds[t].sc, &p))
			return DfFail(SPARK_STATUS_PARSE_ERROR, "layer %u missing tensor %u", i, kDfRawBinds[t].kind);
		memcpy((uint8_t *)l + kDfRawBinds[t].off, &p, sizeof(p));
	}
	if (D41Find(s, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_ATTN_SINK, i)->columns != D41_HEADS)
		return DfFail(SPARK_STATUS_SCHEMA_ERROR, "layer %u sink count != %u", i, D41_HEADS);
	l->group_sink = l->sink + (uint64_t)(D41_ATTENTION_RANK(s) / 2u) * 2u * D41_LOCAL_HEADS;
	l->sink += (uint64_t)D41_ATTENTION_RANK(s) * D41_LOCAL_HEADS;
	*ix_out = ix;
	return SPARK_STATUS_OK;
}

#undef DF_RB

static SparkStatus DfBindSharedFp8(DfBindCtx *b, D41Layer *l)
{
	D41ModelState *s = b->s;
	uint64_t sh_up = DfSl4(s->shared_first, s->shared_width, 0u, 0u, 1u);
	D41_TRY(DfFp8(b, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_SHARED_W1, &l->sh_w1, sh_up));
	D41_TRY(DfFp8(b, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_SHARED_W3, &l->sh_w3, sh_up));
	if (D41_SHARED_ROUTED && !s->moe_whole) {
		uint32_t sr_cnt = D41_SHARED_ROUTED ? D41_TP : 0u;
		for (uint32_t src = 0u; src < sr_cnt; ++src) {
			uint32_t f, w;
			D41SharedSlice(src, &f, &w);
			D41_TRY(DfFp8(b, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_SHARED_W2, &l->sh_w2_part[src],
				DfSl4(s->base.tp_rank * D41_HIDDEN_SLICE, D41_HIDDEN_SLICE, f, w, 1u)));
		}
	} else {
		D41_TRY(DfFp8(b, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_SHARED_W2, &l->sh_w2,
			DfSl4(0u, 0u, s->shared_first, s->shared_width, 1u)));
	}
	if (D41_ROWS) {
		uint32_t sf, sw;
		D41SharedPart(s->base.tp_rank, D41_TP, D41_MOE_INTER / D41_SHARED_GRANULE,
			D41_SHARED_GRANULE, &sf, &sw);
		D41_TRY(DfFp8(b, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_SHARED_W1, &l->sh_w1_split, DfSl4(sf, sw, 0u, 0u, 0u)));
		D41_TRY(DfFp8(b, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_SHARED_W3, &l->sh_w3_split, DfSl4(sf, sw, 0u, 0u, 0u)));
		D41_TRY(DfFp8(b, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_SHARED_W2, &l->sh_w2_split, DfSl4(0u, 0u, sf, sw, 0u)));
	}
	return SPARK_STATUS_OK;
}

static SparkStatus DfBindLayerFp8(DfBindCtx *b, D41Layer *l, uint32_t ix)
{
	uint64_t full = DfSl4(0u, 0u, 0u, 0u, 1u);
	D41_TRY(DfFp8(b, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_Q_A, &l->q_a, full));
	D41_TRY(DfFp8(b, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_Q_B, &l->q_b, full));
	D41_TRY(DfFp8(b, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_KV_A, &l->kv_a, full));
	D41_TRY(DfFp8(b, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_O_B, &l->o_b, full));
	for (uint32_t g = 0u; g < D41_LOCAL_GROUPS; ++g)
		D41_TRY(DfFp8(b, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_O_A, &l->o_a[g],
			DfSl4(g * D41_GROUP_ROWS, D41_GROUP_ROWS, 0u, 0u, 1u)));
	D41_TRY(DfBindSharedFp8(b, l));
	if (ix)
		D41_TRY(DfFp8(b, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_INDEXER_Q_B, &l->idx_q_b, full));
	return SPARK_STATUS_OK;
}

static SparkStatus D41BindLayers(D41ModelState *s, SparkWeightdLazyPack *lp, uint64_t *side_bytes)
{
	DfBindCtx b = {s, lp, 0u, 0u};
	for (uint32_t i = 0u; i < D41_LAYERS; ++i) {
		uint32_t ix = 0u;
		b.layer = i;
		D41_TRY(DfBindLayerRaw(s, lp, i, &ix));
		D41_TRY(DfBindLayerFp8(&b, &s->layers[i], ix));
	}
	*side_bytes = b.cur;
	return SPARK_STATUS_OK;
}

static SparkStatus df_init_engram_copy(D41ModelState *s, uint64_t off, uint64_t b, uint8_t *tgt)
{
	uint64_t ch = 32ull << 20;
	uint8_t *bn = malloc((size_t)(b < ch ? b : ch));
	SparkStatus st = bn ? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
	for (uint64_t d = 0u; d < b && !st; d += ch) {
		uint64_t pc = b - d < ch ? b - d : ch;
		st = D41ReadFile(s->engram_path, off + d, bn, pc);
		if (!st &&
			DfSyncCopy(tgt + d, bn, (size_t)pc, SPARK_GPU_COPY_HOST_TO_DEVICE))
			st = SPARK_STATUS_IO_ERROR;
	}
	free(bn);
	if (st)
		SPARK_FAIL(st);
	return SPARK_STATUS_OK;
}

static SparkStatus df_init_engram_plane(D41ModelState *s, const D41PackEntry *e, uint32_t scale,
	uint64_t *res, const void **out)
{
	uint64_t off = scale ? e->scale_offset : e->payload_offset;
	uint64_t b = scale ? e->scale_bytes : e->payload_bytes;
	if (!D41_ENGRAM_DISK)
		return D41SliceEntry(s->engram_pack, e, scale, out);
	*out = 0;
	if (!b)
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if (s->engram_resident) {
		uint8_t *tgt = s->engram_resident + *res;
		D41_TRY(df_init_engram_copy(s, off, b, tgt));
		*out = tgt;
	}
	*res += (b + 255u) & ~255ull;
	return SPARK_STATUS_OK;
}

static SparkStatus D41BindEngram(D41ModelState *s, uint64_t *cur, uint64_t *res)
{
	DfBindCtx bc = {s, 0, *cur, 0u};
	for (uint32_t w = 0u; w < 2u; ++w) {
		const D41PackEntry *em = &s->engram_entries[w * 4u], *wkv = em + 1, *q = em + 2, *k = em + 3;
		D41Engram *e = &s->engram[w];
		const void *b = 0, *ps[2] = {0, 0};
		if (em->rows != e->local_rows || em->columns != D41_ENGRAM_HEAD_DIM)
			return DfFail(SPARK_STATUS_TARGET_MISMATCH,
				"engram layer %u holds %u x %u, expected %" PRIu64 " x %u",
				w == 0u ? 1u : 14u, em->rows, em->columns, e->local_rows, D41_ENGRAM_HEAD_DIM);
		if (wkv->rows != D41_ENGRAM_KV_ROWS || wkv->columns != D41_ENGRAM_EMBED ||
			q->rows != D41K_HC || q->columns != D41_HIDDEN)
			SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
		if (!D41_ENGRAM_DISK) {
			D41_TRY(D41SliceEntry(s->engram_pack, em, 0u, &b));
			e->payload = (const uint8_t *)b;
		} else if (em->payload_bytes != (uint64_t)em->rows * D41_ENGRAM_HEAD_DIM) {
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
		D41_TRY(df_init_engram_plane(s, em, 1u, res, &b));
		e->scale = (const uint8_t *)b;
		D41_TRY(df_init_engram_plane(s, q, 0u, res, &b));
		e->q_weight = (const uint16_t *)b;
		D41_TRY(df_init_engram_plane(s, k, 0u, res, &b));
		e->k_weight = (const uint16_t *)b;
		D41_TRY(df_init_engram_plane(s, wkv, 0u, res, &ps[0]));
		D41_TRY(df_init_engram_plane(s, wkv, 1u, res, &ps[1]));
		D41_TRY(DfFp8At(&bc, wkv, ps, &e->wkv,
			DfSl4(s->base.tp_rank * D41_ENGRAM_KV_LOCAL, D41_ENGRAM_KV_LOCAL, 0u, D41_ENGRAM_EMBED, 1u)));
		if (D41_WHOLE)
			D41_TRY(DfFp8At(&bc, wkv, ps, &e->wkv_whole,
				DfSl4(0u, D41_ENGRAM_KV_ROWS, 0u, D41_ENGRAM_EMBED, 0u)));
	}
	*cur = bc.cur;
	return SPARK_STATUS_OK;
}

static uint64_t DfEngramCacheRows(uint32_t table_rows)
{
	static const char pfx[] = "MemAvailable:";
	FILE *f = fopen("/proc/meminfo", "r");
	char line[128];
	uint64_t avail_kb = 0u, rows = D41_ENGRAM_CACHE_ROWS;
	if (f) {
		while (fgets(line, sizeof(line), f))
			if (!strncmp(line, pfx, sizeof(pfx) - 1u)) {
				avail_kb = (uint64_t)strtoull(line + (sizeof(pfx) - 1u), 0, 10);
				break;
			}
		fclose(f);
	}
	if (avail_kb >= (24ull << 20))
		rows = 16777216ull;
	else if (avail_kb >= (14ull << 20))
		rows = 4194304ull;
	return rows > table_rows ? (uint64_t)table_rows : rows;
}

static SparkStatus DfOpenEngramRows(D41ModelState *s)
{
	for (uint32_t w = 0u; w < 2u; ++w) {
		const D41PackEntry *em = &s->engram_entries[w * 4u];
		SparkRowFileOptions opt = {em->payload_offset, em->rows, D41_ENGRAM_HEAD_DIM,
			DfEngramCacheRows(em->rows), D41_ENGRAM_READERS, 1u};
		SparkStatus st = SparkRowFileOpen(s->engram_path, &opt, &s->engram_file[w]);
		if (st)
			return DfFail(st, "engram rows layer %u in %s open failed status=%d",
				w == 0u ? 1u : 14u, s->engram_path, (int32_t)st);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus df_alloc_engram_bufs(D41ModelState *s)
{
	uint64_t ids = (uint64_t)s->base.max_rows * D41_ENGRAM_COLUMNS * 8u;
	uint64_t rows = (uint64_t)s->base.max_rows * D41_ENGRAM_COLUMNS * D41_ENGRAM_HEAD_DIM;
	s->engram_calls = calloc(2u * ((size_t)s->base.max_rows + 1u), sizeof(D41EngramCall));
	if (!s->engram_calls)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	D41_TRY(DfHostMap((void **)&s->engram_ids_host, (void **)&s->engram_ids, ids + sizeof(uint64_t)));
	D41_TRY(DfHostMap((void **)&s->engram_rows_host, (void **)&s->engram_rows, rows));
	for (uint32_t w = 0u; w < 2u; ++w) {
		D41_TRY(DfHostMap((void **)&s->engram_ahead_ids_host[w], (void **)&s->engram_ahead_ids[w], ids));
		D41_TRY(DfHostMap((void **)&s->engram_ahead_rows_host[w], (void **)&s->engram_ahead_rows[w], rows));
	}
	pthread_mutex_init(&s->engram_ahead.lock, 0);
	pthread_cond_init(&s->engram_ahead.wake, 0);
	pthread_cond_init(&s->engram_ahead.done, 0);
	if (pthread_create(&s->engram_ahead.thread, 0, D41EngramAheadWork, s))
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->engram_ahead.started = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus D41AttachEngram(D41ModelState *s, const SparkStageRunnerConfiguration *c)
{
	SparkWeightdLazyAttachRequest req = {0};
	SparkWeightdLazyPackOptions opt = {0};
	memcpy(req.identity.pack_sha256, s->engram_sha256, SPARK_SHA256_HEX_BYTES);
	snprintf(req.identity.model, sizeof(req.identity.model), "%s", "deepseek-v4.1-flash-engram");
	snprintf(req.identity.revision, sizeof(req.identity.revision), "%s", "official");
	req.identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
	req.identity.arena_bytes = s->engram_bytes;
	req.identity.topology = D41_TP;
	if (strlen(s->engram_path) >= sizeof(req.pack_path))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memcpy(req.pack_path, s->engram_path, strlen(s->engram_path) + 1u);
	opt.timeout_nanoseconds = SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS;
	opt.manifest_check = D41DenseManifest;
	opt.manifest_check_context = s;
	return SparkWeightdLazyPackCreate(c->weights.socket_path, &req, &opt, &s->engram_pack);
}

static SparkStatus DfInitBackupCells(D41ModelState *s, uint64_t g13, uint64_t g2)
{
	uint32_t bl = D41_BACKUP_LAYERS;
	uint64_t cb = (uint64_t)D41_LOCAL_EXPERTS * (g13 + g2), tc = 0u, off = 0u;
	for (uint32_t i = 0u; i < bl; ++i)
		tc += D41BackupCopies(i);
	if (SparkGpuMalloc((void **)&s->backup_cells, tc * cb)) {
		s->backup_cells = 0;
		return DfFail(SPARK_STATUS_CAPACITY_EXCEEDED, "failed allocating %" PRIu64 " backup bytes", tc * cb);
	}
	for (uint32_t i = 0u; i < bl; ++i) {
		uint64_t cp = D41BackupCopies(i);
		s->layers[i].e_w13_backup = s->backup_cells + off;
		s->layers[i].e_w2_backup = s->backup_cells + off + cp * D41_LOCAL_EXPERTS * g13;
		off += cp * cb;
	}
	s->backup_group13 = g13;
	s->backup_group2 = g2;
	s->backup_filled = 0u;
	return SPARK_STATUS_OK;
}

static void DfCellRows(uint32_t whole, uint32_t rows[2])
{
	rows[0] = 2u * (whole ? D41_MOE_INTER : D41_EXPERT_SLICE);
	rows[1] = whole ? D41_HIDDEN : D41_HIDDEN_SLICE;
}

static SparkStatus DfPackLayerCells(D41ModelState *s, uint32_t i, uint8_t * const place[2],
	uint8_t *scratch, uint64_t *sep)
{
	uint32_t whole = s->moe_whole, groups = whole ? D41_LOCAL_EXPERTS : D41_EXPERTS;
	uint32_t rows[2];
	DfCellRows(whole, rows);
	uint32_t cols[2] = {D41_HIDDEN, D41_MOE_INTER};
	D41Layer *l = &s->layers[i];
	const uint8_t *pl[2] = {l->e_w13, l->e_w2}, *sc[2] = {l->e_w13_scale, l->e_w2_scale};
	const uint8_t **cl[2] = {&l->e_w13_cells, &l->e_w2_cells};
	for (uint32_t m = 0u; m < 2u; ++m) {
		uint64_t bm = D41CellPackBytes(groups, rows[m], cols[m]), pb = (uint64_t)groups * rows[m] * cols[m] / 2u;
		uint8_t *tgt = place[m];
		if (tgt) {
			if (DfSyncCopy(scratch, tgt, bm, SPARK_GPU_COPY_DEVICE_TO_DEVICE) ||
				D41CellPackMxfp4(scratch, scratch + pb, tgt, groups, rows[m], cols[m], 0) != LM_LAUNCH_OK)
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		} else {
			tgt = s->cells + *sep;
			*sep += bm;
			if (D41CellPackMxfp4(pl[m], sc[m], tgt, groups, rows[m], cols[m], 0) != LM_LAUNCH_OK)
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		*cl[m] = tgt;
	}
	l->e_w13 = 0;
	l->e_w13_scale = 0;
	l->e_w2 = 0;
	l->e_w2_scale = 0;
	return SPARK_STATUS_OK;
}

static uint32_t DfCellEntryOk(const D41PackEntry *e, uint32_t groups, uint32_t r, uint32_t c)
{
	if (!e || e->group_count != groups || e->rows != r)
		return 0u;
	return e->columns == c / 2u && e->weight_codec == SPARK_WEIGHT_CODEC_MXFP4_E2M1;
}

static SparkStatus DfScanCells(D41ModelState *s, SparkWeightdLazyPack *lp, uint8_t *place[][2],
	const uint64_t bytes[2], uint64_t sep_inp[2])
{
	uint32_t kinds[2] = {SPARK_DSV41_FLASH_STAGEPACK_TENSOR_EXPERT_W13_SLICE,
		SPARK_DSV41_FLASH_STAGEPACK_TENSOR_EXPERT_W2_SLICE};
	uint32_t whole = s->moe_whole, groups = whole ? D41_LOCAL_EXPERTS : D41_EXPERTS;
	uint32_t rows[2];
	DfCellRows(whole, rows);
	uint32_t cols[2] = {D41_HIDDEN, D41_MOE_INTER};
	for (uint32_t i = 0u; i < D41_LAYERS; ++i) {
		for (uint32_t m = 0u; m < 2u; ++m) {
			const D41PackEntry *e = D41Find(s, kinds[m], i);
			void *reg = 0;
			if (!DfCellEntryOk(e, groups, rows[m], cols[m]))
				SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
			uint32_t adj = e->scale_offset == e->payload_offset + e->payload_bytes &&
				e->payload_bytes + e->scale_bytes == bytes[m];
			if (adj && SparkWeightdLazyPackPrivateSlice(lp, e->payload_offset, bytes[m], &reg) == SPARK_STATUS_OK) {
				place[i][m] = (uint8_t *)reg;
				sep_inp[1] += bytes[m];
			} else {
				sep_inp[0] += bytes[m];
			}
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus D41PackCells(D41ModelState *s, SparkWeightdLazyPack *lp)
{
	uint32_t whole = s->moe_whole, groups = whole ? D41_LOCAL_EXPERTS : D41_EXPERTS;
	uint32_t rows[2];
	DfCellRows(whole, rows);
	uint64_t bytes[2] = {D41CellPackBytes(groups, rows[0], D41_HIDDEN), D41CellPackBytes(groups, rows[1], D41_MOE_INTER)};
	uint8_t *place[D41_LAYERS][2], *scratch = 0;
	uint64_t si[2] = {0u, 0u}, sep = 0u;
	memset(place, 0, sizeof(place));
	D41_TRY(DfScanCells(s, lp, place, bytes, si));
	s->cells_bytes = si[0];
	uint64_t sb = bytes[0] > bytes[1] ? bytes[0] : bytes[1];
	uint32_t ok0 = !si[0] || SparkGpuMalloc((void **)&s->cells, si[0]) == SPARK_GPU_SUCCESS;
	uint32_t ok1 = !si[1] || SparkGpuMalloc((void **)&scratch, sb) == SPARK_GPU_SUCCESS;
	if (!ok0 || !ok1)
		return DfFail(SPARK_STATUS_CAPACITY_EXCEEDED, "failed allocating %" PRIu64 " cell bytes", si[0]);
	SparkStatus st = SPARK_STATUS_OK;
	for (uint32_t i = 0u; i < D41_LAYERS && !st; ++i)
		st = DfPackLayerCells(s, i, place[i], scratch, &sep);
	if (!st && D41_BACKUP_LAYERS != 0u && whole)
		st = DfInitBackupCells(s, bytes[0] / groups, bytes[1] / groups);
	if (SparkGpuDeviceSynchronize() && !st)
		st = SPARK_STATUS_INTERNAL_ERROR;
	if (scratch)
		SparkGpuFree(scratch);
	if (st)
		SPARK_FAIL(st);
	fprintf(stderr, "DSV41-CELLS rank=%u experts=%s in_place_bytes=%" PRIu64 " separate_bytes=%" PRIu64 "\n",
		s->base.tp_rank, whole ? "whole" : "slices", si[1], s->cells_bytes);
	return SPARK_STATUS_OK;
}

#endif

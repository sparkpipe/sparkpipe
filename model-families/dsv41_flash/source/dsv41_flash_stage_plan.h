#ifndef DSV41_FLASH_STAGE_PLAN_H
#define DSV41_FLASH_STAGE_PLAN_H

static SparkStatus D41Frequencies(float *t)
{
	D41_GPU(D41LaunchFrequencies(t, D41_ROPE_THETA, D41_COMPRESS_THETA,
		D41_YARN_FACTOR, D41_YARN_ORIGINAL, D41_BETA_FAST, D41_BETA_SLOW));
	D41_GPU(SparkGpuDeviceSynchronize());
	return SPARK_STATUS_OK;
}

static const D41PackEntry *D41Find(const D41ModelState *s, uint32_t k, uint32_t l)
{
	for (uint32_t i = 0u; i < s->header.tensor_count; ++i)
		if (s->entries[i].tensor_kind == k && s->entries[i].layer_index == l)
			return &s->entries[i];
	return 0;
}

static SparkStatus DfCheckPackDir(const D41ModelState *s, const char *path)
{
	static const char *const reasons[] = {
		"", "has a kind or shape this stage does not read",
		"holds bytes or offsets that do not match its shape",
		"is a global tensor with a layer or a duplicate",
		"is not a tensor of its layer, or a duplicate",
		"overlaps another tensor", "overlaps its own scales"
	};
	uint32_t at = 0u;
	int32_t chk = SparkDsv41FlashStagePackDirectoryCheck(&s->header, s->entries, &at);
	if (chk == 0)
		return SPARK_STATUS_OK;
	if (chk == SPARK_DSV41_FLASH_STAGEPACK_CHECK_GLOBALS)
		return DfFail(SPARK_STATUS_SCHEMA_ERROR, "%s lacks embedding, final norm or head", path);
	if (chk == SPARK_DSV41_FLASH_STAGEPACK_CHECK_LAYER_SET)
		return DfFail(SPARK_STATUS_SCHEMA_ERROR, "%s layer %u lacks expected tensor kinds", path, at);
	const D41PackEntry *e = &s->entries[at];
	const char *why = -chk < (int32_t)CUDA_STAGE_ARRAY_LEN(reasons) ? reasons[-chk] : "fails contract";
	return DfFail(SPARK_STATUS_SCHEMA_ERROR,
		"%s entry %u (kind %u layer %u, %u x %u x %u, %" PRIu64 " + %" PRIu64 " bytes) %s",
		path, at, e->tensor_kind, e->layer_index, e->group_count, e->rows, e->columns,
		e->payload_bytes, e->scale_bytes, why);
}

static uint64_t DfPlaceSpan(D41ModelState *s, size_t off, const uint64_t *sz, size_t n, uint8_t *base)
{
	uint64_t cur = 0u;
	for (size_t i = 0u; i < n; ++i) {
		cur = (cur + CUDA_STAGE_SLICE_ALIGNMENT - 1u) & ~(uint64_t)(CUDA_STAGE_SLICE_ALIGNMENT - 1u);
		if (base) {
			void *p = sz[i] ? base + cur : 0;
			memcpy((uint8_t *)s + off + i * sizeof(void *), &p, sizeof(p));
		}
		cur += sz[i];
	}
	return cur;
}

static uint64_t DfPlanAttnRows(const D41ModelState *s)
{
	uint64_t r = s->base.max_rows;
	uint64_t omax = (r + D41_OWN_ROWS_STEP - 1u) / D41_OWN_ROWS_STEP * (D41_OWN_ROWS_STEP / D41_TP);
	if (D41_ROWS && !s->dump && (r % D41_OWN_ROWS_STEP) == 0u && D41_OWN_ROWS_MIN < r)
		return omax > D41_OWN_ROWS_MIN ? omax : (uint64_t)D41_OWN_ROWS_MIN;
	return r;
}

static uint64_t DfPlanPersistPrefix(D41ModelState *s, uint8_t *base)
{
	uint64_t r = s->base.max_rows, routes = r * D41_TOPK, rp = r / D41_TP, ro = D41_ROWS ? 1u : 0u;
	uint64_t own_ok = D41_OWN_ROWS_MIN <= r ? 1u : 0u, ro_ok = ro * own_ok, nro_ok = (1u - ro) * own_ok;
	uint64_t mx_ok = D41_MX_MIN_ROWS <= r ? 1u : 0u, hd2 = D41_HEAD_DIM * 2u;
	uint64_t ob_n = nro_ok * D41_LAYERS * D41_TP * D41_HIDDEN * D41_WO_A_ROWS;
	const uint64_t pa[] = {
		r * D41K_HC * D41_HIDDEN * 2u, own_ok * r * D41K_HC * D41_HIDDEN * 2u, own_ok * r * D41K_HC * 4u,
		own_ok * rp * D41_HIDDEN * 2u, own_ok * rp * D41_HIDDEN * 2u,
		own_ok * rp * (D41_QLORA + D41_HEAD_DIM) * 2u,
		ro_ok * D41_TP * D41_WINDOW_EDGE_ROWS * hd2, ro_ok * rp * D41_HEAD_DIM * 8u,
		own_ok * rp * D41_INDEX_TOPK * 4u, ro_ok * r * 4u, ro * D41_TP * 4u, ro_ok * routes * 4u,
		ro * sizeof(D41Counts), ro * D41_TP * sizeof(D41Counts), ro * sizeof(D41Totals),
		ro * D41_BACKUP_COPIES * D41_EXPERTS * 2u, ob_n, ob_n / D41_FP8_BLOCK,
		mx_ok * r * D41_MX_WIDTH, mx_ok * r * D41_MX_WIDTH / D41_FP8_BLOCK
	};
	D41_STATIC_ASSERT((offsetof(D41ModelState, mx_scales) - offsetof(D41ModelState, streams)) /
		sizeof(void *) + 1u == CUDA_STAGE_ARRAY_LEN(pa), "persistent prefix mismatch");
	uint64_t end = DfPlaceSpan(s, offsetof(D41ModelState, streams), pa, CUDA_STAGE_ARRAY_LEN(pa), base);
	return (end + CUDA_STAGE_SLICE_ALIGNMENT - 1u) & ~(uint64_t)(CUDA_STAGE_SLICE_ALIGNMENT - 1u);
}

static uint64_t DfPlanPersistMid(D41ModelState *s, uint8_t *base)
{
	uint64_t off = DfPlanPersistPrefix(s, base);
	uint64_t r = s->base.max_rows, sl = s->base.slots, hd2 = D41_HEAD_DIM * 2u;
	uint64_t mix_r = r < 64u ? 5u * r : (320u > r ? 320u : r);
	const uint64_t pm[] = {
		r * D41_HIDDEN * 2u, r * D41_HIDDEN * 2u, r * hd2, r * hd2,
		mix_r * LM_HC_SINKHORN_PARTIALS(D41K_HC) * 4u, r * 4u, 4u,
		r * D41K_HC * 4u, r * D41K_HC * 4u, r * 64u, r * D41K_HC * 4u, r * 64u,
		r * D41K_HC * 4u, r * D41K_HC * 4u, r * D41_HEAD_DIM * 4u, r * D41_HEAD_DIM * 4u, r * hd2, r * hd2,
		r * 4u, r * 4u, r * 4u, r * D41K_ROPE_PAIRS * sizeof(D41Float2),
		r * D41K_ROPE_PAIRS * sizeof(D41Float2), sl * 4u, sl * 4u, r * 4u, r * 4u, r * 4u, r * 4u, 8u, r * 4u,
		r * D41_INDEX_TOPK * 4u, r * s->local_block_stride
	};
	D41_STATIC_ASSERT((offsetof(D41ModelState, block_mask) - offsetof(D41ModelState, x)) /
		sizeof(void *) + 1u == CUDA_STAGE_ARRAY_LEN(pm), "persistent mid mismatch");
	uint64_t end = off + DfPlaceSpan(s, offsetof(D41ModelState, x), pm, CUDA_STAGE_ARRAY_LEN(pm),
		base ? base + off : 0);
	return (end + CUDA_STAGE_SLICE_ALIGNMENT - 1u) & ~(uint64_t)(CUDA_STAGE_SLICE_ALIGNMENT - 1u);
}

static uint64_t DfPlanPersistent(D41ModelState *s, uint8_t *base)
{
	uint64_t off = DfPlanPersistMid(s, base);
	uint64_t r = s->base.max_rows, sl = s->base.slots, routes = r * D41_TOPK, hd2 = D41_HEAD_DIM * 2u;
	uint64_t wh = D41_WHOLE ? 1u : 0u, sp_only = 1u - wh, exch = sp_only * D41_TP;
	uint64_t sparse = (D41_ROWS && !D41_ENGRAM_DISK && D41_OWN_ROWS_MIN <= r) ? 1u : 0u;
	uint64_t ed = D41_ENGRAM_DISK ? 0u : 1u, mg_r = r < D41_OWN_ROWS_MIN ? r : D41_OWN_ROWS_MIN;
	uint64_t arows = DfPlanAttnRows(s);
	uint64_t mg_b = D41_TP * (s->moe_whole ? mg_r * D41_HIDDEN : r * D41_HIDDEN_SLICE) * 2u;
	(void)routes;
	const uint64_t pb[] = {
		(uint64_t)D41_LAYERS * D41_VERIFY_ROWS * hd2,
		(uint64_t)D41_PAIR_CACHES * D41_VERIFY_ROWS * D41_HEAD_DIM * 4u,
		(uint64_t)D41_PAIR_CACHES * D41_VERIFY_ROWS * D41_HEAD_DIM * 4u,
		exch * SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(s->max_positions, 1u) * D41_HIDDEN * 2u,
		sp_only * (uint64_t)D41_RING_LANDING_ROWS * D41_HIDDEN * 2u,
		exch * D41_RING_LANDING_ROWS * D41_HIDDEN * 2u, (3u * sl + 1u) * 4u,
		sp_only * r * D41_INDEX_TOPK * 4u, sp_only * r * (D41_TP + 1u) * 4u,
		arows * D41_LOCAL_HEADS * hd2, exch * r * D41_LOCAL_HEADS * hd2, r * D41_HIDDEN * 2u,
#if !D41_WHOLE
		routes * D41_MOE_INTER * 2u,
#endif
		D41_TP * r * D41_MOE_ROW_ELEMENTS * 2u, D41_TP * r * D41_MOE_ROW_ELEMENTS * 2u, mg_b,
		ed * r * D41_ENGRAM_COLUMNS * 8u, ed * r * D41_ENGRAM_COLUMNS * 8u,
		sparse * 2u * r * D41_ENGRAM_COLUMNS * 4u, sparse * 2u * D41_TP * D41_TP * 4u, sl * s->recurrent_bytes
	};
	D41_STATIC_ASSERT((offsetof(D41ModelState, recurrent) - offsetof(D41ModelState, verify_window)) /
		sizeof(void *) + 1u == CUDA_STAGE_ARRAY_LEN(pb), "persistent tail mismatch");
	uint64_t end = off + DfPlaceSpan(s, offsetof(D41ModelState, verify_window), pb, CUDA_STAGE_ARRAY_LEN(pb),
		base ? base + off : 0);
	if (base) {
		s->mx.codes = s->mx_codes;
		s->mx.scales = s->mx_scales;
	}
	return (end + CUDA_STAGE_SLICE_ALIGNMENT - 1u) & ~(uint64_t)(CUDA_STAGE_SLICE_ALIGNMENT - 1u);
}

static uint64_t DfPlanOverlayEngram(D41ModelState *s, uint8_t *ov)
{
	uint64_t r = s->base.max_rows;
	uint64_t erows = (r * D41_ENGRAM_EMBED + D41_HIDDEN - 1u) / D41_HIDDEN;
	uint64_t sparse = (D41_ROWS && !D41_ENGRAM_DISK && D41_OWN_ROWS_MIN <= r) ? 1u : 0u;
	uint64_t omax = (r + D41_OWN_ROWS_STEP - 1u) / D41_OWN_ROWS_STEP * (D41_OWN_ROWS_STEP / D41_TP);
	uint64_t es_b = sparse * D41_TP * omax * D41_ENGRAM_COLUMNS * D41K_ENGRAM_RECORD_BYTES;
	const uint64_t eng[] = {
		erows * D41_HIDDEN * 2u, es_b, es_b,
		r * D41_ENGRAM_KV_ROWS * 2u, r * D41_ENGRAM_KV_LOCAL * 2u, r * D41_ENGRAM_KV_ROWS * 2u
	};
	D41_STATIC_ASSERT((offsetof(D41ModelState, engram_kv_gathered) - offsetof(D41ModelState, engram_embed)) /
		sizeof(void *) + 1u == CUDA_STAGE_ARRAY_LEN(eng), "engram span mismatch");
	return DfPlaceSpan(s, offsetof(D41ModelState, engram_embed), eng, CUDA_STAGE_ARRAY_LEN(eng), ov);
}

static uint64_t DfPlanOverlayFront(D41ModelState *s, uint8_t *ov)
{
	uint64_t r = s->base.max_rows, scored = s->select_rows;
	uint64_t dest = D41DestinationStride(D41_RECORDED_ROWS(s), D41_LOCAL_HEADS) * 4u;
	uint64_t wh = D41_WHOLE ? 1u : 0u, sp_only = 1u - wh, exch = sp_only * D41_TP;
	uint64_t frows = r < D41FusedOutputRows ? r : (uint64_t)D41FusedOutputRows;
	uint64_t wga = r * D41_GROUP_WIDTH, wgb = frows * D41_LOCAL_HEADS * D41_HEAD_DIM;
	uint64_t wgm = wga > wgb ? wga : wgb, qg_w = D41_LOCAL_HEADS * D41_HEAD_DIM + D41_INDEX_PACK;
	uint64_t gi_b = (wh * wgm + sp_only * r * 2u * D41_LOCAL_HEADS * D41_HEAD_DIM) * 2u;
	uint64_t qg_b = D41_ROWS ? r * D41_INDEX_PACK * 2u : D41_TP * r * (wh * D41_INDEX_PACK + sp_only * qg_w) * 2u;
	const uint64_t attn[] = {
		r * D41_QLORA * 2u, r * D41_QLORA * 2u, DfPlanAttnRows(s) * qg_w * 2u, qg_b,
		r * D41_INDEX_DIM * 2u, r * D41_LOCAL_INDEX_HEADS * D41_INDEX_DIM * 2u,
		r * D41_INDEX_HEADS * D41_INDEX_DIM * 2u, r * D41_INDEX_HEADS * 2u,
		scored * s->local_score_stride * 4u, s->topk_entries * 4u, s->topk_entries * 4u,
		r * D41_INDEX_TOPK * 4u, r * D41_INDEX_TOPK * 8u, exch * r * D41_INDEX_TOPK * 8u,
		scored * s->local_block_stride * 4u, r * s->local_block_keep * 4u,
		sp_only * r * s->local_block_keep * 8u, exch * D41_SELECTION_CHUNK * s->local_block_keep * 8u,
		sp_only * D41_SELECTION_CHUNK * s->global_block_keep * 4u,
		exch * dest, (1u + sp_only * (D41_TP - 1u)) * dest, wh * r * D41_GROUP_ROWS * 2u, gi_b, r * D41_WO_A_ROWS * 2u
	};
	D41_STATIC_ASSERT((offsetof(D41ModelState, wo_a_out) - offsetof(D41ModelState, q_latent)) /
		sizeof(void *) + 1u == CUDA_STAGE_ARRAY_LEN(attn), "attn span mismatch");
	uint64_t eb = DfPlanOverlayEngram(s, ov);
	uint64_t ab = DfPlaceSpan(s, offsetof(D41ModelState, q_latent), attn, CUDA_STAGE_ARRAY_LEN(attn), ov);
	return eb > ab ? eb : ab;
}

static uint64_t D41StagePlan(void *m, uint8_t *base, uint32_t lane)
{
	D41ModelState *s = (D41ModelState *)m;
	(void)lane;
	uint64_t r = s->base.max_rows, routes = r * D41_TOPK, mw = s->moe_whole ? D41_HIDDEN : D41_HIDDEN_SLICE;
	const uint64_t moe[] = {
		r * D41_EXPERTS * 4u, routes * 4u, routes * 4u, routes * 4u, s->moe_whole ? routes * 4u : 0u,
		(D41_EXPERTS + 1u) * 4u, routes * 4u, routes * 4u, (D41_EXPERTS + 1u) * 4u, (D41_EXPERTS + 1u) * 4u,
		s->moe_whole ? 0u : routes * 2u * D41_EXPERT_SLICE * 2u,
#if D41_WHOLE
		routes * D41_MOE_INTER * 2u,
#endif
		routes * mw * 2u, r * mw * 2u,
		r * D41_MOE_INTER * 2u, r * D41_MOE_INTER * 2u, r * D41_MOE_INTER * 2u, r * D41_HIDDEN * 2u
	};
	D41_STATIC_ASSERT((offsetof(D41ModelState, shared_out) - offsetof(D41ModelState, router_logits)) /
		sizeof(void *) + 1u == CUDA_STAGE_ARRAY_LEN(moe), "moe span mismatch");
	uint64_t prefix = DfPlanPersistent(s, base);
	uint8_t *ov = base ? base + prefix : 0;
	uint64_t peak = DfPlanOverlayFront(s, ov);
	uint64_t mb = DfPlaceSpan(s, offsetof(D41ModelState, router_logits), moe, CUDA_STAGE_ARRAY_LEN(moe), ov);
	return prefix + (mb > peak ? mb : peak);
}

static SparkStatus D41ReadFile(const char *path, uint64_t off, void *tgt, uint64_t bytes)
{
	FILE *f = fopen(path, "rb");
	if (!f)
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	SparkStatus st = (fseeko(f, (off_t)off, SEEK_SET) == 0 && fread(tgt, 1u, (size_t)bytes, f) == bytes) ?
		SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	fclose(f);
	if (st != SPARK_STATUS_OK)
		SPARK_FAIL(st);
	return SPARK_STATUS_OK;
}

static uint64_t D41FileBytes(const char *path)
{
	FILE *f = fopen(path, "rb");
	uint64_t b = 0u;
	if (!f)
		return 0u;
	if (fseeko(f, 0, SEEK_END) == 0)
		b = (uint64_t)ftello(f);
	fclose(f);
	return b;
}

static SparkStatus D41Sibling(const char *p, const char *n, char *out, size_t cap)
{
	if (!p || !n || !out || !cap)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const char *sl = strrchr(p, '/');
	const size_t dl = sl ? (size_t)(sl - p) : 1u, nl = strlen(n);
	if (dl > (size_t)INT32_MAX || dl >= cap || nl >= cap - dl - 1u) {
		out[0] = '\0';
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	const int32_t rc = snprintf(out, cap, "%.*s/%s", (int32_t)dl, sl ? p : ".", n);
	if (rc < 0 || (size_t)rc >= cap) {
		out[0] = '\0';
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static inline uint32_t D41BackupRank(uint32_t c, uint32_t o, uint32_t sl)
{
	if (!c)
		return (o + 1u + sl % (D41_TP > 1u ? D41_TP - 1u : 1u)) % D41_TP;
	return (o + D41_TP / 2u + sl % (D41_TP > 1u ? D41_TP / 2u : 1u)) % D41_TP;
}

static void DfInitBackupMap(uint32_t copies, const uint8_t *lo, const uint8_t *ls,
	uint8_t *lb, uint16_t *at)
{
	for (uint32_t e = 0u; e < D41_EXPERTS; ++e) {
		at[lo[e] * D41_LOCAL_EXPERTS + ls[e]] = (uint16_t)e;
		for (uint32_t c = 0u; c < D41_BACKUP_COPIES; ++c)
			lb[c * D41_EXPERTS + e] = c < copies ? (uint8_t)D41BackupRank(c, lo[e], ls[e]) : UINT8_MAX;
	}
}

static uint32_t DfPlaceLayerBackups(uint32_t me, uint32_t l, const uint8_t *lo,
	const uint8_t *ls, uint8_t *lb_lg_at[3])
{
	uint8_t *lb = lb_lg_at[0], *lg = lb_lg_at[1];
	uint16_t *at = (uint16_t *)lb_lg_at[2];
	uint32_t placed[D41_BACKUP_COPIES][D41_TP], held[D41_EXPERTS];
	uint32_t copies = D41HasBackupLayer(l) ? D41BackupCopies(l) : 0u;
	memset(placed, 0, sizeof(placed));
	for (uint32_t e = 0u; e < D41_EXPERTS; ++e)
		held[e] = D41_HELD_EXPERTS;
	DfInitBackupMap(copies, lo, ls, lb, at);
	for (uint32_t c = 0u; c < copies; ++c) {
		for (uint32_t k = 0u; k < D41_EXPERTS; ++k) {
			uint32_t h = k / D41_LOCAL_EXPERTS, e = at[k], hdr = lb[c * D41_EXPERTS + e];
			uint32_t bad = hdr >= D41_TP || hdr == h || placed[c][hdr] >= D41_LOCAL_EXPERTS;
			if (bad || (c && hdr == lb[e]))
				return 0u;
			if (hdr == me)
				held[e] = (1u + c) * D41_LOCAL_EXPERTS + placed[c][hdr];
			placed[c][hdr]++;
		}
	}
	for (uint32_t e = 0u; e < D41_EXPERTS; ++e)
		lg[e] = lo[e] == me ? ls[e] : (uint8_t)held[e];
	return 1u;
}

static uint32_t df_alloc_backups(D41ModelState *s, const uint8_t *owner, const uint8_t *slot,
	uint8_t *backup, uint8_t *group)
{
	uint64_t tbl = (uint64_t)D41_LAYERS * D41_EXPERTS;
	s->owner_host = malloc((2u + D41_BACKUP_COPIES) * tbl);
	s->expert_at_host = malloc(
		(uint64_t)D41_LAYERS * D41_TP * D41_LOCAL_EXPERTS * sizeof(*s->expert_at_host));
	if (!s->owner_host || !s->expert_at_host)
		return 0u;
	s->backup_host = s->owner_host + tbl;
	s->group_host = s->owner_host + (1u + D41_BACKUP_COPIES) * tbl;
	for (uint32_t l = 0u; l < D41_LAYERS; ++l) {
		uint64_t base = (uint64_t)l * D41_EXPERTS;
		uint8_t *ptrs[3] = {
			backup + (uint64_t)l * D41_BACKUP_COPIES * D41_EXPERTS,
			group + base,
			(uint8_t *)(s->expert_at_host + (uint64_t)l * D41_TP * D41_LOCAL_EXPERTS)
		};
		if (!DfPlaceLayerBackups(s->header.tp_rank, l, owner + base, slot + base, ptrs))
			return 0u;
	}
	memcpy(s->owner_host, owner, tbl);
	memcpy(s->backup_host, backup, (uint64_t)D41_BACKUP_COPIES * tbl);
	memcpy(s->group_host, group, tbl);
	return 1u;
}

static uint32_t DfLoadPlacementIds(const char *path, uint16_t *ids)
{
	uint64_t tbl = (uint64_t)D41_LAYERS * D41_EXPERTS;
	uint32_t head[5];
	if (D41ReadFile(path, 0u, head, sizeof(head)) != SPARK_STATUS_OK ||
		D41ReadFile(path, sizeof(head), ids, tbl * 2u) != SPARK_STATUS_OK)
		return 0u;
	if (head[0] != SPARK_DSV41_FLASH_EXPERT_PLACEMENT_MAGIC || head[1] != 1u)
		return 0u;
	return head[2] == D41_LAYERS && head[3] == D41_TP && head[4] == D41_LOCAL_EXPERTS;
}

static uint32_t DfReadPlacement(const char *path, uint32_t placed, uint16_t *ids, uint8_t *maps)
{
	uint64_t tbl = (uint64_t)D41_LAYERS * D41_EXPERTS;
	if (placed && !DfLoadPlacementIds(path, ids))
		return 0u;
	for (uint32_t l = 0u; l < D41_LAYERS; ++l) {
		uint8_t *o = maps + (uint64_t)l * D41_EXPERTS, *sl = o + tbl;
		for (uint32_t i = 0u; i < D41_EXPERTS; ++i) {
			uint32_t e = ids[(uint64_t)l * D41_EXPERTS + i];
			if (e >= D41_EXPERTS || o[e])
				return 0u;
			o[e] = (uint8_t)(i / D41_LOCAL_EXPERTS + 1u);
			sl[e] = (uint8_t)(i % D41_LOCAL_EXPERTS);
		}
	}
	for (uint64_t i = 0u; i < tbl; ++i)
		maps[i] = (uint8_t)(maps[i] - 1u);
	return 1u;
}

static SparkStatus df_open_placement(D41ModelState *s, const char *pack_path)
{
	char path[1024];
	D41_TRY(D41Sibling(pack_path, "expert_placement.bin", path, sizeof(path)));
	uint64_t tbl = (uint64_t)D41_LAYERS * D41_EXPERTS, mb = (3u + D41_BACKUP_COPIES) * tbl;
	uint16_t *ids = malloc(tbl * sizeof(*ids));
	uint8_t *maps = calloc(mb, sizeof(*maps));
	if (!ids || !maps) {
		free(ids);
		free(maps);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	for (uint64_t i = 0u; i < tbl; ++i)
		ids[i] = (uint16_t)(i % D41_EXPERTS);
	uint32_t placed = (s->header.flags & SPARK_DSV41_FLASH_STAGEPACK_FLAG_PLACED_EXPERTS) != 0u;
	uint32_t valid = DfReadPlacement(path, placed, ids, maps);
	free(ids);
	if (valid)
		valid = df_alloc_backups(s, maps, maps + tbl, maps + 2u * tbl, maps + (2u + D41_BACKUP_COPIES) * tbl);
	if (!valid) {
		free(maps);
		return DfFail(SPARK_STATUS_PARSE_ERROR, "%s invalid placement for %u ranks x %u",
			path, D41_TP, D41_LOCAL_EXPERTS);
	}
	SparkStatus st = SPARK_STATUS_OK;
	if (SparkGpuMalloc((void **)&s->expert_owner, mb) != SPARK_GPU_SUCCESS ||
		DfSyncCopy(s->expert_owner, maps, mb, SPARK_GPU_COPY_HOST_TO_DEVICE) != SPARK_GPU_SUCCESS)
		st = SPARK_STATUS_CAPACITY_EXCEEDED;
	s->expert_slot = s->expert_owner + tbl;
	s->expert_backup = s->expert_owner + 2u * tbl;
	s->expert_group = s->expert_owner + (2u + D41_BACKUP_COPIES) * tbl;
	free(maps);
	if (st != SPARK_STATUS_OK)
		SPARK_FAIL(st);
	return SPARK_STATUS_OK;
}

static SparkStatus DfUploadEngramNums(D41ModelState *s, const uint64_t rows[2], const int64_t *num)
{
	size_t mul_b = D41_ENGRAM_MULTIPLIERS * 8u, col_b = D41_ENGRAM_COLUMNS * 8u;
	for (uint32_t w = 0u; w < 2u; ++w) {
		D41Engram *e = &s->engram[w];
		uint64_t part = (rows[w] + D41_TP - 1u) / D41_TP, first = (uint64_t)s->base.tp_rank * part;
		uint64_t rem = first >= rows[w] ? 0u : rows[w] - first;
		e->part = part;
		e->table_rows = rows[w];
		e->first_row = first;
		e->local_rows = rem < part ? rem : part;
		if (SparkGpuMalloc((void **)&e->multipliers, mul_b) != SPARK_GPU_SUCCESS ||
			SparkGpuMalloc((void **)&e->primes, col_b) != SPARK_GPU_SUCCESS ||
			SparkGpuMalloc((void **)&e->offsets, col_b) != SPARK_GPU_SUCCESS)
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		if (DfSyncCopy(e->multipliers, num + w * D41_ENGRAM_MULTIPLIERS, mul_b, SPARK_GPU_COPY_HOST_TO_DEVICE) ||
			DfSyncCopy(e->primes, num + 8u + w * D41_ENGRAM_COLUMNS, col_b, SPARK_GPU_COPY_HOST_TO_DEVICE) ||
			DfSyncCopy(e->offsets, num + 56u + w * D41_ENGRAM_COLUMNS, col_b, SPARK_GPU_COPY_HOST_TO_DEVICE))
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus df_open_engram_tables(D41ModelState *s, const char *pack_path)
{
	char path[1024];
	uint32_t head[5];
	uint64_t rows[2];
	int64_t num[8 + 48 + 48];
	size_t mb = D41_VOCAB * sizeof(int32_t);
	D41_TRY(D41Sibling(pack_path, "engram_tables.bin", path, sizeof(path)));
	uint32_t rd_ok = D41ReadFile(path, 0u, head, sizeof(head)) == SPARK_STATUS_OK &&
		D41ReadFile(path, sizeof(head), rows, sizeof(rows)) == SPARK_STATUS_OK &&
		D41ReadFile(path, sizeof(head) + sizeof(rows), num, sizeof(num)) == SPARK_STATUS_OK;
	uint32_t hd_ok = rd_ok && head[0] == D41_ENGRAM_TABLES_MAGIC && head[1] == 1u;
	if (!hd_ok || head[2] != D41_VOCAB || head[3] != D41_ENGRAM_COLUMNS)
		return DfFail(SPARK_STATUS_PARSE_ERROR, "%s is not the engram hash table file", path);
	s->engram_pad = (int32_t)head[4];
	int32_t *map = malloc(mb);
	if (!map || D41ReadFile(path, sizeof(head) + sizeof(rows) + sizeof(num), map, mb) != SPARK_STATUS_OK) {
		free(map);
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	}
	SparkGpuError ge = SparkGpuMalloc((void **)&s->token_map, mb);
	if (ge == SPARK_GPU_SUCCESS)
		ge = DfSyncCopy(s->token_map, map, mb, SPARK_GPU_COPY_HOST_TO_DEVICE);
	free(map);
	if (ge != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return DfUploadEngramNums(s, rows, num);
}

static SparkStatus DfOpenEngramShard(D41ModelState *s, const char *pack_path)
{
	char sha_path[1100];
	D41PackHeader h = {0};
	D41_TRY(D41Sibling(pack_path, "engram.spengram", s->engram_path, sizeof(s->engram_path)));
	const int32_t sn = snprintf(sha_path, sizeof(sha_path), "%s.digest", s->engram_path);
	if (sn < 0 || (size_t)sn >= sizeof(sha_path))
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->engram_bytes = D41FileBytes(s->engram_path);
	memset(s->engram_sha256, 0, sizeof(s->engram_sha256));
	FILE *f = fopen(sha_path, "rb");
	if (f) {
		if (fread(s->engram_sha256, 1u, SPARK_SHA256_HEX_BYTES - 1u, f) != SPARK_SHA256_HEX_BYTES - 1u)
			s->engram_sha256[0] = 0;
		fclose(f);
	}
	if (!s->engram_bytes || strlen(s->engram_sha256) != 64u ||
		D41ReadFile(s->engram_path, 0u, &h, sizeof(h)) != SPARK_STATUS_OK || h.magic != 0x31474544u)
		return DfFail(SPARK_STATUS_NOT_FOUND, "engram shard %s or .digest missing", s->engram_path);
	int32_t chk = SparkDsv41FlashEngramHeaderCheck(&h, &s->header, s->base.tp_rank, s->engram_bytes);
	if (chk != 0 || D41ReadFile(s->engram_path, h.directory_offset, s->engram_entries,
			sizeof(s->engram_entries)) != SPARK_STATUS_OK)
		return DfFail(SPARK_STATUS_TARGET_MISMATCH, "engram shard %s mismatch rank %u/%u (check %d)",
			s->engram_path, s->base.tp_rank, D41_TP, chk);
	uint32_t at = 0u;
	if (SparkDsv41FlashEngramDirectoryCheck(s->engram_entries, s->engram_bytes, &at) != 0)
		return DfFail(SPARK_STATUS_SCHEMA_ERROR, "engram shard %s entry %u invalid", s->engram_path, at);
	return SPARK_STATUS_OK;
}

static void DfStopEngramAhead(D41EngramAhead *a)
{
	if (!a->started)
		return;
	pthread_mutex_lock(&a->lock);
	a->stop = 1u;
	pthread_cond_signal(&a->wake);
	pthread_mutex_unlock(&a->lock);
	pthread_join(a->thread, 0);
	pthread_cond_destroy(&a->done);
	pthread_cond_destroy(&a->wake);
	pthread_mutex_destroy(&a->lock);
}

static void df_release_stage(void *m)
{
	D41ModelState *s = (D41ModelState *)m;
	if (s->engram_pack)
		SparkWeightdLazyPackDestroy(s->engram_pack);
	DfStopEngramAhead(&s->engram_ahead);
	for (uint32_t w = 0u; w < 2u; ++w)
		SparkRowFileClose(s->engram_file[w]);
	void *hp[] = {s->engram_ahead_ids_host[0], s->engram_ahead_ids_host[1], s->engram_ahead_rows_host[0],
		s->engram_ahead_rows_host[1], s->engram_ids_host, s->engram_rows_host,
		s->exchange_counts_host, s->exchange_totals_host};
	void *dp[] = {s->engram_resident, s->backup_cells, s->expert_owner, s->fp8_side, s->cells,
		s->token_map, s->full_frequency, s->engram[0].multipliers, s->engram[0].primes,
		s->engram[0].offsets, s->engram[1].multipliers, s->engram[1].primes, s->engram[1].offsets};
	SparkGpuEvent ev[] = {s->counts_ready, s->shared_join, s->shared_fork};
	void *cp[] = {s->engram_calls, s->owner_host, s->expert_at_host, s->dump_streams,
		s->dump_routes, s->dump_weights, s->dump_step_host, s->entries};
	for (size_t i = 0u; i < CUDA_STAGE_ARRAY_LEN(hp); ++i)
		if (hp[i])
			SparkGpuFreeHost(hp[i]);
	for (size_t i = 0u; i < CUDA_STAGE_ARRAY_LEN(dp); ++i)
		if (dp[i])
			SparkGpuFree(dp[i]);
	for (size_t i = 0u; i < CUDA_STAGE_ARRAY_LEN(ev); ++i)
		if (ev[i])
			SparkGpuEventDestroy(ev[i]);
	if (s->shared_stream)
		SparkGpuStreamDestroy(s->shared_stream);
	if (s->dump)
		fclose(s->dump);
	for (size_t i = 0u; i < CUDA_STAGE_ARRAY_LEN(cp); ++i)
		free(cp[i]);
}

static const CudaStageKvViewDesc kD41KvDescs[4] = {
	{0u, 3u, 0u, D41_RATIO2_PAGE_SLOTS, D41_RATIO2_PAGE_BYTES, D41_SLOT_BYTES, 0u,
		offsetof(D41ModelState, latent_views), 0},
	{1u, 1u, 3u, D41_RATIO1_PAGE_SLOTS, D41_RATIO1_PAGE_BYTES, D41_SLOT_BYTES, 0u,
		offsetof(D41ModelState, latent_views), 0},
	{0u, 3u, 0u, D41_RATIO2_PAGE_SLOTS, D41_RATIO2_PAGE_BYTES, D41_SLOT_BYTES, D41_HEAD_DIM * 2u,
		offsetof(D41ModelState, index_views), 0},
	{1u, 1u, 3u, D41_RATIO1_PAGE_SLOTS, D41_RATIO1_PAGE_BYTES, D41_SLOT_BYTES, D41_HEAD_DIM * 2u,
		offsetof(D41ModelState, index_views), 0}
};

static SparkStatus df_init_upload(void *model);

static const SparkGpuStageSpec kD41StageSpec = {
	"sparkpipe_dsv41_flash", "DSV41-STATE", 0, D41_TP, D41_HIDDEN, D41_VOCAB, D41_LAYERS, D41_EPS,
	0u, 0u, 0u, (uint32_t)sizeof(D41ModelState), SPARK_STATUS_UNSUPPORTED, kD41KvDescs,
	(uint32_t)CUDA_STAGE_ARRAY_LEN(kD41KvDescs), D41StageAccepts, 0, 0, 0, D41StagePlan,
	0, 0, 0, 0, 0, 0, df_init_upload, df_release_stage, DfRecurrentParts, DfReportFields,
	0, 0, 0, 0, 0
};

static uint32_t DfCheckPackHeader(const D41PackHeader *h, uint32_t tp_rank, uint64_t pb)
{
	if (h->magic != SPARK_DSV41_FLASH_STAGEPACK_MAGIC ||
		h->format_version != SPARK_DSV41_FLASH_STAGEPACK_FORMAT_VERSION ||
		h->tp_degree != D41_TP || h->tp_rank != tp_rank)
		return 0u;
	if (h->hidden_dimension != D41_HIDDEN || h->layer_count != D41_LAYERS ||
		h->vocab_count != D41_VOCAB || h->file_bytes != pb)
		return 0u;
	if (!h->tensor_count || h->header_bytes != sizeof(*h) ||
		h->directory_entry_bytes != sizeof(D41PackEntry) ||
		h->codec_abi_version != SPARK_WEIGHT_CODEC_ABI_VERSION)
		return 0u;
	if ((h->flags & ~SPARK_DSV41_FLASH_STAGEPACK_KNOWN_FLAGS) != 0u || h->stage_count != 1u ||
		h->stage_index != 0u || h->first_layer_index != 0u)
		return 0u;
	if (h->total_layer_count != D41_LAYERS || h->routed_expert_count != D41_EXPERTS ||
		h->linear_weight_codec != SPARK_WEIGHT_CODEC_FP8_E4M3 ||
		h->expert_weight_codec != SPARK_WEIGHT_CODEC_MXFP4_E2M1)
		return 0u;
	if (h->directory_offset < h->header_bytes || h->directory_offset > pb)
		return 0u;
	return h->tensor_count <= (pb - h->directory_offset) / sizeof(D41PackEntry);
}

static void DfConfigureStrides(D41ModelState *s)
{
	D41SharedSlice(s->base.tp_rank, &s->shared_first, &s->shared_width);
	s->shard.degree = D41_KV_TP;
	s->shard.rank = D41_KV_RANK(s);
	s->shard.grain = D41_GRAIN;
	s->local_score_stride = ((SparkKvShardGatherKeys(s->shard, s->max_positions) + 63u) / 64u) * 64u;
	s->select_rows = s->base.max_rows;
	if (D41_WHOLE && (uint64_t)s->select_rows * s->local_score_stride * 4u > D41_SELECT_BYTES)
		s->select_rows = (uint32_t)(D41_SELECT_BYTES / ((uint64_t)s->local_score_stride * 4u));
	s->global_score_stride = ((s->max_positions + 63u) / 64u) * 64u;
	s->candidate_blocks = s->max_positions > D41_CANDIDATE_ROWS ? 1u : 0u;
	if (s->candidate_blocks) {
		s->local_block_stride = ((s->local_score_stride / D41_GRAIN + 63u) / 64u) * 64u;
		s->global_block_stride = (((s->max_positions + D41_GRAIN - 1u) / D41_GRAIN + 63u) / 64u) * 64u;
		s->local_block_keep = s->local_block_stride < D41_CANDIDATE_BLOCKS ?
			s->local_block_stride : D41_CANDIDATE_BLOCKS;
		s->global_block_keep = s->global_block_stride < D41_CANDIDATE_BLOCKS ?
			s->global_block_stride : D41_CANDIDATE_BLOCKS;
		s->block_round_parts = 1u;
		while (s->local_block_keep * 4u / s->block_round_parts > D41_HIDDEN)
			s->block_round_parts *= 2u;
	}
	uint64_t loc = (uint64_t)s->select_rows *
		LmTopkExactCandidateEntries(s->local_score_stride, D41_INDEX_TOPK, LM_TOPK_EXACT_CHUNK);
	uint64_t loc_b = s->candidate_blocks ? (uint64_t)s->select_rows *
		LmTopkExactCandidateEntries(s->local_block_stride, s->local_block_keep, LM_TOPK_EXACT_CHUNK) : 0u;
	s->topk_entries = 2u * (loc > loc_b ? loc : loc_b);
	s->ring_bytes = (uint64_t)D41_LAYERS * D41_RING_ROWS * D41_HEAD_DIM * 2u;
	s->compressor_bytes = 6u * D41_HEAD_DIM * 4u;
	s->history_bytes = 4u * 4u;
	s->recurrent_bytes = (s->ring_bytes + s->compressor_bytes + s->history_bytes + 255u) & ~255ull;
}

static SparkStatus df_init_dump(D41ModelState *s)
{
#ifdef DEBUG
	const char *dp = getenv("SPARK_DSV41_FLASH_LAYER_DUMP");
	if (dp) {
		size_t sw = 3u * (size_t)s->base.max_rows + 2u * s->base.slots + 1u;
		s->dump = fopen(dp, "wb");
		s->dump_streams = malloc((size_t)s->base.max_rows * D41K_HC * D41_HIDDEN * sizeof(*s->dump_streams));
		s->dump_routes = malloc((size_t)s->base.max_rows * D41_TOPK * sizeof(*s->dump_routes));
		s->dump_weights = malloc((size_t)s->base.max_rows * D41_TOPK * sizeof(*s->dump_weights));
		s->dump_step_host = malloc(sw * sizeof(*s->dump_step_host));
		if (!s->dump || !s->dump_streams || !s->dump_routes || !s->dump_weights)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		if (!s->dump_step_host)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		fprintf(stderr, "sparkpipe_dsv41_flash: dumping streams and routes to %s\n", dp);
	}
#else
	(void)s;
#endif
	return SPARK_STATUS_OK;
}

static SparkStatus DfFillGeometry(const D41ModelState *s, uint64_t pb, SparkStageRunnerModelGeometry *g)
{
	uint32_t gl = SPARK_DSV41_FLASH_STAGEPACK_GLOBAL_LAYER;
	const D41PackEntry *emb = D41Find(s, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_EMBEDDING, gl);
	const D41PackEntry *nrm = D41Find(s, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_FINAL_NORM, gl);
	const D41PackEntry *hd = D41Find(s, SPARK_DSV41_FLASH_STAGEPACK_TENSOR_LM_HEAD, gl);
	if (!emb || !nrm || !hd)
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	g->hidden = D41_HIDDEN;
	g->vocab = D41_VOCAB;
	g->total_layers = D41_LAYERS;
	g->layer_count = D41_LAYERS;
	g->rms_epsilon = D41_EPS;
	g->pack_bytes = pb;
	g->embed_offset = emb->payload_offset;
	g->embed_bytes = emb->payload_bytes;
	g->embed_rows = emb->rows;
	g->embed_gather = D41_ROWS ? 1u : 0u;
	g->graph_ignores_gather = 1u;
	g->sparse_context_threshold = D41_INDEX_TOPK;
	g->head_norm_offset = nrm->payload_offset;
	g->head_norm_bytes = nrm->payload_bytes;
	g->head_offset = hd->payload_offset;
	g->head_bytes = hd->payload_bytes;
	g->head_rows = hd->rows;
	CudaStageKvGeometryC(kD41KvDescs, (uint32_t)CUDA_STAGE_ARRAY_LEN(kD41KvDescs), g);
	g->kv_shard = s->shard;
	g->recurrent_bytes = s->recurrent_bytes;
	g->tree_verify = 1u;
	g->tree_slot_grain = (D41_KV_TP > 1u ? 2u : 1u) * D41_GRAIN * D41_KV_TP;
	return SPARK_STATUS_OK;
}

static SparkStatus df_init_configure(D41ModelState *s, const SparkStageRunnerConfiguration *c,
	SparkStageRunnerModelGeometry *g)
{
	s->configuration = c;
	s->context_slots = c->max_active_sequence_count;
	s->max_positions = c->kv_pages_per_sequence * D41_PAGE_TOKENS;
	D41_TRY(df_init_dump(s));
	uint64_t pb = D41FileBytes(c->rank_pack_path);
	if (D41ReadFile(c->rank_pack_path, 0u, &s->header, sizeof(s->header)) != SPARK_STATUS_OK ||
		!DfCheckPackHeader(&s->header, c->tp_rank, pb))
		return DfFail(SPARK_STATUS_TARGET_MISMATCH, "%s invalid DSV4.1 pack for %u ranks",
			c->rank_pack_path, D41_TP);
	s->moe_whole = (s->header.flags & SPARK_DSV41_FLASH_STAGEPACK_FLAG_WHOLE_EXPERTS) != 0u;
	if (s->moe_whole && !D41_WHOLE)
		return DfFail(SPARK_STATUS_TARGET_MISMATCH, "%s whole experts unsupported on %u-rank sharded KV",
			c->rank_pack_path, D41_TP);
	int32_t idc = SparkDsv41FlashStagePackIdentityCheck(&s->header, DSV41_FLASH_CONTRACT_SHA256);
	if (idc == SPARK_DSV41_FLASH_STAGEPACK_CHECK_CONTRACT)
		idc = SparkDsv41FlashStagePackIdentityCheck(&s->header, SPARK_DSV41_FLASH_STAGEPACK_CONTRACT_1017_SHA256);
	if (idc != 0)
		return DfFail(SPARK_STATUS_TARGET_MISMATCH, "%s contract mismatch (%s, check %d)",
			c->rank_pack_path, DSV41_FLASH_CONTRACT_SHA256, idc);
	s->entries = malloc((size_t)s->header.tensor_count * sizeof(D41PackEntry));
	if (!s->entries)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	D41_TRY(D41ReadFile(c->rank_pack_path, s->header.directory_offset, s->entries,
		(uint64_t)s->header.tensor_count * sizeof(D41PackEntry)));
	D41_TRY(DfCheckPackDir(s, c->rank_pack_path));
	D41_TRY(df_open_engram_tables(s, c->rank_pack_path));
	D41_TRY(DfOpenEngramShard(s, c->rank_pack_path));
	D41_TRY(df_open_placement(s, c->rank_pack_path));
	if (SparkGpuMalloc(
			(void **)&s->full_frequency, 2u * D41K_ROPE_PAIRS * sizeof(*s->full_frequency)) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->compress_frequency = s->full_frequency + D41K_ROPE_PAIRS;
	D41_TRY(D41Frequencies(s->full_frequency));
	DfConfigureStrides(s);
	if (!s->select_rows)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->base.arena_bytes = D41StagePlan(s, 0, 0u);
	if (s->base.arena_bytes > c->state_budget_bytes)
		return DfFail(SPARK_STATUS_CAPACITY_EXCEEDED,
			"rank state %" PRIu64 " bytes exceeds budget %" PRIu64, s->base.arena_bytes, c->state_budget_bytes);
	return DfFillGeometry(s, pb, g);
}

#endif

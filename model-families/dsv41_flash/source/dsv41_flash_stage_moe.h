#ifndef DSV41_FLASH_STAGE_MOE_H
#define DSV41_FLASH_STAGE_MOE_H

static SparkStatus D41FillBackups(D41ModelState *s, const D41Layer *l);

static inline SparkStatus DfRouterProj(D41ModelState *s, const D41Layer *l, const uint16_t *xin, uint32_t rows)
{
	D41_LM(DfProjF32(s, l->router, xin, s->router_logits, DfPio(1u, rows, D41_HIDDEN, D41_EXPERTS)));
	return SPARK_STATUS_OK;
}

static inline SparkStatus DfRouterTopk(D41ModelState *s, const D41Layer *l, const uint16_t *xin, uint64_t first_rows)
{
	uint32_t first = DfHi(first_rows), rows = DfLo(first_rows);
	uint64_t off = (uint64_t)first * D41_TOPK;
	D41_TRY(DfRouterProj(s, l, xin, rows));
	D41_GPU(LmTopkRouteLaunchC(rows, D41_TOPK, 1u, LM_TOPK_SCORE_SQRT_SOFTPLUS, s->router_logits,
		D41_EXPERTS, s->route_expert + off, s->route_weight + off, l->router_bias,
		0, D41_ROUTE_SCALE, s->cur_step->route_fault, s->cur_stream));
	return SPARK_STATUS_OK;
}

static inline SparkStatus DfRouteBuild(D41ModelState *s, uint32_t cap, uint64_t rows_routes, uint64_t up_down)
{
	uint32_t rows = DfHi(rows_routes), routes = DfLo(rows_routes);
	D41_LM(LmRouteBuildC(cap, s->route_expert, rows, routes, D41_TOPK, s->group_row_offset,
		s->route_packed_row, s->route_source_token, DfHi(up_down), DfLo(up_down),
		D41_GEMM_TILE_N, D41_GEMM_TILE_N, s->tile_prefix_up, s->tile_prefix_down, s->cur_stream));
	D41_GPU(LmPackedRouteWeightLaunch(s->route_packed_row, s->route_weight, s->packed_weight,
		routes, s->cur_stream));
	return SPARK_STATUS_OK;
}

static inline SparkStatus DfSharedDown(D41ModelState *s, const D41Fp8Linear *w2, const D41Mx *mx,
	uint16_t *out, uint64_t mx_rows)
{
	uint32_t use_mx = DfHi(mx_rows), rows = DfLo(mx_rows), w = w2->in_d;
	if (use_mx) {
		D41SwigluMxLaunchC(DfGridXY(D41Blocks(w / 8u), rows), s->cur_stream,
			s->shared_gate, s->shared_up, mx->codes, mx->scales, w, D41_SWIGLU_LIMIT);
		D41_LM(DfLinMx(s, w2, mx, out, rows));
		return SPARK_STATUS_OK;
	}
	D41SwigluRowsLaunchC(DfGridXY(D41Blocks(w), rows), s->cur_stream,
		s->shared_gate, s->shared_up, s->shared_act, w, D41_SWIGLU_LIMIT);
	D41_LM(mx->grid == UINT32_MAX ? DfQdqSide(s, w2, s->shared_act, out, rows) :
		DfQdq(s, w2, s->shared_act, out, rows));
	return SPARK_STATUS_OK;
}

static inline int32_t DfExpertsSplit(D41ModelState *s, const D41Layer *l, uint32_t packed,
	uint32_t bal, uint32_t groups)
{
	uint32_t rows = s->cur_step->rows, routes = rows * D41_TOPK, wh = s->moe_whole;
	const uint8_t *cells = packed ? l->e_w2_cells : l->e_w13_cells;
	const uint8_t *bk_raw = packed ? l->e_w2_backup : l->e_w13_backup;
	const uint8_t *bk = bal ? bk_raw : 0;
	const uint16_t *act = packed ? s->expert_act : s->xq;
	uint16_t *out = (packed || wh) ? s->expert_slice : s->expert_gate_up;
	uint32_t up_d = 2u * (wh ? D41_MOE_INTER : D41_EXPERT_SLICE);
	uint32_t dn_d = wh ? D41_HIDDEN : D41_HIDDEN_SLICE;
	uint32_t in_d = D41_HIDDEN, out_d = packed ? dn_d : up_d;
	if (packed)
		in_d = D41_MOE_INTER;
	const uint32_t *src = packed ? 0 : s->route_source_token;
	if (rows <= D41_SKINNY_EXPERT_ROWS || s->row_invariant)
		return LmSkinnyCellExpertsSplit(cells, bk, bk ? D41_LOCAL_EXPERTS : groups, act, out,
			s->group_row_offset, src, groups, routes, rows, packed, in_d, out_d,
			LM_SKINNY_CELL_TILE_K, s->cur_stream);
	if (bk)
		SPARK_FAIL(LM_LAUNCH_ERR_SHAPE);
	return LmCellMmaExperts(cells, act, out, s->group_row_offset, src,
		groups, routes, packed, in_d, out_d, LM_SKINNY_CELL_TILE_K, s->cur_stream);
}

static inline uint32_t DfSharedSplit(const D41ModelState *s, uint32_t rows)
{
	if (!D41_ROWS || s->own_rows)
		return 0u;
	uint32_t room = s->base.max_rows < D41_OWN_ROWS_MIN ? s->base.max_rows : D41_OWN_ROWS_MIN;
	uint32_t cap = (D41_TP >= 8u && !s->dump) ? s->base.max_rows : room;
	uint32_t mx_ok = rows <= LM_SKINNY_ROWS_WIDE || (!s->dump && DfMxOk(s, rows, D41_HIDDEN));
	uint32_t fit = s->row_invariant || (rows <= D41_SHARED_SPLIT_ROWS && mx_ok);
	return fit && 2u * rows <= cap;
}

static uint32_t DfSharedFused4(D41ModelState *s, const D41Layer *l, uint32_t rows, uint64_t stride)
{
	if (s->dump || D41_TP != 4u || D41_HIDDEN_SLICE % 16u != 0u)
		return 0u;
	D41SharedPartialsDesc d = {0};
	uint32_t first, width;
	for (uint32_t src = 0u; src < 4u; ++src) {
		D41SharedSlice(src, &first, &width);
		if (width > D41_SHARED_SLICE_MAX || (width & 31u) != 0u ||
			((uintptr_t)l->sh_w2_part[src].weight & 15u) != 0u)
			return 0u;
		d.w[src] = l->sh_w2_part[src].weight;
		d.ws[src] = l->sh_w2_part[src].scale;
		d.out[src] = s->shared_out + (uint64_t)src * rows * D41_HIDDEN_SLICE;
		d.width[src] = width;
	}
	for (uint32_t src = 0u; src < 4u; ++src)
		LmWeightPrefetchNote(s->cur_stream, d.w[src], (uint64_t)D41_HIDDEN_SLICE * d.width[src]);
	uint32_t blks = 4u * (D41_HIDDEN_SLICE / 16u);
	D41Grid g = rows == 1u ? DfGridX(blks) : DfGridXY(blks, (rows + 7u) / 8u);
	D41SharedPartialsFusedLaunchC(rows == 1u ? 1u : 8u, D41_HIDDEN_SLICE, g,
		s->cur_stream, &d, s->moe_received, stride, rows);
	return 1u;
}

static uint32_t DfSharedBatch4(D41ModelState *s, const D41Layer *l, uint32_t rows, uint64_t stride)
{
	if (D41_TP != 4u || (rows > 16u && !s->row_invariant))
		return 0u;
	D41MxBatchDesc d = {0};
	uint32_t first, width;
	for (uint32_t src = 0u; src < 4u; ++src) {
		uint8_t *c = (uint8_t *)(s->moe_received + (uint64_t)src * stride);
		uint16_t *part = s->shared_out + (uint64_t)src * rows * D41_HIDDEN_SLICE;
		D41SharedSlice(src, &first, &width);
		D41Mx sm = {c, c + (uint64_t)rows * width, s->mx.grid};
		if (!DfMxSmallOk(&sm, &l->sh_w2_part[src], part, rows))
			return 0u;
		DfMxSet(&d, src, &sm, &l->sh_w2_part[src], part);
	}
	for (uint32_t src = 0u; src < 4u; ++src)
		LmWeightPrefetchNote(s->cur_stream, l->sh_w2_part[src].weight,
			(uint64_t)D41_HIDDEN_SLICE * d.in_dim[src]);
	return D41LaunchMxBatch(d, 4u, rows, s->cur_stream) == LM_LAUNCH_OK ? 1u : 2u;
}

static SparkStatus D41SharedPartials(D41ModelState *s, const D41Layer *l, uint32_t rows, uint64_t stride)
{
	uint32_t count = D41_SHARED_ROUTED ? D41_TP : 0u, any_deq = 0u, first, width;
	for (uint32_t src = 0u; src < count; ++src) {
		D41SharedSlice(src, &first, &width);
		if (!DfMxOk(s, rows, width))
			any_deq = 1u;
	}
	if (any_deq && DfSharedFused4(s, l, rows, stride))
		return D41Launched();
	if (any_deq)
		D41SharedDequantAllLaunchC(D41Grid3(D41Blocks(D41_SHARED_SLICE_MAX / 8u), rows, count),
			s->cur_stream, s->moe_received, s->shared_act, rows, stride, D41_TP,
			D41_MOE_INTER / D41_SHARED_GRANULE, D41_SHARED_GRANULE);
	if (!any_deq) {
		uint32_t b4 = DfSharedBatch4(s, l, rows, stride);
		if (b4 == 2u)
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if (b4 == 1u)
			return D41Launched();
	}
	for (uint32_t src = 0u; src < count; ++src) {
		uint8_t *c = (uint8_t *)(s->moe_received + (uint64_t)src * stride);
		uint16_t *part = s->shared_out + (uint64_t)src * rows * D41_HIDDEN_SLICE;
		D41SharedSlice(src, &first, &width);
		D41Mx sm = {c, c + (uint64_t)rows * width, s->mx.grid};
		D41_LM(DfMxOk(s, rows, width) ? DfLinMxPlain(s, &l->sh_w2_part[src], &sm, part, rows) :
			DfLin(s, &l->sh_w2_part[src], s->shared_act + (uint64_t)first * rows, part, rows));
	}
	return D41Launched();
}

static inline uint32_t D41Exchanges(const D41ModelState *s)
{
	if (!D41_ROWS || s->own_rows < 64u || s->dump || s->row_invariant)
		return 0u;
	return s->exchange_totals_host && s->counts_ready && s->owner_host;
}

static int32_t D41SharedUp(D41ModelState *s, const D41Layer *l, uint32_t rows, uint32_t use_mx)
{
	const D41Fp8Linear *ab[2] = {&l->sh_w1, &l->sh_w3};
	uint16_t *dst[2] = {s->shared_gate, s->shared_up};
	uint32_t own = s->own_rows, sms = s->cur_step->multiprocessors;
	if (use_mx)
		return DfPairMx(s, ab, &s->mx, dst, rows);
	if (own && DfMxOk(s, rows, D41_HIDDEN)) {
		uint64_t seg = (uint64_t)own * D41_FFN_GATHER_ELEMENTS * 2u;
		for (uint32_t src = 0u; src < D41_TP; ++src) {
			const uint8_t *c = (const uint8_t *)s->moe_received + src * seg;
			uint64_t f = (uint64_t)src * own * s->shared_width;
			if (D41MxGemmDense(c, c + (uint64_t)own * D41_HIDDEN, l->sh_w1.weight, l->sh_w1.scale,
					s->shared_gate + f, own, D41_HIDDEN, s->shared_width,
					0u, 0u, sms, s->cur_stream) != LM_LAUNCH_OK ||
				D41MxGemmDense(c, c + (uint64_t)own * D41_HIDDEN, l->sh_w3.weight, l->sh_w3.scale,
					s->shared_up + f, own, D41_HIDDEN, s->shared_width,
					0u, 0u, sms, s->cur_stream) != LM_LAUNCH_OK)
				SPARK_FAIL(LM_LAUNCH_ERR_LAUNCH);
		}
		return LM_LAUNCH_OK;
	}
	return DfPair(s, ab, s->xq, dst, rows);
}

static SparkStatus D41ExchangeReturn(D41ModelState *s)
{
	uint32_t own = s->own_rows, first = s->own_first, live = DfRoutedRows(first, own, s->cur_step->rows);
	D41_TRY(D41Round(s, ALL_TO_ALL, s->exchange_rows, D41_HIDDEN, s->moe_final, s->partial));
	if (s->exchange_direct) {
		D41_GPU(SparkGpuStreamWaitEvent(s->cur_stream, s->shared_join, 0u));
		D41DirectFinishLaunchC(D41_TP, DfGridXY(D41Blocks(D41_HIDDEN / 8u), own), s->cur_stream,
			s->partial, s->exchange_slot, s->shared_out, live, D41_HIDDEN, s->own_out);
		return D41Launched();
	}
	if (s->moe_rows)
		D41ShuffleSumLaunchC(D41_TP, DfGridXY(D41Blocks(D41_HIDDEN / 8u), s->moe_rows), s->cur_stream,
			s->partial, s->exchange_slot, s->shuffle_received.first, s->shuffle_rows,
			D41_HIDDEN, s->moe_send);
	D41_TRY(D41Round(s, ALL_TO_ALL, s->shuffle_rows, D41_HIDDEN, s->moe_send, s->moe_received));
	D41_GPU(SparkGpuStreamWaitEvent(s->cur_stream, s->shared_join, 0u));
	D41ShuffleFinishLaunchC(DfGridXY(D41Blocks(D41_HIDDEN / 8u), own), s->cur_stream, s->moe_received,
		s->shared_out, live, first, D41_TP, s->shuffle_rows, D41_HIDDEN, s->own_out);
	return D41Launched();
}

static SparkStatus DfMoeExchRun(D41ModelState *s, const D41Layer *l, uint32_t held, uint32_t groups)
{
	uint32_t rows = s->exchange_live, routes = rows * D41_TOPK, loc = held ? D41_LOCAL_EXPERTS : 0u;
	uint8_t *codes = (uint8_t *)s->expert_act, *rb = (uint8_t *)s->moe_received;
	D41CellMxCodes recv = D41CellMxPacked(rb, rb + D41_HIDDEN, D41_HIDDEN);
	recv.code_stride = (uint64_t)D41_FFN_GATHER_ELEMENTS * 2u;
	recv.scale_stride = recv.code_stride;
	D41CellMxCodes down = D41CellMxPacked(codes, codes + (uint64_t)routes * D41_MOE_INTER, D41_MOE_INTER);
	down.output_rows = s->route_output_row;
	down.mapped_output = s->moe_final;
	D41_TRY(D41Launched());
	D41_LM(D41CellMxExpertsSplitC(l->e_w13_cells, held ? l->e_w13_backup : 0, loc, &recv, s->expert_slice,
		s->group_row_offset, s->route_source_token, groups, routes, 0u, D41_HIDDEN, 2u * D41_MOE_INTER, s->cur_stream));
	D41ExpertActLaunchC(DfGridXY(D41Blocks(D41_MOE_INTER / 8u), routes < D41_ACT_BLOCKS ? routes : D41_ACT_BLOCKS),
		s->cur_stream, s->expert_slice, s->packed_weight, s->group_row_offset, groups, codes,
		0, routes, D41_MOE_INTER, D41_SWIGLU_LIMIT);
	D41_TRY(D41Launched());
	D41_LM(D41CellMxExpertsSplitC(l->e_w2_cells, held ? l->e_w2_backup : 0, loc, &down, s->expert_slice,
		s->group_row_offset, 0, groups, routes, 1u, D41_MOE_INTER, D41_HIDDEN, s->cur_stream));
	D41ExchangeFinalizeLaunchC(D41_TP, DfGridXY(D41Blocks(D41_HIDDEN / 8u), rows), s->cur_stream,
		s->expert_slice, s->route_packed_row, s->route_expert, s->exchange_received.first,
		s->exchange_rows, D41_TOPK, groups, D41_HIDDEN, 1u, s->moe_final);
	return D41ExchangeReturn(s);
}

static SparkStatus D41MoeExchanged(D41ModelState *s, const D41Layer *l)
{
	uint32_t index = (uint32_t)(l - s->layers), held = D41HasBackupLayer(index) && s->backup_cells != 0;
	uint32_t copies = held ? D41BackupCopies(index) : 0u, groups = (1u + copies) * D41_LOCAL_EXPERTS;
	uint32_t rows = s->exchange_live, routes = rows * D41_TOPK;
	if (!rows)
		return D41ExchangeReturn(s);
	D41RouteLocalLaunchC(DfGridX((routes + 255u) / 256u), s->cur_stream, s->route_expert, s->route_weight,
		s->route_global, routes, s->expert_group + (uint64_t)index * D41_EXPERTS,
		D41_LOCAL_EXPERTS, groups, D41_EXPERTS);
	D41_TRY(DfRouteBuild(s, (held ? D41_HELD_EXPERTS : D41_LOCAL_EXPERTS) + 1u,
		DfDim(rows, routes), DfDim(2u * D41_MOE_INTER, D41_HIDDEN)));
	D41FinalizeMapLaunchC(D41_TP, DfGridX((rows + 255u) / 256u), s->cur_stream, s->route_expert,
		s->route_packed_row, s->exchange_received.first, s->exchange_rows,
		D41_TOPK, groups, rows, D41_CELL_MX_MAPPED, s->route_output_row);
	D41RecordPlaceLaunchC(D41_TP, DfGridX((routes + 255u) / 256u), s->cur_stream,
		s->route_source_token, routes, s->exchange_received.first, s->exchange_rows);
	return DfMoeExchRun(s, l, held, groups);
}

static inline uint32_t D41RoutesFuse(const D41ModelState *s, uint32_t rows)
{
	return !s->own_rows && !s->dump && rows >= 1u && rows <= D41FusedRouteRows;
}

static int32_t D41FusedRoutes(D41ModelState *s, const D41Layer *l, uint32_t rows)
{
	D41FusedRouteArguments f = {s->router_logits, l->router_bias,
		s->expert_group + (uint64_t)(l - s->layers) * D41_EXPERTS, s->route_expert, s->route_weight,
		s->route_global, s->group_row_offset, s->route_packed_row, s->route_source_token,
		s->tile_prefix_up, s->tile_prefix_down, s->packed_weight, s->cur_step->route_fault,
		s->route_counters, 0u, (2u * D41_MOE_INTER + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N,
		(D41_HIDDEN + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N};
	return D41FusedRouteLaunch(&f, rows, s->cur_stream);
}

typedef struct DfWholeCtx {
	D41ModelState *s;
	const D41Layer *l;
	uint32_t index, rows, routes, in_mx, mx_down, split, sf, sh_rows, sp_w, sp_mx, sh_mx;
	uint32_t bal, copies, groups, routed, bal_ri, fbal, frbal, fbal_topk, fast_r16, act_bal;
} DfWholeCtx;

#if D41_HELD_EXPERTS + 1u <= 96u
static SparkStatus DfFusedRouterBal(const DfWholeCtx *c)
{
	D41ModelState *s = c->s;
	uint32_t mr = c->rows <= 8u ? 8u : 12u;
	if (c->rows <= 4u)
		mr = c->rows == 1u ? 1u : 4u;
	uint32_t ag = c->act_bal ? c->groups : (D41_HIDDEN + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N;
	LmWeightPrefetchNote(s->cur_stream, c->l->router, (uint64_t)D41_EXPERTS * D41_HIDDEN * 2u);
	D41FusedRouterBalanceLaunchC(D41_TP, D41_LOCAL_EXPERTS, D41_HELD_EXPERTS + 1u, mr,
		DfGridX(D41_EXPERTS), s->cur_stream, c->l->router, s->x, s->router_logits, c->l->router_bias,
		D41_ROUTE_SCALE, s->cur_step->route_fault, s->route_expert, s->route_weight, s->route_global,
		c->rows, s->base.tp_rank, c->copies, c->bal_ri,
		s->expert_owner + (uint64_t)c->index * D41_EXPERTS,
		s->expert_backup + (uint64_t)c->index * D41_BACKUP_COPIES * D41_EXPERTS,
		s->expert_group + (uint64_t)c->index * D41_EXPERTS, s->group_row_offset,
		s->route_packed_row, s->route_source_token,
		(uint32_t)LmLaunchGroupedTileM(c->rows, D41_TOPK, D41_HELD_EXPERTS + 1u),
		(2u * D41_MOE_INTER + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, s->tile_prefix_up,
		ag, c->act_bal ? 0 : s->tile_prefix_down, s->packed_weight, s->route_counters, 0);
	return D41Launched();
}
#endif

static int32_t DfWholeGateUp(const DfWholeCtx *c, uint32_t fast_dir)
{
	D41ModelState *s = c->s;
#if D41_ROWS
	if (fast_dir) {
		uint32_t ma = c->routes < c->groups ? c->routes : c->groups;
		if (fast_dir == 1u)
			D41CompactActiveExpertsLaunchC(D41_HELD_EXPERTS, DfGridX(1u), s->cur_stream,
				s->group_row_offset, s->tile_prefix_up, c->groups);
		SparkGpuError e = D41CellMxSplitW13DirectLaunchC(1u, D41_HELD_EXPERTS, D41_HIDDEN,
			2u * D41_MOE_INTER, DfGridX(ma * ((2u * D41_MOE_INTER) / 64u)), s->cur_stream,
			c->l->e_w13_cells, c->bal ? c->l->e_w13_backup : 0, c->bal ? D41_LOCAL_EXPERTS : 0u,
			s->mx.codes, s->mx.scales, s->expert_slice, s->group_row_offset,
			s->route_source_token, s->tile_prefix_up, c->routes);
		return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
#endif
	(void)fast_dir;
	D41CellMxCodes mx = D41CellMxPacked(s->mx.codes, s->mx.scales, D41_HIDDEN);
	return D41CellMxExpertsSplitC(c->l->e_w13_cells, c->bal ? c->l->e_w13_backup : 0,
		c->bal ? D41_LOCAL_EXPERTS : 0u, &mx, s->expert_slice, s->group_row_offset,
		s->route_source_token, c->groups, (c->routes + D41_TP - 1u) / D41_TP,
		0u, D41_HIDDEN, 2u * D41_MOE_INTER, s->cur_stream);
}

static int32_t DfWholeDown(const DfWholeCtx *c, const uint8_t *codes, uint32_t fast_dir)
{
	D41ModelState *s = c->s;
#if D41_ROWS
	if (fast_dir) {
		uint32_t ma = c->routes < c->groups ? c->routes : c->groups;
		SparkGpuError e = D41CellMxSplitW2DirectLaunchC(D41_HELD_EXPERTS, D41_MOE_INTER, D41_HIDDEN,
			DfGridX(ma * (D41_HIDDEN / 64u)), s->cur_stream, c->l->e_w2_cells,
			c->bal ? c->l->e_w2_backup : 0, c->bal ? D41_LOCAL_EXPERTS : 0u,
			codes, codes + (uint64_t)c->routes * D41_MOE_INTER, s->expert_slice,
			s->group_row_offset, s->tile_prefix_up, c->routes);
		return e == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
	}
#endif
	(void)fast_dir;
	D41CellMxCodes mx = D41CellMxPacked(codes, codes + (uint64_t)c->routes * D41_MOE_INTER, D41_MOE_INTER);
	return D41CellMxExpertsSplitC(c->l->e_w2_cells, c->bal ? c->l->e_w2_backup : 0,
		c->bal ? D41_LOCAL_EXPERTS : 0u, &mx, s->expert_slice, s->group_row_offset,
		0, c->groups, (c->routes + D41_TP - 1u) / D41_TP, 1u, D41_MOE_INTER, D41_HIDDEN, s->cur_stream);
}

static SparkStatus DfMoeTryFill(D41ModelState *s, const D41Layer *l, uint32_t index)
{
	if (!D41_ROWS || s->own_rows || s->dump || !D41HasBackupLayer(index))
		return SPARK_STATUS_OK;
	if (!s->backup_cells || ((s->backup_filled >> index) & 1u))
		return SPARK_STATUS_OK;
	uint64_t rb = (uint64_t)D41_HIDDEN * 2u;
	uint64_t pb = (uint64_t)D41_BACKUP_PAIR * ((s->backup_group13 + s->backup_group2 + rb - 1u) / rb) * rb;
	SparkGpuCaptureStatus cap = SPARK_GPU_CAPTURE_STATUS_NONE;
	if (pb <= (uint64_t)s->base.max_rows * D41_MOE_ROW_ELEMENTS * 2u &&
		SparkGpuStreamIsCapturing(s->cur_stream, &cap) == SPARK_GPU_SUCCESS &&
		cap == SPARK_GPU_CAPTURE_STATUS_NONE)
		return D41FillBackups(s, l);
	return SPARK_STATUS_OK;
}

static SparkStatus DfMoeWholeLogits(const DfWholeCtx *c)
{
	D41ModelState *s = c->s;
	if (c->frbal) {
#if D41_HELD_EXPERTS + 1u <= 96u
		D41_TRY(DfFusedRouterBal(c));
#endif
	} else if (!s->own_rows) {
		if (c->fbal_topk)
			D41_TRY(DfRouterProj(s, c->l, s->x, c->rows));
		else if (c->routed) {
			D41_TRY(DfRouterProj(s, c->l, s->x, c->rows));
			D41_LM(D41FusedRoutes(s, c->l, c->rows));
		} else
			D41_TRY(DfRouterTopk(s, c->l, s->x, c->rows));
	}
	return DfDumpRoutes(s, c->routes);
}

static SparkStatus DfMoeWholeRoute(const DfWholeCtx *c)
{
	D41_TRY(DfMoeWholeLogits(c));
	if (c->frbal)
		return SPARK_STATUS_OK;
	D41ModelState *s = c->s;
	uint64_t ioff = (uint64_t)c->index * D41_EXPERTS;
	const uint8_t *eg = s->expert_group + ioff;
	if (!c->fbal && !c->bal) {
		if (c->routed)
			return SPARK_STATUS_OK;
		D41RouteLocalLaunchC(DfGridX((c->routes + 255u) / 256u), s->cur_stream, s->route_expert,
			s->route_weight, s->route_global, c->routes, eg,
			D41_LOCAL_EXPERTS, D41_LOCAL_EXPERTS, D41_EXPERTS);
		return DfRouteBuild(s, D41_LOCAL_EXPERTS + 1u, DfDim(c->rows, c->routes),
			DfDim(2u * D41_MOE_INTER, D41_HIDDEN));
	}
	const uint8_t *eo = s->expert_owner + ioff, *eb = s->expert_backup + ioff * D41_BACKUP_COPIES;
	uint32_t tu = (2u * D41_MOE_INTER + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N;
	uint32_t td = (D41_HIDDEN + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, h1 = D41_HELD_EXPERTS + 1u;
	uint32_t tm = (uint32_t)LmLaunchGroupedTileM(c->rows, D41_TOPK, h1);
#if D41_HELD_EXPERTS + 1u <= 96u
	if (c->fbal) {
		D41TopkBalanceRouteLaunchC(D41_TP, D41_LOCAL_EXPERTS, h1, c->fbal_topk,
			DfGridX(1u), s->cur_stream, s->router_logits, c->l->router_bias, D41_ROUTE_SCALE,
			s->cur_step->route_fault, s->route_expert, s->route_weight, s->route_global, c->rows,
			s->base.tp_rank, c->copies, c->bal_ri, eo, eb, eg, s->group_row_offset,
			s->route_packed_row, s->route_source_token, tm,
			tu, s->tile_prefix_up, c->act_bal ? c->groups : td,
			c->act_bal ? 0 : s->tile_prefix_down, s->packed_weight);
		return SPARK_STATUS_OK;
	}
#endif
	if (c->bal)
		D41BalanceRouteLaunchC(D41_TP, D41_LOCAL_EXPERTS, h1, DfGridX(1u),
		s->cur_stream, s->route_expert, s->route_weight, s->route_global, c->rows, D41_TOPK,
		s->base.tp_rank, c->copies, c->bal_ri, eo, eb, eg, s->group_row_offset,
		s->route_packed_row, s->route_source_token, tm,
		tu, s->tile_prefix_up, td, s->tile_prefix_down, s->packed_weight);
	return SPARK_STATUS_OK;
}

static SparkStatus DfMoeWholeShared(const DfWholeCtx *c)
{
	D41ModelState *s = c->s;
	const D41Layer *l = c->l;
	uint16_t *dst[2] = {s->shared_gate, s->shared_up};
	if (c->split) {
		const D41Fp8Linear *ab[2] = {&l->sh_w1_split, &l->sh_w3_split};
		D41_LM(c->sp_mx ? DfPairMx(s, ab, &s->mx, dst, c->rows) :
			DfPairEx(s, ab, s->xq, dst, DfDim(0u, c->rows)));
		return SPARK_STATUS_OK;
	}
	if (D41_ROWS) {
		if (!c->sh_rows)
			return SPARK_STATUS_OK;
		const D41Fp8Linear *ab[2] = {&l->sh_w1, &l->sh_w3};
		D41Mx sh_in = {s->mx.codes + (uint64_t)c->sf * D41_HIDDEN,
			s->mx.scales + (uint64_t)c->sf * (D41_HIDDEN / D41_FP8_BLOCK), s->mx.grid};
		D41_LM(c->in_mx ? DfPairMx(s, ab, &sh_in, dst, c->sh_rows) :
			DfPair(s, ab, s->xq + (uint64_t)c->sf * D41_HIDDEN, dst, c->sh_rows));
		return SPARK_STATUS_OK;
	}
	D41_LM(D41SharedUp(s, l, c->rows, c->in_mx));
	return SPARK_STATUS_OK;
}

static SparkStatus DfMoeSplitFinish(const DfWholeCtx *c)
{
	D41ModelState *s = c->s;
	uint32_t rows = c->rows, ar = SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16;
	if (D41_TP >= 8u && !s->dump) {
		D41MoeFinalizeF32ToBf16LaunchC(DfGridXY(D41Blocks(D41_HIDDEN / 8u), rows), s->cur_stream,
			s->expert_slice, s->route_packed_row, s->route_expert,
			(const float *)s->shared_out, s->moe_final, D41_TOPK, c->groups, D41_HIDDEN);
		return DfHcRound(s, DfPack3(ar, 1u, 0u), DfDim(rows, 0u), s->moe_final, s->partial);
	}
	float *part = (float *)s->moe_final;
	D41MoeFinalizeF32LaunchC(DfGridXY(D41Blocks(D41_HIDDEN / 8u), rows), s->cur_stream,
		s->expert_slice, s->route_packed_row, s->route_expert,
		(const float *)s->shared_out, part, D41_TOPK, c->groups, D41_HIDDEN);
	D41_TRY(D41Round(s, ALL_GATHER, 2u * rows, D41_HIDDEN, part, s->moe_gathered));
	if (!s->dump) {
		s->post_mode = 2u;
		return SPARK_STATUS_OK;
	}
	D41SumSourcesF32LaunchC(DfGridX(D41Blocks((uint64_t)rows * D41_HIDDEN / 8u)), s->cur_stream,
		(const float *)s->moe_gathered, s->partial, (uint64_t)rows * D41_HIDDEN, D41_TP);
	return D41Launched();
}

static SparkStatus DfMoeWholeFinish(const DfWholeCtx *c)
{
	D41ModelState *s = c->s;
	uint32_t rows = c->rows, ar = SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16;
	if (c->split)
		return DfMoeSplitFinish(c);
	D41_GPU(LmMoeLocalFinalizeLaunch(s->expert_slice, s->route_packed_row, s->route_expert,
		c->sh_rows ? s->shared_out : 0, s->moe_final, rows, D41_TOPK, c->groups, D41_HIDDEN, s->cur_stream));
	if (s->own_rows) {
		D41PadZeroBf16(s->moe_final + (uint64_t)rows * D41_HIDDEN, s->own_pad, D41_HIDDEN, s->cur_stream);
		return D41Round(s, REDUCE_SCATTER_SUM_BF16, s->own_rows * D41_TP, 0u, s->moe_final, s->own_out);
	}
	if (rows > D41_OWN_ROWS_MIN || (D41_TP >= 8u && rows > D41_VERIFY_INVARIANT_SEQS))
		return DfHcRound(s, DfPack3(ar, 1u, 0u), DfDim(rows, 0u), s->moe_final, s->partial);
	D41_TRY(D41Round(s, ALL_GATHER, rows, D41_HIDDEN, s->moe_final, s->moe_gathered));
	if (!s->dump) {
		s->post_mode = 3u;
		return SPARK_STATUS_OK;
	}
	D41SumGatheredLaunchC(DfGridX(D41Blocks((uint64_t)rows * D41_HIDDEN / 8u)), s->cur_stream,
		s->moe_gathered, s->partial, (uint64_t)rows * D41_HIDDEN, D41_TP);
	return D41Launched();
}

static void DfMoeWholeInit(DfWholeCtx *c, D41ModelState *s, const D41Layer *l)
{
	uint32_t rows = s->cur_step->rows, index = (uint32_t)(l - s->layers);
	uint32_t sb = D41_ROWS ? (rows + D41_TP - 1u) / D41_TP : rows;
	uint32_t sf = D41_ROWS ? s->base.tp_rank * sb : 0u;
	uint32_t in_mx = s->mx_valid, mx_down = !s->dump && rows > D41_SKINNY_EXPERT_ROWS;
	uint32_t split = DfSharedSplit(s, rows), sh_rows = split ? 0u : DfRoutedRows(sf, sb, rows);
	uint32_t sp_first = 0u, sp_w = 0u;
	uint32_t bal_ok = !s->own_rows && !s->dump && D41HasBackupLayer(index);
	uint32_t bal_r = rows <= D41_SKINNY_EXPERT_ROWS || s->row_invariant || (in_mx && mx_down);
	uint32_t bal = D41_ROWS && bal_ok && ((s->backup_filled >> index) & 1u) && bal_r;
	uint32_t copies = bal ? D41BackupCopies(index) : 0u, groups = (1u + copies) * D41_LOCAL_EXPERTS;
	uint32_t fbal = bal && rows <= 256u && D41_HELD_EXPERTS + 1u <= 96u;
	uint32_t fast_r16 = D41_ROWS && !s->dump && (rows <= 16u || s->row_invariant);
	uint32_t act_bal = fbal && fast_r16 && in_mx && mx_down;
	if (split)
		D41SharedPart(s->base.tp_rank, D41_TP, D41_MOE_INTER / D41_SHARED_GRANULE,
			D41_SHARED_GRANULE, &sp_first, &sp_w);
	*c = (DfWholeCtx){s, l, index, rows, rows * D41_TOPK, in_mx, mx_down, split, sf, sh_rows, sp_w,
		split && in_mx && DfMxOk(s, rows, sp_w), sh_rows && DfMxOk(s, sh_rows, s->shared_width),
		bal, copies, groups, bal ? 0u : D41RoutesFuse(s, rows),
		s->row_invariant || rows <= D41_VERIFY_INVARIANT_SEQS, fbal,
		fbal && rows <= 12u && (((uintptr_t)l->router | (uintptr_t)s->x) & 15u) == 0u,
		fbal && rows <= 8u, fast_r16, act_bal};
	s->mx_valid = 0u;
}

static SparkStatus DfWholeShDown(const DfWholeCtx *c)
{
	D41ModelState *s = c->s;
	const D41Layer *l = c->l;
	if (c->split) {
		if (c->sp_mx)
			D41SwigluMxLaunchC(DfGridXY(D41Blocks(c->sp_w / 8u), c->rows), s->cur_stream,
				s->shared_gate, s->shared_up, s->mx.codes, s->mx.scales, c->sp_w, D41_SWIGLU_LIMIT);
		else
			D41SwigluQdqRowsLaunchC(DfGridXY(D41Blocks(c->sp_w / 8u), c->rows), s->cur_stream,
				s->shared_gate, s->shared_up, s->shared_act, c->sp_w, D41_SWIGLU_LIMIT);
		D41_TRY(D41Launched());
		D41_LM(c->sp_mx ? DfLinMxF32(s, &l->sh_w2_split, (float *)s->shared_out, c->rows) :
			DfLinF32(s, &l->sh_w2_split, s->shared_act, (float *)s->shared_out, c->rows));
		return SPARK_STATUS_OK;
	}
	D41_TRY(D41Launched());
	if (c->sh_rows)
		D41_TRY(DfSharedDown(s, &l->sh_w2, &s->mx, s->shared_out + (uint64_t)c->sf * D41_HIDDEN,
			DfDim(c->sh_mx, c->sh_rows)));
	return SPARK_STATUS_OK;
}

static SparkStatus D41MoeWhole(D41ModelState *s, const D41Layer *l)
{
	if (D41Exchanges(s))
		return D41MoeExchanged(s, l);
	D41_TRY(DfMoeTryFill(s, l, (uint32_t)(l - s->layers)));
	DfWholeCtx c;
	DfMoeWholeInit(&c, s, l);
	if (D41_ROWS && !c.split && c.sh_rows && c.sh_rows < c.rows)
		D41_GPU(SparkGpuMemsetAsync(
			s->shared_out, 0, (uint64_t)c.rows * D41_HIDDEN * sizeof(*s->shared_out), s->cur_stream));
	D41_TRY(DfMoeWholeRoute(&c));
	uint8_t *codes = (uint8_t *)s->expert_act;
	D41_LM(c.in_mx && c.mx_down ? DfWholeGateUp(&c, c.fast_r16 + c.act_bal) :
		DfExpertsSplit(s, l, 0u, c.bal, c.groups));
	D41_TRY(DfMoeWholeShared(&c));
	D41ExpertActLaunchC(DfGridXY(D41Blocks(D41_MOE_INTER / 8u), c.routes < D41_ACT_BLOCKS ? c.routes :
		D41_ACT_BLOCKS), s->cur_stream, s->expert_slice, s->packed_weight, s->group_row_offset,
		c.groups, codes, c.mx_down ? 0 : s->expert_act, c.routes, D41_MOE_INTER, D41_SWIGLU_LIMIT);
	D41_TRY(DfWholeShDown(&c));
	uint32_t fd = c.in_mx ? c.fast_r16 : 0u;
	D41_LM(c.mx_down ? DfWholeDown(&c, codes, fd) : DfExpertsSplit(s, l, 1u, c.bal, c.groups));
	return DfMoeWholeFinish(&c);
}

static SparkStatus DfFusedRouterPack(D41ModelState *s, const D41Layer *l, uint32_t *active_out)
{
	uint32_t rows = s->cur_step->rows, mr = rows <= 4u ? 4u : 8u;
	if (rows == 1u)
		mr = 1u;
	LmWeightPrefetchNote(s->cur_stream, l->router, (uint64_t)D41_EXPERTS * D41_HIDDEN * 2u);
	D41FusedRouterPackedLaunchC(mr, DfGridX(D41_EXPERTS), s->cur_stream, l->router, s->x, s->router_logits,
		l->router_bias, D41_ROUTE_SCALE, s->cur_step->route_fault, s->route_expert, s->route_weight,
		s->group_row_offset, s->route_packed_row, s->route_source_token,
		(uint32_t)LmLaunchGroupedTileM(rows, D41_TOPK, D41_EXPERTS),
		(2u * D41_EXPERT_SLICE + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, s->tile_prefix_up,
		(D41_HIDDEN_SLICE + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, s->tile_prefix_down,
		s->packed_weight, rows, s->route_counters, 0, active_out);
	return D41Launched();
}

static SparkStatus DfMoeRoute(D41ModelState *s, const D41Layer *l, uint32_t need_act)
{
	uint32_t rows = s->cur_step->rows, routes = rows * D41_TOPK;
	uint32_t f_route = !s->own_rows && !s->dump && rows <= 16u && D41_EXPERTS <= 512u;
	uint32_t f_router = f_route && rows <= 8u && (((uintptr_t)l->router | (uintptr_t)s->x) & 15u) == 0u;
	uint32_t *act_out = need_act ? s->tile_prefix_up : 0;
	if (f_router)
		return DfFusedRouterPack(s, l, act_out);
	if (f_route) {
		if (!s->own_rows)
			D41_TRY(DfRouterProj(s, l, s->x, rows));
		D41TopkRoutePackedLaunchC(DfGridX(1u), s->cur_stream, s->router_logits, l->router_bias,
			D41_ROUTE_SCALE, s->cur_step->route_fault, s->route_expert, s->route_weight,
			s->group_row_offset, s->route_packed_row, s->route_source_token,
			(uint32_t)LmLaunchGroupedTileM(rows, D41_TOPK, D41_EXPERTS),
			(2u * D41_EXPERT_SLICE + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, s->tile_prefix_up,
			(D41_HIDDEN_SLICE + D41_GEMM_TILE_N - 1u) / D41_GEMM_TILE_N, s->tile_prefix_down,
			s->packed_weight, rows, 0, act_out);
		D41_GPU(SparkGpuPeekAtLastError());
		return SPARK_STATUS_OK;
	}
	if (!s->own_rows)
		D41_TRY(DfRouterTopk(s, l, s->x, rows));
	D41_TRY(DfDumpRoutes(s, routes));
	D41_TRY(DfRouteBuild(s, D41_EXPERTS, DfDim(rows, routes),
		DfDim(2u * D41_EXPERT_SLICE, D41_HIDDEN_SLICE)));
	if (need_act)
		D41CompactActiveExpertsLaunchC(D41_EXPERTS, DfGridX(1u), s->cur_stream,
			s->group_row_offset, s->tile_prefix_up, D41_EXPERTS);
	return SPARK_STATUS_OK;
}

static SparkStatus DfMoeDown(D41ModelState *s, const D41Layer *l, uint32_t rows, uint32_t ftp4_w2)
{
	uint32_t routes = rows * D41_TOPK, ma = routes < D41_EXPERTS ? routes : D41_EXPERTS;
	uint32_t mx_down = !s->dump && rows > D41_SKINNY_EXPERT_ROWS;
	uint64_t stride = (uint64_t)rows * D41_MOE_ROW_ELEMENTS;
	const uint16_t *mr = s->moe_received + (uint64_t)rows * D41_MOE_SHARED_ELEMENTS;
	uint8_t *dc = (uint8_t *)s->expert_act;
	if (D41_MOE_CODES && D41_SHARED_ROUTED && ftp4_w2) {
		D41_GPU(D41CellMxW2DirectLaunchC(3u, D41_EXPERTS, D41_EXPERT_SLICE, D41_MOE_INTER,
			D41_HIDDEN_SLICE, DfGridX(ma * (D41_HIDDEN_SLICE / 128u)), s->cur_stream, l->e_w2_cells,
			mr, s->expert_slice, s->group_row_offset, s->tile_prefix_up, routes, stride));
		return SPARK_STATUS_OK;
	}
	if (mx_down && D41_MOE_CODES)
		D41ActAssembleCodesLaunchC(D41ItemGridC(D41Blocks(D41_MOE_INTER / 16u +
			D41_MOE_INTER / (2u * D41_FP8_BLOCK)), routes), s->cur_stream, mr,
			dc, D41_EXPERT_SLICE, D41_MOE_INTER, stride, routes);
	else if (mx_down)
		D41ActAssembleMxLaunchC(D41ItemGridC(D41Blocks(D41_MOE_INTER / 8u), routes), s->cur_stream,
			mr, dc, D41_EXPERT_SLICE, D41_MOE_INTER, stride, routes);
	else if (routes >= 48u)
		D41ActAssembleQdqVecLaunchC(D41ItemGridC(D41Blocks(D41_MOE_INTER / 8u), routes), s->cur_stream,
			mr, s->expert_act, D41_EXPERT_SLICE, D41_MOE_INTER, stride, routes, D41_MOE_CODES);
	else
		D41ActAssembleQdqLaunchC(D41ItemGridC(D41_MOE_INTER / D41_THREADS, routes), s->cur_stream,
			mr, s->expert_act, D41_EXPERT_SLICE, D41_MOE_INTER, stride, routes, D41_MOE_CODES);
	if (mx_down && ftp4_w2 && !D41_MOE_CODES) {
		D41_GPU(D41CellMxSplitW2DirectLaunchC(D41_EXPERTS, D41_MOE_INTER, D41_HIDDEN_SLICE,
			DfGridX(ma * ((D41_HIDDEN_SLICE + 63u) / 64u)), s->cur_stream, l->e_w2_cells, 0, 0u,
			dc, dc + (uint64_t)routes * D41_MOE_INTER, s->expert_slice,
			s->group_row_offset, s->tile_prefix_up, routes));
		return SPARK_STATUS_OK;
	}
	D41_LM(mx_down ?
		D41CellMxExperts(l->e_w2_cells, dc, dc + (uint64_t)routes * D41_MOE_INTER, s->expert_slice,
			s->group_row_offset, 0, D41_EXPERTS, routes, 1u, D41_MOE_INTER, D41_HIDDEN_SLICE, s->cur_stream) :
		DfExpertsSplit(s, l, 1u, 0u, D41_EXPERTS));
	return SPARK_STATUS_OK;
}

typedef struct DfDumpSpec {
	uint32_t kind, r, w;
	const uint16_t *p;
} DfDumpSpec;

static SparkStatus DfMoeDumpAndReduce(D41ModelState *s, uint32_t rows)
{
	uint32_t routes = rows * D41_TOPK;
	if (s->dump && rows < 64u) {
		const DfDumpSpec ds[6] = {
			{8u, routes, 2u * D41_EXPERT_SLICE, s->expert_gate_up},
			{10u, routes, D41_MOE_INTER, s->expert_act},
			{6u, routes, D41_HIDDEN_SLICE, s->expert_slice},
			{11u, 1u, 2u * routes, (const uint16_t *)s->route_packed_row},
			{12u, 1u, 2u * routes, (const uint16_t *)s->route_expert},
			{13u, 1u, 2u * routes, (const uint16_t *)s->packed_weight}
		};
		for (uint32_t i = 0u; i < 6u; ++i)
			D41_TRY(D41DumpRows(s, DfDim(99u, ds[i].kind), ds[i].p, DfDim(ds[i].r, ds[i].w)));
	}
	if (s->own_rows) {
		D41PadZeroBf16(s->moe_final + (uint64_t)rows * D41_HIDDEN_SLICE,
			s->own_pad, D41_HIDDEN_SLICE, s->cur_stream);
		D41_TRY(D41Round(s, ALL_TO_ALL, s->own_rows, D41_HIDDEN_SLICE, s->moe_final, s->moe_gathered));
		if (!s->dump) {
			s->post_mode = 1u;
			return SPARK_STATUS_OK;
		}
		D41_GPU(NormSkl2_lm_rank_major_rows_pdl_bf16x8(D41Blocks(D41_HIDDEN / 8u), s->own_rows,
			1u, 0u, 1u, s->cur_stream, s->moe_gathered, s->own_out, s->own_rows,
			D41_HIDDEN_SLICE, D41_TP, 0u));
		return D41Launched();
	}
	uint32_t fb = (!s->dump && rows > 1u) ? 1u : 0u;
	D41_TRY(DfHcRound(s, DfPack3(SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 1u, fb),
		DfDim(rows, D41_HIDDEN_SLICE), s->moe_final, rows == 1u ? s->partial : s->moe_gathered));
	if (rows == 1u || s->post_mode == 1u || s->post_mode == 4u)
		return SPARK_STATUS_OK;
	D41_GPU(NormSkl2_lm_rank_major_rows_pdl_bf16x8(D41Blocks(D41_HIDDEN / 8u), rows, 1u, 0u, 1u,
		s->cur_stream, s->moe_gathered, s->partial, rows, D41_HIDDEN_SLICE, D41_TP, 0u));
	return D41Launched();
}

static SparkStatus DfMoeSendRound(D41ModelState *s, uint32_t rows, uint32_t routes)
{
	uint64_t stride = (uint64_t)rows * D41_MOE_ROW_ELEMENTS;
	uint16_t *dst = s->moe_send + (uint64_t)rows * D41_MOE_SHARED_ELEMENTS;
	uint32_t send_w = D41_SHARED_ROUTED ? D41_EXPERT_SLICE : D41_HIDDEN;
	uint32_t sr = D41_SHARED_ROUTED ? 0u : rows;
	if (D41_SHARED_ROUTED || routes >= 48u)
		D41MoeSendVecLaunchC(D41ItemGridC(D41Blocks(send_w / 8u), routes + sr), s->cur_stream,
			s->expert_gate_up, s->packed_weight, s->shared_out, dst, routes, sr,
			D41_EXPERT_SLICE, D41_HIDDEN_SLICE, D41_TP, stride, D41_SWIGLU_LIMIT,
			D41_MOE_ROUTE_ELEMENTS, D41_MOE_CODES);
	else
		D41MoeSendLaunchC(D41ItemGridC(D41Blocks(send_w), routes + sr), s->cur_stream,
			s->expert_gate_up, s->packed_weight, s->shared_out, dst, routes, sr,
			D41_EXPERT_SLICE, D41_HIDDEN_SLICE, D41_TP, stride, D41_SWIGLU_LIMIT,
			D41_MOE_ROUTE_ELEMENTS, D41_MOE_CODES);
	return D41Round(s, ALL_TO_ALL, rows, D41_MOE_ROW_ELEMENTS, s->moe_send, s->moe_received);
}

static SparkStatus DfMoeUpAndSend(D41ModelState *s, const D41Layer *l, uint32_t rows, uint32_t ftp4_w13)
{
	uint32_t routes = rows * D41_TOPK, ma = routes < D41_EXPERTS ? routes : D41_EXPERTS;
	uint32_t in_mx = s->mx_valid, mx_up = in_mx && !s->dump && rows > D41_SKINNY_EXPERT_ROWS;
	uint32_t wc13 = (D41_MOE_CODES && (2u * D41_EXPERT_SLICE) % 128u == 0u) ? 3u : 1u;
	uint32_t bw13 = wc13 == 3u ? 128u : 64u;
	uint64_t stride = (uint64_t)rows * D41_MOE_ROW_ELEMENTS;
	s->mx_valid = 0u;
	if (ftp4_w13 && mx_up)
		D41_GPU(D41CellMxW13DirectLaunchC(wc13, D41_EXPERTS, D41_HIDDEN, 2u * D41_EXPERT_SLICE,
			DfGridX(ma * ((2u * D41_EXPERT_SLICE + bw13 - 1u) / bw13)), s->cur_stream, l->e_w13_cells,
			s->mx.codes, s->mx.scales, s->expert_gate_up, s->group_row_offset,
			s->route_source_token, s->tile_prefix_up, routes));
	else
		D41_LM(mx_up ? D41CellMxExperts(l->e_w13_cells, s->mx.codes, s->mx.scales, s->expert_gate_up,
				s->group_row_offset, s->route_source_token, D41_EXPERTS, routes, 0u,
				D41_HIDDEN, 2u * D41_EXPERT_SLICE, s->cur_stream) :
			DfExpertsSplit(s, l, 0u, 0u, D41_EXPERTS));
	D41_LM(D41SharedUp(s, l, rows, in_mx));
	if (D41_SHARED_ROUTED)
		D41SharedSendLaunchC(DfGridXY(D41Blocks(s->shared_width / 8u), rows), s->cur_stream, s->shared_gate,
			s->shared_up, s->moe_send, rows, s->shared_width, D41_TP, stride, D41_SWIGLU_LIMIT);
	else
		D41_TRY(DfSharedDown(s, &l->sh_w2, &s->mx, s->shared_out,
			DfDim(DfMxOk(s, rows, s->shared_width), rows)));
	return DfMoeSendRound(s, rows, routes);
}

static SparkStatus D41Moe(D41ModelState *s, const D41Layer *l)
{
	if (s->moe_whole)
		return D41MoeWhole(s, l);
	uint32_t rows = s->cur_step->rows, routes = rows * D41_TOPK;
	uint64_t stride = (uint64_t)rows * D41_MOE_ROW_ELEMENTS, sh_off = (uint64_t)routes * D41_MOE_ROUTE_ELEMENTS;
	uint32_t min_r = 2u, max_r = D41_MOE_CODES ? 12u : 16u;
	if (D41_MOE_CODES)
		min_r = 1u;
	uint32_t dir_ok = !s->dump && rows >= min_r && (rows <= max_r || s->row_invariant);
	uint32_t wc13 = (D41_MOE_CODES && (2u * D41_EXPERT_SLICE) % 128u == 0u) ? 3u : 1u;
	uint32_t mc4 = D41_TP == 4u && D41_SHARED_ROUTED;
	uint32_t w13_ok = (2u * D41_EXPERT_SLICE) % 16u == 0u && D41_HIDDEN % 128u == 0u;
	uint32_t ftp4_w13 = dir_ok && w13_ok && (!D41_MOE_CODES || (mc4 && wc13 == 3u));
	uint32_t w2_c = D41_MOE_CODES ? (mc4 && D41_HIDDEN_SLICE % 128u == 0u) : (D41_HIDDEN_SLICE % 16u == 0u);
	uint32_t ftp4_w2 = dir_ok && D41_MOE_INTER % 128u == 0u && w2_c;
	D41_TRY(DfMoeRoute(s, l, ftp4_w13 | ftp4_w2));
	D41_TRY(DfMoeUpAndSend(s, l, rows, ftp4_w13));
	D41_TRY(DfMoeDown(s, l, rows, ftp4_w2));
	if (D41_SHARED_ROUTED)
		D41_TRY(D41SharedPartials(s, l, rows, stride));
	D41FinalizeSliceLaunchC(DfGridXY(D41Blocks(D41_HIDDEN_SLICE / 8u), rows), s->cur_stream, s->expert_slice,
		s->moe_received, s->route_expert, s->route_packed_row, s->moe_final, D41_TOPK,
		D41_LOCAL_EXPERTS, D41_TP, D41_HIDDEN_SLICE, stride, sh_off,
		D41_SHARED_ROUTED ? s->shared_out : 0);
	D41_TRY(D41Launched());
	return DfMoeDumpAndReduce(s, rows);
}

#endif

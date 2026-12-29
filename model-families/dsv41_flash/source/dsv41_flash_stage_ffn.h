#ifndef DSV41_FLASH_STAGE_FFN_H
#define DSV41_FLASH_STAGE_FFN_H

static SparkStatus D41StageCollapseNorm(void *m, void *fv, uint32_t index, D41Part part);
static SparkStatus D41DumpStep(D41ModelState *s);

static SparkStatus D41FfnGather(D41ModelState *s, const D41Layer *l, uint32_t pre_coded)
{
	uint32_t own = s->own_rows, rows = s->cur_step->rows, first = s->own_first;
	uint32_t routed = DfRoutedRows(first, own, rows);
	uint32_t mx_ok = rows > D41_SKINNY_EXPERT_ROWS && DfMxOk(s, rows, D41_HIDDEN);
	uint32_t to_mx = !s->dump && !s->row_invariant && mx_ok;
	uint8_t *blk = (uint8_t *)s->moe_send;
	if (routed)
		D41_TRY(DfRouterTopk(s, l, s->own_x, DfDim(first, routed)));
	if (!pre_coded)
		D41_LM(D41MxQuantize(s->own_x, blk, blk + (uint64_t)own * D41_HIDDEN,
			(uint64_t)own * D41_HIDDEN, s->cur_stream));
	if (routed)
		D41FfnPackLaunchC(DfGridX((routed * D41_TOPK + D41_THREADS - 1u) / D41_THREADS), s->cur_stream,
			s->route_expert + (uint64_t)first * D41_TOPK, s->route_weight + (uint64_t)first * D41_TOPK,
			blk, own, routed, D41_HIDDEN, D41_TOPK);
	D41_TRY(D41Round(s, ALL_GATHER, own, D41_FFN_GATHER_ELEMENTS, s->moe_send, s->moe_received));
	D41FfnUnpackLaunchC(DfGridXY(D41Blocks(to_mx ? D41_HIDDEN / 16u : D41_HIDDEN / 8u), rows), s->cur_stream,
		(const uint8_t *)s->moe_received, to_mx ? 0 : s->xq, to_mx ? s->mx.codes : 0,
		to_mx ? s->mx.scales : 0, s->route_expert, s->route_weight, own, D41_HIDDEN,
		D41_TOPK, (uint64_t)own * D41_FFN_GATHER_ELEMENTS * 2u);
	s->mx_valid = to_mx;
	return D41Launched();
}

static SparkStatus DfBackupRecv(D41ModelState *s, const D41Layer *l, uint32_t copy, uint64_t slot_range)
{
	uint32_t index = (uint32_t)(l - s->layers), me = s->base.tp_rank;
	uint32_t first_slot = DfHi(slot_range), end_slot = DfLo(slot_range);
	uint32_t low = (1u + copy) * D41_LOCAL_EXPERTS, high = low + D41_LOCAL_EXPERTS;
	uint64_t g13 = s->backup_group13, g2 = s->backup_group2, rb = (uint64_t)D41_HIDDEN * 2u;
	uint64_t ebytes = ((g13 + g2 + rb - 1u) / rb) * rb, pbytes = D41_BACKUP_PAIR * ebytes;
	const uint8_t *owner = s->owner_host + (uint64_t)index * D41_EXPERTS;
	const uint8_t *backup = s->backup_host + ((uint64_t)index * D41_BACKUP_COPIES + copy) * D41_EXPERTS;
	const uint8_t *grp = s->group_host + (uint64_t)index * D41_EXPERTS;
	const uint16_t *at = s->expert_at_host + (uint64_t)index * D41_TP * D41_LOCAL_EXPERTS;
	const uint8_t *recv = (const uint8_t *)s->moe_received;
	uint32_t got[D41_TP] = {0};
	for (uint32_t home = 0u; home < D41_TP; ++home) {
		for (uint32_t sl = first_slot; sl < end_slot; ++sl) {
			uint32_t ex = at[home * D41_LOCAL_EXPERTS + sl];
			if (owner[ex] != home || backup[ex] != me)
				continue;
			const uint8_t *rec = recv + home * pbytes + (uint64_t)got[home]++ * ebytes;
			uint64_t pl = (uint64_t)grp[ex] - D41_LOCAL_EXPERTS;
			if (grp[ex] < low || grp[ex] >= high)
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
			D41_GPU(SparkGpuMemcpyAsync((uint8_t *)l->e_w13_backup + pl * g13, rec, g13,
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, s->cur_stream));
			D41_GPU(SparkGpuMemcpyAsync((uint8_t *)l->e_w2_backup + pl * g2, rec + g13, g2,
				SPARK_GPU_COPY_DEVICE_TO_DEVICE, s->cur_stream));
		}
	}
	return D41Launched();
}

static SparkStatus DfBackupPass(D41ModelState *s, const D41Layer *l, uint32_t copy, uint64_t slot_range)
{
	uint32_t index = (uint32_t)(l - s->layers), me = s->base.tp_rank;
	uint32_t first_slot = DfHi(slot_range), end_slot = DfLo(slot_range);
	uint64_t g13 = s->backup_group13, g2 = s->backup_group2, rb = (uint64_t)D41_HIDDEN * 2u;
	uint32_t erows = (uint32_t)((g13 + g2 + rb - 1u) / rb), prows = D41_BACKUP_PAIR * erows;
	uint64_t ebytes = (uint64_t)erows * rb, pbytes = (uint64_t)prows * rb;
	const uint8_t *backup = s->backup_host + ((uint64_t)index * D41_BACKUP_COPIES + copy) * D41_EXPERTS;
	const uint16_t *at = s->expert_at_host + (uint64_t)index * D41_TP * D41_LOCAL_EXPERTS;
	uint8_t *send = (uint8_t *)s->moe_send;
	uint32_t sent[D41_TP] = {0};
	if (pbytes > (uint64_t)s->base.max_rows * D41_MOE_ROW_ELEMENTS * 2u)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for (uint32_t sl = first_slot; sl < end_slot; ++sl) {
		uint32_t ex = at[me * D41_LOCAL_EXPERTS + sl], tgt = backup[ex];
		if (tgt >= D41_TP || ++sent[tgt] > D41_BACKUP_PAIR)
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		uint8_t *rec = send + tgt * pbytes + (uint64_t)(sent[tgt] - 1u) * ebytes;
		D41_GPU(SparkGpuMemcpyAsync(rec, l->e_w13_cells + sl * g13, g13,
			SPARK_GPU_COPY_DEVICE_TO_DEVICE, s->cur_stream));
		D41_GPU(SparkGpuMemcpyAsync(rec + g13, l->e_w2_cells + sl * g2, g2,
			SPARK_GPU_COPY_DEVICE_TO_DEVICE, s->cur_stream));
	}
	D41_TRY(D41Round(s, ALL_TO_ALL, prows, D41_HIDDEN, s->moe_send, s->moe_received));
	return DfBackupRecv(s, l, copy, slot_range);
}

static SparkStatus D41FillBackups(D41ModelState *s, const D41Layer *l)
{
	uint32_t index = (uint32_t)(l - s->layers), copies = D41BackupCopies(index);
	for (uint32_t c = 0u; c < copies; ++c) {
		for (uint32_t f = 0u; f < D41_LOCAL_EXPERTS; f += D41_BACKUP_PASS) {
			uint32_t end = f + D41_BACKUP_PASS < D41_LOCAL_EXPERTS ?
				f + D41_BACKUP_PASS : D41_LOCAL_EXPERTS;
			D41_TRY(DfBackupPass(s, l, c, DfDim(f, end)));
		}
	}
	s->backup_filled |= 1ull << index;
	return SPARK_STATUS_OK;
}

static SparkStatus DfExchShared(D41ModelState *s, const D41Layer *l, uint32_t routed, uint32_t pre_coded)
{
	uint32_t own = s->own_rows;
	uint8_t *codes = (uint8_t *)s->attn_merged;
	D41Mx side = s->mx;
	side.grid = UINT32_MAX;
	if (!pre_coded)
		D41_LM(D41MxQuantize(s->own_x, codes, codes + (uint64_t)own * D41_HIDDEN,
			(uint64_t)own * D41_HIDDEN, s->cur_stream));
	D41_GPU(SparkGpuEventRecord(s->shared_fork, s->cur_stream));
	D41_GPU(SparkGpuStreamWaitEvent(s->shared_stream, s->shared_fork, 0u));
	if (routed) {
		const D41Fp8Linear *ab[2] = {&l->sh_w1, &l->sh_w3};
		uint16_t *dst[2] = {s->shared_gate, s->shared_up};
		SparkGpuStream main_st = s->cur_stream;
		s->cur_stream = s->shared_stream;
		int32_t ok = DfPairEx(s, ab, s->own_x, dst, DfDim(2u, routed));
		SparkStatus st = ok == LM_LAUNCH_OK ? DfSharedDown(s, &l->sh_w2, &side, s->shared_out,
			DfDim(D41MxReady(&side, routed, s->shared_width, s->row_invariant), routed)) :
			SPARK_STATUS_INTERNAL_ERROR;
		s->cur_stream = main_st;
		D41_TRY(st);
	}
	D41_GPU(SparkGpuEventRecord(s->shared_join, s->shared_stream));
	return SPARK_STATUS_OK;
}

static SparkStatus DfExchCounts(D41ModelState *s, uint32_t routed, const uint8_t *owner, uint32_t held)
{
	uint64_t cb = held ? sizeof(D41Counts) : offsetof(D41Counts, routes);
	uint64_t tb = held ? sizeof(D41Totals) : offsetof(D41Totals, routes);
	D41ExchangeCountsLaunchC(D41_TP, DfGridX(1u), s->cur_stream, s->route_expert, routed,
		s->own_first, D41_TOPK, owner, held, s->exchange_count);
	D41_TRY(D41Round(s, ALL_GATHER, 1u, (uint32_t)(cb / 2u), s->exchange_count, s->exchange_counts));
	D41ExchangeTotalsLaunchC(D41_TP, DfGridX(held ? 7u : 1u), s->cur_stream,
		(const uint8_t *)s->exchange_counts, cb, held, s->exchange_totals);
	if (D41Launched() != SPARK_STATUS_OK ||
		SparkGpuMemcpyAsync(s->exchange_totals_host, s->exchange_totals, tb,
			SPARK_GPU_COPY_DEVICE_TO_HOST, s->cur_stream) != SPARK_GPU_SUCCESS ||
		SparkGpuEventRecord(s->counts_ready, s->cur_stream) != SPARK_GPU_SUCCESS ||
		SparkGpuEventSynchronize(s->counts_ready) != SPARK_GPU_SUCCESS)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static void DfExchCommit(D41ModelState *s, const uint32_t *pair, uint32_t rows, uint32_t cap, uint32_t routed)
{
	uint32_t own = s->own_rows;
	s->shuffle_rows = (own + D41_TP - 1u) / D41_TP;
	s->shuffle_received.first[0] = 0u;
	s->exchange_received.first[0] = 0u;
	for (uint32_t src = 0u; src < D41_TP; ++src) {
		s->shuffle_received.first[src + 1u] = s->shuffle_received.first[src] +
			D41ShuffleCount(src, s->base.tp_rank, rows, own, D41_TP);
		s->exchange_received.first[src + 1u] = s->exchange_received.first[src] +
			pair[src * D41_TP + s->base.tp_rank];
	}
	s->exchange_rows = cap;
	s->moe_rows = s->exchange_direct ? routed : s->shuffle_received.first[D41_TP];
	s->exchange_live = s->exchange_received.first[D41_TP];
}

static SparkStatus DfExchPlan(D41ModelState *s, uint32_t index, uint32_t rows, uint32_t held, uint32_t *off_out)
{
	uint32_t own = s->own_rows, shuffle = (own + D41_TP - 1u) / D41_TP, max_cap = s->base.max_rows / D41_TP;
	uint32_t pair[D41_TP * D41_TP], dpair[D41_TP * D41_TP], scap = 0u, dcap = 0u, off = 0u, doff = 0u;
	uint16_t dquota[D41_BACKUP_COPIES * D41_TP * D41_EXPERTS];
	const D41Totals *tot = s->exchange_totals_host;
	if (held) {
		const uint8_t *oh = s->owner_host + (uint64_t)index * D41_EXPERTS;
		const uint8_t *bh = s->backup_host + (uint64_t)index * D41_BACKUP_COPIES * D41_EXPERTS;
		const uint16_t *ah = s->expert_at_host + (uint64_t)index * D41_TP * D41_LOCAL_EXPERTS;
		off = D41BackupPlanForC(D41_TP, D41_EXPERTS, D41_LOCAL_EXPERTS, D41_BACKUP_COPIES,
			tot->pair, tot->routes, tot->sole, oh, bh, ah, D41_TP * shuffle, s->exchange_quota_host, pair);
		doff = D41BackupPlanForC(D41_TP, D41_EXPERTS, D41_LOCAL_EXPERTS, D41_BACKUP_COPIES,
			tot->direct_pair, tot->routes, tot->direct_sole, oh, bh, ah, max_cap, dquota, dpair);
	} else {
		memcpy(pair, tot->pair, sizeof(pair));
		memcpy(dpair, tot->direct_pair, sizeof(dpair));
	}
	for (uint32_t i = 0u; i < D41_TP * D41_TP; ++i) {
		scap = pair[i] > scap ? pair[i] : scap;
		dcap = dpair[i] > dcap ? dpair[i] : dcap;
	}
	scap = scap ? (scap + 7u) / 8u * 8u : 8u;
	dcap = dcap ? (dcap + 7u) / 8u * 8u : 8u;
	uint32_t direct = dcap <= scap + shuffle && dcap <= max_cap, cap = direct ? dcap : scap;
	s->exchange_direct = direct;
	if (direct) {
		memcpy(pair, dpair, sizeof(pair));
		if (doff)
			memcpy(s->exchange_quota_host, dquota, sizeof(dquota));
		off = doff;
	}
	if (cap > (direct ? max_cap : D41_TP * shuffle))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	DfExchCommit(s, pair, rows, cap, DfRoutedRows(s->own_first, own, rows));
	*off_out = off;
	return SPARK_STATUS_OK;
}

static SparkStatus DfExchSend(D41ModelState *s, uint32_t index, uint32_t routed, uint32_t off)
{
	uint32_t own = s->own_rows, shuffle = s->shuffle_rows;
	uint64_t rbytes = (uint64_t)D41_FFN_GATHER_ELEMENTS * 2u;
	const uint8_t *owner = s->expert_owner + (uint64_t)index * D41_EXPERTS;
	uint8_t *codes = (uint8_t *)s->attn_merged, *scales = codes + (uint64_t)own * D41_HIDDEN;
	uint8_t *mc = codes, *ms = codes + (uint64_t)D41_TP * shuffle * D41_HIDDEN;
	if (!s->exchange_direct) {
		if (routed)
			D41ShufflePackLaunchC(DfGridX(routed), s->cur_stream, codes, scales, s->route_expert,
				s->route_weight, s->own_first, D41_TP, shuffle, D41_HIDDEN, D41_TOPK, rbytes,
				(uint8_t *)s->moe_send);
		D41_TRY(D41Round(s, ALL_TO_ALL, shuffle, D41_FFN_GATHER_ELEMENTS, s->moe_send, s->moe_received));
		if (s->moe_rows)
			D41ShuffleUnpackLaunchC(D41_TP, DfGridXY(2u, s->moe_rows), s->cur_stream,
				(const uint8_t *)s->moe_received, s->shuffle_received.first, shuffle,
				D41_HIDDEN, D41_TOPK, rbytes, mc, ms, s->route_expert, s->route_weight);
	}
	if (off) {
		size_t qr = D41_EXPERTS * 2u;
		if (SparkGpuMemcpy2DAsync(s->exchange_quota, qr,
				s->exchange_quota_host + (uint64_t)s->base.tp_rank * D41_EXPERTS,
				(size_t)D41_TP * qr, qr, D41_BACKUP_COPIES,
				SPARK_GPU_COPY_HOST_TO_DEVICE, s->cur_stream) != SPARK_GPU_SUCCESS)
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	D41ExchangeSlotsLaunchC(D41_TP, D41_BACKUP_COPIES, DfGridX(1u), s->cur_stream, s->route_expert, s->moe_rows,
		owner, s->expert_backup + (uint64_t)index * D41_BACKUP_COPIES * D41_EXPERTS,
		off ? s->exchange_quota : 0, s->exchange_rows, s->exchange_slot, s->exchange_slot_count);
	if (s->moe_rows)
		D41ExchangePackLaunchC(DfGridXY(s->moe_rows, D41_TP), s->cur_stream, s->exchange_direct ? codes : mc,
			s->exchange_direct ? scales : ms, s->route_expert, s->route_weight, s->exchange_slot,
			owner, D41_TP, s->exchange_rows, D41_HIDDEN, D41_TOPK, D41_EXPERTS, rbytes,
			(uint8_t *)s->moe_send);
	return D41Round(s, ALL_TO_ALL, s->exchange_rows, D41_FFN_GATHER_ELEMENTS, s->moe_send, s->moe_received);
}

static SparkStatus D41FfnExchange(D41ModelState *s, const D41Layer *l, uint32_t pre_coded)
{
	uint32_t own = s->own_rows, rows = s->cur_step->rows, shuffle = (own + D41_TP - 1u) / D41_TP;
	uint32_t routed = DfRoutedRows(s->own_first, own, rows), index = (uint32_t)(l - s->layers), off = 0u;
	uint32_t held = D41HasBackupLayer(index) && s->backup_cells && shuffle <= UINT8_MAX;
	const uint8_t *owner = s->expert_owner + (uint64_t)index * D41_EXPERTS;
	if (held && !((s->backup_filled >> index) & 1u))
		D41_TRY(D41FillBackups(s, l));
	if (routed)
		D41_TRY(DfRouterTopk(s, l, s->own_x, routed));
	D41_TRY(DfExchShared(s, l, routed, pre_coded));
	D41_TRY(DfExchCounts(s, routed, owner, held));
	D41_TRY(DfExchPlan(s, index, rows, held, &off));
	D41_TRY(DfExchSend(s, index, routed, off));
	if (s->exchange_live)
		D41ExchangeUnpackLaunchC(D41_TP, DfGridXY(1u, s->exchange_live), s->cur_stream,
			(const uint8_t *)s->moe_received, s->exchange_received.first, s->exchange_rows,
			D41_HIDDEN, D41_TOPK, (uint64_t)D41_FFN_GATHER_ELEMENTS * 2u, 0, 0,
			s->route_expert, s->route_weight);
	return D41Launched();
}

static uint32_t DfPlanLanding(D41ModelState *s, uint64_t land_ratio, uint32_t caches,
	uint64_t lrows, uint32_t reach)
{
	uint32_t land = DfHi(land_ratio), ratio = DfLo(land_ratio);
	uint64_t keys = SPARK_DSV41_FLASH_STAGE_LANDING_KEYS(reach, ratio);
	uint64_t l_rows = SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(reach, ratio);
	uint64_t rb = (uint64_t)D41_HIDDEN * 2u, peers = D41_TP - 1u;
	uint64_t sb = (uint64_t)D41_TP * s->base.max_rows * (D41_LOCAL_HEADS * D41_HEAD_DIM + D41_INDEX_PACK) * 2u;
	if (l_rows > SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(SPARK_DSV41_FLASH_STAGE_MAX_POSITIONS, 1u) ||
		l_rows > SPARK_DSV41_FLASH_STAGE_LANDING_ROWS(s->max_positions, 1u) || keys * D41_SLOT_BYTES > sb)
		return 0u;
	if (peers * rb * (caches * l_rows + D41_RING_LANDING_ROWS) >=
		peers * lrows * ((uint64_t)D41_RECORD_ROW_ELEMENTS + D41_LOCAL_HEADS * D41_HEAD_DIM) * 2u)
		return 0u;
	s->landing_keys[land] = (uint32_t)keys;
	s->landing_rows[land] = (uint32_t)l_rows;
	s->landing_stride[land] = l_rows * rb;
	return 1u;
}

static inline uint32_t D41TailReach(uint32_t i)
{
	return i >= D41_LAYERS ? 1u : D41_WINDOW + (D41_LAYERS - 1u - i) * (D41_WINDOW - 1u);
}

static uint32_t DfTailFirst(const D41ModelState *s, uint32_t i, uint32_t rows)
{
	uint32_t r = D41TailReach(i), f = s->tail_target > r ? s->tail_target - r : 0u;
	if (!s->tail_target || i < D41_CANDIDATE_SOURCE || f <= s->tail_first_position)
		return 0u;
	uint32_t sk = f - s->tail_first_position < rows ? f - s->tail_first_position : rows;
	return (sk == rows || rows - sk > D41_TAIL_MIN_ROWS) ? sk : rows - D41_TAIL_MIN_ROWS - 1u;
}

static void DfPlanLocalAttn(D41ModelState *s, uint32_t rows, uint32_t reach)
{
	uint64_t upper = 0u;
	for (uint32_t i = D41_CANDIDATE_SOURCE; i < D41_LAYERS; ++i)
		upper += rows - DfTailFirst(s, i, rows);
	s->local_attention = DfPlanLanding(s, DfDim(0u, 2u),
		SPARK_DSV41_FLASH_STAGE_RATIO2_CACHES, (uint64_t)rows * D41_CANDIDATE_SOURCE, reach);
	s->local_upper = upper ?
		DfPlanLanding(s, DfDim(1u, 1u), SPARK_DSV41_FLASH_STAGE_RATIO1_CACHES, upper, reach) : 0u;
}

static inline uint32_t DfMaxPos(const SparkStageRunnerStep *step, uint32_t *contig)
{
	uint32_t reach = 0u, c = 1u;
	for (uint32_t r = 0u; r < step->rows; ++r) {
		if (step->host_positions[r] + 1u > reach)
			reach = step->host_positions[r] + 1u;
		c &= step->host_positions[r] == step->host_positions[0] + r ? 1u : 0u;
	}
	if (contig)
		*contig = c;
	return reach;
}

static SparkStatus D41StepReach(D41ModelState *s, const SparkStageRunnerStep *step)
{
	uint32_t unc = step->commit && step->rows > step->sequences && step->host_positions != 0, contig = 1u;
	uint32_t reach = (!step->tree && step->context && step->context < s->max_positions) ?
		step->context : s->max_positions;
	s->tail_target = 0u;
	s->local_attention = 0u;
	s->local_upper = 0u;
	if (unc)
		reach = DfMaxPos(step, &contig);
	if (reach > s->max_positions)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	s->step_reach = reach;
	s->step_score_stride = ((SparkKvShardGatherKeys(s->shard, reach) + 63u) / 64u) * 64u;
	if (s->step_score_stride > s->local_score_stride)
		s->step_score_stride = s->local_score_stride;
	s->step_ratio2_stride = ((SparkKvShardGatherKeys(s->shard, reach / 2u) + 63u) / 64u) * 64u;
	if (s->step_ratio2_stride < D41_INDEX_TOPK)
		s->step_ratio2_stride = D41_INDEX_TOPK;
	if (s->step_ratio2_stride > s->step_score_stride)
		s->step_ratio2_stride = s->step_score_stride;
	s->step_blocks = s->candidate_blocks && reach > D41_CANDIDATE_ROWS;
	uint32_t tail_ok = unc && contig && step->sequences == 1u && step->rows > D41_TAIL_MIN_ROWS;
	uint32_t tgt_ok = step->last_rows_only && !step->every_row_hidden && step->host_state_target != 0;
	if (tail_ok && tgt_ok && step->host_state_target[0] >= reach) {
		s->tail_target = step->host_state_target[0];
		s->tail_first_position = step->host_positions[0];
	}
	uint32_t loc_ok = !step->tree && !D41_WHOLE && step->host_positions != 0 && step->sequences == 1u;
	if (loc_ok && step->rows > SPARK_STAGE_RUNNER_GRAPH_ROWS && step->rows > D41_PAIR_RECORD_ROWS) {
		uint32_t lr = DfMaxPos(step, 0);
		if (lr <= s->max_positions)
			DfPlanLocalAttn(s, step->rows, lr);
	}
	return SPARK_STATUS_OK;
}

static void D41TailRebase(D41ModelState *s, uint32_t rows)
{
	s->streams += (uint64_t)rows * D41K_HC * D41_HIDDEN;
	s->pre_head += (uint64_t)rows * D41K_HC;
	s->selected += (uint64_t)rows * D41_INDEX_TOPK;
	s->rope_sc_full += (uint64_t)rows * D41K_ROPE_PAIRS;
	s->rope_sc_compress += (uint64_t)rows * D41K_ROPE_PAIRS;
	if (s->block_mask)
		s->block_mask += (uint64_t)rows * s->local_block_stride;
}

static SparkStatus D41TailStep(D41ModelState *s, const SparkStageRunnerStep *step, uint32_t first,
	SparkStageRunnerStep *tail)
{
	*tail = *step;
	tail->rows = step->rows - first;
	tail->hidden_bf16 = step->hidden_bf16 + (uint64_t)first * D41_HIDDEN;
	tail->positions = step->positions + first;
	tail->sequence_of_row = step->sequence_of_row + first;
	tail->sequence_row_begin = s->tail_row_begin;
	tail->token_ids = step->token_ids + first;
	tail->host_positions = step->host_positions + first;
	tail->host_sequence_of_row = step->host_sequence_of_row ? step->host_sequence_of_row + first : 0;
	s->cur_step = tail;
	if (!tail->rows)
		return SPARK_STATUS_OK;
	D41_GPU(LmDenseRowOffsetsLaunch(s->tail_row_begin, tail->rows, s->cur_stream));
	D41Grid g = DfGridX((tail->rows + 255u) / 256u);
	D41CompressedEmitPositionLaunchC(g, s->cur_stream, tail->positions, s->bound_ratio2, tail->rows, 2u);
	D41CompressedEmitPositionLaunchC(g, s->cur_stream, tail->positions, s->bound_ratio1, tail->rows, 1u);
	D41RowLanesLaunchC(DfGridX(1u), s->cur_stream, tail->sequence_row_begin,
		tail->sequence_row_indices, s->row_lane, s->row_ordinal);
	return D41Launched();
}

static inline uint32_t D41TailOwn(uint32_t tr)
{
	return (tr + D41_OWN_ROWS_STEP - 1u) / D41_OWN_ROWS_STEP * (D41_OWN_ROWS_STEP / D41_TP);
}

static uint32_t D41TailOwnable(const D41ModelState *s, const SparkStageRunnerStep *step, uint32_t i, uint32_t first)
{
	if (!D41_ROWS || i != D41_CANDIDATE_SOURCE || !s->tail_target || !s->own_rows)
		return 0u;
	if (!first || first >= step->rows || !D41Exchanges(s))
		return 0u;
	uint32_t to = D41TailOwn(step->rows - first);
	if (to <= LM_SKINNY_ROWS_WIDE || to * D41_TP > s->base.max_rows)
		return 0u;
	return (uint64_t)to * (D41K_HC * D41_HIDDEN + 8u) <= (uint64_t)s->base.max_rows * D41_MOE_ROW_ELEMENTS;
}

static SparkStatus D41TailCompress(D41ModelState *s, const SparkStageRunnerStep *step)
{
	const D41Layer *l = &s->layers[D41_CANDIDATE_SOURCE];
	s->cur_step = step;
	D41_GPU(LmHcCollapse4C(1u, D41Blocks(D41_HIDDEN), step->rows, s->cur_stream,
		s->streams, s->pre_head, s->x, D41_HIDDEN));
	D41_GPU(DfRmsNorm(s, s->x, l->attn_norm, s->x, step->rows));
	return D41Compress(s, l, D41_CANDIDATE_SOURCE);
}

static uint32_t D41StageAccepts(const SparkStageRunnerConfiguration *c)
{
	return c->kv_pages_per_sequence != 0u && c->linear_weight_codec == SPARK_WEIGHT_CODEC_FP8_E4M3;
}

static uint32_t DfRecurrentParts(const void *m, CudaStageRecurrent *p)
{
	const D41ModelState *s = (const D41ModelState *)m;
	p[0].pool = s->recurrent;
	p[0].width = s->recurrent_bytes;
	p[0].layers = 1u;
	return 1u;
}

static uint32_t DfReportFields(const void *m, CudaStageReportField *f)
{
	const D41ModelState *s = (const D41ModelState *)m;
	const CudaStageReportField r[] = {
		{"arena_bytes", s->base.arena_bytes},
		{"fp8_side_bytes", s->fp8_side_bytes},
		{"slots", s->base.slots},
		{"rows", s->base.max_rows},
		{"positions", s->max_positions},
		{"recurrent_bytes", s->recurrent_bytes}
	};
	return CUDA_STAGE_REPORT_OUT(f, r);
}

static SparkStatus DfCheckErrors(void *m)
{
	const D41ModelState *s = (const D41ModelState *)m;
	if (s->engram_failed)
		return DfFail(SPARK_STATUS_IO_ERROR, "engram table read failed from %s", s->engram_path);
	return SparkGpuStageCheckErrors(m);
}

static uint32_t DfPrefillWaves(const SparkStageRunnerStep *step)
{
	if (!step->commit || step->tree || step->sequences <= 1u)
		return 0u;
	if (step->rows <= step->sequences || !step->host_sequence_of_row)
		return 0u;
	uint32_t runs = 1u;
	for (uint32_t r = 1u; r < step->rows; ++r)
		if (step->host_sequence_of_row[r] != step->host_sequence_of_row[r - 1u])
			runs++;
	return runs == step->sequences;
}

static SparkStatus D41StageBegin(void *m, const SparkStageRunnerStep *step, void *stream_v, void *frame_v)
{
	D41ModelState *s = (D41ModelState *)m;
	D41Frame *f = (D41Frame *)frame_v;
	if (!step->rows || step->rows > s->base.max_rows || step->sequences > s->base.slots)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (!s->base.kv_attached || !step->token_ids)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (step->tree) {
		if (step->commit || step->sequences != 1u || !step->slots)
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		if (!step->fork_positions || !step->slot_offsets || !step->parent_rows)
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
	}
	f->root = step;
	f->step = step;
	f->current = step;
	f->stream = (SparkGpuStream)stream_v;
	DfSyncFrame(s, f);
	f->wave_split = DfPrefillWaves(step);
	f->wave_next = 0u;
	f->wave_first = 0u;
	f->wave_seq = 0u;
	f->wave_active = 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus DfWavePrep(D41ModelState *s, const SparkStageRunnerStep *step)
{
	SparkGpuStream st = s->cur_stream;
	uint32_t rows = step->rows;
	D41Grid gr = DfGridX((rows + 255u) / 256u), gs = DfGridX((s->context_slots + 255u) / 256u);
	D41CompressedEmitPositionLaunchC(gr, st, step->positions, s->bound_ratio2, rows, 2u);
	D41CompressedEmitPositionLaunchC(gr, st, step->positions, s->bound_ratio1, rows, 1u);
	D41RopeTableLaunchC(DfGridX(rows), st, step->positions, s->full_frequency,
		s->rope_sc_full, s->rope_sc_compress, rows);
	if (step->tree)
		D41CompressedTreeMapLaunchC(gr, st, step->fork_positions, step->slot_offsets,
			s->fork_ratio2, s->offset_ratio2, rows, 2u);
	D41RowLanesLaunchC(DfGridX(step->sequences), st, step->sequence_row_begin,
		step->sequence_row_indices, s->row_lane, s->row_ordinal);
	D41_TRY(D41EngramAheadBegin(s));
	D41CompressedLengthLaunchC(gs, st, step->context_length, s->length_ratio2, s->context_slots, 2u);
	D41CompressedLengthLaunchC(gs, st, step->context_length, s->length_ratio1, s->context_slots, 1u);
	D41_GPU(D41Skl2_hc_expand_streams_256(((D41_HIDDEN >> 3u) + D41_THREADS - 1u) / D41_THREADS,
		rows, 1u, 0u, 1u, st, step->hidden_bf16, s->streams, D41K_HC, D41_HIDDEN, rows));
	return SPARK_STATUS_OK;
}

static SparkStatus DfWaveOwn(D41ModelState *s, const SparkStageRunnerStep *step)
{
	uint32_t rows = step->rows;
	s->own_rows = (rows + D41_OWN_ROWS_STEP - 1u) / D41_OWN_ROWS_STEP * (D41_OWN_ROWS_STEP / D41_TP);
	if (!step->commit || rows < D41_OWN_ROWS_MIN || s->own_rows * D41_TP > s->base.max_rows || s->dump)
		s->own_rows = 0u;
	s->own_first = s->base.tp_rank * s->own_rows;
	s->own_pad = s->own_rows ? s->own_rows * D41_TP - rows : 0u;
	s->tail_owned = 0u;
	s->mx_valid = 0u;
	s->post_mode = 0u;
	if (s->own_rows && !s->o_b_ready && !D41_ROWS)
		D41_TRY(D41OwnerOutputWeights(s));
	D41PadZeroBf16(s->streams + (uint64_t)rows * D41K_HC * D41_HIDDEN, s->own_pad, D41K_HC * D41_HIDDEN, s->cur_stream);
	if (s->local_attention || s->local_upper) {
		D41RingPackLaunchC(DfGridX(D41_LAYERS), s->cur_stream, (const uint16_t *)s->recurrent,
			step->recurrent_index, s->recurrent_bytes / 2u, D41_RING_ELEMENTS, s->ring_send);
		D41_TRY(D41Round(s, ALL_GATHER, D41_RING_LANDING_ROWS, D41_HIDDEN, s->ring_send, s->ring_landing));
	}
	return SPARK_STATUS_OK;
}

static SparkStatus DfBeginWave(D41ModelState *s, const SparkStageRunnerStep *step, D41Frame *f)
{
	s->cur_step = step;
	s->cur_stream = f->stream;
	if (s->dump) {
		SparkGpuCaptureStatus cap = SPARK_GPU_CAPTURE_STATUS_NONE;
		if (SparkGpuStreamIsCapturing(f->stream, &cap) != SPARK_GPU_SUCCESS ||
			cap != SPARK_GPU_CAPTURE_STATUS_NONE)
			SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
		D41_TRY(D41DumpStep(s));
	}
	s->row_invariant = !step->commit && step->sequences < D41_VERIFY_INVARIANT_SEQS;
	D41_TRY(D41StepReach(s, step));
	uint32_t tap_ok = !f->wave_split && s->tap_first_row != 0;
	if (tap_ok && s->tail_target && s->tap_reach < s->tail_target) {
		uint32_t first = s->tail_target - s->tap_reach;
		uint32_t delta = first > s->tail_first_position ? first - s->tail_first_position : 0u;
		*s->tap_first_row = delta < step->rows ? delta : step->rows;
	}
	D41_TRY(DfWavePrep(s, step));
	D41_TRY(DfWaveOwn(s, step));
	f->step = step;
	f->current = step;
	f->streams = s->streams;
	f->pre_head = s->pre_head;
	f->selected = s->selected;
	f->block_mask = s->block_mask;
	f->rope_sc_full = s->rope_sc_full;
	f->rope_sc_compress = s->rope_sc_compress;
	f->tail = *step;
	f->shifted = 0u;
	return SPARK_STATUS_OK;
}

static SparkStatus D41StageWave(void *m, void *fv, uint32_t *more)
{
	D41ModelState *s = (D41ModelState *)m;
	D41Frame *f = (D41Frame *)fv;
	if (!f->wave_split) {
		if (f->wave_seq) {
			*more = 0u;
			return SPARK_STATUS_OK;
		}
		f->wave_seq = 1u;
		f->wave_first = 0u;
		f->wave_step = *f->root;
	} else {
		if (f->wave_next >= f->root->rows) {
			*more = 0u;
			return SPARK_STATUS_OK;
		}
		uint32_t first = f->wave_next, end = first + 1u;
		while (end < f->root->rows && f->root->host_sequence_of_row[end] == f->root->host_sequence_of_row[first])
			++end;
		uint32_t count = end - first;
		SparkStageRunnerStep *ws = &f->wave_step;
		*ws = *f->root;
		ws->rows = count;
		ws->sequences = 1u;
		ws->hidden_bf16 = f->root->hidden_bf16 + (uint64_t)first * D41_HIDDEN;
		ws->positions = f->root->positions + first;
		ws->sequence_of_row = f->root->sequence_of_row + first;
		ws->sequence_row_begin = s->tail_row_begin;
		ws->sequence_row_indices = s->wave_row_indices;
		ws->recurrent_index = ws->sequence_of_row;
		ws->token_ids = f->root->token_ids + first;
		ws->host_positions = f->root->host_positions ? f->root->host_positions + first : 0;
		ws->host_sequence_of_row = f->root->host_sequence_of_row + first;
		ws->host_state_target = 0;
		ws->slots = ws->positions;
		ws->host_slots = ws->host_positions;
		ws->dispatch_row_offset = f->root->dispatch_row_offset + first;
		D41_GPU(LmDenseRowOffsetsLaunch(s->tail_row_begin, count, f->stream));
		D41_GPU(D41WaveRowIndicesLaunchC(DfGridX((count + 255u) / 256u), f->stream, s->wave_row_indices, count));
		f->wave_first = first;
		f->wave_next = end;
		f->wave_seq++;
	}
	*more = 1u;
	D41_TRY(DfBeginWave(s, &f->wave_step, f));
	f->wave_active = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus DfWholeRows(D41ModelState *s)
{
	uint32_t rows = s->own_rows;
	if (!rows)
		return SPARK_STATUS_OK;
	D41_TRY(D41Round(s, ALL_GATHER, rows * D41K_HC, D41_HIDDEN,
		s->streams + (uint64_t)s->own_first * D41K_HC * D41_HIDDEN, s->streams_whole));
	D41_TRY(D41Round(s, ALL_GATHER, rows, D41K_HC * 2u,
		s->pre_head + (uint64_t)s->own_first * D41K_HC, s->pre_whole));
	s->streams = s->streams_whole;
	s->pre_head = s->pre_whole;
	s->own_rows = 0u;
	s->own_first = 0u;
	s->own_pad = 0u;
	return SPARK_STATUS_OK;
}

static inline uint32_t DfTailCap(uint32_t rows, uint32_t sf, uint32_t own, uint32_t first, uint32_t to)
{
	uint32_t cap = 0u, low;
	for (uint32_t a = 0u; a < D41_TP; ++a) {
		for (uint32_t b = 0u; b < D41_TP; ++b) {
			uint32_t c = D41TailSpan(a, b, rows, sf, own, first, to, &low);
			if (c > cap)
				cap = c;
		}
	}
	return cap;
}

static SparkStatus DfTailMaskExch(D41ModelState *s, uint64_t rows_sf, uint64_t first_to, uint32_t cap)
{
	uint32_t rows = DfHi(rows_sf), sf = DfLo(rows_sf), first = DfHi(first_to), to = DfLo(first_to);
	uint32_t pb = D41_HIDDEN * 2u, parts = (s->local_block_stride + pb - 1u) / pb;
	uint32_t mv = s->local_block_stride / 16u, rv = parts * pb / 16u;
	D41U32x4 *mr = (D41U32x4 *)(s->block_mask - (uint64_t)sf * s->local_block_stride);
	D41TailRowsPackLaunchC(D41Grid3(1u, cap, D41_TP), s->cur_stream, mr, mv, rv, s->base.tp_rank,
		rows, sf, s->own_rows, first, to, cap, (D41U32x4 *)s->moe_send);
	D41_TRY(D41Round(s, ALL_TO_ALL, cap * parts, D41_HIDDEN, s->moe_send, s->moe_received));
	D41TailRowsUnpackLaunchC(D41Grid3(1u, cap, D41_TP), s->cur_stream, (const D41U32x4 *)s->moe_received,
		mv, rv, s->base.tp_rank, rows, sf, s->own_rows, first, to, cap, mr);
	return SPARK_STATUS_OK;
}

static SparkStatus DfFinishTail(D41ModelState *s, D41Frame *f, uint32_t first, uint32_t reown, uint32_t cap)
{
	const SparkStageRunnerStep *step = f->step;
	uint32_t rows = step->rows, sf = reown ? f->shifted : 0u;
	uint32_t tr = rows - first, to = D41TailOwn(tr);
	if (reown && s->step_blocks && s->block_mask)
		D41_TRY(DfTailMaskExch(s, DfDim(rows, sf), DfDim(first, to), cap));
	if (!reown) {
		s->streams = s->streams_whole;
		s->pre_head = s->pre_whole;
		s->tail_owned = 1u;
	}
	uint64_t d = first - sf;
	s->selected += d * D41_INDEX_TOPK;
	s->rope_sc_full += d * D41K_ROPE_PAIRS;
	s->rope_sc_compress += d * D41K_ROPE_PAIRS;
	if (s->block_mask)
		s->block_mask += d * s->local_block_stride;
	s->own_rows = to;
	s->own_first = s->base.tp_rank * to;
	s->own_pad = to * D41_TP - tr;
	f->shifted = first;
	f->current = &f->tail;
	return D41TailStep(s, step, first, &f->tail);
}

static SparkStatus DfTransferTail(D41ModelState *s, D41Frame *f, uint32_t first, uint32_t index, uint32_t reown)
{
	const SparkStageRunnerStep *step = f->step;
	uint32_t rows = step->rows, own = s->own_rows, sf = reown ? f->shifted : 0u;
	uint32_t tr = rows - first, to = D41TailOwn(tr), w = D41K_HC * D41_HIDDEN, pad = to * D41_TP - tr;
	uint32_t cap = DfTailCap(rows, sf, own, first, to);
	if (!cap)
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if (!reown) {
		SparkStatus st = D41StageCollapseNorm(s, f, index, D41_ATTENTION_PART);
		s->cur_step = step;
		if (st == SPARK_STATUS_OK)
			st = D41Compress(s, &s->layers[index], index);
		s->mx_valid = 0u;
		s->compress_done = 1u;
		D41_TRY(st);
	}
	uint16_t *sp = s->moe_send + (uint64_t)D41_TP * cap * w, *rp = s->moe_received + (uint64_t)D41_TP * cap * w;
	D41TailPackLaunchC(D41Grid3(8u, cap, D41_TP), s->cur_stream, s->streams, s->pre_head, s->base.tp_rank,
		rows, sf, own, first, to, cap, w, (D41U32x4 *)s->moe_send, (D41U32x4 *)sp);
	D41_TRY(D41Round(s, ALL_TO_ALL, cap * D41K_HC, D41_HIDDEN, s->moe_send, s->moe_received));
	D41_TRY(D41Round(s, ALL_TO_ALL, cap, 8u, sp, rp));
	D41TailUnpackLaunchC(D41Grid3(8u, cap, D41_TP), s->cur_stream, (const D41U32x4 *)s->moe_received,
		(const D41U32x4 *)rp, s->base.tp_rank, rows, sf, own, first, to, cap, w,
		s->streams_whole, s->pre_whole);
	if (pad) {
		D41_GPU(SparkGpuMemsetAsync(s->streams_whole + (uint64_t)tr * w, 0,
			(uint64_t)pad * w * sizeof(*s->streams_whole), s->cur_stream));
		D41_GPU(SparkGpuMemsetAsync(s->pre_whole + (uint64_t)tr * D41K_HC, 0,
			(uint64_t)pad * D41K_HC * sizeof(*s->pre_whole), s->cur_stream));
	}
	return DfFinishTail(s, f, first, reown, cap);
}

static SparkStatus DfLayerRows(void *m, void *fv, uint32_t index)
{
	D41ModelState *s = (D41ModelState *)m;
	D41Frame *f = (D41Frame *)fv;
	DfSyncFrame(s, f);
	uint32_t first = DfTailFirst(s, index, f->step->rows);
	if (s->tail_owned) {
		if (D41IndexSource(index) && index > D41_CANDIDATE_SOURCE &&
			first > f->shifted && D41TailOwn(f->step->rows - first) < s->own_rows)
			return DfTransferTail(s, f, first, index, 1u);
		return SPARK_STATUS_OK;
	}
	if (D41TailOwnable(s, f->step, index, first))
		return DfTransferTail(s, f, first, index, 0u);
	uint32_t src_l = s->tail_target && index == D41_CANDIDATE_SOURCE;
	uint32_t handoff = src_l && first == f->step->rows && s->own_rows;
	SparkStatus st = (s->tail_target && index >= D41_CANDIDATE_SOURCE && !handoff) ?
		DfWholeRows(s) : SPARK_STATUS_OK;
	D41_TRY(st);
	if (handoff) {
		st = D41StageCollapseNorm(s, f, index, D41_ATTENTION_PART);
		s->cur_step = f->step;
		if (st == SPARK_STATUS_OK)
			st = D41Compress(s, &s->layers[index], index);
		s->mx_valid = 0u;
		s->compress_done = 1u;
		s->own_rows = 0u;
		s->own_first = 0u;
		s->own_pad = 0u;
	} else if (index == D41_CANDIDATE_SOURCE && first) {
		st = D41TailCompress(s, f->step);
		s->compress_done = 1u;
	}
	if (st == SPARK_STATUS_OK && first != f->shifted) {
		D41TailRebase(s, first - f->shifted);
		f->shifted = first;
		f->current = &f->tail;
		st = D41TailStep(s, f->step, first, &f->tail);
	}
	DfSyncFrame(s, f);
	return st;
}

static uint32_t DfHasRows(const void *fv)
{
	return ((const D41Frame *)fv)->current->rows != 0u;
}

static void DfLayerEnd(void *m, void *fv, uint32_t index, SparkStatus st)
{
	D41ModelState *s = (D41ModelState *)m;
	const D41Frame *f = (const D41Frame *)fv;
	s->compress_done = 0u;
	if (st != SPARK_STATUS_OK)
		fprintf(stderr, "sparkpipe_dsv41_flash: layer %u failed status=%d rows=%u sequences=%u tail_rows=%u\n",
			index, (int32_t)st, f->step->rows, f->step->sequences, f->current->rows);
	else if (s->base.services->layer_done)
		s->base.services->layer_done(s->base.services->context, index);
}

static SparkStatus DfWaveCollapse(D41ModelState *s, const D41Frame *f)
{
	uint32_t own = s->own_rows, rows = f->current->rows;
	if (!own) {
		if (rows && LmHcCollapse4C(1u, D41Blocks(D41_HIDDEN), rows, f->stream,
				s->streams, s->pre_head, f->current->hidden_bf16, D41_HIDDEN) != SPARK_GPU_SUCCESS)
			return SPARK_STATUS_INTERNAL_ERROR;
		return SPARK_STATUS_OK;
	}
	if (LmHcCollapse4C(1u, D41Blocks(D41_HIDDEN), own, f->stream,
			s->streams + (uint64_t)s->own_first * D41K_HC * D41_HIDDEN,
			s->pre_head + (uint64_t)s->own_first * D41K_HC, s->own_x, D41_HIDDEN) != SPARK_GPU_SUCCESS)
		return SPARK_STATUS_INTERNAL_ERROR;
	SparkStatus st = D41Launched();
	if (st == SPARK_STATUS_OK)
		st = CudaStageRound(&s->base, f->stream,
			SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, own, D41_HIDDEN, s->own_x, s->x);
	if (st == SPARK_STATUS_OK && SparkGpuMemcpyAsync(f->current->hidden_bf16, s->x,
			(uint64_t)rows * D41_HIDDEN * sizeof(*s->x),
			SPARK_GPU_COPY_DEVICE_TO_DEVICE, f->stream) != SPARK_GPU_SUCCESS)
		st = SPARK_STATUS_INTERNAL_ERROR;
	return st;
}

static SparkStatus DfEndWave(D41ModelState *s, D41Frame *f, SparkStatus st)
{
	DfSyncFrame(s, f);
	if (st == SPARK_STATUS_OK)
		st = DfWaveCollapse(s, f);
	s->own_rows = 0u;
	s->own_first = 0u;
	s->own_pad = 0u;
	s->tail_owned = 0u;
	s->streams = f->streams;
	s->pre_head = f->pre_head;
	s->selected = f->selected;
	s->block_mask = f->block_mask;
	s->rope_sc_full = f->rope_sc_full;
	s->rope_sc_compress = f->rope_sc_compress;
	if (st != SPARK_STATUS_OK)
		SPARK_FAIL(st);
	if (D41_ENGRAM_DISK)
		D41NgramHistory(s, f->step, 0);
	return D41Launched();
}

static SparkStatus DfWaveEnd(void *m, void *fv)
{
	D41Frame *f = (D41Frame *)fv;
	f->wave_active = 0u;
	return DfEndWave((D41ModelState *)m, f, SPARK_STATUS_OK);
}

static SparkStatus D41StageEnd(void *m, void *fv, SparkStatus st)
{
	D41Frame *f = (D41Frame *)fv;
	if (f->wave_active) {
		f->wave_active = 0u;
		return DfEndWave((D41ModelState *)m, f, st);
	}
	return st;
}

static SparkStatus D41StageEngram(void *m, void *fv, uint32_t w)
{
	D41ModelState *s = (D41ModelState *)m;
	DfSyncFrame(s, (const D41Frame *)fv);
	return D41EngramApply(s, w);
}

#endif

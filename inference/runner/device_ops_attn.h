#ifndef SPARKPIPE_INFERENCE_RUNNER_DEVICE_OPS_ATTN_H
#define SPARKPIPE_INFERENCE_RUNNER_DEVICE_OPS_ATTN_H

static uint32_t OpsPagedMatch(const SparkOpsPaged *pg, uint32_t kvh, uint32_t ps, uint32_t pps, uint32_t pp)
{
	if (!pg || !kvh || !ps || !pps)
		return 0u;
	if (!pp || kvh != pg->kv_heads || ps != pg->page_slots)
		return 0u;
	return pps == pg->pages_per_sequence && pp == pg->pool_pages;
}

static SparkStatus OpsPagedSlotsOk(const char *op, const SparkOpsPaged *pg, uint32_t rows,
	uint32_t hd_vd, uint32_t seqs)
{
	const uint64_t r4 = 4ULL * rows, ptb = 4ULL * (seqs ? seqs : 1u) * pg->pages_per_sequence;
	const uint64_t pb = 2ULL * pg->pool_pages * pg->page_slots * pg->kv_heads * hd_vd;
	const OpsSlot s[6] = {
		{pg->pool, pb, 0u}, {pg->page_table, ptb, 0u}, {pg->sequence_of_row, r4, 0u}, {pg->positions, r4, 0u},
		OPS_CHK_IF(pg->tree, pg->fork_positions, r4), OPS_CHK_IF(pg->tree, pg->slot_offsets, r4)
	};
	return OpsCheckSlots(op, s, 6u);
}

static SparkStatus OpsKv(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkOpsPaged *pg = c->pg;
	const SparkKvParams *p = c->p;
	const uint32_t hd = p->head_dimension, vd = p->value_dimension ? p->value_dimension : hd;
	if (!p->rows || !hd || !OpsPagedMatch(pg, p->kv_heads, p->page_slots, p->pages_per_sequence, p->pool_pages))
		return OpsRefuse("kv_paged", "geometry must match paged pool");
	const uint32_t th = OpsThreads((hd + 7u) / 8u, 256u);
	const uint64_t r4 = 4ULL * p->rows, ptb = 4ULL * pg->pages_per_sequence;
	const uint64_t pb = 2ULL * pg->pool_pages * pg->page_slots * pg->kv_heads * (hd + vd);
	SparkKvParams lp = *p;
	lp.table_sequences = OpsCapSlots(pg->page_table, ptb);
	if (c->u[0])
	{
		const OpsGrid gm = {SPARK_OPS_KV_MOVE, p->rows, p->kv_heads, 1u, th, sizeof(lp), &lp};
		return OPS_RUN(o, q, gm, {pg->sequence_of_row, r4, OPS_R}, {c->t[0], r4, OPS_R},
			{c->t[1], r4, OPS_R}, {pg->page_table, ptb, OPS_R},
			{pg->pool, pb, OPS_RW}, {OpsErrorWord(o), 4ULL, OPS_RW});
	}
	const OpsGrid gs = {p->skip ? SPARK_OPS_KV_STORE_SKIP : SPARK_OPS_KV_STORE, p->rows, p->kv_heads, 1u,
		th, sizeof(lp), &lp};
	const uint64_t kb = OpsRowsBytes(p->rows, p->key_stride, p->kv_heads * p->head_dimension, 2u);
	return OPS_RUN(o, q, gs, {c->t[0], kb, OPS_R},
		{c->t[1], OpsRowsBytes(p->rows, p->value_stride, p->value_offset + p->kv_heads * vd, 2u), OPS_R},
		{pg->sequence_of_row, r4, OPS_R}, {pg->tree ? pg->slots : pg->positions, r4, OPS_R},
		{pg->page_table, ptb, OPS_R}, {pg->pool, pb, OPS_RW}, {OpsErrorWord(o), 4ULL, OPS_RW});
}

static uint32_t OpsAttnValDim(const SparkAttentionParams *p)
{
	return p->value_dimension ? p->value_dimension : p->head_dimension;
}

static uint32_t OpsAttnWidth(const SparkAttentionParams *p)
{
	const uint32_t d = p->head_dimension, vd = OpsAttnValDim(p);
	if (d == SPARK_OPS_ATTENTION_WIDE_HEAD_DIM)
		return 1u;
	if (d == SPARK_OPS_ATTENTION_NARROW_HEAD_DIM)
		return 2u;
	if (d == SPARK_OPS_ATTENTION_SPLIT_KEY_DIM)
		return vd == SPARK_OPS_ATTENTION_SPLIT_VALUE_DIM ? 3u : 6u;
	if (d == SPARK_OPS_ATTENTION_LATENT_KEY_DIM)
		return 4u;
	return d == SPARK_OPS_ATTENTION_TINY_HEAD_DIM ? 5u : 0u;
}

static uint32_t OpsAttnKnown(const SparkAttentionParams *p)
{
	const uint32_t k = p->head_dimension, v = OpsAttnValDim(p);
	if (k == SPARK_OPS_ATTENTION_SPLIT_KEY_DIM)
		return v == SPARK_OPS_ATTENTION_SPLIT_VALUE_DIM || v == k;
	if (k == SPARK_OPS_ATTENTION_LATENT_KEY_DIM)
		return v == SPARK_OPS_ATTENTION_LATENT_VALUE_DIM;
	const uint32_t eq = k == SPARK_OPS_ATTENTION_HEAD_DIM || k == SPARK_OPS_ATTENTION_WIDE_HEAD_DIM
		|| k == SPARK_OPS_ATTENTION_NARROW_HEAD_DIM || k == SPARK_OPS_ATTENTION_TINY_HEAD_DIM;
	return v == k && eq;
}

static uint32_t OpsAttnFills(const SparkDeviceOps *ops, const SparkAttentionParams *p, const uint32_t *hseq)
{
	const uint32_t br = SPARK_ATTENTION_BLOCK_ROWS(p->head_dimension);
	uint64_t blocks = 0u;
	for (uint32_t b = 0u, e; b < p->rows; b = e)
	{
		for (e = b + 1u; e < p->rows && hseq[e] == hseq[b]; e++)
			continue;
		blocks += (e - b + br - 1u) / br;
	}
	return blocks * p->heads * 5u >= 8ULL * ops->compute_units;
}

static SparkStatus OpsAttnPrefill(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkDeviceBinding *binds,
	const SparkAttentionParams *p, const uint32_t *hseq)
{
	SparkAttentionParams seg = *p;
	SparkStatus st = SPARK_STATUS_OK;
	const uint32_t br = SPARK_ATTENTION_BLOCK_ROWS(p->head_dimension);
	for (uint32_t b = 0u, e; st == SPARK_STATUS_OK && b < p->rows; b = e)
	{
		for (e = b + 1u; e < p->rows && hseq[e] == hseq[b]; e++)
			continue;
		seg.row_offset = b;
		seg.rows = e;
		const OpsGrid g = {(SparkOpsKernel)(SPARK_OPS_ATTENTION_PREFILL + OpsAttnWidth(p)), p->partitions,
			p->heads, (e - b + br - 1u) / br, p->head_dimension > 256u ? 256u : 128u, sizeof(seg), &seg};
		st = OpsLaunchGrid(o, q, &g, binds, 7u);
	}
	return st;
}

static uint32_t OpsAttnWinParts(uint32_t longest, uint32_t win)
{
	const uint32_t all = (longest + SPARK_ATTENTION_DECODE_PARTITION_KEYS - 1u) / SPARK_ATTENTION_DECODE_PARTITION_KEYS;
	const uint32_t span = (uint32_t)((win + 2ULL * SPARK_ATTENTION_DECODE_PARTITION_KEYS - 2u)
		/ SPARK_ATTENTION_DECODE_PARTITION_KEYS);
	return (win && span < all) ? span : all;
}

uint64_t SparkOpsAttentionScratchBytes(uint32_t rows, uint32_t heads, uint32_t head_dimension, uint32_t positions)
{
	const uint64_t dec = 1ULL * rows * ((positions + SPARK_ATTENTION_DECODE_PARTITION_KEYS - 1u)
		/ SPARK_ATTENTION_DECODE_PARTITION_KEYS);
	const uint64_t pre = 1ULL * rows * ((positions + SPARK_ATTENTION_PREFILL_PARTITION_KEYS - 1u)
		/ SPARK_ATTENTION_PREFILL_PARTITION_KEYS);
	return 4ULL * (dec > pre ? dec : pre) * heads * (head_dimension + 2u);
}

static SparkOpsKernel OpsAttnGqa4Kern(uint32_t d, uint32_t vd, uint32_t gather)
{
	if (d == SPARK_OPS_ATTENTION_LATENT_KEY_DIM && vd == SPARK_OPS_ATTENTION_LATENT_VALUE_DIM)
		return gather ? SPARK_OPS_ATTENTION_DECODE_GATHER_GQA4_LATENT : SPARK_OPS_ATTENTION_DECODE_GQA4_LATENT;
	if (gather || d != vd)
		return SPARK_OPS_KERNEL_COUNT;
	if (d == SPARK_OPS_ATTENTION_HEAD_DIM)
		return SPARK_OPS_ATTENTION_DECODE_GQA4;
	if (d == SPARK_OPS_ATTENTION_NARROW_HEAD_DIM)
		return SPARK_OPS_ATTENTION_DECODE_GQA4_NARROW;
	return d == SPARK_OPS_ATTENTION_WIDE_HEAD_DIM ? SPARK_OPS_ATTENTION_DECODE_GQA4_WIDE : SPARK_OPS_KERNEL_COUNT;
}

static SparkOpsKernel OpsAttnDecodeKern(const SparkAttentionParams *p, uint32_t g, uint32_t gather, uint32_t *heads)
{
	const uint32_t d = p->head_dimension, vd = OpsAttnValDim(p);
	const uint32_t a6 = ((g % 6u) | (p->first_head % 6u) | (p->heads % 6u)) == 0u;
	if (!gather && d == SPARK_OPS_ATTENTION_HEAD_DIM && vd == d && a6)
	{
		*heads = p->heads / 6u;
		return SPARK_OPS_ATTENTION_DECODE_GQA6;
	}
	if (((g % 4u) | (p->first_head % 4u) | (p->heads % 4u)) == 0u)
	{
		const SparkOpsKernel k4 = OpsAttnGqa4Kern(d, vd, gather);
		if (k4 != SPARK_OPS_KERNEL_COUNT)
		{
			*heads = p->heads / 4u;
			return k4;
		}
	}
	*heads = p->heads;
	return (SparkOpsKernel)((gather ? SPARK_OPS_ATTENTION_DECODE_GATHER : SPARK_OPS_ATTENTION_DECODE) + OpsAttnWidth(p));
}

static void OpsAttnBinds(SparkDeviceOps *o, const SparkOpsPaged *pg, SparkTensor q, SparkTensor pt,
	SparkDeviceBinding *b)
{
	b[0] = OpsBind(q, OPS_R);
	b[1] = OpsBind(pg->pool, OPS_R);
	b[2] = OpsBind(pg->page_table, OPS_R);
	b[3] = OpsBind(pg->sequence_of_row, OPS_R);
	b[4] = OpsBind(pg->positions, OPS_R);
	b[5] = OpsBind(pt, OPS_W);
	b[6] = OpsBind(OpsErrorWord(o), OPS_RW);
	b[7] = OpsBind(pg->tree ? pg->fork_positions : pg->positions, OPS_R);
	b[8] = OpsBind(pg->tree ? pg->slot_offsets : pg->positions, OPS_R);
}

static SparkStatus OpsAttnCombine(SparkDeviceOps *o, SparkDeviceQueue *q, SparkOpsKernel k,
	const SparkAttentionParams *lp, const SparkOpsCall *c)
{
	const SparkTensor *sk = c->opt[0];
	const OpsGrid g = {k, lp->heads, lp->rows, 1u, 256u, sizeof(*lp), lp};
	const SparkDeviceBinding b[6] = {OpsBind(c->t[2], OPS_R), OpsBind(c->t[1], OPS_R),
		OpsBind(c->pg->positions, OPS_R), OpsBind(c->t[3], OPS_W),
		OpsBind(sk ? *sk : c->t[2], OPS_R),
		OpsBind(c->pg2 ? c->pg2->positions : c->pg->positions, OPS_R)};
	return OpsLaunchGrid(o, q, &g, b, c->pg2 ? 6u : 5u);
}

static uint32_t OpsAttnBaseOk(const SparkOpsPaged *pg, const SparkAttentionParams *p, uint32_t *grp_io,
	const SparkTensor *sinks)
{
	if (!*grp_io && p->kv_heads && p->heads % p->kv_heads == 0u)
		*grp_io = p->heads / p->kv_heads;
	if (!p->rows || !p->heads || !*grp_io || (!!sinks != !!p->has_sinks))
		return 0u;
	if (1ULL * p->first_head + p->heads > 1ULL * (*grp_io) * p->kv_heads)
		return 0u;
	return OpsPagedMatch(pg, p->kv_heads, p->page_slots, p->pages_per_sequence, p->pool_pages);
}

static SparkStatus OpsAttnCheckCommon(const char *op, const SparkAttentionParams *p, uint64_t pb,
	const SparkOpsCall *c)
{
	const uint32_t vd = OpsAttnValDim(p);
	const SparkStatus pst = OpsPagedSlotsOk(op, c->pg, p->rows, p->head_dimension + vd, 1u);
	if (pst != SPARK_STATUS_OK)
		return pst;
	const uint32_t gw = p->gate_offset + (p->heads - 1u) * p->gate_head_stride + (c->u[5] ? vd : p->head_dimension);
	const OpsSlot chk[5] = {
		{c->t[2], pb, 0u}, {c->t[0], OpsRowsBytes(p->rows, p->query_stride, p->heads * p->head_dimension, 2u), 0u},
		OPS_CHK_IF(p->output_gate, c->t[1], OpsRowsBytes(p->rows, p->gate_stride, gw, 2u)),
		{c->t[3], OpsRowsBytes(p->rows, p->output_stride, p->heads * vd, 2u), 0u},
		OPS_OPT(c->opt[0], c->t[2], 4ULL * p->heads, 0u)
	};
	return OpsCheckSlots(op, chk, 5u);
}

static uint32_t OpsAttnScanRows(uint32_t rows, const uint32_t *hp, const uint32_t *hs, uint32_t out[3])
{
	uint32_t l = 0u, w = 0u, s = 0u, run = 0u;
	if (!hp || !hs)
		return 0u;
	for (uint32_t r = 0u; r < rows; r++)
	{
		if (hp[r] == UINT32_MAX || hs[r] == UINT32_MAX)
			return 0u;
		run = (r && hs[r] == hs[r - 1u]) ? run + 1u : 1u;
		w = run > w ? run : w;
		l = hp[r] + 1u > l ? hp[r] + 1u : l;
		s = hs[r] + 1u > s ? hs[r] + 1u : s;
	}
	out[0] = l;
	out[1] = w;
	out[2] = s;
	return 1u;
}

static SparkStatus OpsAttnPlan(const SparkDeviceOps *o, const SparkAttentionParams *p, const SparkOpsCall *c,
	SparkAttentionParams *lp, uint32_t *dec_out)
{
	const SparkOpsPaged *pg = c->pg;
	*lp = *p;
	uint32_t sw[3] = {0u, 0u, 0u};
	if (!OpsAttnBaseOk(pg, p, &lp->group, c->opt[0]) || !OpsAttnKnown(p)
			|| !OpsAttnScanRows(p->rows, c->host[0], c->host[1], sw))
		return OpsRefuse("attention", "invalid attention geometry or host row tables");
	const uint32_t longest = sw[0], widest = sw[1];
	const SparkStatus pst = OpsPagedSlotsOk("attention", pg, p->rows, p->head_dimension + OpsAttnValDim(p), sw[2]);
	if (pst != SPARK_STATUS_OK)
		return pst;
	lp->table_sequences = OpsCapSlots(pg->page_table, 4ULL * pg->pages_per_sequence);
	if (longest > 1ULL * p->pages_per_sequence * p->page_slots)
		return OpsRefuse("attention", "row position exceeds sequence pages");
	const uint32_t dec = widest <= OPS_DECODE_ROWS_PER_SEQUENCE || p->row_exact || pg->tree;
	if (pg->tree && (!dec || !pg->fork_positions.range.buffer || !pg->slot_offsets.range.buffer))
		return OpsRefuse("attention", "tree frame requires decode kernel and fork/slot tables");
	lp->tree = pg->tree;
	lp->partition_keys = SPARK_ATTENTION_DECODE_PARTITION_KEYS;
	if (!dec)
		lp->partition_keys = OpsAttnFills(o, p, c->host[1])
			? (longest + SPARK_ATTENTION_BLOCK_KEYS - 1u) / SPARK_ATTENTION_BLOCK_KEYS * SPARK_ATTENTION_BLOCK_KEYS
			: SPARK_ATTENTION_PREFILL_PARTITION_KEYS;
	lp->window_partitions = dec && p->window;
	lp->partitions = lp->window_partitions ? OpsAttnWinParts(longest, p->window)
		: (longest + lp->partition_keys - 1u) / lp->partition_keys;
	lp->row_offset = 0u;
	*dec_out = dec;
	return SPARK_STATUS_OK;
}

static SparkStatus OpsAttn(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkAttentionParams *p = c->p;
	SparkAttentionParams lp;
	uint32_t dec = 0u, gh = 0u;
	SparkStatus st = OpsAttnPlan(o, p, c, &lp, &dec);
	if (st == SPARK_STATUS_OK)
		st = OpsAttnCheckCommon("attention", p,
			4ULL * p->rows * p->heads * lp.partitions * (OpsAttnValDim(p) + 2u), c);
	if (st != SPARK_STATUS_OK)
		return st;
	SparkDeviceBinding b[9];
	OpsAttnBinds(o, c->pg, c->t[0], c->t[2], b);
	if (dec)
	{
		const OpsGrid dg = {OpsAttnDecodeKern(p, lp.group, 0u, &gh), lp.partitions, gh, p->rows, 256u, sizeof(lp), &lp};
		st = OpsLaunchGrid(o, q, &dg, b, 9u);
	}
	else
		st = OpsAttnPrefill(o, q, b, &lp, c->host[1]);
	if (st != SPARK_STATUS_OK)
		return st;
	SparkOpsCall cb = *c;
	cb.pg2 = 0;
	if (!p->output_gate)
		cb.t[1] = c->t[0];
	return OpsAttnCombine(o, q, (SparkOpsKernel)(SPARK_OPS_ATTENTION_COMBINE + OpsAttnWidth(p)), &lp, &cb);
}

uint64_t SparkOpsExtraGatherBytes(uint32_t rows, uint32_t heads, uint32_t positions, uint32_t window,
	uint32_t gather_keys)
{
	const uint64_t parts = OpsAttnWinParts(positions, window)
		+ (gather_keys + SPARK_ATTENTION_DECODE_PARTITION_KEYS - 1u) / SPARK_ATTENTION_DECODE_PARTITION_KEYS;
	return 4ULL * rows * heads * parts * (SPARK_OPS_ATTENTION_WIDE_HEAD_DIM + 2u);
}

static uint32_t OpsAttnExtraGeomOk(const SparkAttentionParams *p, const SparkOpsCall *c, SparkAttentionParams *lp)
{
	const SparkOpsPaged *pg = c->pg, *ex = c->pg2;
	if (!OpsAttnBaseOk(pg, p, &lp->group, c->opt[0]) || !c->host[0])
		return 0u;
	if (!OpsPagedMatch(ex, pg->kv_heads, pg->page_slots, pg->pages_per_sequence, pg->pool_pages))
		return 0u;
	if (p->head_dimension != SPARK_OPS_ATTENTION_WIDE_HEAD_DIM || OpsAttnValDim(p) != SPARK_OPS_ATTENTION_WIDE_HEAD_DIM)
		return 0u;
	if (p->output_gate || pg->tree || ex->tree)
		return 0u;
	return c->u[0] ? (p->gather_keys && p->gather_keys <= SPARK_INDEXER_KERNEL_MAX_TOPK) : !!c->host[1];
}

static SparkStatus OpsAttnExtraPlan(const SparkAttentionParams *p, const SparkOpsCall *c,
	SparkAttentionParams *lp, uint32_t *prim_out)
{
	const uint32_t gather = c->u[0], *hp = c->host[0], *hep = c->host[1];
	*lp = *p;
	if (!OpsAttnExtraGeomOk(p, c, lp))
		return OpsRefuse("attention_extra", "invalid extra attention geometry");
	uint32_t longest = 0u, ex_longest = 0u;
	for (uint32_t r = 0u; r < p->rows; r++)
	{
		longest = hp[r] + 1u > longest ? hp[r] + 1u : longest;
		if (!gather && hep[r] != SPARK_KV_SKIP)
			ex_longest = hep[r] + 1u > ex_longest ? hep[r] + 1u : ex_longest;
	}
	const uint64_t cap = 1ULL * p->pages_per_sequence * p->page_slots;
	if (longest > cap || (!gather && ex_longest > cap))
		return OpsRefuse("attention_extra", "row position exceeds sequence pages");
	lp->partition_keys = SPARK_ATTENTION_DECODE_PARTITION_KEYS;
	lp->window_partitions = !!p->window;
	*prim_out = OpsAttnWinParts(longest, p->window);
	lp->extra_partitions = ((gather ? p->gather_keys : ex_longest) + lp->partition_keys - 1u) / lp->partition_keys;
	lp->partitions = *prim_out + lp->extra_partitions;
	lp->partition_base = lp->row_offset = 0u;
	lp->table_sequences = OpsCapSlots(c->pg->page_table, 4ULL * c->pg->pages_per_sequence);
	if (gather)
	{
		lp->tree = 0u;
		lp->gather_ratio = 1u;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus OpsAttnExtraPass(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkAttentionParams *lp,
	uint32_t prim, const SparkOpsCall *c)
{
	const uint32_t gather = c->u[0];
	SparkDeviceBinding b[9];
	OpsAttnBinds(o, c->pg, c->t[0], c->t[1], b);
	b[7] = b[8] = OpsBind(c->pg->positions, OPS_R);
	const OpsGrid g1 = {SPARK_OPS_ATTENTION_DECODE_EXTRA, prim, lp->heads, lp->rows, 256u, sizeof(*lp), lp};
	const SparkStatus st = OpsLaunchGrid(o, q, &g1, b, 9u);
	if (st != SPARK_STATUS_OK || (!gather && !lp->extra_partitions))
		return st;
	SparkAttentionParams sec = *lp;
	sec.partition_base = prim;
	sec.window = 0u;
	b[1] = OpsBind(c->pg2->pool, OPS_R);
	b[4] = OpsBind(c->pg2->positions, OPS_R);
	if (gather)
		b[7] = OpsBind(c->t[3], OPS_R);
	const SparkOpsKernel k2 = gather ? SPARK_OPS_ATTENTION_DECODE_EXTRA_GATHER : SPARK_OPS_ATTENTION_DECODE_EXTRA;
	const OpsGrid g2 = {k2, lp->extra_partitions, lp->heads, lp->rows, 256u, sizeof(sec), &sec};
	return OpsLaunchGrid(o, q, &g2, b, 9u);
}

static SparkStatus OpsAttnExtra(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkAttentionParams *p = c->p;
	const SparkTensor *t = c->t;
	SparkAttentionParams lp;
	uint32_t prim = 0u;
	SparkStatus st = OpsAttnExtraPlan(p, c, &lp, &prim);
	if (st != SPARK_STATUS_OK)
		return st;
	const uint32_t w = p->heads * p->head_dimension;
	const uint64_t pb2 = 4ULL * c->pg2->pool_pages * c->pg2->page_slots
		* c->pg2->kv_heads * SPARK_OPS_ATTENTION_WIDE_HEAD_DIM;
	const OpsSlot chk[7] = {
		{t[1], 4ULL * p->rows * p->heads * lp.partitions * (SPARK_OPS_ATTENTION_WIDE_HEAD_DIM + 2u), 0u},
		{t[0], OpsRowsBytes(p->rows, p->query_stride, w, 2u), 0u},
		{t[2], OpsRowsBytes(p->rows, p->output_stride, w, 2u), 0u},
		{c->pg2->pool, pb2, 0u}, {c->pg2->positions, 4ULL * p->rows, 0u},
		OPS_OPT(c->opt[0], t[1], 4ULL * p->heads, 0u), OPS_CHK_IF(c->u[0], t[3], 4ULL * p->rows * p->gather_keys)
	};
	st = OpsPagedSlotsOk("attention_extra", c->pg, p->rows, 2u * SPARK_OPS_ATTENTION_WIDE_HEAD_DIM, 1u);
	if (st == SPARK_STATUS_OK)
		st = OpsCheckSlots("attention_extra", chk, 7u);
	if (st == SPARK_STATUS_OK)
		st = OpsAttnExtraPass(o, q, &lp, prim, c);
	if (st != SPARK_STATUS_OK)
		return st;
	SparkOpsCall cb = *c;
	cb.t[3] = t[2];
	cb.t[2] = t[1];
	cb.t[1] = t[0];
	return OpsAttnCombine(o, q, SPARK_OPS_ATTENTION_COMBINE_EXTRA, &lp, &cb);
}

static uint32_t OpsAttnGatherOk(const SparkOpsPaged *pg, const SparkAttentionParams *p, uint32_t *grp,
	const SparkTensor *sk)
{
	if (!OpsAttnBaseOk(pg, p, grp, sk) || !OpsAttnKnown(p) || pg->tree)
		return 0u;
	return p->gather_keys && p->gather_keys <= SPARK_INDEXER_KERNEL_MAX_TOPK + SPARK_INDEXER_KERNEL_MAX_RATIO;
}

static SparkStatus OpsAttnGather(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkOpsPaged *pg = c->pg;
	const SparkAttentionParams *p = c->p;
	const SparkTensor *t = c->t;
	SparkAttentionParams lp = *p;
	if (!OpsAttnGatherOk(pg, p, &lp.group, c->opt[0]))
		return OpsRefuse("attention_gather", "invalid gather attention geometry");
	lp.tree = lp.row_offset = lp.partition_base = lp.extra_partitions = lp.window_partitions = 0u;
	lp.partition_keys = SPARK_ATTENTION_DECODE_PARTITION_KEYS;
	lp.partitions = (p->gather_keys + lp.partition_keys - 1u) / lp.partition_keys;
	lp.table_sequences = OpsCapSlots(pg->page_table, 4ULL * pg->pages_per_sequence);
	SparkOpsCall cc = {.pg = pg, .opt = {c->opt[0]}, .t = {t[0], t[1], t[3], t[4]}, .u = {[5] = 1u}};
	const uint64_t sb = SparkOpsAttentionGatherScratchBytes(p->rows, p->heads, OpsAttnValDim(p), p->gather_keys);
	SparkStatus st = OpsAttnCheckCommon("attention_gather", p, sb, &cc);
	const OpsSlot ex[1] = {{t[2], 4ULL * p->rows * p->gather_keys, 0u}};
	if (st == SPARK_STATUS_OK)
		st = OpsCheckSlots("attention_gather", ex, 1u);
	if (st != SPARK_STATUS_OK)
		return st;
	uint32_t gh;
	SparkDeviceBinding b[9];
	OpsAttnBinds(o, pg, t[0], t[3], b);
	b[7] = OpsBind(t[2], OPS_R);
	b[8] = OpsBind(pg->positions, OPS_R);
	const OpsGrid dg = {OpsAttnDecodeKern(p, lp.group, 1u, &gh), lp.partitions, gh, p->rows, 256u, sizeof(lp), &lp};
	st = OpsLaunchGrid(o, q, &dg, b, 9u);
	if (!p->output_gate)
		cc.t[1] = t[0];
	return st != SPARK_STATUS_OK ? st
		: OpsAttnCombine(o, q, (SparkOpsKernel)(SPARK_OPS_ATTENTION_COMBINE_GATHER + OpsAttnWidth(p)), &lp, &cc);
}

static uint32_t OpsIdxPagesOk(const SparkIndexerParams *p, uint32_t width)
{
	if (!p->page_slots || !p->pages_per_sequence || !p->pool_pages || p->slot_pitch < width)
		return 0u;
	return p->page_pitch >= 1ULL * (p->page_slots - 1u) * p->slot_pitch + width;
}

static uint64_t OpsIdxWeightBytes(const SparkIndexerParams *p)
{
	const uint32_t elem = p->weight_f32 ? 4u : 2u;
	return !p->weight_stride ? 1ULL * p->heads * elem : OpsRowsBytes(p->rows, p->weight_stride, p->heads, elem);
}

static uint64_t OpsIdxTableNeed(const SparkIndexerParams *p, uint64_t pt1)
{
	const uint32_t psq = (p->pool_pages + p->pages_per_sequence - 1u) / p->pages_per_sequence;
	const uint32_t sq = p->sequences ? p->sequences : psq;
	return (sq ? sq : 1ULL) * pt1;
}

static uint64_t OpsIdxPoolBytes(const SparkIndexerParams *p)
{
	return 2ULL * p->pool_pages * p->page_pitch;
}

static uint32_t OpsIdxNormOk(const SparkIndexerParams *p, const SparkTensor *const *opt)
{
	if (p->key_norm > SPARK_INDEXER_NORM_KERNEL_LAYER || (!!opt[1] != !!p->has_weight) || (!!opt[2] != !!p->has_bias))
		return 0u;
	return (!p->has_bias || p->key_norm == SPARK_INDEXER_NORM_KERNEL_LAYER)
		&& (!p->has_weight || p->key_norm != SPARK_INDEXER_NORM_KERNEL_NONE);
}

static uint32_t OpsIdxStoreOk(const SparkIndexerParams *p, const SparkTensor *const *opt)
{
	const uint32_t hd = p->head_dimension;
	if (!p->rows || !hd || hd > SPARK_INDEXER_KERNEL_MAX_DIM || p->key_stride < hd)
		return 0u;
	if ((!!opt[0] != !!p->has_gate) || (opt[0] && p->gate_stride < hd) || !OpsIdxNormOk(p, opt))
		return 0u;
	if (p->rope_dimension > hd || (p->rope_dimension & 1u) || p->rope_dimension > 2u * SPARK_KERNEL_ROPE_PAIRS)
		return 0u;
	return OpsIdxPagesOk(p, hd * (opt[0] ? 2u : 1u));
}

static SparkStatus OpsIdxStore(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkIndexerParams *p = c->p;
	if (!OpsIdxStoreOk(p, c->opt))
		return OpsRefuse("indexer_store_keys", "invalid indexer store_keys geometry");
	const uint64_t r4 = 4ULL * p->rows, d4 = 4ULL * p->head_dimension, pt1 = 4ULL * p->pages_per_sequence;
	SparkIndexerParams lp = *p;
	lp.table_sequences = OpsCapSlots(c->t[4], pt1);
	const OpsGrid g = {SPARK_OPS_INDEXER_STORE_KEYS, p->rows, 1u, 1u,
		OpsThreads(p->head_dimension, 256u), sizeof(lp), &lp};
	return OPS_RUN(o, q, g,
		{c->t[0], OpsRowsBytes(p->rows, p->key_stride, p->head_dimension, 2u), OPS_R},
		OPS_OPT(c->opt[1], c->t[0], d4, OPS_R), OPS_OPT(c->opt[2], c->t[0], d4, OPS_R),
		{c->t[1], r4, OPS_R}, {c->t[2], r4, OPS_R}, {c->t[3], r4, OPS_R},
		{c->t[4], OpsIdxTableNeed(p, pt1), OPS_R}, {c->t[5], OpsIdxPoolBytes(p), OPS_RW},
		OPS_BND(OpsErrorWord(o), OPS_RW),
		OPS_OPT(c->opt[0], c->t[0], OpsRowsBytes(p->rows, p->gate_stride, p->head_dimension, 2u), OPS_R));
}

static uint32_t OpsIdxScoreOk(const SparkIndexerParams *p, uint32_t pitch)
{
	if (!p->rows || !p->heads || p->heads > SPARK_INDEXER_KERNEL_MAX_HEADS || !p->score_stride)
		return 0u;
	if (!p->head_dimension || p->head_dimension > SPARK_INDEXER_KERNEL_MAX_DIM)
		return 0u;
	if (p->query_stride < p->heads * p->head_dimension || (p->weight_stride && p->weight_stride < p->heads))
		return 0u;
	return OpsIdxPagesOk(p, pitch);
}

static SparkStatus OpsIdxScore(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkIndexerParams *p = c->p;
	if (!OpsIdxScoreOk(p, p->head_dimension) || 1ULL * p->heads * p->head_dimension > SPARK_INDEXER_KERNEL_MAX_QUERY)
		return OpsRefuse("indexer_score", "invalid indexer_score geometry");
	if (!p->heads_in_order && p->weight_scale == 0.0f && (p->heads & 15u))
		return OpsRefuse("indexer_score", "unscaled unordered heads require multiple of 16");
	const uint64_t r4 = 4ULL * p->rows, pt1 = 4ULL * p->pages_per_sequence;
	SparkIndexerParams lp = *p;
	lp.table_sequences = OpsCapSlots(c->t[3], pt1);
	const OpsGrid g = {SPARK_OPS_INDEXER_SCORE,
		(p->score_stride + SPARK_INDEXER_SCORE_BLOCK_POSITIONS - 1u) / SPARK_INDEXER_SCORE_BLOCK_POSITIONS,
		p->rows, 1u, SPARK_INDEXER_SCORE_THREADS, sizeof(lp), &lp};
	return OPS_RUN(o, q, g,
		{c->t[0], OpsRowsBytes(p->rows, p->query_stride, p->heads * p->head_dimension, 2u), OPS_R},
		{c->t[1], OpsIdxWeightBytes(p), OPS_R}, {c->t[2], OpsIdxPoolBytes(p), OPS_R},
		{c->t[3], OpsIdxTableNeed(p, pt1), OPS_R}, {c->t[4], r4, OPS_R}, {c->t[5], r4, OPS_R},
		{c->t[6], 4ULL * p->rows * p->score_stride, OPS_W}, OPS_BND(OpsErrorWord(o), OPS_RW));
}

static SparkStatus OpsIdxPooled(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkIndexerParams *p = c->p;
	if (!OpsIdxScoreOk(p, 2u * p->head_dimension) || p->key_ratio < 2u
			|| p->key_ratio > SPARK_INDEXER_KERNEL_MAX_RATIO || p->weight_scale == 0.0f)
		return OpsRefuse("indexer_score_pooled", "invalid pooled indexer score geometry");
	const SparkTensor *w = c->pnorm ? c->pnorm->weight : 0, *b = c->pnorm ? c->pnorm->bias : 0;
	const uint64_t nb4 = 4ULL * p->head_dimension, r4 = 4ULL * p->rows, pt1 = 4ULL * p->pages_per_sequence;
	SparkIndexerParams lp = *p;
	lp.table_sequences = OpsCapSlots(c->t[4], pt1);
	const OpsGrid g = {SPARK_OPS_INDEXER_SCORE_POOLED, p->score_stride, p->rows, 1u,
		OpsThreads(p->head_dimension, 256u), sizeof(lp), &lp};
	return OPS_RUN(o, q, g,
		{c->t[0], OpsRowsBytes(p->rows, p->query_stride, p->heads * p->head_dimension, 2u), OPS_R},
		{c->t[1], OpsIdxWeightBytes(p), OPS_R}, {c->t[3], OpsIdxPoolBytes(p), OPS_R},
		{c->t[4], OpsIdxTableNeed(p, pt1), OPS_R}, {c->t[5], r4, OPS_R}, {c->t[6], r4, OPS_R},
		{c->t[7], 4ULL * p->rows * p->score_stride, OPS_W}, OPS_BND(OpsErrorWord(o), OPS_RW),
		{c->t[2], p->key_ratio * nb4, OPS_R}, OPS_OPT(w, c->t[2], nb4, OPS_R), OPS_OPT(b, c->t[2], nb4, OPS_R));
}

static SparkStatus OpsIdxRow(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	static const SparkOpsKernel ks[3] = {
		SPARK_OPS_INDEXER_EXPAND_POOLS, SPARK_OPS_INDEXER_BLOCK_MAX, SPARK_OPS_INDEXER_CANDIDATE_MASK};
	const SparkIndexerParams *p = c->p;
	const uint32_t mode = c->u[0];
	uint64_t ab = 4ULL * p->rows * p->score_stride, cb = 4ULL * p->rows * p->topk;
	uint32_t a_acc = OPS_R, c_acc = OPS_W, bad = !p->rows || !p->key_ratio;
	if (!mode)
	{
		bad |= !p->topk || !p->expand_width || 1ULL * p->topk * p->key_ratio > p->expand_width
			|| p->expand_width > SPARK_INDEXER_KERNEL_MAX_TOPK + SPARK_INDEXER_KERNEL_MAX_RATIO;
		ab = cb;
		cb = 4ULL * p->rows * p->expand_width;
	}
	else if (mode == 1u)
	{
		bad |= !p->score_stride || !p->candidate_block || 1ULL * p->block_stride * p->candidate_block < p->score_stride;
		cb = 4ULL * p->rows * p->block_stride;
	}
	else
	{
		bad |= !p->score_stride || !p->candidate_block || !p->topk;
		a_acc = OPS_RW;
		c_acc = OPS_R;
	}
	if (bad)
		return OpsRefuse(ops_kernel_names[ks[mode]], "invalid indexer row parameters");
	const OpsGrid g = {ks[mode], p->rows, 1u, 1u, 256u, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], ab, a_acc}, {c->t[1], 4ULL * p->rows, OPS_R}, {c->t[2], cb, c_acc});
}

static SparkStatus OpsIdxPoolKeys(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkOpsSequences *sq = c->seq;
	const SparkIndexerParams *p = c->p;
	if (!sq || !sq->sequences || sq->tree)
		return OpsRefuse("indexer_pool_keys", "invalid sequences");
	if (!p->rows || !p->head_dimension || p->key_stride < p->head_dimension)
		return OpsRefuse("indexer_pool_keys", "invalid rows or key_stride");
	if (p->key_ratio < 2u || p->key_ratio > SPARK_INDEXER_KERNEL_MAX_RATIO)
		return OpsRefuse("indexer_pool_keys", "invalid key_ratio");
	const uint64_t wb = 2ULL * (p->key_ratio - 1u) * p->head_dimension;
	SparkIndexerParams lp = *p;
	lp.sequences = sq->sequences;
	lp.commit = sq->commit;
	lp.state_slots = OpsCapSlots(c->t[0], wb);
	const OpsGrid g = {SPARK_OPS_INDEXER_POOL_KEYS, (p->head_dimension + 255u) / 256u, sq->sequences, 1u,
		OpsThreads(p->head_dimension, 256u), sizeof(lp), &lp};
	return OPS_RUN(o, q, g, {c->t[0], 1ULL * sq->sequences * wb, OPS_RW},
		{sq->state_index, 4ULL * sq->sequences, OPS_R}, {sq->row_begin, 4ULL * (sq->sequences + 1u), OPS_R},
		{c->t[1], OpsRowsBytes(p->rows, p->key_stride, p->head_dimension, 2u), OPS_R},
		{c->t[2], 2ULL * p->rows * p->head_dimension, OPS_W});
}

static SparkStatus OpsIdxTopk(SparkDeviceOps *o, SparkDeviceQueue *q, const SparkOpsCall *c)
{
	const SparkIndexerParams *p = c->p;
	if (!p->rows || !p->score_stride || !p->topk || p->topk > SPARK_INDEXER_KERNEL_MAX_TOPK)
		return OpsRefuse("indexer_topk", "invalid topk parameters");
	const OpsGrid g = {SPARK_OPS_INDEXER_TOPK, p->rows, 1u, 1u, SPARK_INDEXER_TOPK_THREADS, sizeof(*p), p};
	return OPS_RUN(o, q, g, {c->t[0], 4ULL * p->rows * p->score_stride, OPS_R},
		{c->t[1], 4ULL * p->rows * p->topk, OPS_W});
}

#endif

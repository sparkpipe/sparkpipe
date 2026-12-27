#include "sparkpipe/spark_speculation_frame.h"

#include <string.h>

#define SPARK_SPECULATION_FRAME_COLD_RATIO 1.4f

static const uint16_t s_cands[] = {
	1u, 2u, 3u, 5u, 7u, 11u, 15u, 23u, 31u, 47u, 63u, 95u, 127u, 191u, 255u
};

typedef struct FrameCtx {
	const SparkSpeculationFrameModel *m;
	const SparkSpeculationHazard *eh, *rh;
	const SparkSpeculationFrameRequest *req;
	uint32_t lanes;
} FrameCtx;

static uint32_t FrameLogCeil(uint32_t v)
{
	uint32_t b = 0u;
	if (v <= 1u)
		return 0u;
	for (v--; v; v >>= 1u)
		b++;
	return b;
}

uint32_t SparkSpeculationFrameClass(uint32_t n, uint32_t sampled)
{
	uint32_t mc = n < 4u ? 0u : n < 8u ? 1u : n < 16u ? 2u : n < 32u ? 3u : n < 64u ? 4u : 5u;
	return mc + (sampled ? SPARK_SPECULATION_FRAME_MATCH_CLASSES : 0u);
}

uint32_t SparkSpeculationFrameModelClass(uint32_t sampled)
{
	return 2u * SPARK_SPECULATION_FRAME_MATCH_CLASSES + (sampled ? 1u : 0u);
}

float SparkSpeculationFrameReach(float prev, float path, float obs, float pred, float prior)
{
	float r = path * (obs + prior) / (pred + prior);
	return r < prev ? r : prev;
}

uint32_t SparkSpeculationClassIsModel(uint32_t fc)
{
	return fc >= 2u * SPARK_SPECULATION_FRAME_MATCH_CLASSES && fc < SPARK_SPECULATION_FRAME_CLASSES;
}

uint32_t SparkSpeculationFrameDepthBucket(uint32_t idx)
{
	uint32_t b = FrameLogCeil(idx);
	return b < SPARK_SPECULATION_FRAME_DEPTH_BUCKETS ? b : SPARK_SPECULATION_FRAME_DEPTH_BUCKETS - 1u;
}

uint32_t SparkSpeculationFrameRowBucket(uint32_t rows)
{
	uint32_t b;
	if (rows <= SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS)
		return rows ? rows - 1u : 0u;
	b = SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS - 5u + FrameLogCeil(rows);
	return b < SPARK_SPECULATION_FRAME_ROW_BUCKETS ? b : SPARK_SPECULATION_FRAME_ROW_BUCKETS - 1u;
}

uint32_t SparkSpeculationRowBucketMax(uint32_t b)
{
	if (b >= SPARK_SPECULATION_FRAME_ROW_BUCKETS)
		b = SPARK_SPECULATION_FRAME_ROW_BUCKETS - 1u;
	if (b < SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS)
		return b + 1u;
	return SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS <<
		(b - SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS + 1u);
}

uint32_t SparkSpeculationFrameContextBucket(uint32_t ctx)
{
	uint32_t b = FrameLogCeil(!ctx ? 0u : 1u + (ctx - 1u) / 2048u);
	return b < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS ? b : SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS - 1u;
}

void SparkSpeculationHazardDecay(SparkSpeculationHazard *h, float decay)
{
	uint32_t b;
	if (!h)
		return;
	for (b = 0u; b < SPARK_SPECULATION_FRAME_DEPTH_BUCKETS; b++) {
		h->risk[b] *= decay;
		h->events[b] *= decay;
	}
	h->frames++;
}

void SparkSpeculationHazardObserve(
	SparkSpeculationHazard *h, uint32_t drafts, uint32_t acc, float decay)
{
	uint32_t i, tested;
	if (!h || !drafts || acc > drafts)
		return;
	SparkSpeculationHazardDecay(h, decay);
	tested = acc + 1u < drafts ? acc + 1u : drafts;
	for (i = 1u; i <= tested; i++)
		h->risk[SparkSpeculationFrameDepthBucket(i)] += 1.0f;
	if (acc < drafts)
		h->events[SparkSpeculationFrameDepthBucket(acc + 1u)] += 1.0f;
}

void SparkSpeculationHazardObserveNode(SparkSpeculationHazard *h, uint32_t depth, uint32_t rej)
{
	if (!h || !depth)
		return;
	h->risk[SparkSpeculationFrameDepthBucket(depth)] += 1.0f;
	if (rej)
		h->events[SparkSpeculationFrameDepthBucket(depth)] += 1.0f;
}

static void HazardTable(
	const SparkSpeculationHazard *eng, const SparkSpeculationHazard *req, float *tbl)
{
	float prev = SPARK_SPECULATION_FRAME_HAZARD_PRIOR, eh;
	uint32_t b;
	for (b = 0u; b < SPARK_SPECULATION_FRAME_DEPTH_BUCKETS; b++) {
		eh = eng ? (eng->events[b] + prev) / (eng->risk[b] + 1.0f) : prev;
		prev = eh;
		tbl[b] = req ? (req->events[b] + SPARK_SPECULATION_FRAME_REQUEST_WEIGHT * eh) /
			(req->risk[b] + SPARK_SPECULATION_FRAME_REQUEST_WEIGHT) : eh;
		if (tbl[b] > 1.0f)
			tbl[b] = 1.0f;
	}
}

float SparkSpeculationHazardAt(
	const SparkSpeculationHazard *eng, const SparkSpeculationHazard *req, uint32_t b)
{
	float tbl[SPARK_SPECULATION_FRAME_DEPTH_BUCKETS];
	HazardTable(eng, req, tbl);
	return tbl[b < SPARK_SPECULATION_FRAME_DEPTH_BUCKETS ? b : SPARK_SPECULATION_FRAME_DEPTH_BUCKETS - 1u];
}

float SparkSpeculationFrameExpected(
	const SparkSpeculationHazard *eng, const SparkSpeculationHazard *req, uint32_t drafts)
{
	float tbl[SPARK_SPECULATION_FRAME_DEPTH_BUCKETS], surv = 1.0f, exp_tok = 1.0f;
	uint32_t i;
	HazardTable(eng, req, tbl);
	for (i = 1u; i <= drafts; i++) {
		surv *= 1.0f - tbl[SparkSpeculationFrameDepthBucket(i)];
		exp_tok += surv;
	}
	return exp_tok;
}

static void CostUpdate(SparkSpeculationCost *c, float rows, float ns, float w)
{
	c->ns += w * (ns - c->ns);
	c->rows += w * (rows - c->rows);
	c->samples += 1.0f;
}

static void CostObserve(SparkSpeculationCost *c, float rows, float ns)
{
	float w = (!c->samples || (c->samples == 1.0f && ns < c->ns)) ?
		1.0f : SPARK_SPECULATION_FRAME_COST_WEIGHT;
	CostUpdate(c, rows, ns, w);
}

static uint32_t CostUsable(const SparkSpeculationCost *c, uint64_t obs, uint32_t fresh)
{
	return c->samples != 0.0f && (!fresh || obs - c->seen <= SPARK_SPECULATION_FRAME_STALE_FRAMES);
}

void SparkSpeculationFrameObserveFrame(
	SparkSpeculationFrameModel *m, uint32_t rows, uint32_t ctx, uint64_t ns)
{
	uint32_t b;
	SparkSpeculationCost *c;
	float prior;
	if (!m || !rows || !ns)
		return;
	b = SparkSpeculationFrameContextBucket(ctx);
	c = &m->frame[b][SparkSpeculationFrameRowBucket(rows)];
	prior = (!c->samples && !c->seen) ? SparkSpeculationFrameCost(m, rows, ctx) : 0.0f;
	if (prior > 0.0f && (float)ns > SPARK_SPECULATION_FRAME_COLD_RATIO * prior) {
		c->seen = m->observed[b] + 1u;
		return;
	}
	m->observed[b]++;
	if (!CostUsable(c, m->observed[b], 1u))
		c->samples = 0.0f;
	CostObserve(c, (float)rows, (float)ns);
	c->seen = m->observed[b];
}

void SparkSpeculationFrameObserveChain(
	SparkSpeculationFrameModel *m, uint32_t steps, uint32_t ctx, uint64_t ns)
{
	uint32_t b = SparkSpeculationFrameContextBucket(ctx);
	if (!m || !steps || !ns)
		return;
	if (steps == 1u)
		CostObserve(&m->single[b], 1.0f, (float)ns);
	else
		CostObserve(&m->token[b], 1.0f, (float)ns / (float)steps);
}

static float CostNearest(const SparkSpeculationCost *costs, uint32_t ctx)
{
	uint32_t b = SparkSpeculationFrameContextBucket(ctx), d;
	for (d = 0u; d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS; d++) {
		if (b + d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS && costs[b + d].samples != 0.0f)
			return costs[b + d].ns;
		if (d <= b && costs[b - d].samples != 0.0f)
			return costs[b - d].ns;
	}
	return 0.0f;
}

float SparkSpeculationFrameTokenCost(const SparkSpeculationFrameModel *m, uint32_t ctx)
{
	float c = m ? CostNearest(m->token, ctx) : 0.0f;
	return !m || c != 0.0f ? c : CostNearest(m->single, ctx);
}

float SparkSpeculationFrameSingleCost(const SparkSpeculationFrameModel *m, uint32_t ctx)
{
	float c = m ? CostNearest(m->single, ctx) : 0.0f;
	return !m || c != 0.0f ? c : CostNearest(m->token, ctx);
}

void SparkSpeculationObserveBatchStep(
	SparkSpeculationFrameModel *m, uint32_t lanes, uint32_t steps, uint32_t ctx, uint64_t ns)
{
	if (!m || lanes < 2u || lanes > SPARK_SPECULATION_FRAME_BATCH_LANES)
		return;
	if (steps && ns)
		CostObserve(&m->batch_step[SparkSpeculationFrameContextBucket(ctx)][lanes - 1u],
			(float)lanes, (float)ns / (float)steps);
}

static void BatchAnchorUpdate(
	SparkSpeculationCost *anc, float step, uint32_t lanes, float fns, uint64_t obs)
{
	float cand = fns > step ? 0.5f * (step + fns) : step;
	if (!(step > 0.0f))
		return;
	if (!anc->samples)
		*anc = (SparkSpeculationCost){ step, (float)lanes, 1.0f, obs };
	else if (anc->samples == 1.0f && cand < anc->ns)
		anc->ns = cand;
}

static float BatchWeight(const SparkSpeculationCost *c, float fns)
{
	if (!c->samples || (c->samples == 1.0f && fns < c->ns))
		return 1.0f;
	if (fns > SPARK_SPECULATION_FRAME_COLD_RATIO * c->ns)
		return SPARK_SPECULATION_FRAME_COST_WEIGHT;
	return fns > c->ns ? 0.5f : 0.25f;
}

void SparkSpeculationObserveBatchFrame(
	SparkSpeculationFrameModel *m, uint32_t lanes, uint32_t rows, uint32_t ctx, uint64_t ns)
{
	uint32_t b;
	SparkSpeculationCost *c, *anc;
	float step, prior, fns = (float)ns;
	if (!m || lanes < 2u || lanes > SPARK_SPECULATION_FRAME_BATCH_LANES)
		return;
	if (rows <= lanes || !ns)
		return;
	b = SparkSpeculationFrameContextBucket(ctx);
	if (m->batch_lanes[b] != lanes) {
		memset(m->batch_frame[b], 0, sizeof(m->batch_frame[b]));
		m->batch_observed[b] = 0u;
		m->batch_lanes[b] = lanes;
	}
	c = &m->batch_frame[b][SparkSpeculationFrameRowBucket(rows)];
	step = SparkSpeculationBatchStepCost(m, lanes, ctx);
	prior = (!c->samples && !c->seen && (step > 0.0f || m->batch_observed[b])) ?
		SparkSpeculationFrameBatchCost(m, lanes, rows, ctx) : 0.0f;
	if (prior > 0.0f && fns > SPARK_SPECULATION_FRAME_COLD_RATIO * prior) {
		c->seen = m->batch_observed[b] + 1u;
		return;
	}
	m->batch_observed[b]++;
	if (step == 0.0f)
		step = SparkSpeculationFrameTokenCost(m, ctx);
	anc = &m->batch_frame[b][SparkSpeculationFrameRowBucket(lanes)];
	if (!CostUsable(c, m->batch_observed[b], 1u))
		c->samples = 0.0f;
	if (!anc->samples || (c->samples == 1.0f && fns < c->ns))
		BatchAnchorUpdate(anc, step, lanes, fns, m->batch_observed[b]);
	CostUpdate(c, (float)rows, fns, BatchWeight(c, fns));
	c->seen = m->batch_observed[b];
}

static uint32_t FrameBatchSlot(
	const SparkSpeculationFrameModel *m, uint32_t lanes, uint32_t ctx)
{
	uint32_t b = SparkSpeculationFrameContextBucket(ctx), d;
	if (!m || lanes < 2u || lanes > SPARK_SPECULATION_FRAME_BATCH_LANES)
		return SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS;
	for (d = 0u; d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS; d++) {
		if (b + d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS &&
			m->batch_lanes[b + d] == lanes && m->batch_observed[b + d])
			return b + d;
		if (d && d <= b && m->batch_lanes[b - d] == lanes && m->batch_observed[b - d])
			return b - d;
	}
	return SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS;
}

uint32_t SparkSpeculationFrameBatchObserved(
	const SparkSpeculationFrameModel *m, uint32_t lanes, uint32_t ctx)
{
	return FrameBatchSlot(m, lanes, ctx) < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS;
}

float SparkSpeculationBatchStepCost(
	const SparkSpeculationFrameModel *m, uint32_t lanes, uint32_t ctx)
{
	uint32_t b = SparkSpeculationFrameContextBucket(ctx), d;
	if (!m || lanes < 2u || lanes > SPARK_SPECULATION_FRAME_BATCH_LANES)
		return 0.0f;
	for (d = 0u; d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS; d++) {
		if (b + d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS &&
			m->batch_step[b + d][lanes - 1u].samples != 0.0f)
			return m->batch_step[b + d][lanes - 1u].ns;
		if (d && d <= b && m->batch_step[b - d][lanes - 1u].samples != 0.0f)
			return m->batch_step[b - d][lanes - 1u].ns;
	}
	return 0.0f;
}

static float ExtrapolateBelow(
	const SparkSpeculationCost *row, uint32_t bl, float rows, uint64_t obs, uint32_t fresh)
{
	uint32_t i;
	for (i = bl; i-- > 0u;) {
		if (!CostUsable(&row[i], obs, fresh) || !(row[i].rows < row[bl].rows))
			continue;
		float span = row[bl].rows - row[i].rows, raw = (row[bl].ns - row[i].ns) / span, cap, sl;
		if (raw < 0.0f && rows > 16.0f)
			continue;
		cap = row[bl].ns / (span < 4.0f ? row[bl].rows + 8.0f : row[bl].rows);
		sl = raw > cap ? cap : raw;
		return row[bl].ns + (sl > 0.0f ? sl : 0.0f) * (rows - row[bl].rows);
	}
	return row[bl].ns * (rows + 8.0f) / (row[bl].rows + 8.0f);
}

static float FrameRowEstimate(
	const SparkSpeculationCost *row, float rows, uint64_t obs, uint32_t fresh)
{
	int32_t bl = -1, ab = -1;
	uint32_t b = SparkSpeculationFrameRowBucket((uint32_t)rows), i;
	if (CostUsable(&row[b], obs, fresh) && row[b].rows == rows)
		return row[b].ns;
	for (i = 0u; i < SPARK_SPECULATION_FRAME_ROW_BUCKETS; i++)
		if (CostUsable(&row[i], obs, fresh)) {
			if (row[i].rows <= rows)
				bl = (int32_t)i;
			else if (ab < 0)
				ab = (int32_t)i;
		}
	if (bl >= 0 && ab >= 0)
		return row[bl].ns + (row[ab].ns - row[bl].ns) *
			(rows - row[bl].rows) / (row[ab].rows - row[bl].rows);
	if (bl >= 0)
		return ExtrapolateBelow(row, (uint32_t)bl, rows, obs, fresh);
	return ab >= 0 ? row[ab].ns * (rows + 8.0f) / (row[ab].rows + 8.0f) : 0.0f;
}

static float FrameRowCost(const SparkSpeculationCost *row, float rows, uint64_t obs)
{
	float all = FrameRowEstimate(row, rows, obs, 0u), fr = FrameRowEstimate(row, rows, obs, 1u);
	return fr != 0.0f && fr < all ? fr : all;
}

float SparkSpeculationFrameCost(
	const SparkSpeculationFrameModel *m, uint32_t rows, uint32_t ctx)
{
	uint32_t b = SparkSpeculationFrameContextBucket(ctx), d;
	float c;
	if (!m || !rows)
		return 0.0f;
	for (d = 0u; d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS; d++) {
		c = b + d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS ?
			FrameRowCost(m->frame[b + d], (float)rows, m->observed[b + d]) : 0.0f;
		if (c != 0.0f)
			return c;
		c = d && d <= b ? FrameRowCost(m->frame[b - d], (float)rows, m->observed[b - d]) : 0.0f;
		if (c != 0.0f)
			return c;
	}
	return SparkSpeculationFrameSingleCost(m, ctx) * (1.0f + (float)(rows - 1u) / 8.0f);
}

float SparkSpeculationFrameBatchSpread(
	const SparkSpeculationFrameModel *m, uint32_t lanes, uint32_t ctx)
{
	float step, single;
	if (lanes < 2u)
		return 0.0f;
	step = SparkSpeculationBatchStepCost(m, lanes, ctx);
	single = SparkSpeculationFrameCost(m, lanes, ctx);
	return step != 0.0f && single != 0.0f && step > single ? step - single : 0.0f;
}

static uint32_t FrameHasRows(const SparkSpeculationFrameModel *m, uint32_t min_rows)
{
	uint32_t c, b;
	for (c = 0u; m && c < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS; c++)
		for (b = 0u; b < SPARK_SPECULATION_FRAME_ROW_BUCKETS; b++)
			if (CostUsable(&m->frame[c][b], m->observed[c], 0u) &&
				m->frame[c][b].rows >= (float)min_rows)
				return 1u;
	return 0u;
}

float SparkSpeculationFrameBatchCost(
	const SparkSpeculationFrameModel *m, uint32_t lanes, uint32_t rows, uint32_t ctx)
{
	uint32_t slot;
	float c, step, base;
	if (lanes < 2u)
		return SparkSpeculationFrameCost(m, rows, ctx);
	slot = rows >= lanes ? FrameBatchSlot(m, lanes, ctx) : SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS;
	if (slot < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS) {
		c = FrameRowEstimate(m->batch_frame[slot], (float)rows, m->batch_observed[slot], 1u);
		if (c == 0.0f)
			c = FrameRowEstimate(m->batch_frame[slot], (float)rows, m->batch_observed[slot], 0u);
		if (c != 0.0f)
			return c;
	}
	step = SparkSpeculationBatchStepCost(m, lanes, ctx);
	base = FrameHasRows(m, lanes) ? SparkSpeculationFrameCost(m, lanes, ctx) : 0.0f;
	c = SparkSpeculationFrameCost(m, rows, ctx);
	if (base != 0.0f && (step == 0.0f || base <= step) && c != 0.0f)
		return c + SparkSpeculationFrameBatchSpread(m, lanes, ctx);
	if (step != 0.0f && rows >= lanes)
		return step * (1.0f + (float)(rows - lanes) / (float)(2u * lanes));
	return c != 0.0f ? c + SparkSpeculationFrameBatchSpread(m, lanes, ctx) : 0.0f;
}

float SparkSpeculationFrameScore(float rate, float cost, float plain_ns, uint32_t lanes)
{
	float ex;
	if (!(rate > 0.0f))
		return 0.0f;
	if (!(plain_ns > 0.0f) || cost <= plain_ns)
		return rate;
	if (lanes > 1u)
		return rate / (0.25f + 0.75f * cost / plain_ns);
	ex = cost / plain_ns - 2.0f;
	return ex > 0.0f ? rate / (1.0f + 0.25f * ex * ex) : rate;
}

static uint32_t FrameFreeDrafts(const FrameCtx *x, uint32_t feasible, float chain_ns)
{
	float plain = x->req->base_rows ?
		SparkSpeculationFrameBatchCost(x->m, x->lanes, x->req->base_rows + 1u, x->req->context) :
		chain_ns;
	uint32_t d, best = 1u;
	if (plain == 0.0f)
		return 1u;
	for (d = 2u; d <= feasible; d++) {
		float c = SparkSpeculationFrameBatchCost(
			x->m, x->lanes, x->req->base_rows + d + 1u, x->req->context);
		if (c > 0.0f && c <= SPARK_SPECULATION_FRAME_MARGIN * plain)
			best = d;
	}
	return best;
}

static void FrameProbe(const FrameCtx *x, uint32_t lim, SparkSpeculationFrameChoice *ch)
{
	uint32_t d = FrameFreeDrafts(x, lim, ch->chain_token_ns);
	float c;
	if (d > SPARK_SPECULATION_FRAME_PROBE_DRAFTS)
		d = SPARK_SPECULATION_FRAME_PROBE_DRAFTS;
	c = SparkSpeculationFrameBatchCost(x->m, x->lanes, x->req->base_rows + d + 1u, x->req->context);
	if (x->req->cost_cap_ns != 0.0f && c > x->req->cost_cap_ns) {
		ch->drafts = 0u;
		ch->expected_tokens = 0.0f;
		ch->frame_ns = 0.0f;
		return;
	}
	ch->drafts = d;
	ch->probe = 1u;
	ch->expected_tokens = SparkSpeculationFrameExpected(x->eh, x->rh, d);
	ch->frame_ns = c;
}

const SparkSpeculationHazard *SparkSpeculationFrameClassHazard(
	const SparkSpeculationFrameModel *m, uint32_t fc, uint32_t inherit)
{
	uint32_t base = fc >= SPARK_SPECULATION_FRAME_MATCH_CLASSES ?
		SPARK_SPECULATION_FRAME_MATCH_CLASSES : 0u, fb = fc;
	if (inherit && fc < 2u * SPARK_SPECULATION_FRAME_MATCH_CLASSES && !m->classes[fc].frames)
		while (fb > base)
			if (m->classes[--fb].frames)
				return &m->classes[fb];
	return &m->classes[fc];
}

static void FrameEvalOne(
	const FrameCtx *x, uint32_t d, float plain_ns, float *best, SparkSpeculationFrameChoice *ch)
{
	const SparkSpeculationFrameRequest *r = x->req;
	float c = SparkSpeculationFrameBatchCost(x->m, x->lanes, r->base_rows + d + 1u, r->context);
	float exp_tok, rate, sc;
	if (c == 0.0f || (r->cost_cap_ns != 0.0f && c > r->cost_cap_ns))
		return;
	exp_tok = SparkSpeculationFrameExpected(x->eh, x->rh, d);
	rate = (r->base_tokens + exp_tok) / c;
	if (r->base_rows ? (plain_ns != 0.0f && rate * plain_ns <= r->base_tokens + 1.0f) :
		(rate * ch->chain_token_ns < SPARK_SPECULATION_FRAME_MARGIN))
		return;
	sc = SparkSpeculationFrameScore(rate, c, plain_ns, x->lanes);
	if (sc > *best) {
		*best = sc;
		ch->drafts = d;
		ch->expected_tokens = exp_tok;
		ch->frame_ns = c;
	}
}

static void FrameSearch(
	const FrameCtx *x, uint32_t feas, uint32_t min_d, float plain_ns, SparkSpeculationFrameChoice *ch)
{
	uint32_t n = (uint32_t)(sizeof(s_cands) / sizeof(s_cands[0])), i, d;
	float best = 0.0f;
	for (i = 0u; i <= n; i++) {
		if (i == n && ch->drafts && feas > 3u)
			continue;
		d = i < n ? s_cands[i] : feas;
		if (d <= feas && d >= min_d)
			FrameEvalOne(x, d, plain_ns, &best, ch);
	}
}

static void FrameTailProbe(
	const FrameCtx *x, uint32_t fc, uint32_t feas, SparkSpeculationFrameChoice *ch)
{
	if (!ch->drafts && x->eh != &x->m->classes[fc] && !x->m->classes[fc].frames) {
		FrameCtx own = *x;
		own.eh = &x->m->classes[fc];
		FrameProbe(&own, feas, ch);
	} else if (!ch->drafts && x->rh && !x->rh->frames) {
		if (x->req->match_length >= 8u || x->eh->frames < 4u)
			FrameProbe(x, feas, ch);
	} else if (ch->drafts && x->rh && !x->req->proven_drafts) {
		FrameProbe(x, ch->drafts, ch);
	}
}

void SparkSpeculationFrameChoose(
	const SparkSpeculationFrameModel *m, const SparkSpeculationHazard *rh,
	const SparkSpeculationFrameRequest *r, SparkSpeculationFrameChoice *ch)
{
	FrameCtx x;
	uint32_t feas, fc;
	float plain_ns;
	memset(ch, 0, sizeof(*ch));
	if (!m || !r || !r->feasible)
		return;
	feas = r->feasible < SPARK_SPECULATION_FRAME_MAX_DRAFTS ?
		r->feasible : SPARK_SPECULATION_FRAME_MAX_DRAFTS;
	ch->chain_token_ns = SparkSpeculationFrameTokenCost(m, r->context);
	if (ch->chain_token_ns == 0.0f && !r->base_rows)
		return;
	x = (FrameCtx){ m, 0, rh, r, r->lanes > 1u ? r->lanes : 1u };
	fc = SparkSpeculationFrameClass(r->match_length, r->sampled);
	x.eh = SparkSpeculationFrameClassHazard(m, fc, x.lanes == 1u && feas > 8u);
	if (x.eh != &m->classes[fc] && feas > SPARK_SPECULATION_FRAME_PROBE_DRAFTS)
		feas = SPARK_SPECULATION_FRAME_PROBE_DRAFTS;
	if (!x.eh->frames) {
		FrameProbe(&x, feas, ch);
		return;
	}
	if (rh && r->proven_drafts && SPARK_SPECULATION_FRAME_GROWTH * r->proven_drafts < feas)
		feas = SPARK_SPECULATION_FRAME_GROWTH * r->proven_drafts;
	plain_ns = r->base_rows ? SparkSpeculationFrameBatchCost(
		m, x.lanes, r->base_rows + 1u, r->context) : ch->chain_token_ns;
	if (r->minimum)
		FrameSearch(&x, feas, r->minimum, plain_ns, ch);
	if (!ch->drafts)
		FrameSearch(&x, feas, 0u, plain_ns, ch);
	FrameTailProbe(&x, fc, feas, ch);
}

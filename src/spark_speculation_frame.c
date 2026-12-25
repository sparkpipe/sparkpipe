#include "sparkpipe/spark_speculation_frame.h"

#include <string.h>

#define SPARK_SPECULATION_FRAME_COLD_RATIO 1.4f

static const uint16_t FrameCandidates[] = {
	1u, 2u, 3u, 5u, 7u, 11u, 15u, 23u, 31u, 47u, 63u, 95u, 127u, 191u, 255u
};

typedef struct FrameChooseCtx {
	const SparkSpeculationFrameModel *model;
	const SparkSpeculationHazard *engine;
	const SparkSpeculationHazard *req_haz;
	const SparkSpeculationFrameRequest *req;
	uint32_t lanes;
	uint32_t feasible;
	float plain_ns;
} FrameChooseCtx;

static uint32_t FrameLog2Ceil(uint32_t value)
{
	uint32_t bits = 0u;
	if (value <= 1u) return 0u;
	for (value--; value != 0u; value >>= 1u) bits++;
	return bits;
}

uint32_t SparkSpeculationFrameClass(uint32_t match_length, uint32_t sampled)
{
	uint32_t cls = 5u;
	if (match_length < 4u) cls = 0u;
	else if (match_length < 8u) cls = 1u;
	else if (match_length < 16u) cls = 2u;
	else if (match_length < 32u) cls = 3u;
	else if (match_length < 64u) cls = 4u;
	return cls + (sampled != 0u ? SPARK_SPECULATION_FRAME_MATCH_CLASSES : 0u);
}

uint32_t SparkSpeculationFrameModelClass(uint32_t sampled)
{
	return 2u * SPARK_SPECULATION_FRAME_MATCH_CLASSES + (sampled != 0u ? 1u : 0u);
}

float SparkSpeculationFrameReach(float previous, float path, float observed, float predicted, float prior)
{
	const float reach = path * (observed + prior) / (predicted + prior);
	return reach < previous ? reach : previous;
}

uint32_t SparkSpeculationClassIsModel(uint32_t frame_class)
{
	return frame_class >= 2u * SPARK_SPECULATION_FRAME_MATCH_CLASSES &&
		frame_class < SPARK_SPECULATION_FRAME_CLASSES ? 1u : 0u;
}

uint32_t SparkSpeculationFrameDepthBucket(uint32_t draft_index)
{
	uint32_t bucket = FrameLog2Ceil(draft_index);
	return bucket < SPARK_SPECULATION_FRAME_DEPTH_BUCKETS ? bucket : SPARK_SPECULATION_FRAME_DEPTH_BUCKETS - 1u;
}

uint32_t SparkSpeculationFrameRowBucket(uint32_t rows)
{
	uint32_t bucket;
	if (rows <= SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS) return rows != 0u ? rows - 1u : 0u;
	bucket = SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS - 5u + FrameLog2Ceil(rows);
	return bucket < SPARK_SPECULATION_FRAME_ROW_BUCKETS ? bucket : SPARK_SPECULATION_FRAME_ROW_BUCKETS - 1u;
}

uint32_t SparkSpeculationRowBucketLimit(uint32_t bucket)
{
	if (bucket >= SPARK_SPECULATION_FRAME_ROW_BUCKETS) bucket = SPARK_SPECULATION_FRAME_ROW_BUCKETS - 1u;
	if (bucket < SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS) return bucket + 1u;
	return SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS << (bucket - SPARK_SPECULATION_FRAME_SINGLE_ROW_BUCKETS + 1u);
}

uint32_t SparkSpeculationFrameContextBucket(uint32_t context)
{
	uint32_t bucket = FrameLog2Ceil(context == 0u ? 0u : 1u + (context - 1u) / 2048u);
	return bucket < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS ? bucket : SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS - 1u;
}

void SparkSpeculationHazardObserve(SparkSpeculationHazard *hazard, uint32_t drafts, uint32_t accepted, float decay)
{
	uint32_t i, tested;
	if (hazard == 0 || drafts == 0u || accepted > drafts) return;
	for (i = 0u; i < SPARK_SPECULATION_FRAME_DEPTH_BUCKETS; i++) {
		hazard->risk[i] *= decay;
		hazard->events[i] *= decay;
	}
	tested = accepted + 1u < drafts ? accepted + 1u : drafts;
	for (i = 1u; i <= tested; i++)
		hazard->risk[SparkSpeculationFrameDepthBucket(i)] += 1.0f;
	if (accepted < drafts)
		hazard->events[SparkSpeculationFrameDepthBucket(accepted + 1u)] += 1.0f;
	hazard->frames++;
}

void SparkSpeculationHazardDecay(SparkSpeculationHazard *hazard, float decay)
{
	uint32_t i;
	if (hazard == 0) return;
	for (i = 0u; i < SPARK_SPECULATION_FRAME_DEPTH_BUCKETS; i++) {
		hazard->risk[i] *= decay;
		hazard->events[i] *= decay;
	}
	hazard->frames++;
}

void SparkSpeculationHazardObserveNode(SparkSpeculationHazard *hazard, uint32_t depth, uint32_t rejected)
{
	if (hazard == 0 || depth == 0u) return;
	hazard->risk[SparkSpeculationFrameDepthBucket(depth)] += 1.0f;
	if (rejected != 0u)
		hazard->events[SparkSpeculationFrameDepthBucket(depth)] += 1.0f;
}

static void FrameHazardTable(
	const SparkSpeculationHazard *engine, const SparkSpeculationHazard *request, float *table)
{
	float prev = SPARK_SPECULATION_FRAME_HAZARD_PRIOR, w = SPARK_SPECULATION_FRAME_REQUEST_WEIGHT;
	uint32_t b;
	for (b = 0u; b < SPARK_SPECULATION_FRAME_DEPTH_BUCKETS; b++) {
		float eh = engine != 0 ? (engine->events[b] + prev) / (engine->risk[b] + 1.0f) : prev;
		prev = eh;
		table[b] = request != 0 ? (request->events[b] + w * eh) / (request->risk[b] + w) : eh;
		if (table[b] > 1.0f) table[b] = 1.0f;
	}
}

float SparkSpeculationHazardAt(
	const SparkSpeculationHazard *engine, const SparkSpeculationHazard *request, uint32_t bucket)
{
	float table[SPARK_SPECULATION_FRAME_DEPTH_BUCKETS];
	FrameHazardTable(engine, request, table);
	return table[bucket < SPARK_SPECULATION_FRAME_DEPTH_BUCKETS ? bucket : SPARK_SPECULATION_FRAME_DEPTH_BUCKETS - 1u];
}

float SparkSpeculationFrameExpected(
	const SparkSpeculationHazard *engine, const SparkSpeculationHazard *request, uint32_t drafts)
{
	float table[SPARK_SPECULATION_FRAME_DEPTH_BUCKETS], survival = 1.0f, expected = 1.0f;
	uint32_t i;
	FrameHazardTable(engine, request, table);
	for (i = 1u; i <= drafts; i++) {
		survival *= 1.0f - table[SparkSpeculationFrameDepthBucket(i)];
		expected += survival;
	}
	return expected;
}

static void FrameCostUpdate(SparkSpeculationCost *cost, float rows, float ns, float weight)
{
	cost->ns += weight * (ns - cost->ns);
	cost->rows += weight * (rows - cost->rows);
	cost->samples += 1.0f;
}

static void FrameCostObserve(SparkSpeculationCost *cost, float rows, float ns)
{
	float w = (cost->samples == 0.0f || (cost->samples == 1.0f && ns < cost->ns))
		? 1.0f : SPARK_SPECULATION_FRAME_COST_WEIGHT;
	FrameCostUpdate(cost, rows, ns, w);
}

static uint32_t FrameCostUsable(const SparkSpeculationCost *cost, uint64_t observed, uint32_t fresh)
{
	if (cost->samples == 0.0f) return 0u;
	return fresh == 0u || observed - cost->seen <= SPARK_SPECULATION_FRAME_STALE_FRAMES ? 1u : 0u;
}

void SparkSpeculationFrameObserveFrame(
	SparkSpeculationFrameModel *model, uint32_t rows, uint32_t context, uint64_t ns)
{
	uint32_t bucket;
	SparkSpeculationCost *cost;
	float prior;
	if (model == 0 || rows == 0u || ns == 0u) return;
	bucket = SparkSpeculationFrameContextBucket(context);
	cost = &model->frame[bucket][SparkSpeculationFrameRowBucket(rows)];
	prior = (cost->samples == 0.0f && cost->seen == 0u) ? SparkSpeculationFrameCost(model, rows, context) : 0.0f;
	if (prior > 0.0f && (float)ns > SPARK_SPECULATION_FRAME_COLD_RATIO * prior) {
		cost->seen = model->observed[bucket] + 1u;
		return;
	}
	model->observed[bucket]++;
	if (FrameCostUsable(cost, model->observed[bucket], 1u) == 0u) cost->samples = 0.0f;
	FrameCostObserve(cost, (float)rows, (float)ns);
	cost->seen = model->observed[bucket];
}

void SparkSpeculationFrameObserveChain(
	SparkSpeculationFrameModel *model, uint32_t steps, uint32_t context, uint64_t ns)
{
	const uint32_t bucket = SparkSpeculationFrameContextBucket(context);
	if (model == 0 || steps == 0u || ns == 0u) return;
	if (steps == 1u)
		FrameCostObserve(&model->single[bucket], 1.0f, (float)ns);
	else
		FrameCostObserve(&model->token[bucket], 1.0f, (float)ns / (float)steps);
}

static float FrameCostNearest(const SparkSpeculationCost *costs, uint32_t context)
{
	const uint32_t bucket = SparkSpeculationFrameContextBucket(context);
	uint32_t d;
	for (d = 0u; d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS; d++) {
		if (bucket + d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS && costs[bucket + d].samples != 0.0f)
			return costs[bucket + d].ns;
		if (d <= bucket && costs[bucket - d].samples != 0.0f)
			return costs[bucket - d].ns;
	}
	return 0.0f;
}

float SparkSpeculationFrameTokenCost(const SparkSpeculationFrameModel *model, uint32_t context)
{
	float cost;
	if (model == 0) return 0.0f;
	cost = FrameCostNearest(model->token, context);
	return cost != 0.0f ? cost : FrameCostNearest(model->single, context);
}

float SparkSpeculationFrameSingleCost(const SparkSpeculationFrameModel *model, uint32_t context)
{
	float cost;
	if (model == 0) return 0.0f;
	cost = FrameCostNearest(model->single, context);
	return cost != 0.0f ? cost : FrameCostNearest(model->token, context);
}

void SparkSpeculationObserveBatchStep(
	SparkSpeculationFrameModel *model, uint32_t lanes, uint32_t steps, uint32_t context, uint64_t ns)
{
	uint32_t bucket;
	if (model == 0 || lanes < 2u || lanes > SPARK_SPECULATION_FRAME_BATCH_LANES) return;
	if (steps == 0u || ns == 0u) return;
	bucket = SparkSpeculationFrameContextBucket(context);
	FrameCostObserve(&model->batch_step[bucket][lanes - 1u], (float)lanes, (float)ns / (float)steps);
}

static float FrameBatchWeight(const SparkSpeculationCost *cost, float ns)
{
	if (cost->samples == 0.0f || (cost->samples == 1.0f && ns < cost->ns)) return 1.0f;
	if (ns > SPARK_SPECULATION_FRAME_COLD_RATIO * cost->ns) return SPARK_SPECULATION_FRAME_COST_WEIGHT;
	return ns > cost->ns ? 0.5f : 0.25f;
}

static void FrameAnchorUpdate(
	SparkSpeculationCost *anchor, const SparkSpeculationCost *cost, float step, float ns, uint32_t lanes)
{
	float cand;
	if (step <= 0.0f) return;
	cand = ns > step ? 0.5f * (step + ns) : step;
	if (anchor->samples == 0.0f) {
		anchor->ns = step;
		anchor->rows = (float)lanes;
		anchor->samples = 1.0f;
		return;
	}
	if (anchor->samples == 1.0f && cost->samples == 1.0f && ns < cost->ns && cand < anchor->ns)
		anchor->ns = cand;
}

void SparkSpeculationObserveBatchFrame(
	SparkSpeculationFrameModel *model, uint32_t lanes, uint32_t rows, uint32_t context, uint64_t ns)
{
	uint32_t bucket;
	SparkSpeculationCost *cost, *anchor;
	float step, prior = 0.0f;
	if (model == 0 || lanes < 2u || lanes > SPARK_SPECULATION_FRAME_BATCH_LANES) return;
	if (rows <= lanes || ns == 0u) return;
	bucket = SparkSpeculationFrameContextBucket(context);
	if (model->batch_lanes[bucket] != lanes) {
		memset(model->batch_frame[bucket], 0, sizeof(model->batch_frame[bucket]));
		model->batch_observed[bucket] = 0u;
		model->batch_lanes[bucket] = lanes;
	}
	cost = &model->batch_frame[bucket][SparkSpeculationFrameRowBucket(rows)];
	step = SparkSpeculationBatchStepCost(model, lanes, context);
	if (cost->samples == 0.0f && cost->seen == 0u && (step > 0.0f || model->batch_observed[bucket] != 0u))
		prior = SparkSpeculationFrameBatchCost(model, lanes, rows, context);
	if (prior > 0.0f && (float)ns > SPARK_SPECULATION_FRAME_COLD_RATIO * prior) {
		cost->seen = model->batch_observed[bucket] + 1u;
		return;
	}
	model->batch_observed[bucket]++;
	if (step == 0.0f) step = SparkSpeculationFrameTokenCost(model, context);
	anchor = &model->batch_frame[bucket][SparkSpeculationFrameRowBucket(lanes)];
	if (FrameCostUsable(cost, model->batch_observed[bucket], 1u) == 0u) cost->samples = 0.0f;
	if (anchor->samples == 0.0f && step > 0.0f) anchor->seen = model->batch_observed[bucket];
	FrameAnchorUpdate(anchor, cost, step, (float)ns, lanes);
	FrameCostUpdate(cost, (float)rows, (float)ns, FrameBatchWeight(cost, (float)ns));
	cost->seen = model->batch_observed[bucket];
}

static uint32_t FrameBatchSlot(const SparkSpeculationFrameModel *model, uint32_t lanes, uint32_t context)
{
	const uint32_t bucket = SparkSpeculationFrameContextBucket(context);
	uint32_t d;
	if (model == 0 || lanes < 2u || lanes > SPARK_SPECULATION_FRAME_BATCH_LANES)
		return SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS;
	for (d = 0u; d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS; d++) {
		if (bucket + d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS &&
			model->batch_lanes[bucket + d] == lanes && model->batch_observed[bucket + d] != 0u)
			return bucket + d;
		if (d != 0u && d <= bucket &&
			model->batch_lanes[bucket - d] == lanes && model->batch_observed[bucket - d] != 0u)
			return bucket - d;
	}
	return SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS;
}

uint32_t SparkSpeculationFrameBatchObserved(
	const SparkSpeculationFrameModel *model, uint32_t lanes, uint32_t context)
{
	return FrameBatchSlot(model, lanes, context) < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS ? 1u : 0u;
}

float SparkSpeculationBatchStepCost(
	const SparkSpeculationFrameModel *model, uint32_t lanes, uint32_t context)
{
	const uint32_t bucket = SparkSpeculationFrameContextBucket(context);
	uint32_t d;
	if (model == 0 || lanes < 2u || lanes > SPARK_SPECULATION_FRAME_BATCH_LANES) return 0.0f;
	for (d = 0u; d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS; d++) {
		if (bucket + d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS &&
			model->batch_step[bucket + d][lanes - 1u].samples != 0.0f)
			return model->batch_step[bucket + d][lanes - 1u].ns;
		if (d != 0u && d <= bucket && model->batch_step[bucket - d][lanes - 1u].samples != 0.0f)
			return model->batch_step[bucket - d][lanes - 1u].ns;
	}
	return 0.0f;
}

static float FrameRowExtrap(
	const SparkSpeculationCost *row, int32_t below, float rows, uint64_t observed, uint32_t fresh)
{
	uint32_t i;
	for (i = (uint32_t)below; i-- > 0u;) {
		float span, raw, cap, slope;
		if (FrameCostUsable(&row[i], observed, fresh) == 0u || row[i].rows >= row[below].rows) continue;
		span = row[below].rows - row[i].rows;
		raw = (row[below].ns - row[i].ns) / span;
		if (raw < 0.0f && rows > 16.0f) continue;
		cap = span < 4.0f ? row[below].ns / (row[below].rows + 8.0f) : row[below].ns / row[below].rows;
		slope = raw > cap ? cap : raw;
		return row[below].ns + (slope > 0.0f ? slope : 0.0f) * (rows - row[below].rows);
	}
	return row[below].ns * (rows + 8.0f) / (row[below].rows + 8.0f);
}

static float FrameRowEstimate(const SparkSpeculationCost *row, float rows, uint64_t observed, uint32_t fresh)
{
	int32_t below = -1, above = -1;
	uint32_t bucket = SparkSpeculationFrameRowBucket((uint32_t)rows), i;
	if (FrameCostUsable(&row[bucket], observed, fresh) != 0u && row[bucket].rows == rows)
		return row[bucket].ns;
	for (i = 0u; i < SPARK_SPECULATION_FRAME_ROW_BUCKETS; i++) {
		if (FrameCostUsable(&row[i], observed, fresh) == 0u) continue;
		if (row[i].rows <= rows) below = (int32_t)i;
		else if (above < 0) above = (int32_t)i;
	}
	if (below >= 0 && above >= 0)
		return row[below].ns +
			(row[above].ns - row[below].ns) * (rows - row[below].rows) / (row[above].rows - row[below].rows);
	if (below >= 0) return FrameRowExtrap(row, below, rows, observed, fresh);
	if (above >= 0) return row[above].ns * (rows + 8.0f) / (row[above].rows + 8.0f);
	return 0.0f;
}

static float FrameRowCost(const SparkSpeculationCost *row, float rows, uint64_t observed)
{
	const float all = FrameRowEstimate(row, rows, observed, 0u);
	const float fresh = FrameRowEstimate(row, rows, observed, 1u);
	return fresh != 0.0f && fresh < all ? fresh : all;
}

float SparkSpeculationFrameCost(const SparkSpeculationFrameModel *model, uint32_t rows, uint32_t context)
{
	const uint32_t bucket = SparkSpeculationFrameContextBucket(context);
	uint32_t d;
	float cost, single;
	if (model == 0 || rows == 0u) return 0.0f;
	for (d = 0u; d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS; d++) {
		if (bucket + d < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS) {
			cost = FrameRowCost(model->frame[bucket + d], (float)rows, model->observed[bucket + d]);
			if (cost != 0.0f) return cost;
		}
		if (d != 0u && d <= bucket) {
			cost = FrameRowCost(model->frame[bucket - d], (float)rows, model->observed[bucket - d]);
			if (cost != 0.0f) return cost;
		}
	}
	single = SparkSpeculationFrameSingleCost(model, context);
	return single * (1.0f + (float)(rows - 1u) / 8.0f);
}

float SparkSpeculationFrameBatchSpread(const SparkSpeculationFrameModel *model, uint32_t lanes, uint32_t context)
{
	float step, single;
	if (lanes < 2u) return 0.0f;
	step = SparkSpeculationBatchStepCost(model, lanes, context);
	single = SparkSpeculationFrameCost(model, lanes, context);
	return step != 0.0f && single != 0.0f && step > single ? step - single : 0.0f;
}

static uint32_t FrameHasRows(const SparkSpeculationFrameModel *model, uint32_t min_rows)
{
	uint32_t ctx, b;
	if (model == 0) return 0u;
	for (ctx = 0u; ctx < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS; ctx++)
		for (b = 0u; b < SPARK_SPECULATION_FRAME_ROW_BUCKETS; b++)
			if (FrameCostUsable(&model->frame[ctx][b], model->observed[ctx], 0u) != 0u &&
				model->frame[ctx][b].rows >= (float)min_rows)
				return 1u;
	return 0u;
}

static float FrameBatchSlotCost(const SparkSpeculationFrameModel *model, uint32_t slot, float rows)
{
	const SparkSpeculationCost *row = model->batch_frame[slot];
	const uint64_t obs = model->batch_observed[slot];
	float cost = FrameRowEstimate(row, rows, obs, 1u);
	return cost != 0.0f ? cost : FrameRowEstimate(row, rows, obs, 0u);
}

float SparkSpeculationFrameBatchCost(
	const SparkSpeculationFrameModel *model, uint32_t lanes, uint32_t rows, uint32_t context)
{
	uint32_t slot;
	float cost, step, base;
	if (lanes < 2u) return SparkSpeculationFrameCost(model, rows, context);
	slot = rows >= lanes ? FrameBatchSlot(model, lanes, context) : SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS;
	if (slot < SPARK_SPECULATION_FRAME_CONTEXT_BUCKETS) {
		cost = FrameBatchSlotCost(model, slot, (float)rows);
		if (cost != 0.0f) return cost;
	}
	step = SparkSpeculationBatchStepCost(model, lanes, context);
	base = FrameHasRows(model, lanes) != 0u ? SparkSpeculationFrameCost(model, lanes, context) : 0.0f;
	if (base != 0.0f && (step == 0.0f || base <= step)) {
		cost = SparkSpeculationFrameCost(model, rows, context);
		if (cost != 0.0f) return cost + SparkSpeculationFrameBatchSpread(model, lanes, context);
	}
	if (step != 0.0f && rows >= lanes) return step * (1.0f + (float)(rows - lanes) / (float)(2u * lanes));
	cost = SparkSpeculationFrameCost(model, rows, context);
	return cost != 0.0f ? cost + SparkSpeculationFrameBatchSpread(model, lanes, context) : 0.0f;
}

float SparkSpeculationFrameScore(float rate, float cost, float plain_ns, uint32_t lanes)
{
	float excess;
	if (!(rate > 0.0f)) return 0.0f;
	if (!(plain_ns > 0.0f) || cost <= plain_ns) return rate;
	if (lanes > 1u) return rate / (0.25f + 0.75f * cost / plain_ns);
	excess = cost / plain_ns - 2.0f;
	return excess > 0.0f ? rate / (1.0f + 0.25f * excess * excess) : rate;
}

static uint32_t FrameFreeDrafts(const FrameChooseCtx *c, uint32_t limit, float chain_ns)
{
	const float plain = c->req->base_rows != 0u
		? SparkSpeculationFrameBatchCost(c->model, c->lanes, c->req->base_rows + 1u, c->req->context)
		: chain_ns;
	uint32_t d, free_d = 1u;
	if (plain == 0.0f) return 1u;
	for (d = 2u; d <= limit; d++) {
		float cost = SparkSpeculationFrameBatchCost(c->model, c->lanes, c->req->base_rows + d + 1u, c->req->context);
		if (cost > 0.0f && cost <= SPARK_SPECULATION_FRAME_MARGIN * plain) free_d = d;
	}
	return free_d;
}

static void FrameProbe(
	const FrameChooseCtx *c, const SparkSpeculationHazard *eng, uint32_t limit, SparkSpeculationFrameChoice *choice)
{
	uint32_t drafts = FrameFreeDrafts(c, limit, choice->chain_token_ns);
	float cost;
	if (drafts > SPARK_SPECULATION_FRAME_PROBE_DRAFTS) drafts = SPARK_SPECULATION_FRAME_PROBE_DRAFTS;
	cost = SparkSpeculationFrameBatchCost(c->model, c->lanes, c->req->base_rows + drafts + 1u, c->req->context);
	if (c->req->cost_cap_ns != 0.0f && cost > c->req->cost_cap_ns) {
		choice->drafts = 0u;
		choice->expected_tokens = 0.0f;
		choice->frame_ns = 0.0f;
		return;
	}
	choice->drafts = drafts;
	choice->probe = 1u;
	choice->expected_tokens = SparkSpeculationFrameExpected(eng, c->req_haz, drafts);
	choice->frame_ns = cost;
}

const SparkSpeculationHazard *SparkSpeculationFrameClassHazard(
	const SparkSpeculationFrameModel *model, uint32_t frame_class, uint32_t inherit)
{
	uint32_t base = frame_class >= SPARK_SPECULATION_FRAME_MATCH_CLASSES ? SPARK_SPECULATION_FRAME_MATCH_CLASSES : 0u;
	uint32_t fallback = frame_class;
	if (inherit != 0u && frame_class < 2u * SPARK_SPECULATION_FRAME_MATCH_CLASSES &&
		model->classes[frame_class].frames == 0u)
		while (fallback > base)
			if (model->classes[--fallback].frames != 0u) return &model->classes[fallback];
	return &model->classes[frame_class];
}

static int32_t FrameRateOk(const FrameChooseCtx *c, const SparkSpeculationFrameChoice *choice, float rate)
{
	if (c->req->base_rows != 0u)
		return c->plain_ns == 0.0f || rate * c->plain_ns > c->req->base_tokens + 1.0f;
	return rate * choice->chain_token_ns >= SPARK_SPECULATION_FRAME_MARGIN;
}

static void FrameTryDraft(
	const FrameChooseCtx *c, uint32_t drafts, SparkSpeculationFrameChoice *choice, float *best_score)
{
	float cost, expected, rate, score;
	cost = SparkSpeculationFrameBatchCost(c->model, c->lanes, c->req->base_rows + drafts + 1u, c->req->context);
	if (cost == 0.0f || (c->req->cost_cap_ns != 0.0f && cost > c->req->cost_cap_ns)) return;
	expected = SparkSpeculationFrameExpected(c->engine, c->req_haz, drafts);
	rate = (c->req->base_tokens + expected) / cost;
	if (!FrameRateOk(c, choice, rate)) return;
	score = SparkSpeculationFrameScore(rate, cost, c->plain_ns, c->lanes);
	if (score > *best_score) {
		*best_score = score;
		choice->drafts = drafts;
		choice->expected_tokens = expected;
		choice->frame_ns = cost;
	}
}

static void FrameEvalPass(const FrameChooseCtx *c, uint32_t pass, SparkSpeculationFrameChoice *choice)
{
	const uint32_t cand_n = (uint32_t)(sizeof(FrameCandidates) / sizeof(FrameCandidates[0]));
	float best_score = 0.0f;
	uint32_t i;
	for (i = 0u; i <= cand_n; i++) {
		uint32_t drafts;
		if (i == cand_n && choice->drafts != 0u && c->feasible > 3u) continue;
		drafts = i < cand_n ? FrameCandidates[i] : c->feasible;
		if (drafts > c->feasible || (pass == 0u && drafts < c->req->minimum)) continue;
		FrameTryDraft(c, drafts, choice, &best_score);
	}
}

static void FramePostProbe(const FrameChooseCtx *c, uint32_t cls, SparkSpeculationFrameChoice *choice)
{
	if (choice->drafts == 0u && c->engine != &c->model->classes[cls] && c->model->classes[cls].frames == 0u) {
		FrameProbe(c, &c->model->classes[cls], c->feasible, choice);
		return;
	}
	if (choice->drafts == 0u && c->req_haz != 0 && c->req_haz->frames == 0u) {
		if (c->req->match_length >= 8u || c->engine->frames < 4u)
			FrameProbe(c, c->engine, c->feasible, choice);
		return;
	}
	if (choice->drafts != 0u && c->req_haz != 0 && c->req->proven_drafts == 0u)
		FrameProbe(c, c->engine, choice->drafts, choice);
}

static uint32_t FrameInitChoose(
	FrameChooseCtx *c, const SparkSpeculationFrameModel *model,
	const SparkSpeculationHazard *req_haz, const SparkSpeculationFrameRequest *req)
{
	uint32_t cls;
	c->model = model;
	c->req_haz = req_haz;
	c->req = req;
	c->lanes = req->lanes > 1u ? req->lanes : 1u;
	c->feasible = req->feasible < SPARK_SPECULATION_FRAME_MAX_DRAFTS
		? req->feasible : SPARK_SPECULATION_FRAME_MAX_DRAFTS;
	cls = SparkSpeculationFrameClass(req->match_length, req->sampled);
	c->engine = SparkSpeculationFrameClassHazard(model, cls, c->lanes == 1u && c->feasible > 8u ? 1u : 0u);
	if (c->engine != &model->classes[cls] && c->feasible > SPARK_SPECULATION_FRAME_PROBE_DRAFTS)
		c->feasible = SPARK_SPECULATION_FRAME_PROBE_DRAFTS;
	return cls;
}

void SparkSpeculationFrameChoose(
	const SparkSpeculationFrameModel *model, const SparkSpeculationHazard *request_hazard,
	const SparkSpeculationFrameRequest *request, SparkSpeculationFrameChoice *choice)
{
	FrameChooseCtx c;
	uint32_t pass, cls;
	memset(choice, 0, sizeof(*choice));
	if (model == 0 || request == 0 || request->feasible == 0u) return;
	choice->chain_token_ns = SparkSpeculationFrameTokenCost(model, request->context);
	if (choice->chain_token_ns == 0.0f && request->base_rows == 0u) return;
	cls = FrameInitChoose(&c, model, request_hazard, request);
	if (c.engine->frames == 0u) {
		FrameProbe(&c, c.engine, c.feasible, choice);
		return;
	}
	if (request_hazard != 0 && request->proven_drafts != 0u &&
		SPARK_SPECULATION_FRAME_GROWTH * request->proven_drafts < c.feasible)
		c.feasible = SPARK_SPECULATION_FRAME_GROWTH * request->proven_drafts;
	c.plain_ns = request->base_rows != 0u
		? SparkSpeculationFrameBatchCost(model, c.lanes, request->base_rows + 1u, request->context)
		: choice->chain_token_ns;
	for (pass = request->minimum != 0u ? 0u : 1u; pass < 2u && choice->drafts == 0u; pass++)
		FrameEvalPass(&c, pass, choice);
	FramePostProbe(&c, cls, choice);
}

#include "sparkpipe/spark_pipeline_runtime.h"
#include "sparkpipe/spark_error_site.h"

#include <stdio.h>
#include <string.h>

typedef struct SparkStageGeom {
	uint32_t group_size, group_lane, log_stage, log_count, desc_stage;
	uint32_t first_layer, layer_count, prev_rank, next_rank;
} SparkStageGeom;

typedef struct SparkPlanReq {
	const SparkModelServingAdapterDescriptor *desc;
	const SparkPipelineRuntimeLinearNode *node;
	uint32_t max_seq, max_rows, cap_flags, port_base, hybrid;
	const char *mod_id;
} SparkPlanReq;

typedef struct SparkPlanInit {
	uint32_t rank, stage, max_seq, max_rows, port_base;
	uint64_t bbs;
} SparkPlanInit;

typedef struct SparkValCtx {
	const SparkModelServingAdapterDescriptor *d;
	const SparkPipelineRuntimeRankPlan *p;
	SparkStageGeom g;
	uint32_t parallel, hybrid, trans, has_p, has_n;
} SparkValCtx;

typedef struct SparkEndpointSpec {
	uint32_t src_rank, dst_rank, sb_bytes;
	const char *src_host, *dst_host, *route;
	uint64_t max_pkt;
} SparkEndpointSpec;

static SparkStatus SparkFormatRoute(uint32_t src, uint32_t dst, char *route, uint32_t bytes) {
	int32_t n;
	if ( src == dst || route == 0 || bytes == 0u ) return SPARK_STATUS_INVALID_ARGUMENT;
	n = snprintf(route, bytes, "rank%u_to_rank%u_hidden", src, dst);
	return (n < 0 || (uint32_t)n >= bytes) ? SPARK_STATUS_CAPACITY_EXCEEDED : SPARK_STATUS_OK;
}

static SparkStatus SparkCopyText(char *dst, uint32_t dst_bytes, const char *src) {
	uint32_t bytes;
	if ( dst == 0 || dst_bytes == 0u || src == 0 || src[0] == '\0' ) return SPARK_STATUS_INVALID_ARGUMENT;
	bytes = (uint32_t)strlen(src) + 1u;
	if ( bytes > dst_bytes ) return SPARK_STATUS_CAPACITY_EXCEEDED;
	memcpy(dst, src, bytes);
	return SPARK_STATUS_OK;
}

static SparkStatus SparkInitEndpoint(
	SparkHiddenTransportEndpoint *ep, const SparkPipelineRuntimeRankPlan *p, const SparkEndpointSpec *sp) {
	memset(ep, 0, sizeof(*ep));
	ep->abi_version = SPARK_HIDDEN_TRANSPORT_ABI_VERSION;
	ep->descriptor_bytes = SPARK_HIDDEN_TRANSPORT_ENDPOINT_BYTES;
	ep->capability_flags = p->transport_capability_flags;
	ep->hidden_dimension = p->boundary_element_count;
	ep->bytes_per_sequence = (uint32_t)p->boundary_bytes_per_sequence;
	ep->max_active_sequence_count = p->max_input_row_count;
	ep->configuration_flags = SPARK_HIDDEN_TRANSPORT_ENDPOINT_FLAG_EXPLICIT_ROUTE_CONFIGURATION;
	ep->local_rank_index = p->rank_index;
	ep->source_rank_index = sp->src_rank;
	ep->sink_rank_index = sp->dst_rank;
	ep->control_port_base = p->transport_control_port_base;
	ep->max_packet_bytes = sp->max_pkt;
	ep->transport_module_id = p->transport_module_id;
	ep->route_name = sp->route;
	ep->source_host = sp->src_host;
	ep->sink_host = sp->dst_host;
	if ( ep->max_packet_bytes != ((uint64_t)ep->bytes_per_sequence + sp->sb_bytes) * ep->max_active_sequence_count )
		return SPARK_STATUS_INVALID_ARGUMENT;
	return SparkHiddenTransportValidateEndpoint(ep);
}

static uint32_t SparkValidNeighbor(
	uint32_t stage, uint32_t count, uint32_t rank, uint32_t nb_rank, const char *nb_host, uint32_t prev) {
	uint32_t has = prev != 0u ? (stage != 0u) : (stage + 1u < count);
	if ( has == 0u ) return (nb_rank == SPARK_PIPELINE_RUNTIME_NO_RANK && nb_host == 0) ? 1u : 0u;
	if ( nb_rank >= count || nb_rank == rank ) return 0u;
	return (nb_host != 0 && nb_host[0] != '\0') ? 1u : 0u;
}

static uint32_t SparkValidText(const char *text, uint32_t bytes, uint32_t required) {
	const char *end = (const char *)memchr(text, '\0', bytes);
	return (end != 0 && (required == 0u || end != text)) ? 1u : 0u;
}

static SparkStatus SparkDeriveGeom(
	const SparkModelServingAdapterDescriptor *d, uint32_t rank, uint32_t stage, uint32_t hybrid, SparkStageGeom *g) {
	uint32_t i;
	if ( d == 0 || g == 0 || rank >= d->stage_count || stage >= d->stage_count )
		return SPARK_STATUS_INVALID_ARGUMENT;
	memset(g, 0, sizeof(*g));
	g->group_size = hybrid != 0u ? d->parallel_group_size : 1u;
	if ( g->group_size == 0u || d->stage_count % g->group_size != 0u ) return SPARK_STATUS_INVALID_ARGUMENT;
	if ( hybrid != 0u && rank != stage ) return SPARK_STATUS_INVALID_ARGUMENT;
	g->group_lane = stage % g->group_size;
	g->log_stage = stage / g->group_size;
	g->log_count = d->stage_count / g->group_size;
	g->desc_stage = g->log_stage * g->group_size;
	g->layer_count = d->stage_layer_counts[g->desc_stage];
	g->prev_rank = SPARK_PIPELINE_RUNTIME_NO_RANK;
	g->next_rank = SPARK_PIPELINE_RUNTIME_NO_RANK;
	for ( i = 0u; i < g->log_stage; ++i ) g->first_layer += d->stage_layer_counts[i * g->group_size];
	if ( hybrid != 0u && g->log_stage != 0u ) g->prev_rank = rank - g->group_size;
	if ( hybrid != 0u && g->log_stage + 1u < g->log_count ) g->next_rank = rank + g->group_size;
	return SPARK_STATUS_OK;
}

static SparkStatus SparkCheckCommon(
	const SparkModelServingAdapterDescriptor *d, const SparkPipelineRuntimeRankPlan *p,
	uint32_t max_seq, uint32_t max_rows, const char *host) {
	SparkStatus st = SparkServingAdapterValidateDescriptor(d);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( p == 0 || host == 0 || host[0] == '\0' ) return SPARK_STATUS_INVALID_ARGUMENT;
	if ( max_seq == 0u || max_seq > d->max_active_sequence_count ) return SPARK_STATUS_INVALID_ARGUMENT;
	if ( max_rows == 0u || max_rows > d->max_input_row_count || max_rows < max_seq )
		return SPARK_STATUS_INVALID_ARGUMENT;
	return SPARK_STATUS_OK;
}

static void SparkInitCommonPlan(
	SparkPipelineRuntimeRankPlan *p, const SparkModelServingAdapterDescriptor *d, const SparkPlanInit *in) {
	memset(p, 0, sizeof(*p));
	p->abi_version = SPARK_PIPELINE_RUNTIME_ABI_VERSION;
	p->descriptor_bytes = SPARK_PIPELINE_RUNTIME_RANK_PLAN_BYTES;
	p->rank_index = in->rank;
	p->stage_index = in->stage;
	p->stage_count = d->stage_count;
	p->max_active_sequence_count = in->max_seq;
	p->max_input_row_count = in->max_rows;
	p->boundary_format = d->boundary_format;
	p->boundary_element_count = d->boundary_element_count;
	p->boundary_element_bytes = d->boundary_element_bytes;
	p->transport_control_port_base = in->port_base;
	p->boundary_bytes_per_sequence = in->bbs;
	if ( in->stage + 1u == d->stage_count ) p->flags |= SPARK_PIPELINE_RUNTIME_RANK_FLAG_FINAL_STAGE;
}

static SparkStatus SparkCheckPlanReq(const SparkPlanReq *r, const SparkPipelineRuntimeRankPlan *p) {
	const SparkModelServingAdapterDescriptor *d = r->desc;
	const SparkPipelineRuntimeLinearNode *n = r->node;
	const uint32_t req = SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HIDDEN_TRANSPORT |
		SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP;
	SparkStatus st;
	if ( n == 0 || r->mod_id == 0 || r->mod_id[0] == '\0' ) return SPARK_STATUS_INVALID_ARGUMENT;
	st = SparkCheckCommon(d, p, r->max_seq, r->max_rows, n->host_name);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( n->abi_version != SPARK_PIPELINE_RUNTIME_ABI_VERSION ||
		n->descriptor_bytes != SPARK_PIPELINE_RUNTIME_LINEAR_NODE_BYTES || n->reserved0 != 0u )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( n->rank_index >= d->stage_count || n->stage_index >= d->stage_count || n->stage_count != d->stage_count )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( r->port_base == 0u || r->port_base > UINT16_MAX - (d->stage_count - 1u) )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( d->boundary_format != SPARK_MODEL_SERVING_BOUNDARY_FORMAT_BF16 ||
		d->boundary_element_bytes != SPARK_HIDDEN_TRANSPORT_BF16_BYTES_PER_ELEMENT )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( r->hybrid != 0u ) return (d->capability_flags & req) == req ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
	return (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT) != 0u
		? SPARK_STATUS_INVALID_ARGUMENT : SPARK_STATUS_OK;
}

static SparkStatus SparkCheckPlanNb(const SparkPlanReq *r, const SparkStageGeom *g) {
	const SparkPipelineRuntimeLinearNode *n = r->node;
	if ( r->hybrid != 0u ) {
		uint32_t has_p = g->prev_rank != SPARK_PIPELINE_RUNTIME_NO_RANK;
		uint32_t has_n = g->next_rank != SPARK_PIPELINE_RUNTIME_NO_RANK;
		if ( n->previous_rank_index != g->prev_rank || n->next_rank_index != g->next_rank )
			return SPARK_STATUS_INVALID_ARGUMENT;
		if ( has_p && (n->previous_host_name == 0 || n->previous_host_name[0] == '\0') )
			return SPARK_STATUS_INVALID_ARGUMENT;
		if ( !has_p && n->previous_host_name != 0 ) return SPARK_STATUS_INVALID_ARGUMENT;
		if ( has_n && (n->next_host_name == 0 || n->next_host_name[0] == '\0') ) return SPARK_STATUS_INVALID_ARGUMENT;
		if ( !has_n && n->next_host_name != 0 ) return SPARK_STATUS_INVALID_ARGUMENT;
		return SPARK_STATUS_OK;
	}
	if ( !SparkValidNeighbor(n->stage_index, n->stage_count, n->rank_index,
			n->previous_rank_index, n->previous_host_name, 1u) )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( !SparkValidNeighbor(n->stage_index, n->stage_count, n->rank_index,
			n->next_rank_index, n->next_host_name, 0u) )
		return SPARK_STATUS_INVALID_ARGUMENT;
	return SPARK_STATUS_OK;
}

static SparkStatus SparkFillRoutes(const SparkPlanReq *r, const SparkStageGeom *g, SparkPipelineRuntimeRankPlan *p) {
	SparkStatus st = SparkCopyText(p->transport_module_id, sizeof(p->transport_module_id), r->mod_id);
	if ( st == SPARK_STATUS_OK ) st = SparkCopyText(p->host_name, sizeof(p->host_name), r->node->host_name);
	if ( st == SPARK_STATUS_OK && g->log_stage != 0u ) {
		p->flags |= SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_PREVIOUS;
		st = SparkCopyText(p->previous_host_name, sizeof(p->previous_host_name), r->node->previous_host_name);
		if ( st == SPARK_STATUS_OK )
			st = SparkFormatRoute(p->previous_rank_index, p->rank_index, p->input_route_name, sizeof(p->input_route_name));
	}
	if ( st == SPARK_STATUS_OK && g->log_stage + 1u < g->log_count ) {
		p->flags |= SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT;
		st = SparkCopyText(p->next_host_name, sizeof(p->next_host_name), r->node->next_host_name);
		if ( st == SPARK_STATUS_OK )
			st = SparkFormatRoute(p->rank_index, p->next_rank_index, p->output_route_name, sizeof(p->output_route_name));
	}
	if ( r->hybrid != 0u ) p->flags |= SPARK_PIPELINE_RUNTIME_RANK_FLAG_PARALLEL_FANOUT;
	return st;
}

static SparkStatus SparkBuildPlan(const SparkPlanReq *r, SparkPipelineRuntimeRankPlan *p) {
	const SparkModelServingAdapterDescriptor *d = r->desc;
	const SparkPipelineRuntimeLinearNode *n = r->node;
	SparkStageGeom g;
	SparkPlanInit in;
	uint64_t bbs, in_pkt, out_pkt;
	SparkStatus st = SparkCheckPlanReq(r, p);
	if ( st != SPARK_STATUS_OK ) return st;
	st = SparkDeriveGeom(d, n->rank_index, n->stage_index, r->hybrid, &g);
	if ( st != SPARK_STATUS_OK ) SPARK_RETURN(st);
	st = SparkCheckPlanNb(r, &g);
	if ( st != SPARK_STATUS_OK ) return st;
	bbs = (uint64_t)d->boundary_element_count * d->boundary_element_bytes;
	if ( bbs > UINT32_MAX ) return SPARK_STATUS_CAPACITY_EXCEEDED;
	in_pkt = bbs;
	out_pkt = bbs;
	if ( g.log_stage != 0u ) in_pkt += d->boundary_sideband_bytes_per_sequence[g.desc_stage - g.group_size];
	if ( g.log_stage + 1u < g.log_count ) out_pkt += d->boundary_sideband_bytes_per_sequence[g.desc_stage];
	if ( in_pkt < bbs || out_pkt < bbs ) return SPARK_STATUS_CAPACITY_EXCEEDED;
	in = (SparkPlanInit){ n->rank_index, n->stage_index, r->max_seq, r->max_rows, r->port_base, bbs };
	SparkInitCommonPlan(p, d, &in);
	p->previous_rank_index = n->previous_rank_index;
	p->next_rank_index = n->next_rank_index;
	p->first_layer_index = g.first_layer;
	p->layer_count = g.layer_count;
	if ( g.log_stage != 0u ) {
		uint32_t prev_s = g.desc_stage - g.group_size;
		p->input_sideband_kind = d->boundary_sideband_kinds[prev_s];
		p->input_sideband_bytes_per_sequence = d->boundary_sideband_bytes_per_sequence[prev_s];
	}
	if ( g.log_stage + 1u < g.log_count ) {
		p->output_sideband_kind = d->boundary_sideband_kinds[g.desc_stage];
		p->output_sideband_bytes_per_sequence = d->boundary_sideband_bytes_per_sequence[g.desc_stage];
	}
	p->transport_capability_flags = r->cap_flags;
	p->input_packet_bytes_per_sequence = in_pkt;
	p->output_packet_bytes_per_sequence = out_pkt;
	p->input_max_packet_bytes = in_pkt * r->max_rows;
	p->output_max_packet_bytes = out_pkt * r->max_rows;
	st = SparkFillRoutes(r, &g, p);
	return st == SPARK_STATUS_OK ? SparkPipelineValidateRankPlan(d, p) : st;
}

SparkStatus SparkPipelineLinearRankPlan(
	const SparkModelServingAdapterDescriptor *descriptor, const SparkPipelineRuntimeLinearNode *node,
	uint32_t max_active_sequence_count, uint32_t max_input_row_count, uint32_t transport_capability_flags,
	uint32_t transport_control_port_base, const char *transport_module_id, SparkPipelineRuntimeRankPlan *rank_plan) {
	SparkPlanReq req = { descriptor, node, max_active_sequence_count, max_input_row_count,
		transport_capability_flags, transport_control_port_base, 0u, transport_module_id };
	return SparkBuildPlan(&req, rank_plan);
}

SparkStatus SparkPipelineHybridRankPlan(
	const SparkModelServingAdapterDescriptor *descriptor, const SparkPipelineRuntimeLinearNode *node,
	uint32_t max_active_sequence_count, uint32_t max_input_row_count, uint32_t transport_capability_flags,
	uint32_t transport_control_port_base, const char *transport_module_id, SparkPipelineRuntimeRankPlan *rank_plan) {
	SparkPlanReq req = { descriptor, node, max_active_sequence_count, max_input_row_count,
		transport_capability_flags, transport_control_port_base, 1u, transport_module_id };
	return SparkBuildPlan(&req, rank_plan);
}

SparkStatus SparkPipelineFanoutRankPlan(
	const SparkModelServingAdapterDescriptor *descriptor, const SparkPipelineRuntimeFanoutNode *node,
	uint32_t max_active_sequence_count, uint32_t max_input_row_count, uint32_t transport_control_port_base,
	SparkPipelineRuntimeRankPlan *rank_plan) {
	uint64_t bbs;
	SparkPlanInit in;
	SparkStatus st;
	if ( node == 0 ) return SPARK_STATUS_INVALID_ARGUMENT;
	st = SparkCheckCommon(descriptor, rank_plan, max_active_sequence_count, max_input_row_count, node->host_name);
	if ( st != SPARK_STATUS_OK ) return st;
	if ( node->abi_version != SPARK_PIPELINE_RUNTIME_ABI_VERSION ||
		node->descriptor_bytes != SPARK_PIPELINE_RUNTIME_FANOUT_NODE_BYTES || node->reserved0 != 0u )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( node->rank_index >= descriptor->stage_count || node->stage_index >= descriptor->stage_count ||
		node->stage_count != descriptor->stage_count )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_PARALLEL_FANOUT) == 0u )
		return SPARK_STATUS_INVALID_ARGUMENT;
	bbs = (uint64_t)descriptor->boundary_element_count * descriptor->boundary_element_bytes;
	if ( bbs > UINT32_MAX ) return SPARK_STATUS_CAPACITY_EXCEEDED;
	in = (SparkPlanInit){ node->rank_index, node->stage_index, max_active_sequence_count,
		max_input_row_count, transport_control_port_base, bbs };
	SparkInitCommonPlan(rank_plan, descriptor, &in);
	rank_plan->flags |= SPARK_PIPELINE_RUNTIME_RANK_FLAG_PARALLEL_FANOUT;
	rank_plan->previous_rank_index = SPARK_PIPELINE_RUNTIME_NO_RANK;
	rank_plan->next_rank_index = SPARK_PIPELINE_RUNTIME_NO_RANK;
	rank_plan->layer_count = descriptor->layer_count;
	st = SparkCopyText(rank_plan->host_name, sizeof(rank_plan->host_name), node->host_name);
	return st == SPARK_STATUS_OK ? SparkPipelineValidateRankPlan(descriptor, rank_plan) : st;
}

static SparkStatus SparkValTopo(const SparkValCtx *c) {
	const SparkModelServingAdapterDescriptor *d = c->d;
	const SparkPipelineRuntimeRankPlan *p = c->p;
	uint32_t has_ht = (d->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HIDDEN_TRANSPORT) != 0u;
	if ( p->rank_index >= d->stage_count || p->stage_index >= d->stage_count || p->stage_count != d->stage_count )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( (p->flags & ~SPARK_PIPELINE_RUNTIME_RANK_KNOWN_FLAGS) != 0u || p->reserved0 != 0u )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( p->boundary_format != d->boundary_format || p->boundary_element_count != d->boundary_element_count ||
		p->boundary_element_bytes != d->boundary_element_bytes )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( p->max_active_sequence_count == 0u || p->max_active_sequence_count > d->max_active_sequence_count )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( p->max_input_row_count < p->max_active_sequence_count || p->max_input_row_count > d->max_input_row_count )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( p->boundary_bytes_per_sequence != (uint64_t)d->boundary_element_count * d->boundary_element_bytes )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( c->hybrid != c->parallel && c->hybrid != 0u ) return SPARK_STATUS_INVALID_ARGUMENT;
	if ( c->parallel != 0u && c->hybrid == 0u && has_ht ) return SPARK_STATUS_INVALID_ARGUMENT;
	if ( c->hybrid != 0u && !has_ht ) return SPARK_STATUS_INVALID_ARGUMENT;
	if ( ((p->flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_FINAL_STAGE) != 0u) != (p->stage_index + 1u == p->stage_count) )
		return SPARK_STATUS_INVALID_ARGUMENT;
	return SPARK_STATUS_OK;
}

static SparkStatus SparkValTexts(const SparkValCtx *c) {
	const SparkPipelineRuntimeRankPlan *p = c->p;
	if ( !SparkValidText(p->transport_module_id, sizeof(p->transport_module_id), c->trans) ||
		!SparkValidText(p->host_name, sizeof(p->host_name), 1u) )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( !SparkValidText(p->previous_host_name, sizeof(p->previous_host_name), c->has_p) ||
		!SparkValidText(p->next_host_name, sizeof(p->next_host_name), c->has_n) )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( !SparkValidText(p->input_route_name, sizeof(p->input_route_name), c->has_p) ||
		!SparkValidText(p->output_route_name, sizeof(p->output_route_name), c->has_n) )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( ((p->flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_PREVIOUS) != 0u) != c->has_p ||
		((p->flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT) != 0u) != c->has_n )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( c->trans != 0u &&
		(p->transport_control_port_base == 0u || p->transport_control_port_base > UINT16_MAX - (p->stage_count - 1u)) )
		return SPARK_STATUS_INVALID_ARGUMENT;
	return SPARK_STATUS_OK;
}

static SparkStatus SparkValFanout(const SparkValCtx *c) {
	const SparkPipelineRuntimeRankPlan *p = c->p;
	if ( p->previous_rank_index != SPARK_PIPELINE_RUNTIME_NO_RANK ||
		p->next_rank_index != SPARK_PIPELINE_RUNTIME_NO_RANK )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( p->input_sideband_kind != 0u || p->input_sideband_bytes_per_sequence != 0u ||
		p->output_sideband_kind != 0u || p->output_sideband_bytes_per_sequence != 0u )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( p->input_packet_bytes_per_sequence != 0u || p->output_packet_bytes_per_sequence != 0u ||
		p->input_max_packet_bytes != 0u || p->output_max_packet_bytes != 0u )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( p->transport_capability_flags != 0u || p->transport_control_port_base != 0u ||
		p->first_layer_index != 0u || p->layer_count != c->d->layer_count )
		return SPARK_STATUS_INVALID_ARGUMENT;
	return SPARK_STATUS_OK;
}

static SparkStatus SparkValTransNb(const SparkValCtx *c) {
	const SparkPipelineRuntimeRankPlan *p = c->p;
	if ( p->first_layer_index != c->g.first_layer || p->layer_count != c->g.layer_count )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( c->hybrid != 0u ) {
		if ( p->previous_rank_index != c->g.prev_rank || p->next_rank_index != c->g.next_rank )
			return SPARK_STATUS_INVALID_ARGUMENT;
		return SPARK_STATUS_OK;
	}
	if ( !SparkValidNeighbor(p->stage_index, p->stage_count, p->rank_index,
			p->previous_rank_index, c->has_p ? p->previous_host_name : 0, 1u) )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( !SparkValidNeighbor(p->stage_index, p->stage_count, p->rank_index,
			p->next_rank_index, c->has_n ? p->next_host_name : 0, 0u) )
		return SPARK_STATUS_INVALID_ARGUMENT;
	return SPARK_STATUS_OK;
}

static SparkStatus SparkValTrans(const SparkValCtx *c) {
	const SparkModelServingAdapterDescriptor *d = c->d;
	const SparkPipelineRuntimeRankPlan *p = c->p;
	uint32_t in_k, in_b, out_k, out_b;
	if ( SparkValTransNb(c) != SPARK_STATUS_OK ) return SPARK_STATUS_INVALID_ARGUMENT;
	in_k = c->has_p ? d->boundary_sideband_kinds[c->g.desc_stage - c->g.group_size] : 0u;
	in_b = c->has_p ? d->boundary_sideband_bytes_per_sequence[c->g.desc_stage - c->g.group_size] : 0u;
	out_k = c->has_n ? d->boundary_sideband_kinds[c->g.desc_stage] : 0u;
	out_b = c->has_n ? d->boundary_sideband_bytes_per_sequence[c->g.desc_stage] : 0u;
	if ( p->input_sideband_kind != in_k || p->input_sideband_bytes_per_sequence != in_b )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( p->output_sideband_kind != out_k || p->output_sideband_bytes_per_sequence != out_b )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( p->input_packet_bytes_per_sequence != p->boundary_bytes_per_sequence + in_b ||
		p->output_packet_bytes_per_sequence != p->boundary_bytes_per_sequence + out_b )
		return SPARK_STATUS_INVALID_ARGUMENT;
	if ( p->input_max_packet_bytes != p->input_packet_bytes_per_sequence * p->max_input_row_count ||
		p->output_max_packet_bytes != p->output_packet_bytes_per_sequence * p->max_input_row_count )
		return SPARK_STATUS_INVALID_ARGUMENT;
	return SPARK_STATUS_OK;
}

SparkStatus SparkPipelineValidateRankPlan(
	const SparkModelServingAdapterDescriptor *descriptor, const SparkPipelineRuntimeRankPlan *rank_plan) {
	SparkValCtx c;
	SparkStatus st = SparkServingAdapterValidateDescriptor(descriptor);
	if ( st != SPARK_STATUS_OK || rank_plan == 0 ) return st != SPARK_STATUS_OK ? st : SPARK_STATUS_INVALID_ARGUMENT;
	if ( rank_plan->abi_version != SPARK_PIPELINE_RUNTIME_ABI_VERSION ||
		rank_plan->descriptor_bytes != SPARK_PIPELINE_RUNTIME_RANK_PLAN_BYTES )
		SPARK_RETURN(SPARK_STATUS_ABI_MISMATCH);
	memset(&c, 0, sizeof(c));
	c.d = descriptor;
	c.p = rank_plan;
	c.parallel = (rank_plan->flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_PARALLEL_FANOUT) != 0u ? 1u : 0u;
	c.hybrid = (descriptor->capability_flags & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_HYBRID_TP_PP) != 0u ? 1u : 0u;
	c.trans = (c.parallel == 0u || c.hybrid != 0u) ? 1u : 0u;
	st = SparkDeriveGeom(descriptor, rank_plan->rank_index, rank_plan->stage_index, c.hybrid, &c.g);
	if ( st != SPARK_STATUS_OK ) SPARK_RETURN(st);
	c.has_p = (c.trans != 0u && c.g.log_stage != 0u) ? 1u : 0u;
	c.has_n = (c.trans != 0u && c.g.log_stage + 1u < c.g.log_count) ? 1u : 0u;
	st = SparkValTopo(&c);
	if ( st == SPARK_STATUS_OK ) st = SparkValTexts(&c);
	if ( st == SPARK_STATUS_OK ) st = c.trans != 0u ? SparkValTrans(&c) : SparkValFanout(&c);
	if ( st != SPARK_STATUS_OK ) SPARK_RETURN(st);
	return SPARK_STATUS_OK;
}

static SparkStatus SparkBuildEndpoint(
	const SparkModelServingAdapterDescriptor *d, const SparkPipelineRuntimeRankPlan *p,
	uint32_t input, SparkHiddenTransportEndpoint *ep) {
	SparkEndpointSpec sp;
	SparkStatus st = SparkPipelineValidateRankPlan(d, p);
	if ( st != SPARK_STATUS_OK || ep == 0 ) return st != SPARK_STATUS_OK ? st : SPARK_STATUS_INVALID_ARGUMENT;
	if ( input != 0u ) {
		if ( (p->flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_PREVIOUS) == 0u ) return SPARK_STATUS_NOT_FOUND;
		sp = (SparkEndpointSpec){ p->previous_rank_index, p->rank_index, p->input_sideband_bytes_per_sequence,
			p->previous_host_name, p->host_name, p->input_route_name, p->input_max_packet_bytes };
		return SparkInitEndpoint(ep, p, &sp);
	}
	if ( (p->flags & SPARK_PIPELINE_RUNTIME_RANK_FLAG_HAS_NEXT) == 0u ) return SPARK_STATUS_NOT_FOUND;
	sp = (SparkEndpointSpec){ p->rank_index, p->next_rank_index, p->output_sideband_bytes_per_sequence,
		p->host_name, p->next_host_name, p->output_route_name, p->output_max_packet_bytes };
	return SparkInitEndpoint(ep, p, &sp);
}

SparkStatus SparkPipelineRuntimeBuildInputEndpoint(
	const SparkModelServingAdapterDescriptor *descriptor, const SparkPipelineRuntimeRankPlan *rank_plan,
	SparkHiddenTransportEndpoint *endpoint) {
	return SparkBuildEndpoint(descriptor, rank_plan, 1u, endpoint);
}

SparkStatus SparkPipelineRuntimeBuildOutputEndpoint(
	const SparkModelServingAdapterDescriptor *descriptor, const SparkPipelineRuntimeRankPlan *rank_plan,
	SparkHiddenTransportEndpoint *endpoint) {
	return SparkBuildEndpoint(descriptor, rank_plan, 0u, endpoint);
}

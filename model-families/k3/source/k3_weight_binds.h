#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "sparkpipe/spark_k3_resident_decode_stage_cuda.h"
#include "sparkpipe/spark_pack_window.h"

#define WF(field, name) { offsetof(K3LayerWeights, field), name }
static const struct SparkK3WeightBind
{
	size_t offset;
	const char *name;
} k3_weight_binds[] =
{
	WF(attn_norm_weight, "attn_norm_weight"),
	WF(mlp_norm_weight, "mlp_norm_weight"),
	WF(kda_qkv_beta_weight, "kda_qkv_beta_weight"),
	WF(kda_decay_down_weight, "kda_decay_down_weight"),
	WF(kda_q_conv_weight, "kda_q_conv_weight"),
	WF(kda_k_conv_weight, "kda_k_conv_weight"),
	WF(kda_v_conv_weight, "kda_v_conv_weight"),
	WF(kda_decay_up_weight, "kda_decay_up_weight"),
	WF(kda_decay_bias, "kda_decay_bias"),
	WF(kda_head_log_scale, "kda_head_log_scale"),
	WF(kda_gate_weight, "kda_gate_weight"),
	WF(kda_out_norm_weight, "kda_out_norm_weight"),
	WF(kda_out_weight, "kda_out_weight"),
	WF(mla_q_down_weight, "mla_q_down_weight"),
	WF(mla_q_norm_weight, "mla_q_norm_weight"),
	WF(mla_q_up_weight, "mla_q_up_weight"),
	WF(mla_kv_a_weight, "mla_kv_a_weight"),
	WF(mla_kv_a_norm_weight, "mla_kv_a_norm_weight"),
	WF(mla_kv_b_value_weight, "mla_kv_b_value_weight"),
	WF(mla_q_b_weight, "mla_q_b_weight"),
	WF(mla_kv_b_key_full_weight, "mla_kv_b_key_full_weight"),
	WF(mla_kv_b_value_full_weight, "mla_kv_b_value_full_weight"),
	WF(mla_gate_weight, "mla_gate_weight"),
	WF(mla_out_weight, "mla_out_weight"),
	WF(mla_index_query_weight, "mla_index_query_weight"),
	WF(mla_index_key_weight, "mla_index_key_weight"),
	WF(mla_index_head_weight, "mla_index_head_weight"),
	WF(mla_index_norm_weight, "mla_index_norm_weight"),
	WF(mla_index_norm_bias, "mla_index_norm_bias"),
	WF(router_weight, "router_weight"),
	WF(router_bias, "router_bias"),
	WF(routed_down_weight, "routed_down_weight"),
	WF(routed_up_weight, "routed_up_weight"),
	WF(routed_norm_weight, "routed_norm_weight"),
	WF(expert_w1_weight, "expert_w1_weight"),
	WF(expert_w2_weight, "expert_w2_weight"),
	WF(shared_w1_weight, "shared_w1_weight"),
	WF(shared_w2_weight, "shared_w2_weight"),
	WF(dense_gate_up_weight, "dense_gate_up_weight"),
	WF(dense_down_weight, "dense_down_weight"),
	WF(attnres_attn_weight, "attnres_attn_weight"),
	WF(attnres_mlp_weight, "attnres_mlp_weight"),
};
#undef WF

typedef struct SparkK3ShardReq
{
	const K3LayerWeights *own;
	uint64_t payload_base;
	const SparkK3BoundLayer *bound;
	const SparkPackWindowLayer *ranges;
	const uint8_t *dense_base;
	const uint8_t *expert_block;
} SparkK3ShardReq;

static inline int32_t SparkK3ReqValid(const SparkK3ShardReq *req, const K3LayerWeights *out)
{
	if ( req == 0 || out == 0 || req->own == 0 || req->bound == 0 )
		return 0;
	if ( req->ranges == 0 || req->dense_base == 0 )
		return 0;
	return req->ranges->dense_count != 0u &&
		req->ranges->dense_count <= SPARK_PACK_WINDOW_MAX_DENSE_RANGES;
}

static inline int32_t SparkK3ScalesEmpty(const K3LayerWeights *own)
{
	const void *const sc[] = {
		own->kda_out_scale, own->mla_q_down_scale, own->mla_q_up_scale,
		own->mla_kv_a_scale, own->mla_kv_b_scale, own->mla_out_scale,
		own->routed_down_scale, own->routed_up_scale, own->shared_w1_scale,
		own->shared_w2_scale, own->dense_gate_up_scale, own->dense_down_scale
	};
	for ( uint32_t i = 0u; i < (uint32_t)(sizeof(sc) / sizeof(sc[0])); i++ )
	{
		if ( sc[i] != 0 )
			return 0;
	}
	return 1;
}

static inline int32_t SparkK3LocateBind(
	const SparkK3ShardReq *req,
	const SparkK3PackEntry *entry,
	const void **ptr_out)
{
	const SparkPackWindowLayer *r = req->ranges;
	const uint64_t start = req->payload_base + entry->payload_offset;
	const uint64_t end = start + entry->bytes;
	uint64_t prefix = 0u;
	*ptr_out = 0;
	if ( r->experts.bytes != 0u && start >= r->experts.offset &&
	     end <= r->experts.offset + r->experts.bytes )
	{
		if ( req->expert_block == 0 )
			return SPARK_K3_DISPATCH_ERR_ARGUMENT;
		*ptr_out = req->expert_block + (start - r->experts.offset);
		return SPARK_K3_DISPATCH_OK;
	}
	for ( uint32_t i = 0u; i < r->dense_count; i++ )
	{
		if ( start >= r->dense[i].offset && end <= r->dense[i].offset + r->dense[i].bytes )
		{
			*ptr_out = req->dense_base + prefix + (start - r->dense[i].offset);
			return SPARK_K3_DISPATCH_OK;
		}
		prefix += r->dense[i].bytes;
	}
	return SPARK_K3_DISPATCH_ERR_BIND;
}

static inline int32_t SparkK3ShardRun(const SparkK3ShardReq *req, K3LayerWeights *out)
{
	if ( !SparkK3ReqValid(req, out) )
		return SPARK_K3_DISPATCH_ERR_ARGUMENT;
	if ( !SparkK3ScalesEmpty(req->own) )
		return SPARK_K3_DISPATCH_ERR_BIND;
	memset(out, 0, sizeof(*out));
	out->expert_interleave = req->own->expert_interleave;
	out->expert_tile_k = req->own->expert_tile_k;
	for ( uint32_t i = 0u; i < (uint32_t)(sizeof(k3_weight_binds) / sizeof(k3_weight_binds[0])); i++ )
	{
		const SparkK3PackEntry *entry = SparkK3BoundEntry(req->bound, k3_weight_binds[i].name);
		const void *ptr = 0;
		int32_t rc;
		if ( entry == 0 )
			continue;
		rc = SparkK3LocateBind(req, entry, &ptr);
		if ( rc != SPARK_K3_DISPATCH_OK )
			return rc;
		*(const void **)((char *)out + k3_weight_binds[i].offset) = ptr;
	}
	return SPARK_K3_DISPATCH_OK;
}

#define SparkK3ShardWeights(own, pb, bnd, rng, db, eb, out) \
	SparkK3ShardRun(&(const SparkK3ShardReq){ (own), (pb), (bnd), (rng), (db), (eb) }, (out))

#pragma once

#include <stdint.h>

#include "sparkpipe/spark_k3_pack_load.h"
#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif


#define SPARK_K3_BIND_MAX_NAMES 32u
#define SPARK_K3_COUNT_OF(a) (sizeof(a)/sizeof(*(a)))
static const char *const k3_req_every[] = {
	"attn_norm_weight", "mlp_norm_weight", "attnres_attn_weight", "attnres_mlp_weight" };
static const char *const k3_req_kda[] = {
	"kda_qkv_beta_weight", "kda_q_conv_weight", "kda_k_conv_weight", "kda_v_conv_weight",
	"kda_decay_down_weight", "kda_decay_up_weight", "kda_decay_bias", "kda_head_log_scale",
	"kda_gate_weight", "kda_out_norm_weight", "kda_out_weight" };
static const char *const k3_req_mla[] = {
	"mla_q_down_weight", "mla_q_norm_weight", "mla_q_up_weight", "mla_kv_a_weight",
	"mla_kv_a_norm_weight", "mla_kv_b_value_weight", "mla_gate_weight", "mla_out_weight" };
static const char *const k3_req_moe[] = {
	"router_weight", "router_bias", "expert_w1_weight", "expert_w2_weight",
	"shared_w1_weight", "shared_w2_weight", "routed_down_weight", "routed_up_weight", "routed_norm_weight" };
static const char *const k3_req_dense[] = { "dense_gate_up_weight", "dense_down_weight" };

typedef struct SparkK3BoundTensor
{
	const char *name;
	SparkK3PackEntry entry;
} SparkK3BoundTensor;

typedef struct SparkK3BoundLayer
{
	uint32_t layer_index;
	uint32_t layer_is_gdn;
	uint32_t layer_is_dense;
	uint32_t tensor_count;
	SparkK3BoundTensor tensors[SPARK_K3_BIND_MAX_NAMES];
} SparkK3BoundLayer;

SparkStatus SparkK3BindLayer(SparkK3Pack *pack, uint32_t layer_index,
	SparkK3BoundLayer *bound);

const SparkK3PackEntry *SparkK3BoundEntry(const SparkK3BoundLayer *bound,
	const char *name);

#ifdef __cplusplus
}
#endif

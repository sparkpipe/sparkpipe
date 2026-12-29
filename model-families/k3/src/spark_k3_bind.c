#include "sparkpipe/spark_k3_bind.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_k3_pool_sizing.h"

#include <stdio.h>
#include <string.h>

#define K3_LAYER_PREFIX "model.layers."

static SparkStatus SparkK3BindResolve(SparkK3Pack *pack,
	SparkK3BoundLayer *bound, const char *short_name)
{
	char full_name[SPARK_K3_PACK_MAX_NAME_BYTES];
	if ( bound->tensor_count >= SPARK_K3_BIND_MAX_NAMES )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	snprintf(full_name, sizeof(full_name), "%s%u.%s", K3_LAYER_PREFIX,
		bound->layer_index, short_name);
	bound->tensors[bound->tensor_count].name = short_name;
	if ( SparkK3PackLoadEntry(pack, full_name, &bound->tensors[bound->tensor_count].entry) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	bound->tensor_count++;
	return(SPARK_STATUS_OK);
}

static SparkStatus SparkK3BindMany(SparkK3Pack *pack, SparkK3BoundLayer *b, const char *const *n, uint32_t c)
{
	for ( uint32_t i = 0u; i < c; i++ )
	{
		SparkStatus s = SparkK3BindResolve(pack, b, n[i]);
		if ( s != SPARK_STATUS_OK )
			return s;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus SparkK3BindGroup(SparkK3Pack *pack, SparkK3BoundLayer *b, const char *const *n, uint32_t c)
{
	char full[SPARK_K3_PACK_MAX_NAME_BYTES];
	SparkK3PackEntry probe;
	uint32_t hit = 0u;
	for ( uint32_t i = 0u; i < c; i++ )
	{
		snprintf(full, sizeof(full), "%s%u.%s", K3_LAYER_PREFIX, b->layer_index, n[i]);
		hit += SparkK3PackLoadEntry(pack, full, &probe) == SPARK_STATUS_OK ? 1u : 0u;
	}
	if ( hit != 0u && hit != c )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	return hit != 0u ? SparkK3BindMany(pack, b, n, c) : SPARK_STATUS_OK;
}

static SparkStatus SparkK3BindMla(SparkK3Pack *pack, SparkK3BoundLayer *b)
{
	static const char *const exp[] = { "mla_q_b_weight", "mla_kv_b_key_full_weight", "mla_kv_b_value_full_weight" };
	static const char *const idx[] = {
		"mla_index_query_weight", "mla_index_key_weight", "mla_index_head_weight",
		"mla_index_norm_weight", "mla_index_norm_bias" };
	SparkStatus s = SparkK3BindMany(pack, b, k3_req_mla, SPARK_K3_COUNT_OF(k3_req_mla));
	if ( s == SPARK_STATUS_OK )
		s = SparkK3BindGroup(pack, b, exp, SPARK_K3_COUNT_OF(exp));
	return s == SPARK_STATUS_OK ? SparkK3BindGroup(pack, b, idx, SPARK_K3_COUNT_OF(idx)) : s;
}

SparkStatus SparkK3BindLayer(SparkK3Pack *pack, uint32_t layer_index,
	SparkK3BoundLayer *bound)
{
	SparkStatus status;
	if ( pack == 0 || bound == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( layer_index >= pack->config.total_layers )
		SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
	memset(bound, 0, sizeof(*bound));
	bound->layer_index = layer_index;
	bound->layer_is_gdn = !SparkK3LayerIsMla(layer_index);
	bound->layer_is_dense = (layer_index == 0u);
	status = SparkK3BindMany(pack, bound, (const char *const[]){ "attn_norm_weight", "attnres_attn_weight" }, 2u);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	if ( bound->layer_is_gdn )
		status = SparkK3BindMany(pack, bound, k3_req_kda, SPARK_K3_COUNT_OF(k3_req_kda));
	else
		status = SparkK3BindMla(pack, bound);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	status = SparkK3BindMany(pack, bound, (const char *const[]){ "mlp_norm_weight", "attnres_mlp_weight" }, 2u);
	if ( status != SPARK_STATUS_OK )
		SPARK_RETURN(status);
	if ( bound->layer_is_dense )
		return(SparkK3BindMany(pack, bound, k3_req_dense, SPARK_K3_COUNT_OF(k3_req_dense)));
	return(SparkK3BindMany(pack, bound, k3_req_moe, SPARK_K3_COUNT_OF(k3_req_moe)));
}

const SparkK3PackEntry *SparkK3BoundEntry(const SparkK3BoundLayer *bound,
	const char *name)
{
	if ( bound == 0 || name == 0 )
		return(0);
	for ( uint32_t i = 0u; i < bound->tensor_count; i++ )
		if ( strcmp(bound->tensors[i].name, name) == 0 )
			return(&bound->tensors[i].entry);
	return(0);
}

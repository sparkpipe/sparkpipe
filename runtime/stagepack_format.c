#include <string.h>

#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_stagepack_format.h"

void SparkStagePackShapeInit(SparkStagePackTensorShape *shape)
{
	shape->rows = 0u;
	shape->columns = 0u;
	shape->natural_format = SPARK_STAGEPACK_FORMAT_WEIGHT_BF16;
	shape->layer_class = SPARK_STAGEPACK_FORMAT_LAYER_CLASS_EVERY_LAYER;
}

static int32_t ShapeCheckedProduct(uint32_t a, uint32_t b, uint32_t *out)
{
	const uint64_t prod = (uint64_t)a * (uint64_t)b;
	if ( prod > UINT32_MAX )
		return(-1);
	*out = (uint32_t)prod;
	return(0);
}

static int32_t ShapeMoeTensor(
	uint32_t tensor_kind, const SparkStagePackGeometryTable *geometry,
	SparkStagePackTensorShape *shape)
{
	switch ( tensor_kind )
	{
	case SPARK_STAGEPACK_TENSOR_MOE_GATE:
		shape->rows = geometry->routed_expert_count;
		shape->columns = geometry->hidden_dimension;
		return(0);
	case SPARK_STAGEPACK_TENSOR_MOE_W1:
	case SPARK_STAGEPACK_TENSOR_MOE_W3:
		if ( ShapeCheckedProduct(geometry->routed_expert_count, geometry->expert_intermediate_dimension, &shape->rows) != 0 )
			return(-1);
		shape->columns = geometry->hidden_dimension;
		shape->natural_format = SPARK_STAGEPACK_FORMAT_WEIGHT_FP8_E4M3_F32B128;
		return(0);
	case SPARK_STAGEPACK_TENSOR_MOE_DOWN:
		if ( ShapeCheckedProduct(geometry->routed_expert_count, geometry->hidden_dimension, &shape->rows) != 0 )
			return(-1);
		shape->columns = geometry->expert_intermediate_dimension;
		shape->natural_format = SPARK_STAGEPACK_FORMAT_WEIGHT_FP8_E4M3_F32B128;
		return(0);
	case SPARK_STAGEPACK_TENSOR_MOE_SHARED_GATE:
	case SPARK_STAGEPACK_TENSOR_MOE_SHARED_UP:
		shape->rows = geometry->expert_intermediate_dimension;
		shape->columns = geometry->hidden_dimension;
		return(0);
	case SPARK_STAGEPACK_TENSOR_MOE_SHARED_DOWN:
		shape->rows = geometry->hidden_dimension;
		shape->columns = geometry->expert_intermediate_dimension;
		return(0);
	default:
		return(-1);
	}
}

int32_t SparkStageShapeLayer(
	uint32_t tensor_kind, const SparkStagePackGeometryTable *geometry,
	SparkStagePackTensorShape *shape)
{
	if ( geometry == 0 || shape == 0 )
		return(-1);
	shape->layer_class = SPARK_STAGEPACK_FORMAT_LAYER_CLASS_EVERY_LAYER;
	switch ( tensor_kind )
	{
	case SPARK_STAGEPACK_TENSOR_ATTENTION_NORM:
	case SPARK_STAGEPACK_TENSOR_MLP_NORM:
		shape->rows = 1u;
		shape->columns = geometry->norm_width;
		return(0);
	case SPARK_STAGEPACK_TENSOR_MOE_SHARED_GATE_WEIGHT:
		shape->rows = 1u;
		shape->columns = geometry->hidden_dimension;
		return(0);
	default:
		return(ShapeMoeTensor(tensor_kind, geometry, shape));
	}
}

int32_t SparkStageShapeGdn(
	uint32_t tensor_kind, const SparkStagePackGeometryTable *geometry,
	SparkStagePackTensorShape *shape)
{
	if ( geometry == 0 || shape == 0 )
		return(-1);
	shape->layer_class = SPARK_STAGEPACK_FORMAT_LAYER_CLASS_GDN_LAYER;
	switch ( tensor_kind )
	{
	case SPARK_STAGEPACK_TENSOR_GDN_QKV:
		shape->rows = geometry->gdn_conv_channels;
		shape->columns = geometry->hidden_dimension;
		return(0);
	case SPARK_STAGEPACK_TENSOR_GDN_GATE:
		shape->rows = geometry->gdn_value_dimension;
		shape->columns = geometry->hidden_dimension;
		return(0);
	case SPARK_STAGEPACK_TENSOR_GDN_BETA:
	case SPARK_STAGEPACK_TENSOR_GDN_DECAY:
		shape->rows = geometry->gdn_value_head_count;
		shape->columns = geometry->hidden_dimension;
		return(0);
	case SPARK_STAGEPACK_TENSOR_GDN_OUTPUT:
		shape->rows = geometry->hidden_dimension;
		shape->columns = geometry->gdn_value_dimension;
		return(0);
	case SPARK_STAGEPACK_TENSOR_GDN_CONV_WEIGHT:
		shape->rows = geometry->gdn_conv_channels;
		shape->columns = geometry->gdn_conv_kernel;
		return(0);
	case SPARK_STAGEPACK_TENSOR_GDN_A_LOG:
	case SPARK_STAGEPACK_TENSOR_GDN_DT_BIAS:
		shape->rows = 1u;
		shape->columns = geometry->gdn_value_head_count;
		shape->natural_format = SPARK_STAGEPACK_FORMAT_WEIGHT_F32;
		return(0);
	case SPARK_STAGEPACK_TENSOR_GDN_NORM:
		shape->rows = 1u;
		shape->columns = geometry->gdn_head_value_dimension;
		return(0);
	default:
		return(-1);
	}
}

_Static_assert(
	offsetof(SparkStagePackHeaderCommon, directory_offset) == 26u * sizeof(uint32_t),
	"SparkStagePackHeaderCommon contiguous u32 prefix");

int32_t SparkStageHeaderMatch(
	const SparkStagePackHeaderCommon *file_header,
	const SparkStagePackHeaderCommon *expected)
{
	static const uint8_t k_span_u32[5] = { 4u, 5u, 7u, 4u, 6u };
	const uint8_t *lhs = (const uint8_t *)file_header;
	const uint8_t *rhs = (const uint8_t *)expected;
	size_t byte_off = 0u;
	for (uint32_t group = 0u; group < 5u; group++) {
		size_t span_bytes = (size_t)k_span_u32[group] * sizeof(uint32_t);
		if (memcmp(lhs + byte_off, rhs + byte_off, span_bytes) != 0) {
			SPARK_RETURN(-((int32_t)group + 1));
		}
		byte_off += span_bytes;
	}
	SPARK_RETURN(0);
}

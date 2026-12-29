#include "model-families/k3/source/k3_stage_args.h"
#include "model-families/k3/source/slice.h"
#include "sparkpipe/spark_gpu.h"

int32_t K3StageSlice(const K3StageArgs *a)
{
	return K3LaunchSliceC((const K3LayerWeights *)a->weights, (const K3SliceState *)a->state,
		(K3LayerBuffers *)a->buf_a, a->first, a->count, a->rows_a, a->seqs, a->commit, a->packed, a->ctx,
		a->sms, (SparkGpuStream)a->stream);
}
int32_t K3StageSlicePair(const K3StageArgs *a)
{
	return K3RunSlicePair((const K3LayerWeights *)a->weights, (const K3SliceState *)a->state,
		(K3LayerBuffers *)a->buf_a, (K3LayerBuffers *)a->buf_b, a->first, a->count, a->rows_a, a->rows_b,
		a->commit, a->sms, (SparkGpuStream)a->stream);
}
int32_t K3StageSliceHalf(const K3StageArgs *a)
{
	return K3RunSliceHalf((const K3LayerWeights *)a->weights, (const K3SliceState *)a->state,
		(K3LayerBuffers *)a->buf_a, a->first, a->count, a->rows_a, a->seqs, a->commit, a->packed, a->ctx,
		a->sms, (SparkGpuStream)a->stream);
}
int32_t K3StageFold(const K3StageArgs *a)
{
	return K3FoldAcceptedC((const K3LayerWeights *)a->weights, (const K3SliceState *)a->state,
		(K3LayerBuffers *)a->buf_a, a->first, a->count, a->seqs, a->row_begin, a->row_indices, a->accepted,
		a->rows_a, a->sms, (SparkGpuStream)a->stream);
}
